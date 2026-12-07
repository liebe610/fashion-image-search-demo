"""模特兒穿搭照的服飾切割。

整張穿搭照直接算向量，會比對到「場景」（同一面牆、同一個模特兒），而不是衣服本身。
做法：Grounding DINO 先找主要人物，只保留人物框內的服飾框，各自裁切後分別搜尋；
背景衣架、層架上的商品因為不在人物身上而被濾掉。偵測不到人物（一般商品照）就回傳空陣列，改搜整張。
"""
DETECT_MODEL = "IDEA-Research/grounding-dino-base"
DETECT_PROMPT = "person. jacket. coat. pants. skirt. dress. sweater. top. shoes. handbag. scarf. hat."
# 偵測標籤 → 顯示類別（依序比對關鍵字）
CATEGORIES = [
    ("pants", "褲子"), ("skirt", "裙子"), ("dress", "洋裝"), ("jacket", "外套"), ("coat", "外套"),
    ("sweater", "上衣"), ("top", "上衣"), ("shoes", "鞋子"), ("handbag", "包包"), ("scarf", "圍巾"), ("hat", "帽子"),
]


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inter(a, b):
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def union_box(a, b):
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def select_garments(dets, img_w, img_h):
    """純幾何的挑選邏輯（不依賴模型，方便測試）。

    dets: [(label, score, [x0,y0,x1,y1]), ...]
    回傳 [{"label", "score", "box"}]，由上到下排序；沒有主要人物時回傳 []。
    """
    persons = [d for d in dets if "person" in d[0] and d[1] >= 0.4]
    if not persons:
        return []
    person = max(persons, key=lambda d: area(d[2]) * d[1])[2]
    if area(person) < 0.05 * img_w * img_h:
        return []  # 人很小，多半是背景路人，當一般商品照處理

    best = {}  # 類別 → (score, box)
    for label, score, box in sorted(dets, key=lambda d: -d[1]):
        if "person" in label or area(box) <= 0:
            continue
        if inter(box, person) / area(box) < 0.7:
            continue  # 不在主要人物身上（背景衣架、層架）
        cat = next((c for key, c in CATEGORIES if key in label), None)
        if cat is None:
            continue
        if cat in best:
            if cat == "鞋子":  # 左右腳常被分開框，合併成一框
                best[cat] = (best[cat][0], union_box(best[cat][1], box))
            continue
        # 和已選的其他類別幾乎是同一框（外套與內搭常框成同一塊）就略過
        if any(inter(box, b) / max(1.0, min(area(box), area(b))) > 0.85
               and abs(area(box) - area(b)) / max(area(box), area(b)) < 0.2
               for _, b in best.values()):
            continue
        best[cat] = (score, box)

    items = []
    for cat, (score, box) in best.items():
        pad_x, pad_y = (box[2] - box[0]) * 0.06, (box[3] - box[1]) * 0.06
        crop = [max(0, box[0] - pad_x), max(0, box[1] - pad_y), min(img_w, box[2] + pad_x), min(img_h, box[3] + pad_y)]
        if crop[2] - crop[0] < 32 or crop[3] - crop[1] < 32:
            continue
        items.append({"label": cat, "score": round(score, 3), "box": crop})
    if not items:
        items.append({"label": "全身", "score": 1.0, "box": list(person)})
    items.sort(key=lambda it: (it["box"][1] + it["box"][3]) / 2)
    return items


class Detector:
    def __init__(self):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        from .embedder import DEVICE
        self.device = DEVICE
        self.proc = AutoProcessor.from_pretrained(DETECT_MODEL)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(DETECT_MODEL).to(DEVICE).eval()

    def detect(self, im):
        import torch
        inputs = self.proc(images=im, text=DETECT_PROMPT, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model(**inputs)
        res = self.proc.post_process_grounded_object_detection(
            out, inputs.input_ids, threshold=0.3, text_threshold=0.25, target_sizes=[im.size[::-1]])[0]
        labels = res.get("text_labels") or res.get("labels")
        dets = [(str(l), float(s), [float(x) for x in b])
                for l, s, b in zip(labels, res["scores"].tolist(), res["boxes"].tolist())]
        return select_garments(dets, im.size[0], im.size[1])
