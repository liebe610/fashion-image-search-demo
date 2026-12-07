"""圖像向量模型。四個候選模型共用同一個介面，方便用 scripts/evaluate.py 比較。"""
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class OpenClipEmbedder:
    def __init__(self, name, pretrained=None):
        import open_clip
        kw = {"pretrained": pretrained} if pretrained else {}
        model, _, preprocess = open_clip.create_model_and_transforms(name, **kw)
        self.model = model.to(DEVICE).eval()
        if DEVICE == "cuda":
            self.model = self.model.half()
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(name)

    @torch.no_grad()
    def embed(self, images):
        x = torch.stack([self.preprocess(im) for im in images]).to(DEVICE)
        if DEVICE == "cuda":
            x = x.half()
        f = self.model.encode_image(x).float()
        return torch.nn.functional.normalize(f, dim=-1)

    @torch.no_grad()
    def embed_text(self, texts):
        t = self.model.encode_text(self.tokenizer(texts).to(DEVICE)).float()
        return torch.nn.functional.normalize(t, dim=-1)


class DinoEmbedder:
    """DINOv2 沒有文字編碼器；向量用 CLS 與 patch 平均串接。"""

    def __init__(self, name):
        from transformers import AutoImageProcessor, AutoModel
        self.proc = AutoImageProcessor.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(DEVICE).eval()
        if DEVICE == "cuda":
            self.model = self.model.half()

    @torch.no_grad()
    def embed(self, images):
        x = self.proc(images=images, return_tensors="pt")["pixel_values"].to(DEVICE)
        if DEVICE == "cuda":
            x = x.half()
        h = self.model(pixel_values=x).last_hidden_state
        f = torch.cat([h[:, 0], h[:, 1:].mean(dim=1)], dim=-1).float()
        return torch.nn.functional.normalize(f, dim=-1)

    def embed_text(self, texts):
        raise NotImplementedError("DINOv2 不支援文字")


MODELS = {
    "fashion_siglip": lambda: OpenClipEmbedder("hf-hub:Marqo/marqo-fashionSigLIP"),
    "siglip_so400m": lambda: OpenClipEmbedder("ViT-SO400M-14-SigLIP-384", "webli"),
    "clip_b32": lambda: OpenClipEmbedder("ViT-B-32", "laion2b_s34b_b79k"),
    "dinov2": lambda: DinoEmbedder("facebook/dinov2-base"),
}
DEFAULT_MODEL = "fashion_siglip"


def load(key=DEFAULT_MODEL):
    if key not in MODELS:
        raise SystemExit("unknown model %r, choose from %s" % (key, ", ".join(MODELS)))
    return MODELS[key]()


def embed_all(embedder, images, batch=64):
    out = [embedder.embed(images[i:i + batch]) for i in range(0, len(images), batch)]
    return torch.cat(out) if out else torch.zeros(0)


# 零樣本分類：商品目錄裡常混進收據、洗標，這些圖會污染搜尋結果。
# 用文字提示把每張圖分類，只留商品照。（尺寸卡、包裝盒在實際資料裡多半是商品主圖，不排除。）
KINDS = {
    "product": [
        "a photo of a handbag", "a photo of clothing", "a photo of shoes", "a photo of a scarf",
        "a photo of jewelry", "a photo of a belt", "a photo of a wallet", "a photo of a person wearing clothes",
        "a close-up photo of leather", "a photo of a bracelet",
    ],
    "receipt": ["a scanned receipt", "an invoice document with a table of text", "a printed paper document"],
    "label": ["a clothing care label with washing symbols", "a fabric tag with printed text", "a hang tag"],
    "text_card": ["a white card with size measurements text", "text on a white background", "a size chart"],
    "box": ["an empty orange gift box", "a shopping bag", "a dust bag"],
}
EXCLUDE_KINDS = ("receipt", "label")


def classify_kinds(embedder, emb):
    prompts, owner = [], []
    for kind, ps in KINDS.items():
        prompts += ps
        owner += [kind] * len(ps)
    text = embedder.embed_text(prompts)
    best = (emb.to(text.device) @ text.T).argmax(dim=1).cpu().tolist()
    return [owner[b] for b in best]
