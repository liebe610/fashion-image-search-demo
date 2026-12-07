import io
import logging
import threading
import time

from PIL import Image, ImageOps

from . import embedder as E
from .config import index_path
from .index import Index

log = logging.getLogger("searchdemo")


def open_image(raw, max_side=1024):
    im = Image.open(io.BytesIO(raw))
    im = ImageOps.exif_transpose(im).convert("RGB")  # 手機照片常帶 EXIF 旋轉
    im.thumbnail((max_side, max_side))
    return im


class Searcher:
    def __init__(self, model_key=E.DEFAULT_MODEL, use_detector=True, top_k=12):
        self.index = Index.load(index_path(model_key))
        self.model_key = self.index.model_key or model_key
        self.embedder = E.load(self.model_key)
        self.detector = None
        if use_detector:
            try:
                from .detector import Detector
                self.detector = Detector()
            except Exception:  # noqa: BLE001  偵測模型載不起來時仍可搜整張
                log.exception("detector load failed; full-image search only")
        self.top_k = top_k
        self.lock = threading.Lock()  # GPU 推論一次只跑一張

    def status(self):
        return {"model": self.model_key, "device": E.DEVICE, "index_count": len(self.index),
                "detector": self.detector is not None}

    def search(self, im, detect=True):
        """回傳 {items:[{label, box(0～1 比例), results}], timing_ms}。"""
        t0 = time.perf_counter()
        w, h = im.size
        with self.lock:
            dets = []
            if detect and self.detector is not None:
                try:
                    dets = self.detector.detect(im)
                except Exception:  # noqa: BLE001
                    log.exception("detect failed; fall back to full image")
            t1 = time.perf_counter()
            if not dets:
                dets = [{"label": "整張", "box": [0, 0, w, h]}]
            crops = [im.crop(tuple(int(round(v)) for v in d["box"])) for d in dets]
            embs = self.embedder.embed(crops)
            t2 = time.perf_counter()
            items = []
            for d, q in zip(dets, embs):
                b = d["box"]
                items.append({
                    "label": d["label"],
                    "box": [round(b[0] / w, 4), round(b[1] / h, 4), round(b[2] / w, 4), round(b[3] / h, 4)],
                    "results": self.index.search(q, self.top_k),
                })
            t3 = time.perf_counter()
        return {"items": items, "timing_ms": {
            "detect": round((t1 - t0) * 1000), "embed": round((t2 - t1) * 1000), "search": round((t3 - t2) * 1000)}}
