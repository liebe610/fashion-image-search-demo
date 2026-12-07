"""向量索引：幾萬張圖用一次矩陣乘法（暴力搜尋）就夠快，不需要 FAISS。"""
import json
import os

import numpy as np
import torch

from .config import CATALOG
from .embedder import DEVICE


def load_catalog(path=CATALOG):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows[str(r["id"])] = r
    return rows


class Index:
    def __init__(self, ids=None, emb=None, model_key=""):
        self.ids = list(ids or [])
        self.emb = emb if emb is not None else np.zeros((0, 1), dtype=np.float16)
        self.model_key = model_key
        self.catalog = {}
        self._dev = None

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp.npz"
        np.savez(tmp, ids=np.array(self.ids, dtype=str), emb=self.emb.astype(np.float16),
                 model_key=np.array(self.model_key))
        os.replace(tmp, path)  # 寫完再換名，避免中斷時留下半個索引

    @classmethod
    def load(cls, path, catalog_path=CATALOG):
        z = np.load(path, allow_pickle=False)
        idx = cls([str(i) for i in z["ids"]], z["emb"], str(z["model_key"]))
        idx.catalog = load_catalog(catalog_path)
        return idx

    def __len__(self):
        return len(self.ids)

    def scores(self, q):
        if self._dev is None:
            t = torch.from_numpy(self.emb).to(DEVICE)
            self._dev = t if DEVICE == "cuda" else t.float()
        q = torch.as_tensor(q).to(self._dev.device, self._dev.dtype).reshape(-1)
        return (self._dev @ q).float().cpu().numpy()

    def search(self, q, top_k=12, exclude_ids=()):
        """依「同款」(group) 合併：同一款的多張圖只留分數最高的一張。"""
        s = self.scores(q)
        out, seen = [], set()
        for i in np.argsort(-s):
            img_id = self.ids[i]
            if img_id in exclude_ids:
                continue
            row = self.catalog.get(img_id, {})
            group = row.get("group") or img_id
            if group in seen:
                continue
            seen.add(group)
            out.append({
                "id": img_id, "group": group, "name": row.get("name", ""), "category": row.get("category", ""),
                "image": "/catalog/" + row.get("file", img_id + ".jpg"), "score": round(float(s[i]), 4),
            })
            if len(out) >= top_k:
                break
        return out
