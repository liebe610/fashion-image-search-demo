"""把 data/catalog.jsonl 的圖片算成向量，存成 data/index/<model>.npz。

    python scripts/build_index.py                      # fashion_siglip
    python scripts/build_index.py --filter-kinds        # 先用零樣本分類排除收據、洗標
"""
import argparse
import collections
import os
import time

import _common  # noqa: F401
import numpy as np
from PIL import Image

from searchdemo import embedder as E
from searchdemo.config import IMAGES, index_path
from searchdemo.index import Index, load_catalog


def compute_embeddings(model_key, catalog, batch=64):
    emb_model = E.load(model_key)
    ids, embs, buf, buf_ids = [], [], [], []
    t0 = time.time()

    def flush():
        if buf:
            embs.append(emb_model.embed(buf).cpu().numpy().astype(np.float16))
            ids.extend(buf_ids)
            buf.clear()
            buf_ids.clear()

    for n, (img_id, row) in enumerate(catalog.items(), 1):
        try:
            with Image.open(os.path.join(IMAGES, row["file"])) as f:
                buf.append(f.convert("RGB"))
            buf_ids.append(img_id)
        except OSError as e:
            print("skip", img_id, e)
        if len(buf) >= batch:
            flush()
        if n % 2000 == 0:
            print("%s: %d/%d (%.0fs)" % (model_key, n, len(catalog), time.time() - t0), flush=True)
    flush()
    return emb_model, ids, np.concatenate(embs) if embs else np.zeros((0, 1), np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=E.DEFAULT_MODEL, choices=list(E.MODELS))
    ap.add_argument("--filter-kinds", action="store_true", help="排除收據、洗標等非商品照（需要有文字編碼器的模型）")
    args = ap.parse_args()

    catalog = load_catalog()
    emb_model, ids, emb = compute_embeddings(args.model, catalog)
    if args.filter_kinds:
        import torch
        kinds = E.classify_kinds(emb_model, torch.from_numpy(emb.astype(np.float32)))
        print("kinds:", dict(collections.Counter(kinds)))
        keep = np.array([k not in E.EXCLUDE_KINDS for k in kinds], dtype=bool)
        ids, emb = [i for i, k in zip(ids, keep) if k], emb[keep]
    Index(ids, emb, args.model).save(index_path(args.model))
    print("index saved: %d images -> %s" % (len(ids), index_path(args.model)))


if __name__ == "__main__":
    main()
