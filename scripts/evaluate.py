"""模型比較（代理測試）。

挑出有 2 張以上圖片的款式，每款隨機拿一張當查詢，看同款的其他圖能不能排進前 K 名。
查詢圖本身、以及和它位元組完全相同的副本，會從結果裡排除（否則等於作弊）。

    python scripts/evaluate.py --models fashion_siglip clip_b32 dinov2 --queries 2000
"""
import argparse
import collections
import hashlib
import os
import random

import _common  # noqa: F401
import numpy as np

from searchdemo import embedder as E
from searchdemo.config import IMAGES, index_path
from searchdemo.index import Index, load_catalog

KS = (1, 5, 10)


def file_md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def get_index(model_key, catalog):
    path = index_path(model_key)
    if os.path.exists(path):
        idx = Index.load(path)
        if idx.model_key == model_key:
            return idx
    from build_index import compute_embeddings
    _, ids, emb = compute_embeddings(model_key, catalog)
    idx = Index(ids, emb, model_key)
    idx.save(path)
    idx.catalog = catalog
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=[E.DEFAULT_MODEL], choices=list(E.MODELS))
    ap.add_argument("--queries", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    catalog = load_catalog()
    groups = collections.defaultdict(list)
    for img_id, row in catalog.items():
        groups[row.get("group") or img_id].append(img_id)
    multi = sorted(g for g, ids in groups.items() if len(ids) >= 2)
    rng = random.Random(args.seed)
    rng.shuffle(multi)
    queries = [(g, rng.choice(groups[g])) for g in multi[:args.queries]]
    print("catalog %d images, %d groups, %d groups with >=2 images, %d queries"
          % (len(catalog), len(groups), len(multi), len(queries)))

    md5 = {}
    rows = []
    for key in args.models:
        idx = get_index(key, catalog)
        pos = {img_id: i for i, img_id in enumerate(idx.ids)}
        hits = collections.Counter()
        for g, q in queries:
            if q not in pos:
                continue
            qh = md5.setdefault(q, file_md5(os.path.join(IMAGES, catalog[q]["file"])))
            dup = {o for o in groups[g] if o != q and
                   md5.setdefault(o, file_md5(os.path.join(IMAGES, catalog[o]["file"]))) == qh}
            if len(dup) == len(groups[g]) - 1:
                continue  # 同款只剩完全相同的副本，沒有可比的正解
            res = idx.search(idx.emb[pos[q]].astype(np.float32), top_k=max(KS), exclude_ids={q} | dup)
            got = [r["group"] for r in res]
            for k in KS:
                hits[k] += g in got[:k]
            hits["n"] += 1
        n = max(1, hits["n"])
        rows.append((key, hits["n"]) + tuple(100.0 * hits[k] / n for k in KS))

    print()
    print("| model | queries | " + " | ".join("top-%d" % k for k in KS) + " |")
    print("|---|---|" + "---|" * len(KS))
    for r in rows:
        print("| %s | %d | " % r[:2] + " | ".join("%.1f%%" % v for v in r[2:]) + " |")


if __name__ == "__main__":
    main()
