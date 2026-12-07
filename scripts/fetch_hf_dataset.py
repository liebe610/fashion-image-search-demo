"""從 Hugging Face 下載公開服飾資料集，存成 data/images/*.jpg + data/catalog.jsonl。

group 欄位代表「同一款」：同 group 的多張圖（不同角度、不同模特兒）在評測時互為正解，
搜尋結果也會依 group 合併。資料集沒有 group 欄位時，每張圖自成一款。

    python scripts/fetch_hf_dataset.py --limit 20000
"""
import argparse
import io
import json
import os

import _common  # noqa: F401
from PIL import Image

from searchdemo.config import CATALOG, IMAGES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="Marqo/deepfashion-inshop")
    ap.add_argument("--split", default="data")
    ap.add_argument("--image-col", default="image")
    ap.add_argument("--group-col", default="item_ID")
    ap.add_argument("--name-col", default="text")
    ap.add_argument("--category-col", default="category1")
    ap.add_argument("--limit", type=int, default=20000)
    ap.add_argument("--max-side", type=int, default=512)
    args = ap.parse_args()

    from datasets import load_dataset
    ds = load_dataset(args.dataset, split=args.split, streaming=True)
    os.makedirs(IMAGES, exist_ok=True)
    n = 0
    with open(CATALOG, "w", encoding="utf-8") as cat:
        for row in ds:
            im = row[args.image_col]
            if not isinstance(im, Image.Image):
                im = Image.open(io.BytesIO(im["bytes"]))
            im = im.convert("RGB")
            im.thumbnail((args.max_side, args.max_side))
            img_id = "%06d" % n
            fname = img_id + ".jpg"
            im.save(os.path.join(IMAGES, fname), "JPEG", quality=90)
            rec = {
                "id": img_id, "file": fname,
                "group": str(row.get(args.group_col) or img_id),
                "name": str(row.get(args.name_col) or "")[:120],
                "category": str(row.get(args.category_col) or ""),
            }
            cat.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
            if n % 1000 == 0:
                print("saved", n, flush=True)
            if n >= args.limit:
                break
    print("done: %d images -> %s" % (n, CATALOG))


if __name__ == "__main__":
    main()
