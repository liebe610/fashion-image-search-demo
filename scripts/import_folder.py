"""用自己的商品照建目錄。檔名以「款號」開頭，款號與後綴用底線分隔：

    AB123_1.jpg、AB123_2.jpg、CD456.jpg   →  AB123 有兩張、CD456 一張

    python scripts/import_folder.py D:/my_photos
"""
import argparse
import json
import os

import _common  # noqa: F401
from PIL import Image, ImageOps

from searchdemo.config import CATALOG, IMAGES

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--max-side", type=int, default=512)
    args = ap.parse_args()
    os.makedirs(IMAGES, exist_ok=True)
    n = 0
    with open(CATALOG, "w", encoding="utf-8") as cat:
        for name in sorted(os.listdir(args.folder)):
            base, ext = os.path.splitext(name)
            if ext.lower() not in EXTS:
                continue
            try:
                with Image.open(os.path.join(args.folder, name)) as f:
                    im = ImageOps.exif_transpose(f).convert("RGB")
            except OSError as e:
                print("skip", name, e)
                continue
            im.thumbnail((args.max_side, args.max_side))
            img_id = "%06d" % n
            im.save(os.path.join(IMAGES, img_id + ".jpg"), "JPEG", quality=90)
            group = base.split("_")[0]
            cat.write(json.dumps({"id": img_id, "file": img_id + ".jpg", "group": group, "name": group,
                                  "category": ""}, ensure_ascii=False) + "\n")
            n += 1
    print("done: %d images -> %s" % (n, CATALOG))


if __name__ == "__main__":
    main()
