"""FastAPI 伺服器：網頁 + 搜尋 API。

    python -m searchdemo.server [--model fashion_siglip] [--no-detector] [--port 8000]
"""
import argparse
import logging
import os

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import UnidentifiedImageError

from .config import IMAGES, ROOT
from .pipeline import Searcher, open_image

MAX_UPLOAD = 15 * 1024 * 1024


def create_app(searcher):
    app = FastAPI(title="Fashion Image Search Demo")

    @app.get("/api/status")
    def status():
        return searcher.status()

    @app.post("/api/search")
    def search(file: UploadFile = File(...), detect: bool = True):
        raw = file.file.read(MAX_UPLOAD + 1)
        if len(raw) > MAX_UPLOAD:
            raise HTTPException(413, "圖片太大（上限 15 MB）")
        try:
            im = open_image(raw)
        except (UnidentifiedImageError, OSError):
            raise HTTPException(400, "無法讀取圖片") from None
        return searcher.search(im, detect=detect)

    app.mount("/catalog", StaticFiles(directory=IMAGES), name="catalog")
    app.mount("/", StaticFiles(directory=os.path.join(ROOT, "static"), html=True), name="static")
    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="fashion_siglip")
    ap.add_argument("--no-detector", action="store_true", help="不載入 Grounding DINO（省 VRAM，只搜整張）")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    import uvicorn
    searcher = Searcher(args.model, use_detector=not args.no_detector)
    logging.info("ready: %s", searcher.status())
    uvicorn.run(create_app(searcher), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
