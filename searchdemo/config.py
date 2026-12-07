import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.environ.get("SEARCHDEMO_DATA", os.path.join(ROOT, "data"))
IMAGES = os.path.join(DATA, "images")          # 商品圖：<id>.jpg
CATALOG = os.path.join(DATA, "catalog.jsonl")  # 每行 {"id","file","group","name","category"}
INDEX_DIR = os.path.join(DATA, "index")


def index_path(model_key):
    return os.path.join(INDEX_DIR, "%s.npz" % model_key)
