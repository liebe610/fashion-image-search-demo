# 以圖搜圖：拍一張衣服，找出同款商品

店員拍一張客人手上的衣服（或貼一張 IG 穿搭照），系統從商品目錄裡找出同款，點一下就能查價和庫存。

這個 repo 是我在一間服飾零售公司實作的內部功能的**公開展示版**：拿掉公司系統與資料，換成公開資料集，演算法與前端互動保持一致，單機就能跑起來。

完整的開發過程（為什麼做、怎麼設計、踩過的坑）：[docs/WRITEUP.md](docs/WRITEUP.md)

---

## 1. 為什麼做

門市商品目錄約 5 萬張商品圖。原本的查價頁只能打貨號或關鍵字，手上只有實物或照片、不知道貨號時就查不到。

現場員工常遇到客人只貼一張圖來問商品、不說是哪一款，所以想要能直接用照片查詢。

目標：**一張照片 → 幾秒內列出最像的幾款**，再接回原本的查價流程。

## 2. 架構

### 正式環境

門市電腦連不到辦公室裡有 GPU 的工作站，主機（共用虛擬主機）又跑不動模型，所以用主機當「工作佇列」中轉：

```
門市瀏覽器 ──上傳照片──▶ 主機 API（PHP）──寫入──▶ 工作佇列 (MySQL)
     ▲                                                │
     │  每秒查一次結果                                  │  GPU worker 每 1.5 秒來領工作
     └──────────────── 主機 API ◀──回寫結果── 工作站 (RTX GPU, Python)
```

- worker 主動往外連（只需要對外 HTTPS），不需要在辦公室開任何對外的連接埠。
- worker 用 token 驗證身分；頁面端的動作則檢查後台登入。
- 工作 90 秒逾時、worker 20 秒沒心跳就顯示「離線」，店員知道要改用關鍵字查。
- 每天凌晨同步新上架的圖、移除已刪除的圖；關機錯過時，下次開機先補做。

### 這個 demo

把佇列拿掉，搜尋直接在同一個 FastAPI 行程裡做：

```
瀏覽器（縮圖到 1024px）─POST /api/search─▶ FastAPI
                                             ├─ Grounding DINO：有人物 → 切出每件服飾
                                             ├─ fashionSigLIP：每塊算 768 維向量
                                             └─ 和索引做內積，依「同款」合併取前 12 名
```

| 檔案 | 內容 |
|---|---|
| `searchdemo/embedder.py` | 四個候選模型的共用介面、零樣本分類（排除收據與洗標） |
| `searchdemo/detector.py` | 穿搭照切割：人物框、服飾框篩選、左右鞋合併 |
| `searchdemo/index.py` | numpy 向量索引，依款式合併結果 |
| `searchdemo/server.py` | API 與網頁 |
| `scripts/evaluate.py` | 模型比較（代理測試） |
| `static/` | 前端：拖放、拍照、Ctrl+V 貼上，框選結果與分區顯示 |

## 3. 模型怎麼選：先量再決定

一開始不確定通用模型（CLIP）夠不夠用，所以先做一輪評測再開發（P0）。

**方法（代理測試）**：目錄裡同一款通常有好幾張圖（不同角度、模特兒）。挑出有 2 張以上圖的款式，每款拿一張當查詢，看同款的其他圖能不能排進前 K 名。查詢圖本身、以及位元組完全相同的副本要排除，不然等於作弊。

**正式目錄的結果**（48,770 張，2,000 款查詢，前 5 名命中率）：

| 模型 | 前 5 名命中 |
|---|---|
| **Marqo fashionSigLIP** | **50.0%**（前 1 名 34.5%，前 10 名 56.1%） |
| SigLIP SO400M | 46.6% |
| DINOv2-base | 約 36% |
| CLIP ViT-B/32 | 約 36% |

選 fashionSigLIP：專門在服飾資料上訓練、比大一號的 SO400M 還準，而且向量只有 768 維，推論也快。

用公開資料集重現評測：`python scripts/evaluate.py --models fashion_siglip siglip_so400m clip_b32 dinov2`

失敗的查詢多半是：查詢圖只拍到細節或吊牌、同款不同色（在目錄裡是不同貨號）、同品牌的相似款。另外試過「先限定品牌再搜」，只多 4～6 個百分點。

## 4. 踩過的坑

**① 穿搭照會比對到「場景」**
整張模特兒照拿去搜，前幾名都是「同一面牆、同一個模特兒」的其他穿搭照，而不是那件衣服。
→ 先用 Grounding DINO（文字提示的零樣本偵測）找出主要人物，只保留人物框內 70% 以上的服飾框，各自裁切後分別搜尋。背景衣架上的衣服因為不在人物身上，自然被濾掉。
→ 附帶處理：左右鞋常被分開框，要合併；外套和內搭常被框成幾乎同一塊，重疊太高就只留一個。這段邏輯是純幾何，抽成 `select_garments()` 並寫了單元測試（`tests/`）。

**② 商品目錄裡混了收據和洗標照片**
上架時有人把進貨單據、洗標特寫也傳成商品圖，搜尋結果裡會冒出這些圖。
→ 用同一個 fashionSigLIP 的文字編碼器做零樣本分類（「a scanned receipt」「a clothing care label…」等提示），只排除收據和洗標。「尺寸文字卡」「包裝盒」兩類看抽樣拼圖，大多其實是商品主圖，所以不排除。（`build_index.py --filter-kinds`）

**③ 縮圖不能拿來算向量**
主機的縮圖網址只有約 59×80 像素，細節都不見了，不能拿來算向量，要抓原圖（全量 48,770 張、4 條連線約 3.5 小時）。

**④ 「同款不同尺寸」要合併**
貨號是 `AB123-36`、`AB123-38` 這種「款號-尺寸」，同一款會佔滿前幾名。結果依款號合併，同款只留分數最高的一張（demo 裡對應 `group` 欄位）。

**⑤ 手機照片方向**
手機照片的方向寫在 EXIF，不處理的話直立照會變橫的，偵測和向量都會變差 → `ImageOps.exif_transpose`。前端上傳前先縮到 1024px，減少上傳量。

**⑥ 不需要向量資料庫**
5 萬筆 768 維向量用 float16 存約 75 MB，GPU 上一次矩陣乘法就算完。先用最簡單的做法，等真的慢了再上 FAISS。

## 5. 執行

需要 Python 3.10+。有 NVIDIA GPU 會快很多；只用 CPU 也能跑，但一次搜尋要幾秒。

```bash
python -m venv .venv && .venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124   # 依自己的 CUDA 版本；CPU 版直接 pip install torch
pip install -r requirements.txt

python scripts/fetch_hf_dataset.py --limit 20000         # 下載公開資料集（DeepFashion In-shop，限非商業研究用途）
python scripts/build_index.py                            # 建索引（第一次會下載模型）
python -m searchdemo.server                              # 開 http://127.0.0.1:8000
```

- 不想載入偵測模型（省 VRAM、啟動較快）：`python -m searchdemo.server --no-detector`
- 用自己的照片：`python scripts/import_folder.py <資料夾>`（檔名以款號開頭，如 `AB123_1.jpg`）
- 比較模型：`python scripts/evaluate.py --models fashion_siglip clip_b32 dinov2`
- 單元測試：`python -m pytest tests`

## 6. 還沒做的

- 外套和內搭常被框成同一塊，內搭目前無法單獨搜尋。
- 新品要等每天凌晨同步後才搜得到（正式環境）。
- 實拍照（門市現場拍的）的命中率還沒有系統性地量過，只有代理測試的數字。
