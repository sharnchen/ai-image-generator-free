# AI Image Generator — V2.0

[正式網站](https://sharnchen.github.io/ai-image-generator-free/) · [自動生圖工作台](https://ai-image-generator-free.liesharn.workers.dev/session) · [Worker Health](https://ai-image-generator-free.liesharn.workers.dev/health)

## V2.0 全自動付費 Colab
- 既有 OAuth Session、prompt=none 與 Refresh Token 自動續期。使用配置中的付費 Google 帳號，首次授權後毋須手動登入 Colab Notebook；Google 授權撤銷／到期仍須重新授權。
- GitHub Pages 直接切換至同源的安全 Worker 工作台。輸入 Prompt、GPU / RAM、解析度、Steps、Seed，按「開始自動生圖」。預設優先 L4，僅選擇 Google 回報可用之 RAM 規格（不自動升級 GPU）；768×1280、9 steps、Seed 42，可選 T4 或 A100。自動檢查 MCP 工具清單，檢查失敗不申請 GPU。
- Cloudflare Workflows 與 D1 持久化任務：驗證 Pro/Pro+、所選 GPU 與 RAM 資格；建立專屬 Colab Runtime、使用官方 Colab MCP 建立 Jupyter session 並執行 Z-Image-Turbo；以唯一任務與 execution ID 防止重複提交。沿用 Notebook 的 Transformer／Text Encoder NF4 量化，T4 使用 FP32 計算，L4／A100 使用原生 BF16，檢查 NaN/Inf latent 與近黑圖。
- 優先從配置的 Drive 模型資料夾讀取完整官方格式權重。透過限定本任務、本模型檔案的下載能力存取，Google OAuth 憑證不交給 Colab kernel。若資料夾不完整則從公開 Hugging Face 官方模型下載至此次 Runtime，不改寫 Drive 模型。
- 生成的 PNG 經 Worker 驗證後存入使用者 Google Drive 根目錄，以私有檔案回傳至網站。完成、失敗或取消均嘗試清理本工作建立的 Runtime，並確認已刪除；未能確認清理時阻止新任務，提供重試。
- 關閉頁面時已提交的 Workflow 仍會繼續。重新開啟即可查看活動任務及最近結果。
- 按下生圖代表同意消耗既有付費 Compute Units，網站不購買額度。Google subscription API 不提供 Compute Units 餘額，請先確認正數餘額。免費帳號不會申請遠端 GPU；實際 GPU 容量仍由 Google 決定。
- Worker 程式：`worker-v2.mjs`。部署需 Cloudflare D1 `OAUTH_DB`、Workflows `GENERATE_WORKFLOW`（`ImageGenerationWorkflow`）、既有 OAuth client/config/Secret、授權帳號及模型資料夾等 bindings。沒有私人憑證放進公開 repository。
- 已驗證：JS/Python 語法、模擬成功與失敗/清理流程、實際 Cloudflare Workflow 與 D1 無 GPU 自我測試、正式網站登入及 Refresh Token 自動更新、Google 實際回報 Pro 方案、MCP 可用以及 T4/L4/A100 資格。真實付費 GPU 推論及 PNG 回傳待首筆使用者提交驗證。

---

## 歷史版本（V1.3 及以前）

# AI Image Generator Free — V1.3

[網站](https://sharnchen.github.io/ai-image-generator-free/) · [開啟 V1.2.1 T4 Colab Notebook](https://colab.research.google.com/github/sharnchen/ai-image-generator-free/blob/main/AI_Image_Generator_Free_v1_2.ipynb)

## 本機私人控制台（付費 Colab）

公開 GitHub Pages 只提供入口，不接收登入憑證或代送 GPU 任務。請在跑控制台的同一台電腦開啟 http://127.0.0.1:8765/ 。

1. 安裝 `requirements.txt` 及官方 `google-colab-cli`，確認 `colab --auth=oauth2 whoami` 是 `liesharn@gmail.com` 且 `colab --auth=oauth2 usage` 的餘額為正。CLI 執行檔須在 PATH 或 `~/.local/bin/colab`。
2. 使用自己的 Google Cloud 專案，啟用 Google Drive API 與 Colab API，並將 Desktop OAuth client 存成不提交的 `client_secret.json`。CLI 的內建 OAuth client 和本控制台使用的 REST API 不互相替代。
3. 執行 `python app.py auth`，選擇 `liesharn@gmail.com`。現有的同帳號授權會優先重用。可用 `IMAGEGEN_GOOGLE_ACCOUNT` 設定自己的指定帳號，並讓 CLI 使用同一帳號。
4. 執行 `IMAGEGEN_ENABLE_PAID=1 python app.py serve`。輸入有讀取權限的 Z-Image-Turbo 模型資料夾 ID、Prompt 與 GPU，確認本次可能扣點後送出。正式 submission 預設關閉，不會自動換卡或重建失去的 GPU。

`IMAGEGEN_DEMO=1 python app.py serve` 提供不使用 Google、不扣點、不產圖的測試。實際通過 Drive 驗證、GPU 推論及釋放均須獨立確認。

## V1.3 發布說明

- [Google 授權及 Notebook 管理](https://ai-image-generator-free.liesharn.workers.dev/session)：首次 OAuth offline 授權後，使用 HttpOnly / Secure / SameSite=Lax Cookie 對應 D1 Session。
- Google Token 以 AES-GCM 加密保存；Session ID 以 SHA-256 雜湊後保存，金鑰透過 HKDF 與現有 Secret 衍生。更換 Google Client Secret 將使舊 Session 失效。
- Access Token 到期前自動更新；提供手動 Refresh 測試、API 連線檢查、Notebook 查詢／部署、登出。登出刪除本 Session，Google 授權撤銷可從 Google 帳號管理執行。
- Session 最長 30 天；Google OAuth Testing 模式的 Refresh Token 通常 7 天到期。只有首次登入或授權／Session 失效等情況需重新登入。
- Google OAuth 與 Colab 網頁登入仍獨立；Notebook 啟動連結帶入帳號提示，但使用者須確認 Colab 帳號。免費運算仍須在 Notebook 內操作。
- V1.3 程式已部署，尚待真實帳號授權、Cookie 持久化及 Refresh Token 更新端到端驗證。未修改既有 Notebook 或共用權限。

## V1.2.6 發布說明

- 網站整合 [自動部署 Notebook](https://ai-image-generator-free.liesharn.workers.dev/deploy/notebook?v=126) 及 OAuth 連線測試。
- 已部署副本的 Colab 網址可在網站上保存於本機瀏覽器，不將私人 Drive 檔案 ID 提交至公開 GitHub。
- Worker 先驗證短效簽章表單，再提供 Google OAuth 登入連結；上傳固定 V1.2 Notebook，驗證讀回內容。相同版本重用，不覆蓋既有檔案。
- Notebook 自身仍為 V1.2；實際 T4 推論尚待測試。未變更共用權限，不保存 Refresh Token。

## 免費版：Colab Notebook（V1.2.1 T4）
公開網站直接檢查 Cloudflare Worker Health API，可開啟 OAuth/Colab/Drive 真實連線測試。免費 Runtime 的生圖必須在 Colab Notebook 內互動操作，不從外部網站遙控 GPU，不自動切換帳號規避限制。使用者自行選擇 T4、授權 Drive、確認下載容量、執行生圖並在完成後手動刪除 Runtime。

- 模型：Tongyi-MAI/Z-Image-Turbo；預設 512×768、9 steps、guidance 0。Transformer 與 Qwen3 Text Encoder 分別以 bitsandbytes NF4 低記憶體載入；T4 預設 FP32 計算（FP16 為實驗選項）。Google Drive 原始模型不變，Colab SSD 暫存可選。
- 路徑：/content/drive/MyDrive/AI_Models/HuggingFace/Z-Image-Turbo
- 權重：檢查官方檔案清單與大小；確認容量後才補齊。完整模型可能超過免費 Drive 空間。
- 結果：Drive 的 AI_Models/Outputs/Z-Image-Turbo；PNG 與參數 JSON。
- 進度：Notebook 顯示實際推論步數、時間、系統 RAM、VRAM、峰值 GPU 記憶體，並檢查非有限 latent。Notebook JSON 與 Python 語法已檢查；實際 Colab T4 模型載入、依賴相容性及生圖尚待驗證。已保存至 Drive 的舊 Notebook 不會自動更新，請從 GitHub 重新開啟。
- Cloudflare Worker 不把 Token 回傳 GitHub Pages；不持久化 Refresh Token。公開模型通常不需 HF_TOKEN。

## 官方規範
https://research.google.com/colaboratory/faq.html
https://developers.google.com/colab/api/reference/rest
https://huggingface.co/docs/diffusers/api/pipelines/z_image

## 歷史本機試用
以下為 V1.0 的歷史本機試用說明；僅在具備適用的 Colab 付費方案及正數 Compute Units 或其他明確允許的環境時使用遠端生圖控制端。免費版請使用 V1.2 Notebook，不使用本機遠端控制端生圖。

# AI Image Generator Free

獨立試用專案，不修改原 ai-image-generator。GitHub Pages 只能執行靜態網頁；公開頁提供不耗 GPU 的介面示範，真實生圖請啟動本機 Python 控制端，禁止把 Google OAuth 憑證或 HF_TOKEN 放進公開網站。

## 本機試用（Windows / WSL）
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
IMAGEGEN_DEMO=1 python app.py serve
```
PowerShell 使用 .\.venv\Scripts\Activate.ps1 與 $env:IMAGEGEN_DEMO='1'。開啟 http://127.0.0.1:8765 。模擬不會連線 Google 或生成圖片。

## 真實 Colab 測試
1. 在 Google Cloud Console 啟用 Colab API 和 Drive API，確認帳號 API 資格；OAuth Desktop client 的 JSON 存成 client_secret.json（不得提交 GitHub）。
2. OAuth consent screen 加入要使用的新 Google 帳號（External / Testing 通常 refresh token 七天到期）。
3. 停止服務、清除 IMAGEGEN_DEMO，執行 python app.py auth，選擇 Google 帳號。
4. 執行 python app.py serve，開啟本機網頁，輸入已授權的 Drive 模型資料夾 ID/URL（完整 Diffusers Z-Image-Turbo 格式）。
5. 選擇 GPU（預設 T4，不自動升級；預設解析度 768×1280（寬×高））、輸入 Prompt，送出生圖任務。可能消耗 Compute Units；使用政策與配額仍適用。
6. 生成圖片保存本機 outputs/；模型卸載且 Runtime 刪除確認後才顯示完成。刪除未確認則執行 python app.py cleanup，並至 Colab 確認。

模型需含 model_index.json、transformer、text_encoder、tokenizer、vae、scheduler。已有權重不需 HF_TOKEN；新帳號必須有讀取權限。若需初始化，pip install huggingface_hub google-api-python-client，執行 python prepare_drive.py（會建立新資料夾、消耗磁碟與網路）。HF_TOKEN 僅用本機環境變數，不提交。也可用 --local-model /path/to/model。

## 狀態與限制
V1.0 使用本機後端與官方 API，真實 OAuth、GPU、Jupyter、Drive 大檔下載及復原尚未實測。暫時斷線查詢原 Runtime；確認回收後最多重試三次，非無限重啟或防止 Colab 資源回收。公開頁不呼叫真實 GPU。尚未部署雲端控制端；GitHub Pages 需設定啟用。這不是免費 GPU 保證。

官方文件：https://developers.google.com/colab/api/reference/rest 、https://huggingface.co/docs/diffusers/api/pipelines/z_image
