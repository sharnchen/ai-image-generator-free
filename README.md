# AI Image Generator Free — Colab API V1.0 Trial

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
5. 選擇 GPU（預設 L4，不自動升級）、輸入 Prompt，送出生圖任務。可能消耗 Compute Units；使用政策與配額仍適用。
6. 生成圖片保存本機 outputs/；模型卸載且 Runtime 刪除確認後才顯示完成。刪除未確認則執行 python app.py cleanup，並至 Colab 確認。

模型需含 model_index.json、transformer、text_encoder、tokenizer、vae、scheduler。已有權重不需 HF_TOKEN；新帳號必須有讀取權限。若需初始化，pip install huggingface_hub google-api-python-client，執行 python prepare_drive.py（會建立新資料夾、消耗磁碟與網路）。HF_TOKEN 僅用本機環境變數，不提交。也可用 --local-model /path/to/model。

## 狀態與限制
V1.0 使用本機後端與官方 API，真實 OAuth、GPU、Jupyter、Drive 大檔下載及復原尚未實測。暫時斷線查詢原 Runtime；確認回收後最多重試三次，非無限重啟或防止 Colab 資源回收。公開頁不呼叫真實 GPU。尚未部署雲端控制端；GitHub Pages 需設定啟用。這不是免費 GPU 保證。

官方文件：https://developers.google.com/colab/api/reference/rest 、https://huggingface.co/docs/diffusers/api/pipelines/z_image
