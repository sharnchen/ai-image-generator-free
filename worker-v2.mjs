import { WorkflowEntrypoint } from 'cloudflare:workers';
const CALLBACK='https://ai-image-generator-free.liesharn.workers.dev/auth/google/callback';
const BASE='https://ai-image-generator-free.liesharn.workers.dev';
const SCOPES='openid https://www.googleapis.com/auth/userinfo.email https://www.googleapis.com/auth/colaboratory https://www.googleapis.com/auth/drive.readonly https://www.googleapis.com/auth/drive.file';
const headers={'Cache-Control':'no-store','Referrer-Policy':'no-referrer','X-Content-Type-Options':'nosniff','Content-Security-Policy':"default-src 'none'; frame-ancestors 'none'"};
function json(body,status=200,extra={}){return new Response(JSON.stringify(body,null,2),{status,headers:{...headers,'Content-Type':'application/json; charset=utf-8',...extra}})}
function b64(b){return btoa(String.fromCharCode(...new Uint8Array(b))).replace(/\+/g,'-').replace(/\//g,'_').replace(/=+$/,'')}
function random(){return b64(crypto.getRandomValues(new Uint8Array(32)))}
const cookieName='__Host-imagegen_oauth';
const clear=cookieName+'=; Path=/; Secure; HttpOnly; SameSite=Lax; Max-Age=0';
function readCookie(req){return (req.headers.get('Cookie')||'').split(';').map(s=>s.trim()).find(s=>s.startsWith(cookieName+'='))?.slice(cookieName.length+1)||''}
function config(e){return {oauth_client:!!e.GOOGLE_CLIENT_ID,oauth_secret:!!e.GOOGLE_CLIENT_SECRET,allowed_account:!!e.ALLOWED_GOOGLE_EMAIL,redirect_uri:!e.GOOGLE_REDIRECT_URI||e.GOOGLE_REDIRECT_URI===CALLBACK,model_folder:!!e.DRIVE_MODEL_FOLDER_ID,output_folder:!!e.DRIVE_OUTPUT_FOLDER_ID,nf4_folder:!!e.DRIVE_NF4_FOLDER_ID,hf_token:!!e.HF_TOKEN}}
function ready(e){const c=config(e);return c.oauth_client&&c.oauth_secret&&c.allowed_account&&c.redirect_uri}
async function check(url,token){try{const r=await fetch(url,{headers:{Authorization:'Bearer '+token},redirect:'manual'});return {ok:r.ok,http_status:r.status}}catch{return {ok:false,error:'network_error'}}}
const NB_CONTENT="{\n  \"nbformat\": 4,\n  \"nbformat_minor\": 5,\n  \"metadata\": {\n    \"colab\": {\n      \"name\": \"AI Image Generator Free V1.2\",\n      \"provenance\": []\n    },\n    \"kernelspec\": {\n      \"display_name\": \"Python 3\",\n      \"language\": \"python\",\n      \"name\": \"python3\"\n    },\n    \"language_info\": {\n      \"name\": \"python\"\n    }\n  },\n  \"cells\": [\n    {\n      \"cell_type\": \"markdown\",\n      \"metadata\": {},\n      \"source\": [\n        \"# AI Image Generator Free — V1.2 (Colab Notebook)\\n\",\n        \"在 Colab Notebook 內操作，請先登入自己的 Google 帳號，選擇 T4 GPU。模型固定存放於 `/content/drive/MyDrive/AI_Models/HuggingFace/Z-Image-Turbo`。首次下載前確認 Drive 剩餘空間；完整權重可能超過免費 Drive 容量。所有步驟由使用者主動執行，不規避 Colab 額度或閒置限制。\"\n      ],\n      \"id\": \"cell-0\"\n    },\n    {\n      \"cell_type\": \"code\",\n      \"execution_count\": null,\n      \"metadata\": {},\n      \"outputs\": [],\n      \"source\": [\n        \"#@title 1. GPU 檢查與掛載 Drive\\n\",\n        \"import torch, os, shutil\\n\",\n        \"from pathlib import Path\\n\",\n        \"from google.colab import drive\\n\",\n        \"assert torch.cuda.is_available(), \\\"請在 Colab 選擇 GPU Runtime 後重新執行。\\\"\\n\",\n        \"print(\\\"GPU:\\\", torch.cuda.get_device_name(0))\\n\",\n        \"print(\\\"VRAM GiB:\\\", round(torch.cuda.get_device_properties(0).total_memory/2**30,2))\\n\",\n        \"drive.mount('/content/drive')\\n\",\n        \"MODEL_DIR = Path('/content/drive/MyDrive/AI_Models/HuggingFace/Z-Image-Turbo')\\n\",\n        \"OUTPUT_DIR = Path('/content/drive/MyDrive/AI_Models/Outputs/Z-Image-Turbo')\\n\",\n        \"MODEL_DIR.mkdir(parents=True, exist_ok=True)\\n\",\n        \"OUTPUT_DIR.mkdir(parents=True, exist_ok=True)\\n\",\n        \"print(\\\"Model:\\\", MODEL_DIR)\"\n      ],\n      \"id\": \"cell-1\"\n    },\n    {\n      \"cell_type\": \"code\",\n      \"execution_count\": null,\n      \"metadata\": {},\n      \"outputs\": [],\n      \"source\": [\n        \"#@title 2. 安裝 Diffusers 相依套件（保留 Colab PyTorch）\\n\",\n        \"import sys, subprocess\\n\",\n        \"subprocess.check_call([sys.executable, '-m','pip','install','-q','diffusers>=0.36.0,<1','transformers>=4.51,<6','accelerate>=1.0,<2','huggingface_hub>=0.34,<3','safetensors'])\\n\",\n        \"print(\\\"安裝完成。若匯入失敗，請依 Colab 提示重新啟動工作階段。\\\")\"\n      ],\n      \"id\": \"cell-2\"\n    },\n    {\n      \"cell_type\": \"code\",\n      \"execution_count\": null,\n      \"metadata\": {},\n      \"outputs\": [],\n      \"source\": [\n        \"#@title 3. 驗證權重及剩餘容量（不下載）\\n\",\n        \"from huggingface_hub import HfApi, snapshot_download\\n\",\n        \"import json\\n\",\n        \"REPO = \\\"Tongyi-MAI/Z-Image-Turbo\\\"\\n\",\n        \"PREFIXES = ('scheduler/','text_encoder/','tokenizer/','transformer/','vae/')\\n\",\n        \"info = HfApi().model_info(REPO, files_metadata=True)\\n\",\n        \"REVISION = info.sha\\n\",\n        \"required = [s for s in info.siblings if s.rfilename == 'model_index.json' or s.rfilename.startswith(PREFIXES)]\\n\",\n        \"assert required and all(s.size is not None for s in required), \\\"無法取得完整檔案大小清單\\\"\\n\",\n        \"missing = [s for s in required if not (MODEL_DIR/s.rfilename).is_file() or (MODEL_DIR/s.rfilename).stat().st_size != s.size]\\n\",\n        \"TOTAL = sum(s.size for s in required)\\n\",\n        \"NEEDED = sum(s.size for s in missing)\\n\",\n        \"print(\\\"Revision:\\\", REVISION)\\n\",\n        \"print(f\\\"完整模型: {TOTAL/10**9:.2f} GB；待下載: {NEEDED/10**9:.2f} GB\\\")\\n\",\n        \"print(\\\"掛載點回報剩餘:\\\", round(shutil.disk_usage(MODEL_DIR).free/10**9,2), \\\"GB（不保證是帳號實際配額）\\\")\\n\",\n        \"print(\\\"請另至 https://drive.google.com/settings/storage 確認實際剩餘容量。\\\")\\n\",\n        \"print(\\\"已存在且大小符合:\\\", len(required)-len(missing), \\\"/\\\",len(required))\\n\",\n        \"\"\n      ],\n      \"id\": \"cell-3\"\n    },\n    {\n      \"cell_type\": \"code\",\n      \"execution_count\": null,\n      \"metadata\": {},\n      \"outputs\": [],\n      \"source\": [\n        \"#@title 4. 首次下載或補齊模型（勾選確認後才下載）\\n\",\n        \"CONFIRM_DRIVE_QUOTA = False #@param {type:\\\"boolean\\\"}\\n\",\n        \"if missing:\\n\",\n        \"    assert CONFIRM_DRIVE_QUOTA, \\\"確認 Google Drive 實際剩餘容量足夠，再勾選並執行此 Cell\\\"\\n\",\n        \"    assert shutil.disk_usage(MODEL_DIR).free >= NEEDED, \\\"掛載點回報空間不足\\\"\\n\",\n        \"    snapshot_download(repo_id=REPO, revision=REVISION, local_dir=str(MODEL_DIR), allow_patterns=[s.rfilename for s in required], max_workers=2)\\n\",\n        \"bad = [s.rfilename for s in required if not (MODEL_DIR/s.rfilename).is_file() or (MODEL_DIR/s.rfilename).stat().st_size != s.size]\\n\",\n        \"assert not bad, f\\\"仍缺少或檔案大小不符: {bad[:10]}\\\"\\n\",\n        \"print(\\\"模型檔案大小檢查通過；未進行逐檔雜湊驗證。\\\")\"\n      ],\n      \"id\": \"cell-4\"\n    },\n    {\n      \"cell_type\": \"code\",\n      \"execution_count\": null,\n      \"metadata\": {},\n      \"outputs\": [],\n      \"source\": [\n        \"#@title 5. 載入 Z-Image-Turbo\\n\",\n        \"import gc, time\\n\",\n        \"import torch\\n\",\n        \"from diffusers import ZImagePipeline\\n\",\n        \"assert torch.cuda.is_available(), \\\"GPU 未連線\\\"\\n\",\n        \"assert (MODEL_DIR/'model_index.json').is_file(), \\\"請先完成模型下載\\\"\\n\",\n        \"if 'pipe' in globals():\\n\",\n        \"    del pipe\\n\",\n        \"    gc.collect()\\n\",\n        \"    torch.cuda.empty_cache()\\n\",\n        \"dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16\\n\",\n        \"print(\\\"dtype:\\\",dtype,\\\"| GPU:\\\",torch.cuda.get_device_name(0))\\n\",\n        \"t0 = time.monotonic()\\n\",\n        \"pipe = ZImagePipeline.from_pretrained(str(MODEL_DIR), torch_dtype=dtype, local_files_only=True, use_safetensors=True)\\n\",\n        \"pipe.enable_model_cpu_offload()\\n\",\n        \"if hasattr(pipe.vae,'enable_tiling'):\\n\",\n        \"    pipe.vae.enable_tiling()\\n\",\n        \"print(f\\\"模型載入完成: {time.monotonic()-t0:.1f}s\\\")\"\n      ],\n      \"id\": \"cell-5\"\n    },\n    {\n      \"cell_type\": \"code\",\n      \"execution_count\": null,\n      \"metadata\": {},\n      \"outputs\": [],\n      \"source\": [\n        \"#@title 6. 輸入 Prompt 及生成（每次只需要重跑此 Cell）\\n\",\n        \"PROMPT = \\\"A scenic mountain lake at sunrise, photorealistic\\\" #@param {type:\\\"string\\\"}\\n\",\n        \"WIDTH = 768 #@param {type:\\\"integer\\\"}\\n\",\n        \"HEIGHT = 1280 #@param {type:\\\"integer\\\"}\\n\",\n        \"STEPS = 9 #@param {type:\\\"integer\\\"}\\n\",\n        \"SEED = 42 #@param {type:\\\"integer\\\"}\\n\",\n        \"import datetime\\n\",\n        \"from IPython.display import display\\n\",\n        \"assert 'pipe' in globals(), \\\"請先執行模型載入 Cell\\\"\\n\",\n        \"assert PROMPT.strip() and 256 <= WIDTH <= 1280 and 256 <= HEIGHT <= 1280 and WIDTH%16==0 and HEIGHT%16==0\\n\",\n        \"assert 1<=STEPS<=12 and 0<=SEED<2**32\\n\",\n        \"t0=time.monotonic()\\n\",\n        \"def step_end(pipeline, i, timestep, kwargs):\\n\",\n        \"    total=getattr(pipeline, 'num_timesteps', STEPS)\\n\",\n        \"    print(f\\\"step {i+1}/{total} | {time.monotonic()-t0:.1f}s | allocated {torch.cuda.memory_allocated()/2**30:.2f} GiB\\\", flush=True)\\n\",\n        \"    return kwargs\\n\",\n        \"with torch.inference_mode():\\n\",\n        \"    image=pipe(prompt=PROMPT,width=WIDTH,height=HEIGHT,num_inference_steps=STEPS,guidance_scale=0.0,generator=torch.Generator(device='cpu').manual_seed(SEED),callback_on_step_end=step_end).images[0]\\n\",\n        \"name=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S_%f')+f'_seed{SEED}'\\n\",\n        \"out=OUTPUT_DIR/(name+'.png')\\n\",\n        \"image.save(out)\\n\",\n        \"(out.with_suffix('.json')).write_text(json.dumps(dict(prompt=PROMPT,width=WIDTH,height=HEIGHT,steps=STEPS,seed=SEED,model=REPO,revision=REVISION,seconds=time.monotonic()-t0),ensure_ascii=False,indent=2))\\n\",\n        \"display(image)\\n\",\n        \"print(\\\"已儲存:\\\",out)\"\n      ],\n      \"id\": \"cell-6\"\n    },\n    {\n      \"cell_type\": \"code\",\n      \"execution_count\": null,\n      \"metadata\": {},\n      \"outputs\": [],\n      \"source\": [\n        \"#@title 7. 卸載模型、釋放 VRAM\\n\",\n        \"if 'pipe' in globals():\\n\",\n        \"    del pipe\\n\",\n        \"gc.collect()\\n\",\n        \"if torch.cuda.is_available():\\n\",\n        \"    torch.cuda.empty_cache()\\n\",\n        \"print(\\\"已要求釋放模型記憶體。若不再運算，請使用 Colab：執行階段 → 中斷連線並刪除執行階段。\\\")\\n\",\n        \"\"\n      ],\n      \"id\": \"cell-7\"\n    },\n    {\n      \"cell_type\": \"markdown\",\n      \"metadata\": {},\n      \"source\": [\n        \"## 注意\\n\",\n        \"T4 記憶體及主機 RAM 不一定足以載入完整模型。FP16 在 T4 的數值穩定性仍需實機驗證；若 OOM 或畫面異常，不自動申請其他 GPU。此版不保留 Google OAuth Refresh Token、不把 Cloudflare HF_TOKEN 傳入 Notebook。公開模型正常情況可匿名下載。\"\n      ],\n      \"id\": \"cell-8\"\n    }\n  ]\n}";

const NB_NAME='AI_Image_Generator_Free_v1_2.ipynb';
const NB_REV='1470407952c7cb7bc5ce17f7917f2ae91c792d79';
const NB_MIME='application/x-ipynb+json';
async function deployNotebook(token){
 const auth={Authorization:'Bearer '+token,Accept:'application/json'};
 const api='https://www.googleapis.com/drive/v3/files';
 const fields='id,name,size,mimeType,webViewLink,ownedByMe,trashed,appProperties';
 const query=new URLSearchParams({q:"trashed = false and 'me' in owners and appProperties has { key='imagegenNotebookRevision' and value='"+NB_REV+"' }",fields:'nextPageToken,files('+fields+')',spaces:'drive',pageSize:'100'});
 let next='',existing=null;
 do{
  if(next)query.set('pageToken',next);
  const list=await fetch(api+'?'+query,{headers:auth,redirect:'manual'});
  if(!list.ok)return {ok:false,stage:'search_existing',http_status:list.status};
  const data=await list.json();
  existing=(data.files||[]).find(f=>f.ownedByMe&&f.id&&f.name===NB_NAME)||null;
  next=data.nextPageToken||'';
 }while(!existing&&next);
 async function verify(f,reused){
  const meta=await fetch(api+'/'+encodeURIComponent(f.id)+'?fields='+encodeURIComponent(fields),{headers:auth,redirect:'manual'});
  if(!meta.ok)return {ok:false,stage:'readback_metadata',http_status:meta.status,file_id:f.id,created:!reused};
  const got=await meta.json();
  if(!got.ownedByMe||got.trashed||got.name!==NB_NAME)return {ok:false,stage:'verify_owner_or_name',file_id:f.id,created:!reused};
  const bytes=await fetch(api+'/'+encodeURIComponent(f.id)+'?alt=media',{headers:auth,redirect:'manual'});
  if(!bytes.ok)return {ok:false,stage:'readback_content',http_status:bytes.status,file_id:f.id,created:!reused};
  const content=await bytes.text();
  if(content!==NB_CONTENT)return {ok:false,stage:'content_mismatch',file_id:f.id,created:!reused,detail:'Existing file differs; no overwrite performed.'};
  return {ok:true,http_status:200,created:!reused,reused,content_verified:true,name:got.name,location:'My Drive',file_id:got.id,drive_url:'https://drive.google.com/open?id='+encodeURIComponent(got.id),colab_url:'https://colab.research.google.com/drive/'+encodeURIComponent(got.id)};
 }
 if(existing)return verify(existing,true);
 const boundary='imagegen_'+random();
 const metadata={name:NB_NAME,mimeType:NB_MIME,appProperties:{imagegenNotebookRevision:NB_REV}};
 const multipart='--'+boundary+'\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n'+JSON.stringify(metadata)+'\r\n--'+boundary+'\r\nContent-Type: '+NB_MIME+'\r\n\r\n'+NB_CONTENT+'\r\n--'+boundary+'--\r\n';
 const upload=await fetch('https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart&fields='+encodeURIComponent(fields),{method:'POST',headers:{...auth,'Content-Type':'multipart/related; boundary='+boundary},body:multipart,redirect:'manual'});
 if(!upload.ok){let reason='unknown';try{const d=await upload.json();const a=d.error?.errors?.[0]?.reason;if(['storageQuotaExceeded','insufficientPermissions','forbidden','rateLimitExceeded','userRateLimitExceeded','dailyLimitExceeded'].includes(a))reason=a}catch{}return {ok:false,stage:'upload',http_status:upload.status,reason}}
 const created=await upload.json();
 if(!created.id)return {ok:false,stage:'missing_created_id'};
 return verify(created,false);
}
const DEPLOY_PURPOSE='imagegen:deploy-notebook:v125';
const DEPLOY_TTL=600;
function decodeB64(s){return Uint8Array.from(atob(s.replace(/-/g,'+').replace(/_/g,'/')+'='.repeat((4-s.length%4)%4)),c=>c.charCodeAt(0))}
async function deployKey(env){
 const encoder=new TextEncoder();
 const root=await crypto.subtle.importKey('raw',encoder.encode(env.GOOGLE_CLIENT_SECRET),{name:'HMAC',hash:'SHA-256'},false,['sign']);
 const key=await crypto.subtle.sign('HMAC',root,encoder.encode(DEPLOY_PURPOSE+':key'));
 return crypto.subtle.importKey('raw',key,{name:'HMAC',hash:'SHA-256'},false,['sign','verify']);
}
async function issueDeployToken(env,context=""){
 const payload=Math.floor(Date.now()/1000)+'.'+random();
 const sig=await crypto.subtle.sign('HMAC',await deployKey(env),new TextEncoder().encode(DEPLOY_PURPOSE+'.'+context+'.'+payload));
 return payload+'.'+b64(sig);
}
async function validateDeployToken(env,token,context=""){
 if(typeof token!=='string'||!/^\d{10}\.[A-Za-z0-9_-]{43}\.[A-Za-z0-9_-]{43}$/.test(token))return 'form_token_invalid';
 const [ts,nonce,sig]=token.split('.');
 const age=Math.floor(Date.now()/1000)-Number(ts);
 if(age< -30||age>DEPLOY_TTL)return 'form_token_expired';
 const ok=await crypto.subtle.verify('HMAC',await deployKey(env),decodeB64(sig),new TextEncoder().encode(DEPLOY_PURPOSE+'.'+context+'.'+ts+'.'+nonce));
 return ok?null:'signature_invalid';
}
async function deployPage(env){const nonce=await issueDeployToken(env);return new Response('<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>部署 V1.3 Notebook</title><h1>部署 AI Image Generator Free V1.3.3</h1><p>登入設定的 Google 帳號，將固定版本 Notebook 建立於自己的 Google Drive 根目錄。已部署相同版本則驗證並重用，不覆蓋現有檔案。不啟動 GPU；首次授權後在後端加密保存 Token，不改共用權限。</p><form method="post" action="/deploy/notebook/start"><input type="hidden" name="csrf" value="'+nonce+'"><button type="submit">確認並授權部署至 Google Drive</button></form></html>',{headers:{...headers,'Content-Type':'text/html; charset=utf-8','Referrer-Policy':'same-origin','Permissions-Policy':'screen-wake-lock=(self)','Content-Security-Policy':"default-src 'none'; form-action 'self'; frame-ancestors 'none'; base-uri 'none'"}})}


const SESSION_COOKIE='__Host-imagegen_session_v13';
const LOGOUT_COOKIE='__Host-imagegen_signed_out';
const logoutMark=LOGOUT_COOKIE+'=1; Path=/; Secure; HttpOnly; SameSite=Lax; Max-Age=2592000';
const logoutClear=LOGOUT_COOKIE+'=; Path=/; Secure; HttpOnly; SameSite=Lax; Max-Age=0';
function silentRedirect(){return new Response(null,{status:303,headers:{...headers,Location:BASE+'/auth/google/silent'}})}
const SESSION_TTL=30*86400;
const now=()=>Math.floor(Date.now()/1000);
const sessionClear=SESSION_COOKIE+'=; Path=/; Secure; HttpOnly; SameSite=Lax; Max-Age=0';
const sessionCookie=(sid,ttl=SESSION_TTL)=>SESSION_COOKIE+'='+sid+'; Path=/; Secure; HttpOnly; SameSite=Lax; Max-Age='+Math.max(1,Math.min(SESSION_TTL,ttl));
const esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function sessionResponse(content,status=200,cookies=[]){
 const h=new Headers({...headers,'Content-Type':'text/html; charset=utf-8','Referrer-Policy':'same-origin','Content-Security-Policy':"default-src 'none'; style-src 'unsafe-inline'; script-src 'self'; connect-src 'self'; img-src 'self' blob:; form-action 'self'; frame-ancestors 'none'; base-uri 'none'"});
 for(const c of cookies)h.append('Set-Cookie',c);
 return new Response('<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AI Image Generator · V2.3.1</title><style>*{box-sizing:border-box}html{color-scheme:dark}body{margin:0;background:#0c111b;color:#e7edf7;font:15px system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;line-height:1.55}main{max-width:1220px;margin:0 auto;padding:24px}header{display:flex;justify-content:space-between;align-items:flex-start;gap:20px;margin-bottom:22px}h1{font-size:26px;line-height:1.2;margin:0 0 6px;font-weight:720;letter-spacing:-.7px}h2{font-size:18px;margin:0 0 14px}h3{font-size:16px;margin:0 0 9px}p{margin:8px 0;color:#a8b5c9}a{color:#a7d7ff;text-decoration:none}a:hover{text-decoration:underline}.sub{font-size:13px;color:#8da2bc}.account{text-align:right;font-size:13px;color:#c9d5e7;overflow-wrap:anywhere}.account strong{color:#e6f3ff}.layout{display:grid;grid-template-columns:minmax(300px,1.05fr) minmax(300px,1fr);gap:18px;align-items:start}.panel{background:#141e2d;border:1px solid #29384d;border-radius:14px;padding:20px;margin:0 0 16px;box-shadow:0 12px 30px #02061728}.field{display:block;font-size:13px;font-weight:600;color:#bfd0e3;margin:0 0 6px}textarea,input,select,button{font:inherit;color:inherit}textarea,input,select{width:100%;border:1px solid #36475e;background:#0b1522;border-radius:8px;padding:11px 12px;outline:0}textarea:focus,input:focus,select:focus{border-color:#63b3ff;box-shadow:0 0 0 2px #356ebc55}textarea{min-height:225px;resize:vertical;line-height:1.6}.fields{display:grid;grid-template-columns:1fr 1fr;gap:13px;margin:14px 0}.seed-wrap{display:flex;gap:8px}.seed-wrap button{padding:8px 12px}.buttons{display:flex;flex-wrap:wrap;gap:9px;margin-top:14px}button,.button{cursor:pointer;border:1px solid #39506c;border-radius:8px;background:#23334a;padding:10px 14px;font-weight:600;text-align:center}.primary{display:block;width:100%;background:#4d90eb;color:#091728;border-color:#77b8ff;margin-top:16px;font-size:16px;font-weight:750}.primary:hover{background:#81baff}button:disabled{opacity:.5;cursor:not-allowed}button[hidden],a[hidden],img[hidden],div[hidden]{display:none}.muted{font-size:12px;color:#91a2b9}.image-wrap{background:#0b1421;border:1px solid #26374c;border-radius:10px;min-height:330px;display:grid;place-items:center;overflow:hidden}.image-wrap img{display:block;max-width:100%;max-height:680px;object-fit:contain}.image-wrap img[hidden]{display:none}.placeholder{color:#778ca6;padding:35px;text-align:center}.status-line{display:flex;gap:10px;justify-content:space-between;align-items:center}.status{font-size:13px;font-weight:700;color:#9ecfff;background:#20334d;padding:5px 10px;border-radius:20px}.status[data-state="done"]{color:#7ee6b6;background:#143c35}.status[data-state="failed"],.status[data-state="cleanup_failed"]{color:#ffc0a0;background:#49302f}progress{appearance:none;width:100%;height:9px;border-radius:9px;background:#243348;margin:13px 0}progress::-webkit-progress-bar{background:#243348;border-radius:9px}progress::-webkit-progress-value{background:#5a9ff1;border-radius:9px}progress::-moz-progress-bar{background:#5a9ff1;border-radius:9px}.meta{font-size:12px;color:#96a9c1;min-height:18px;overflow-wrap:anywhere}.alert{margin-top:10px;color:#9fc7ec;font-size:13px;overflow-wrap:anywhere}.alert.warn{color:#ffd1a0}.warntext{color:#f4c494;font-size:12px}details{border-top:1px solid #2e3d52;padding-top:12px;margin-top:12px}summary{cursor:pointer;font-weight:600;color:#b8c8de}details form{display:inline-block;margin:6px 5px 0 0}pre{padding:12px;background:#0b1421;border-radius:8px;font-size:12px;white-space:pre-wrap;overflow-wrap:anywhere}footer{color:#899bb0;font-size:12px;margin-top:12px}@media(max-width:800px){main{padding:15px}.layout{grid-template-columns:1fr}header{flex-direction:column;gap:6px}.account{text-align:left}.image-wrap{min-height:240px}}</style></head><body><main>'+content+'</main></body></html>',{status,headers:h});
}

function requestCookie(req,name){return (req.headers.get('Cookie')||'').split(';').map(x=>x.trim()).find(x=>x.startsWith(name+'='))?.slice(name.length+1)||''}
function validOrigin(req){const u=new URL(req.url),origin=req.headers.get('Origin'),site=req.headers.get('Sec-Fetch-Site');return u.origin===BASE&&(!site||site==='same-origin')&&(origin===BASE||((!origin||origin==='null')&&site==='same-origin'))}
async function hashSid(s){return b64(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(s)))}
async function sessionKey(env){
 const e=new TextEncoder();
 const material=await crypto.subtle.importKey('raw',e.encode(env.GOOGLE_CLIENT_SECRET),'HKDF',false,['deriveKey']);
 return crypto.subtle.deriveKey({name:'HKDF',hash:'SHA-256',salt:e.encode('imagegen-free:v13:credential-vault'),info:e.encode(BASE)},material,{name:'AES-GCM',length:256},false,['encrypt','decrypt']);
}
async function seal(env,hash,email,data){
 const iv=crypto.getRandomValues(new Uint8Array(12));
 const aad=new TextEncoder().encode('imagegen-v13:'+hash+':'+email);
 const ciphertext=await crypto.subtle.encrypt({name:'AES-GCM',iv,additionalData:aad},await sessionKey(env),new TextEncoder().encode(JSON.stringify(data)));
 return b64(iv)+'.'+b64(ciphertext);
}
async function unseal(env,row){
 const [iv,cipher]=row.cipher.split('.');
 const aad=new TextEncoder().encode('imagegen-v13:'+row.sid_hash+':'+row.email);
 const plain=await crypto.subtle.decrypt({name:'AES-GCM',iv:decodeB64(iv),additionalData:aad},await sessionKey(env),decodeB64(cipher));
 return JSON.parse(new TextDecoder().decode(plain));
}
async function readSession(req,env){
 if(!env.OAUTH_DB)return null;
 const sid=requestCookie(req,SESSION_COOKIE);
 if(!/^[A-Za-z0-9_-]{43}$/.test(sid))return null;
 const hash=await hashSid(sid);
 const row=await env.OAUTH_DB.prepare('SELECT sid_hash,email,cipher,expires_at,revision FROM oauth_sessions WHERE sid_hash=? AND expires_at>?').bind(hash,now()).first();
 if(!row||row.email!==String(env.ALLOWED_GOOGLE_EMAIL).trim().toLowerCase())return null;
 try{return {row,data:await unseal(env,row)}}catch{return null}
}
const allScopes=s=>SCOPES.split(' ').every(x=>s.includes(x));
const goodToken=x=>typeof x==='string'&&/^[!-~]+$/.test(x);
function accessExpiry(t){const n=Number(t.expires_in);return now()+Math.min(3600,Number.isFinite(n)&&n>0?n:300)}
async function saveNewSession(req,env,email,t,allowAccessOnly=false){
 if(!env.OAUTH_DB||!goodToken(t.access_token)||(!allowAccessOnly&&!goodToken(t.refresh_token)))return null;
 const scopes=String(t.scope||'').split(/\s+/).filter(Boolean);
 if(!allScopes(scopes))return null;
 const sid=random(),hash=await hashSid(sid);
 const data={refresh:goodToken(t.refresh_token)?t.refresh_token:null,access:t.access_token,access_exp:accessExpiry(t),scopes,notebook:null};
 const expiry=data.refresh?now()+Math.min(SESSION_TTL,Number(t.refresh_token_expires_in)>0?Number(t.refresh_token_expires_in):SESSION_TTL):data.access_exp;
 const cipher=await seal(env,hash,email,data);
 const prior=requestCookie(req,SESSION_COOKIE);
 const stmts=[env.OAUTH_DB.prepare('INSERT INTO oauth_sessions(sid_hash,email,cipher,expires_at,revision) VALUES(?,?,?,?,0)').bind(hash,email,cipher,expiry),env.OAUTH_DB.prepare('DELETE FROM oauth_sessions WHERE expires_at<=?').bind(now())];
 if(/^[A-Za-z0-9_-]{43}$/.test(prior))stmts.push(env.OAUTH_DB.prepare('DELETE FROM oauth_sessions WHERE sid_hash=?').bind(await hashSid(prior)));
 await env.OAUTH_DB.batch(stmts);
 return {sid,session:{row:{sid_hash:hash,email,expires_at:expiry,revision:0,cipher},data}};
}
async function updateSession(env,s,data){
 const cipher=await seal(env,s.row.sid_hash,s.row.email,data);
 const r=await env.OAUTH_DB.prepare('UPDATE oauth_sessions SET cipher=?,revision=revision+1 WHERE sid_hash=? AND revision=? AND expires_at>?').bind(cipher,s.row.sid_hash,s.row.revision,now()).run();
 if(r.meta?.changes!==1)throw Error('session_changed');
 s.row.revision++;s.data=data;
}
async function accessFor(env,s,force=false){
 if(!force&&goodToken(s.data.access)&&s.data.access_exp>now()+60)return {ok:true,token:s.data.access,refreshed:false};
 if(!goodToken(s.data.refresh))return {ok:false,reason:'refresh_token_missing'};
 const r=await fetch('https://oauth2.googleapis.com/token',{method:'POST',headers:{'Content-Type':'application/x-www-form-urlencoded','Accept':'application/json'},body:new URLSearchParams({client_id:env.GOOGLE_CLIENT_ID,client_secret:env.GOOGLE_CLIENT_SECRET,refresh_token:s.data.refresh,grant_type:'refresh_token'}).toString(),redirect:'manual'});
 const t=await r.json().catch(()=>({}));
 if(!r.ok||!goodToken(t.access_token)){
  if(t.error==='invalid_grant'){await env.OAUTH_DB.prepare('DELETE FROM oauth_sessions WHERE sid_hash=? AND revision=?').bind(s.row.sid_hash,s.row.revision).run();return {ok:false,reason:'reauthorization_required',http_status:r.status}}
  return {ok:false,reason:'refresh_failed',http_status:r.status};
 }
 const scopes=typeof t.scope==='string'?t.scope.split(/\s+/).filter(Boolean):s.data.scopes;
 if(!allScopes(scopes)){await env.OAUTH_DB.prepare('DELETE FROM oauth_sessions WHERE sid_hash=? AND revision=?').bind(s.row.sid_hash,s.row.revision).run();return {ok:false,reason:'reauthorization_required'}}
 await updateSession(env,s,{...s.data,access:t.access_token,access_exp:accessExpiry(t),refresh:goodToken(t.refresh_token)?t.refresh_token:s.data.refresh,scopes});
 return {ok:true,token:t.access_token,refreshed:true};
}
async function findNotebook(token){
 const query=new URLSearchParams({q:"trashed = false and 'me' in owners and appProperties has { key='imagegenNotebookRevision' and value='"+NB_REV+"' }",fields:'nextPageToken,files(id,name,ownedByMe,trashed)',spaces:'drive',pageSize:'100'});
 for(let i=0;i<10;i++){
  const r=await fetch('https://www.googleapis.com/drive/v3/files?'+query,{headers:{Authorization:'Bearer '+token,Accept:'application/json'},redirect:'manual'});
  if(!r.ok)return {ok:false,http_status:r.status};
  const d=await r.json();
  const f=(d.files||[]).find(x=>x.ownedByMe&&!x.trashed&&x.name===NB_NAME&&/^[A-Za-z0-9_-]{10,}$/.test(x.id));
  if(f)return {ok:true,found:true,file_id:f.id};
  if(!d.nextPageToken)return {ok:true,found:false};
  query.set('pageToken',d.nextPageToken);
 }
 return {ok:false,reason:'search_page_limit'};
}
async function apiReport(env,token){
 const [subscription,runtime_specs,drive,folder]=await Promise.all([check('https://colaboratory.googleapis.com/v1beta/subscription',token),check('https://colaboratory.googleapis.com/v1beta/runtimespecs',token),check('https://www.googleapis.com/drive/v3/about?fields=kind',token),env.DRIVE_MODEL_FOLDER_ID?check('https://www.googleapis.com/drive/v3/files/'+encodeURIComponent(env.DRIVE_MODEL_FOLDER_ID)+'?fields=id,mimeType&supportsAllDrives=true',token):null]);
 return {colab_subscription:subscription,colab_runtime_specs:runtime_specs,drive,model_folder:folder,gpu_created:false};
}

async function colabMcpProbe(token){
 const auth={Authorization:'Bearer '+token,Accept:'application/json'};
 async function rest(path){
  try{const r=await fetch('https://colaboratory.googleapis.com/v1beta/'+path,{headers:auth,redirect:'manual'});return {status:r.status,body:r.ok?await r.json():null};}
  catch{return {status:null,body:null};}
 }
 async function discover(){
  try{
   const r=await fetch('https://colaboratory.googleapis.com/mcp',{method:'POST',headers:{Authorization:'Bearer '+token,Accept:'application/json, text/event-stream','Content-Type':'application/json'},body:JSON.stringify({jsonrpc:'2.0',id:1,method:'tools/list'}),redirect:'manual'});
   if(!r.ok)return {http_status:r.status,ok:false};
   const raw=await r.text();
   let response;
   try{response=JSON.parse(raw)}catch{
    for(const line of raw.split(/\r?\n/)){if(!line.startsWith('data:'))continue;try{const v=JSON.parse(line.slice(5).trim());if(v.id===1){response=v;break}}catch{}}
   }
   const tools=response?.result?.tools;
   if(!Array.isArray(tools))return {http_status:r.status,ok:false,rpc_error_code:typeof response?.error?.code==='number'?response.error.code:null};
   const expected=['list_runtime_specs','list_runtimes','create_runtime','create_session','execute_code','get_runtime','delete_session','delete_runtime'];
   const names=tools.map(x=>x.name);
   return {http_status:r.status,ok:true,available:expected.filter(x=>names.includes(x)),required_tools_present:expected.every(x=>names.includes(x))};
  }catch{return {ok:false,error:'mcp_network_or_response_error'}}
 }
 const [subscription,specs,mcp]=await Promise.all([rest('subscription'),rest('runtimespecs'),discover()]);
 const tier=subscription.body?.tier??null;
 const eligible=(specs.body?.runtimeSpecs||[]).filter(s=>s.eligible&&s.key?.variant==='VARIANT_GPU').map(s=>({accelerator:s.key.accelerator,shape:s.key.shape}));
 return {subscription_http_status:subscription.status,subscription_tier:tier,compute_unit_balance:'not_exposed_by_subscription_api',runtime_specs_http_status:specs.status,eligible_gpu_specs:eligible,mcp,paid_tier_detected:['SUBSCRIPTION_TIER_PRO','SUBSCRIPTION_TIER_PRO_PLUS'].includes(tier),gpu_created:false,code_executed:false,automatic_generation_enabled:false,note:'唯讀檢查；MCP 工具可用不代表允許免費網頁遠端生圖，也不代表 GPU 現在有空或付費 Compute Units 餘額足夠。'};
}

async function sessionPage(env,s,result=null,cookies=[],status=200){
 const details=result?'<details open><summary>系統檢查結果</summary><pre>'+esc(JSON.stringify(result,null,2))+'</pre></details>':'';
 const title='<div><h1>AI Image Generator</h1><div class="sub">Z-Image-Turbo · 全自動 Colab GPU · V2.3.1</div></div>';
 if(!s)return sessionResponse('<header>'+title+'</header><section class="panel"><h2>登入 Google</h2><p>使用已授權的 Colab 付費帳號。首次完成授權後，網站會自動重用 Refresh Token；Google 要求重新登入時才需操作。</p><div class="buttons"><a class="button primary" href="/auth/google/silent">嘗試免確認登入</a><a class="button" href="/auth/google/start">首次授權／重新登入</a></div>'+details+'</section>',status,cookies);
 const defaultPrompt=await (async()=>{try{const r=await fetch('https://raw.githubusercontent.com/sharnchen/ai-image-generator-free/HEAD/default_prompt.txt',{signal:AbortSignal.timeout(3000),cf:{cacheTtl:0}});if(r.ok){const t=(await r.text()).trim();if(t.length<=4000)return t;}}catch{}return 'A scenic mountain lake at sunrise, photorealistic, natural light, high detail';})();
 const csrf=await issueDeployToken(env,s.row.sid_hash);
 const refreshAvailable=goodToken(s.data.refresh);
 const adminForm=(action,label)=>'<form method="post" action="/session/action"><input type="hidden" name="csrf" value="'+esc(csrf)+'"><button name="action" value="'+action+'">'+label+'</button></form>';
 const form='<section class="panel"><h2>生成設定</h2><form id="generate-form"><label class="field" for="prompt">Prompt</label><textarea id="prompt" required maxlength="4000" placeholder="Describe the image you want…">'+esc(defaultPrompt)+'</textarea><label class="field"><input id="dynamic-pose" type="checkbox" style="width:auto"> 隨機人物姿勢</label><label class="field"><input id="dynamic-seed" type="checkbox" checked style="width:auto"> 每張隨機 Seed</label><div class="fields"><div><label class="field" for="gpu">GPU</label><select id="gpu"><option selected>T4</option><option>L4</option><option>A100</option></select></div><div><label class="field" for="shape">系統記憶體</label><select id="shape"><option value="SHAPE_STANDARD">一般 RAM</option><option selected value="SHAPE_HIGHMEM">高 RAM</option></select></div><div><label class="field" for="width">寬度 (px)</label><input id="width" type="number" min="256" max="1280" step="16" value="768" required></div><div><label class="field" for="height">高度 (px)</label><input id="height" type="number" min="256" max="1280" step="16" value="1280" required></div><div><label class="field" for="steps">Steps</label><input id="steps" type="number" min="1" max="12" value="9" required></div><div><label class="field" for="seed">Seed</label><div class="seed-wrap"><input id="seed" type="number" min="0" max="4294967295" value="42" required><button id="random-seed" type="button" title="隨機 Seed">隨機</button></div></div></div><div class="fields"><div><label class="field" for="count">一次生成張數</label><input id="count" type="number" min="1" max="20" value="4" required></div><div><label class="field" for="keep-warm">連續生圖模式</label><select id="keep-warm"><option value="0">完成即釋放 GPU</option><option value="1" selected>保留 Pipeline 300 秒</option></select></div></div><label class="field"><input id="build-cache" type="checkbox" checked style="width:auto"> 自動建立／保存 NF4 快取（首次額外耗時與 Drive 空間）</label><div class="muted">Z-Image-Turbo · NF4 · Guidance 0</div><div id="cache-status" class="muted" role="status"></div><div id="preflight" class="alert" role="status">正在檢查付費 Colab 及官方 MCP…</div><button id="generate" type="submit" class="primary" disabled>開始自動生圖</button><p class="warntext">按下即同意使用所選 Colab 付費 GPU 與 Compute Units；請確定目前餘額為正數。程式不購買額度、不自動升級 GPU。連續模式閒置期間仍可能扣除 Compute Units；每批最多 20 張、追加次數不限、單次工作階段最多 60 分鐘。</p><p class="muted">優先使用已驗證的 Drive NF4 快取；首次使用原始模型並保存量化權重。生成的 PNG 存入指定的 Google Drive 輸出資料夾，不改共用權限。'+(/^[A-Za-z0-9_-]{10,}$/.test(env.DRIVE_OUTPUT_FOLDER_ID||'')?' <a href="https://drive.google.com/drive/folders/'+esc(env.DRIVE_OUTPUT_FOLDER_ID)+'" target="_blank" rel="noopener noreferrer">開啟輸出資料夾</a>':'')+'</p></form><div id="message" class="alert" role="status"></div><a id="login" href="/auth/google/start" hidden>重新授權 Google</a></section>';
 const preview='<section class="panel"><h2>生成結果</h2><div class="image-wrap"><div id="placeholder" class="placeholder">生成完成後，圖片將自動出現在此處。</div><img id="image" alt="生成圖片" hidden></div><div class="buttons"><a id="download" class="button" hidden>下載 PNG</a><a id="drive" class="button" target="_blank" rel="noopener noreferrer" hidden>在 Google Drive 開啟</a></div><div id="gallery" class="buttons"></div></section>';
 const progress='<section class="panel"><div class="status-line"><h2>執行進度</h2><span id="badge" class="status">等待任務</span></div><div class="muted">目前正在處理</div><div id="detail" role="status" aria-live="polite" style="font-size:16px;font-weight:650;margin:4px 0 8px">等待提交</div><progress id="bar" max="100" value="0"></progress><div class="status-line"><span id="meta" class="meta"></span><span id="percent" class="muted">—</span></div><div id="live" class="muted" style="margin:8px 0"></div><div id="phase-list" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:5px 10px;margin:12px 0;font-size:12px"></div><p class="muted">整體百分比為階段估算；下載及推論按實際回報計算。等待回報時不虛增進度。</p><div class="buttons"><button id="finish" hidden>完成並釋放 GPU</button><button id="cancel" hidden>取消並清理 GPU</button><button id="retry" hidden>重試提交相同任務</button><button id="cleanup" hidden>重試 GPU 清理</button></div></section>';
 const admin='<details><summary>系統／授權管理</summary><p class="muted">正式生圖不需要開啟 Colab Notebook 或掛載 Drive。OAuth 由 Worker 使用加密 Session 管理；Google OAuth Testing 授權可能在 7 天內到期。</p>'+adminForm('mcp','檢查 MCP / GPU 資格')+adminForm('check','檢查 Colab / Drive API')+(refreshAvailable?adminForm('refresh','測試 Refresh Token'):'<a class="button" href="/auth/google/start">取得 Refresh Token</a>')+adminForm('logout','登出')+'<p><a href="https://colab.research.google.com/" rel="noreferrer" target="_blank">Colab Runtime 管理</a></p></details>';
 return sessionResponse('<header>'+title+'<div class="account"><strong id="account">'+esc(s.row.email)+'</strong><div id="auth-status">'+(refreshAvailable?'已登入 · OAuth 自動續期':'短效授權')+'</div></div></header><div class="layout"><div>'+form+progress+'</div><div>'+preview+'</div></div>'+admin+details+'<footer>每個帳號一次只執行一個生圖任務。僅清理本網站建立的專屬 GPU。</footer><script src="/imagegen-app.js?v=222" defer></script>',status,cookies);
}

async function sessionAction(req,env){
 if(!validOrigin(req))return json({error:'invalid_origin'},403);
 const s=await readSession(req,env);
 if(!s)return sessionPage(env,null,{error:'session_expired'},[sessionClear],401);
 let f;try{f=await req.formData()}catch{return json({error:'invalid_form'},400)}
 const csrf=await validateDeployToken(env,f.get('csrf'),s.row.sid_hash);
 if(csrf)return sessionPage(env,s,{error:'invalid_csrf',reason:csrf},[],403);
 const action=f.get('action');
 if(action==='logout'){await env.OAUTH_DB.prepare('DELETE FROM oauth_sessions WHERE sid_hash=?').bind(s.row.sid_hash).run();return sessionPage(env,null,{logged_out:true},[sessionClear,logoutMark])}
 if(!['check','deploy','refresh','mcp'].includes(action))return json({error:'unknown_action'},400);
 try{
  const a=await accessFor(env,s,action==='refresh');
  if(!a.ok)return ['reauthorization_required','refresh_token_missing'].includes(a.reason)?sessionPage(env,null,{...a,next:'silent_then_interactive_if_required'},[sessionClear],401):sessionPage(env,s,a,[],502);
  if(action==='mcp')return sessionPage(env,s,{colab_mcp_probe:await colabMcpProbe(a.token),access_token_refreshed:a.refreshed});
  if(action==='refresh')return sessionPage(env,s,{ok:true,access_token_refreshed:a.refreshed,tokens_persisted:true,refresh_token_available:goodToken(s.data.refresh)});
  if(action==='deploy'){
   const deployment=await deployNotebook(a.token);
   if(deployment.ok)await updateSession(env,s,{...s.data,notebook:deployment.file_id});
   return sessionPage(env,s,{deployment,tokens_persisted:true,access_token_refreshed:a.refreshed},[],deployment.ok?200:502);
  }
  const report=await apiReport(env,a.token);
  const nb=await findNotebook(a.token);
  if(nb.ok)await updateSession(env,s,{...s.data,notebook:nb.found?nb.file_id:null});
  return sessionPage(env,s,{...report,notebook:nb,tokens_persisted:true,access_token_refreshed:a.refreshed});
 }catch{return sessionPage(env,s,{error:'session_action_failed',retry:BASE+'/session'},[],502)}
}


const GEN_VERSION='2.3.1';
const LAUNCH_PY="import base64, pathlib, subprocess, sys, os, fcntl\nroot=pathlib.Path('/content/imagegen-'+JOB_ID)\nroot.mkdir(parents=True,exist_ok=True)\nos.chmod(root,0o700)\nwith (root/'launch.lock').open('a') as lock:\n    fcntl.flock(lock,fcntl.LOCK_EX)\n    marker=root/'launch.pid'\n    if not marker.exists():\n        script=root/'run.py'\n        script.write_bytes(base64.urlsafe_b64decode(SCRIPT+'==='))\n        os.chmod(script,0o600)\n        child=subprocess.Popen([sys.executable,str(script)],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)\n        marker.write_text(str(child.pid))\nprint('imagegen launch accepted')\n";
const FAST_PY="# Server-managed Colab job. No OAuth access/refresh tokens in the kernel.\nimport base64, json, os, pathlib, sys, subprocess, time, shutil, hashlib, gc, threading, tarfile, importlib.metadata as metadata\nfrom urllib.parse import quote\nfrom concurrent.futures import ThreadPoolExecutor, as_completed\n_LOCK=threading.Lock()\n_STOP=threading.Event()\n_LAST={}\n_SEQ=0\n_PHASE=4\nROOT=pathlib.Path('/content/imagegen-'+CFG['id'])\nROOT.mkdir(parents=True,exist_ok=True)\nSTATUS=ROOT/'status.json'\ndef _write_locked():\n    global _SEQ\n    if not _LAST: return\n    _SEQ+=1\n    data=dict(_LAST,seq=_SEQ,heartbeat=time.time())\n    tmp=STATUS.with_suffix('.tmp')\n    tmp.write_text(json.dumps(data,ensure_ascii=False))\n    tmp.replace(STATUS)\ndef _heartbeat():\n    while not _STOP.wait(12):\n        with _LOCK: _write_locked()\ndef report(stage,detail='',phase=None,**kw):\n    global _PHASE,_LAST\n    if phase is not None: _PHASE=phase\n    with _LOCK:\n        _LAST=dict(stage=stage,detail=detail,phase=_PHASE,updated=time.time(),**kw)\n        _write_locked()\nCHUNK=16*1024*1024\ndef file_hashes(path):\n    md5=hashlib.md5();sha=hashlib.sha256()\n    with path.open('rb') as f:\n        for part in iter(lambda:f.read(CHUNK),b''):\n            md5.update(part);sha.update(part)\n    return md5.hexdigest(),sha.hexdigest()\ndef run():\n    start=time.monotonic()\n    specs=['diffusers>=0.36.0,<1','transformers>=4.57,<6','accelerate>=1.1,<2','huggingface_hub>=0.34,<3','safetensors','sentencepiece','bitsandbytes>=0.46.1,<1','psutil']\n    report('environment','檢查已安裝的 Python 套件',phase=5)\n    try:\n        from packaging.requirements import Requirement\n        satisfied=all(Requirement(s).specifier.contains(metadata.version(Requirement(s).name),prereleases=True) for s in specs)\n    except Exception: satisfied=False\n    if not satisfied:\n        report('environment','安裝缺少或不相容的套件',phase=5)\n        subprocess.run([sys.executable,'-m','pip','install','-q',*specs],check=True,timeout=600,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)\n    report('environment','匯入套件及檢查 CUDA',phase=6)\n    import requests, torch, numpy as np\n    from huggingface_hub import HfApi,hf_hub_download\n    from diffusers import ZImagePipeline,ZImageTransformer2DModel,AutoencoderKL,BitsAndBytesConfig as DiffusersBNB\n    from transformers import AutoModel,BitsAndBytesConfig as TransformersBNB\n    import bitsandbytes as bnb\n    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')\n    gpu=torch.cuda.get_device_name(0)\n    major,_=torch.cuda.get_device_capability(0)\n    dtype=torch.bfloat16 if major>=8 and torch.cuda.is_bf16_supported() else torch.float32\n    device=torch.device('cuda:0')\n    if torch.cuda.mem_get_info(0)[0]<11*2**30: raise RuntimeError('GPU free VRAM below 11 GiB')\n    repo='Tongyi-MAI/Z-Image-Turbo'\n    report('weights','核對 Hugging Face 版本與 NF4 快取',phase=7,gpu=gpu)\n    info=HfApi().model_info(repo,files_metadata=True)\n    required=[s for s in info.siblings if s.rfilename=='model_index.json' or (s.rfilename.startswith(('scheduler/','text_encoder/','tokenizer/','transformer/','vae/')) and s.rfilename.endswith(('.json','.safetensors','.txt','.model','.tiktoken','.jinja')))]\n    if not required or not all(s.size is not None for s in required): raise RuntimeError('Model manifest unavailable')\n    version={p:metadata.version(p) for p in ('diffusers','transformers','bitsandbytes','accelerate','torch','safetensors')}\n    key=hashlib.sha256(json.dumps({'schema':'zimage-nf4-v1','repo':repo,'revision':info.sha,'dtype':str(dtype),'versions':version,'double_quant':True},sort_keys=True).encode()).hexdigest()\n    headers={'Authorization':'Bearer '+CFG['fast_capability']}\n    BASE=CFG['fast_endpoint']\n    def api(action,body=None,data=None,extra=None,method=None,timeout=120):\n        m=method or ('GET' if body is None and data is None else 'POST')\n        h={**headers,**(extra or {})}\n        last=''\n        for i in range(3):\n            try:\n                r=requests.request(m,BASE+'/'+action,headers=h,json=body,data=data,timeout=(20,timeout),allow_redirects=False)\n                if r.ok: return r.json()\n                last='HTTP '+str(r.status_code)\n                try: last+=' '+str(r.json().get('error',''))[:100]\n                except Exception: pass\n                if r.status_code in (400,401,403,409,413,416): break\n            except requests.RequestException as e: last=type(e).__name__\n            time.sleep(2**i)\n        raise RuntimeError(action.split('/')[0]+' '+last)\n    def note(state):\n        try: api('cache-note',{'state':state})\n        except Exception: pass\n    original=ROOT/'model'\n    cached=ROOT/'nf4'\n    tarpath=ROOT/'nf4.tar'\n    original.mkdir(exist_ok=True)\n    def transfer_original():\n        total=sum(s.size for s in required)\n        manifest={f['path']:f for f in CFG.get('manifest',[])}\n        whole=all(s.rfilename in manifest and int(manifest[s.rfilename]['size'])==s.size for s in required)\n        source='Google Drive' if whole else 'Hugging Face 官方模型'\n        current={s.rfilename:0 for s in required};done=set();lock=threading.Lock()\n        if shutil.disk_usage(original).free<total+2*1024**3: raise RuntimeError('Runtime disk space insufficient')\n        def emit(name):\n            report('weights',source+' · '+name,phase=8,gpu=gpu,source=source,bytes_done=sum(current.values()),bytes_total=total,files_done=len(done),files_total=len(required))\n        def download(s):\n            name=s.rfilename;p=original/name;p.parent.mkdir(parents=True,exist_ok=True)\n            if p.is_file() and p.stat().st_size==s.size:\n                with lock: current[name]=s.size;done.add(name);emit(name)\n                return\n            if whole:\n                f=manifest[name];tmp=p.with_suffix(p.suffix+'.part');n=0;digest=hashlib.md5();last=0\n                try:\n                    with requests.get(CFG['endpoint']+'/'+quote(f['id'],safe=''),headers={'Authorization':'Bearer '+CFG['capability']},stream=True,timeout=(25,120),allow_redirects=False) as resp:\n                        if resp.status_code!=200: raise RuntimeError('Drive transfer HTTP '+str(resp.status_code))\n                        with tmp.open('wb') as out:\n                            for chunk in resp.iter_content(4*1024*1024):\n                                if not chunk:continue\n                                out.write(chunk);n+=len(chunk);digest.update(chunk)\n                                if time.monotonic()-last>3:\n                                    with lock:current[name]=n;emit(name)\n                                    last=time.monotonic()\n                    if n!=s.size or (f.get('md5') and digest.hexdigest()!=f['md5']):raise RuntimeError('Drive model integrity mismatch')\n                    tmp.replace(p)\n                except (requests.RequestException,RuntimeError):\n                    tmp.unlink(missing_ok=True)\n                    with lock: current[name]=0\n                    hf_hub_download(repo_id=repo,revision=info.sha,filename=name,local_dir=str(original))\n            else: hf_hub_download(repo_id=repo,revision=info.sha,filename=name,local_dir=str(original))\n            if not p.is_file() or p.stat().st_size!=s.size:raise RuntimeError('Incomplete model '+name)\n            with lock:current[name]=s.size;done.add(name);emit(name)\n        with lock:emit('開始並行傳輸（最多 3 個檔案）')\n        with ThreadPoolExecutor(max_workers=3) as ex:\n            for future in as_completed([ex.submit(download,s) for s in sorted(required,key=lambda s:s.size,reverse=True)]): future.result()\n        report('weights','原始權重完整性檢查完成',phase=9,gpu=gpu,source=source,bytes_done=total,bytes_total=total,files_done=len(required),files_total=len(required))\n        return source\n    def download_cache(c):\n        size=int(c['size'])\n        if not 1024<=size<=20*1024**3 or c['key']!=key:raise RuntimeError('Invalid cache manifest')\n        if shutil.disk_usage(ROOT).free<size*2+2*1024**3:raise RuntimeError('Insufficient space to unpack NF4 cache')\n        with tarpath.open('wb') as f:f.truncate(size)\n        progress=0;lock=threading.Lock()\n        def part(offset):\n            nonlocal progress\n            end=min(size,offset+CHUNK)-1\n            last=''\n            for retry in range(3):\n                try:\n                    with requests.get(BASE+'/cache-file/'+key,headers={**headers,'Range':f'bytes={offset}-{end}'},timeout=(25,120),allow_redirects=False) as r:\n                        if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {offset}-{end}/{size}' or len(r.content)!=end-offset+1:raise RuntimeError('Invalid cache range')\n                        with tarpath.open('r+b') as f:f.seek(offset);f.write(r.content)\n                    with lock:\n                        progress+=end-offset+1\n                        report('weights','並行下載 NF4 已量化快取',phase=8,gpu=gpu,source='Google Drive NF4',bytes_done=progress,bytes_total=size)\n                    return\n                except (requests.RequestException,RuntimeError) as e:last=type(e).__name__;time.sleep(2**retry)\n            raise RuntimeError('NF4 range transfer failed '+last)\n        report('weights','讀取 NF4 快取（4 路並行）',phase=8,gpu=gpu,source='Google Drive NF4',bytes_done=0,bytes_total=size)\n        with ThreadPoolExecutor(max_workers=4) as ex:\n            for f in as_completed([ex.submit(part,o) for o in range(0,size,CHUNK)]):f.result()\n        md5,sha=file_hashes(tarpath)\n        if md5!=c['md5'] or sha!=c['sha256']:raise RuntimeError('NF4 archive hash mismatch')\n        cached.mkdir(exist_ok=True)\n        with tarfile.open(tarpath,'r') as t:\n            for member in t.getmembers():\n                name=pathlib.PurePosixPath(member.name)\n                if name.is_absolute() or '..' in name.parts or not (member.isdir() or member.isfile()):raise RuntimeError('Unsafe cache archive')\n                if not name.parts or name.parts[0] not in ('model_index.json','transformer','text_encoder','scheduler','tokenizer','vae'):raise RuntimeError('Unexpected cache member')\n            t.extractall(cached,filter='data')\n        tarpath.unlink()\n        report('weights','NF4 快取 SHA-256 與 MD5 驗證完成',phase=9,gpu=gpu,source='Google Drive NF4',bytes_done=size,bytes_total=size)\n    qkw=dict(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype)\n    common=dict(local_files_only=True,low_cpu_mem_usage=True,use_safetensors=True,device_map={'':0},torch_dtype=dtype)\n    def load_pipe(path,prequant,source):\n        report('loading','VRAM / NF4 CUDA 測試',phase=10,gpu=gpu,source=source)\n        smoke=bnb.nn.Linear4bit(64,64,bias=False,compute_dtype=dtype,quant_type='nf4').to(device)\n        with torch.inference_mode():\n            probe=smoke(torch.ones((1,64),device=device,dtype=dtype))\n            if not bool(torch.isfinite(probe).all().item()):raise RuntimeError('NF4 CUDA smoke test failed')\n        del smoke,probe;gc.collect();torch.cuda.empty_cache()\n        report('loading','載入 Transformer'+(' · 已量化' if prequant else ' · NF4 量化'),phase=11,gpu=gpu,source=source)\n        transformer=ZImageTransformer2DModel.from_pretrained(str(path),subfolder='transformer',**({} if prequant else {'quantization_config':DiffusersBNB(**qkw)}),**common)\n        if not any(isinstance(m,bnb.nn.Linear4bit) for m in transformer.modules()):raise RuntimeError('Transformer not quantized')\n        gc.collect();torch.cuda.empty_cache()\n        report('loading','載入 Text Encoder'+(' · 已量化' if prequant else ' · NF4 量化'),phase=12,gpu=gpu,source=source)\n        text_encoder=AutoModel.from_pretrained(str(path/'text_encoder'),attn_implementation='sdpa',**({} if prequant else {'quantization_config':TransformersBNB(**qkw)}),**common)\n        if not any(isinstance(m,bnb.nn.Linear4bit) for m in text_encoder.modules()):raise RuntimeError('Text encoder not quantized')\n        gc.collect();torch.cuda.empty_cache()\n        report('loading','載入 VAE · FP32',phase=13,gpu=gpu,source=source)\n        vae=AutoencoderKL.from_pretrained(str(path),subfolder='vae',torch_dtype=torch.float32,low_cpu_mem_usage=True,local_files_only=True,use_safetensors=True).to(device)\n        vae.enable_tiling();vae.enable_slicing()\n        report('loading','組合 Pipeline',phase=14,gpu=gpu,source=source)\n        pipe=ZImagePipeline.from_pretrained(str(path),transformer=transformer,text_encoder=text_encoder,vae=vae,torch_dtype=dtype,local_files_only=True,use_safetensors=True,low_cpu_mem_usage=True)\n        pipe.transformer.eval();pipe.text_encoder.eval();pipe.vae.eval()\n        return pipe\n    pipe=None;hit=False;cache_available=False\n    try:\n        c=api('cache-lookup/'+key).get('cache')\n        if c:\n            cache_available=True\n            download_cache(c)\n            pipe=load_pipe(cached,True,'Google Drive NF4')\n            hit=True;note('hit')\n    except Exception as e:\n        note('failed');tarpath.unlink(missing_ok=True);shutil.rmtree(cached,ignore_errors=True);gc.collect();torch.cuda.empty_cache()\n        report('weights','NF4 快取無法使用，回退原始權重',phase=7,gpu=gpu)\n    if pipe is None:\n        note(('miss' if not cache_available else 'failed') if CFG.get('build_cache') else 'disabled')\n        source=transfer_original()\n        pipe=load_pipe(original,False,source)\n    else:source='Google Drive NF4'\n    completed=0;cmd=dict(CFG);cmd_id=None;last_seconds=0.0\n    import random\n    pose_pool=[]\n    pose_library=[]\n    def generate_one(params,n,seed):\n        final_prompt=params['prompt']\n        if '[RANDOM_POSE]' in final_prompt:\n            if not pose_library:\n                import urllib.request\n                with urllib.request.urlopen('https://raw.githubusercontent.com/sharnchen/ai-image-generator-free/HEAD/poses.txt',timeout=15) as response:\n                    pose_library.extend(dict.fromkeys(x.strip() for x in response.read(65536).decode('utf-8').splitlines() if x.strip()))\n                if not pose_library:raise RuntimeError('Empty pose library')\n            if not pose_pool:\n                pose_pool.extend(pose_library)\n                random.shuffle(pose_pool)\n            final_prompt=final_prompt.replace('[RANDOM_POSE]',pose_pool.pop())\n        if '[RANDOM_SEED]' in final_prompt:\n            final_prompt=final_prompt.replace('[RANDOM_SEED]','').strip()\n            seed=random.SystemRandom().getrandbits(32)\n        t0=time.monotonic()\n        def callback(pipeline,i,timestep,kwargs):\n            report('inference',f'第 {n} 張 · Step {i+1}/{params[\"steps\"]}',phase=15,step=i+1,total=params['steps'],gpu=gpu,source=source)\n            latent=kwargs.get('latents')\n            if latent is not None and not bool(torch.isfinite(latent).all().item()):raise RuntimeError('NaN or Inf latent')\n            return kwargs\n        report('inference',f'第 {n} 張 · 直接使用 Pipeline',phase=15,step=0,total=params['steps'],gpu=gpu,source=source)\n        with torch.inference_mode():\n            image=pipe(prompt=final_prompt,height=params['height'],width=params['width'],num_inference_steps=params['steps'],guidance_scale=0.0,generator=torch.Generator('cpu').manual_seed(seed),callback_on_step_end=callback,callback_on_step_end_tensor_inputs=['latents'],max_sequence_length=256).images[0]\n        if np.asarray(image).max()<=2:raise RuntimeError('Generated image is nearly black')\n        p=ROOT/f'result-{n}.png';image.save(p,format='PNG');del image\n        sec=round(time.monotonic()-t0,1)\n        report('saving',f'第 {n} 張 · 上傳至 Google Drive',phase=16,gpu=gpu,source=source,seconds=sec)\n        api('result/'+str(n),data=p.read_bytes(),extra={'Content-Type':'image/png','X-Seed':str(seed)},timeout=120)\n        p.unlink(missing_ok=True)\n        return sec\n    def build_cache():\n        nonlocal pipe\n        # Serialize local model components, preserving the originals and never committing partial archives.\n        note('building')\n        report('saving','將 NF4 量化權重序列化（首次建立永久快取）',phase=16,gpu=gpu,source=source)\n        cached.mkdir(exist_ok=True)\n        for name in ('scheduler','tokenizer','vae'):\n            shutil.copytree(original/name,cached/name,dirs_exist_ok=True)\n        shutil.copy2(original/'model_index.json',cached/'model_index.json')\n        pipe.transformer.save_pretrained(cached/'transformer',safe_serialization=True,max_shard_size='2GB')\n        pipe.text_encoder.save_pretrained(cached/'text_encoder',safe_serialization=True,max_shard_size='2GB')\n        # Verify deserialization before making an immutable cache eligible for future cold starts.\n        del pipe;pipe=None;gc.collect();torch.cuda.empty_cache()\n        try:\n            pipe=load_pipe(cached,True,'NF4 重新載入驗證')\n            if CFG.get('verify_cache'):\n                report('inference','NF4 重新載入後的小型推論驗證',phase=15,gpu=gpu,source='NF4 驗證')\n                with torch.inference_mode():\n                    check=pipe(prompt='A small green leaf on a white background',height=256,width=256,num_inference_steps=4,guidance_scale=0.0,generator=torch.Generator('cpu').manual_seed(123),max_sequence_length=256).images[0]\n                if np.asarray(check).max()<=2:raise RuntimeError('Reloaded NF4 produced a black image')\n                del check\n        except Exception:\n            if pipe is not None:del pipe\n            pipe=None;gc.collect();torch.cuda.empty_cache()\n            # Output images already committed; only recover a pipeline if further work is requested.\n            if CFG.get('keep_warm'):pipe=load_pipe(original,False,source)\n            raise\n        if not CFG.get('keep_warm'):\n            del pipe;pipe=None;gc.collect();torch.cuda.empty_cache()\n        # Archive only files used by the pipeline; upload resumably in 16 MiB chunks.\n        report('saving','打包 NF4 並計算 SHA-256 / MD5',phase=16,gpu=gpu,source=source)\n        with tarfile.open(tarpath,'w') as t:\n            for p in sorted(cached.iterdir()): t.add(p,arcname=p.name,recursive=True)\n        md5,sha=file_hashes(tarpath);size=tarpath.stat().st_size\n        state=api('cache-start',{'key':key,'size':size,'md5':md5,'sha256':sha})\n        offset=state.get('offset',0)\n        with tarpath.open('rb') as f:\n            while not state.get('ready'):\n                if not 0<=offset<size:raise RuntimeError('Invalid resumable offset')\n                f.seek(offset);data=f.read(CHUNK)\n                try:state=api('cache-chunk',data=data,extra={'Content-Type':'application/octet-stream','X-Offset':str(offset)},timeout=180)\n                except RuntimeError:state=api('cache-status',{},timeout=90)\n                new=state.get('offset',-1)\n                if new<offset or new>size:raise RuntimeError('Invalid GDrive upload offset')\n                if new==offset and not state.get('ready'):raise RuntimeError('NF4 upload stalled')\n                offset=new\n                report('saving','永久保存 NF4 快取至 Drive',phase=16,gpu=gpu,source=source,bytes_done=offset,bytes_total=size)\n        note('ready')\n        tarpath.unlink(missing_ok=True)\n    try:\n        while True:\n            for i in range(int(cmd.get('count',1))):\n                n=completed+1\n                last_seconds=generate_one(cmd,n,(int(cmd['seed'])+i)%(2**32));completed=n\n            if not hit and CFG.get('build_cache',True) and not cache_available:\n                cache_available=True\n                try:build_cache()\n                except Exception as e:\n                    note('failed')\n                    report('saving','NF4 快取建立未完成：'+type(e).__name__+'；已生成圖片保留',phase=16,gpu=gpu,source=source)\n            idle=api('idle',{'completed':completed,'command':cmd_id})\n            if idle.get('closed'):break\n            until=idle['until']\n            while True:\n                report('idle','Pipeline 已保留，可立即提交下一批；閒置 300 秒後釋放',phase=16,gpu=gpu,source=source,seconds=last_seconds)\n                next_cmd=api('next')\n                if next_cmd.get('pending'):\n                    cmd=next_cmd['pending'];cmd_id=cmd['id'];break\n                if time.time()>=min(until,next_cmd.get('until',until)) or next_cmd.get('closed'):\n                    end=api('close',{})\n                    if end.get('pending'):\n                        cmd=end['pending'];cmd_id=cmd['id'];break\n                    cmd=None;break\n                time.sleep(3)\n            if cmd is None:break\n    finally:\n        if pipe is not None:del pipe\n        gc.collect();torch.cuda.empty_cache()\n    report('ready',f'{completed} 張 PNG 已存入 Drive，等待釋放 GPU',phase=16,gpu=gpu,source=source,seconds=last_seconds)\nthreading.Thread(target=_heartbeat,daemon=True).start()\ntry:\n    report('environment','Colab 子程序已啟動',phase=4)\n    run()\nexcept Exception as e:\n    detail=str(e)\n    for secret in (CFG.get('capability'),CFG.get('fast_capability')):\n        if secret:detail=detail.replace(secret,'[redacted]')\n    report('failed',type(e).__name__+(': '+detail[:160] if isinstance(e,RuntimeError) else ''))\n    raise RuntimeError('Image generation failed; see job status') from None\nfinally:\n    _STOP.set()\n    CFG.pop('capability',None);CFG.pop('fast_capability',None)\n    try:pathlib.Path(__file__).unlink(missing_ok=True)\n    except Exception:pass\n";
const COLAB_API='https://colaboratory.googleapis.com';
const MODEL_PY="# Server-managed Colab job. No Google OAuth access or refresh tokens in the kernel.\nimport base64, json, os, pathlib, sys, subprocess, time, shutil, hashlib, gc\nfrom urllib.parse import quote\nimport threading\n_LOCK=threading.Lock()\n_STOP=threading.Event()\n_LAST={}\n_SEQ=0\n_PHASE=4\ndef _write_locked():\n    global _SEQ\n    if not _LAST: return\n    _SEQ+=1\n    data=dict(_LAST,seq=_SEQ,heartbeat=time.time())\n    tmp=STATUS.with_suffix('.tmp')\n    tmp.write_text(json.dumps(data,ensure_ascii=False))\n    tmp.replace(STATUS)\ndef _heartbeat():\n    while not _STOP.wait(12):\n        with _LOCK: _write_locked()\n\nROOT=pathlib.Path('/content/imagegen-'+CFG['id'])\nROOT.mkdir(parents=True,exist_ok=True)\nSTATUS=ROOT/'status.json'\nRESULT=ROOT/'result.png'\ndef report(stage,detail='',phase=None,**kw):\n    global _PHASE,_LAST\n    if phase is not None: _PHASE=phase\n    with _LOCK:\n        _LAST=dict(stage=stage,detail=detail,phase=_PHASE,updated=time.time(),**kw)\n        _write_locked()\ndef run():\n    if RESULT.is_file() and RESULT.stat().st_size>8:\n        report('ready','PNG 已生成',phase=16); return\n    report('environment','安裝 Diffusers、Transformers、BitsAndBytes 等套件',phase=5)\n    subprocess.run([sys.executable,'-m','pip','install','-q','diffusers>=0.36.0,<1','transformers>=4.57,<6','accelerate>=1.1,<2','huggingface_hub>=0.34,<3','safetensors','sentencepiece','bitsandbytes>=0.46.1,<1','psutil'], check=True,timeout=600,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)\n    report('environment','匯入套件與檢查 CUDA',phase=6)\n    import requests, torch\n    from huggingface_hub import HfApi,hf_hub_download\n    from diffusers import ZImagePipeline, ZImageTransformer2DModel, AutoencoderKL, BitsAndBytesConfig as DiffusersBNB\n    from transformers import AutoModel, BitsAndBytesConfig as TransformersBNB\n    import bitsandbytes as bnb\n    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')\n    gpu=torch.cuda.get_device_name(0)\n    repo='Tongyi-MAI/Z-Image-Turbo'\n    report('weights','比對 Hugging Face 模型清單與 Drive 檔案',phase=7,gpu=gpu)\n    info=HfApi().model_info(repo,files_metadata=True)\n    paths=('scheduler/','text_encoder/','tokenizer/','transformer/','vae/')\n    required=[s for s in info.siblings if s.rfilename=='model_index.json' or (s.rfilename.startswith(paths) and s.rfilename.endswith(('.json','.safetensors','.txt','.model','.tiktoken','.jinja')))]\n    if not required or not all(s.size is not None for s in required): raise RuntimeError('Model manifest unavailable')\n    total=sum(s.size for s in required)\n    model=ROOT/'model'\n    model.mkdir(exist_ok=True)\n    existing=sum(s.size for s in required if (model/s.rfilename).is_file() and (model/s.rfilename).stat().st_size==s.size)\n    if shutil.disk_usage(model).free < total-existing+2*1024**3: raise RuntimeError('Runtime disk space insufficient')\n    manifest={f['path']:f for f in CFG.get('manifest',[])}\n    drive_complete=all(s.rfilename in manifest and int(manifest[s.rfilename]['size'])==s.size for s in required)\n    source='Google Drive' if drive_complete else 'Hugging Face 官方模型'\n    report('weights','準備傳輸模型：'+source,phase=8,gpu=gpu,bytes_total=total,bytes_done=existing,files_done=0,files_total=len(required),source=source)\n    if drive_complete:\n        try:\n            done=0\n            for idx,s in enumerate(required):\n                p=model/s.rfilename; p.parent.mkdir(parents=True,exist_ok=True); f=manifest[s.rfilename]\n                if p.is_file() and p.stat().st_size==s.size:\n                    done+=s.size; continue\n                report('weights','下載 '+s.rfilename,phase=8,gpu=gpu,source=source,bytes_done=done,bytes_total=total,files_done=idx,files_total=len(required))\n                tmp=p.with_suffix(p.suffix+'.part'); n=0; digest=hashlib.md5(); last=0\n                with requests.get(CFG['endpoint']+'/'+quote(f['id'],safe=''),headers={'Authorization':'Bearer '+CFG['capability']},stream=True,timeout=(25,120),allow_redirects=False) as resp:\n                    if resp.status_code!=200: raise RuntimeError('Drive model transfer HTTP '+str(resp.status_code))\n                    with tmp.open('wb') as out:\n                        for chunk in resp.iter_content(4*1024*1024):\n                            if not chunk: continue\n                            out.write(chunk); n+=len(chunk); digest.update(chunk)\n                            if time.monotonic()-last>3:\n                                report('weights','Google Drive · '+s.rfilename,phase=8,gpu=gpu,source=source,bytes_done=done+n,bytes_total=total,files_done=idx,files_total=len(required)); last=time.monotonic()\n                    if n!=s.size or (f.get('md5') and digest.hexdigest()!=f['md5']): raise RuntimeError('Drive model file integrity mismatch')\n                tmp.replace(p); done+=n\n                report('weights','已完成 '+s.rfilename,phase=8,gpu=gpu,source=source,bytes_done=done,bytes_total=total,files_done=idx+1,files_total=len(required))\n        except (requests.RequestException,RuntimeError):\n            source='Hugging Face 官方模型'\n            drive_complete=False\n            report('weights','Drive 傳輸失敗，改用 Hugging Face 官方模型',phase=8,gpu=gpu,source=source)\n    if not drive_complete:\n        done=0\n        for idx,s in enumerate(required):\n            report('weights','Hugging Face · '+s.rfilename,phase=8,gpu=gpu,source=source,bytes_done=done,bytes_total=total,files_done=idx,files_total=len(required))\n            if not (model/s.rfilename).is_file() or (model/s.rfilename).stat().st_size!=s.size:\n                hf_hub_download(repo_id=repo,revision=info.sha,filename=s.rfilename,local_dir=str(model))\n            if (model/s.rfilename).stat().st_size!=s.size: raise RuntimeError('Incomplete model')\n            done+=s.size\n            report('weights','已完成 '+s.rfilename,phase=8,gpu=gpu,source=source,bytes_done=done,bytes_total=total,files_done=idx+1,files_total=len(required))\n    report('weights','驗證模型檔案完整性',phase=9,gpu=gpu,source=source,bytes_done=total,bytes_total=total,files_done=len(required),files_total=len(required))\n    for s in required:\n        if not (model/s.rfilename).is_file() or (model/s.rfilename).stat().st_size!=s.size: raise RuntimeError('Incomplete model')\n    report('loading','檢查 VRAM 與 NF4 CUDA 相容性',phase=10,gpu=gpu,source=source)\n    major,_=torch.cuda.get_device_capability(0)\n    # Native BF16 on L4/A100. T4 uses FP32 compute to avoid FP16 latent overflow.\n    dtype=torch.bfloat16 if major>=8 and torch.cuda.is_bf16_supported() else torch.float32\n    device=torch.device('cuda:0')\n    if torch.cuda.mem_get_info(0)[0]<11*2**30: raise RuntimeError('GPU free VRAM below 11 GiB')\n    smoke=bnb.nn.Linear4bit(64,64,bias=False,compute_dtype=dtype,quant_type='nf4').to(device)\n    with torch.inference_mode():\n        probe=smoke(torch.ones((1,64),device=device,dtype=dtype))\n        if not bool(torch.isfinite(probe).all().item()): raise RuntimeError('NF4 CUDA smoke test failed')\n    del smoke,probe; gc.collect(); torch.cuda.empty_cache()\n    qkw=dict(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype)\n    common=dict(local_files_only=True,low_cpu_mem_usage=True,use_safetensors=True,device_map={'':0},torch_dtype=dtype)\n    report('loading','載入 Transformer · NF4 量化權重',phase=11,gpu=gpu,source=source)\n    transformer=ZImageTransformer2DModel.from_pretrained(str(model),subfolder='transformer',quantization_config=DiffusersBNB(**qkw),**common)\n    if not any(isinstance(m,bnb.nn.Linear4bit) for m in transformer.modules()): raise RuntimeError('Transformer not quantized')\n    gc.collect(); torch.cuda.empty_cache()\n    report('loading','載入 Text Encoder · NF4 量化權重',phase=12,gpu=gpu,source=source)\n    text_encoder=AutoModel.from_pretrained(str(model/'text_encoder'),quantization_config=TransformersBNB(**qkw),attn_implementation='sdpa',**common)\n    if not any(isinstance(m,bnb.nn.Linear4bit) for m in text_encoder.modules()): raise RuntimeError('Text encoder not quantized')\n    gc.collect(); torch.cuda.empty_cache()\n    report('loading','載入 VAE · FP32',phase=13,gpu=gpu,source=source)\n    vae=AutoencoderKL.from_pretrained(str(model),subfolder='vae',torch_dtype=torch.float32,low_cpu_mem_usage=True,local_files_only=True,use_safetensors=True).to(device)\n    vae.enable_tiling(); vae.enable_slicing()\n    report('loading','組合 Pipeline、Tokenizer 與 Scheduler',phase=14,gpu=gpu,source=source)\n    pipe=ZImagePipeline.from_pretrained(str(model),transformer=transformer,text_encoder=text_encoder,vae=vae,torch_dtype=dtype,local_files_only=True,use_safetensors=True,low_cpu_mem_usage=True)\n    pipe.transformer.eval(); pipe.text_encoder.eval(); pipe.vae.eval()\n    # Quantized modules are placed on the selected GPU directly, without .to() or CPU offload.\n    del transformer,text_encoder,vae\n    t0=time.monotonic()\n    def callback(pipeline,i,timestep,kwargs):\n        report('inference',f'Step {i+1}/{getattr(pipeline,\"num_timesteps\",CFG[\"steps\"])}',phase=15,step=i+1,total=getattr(pipeline,'num_timesteps',CFG['steps']),gpu=gpu,vram_mb=round(torch.cuda.memory_allocated()/1024**2),source=source)\n        latent=kwargs.get('latents')\n        if latent is not None and not bool(torch.isfinite(latent).all().item()): raise RuntimeError('NaN or Inf latent')\n        return kwargs\n    report('inference','編碼 Prompt，準備第一個推論步驟',phase=15,step=0,total=CFG['steps'],gpu=gpu,source=source)\n    try:\n        with torch.inference_mode():\n            image=pipe(prompt=CFG['prompt'],height=CFG['height'],width=CFG['width'],num_inference_steps=CFG['steps'],guidance_scale=0.0,generator=torch.Generator('cpu').manual_seed(CFG['seed']),callback_on_step_end=callback,callback_on_step_end_tensor_inputs=['latents'],max_sequence_length=256).images[0]\n        import numpy as np\n        if np.asarray(image).max()<=2: raise RuntimeError('Generated image is nearly black')\n        report('saving','驗證圖片並儲存 PNG',phase=16,gpu=gpu,source=source)\n        image.save(ROOT/'result.tmp',format='PNG')\n        (ROOT/'result.tmp').replace(RESULT)\n        del image\n    finally:\n        del pipe; gc.collect(); torch.cuda.empty_cache()\n    report('ready','PNG 已生成，等待傳輸',phase=16,gpu=gpu,source=source,seconds=round(time.monotonic()-t0,1))\nthreading.Thread(target=_heartbeat,daemon=True).start()\ntry:\n    report('environment','Colab 子程序已啟動',phase=4)\n    run()\nexcept Exception as e:\n    detail=str(e)\n    for secret in (CFG.get('capability'),):\n        if secret: detail=detail.replace(secret,'[redacted]')\n    report('failed',type(e).__name__+(': '+detail[:160] if isinstance(e,RuntimeError) else ''))\n    raise RuntimeError('Image generation failed; see job status') from None\nfinally:\n    _STOP.set()\n    CFG.pop('capability',None)\n    try: pathlib.Path(__file__).unlink(missing_ok=True)\n    except Exception: pass\n";
const jidOK=x=>typeof x==='string'&&/^[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/.test(x);
const jobRuntime=id=>'runtimes/imagegen-'+id.replace(/-/g,'');
const jobSession=id=>jobRuntime(id)+'/sessions/imagegen';
const paidTier=t=>['SUBSCRIPTION_TIER_PRO','SUBSCRIPTION_TIER_PRO_PLUS'].includes(t);
class GenError extends Error {constructor(code,status=502){super(code);this.code=code;this.status=status}}
const safeError=e=>e instanceof GenError?e.code:(/^(progress_heartbeat_timeout|generation_timeout|python_inference_failed|python_launch_failed|cancelled|mcp_incomplete_response)$/.test(String(e?.message||''))?e.message:('unexpected_service_error_'+(String(e?.name||'Error').replace(/[^a-zA-Z0-9_]/g,'').slice(0,40)||'Error')));
async function genFetch(url,token,opts={}){
 const r=await fetch(url,{...opts,headers:{Authorization:'Bearer '+token,Accept:'application/json',...(opts.headers||{})},redirect:'manual'});
 return r;
}
async function googleJSON(url,token,opts={}){
 const r=await genFetch(url,token,opts);
 if(!r.ok)throw new GenError('google_http_'+r.status,r.status);
 return await r.json();
}
async function colabJSON(path,token,opts={}){return googleJSON(COLAB_API+path,token,opts)}
const jsonOpts=(body,method='POST')=>({method,headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
async function rpcReply(r,id){
 if(!r.ok)throw new GenError('mcp_http_'+r.status,r.status);
 const type=r.headers.get('Content-Type')||'';
 if(type.includes('text/event-stream')){
  const reader=r.body.getReader(),decoder=new TextDecoder();let pending='';
  try{
   while(true){
    const {done,value}=await reader.read();
    pending+=decoder.decode(value||new Uint8Array(),{stream:!done});
    if(pending.length>2e6)throw new GenError('mcp_response_too_large');
    const parts=pending.split(/\r?\n\r?\n/);pending=parts.pop()||'';
    if(done&&pending){parts.push(pending);pending=''}
    for(const part of parts){const data=part.split(/\r?\n/).filter(x=>x.startsWith('data:')).map(x=>x.slice(5).trimStart()).join('\n');if(!data)continue;let o;try{o=JSON.parse(data)}catch{continue}if(o && o.id!=null && String(o.id)===String(id))return o}
    if(done)break;
   }
  }finally{try{await reader.cancel()}catch{}}
  throw new GenError('mcp_incomplete_response');
 }
 const o=await r.json().catch(()=>{throw new GenError('mcp_invalid_json')});
 const match=(Array.isArray(o)?o:[o]).find(x=>x && x.id!=null && String(x.id)===String(id));
 if(!match)throw new GenError('mcp_response_id_mismatch');
 return match;
}

async function mcpReady(token){
 try{
  const r=await genFetch(COLAB_API+'/mcp',token,{...jsonOpts({jsonrpc:'2.0',id:1,method:'tools/list'}),headers:{Accept:'application/json, text/event-stream','Content-Type':'application/json'},signal:AbortSignal.timeout(20000)});
  const v=await rpcReply(r,1),tools=v.result?.tools;
  if(!Array.isArray(tools))return {ok:false,error:'mcp_discovery_failed'};
  const names=tools.map(t=>t.name);
  return {ok:['create_session','execute_code'].every(n=>names.includes(n)),http_status:r.status};
 }catch(e){return {ok:false,error:safeError(e)}}
}

async function mcpCall(token,name,args,signal){
 const id=1;
 const r=await genFetch(COLAB_API+'/mcp',token,{...jsonOpts({jsonrpc:'2.0',id,method:'tools/call',params:{name,arguments:args}}),headers:{'Content-Type':'application/json',Accept:'application/json, text/event-stream'},signal});
 const v=await rpcReply(r,id);
 if(v.error){const n=Number(v.error.code);throw new GenError('mcp_rpc_'+(Number.isFinite(n)?n:'error'))}
 const result=v.result;
 if(!result||result.isError)throw new GenError('mcp_tool_'+name+'_failed');
 let d=result.structuredContent??result.structured_content;
 if(d===undefined){
  const t=result.content?.find(x=>x.type==='text')?.text;
  if(t)try{d=JSON.parse(t)}catch{}
 }
 if(d===undefined)throw new GenError('mcp_missing_structured_result');
 return d;
}
async function jobRow(env,id){return env.OAUTH_DB.prepare('SELECT * FROM imagegen_jobs WHERE id=?').bind(id).first()}
async function jobUpdate(env,id,patch){
 const keys=Object.keys(patch);
 const valid=['active','stage','detail','cipher','runtime','manifest','result_file','cancel_requested','operation','spec','output_id','cleanup_target_stage','cleanup_attempt','cleanup_detail','workflow_instance','monitor_started'];
 if(!keys.length||keys.some(k=>!valid.includes(k)))throw new GenError('job_update_invalid');
 await env.OAUTH_DB.prepare('UPDATE imagegen_jobs SET '+keys.map(k=>k+'=?').join(',')+',updated=? WHERE id=?').bind(...keys.map(k=>patch[k]),now(),id).run();
}
async function jobState(env,id,stage,detail){await jobUpdate(env,id,{stage,detail})}
async function jobAuth(env,id){
 const row=await jobRow(env,id);
 if(!row||!row.cipher||row.email!==String(env.ALLOWED_GOOGLE_EMAIL).trim().toLowerCase())throw new GenError('job_credentials_unavailable',401);
 const data=await unseal(env,{sid_hash:'job:'+id,email:row.email,cipher:row.cipher});
 if(goodToken(data.access)&&data.access_exp>now()+90)return {row,data,token:data.access};
 if(!goodToken(data.refresh))throw new GenError('job_reauthorization_required',401);
 const res=await fetch('https://oauth2.googleapis.com/token',{method:'POST',headers:{'Content-Type':'application/x-www-form-urlencoded',Accept:'application/json'},body:new URLSearchParams({client_id:env.GOOGLE_CLIENT_ID,client_secret:env.GOOGLE_CLIENT_SECRET,refresh_token:data.refresh,grant_type:'refresh_token'}),redirect:'manual'});
 const t=await res.json().catch(()=>({}));
 if(!res.ok||!goodToken(t.access_token))throw new GenError('job_token_refresh_failed',401);
 const scopes=typeof t.scope==='string'?t.scope.split(/\s+/):data.scopes;
 if(!allScopes(scopes))throw new GenError('job_scope_missing',403);
 Object.assign(data,{access:t.access_token,access_exp:accessExpiry(t),refresh:goodToken(t.refresh_token)?t.refresh_token:data.refresh,scopes});
 await jobUpdate(env,id,{cipher:await seal(env,'job:'+id,row.email,data)});
 return {row,data,token:data.access};
}
async function checkCancel(env,id){const r=await jobRow(env,id);if(!r||r.cancel_requested)throw new GenError('cancelled',409);return r}
async function modelManifest(env,token){
 const folder=env.DRIVE_MODEL_FOLDER_ID;if(!/^[A-Za-z0-9_-]{10,}$/.test(folder||''))return [];
 const components=new Set(['scheduler','text_encoder','tokenizer','transformer','vae']);
 const api='https://www.googleapis.com/drive/v3/files';
 async function children(id){
  const out=[];let page='';
  for(let i=0;i<3;i++){
   const q=new URLSearchParams({q:"'"+id+"' in parents and trashed = false",fields:'nextPageToken,files(id,name,size,mimeType,md5Checksum)',pageSize:'1000'});
   if(page)q.set('pageToken',page);
   const v=await googleJSON(api+'?'+q,token);out.push(...(v.files||[]));page=v.nextPageToken||'';if(!page)return out;
  }throw new GenError('model_folder_too_large');
 }
 try{
  const top=await children(folder),files=[];
  const include=(f,p)=>{if(/^[A-Za-z0-9_.-]+$/.test(f.name)&&/^[A-Za-z0-9_-]{10,}$/.test(f.id)&&/^\d+$/.test(String(f.size||''))&&/\.(json|safetensors|txt|model|tiktoken|jinja)$/.test(f.name))files.push({id:f.id,path:p+f.name,size:Number(f.size),md5:f.md5Checksum||null})};
  for(const f of top){if(f.name==='model_index.json')include(f,'');if(components.has(f.name)&&f.mimeType==='application/vnd.google-apps.folder'){for(const item of await children(f.id))include(item,f.name+'/')}}
  if(files.length>200||new Set(files.map(x=>x.path)).size!==files.length)return [];
  return files;
 }catch{return []}
}
async function modelCap(env,id){return b64(await crypto.subtle.sign('HMAC',await deployKey(env),new TextEncoder().encode('imagegen-model-file:'+id)))}
const PROGRESS_STAGES=new Set(['environment','weights','loading','inference','saving','idle','ready','failed']);
async function progressCap(env,id){return b64(await crypto.subtle.sign('HMAC',await deployKey(env),new TextEncoder().encode('imagegen-progress:'+id)))}
function readProgress(row){try{return JSON.parse(row?.progress_json||'null')}catch{return null}}
async function receiveProgress(req,env,id){
 if(req.method!=='POST'||!jidOK(id))return json({error:'not_found'},404);
 const token=(req.headers.get('Authorization')||'').replace(/^Bearer /,'');
 if(!/^[A-Za-z0-9_-]{43}$/.test(token)||!await crypto.subtle.verify('HMAC',await deployKey(env),decodeB64(token),new TextEncoder().encode('imagegen-progress:'+id)))return json({error:'forbidden'},403);
 if(Number(req.headers.get('Content-Length')||0)>4096)return json({error:'payload_too_large'},413);
 const raw=await req.text(); if(raw.length>4096)return json({error:'payload_too_large'},413);
 let x;try{x=JSON.parse(raw)}catch{return json({error:'invalid_json'},400)}
 if(!x||!PROGRESS_STAGES.has(x.stage)||!Number.isInteger(x.phase)||x.phase<4||x.phase>16||!Number.isInteger(x.seq)||x.seq<1||x.seq>100000)return json({error:'invalid_progress'},400);
 const v={stage:x.stage,phase:x.phase,seq:x.seq,detail:String(x.detail||'').slice(0,220),received:now(),updated:Number.isFinite(x.updated)?Math.min(now(),Math.max(0,Math.floor(x.updated))):now()};
 for(const k of ['step','total','bytes_done','bytes_total','files_done','files_total','vram_mb','seconds'])if(Number.isFinite(x[k])&&x[k]>=0)v[k]=x[k];
 for(const k of ['gpu','source'])if(typeof x[k]==='string')v[k]=x[k].slice(0,60);
 const r=await env.OAUTH_DB.prepare("UPDATE imagegen_jobs SET progress_json=? WHERE id=? AND active=1 AND cancel_requested=0 AND stage='running' AND (progress_json IS NULL OR CAST(json_extract(progress_json,'$.seq') AS INTEGER) < ?)").bind(JSON.stringify(v),id,v.seq).run();
 return json({ok:true,accepted:r.meta?.changes===1});
}
function applyProgress(v,x,mode){
 if(!x||!PROGRESS_STAGES.has(x.stage))return v;
 v.progress_stage=x.stage;v.progress_detail=String(x.detail||'').slice(0,220);v.progress_phase=x.phase;
 v.report_received=x.received||0;v.report_updated=x.updated||0;v.report_mode=mode;
 for(const k of ['step','total','bytes_done','bytes_total','files_done','files_total','vram_mb','seconds'])if(Number.isFinite(x[k]))v[k]=x[k];
 for(const k of ['gpu','source'])if(typeof x[k]==='string')v[k]=x[k].slice(0,60);
 return v;
}
async function serveModelFile(req,env,id,file){
 if(req.method!=='GET'||!jidOK(id)||!/^[A-Za-z0-9_-]{10,}$/.test(file))return json({error:'not_found'},404);
 const auth=req.headers.get('Authorization')||'',token=auth.startsWith('Bearer ')?auth.slice(7):'';
 if(!/^[A-Za-z0-9_-]{43}$/.test(token)||!await crypto.subtle.verify('HMAC',await deployKey(env),decodeB64(token),new TextEncoder().encode('imagegen-model-file:'+id)))return json({error:'forbidden'},403);
 const row=await jobRow(env,id);if(!row?.active||row.cancel_requested||row.stage!=='running'||!row.manifest)return json({error:'job_inactive'},403);
 const manifest=JSON.parse(row.manifest);if(!manifest.some(x=>x.id===file))return json({error:'forbidden'},403);
 const a=await jobAuth(env,id);
 const headers2={};const range=req.headers.get('Range');if(range&&/^bytes=\d+-\d*$/.test(range))headers2.Range=range;
 const r=await genFetch('https://www.googleapis.com/drive/v3/files/'+encodeURIComponent(file)+'?alt=media',a.token,{headers:headers2});
 if(!r.ok)return json({error:'model_download_failed'},r.status);
 const h=new Headers({'Content-Type':'application/octet-stream','Cache-Control':'no-store'});
 for(const k of ['Content-Length','Content-Range','Accept-Ranges'])if(r.headers.has(k))h.set(k,r.headers.get(k));
 return new Response(r.body,{status:r.status,headers:h});
}
function runtimeInfo(v,runtime){
 if(v.name!==runtime||!v.connectionInfo?.token||!v.connectionInfo?.url)throw new GenError('runtime_connection_unavailable');
 const u=new URL(v.connectionInfo.url);
 if(u.protocol!=='https:'||u.username||u.password||u.search||u.hash||u.port||!/(^|\.)(google\.com|googleusercontent\.com|googleapis\.com|r\.colab\.dev)$/.test(u.hostname))throw new GenError('invalid_runtime_endpoint');
 return {url:u.href.replace(/\/+$/,''),token:v.connectionInfo.token};
}
async function runtimeFile(token,id,name,signal){
 if(!['status.json','result.png'].includes(name))throw new GenError('invalid_runtime_file');
 const runtime=jobRuntime(id);
 const info=runtimeInfo(await colabJSON('/v1beta/'+runtime,token,{signal}),runtime);
 return fetch(info.url+'/files/content/imagegen-'+id+'/'+name,{headers:{'X-Colab-Runtime-Proxy-Token':info.token},redirect:'manual',signal});
}
function normalizeRuntimeProgress(x,mode){
 if(!x||!PROGRESS_STAGES.has(x.stage)||!Number.isInteger(x.phase)||x.phase<4||x.phase>16||!Number.isInteger(x.seq)||x.seq<1||x.seq>100000)return null;
 const server=now(),updated=Number.isFinite(x.updated)?Math.min(server,Math.max(0,Math.floor(x.updated))):server;
 const received=Number.isFinite(x.heartbeat)?Math.min(server,Math.max(0,Math.floor(x.heartbeat))):updated;
 const p={stage:x.stage,phase:x.phase,seq:x.seq,detail:String(x.detail||'').slice(0,220),received,updated,mode};
 for(const k of ['step','total','bytes_done','bytes_total','files_done','files_total','vram_mb','seconds'])if(Number.isFinite(x[k])&&x[k]>=0)p[k]=x[k];
 for(const k of ['gpu','source'])if(typeof x[k]==='string')p[k]=x[k].slice(0,60);
 return p;
}
function statusReadCode(id){
 if(!jidOK(id))throw new GenError('invalid_job');
 return 'import json,pathlib\nroot=pathlib.Path('+JSON.stringify('/content/imagegen-'+id)+')\np=root/"status.json"\nprint(p.read_text() if p.is_file() else json.dumps({"pending":True,"marker":(root/"launch.pid").exists()}))';
}
function parseStatusOutput(result){
 if(result?.executionError||result?.outputTruncated||typeof result?.stdout!=='string'||result.stdout.length>8192)return null;
 try{return JSON.parse(result.stdout.trim())}catch{return null}
}
async function fetchJobProgress(env,id){
 const a=await jobAuth(env,id);
 let proxyError='status_not_ready';
 try{
  const r=await runtimeFile(a.token,id,'status.json',AbortSignal.timeout(8000));
  if(r.ok){
   const raw=await r.text();if(raw.length<=8192){const p=normalizeRuntimeProgress(JSON.parse(raw),'runtime_proxy');if(p)return {p}}
   proxyError='invalid_runtime_status';
  }else{proxyError='runtime_status_http_'+r.status}
 }catch(e){proxyError=safeError(e)}
 // The isolated Python process runs outside the Jupyter kernel; this short MCP
 // call safely reads just the text status file even when the runtime proxy fails.
 try{
  const r=await mcpCall(a.token,'execute_code',{session:jobSession(id),executionId:crypto.randomUUID(),code:statusReadCode(id)},AbortSignal.timeout(15000));
  const obj=parseStatusOutput(r),p=normalizeRuntimeProgress(obj,'mcp_pull');
  if(p)return {p};
  if(obj?.pending)return {error:obj.marker?'python_marker_exists_status_pending':'python_status_pending'};
  return {error:'mcp_status_missing',proxyError};
 }catch(e){return {error:failureCode(e),proxyError}}
}
async function storePulledProgress(env,id,p){
 // Retain order; do not pretend an unchanged status file is a fresh heartbeat.
 await env.OAUTH_DB.prepare("UPDATE imagegen_jobs SET progress_json=? WHERE id=? AND active=1 AND cancel_requested=0 AND stage='running' AND (progress_json IS NULL OR CAST(json_extract(progress_json,'$.seq') AS INTEGER) <= ?)").bind(JSON.stringify(p),id,p.seq).run();
}
async function operationWait(token,op,max=5){
 if(!op?.name||!/^operations\/[A-Za-z0-9._~%-]+$/.test(op.name))throw new GenError('invalid_operation_name');
 for(let n=0;!op.done&&n<max;n++){
  const r=await genFetch(COLAB_API+'/v1/'+op.name+':wait?timeout=60s',token);
  if(r.status===501){op=await colabJSON('/v1/'+op.name,token);if(!op.done)await new Promise(r=>setTimeout(r,2500));}
  else if(r.status===504)continue;
  else if(!r.ok)throw new GenError('operation_wait_http_'+r.status,r.status);
  else op=await r.json();
 }
 if(!op.done)throw new GenError('operation_pending');
 return op;
}
async function provision(env,id){
 const a=await jobAuth(env,id),row=a.row,runtime=jobRuntime(id);
 await checkCancel(env,id);
 if(!row.spec)throw new GenError('runtime_spec_missing');
 if(row.runtime!==runtime)await jobUpdate(env,id,{runtime});
 let op;
 if(row.operation){op=await colabJSON('/v1/'+row.operation,a.token);}
 else{
  try{op=await colabJSON('/v1beta/runtimes?'+new URLSearchParams({requestId:id,runtimeId:runtime.slice(9)}),a.token,jsonOpts({runtimeSpec:JSON.parse(row.spec)}));}catch(e){if(e instanceof GenError&&[400,401,403,404,429].includes(e.status))await jobUpdate(env,id,{runtime:null});throw e}
  if(op.name&&/^operations\/[A-Za-z0-9._~%-]+$/.test(op.name))await jobUpdate(env,id,{operation:op.name});
 }
 op=await operationWait(a.token,op);
 if(op.error&&Number(op.error.code)!==6){await jobUpdate(env,id,{runtime:null});throw new GenError('colab_runtime_error_'+Number(op.error.code));}
 const got=await colabJSON('/v1beta/'+runtime,a.token);
 if(got.name!==runtime||got.runtimeSpec?.accelerator!==JSON.parse(row.spec).accelerator)throw new GenError('runtime_spec_mismatch');
 return true;
}
async function cleanupRuntime(env,id){
 const a=await jobAuth(env,id),row=a.row,runtime=jobRuntime(id);
 if(!row.runtime)return true;
 if(row.runtime!==runtime)throw new GenError('runtime_ownership_mismatch');
 if(row.operation){
  try{await operationWait(a.token,await colabJSON('/v1/'+row.operation,a.token),3)}catch(e){if(!(e instanceof GenError&&e.status===404))throw e}
 }
 const r=await genFetch(COLAB_API+'/v1beta/'+runtime,a.token,{method:'DELETE'});
 if(r.status!==404){
  if(!r.ok)throw new GenError('cleanup_http_'+r.status,r.status);
  const d=await r.json().catch(()=>({}));
  if(d.name&&d.name.startsWith('operations/')){const op=await operationWait(a.token,d,3);if(op.error&&Number(op.error.code)!==5)throw new GenError('cleanup_operation_failed')}
 }
 const verify=await genFetch(COLAB_API+'/v1beta/'+runtime,a.token);
 if(verify.status!==404)throw new GenError('runtime_deletion_not_confirmed',verify.status);
 if(!row.operation&&r.status===404)throw new GenError('runtime_creation_state_unconfirmed');
 return true;
}
const DRIVE_FILES='https://www.googleapis.com/drive/v3/files';
const OUTPUT_FIELDS='id,size,ownedByMe,parents,appProperties';
function outputFolderId(env){
 const id=String(env.DRIVE_OUTPUT_FOLDER_ID||'').trim();
 if(!/^[A-Za-z0-9_-]{10,}$/.test(id))throw new GenError('drive_output_folder_not_configured');
 return id;
}
async function validateOutputFolder(env,token){
 const id=outputFolderId(env);
 const r=await genFetch(DRIVE_FILES+'/'+encodeURIComponent(id)+'?fields=id,name,mimeType,trashed,ownedByMe,capabilities(canAddChildren)',token);
 if(!r.ok)throw new GenError('drive_output_folder_http_'+r.status,r.status);
 const f=await r.json();
 if(f.id!==id||f.mimeType!=='application/vnd.google-apps.folder'||f.trashed||!f.ownedByMe||f.capabilities?.canAddChildren!==true)throw new GenError('drive_output_folder_not_writable');
 return {id,name:f.name};
}
function correctOutput(f,id,size,folder,property,value){
 return f.id===id&&f.ownedByMe===true&&Number(f.size)===size&&Array.isArray(f.parents)&&f.parents.length===1&&f.parents[0]===folder&&f.appProperties?.[property]===value;
}
async function uploadOutput(token,meta,bytes){
 const boundary='imagegen_'+random();
 const body=new Blob(['--'+boundary+'\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n'+JSON.stringify(meta)+'\r\n--'+boundary+'\r\nContent-Type: image/png\r\n\r\n',bytes,'\r\n--'+boundary+'--\r\n']);
 const upload=await genFetch('https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart&fields='+OUTPUT_FIELDS,token,{method:'POST',headers:{'Content-Type':'multipart/related; boundary='+boundary},body});
 if(!upload.ok)throw new GenError('drive_output_upload_http_'+upload.status,upload.status);
 return await upload.json();
}
async function saveResult(env,id){
 const a=await jobAuth(env,id),row=a.row;
 if(row.result_file)return row.result_file;
 const {id:folder}=await validateOutputFolder(env,a.token);
 await jobState(env,id,'saving','自 Colab 下載生成的 PNG');
 const file=await runtimeFile(a.token,id,'result.png');
 if(!file.ok)throw new GenError('result_download_http_'+file.status,file.status);
 const length=Number(file.headers.get('Content-Length')||0);
 if(length>12*1024*1024)throw new GenError('image_too_large');
 const bytes=new Uint8Array(await file.arrayBuffer());
 if(bytes.length<8||bytes.length>12*1024*1024||![137,80,78,71,13,10,26,10].every((v,i)=>bytes[i]===v))throw new GenError('invalid_png');
 const api='https://www.googleapis.com/drive/v3/files';
 let fid=row.output_id;
 if(!fid){
  const ids=await googleJSON(api+'/generateIds?count=1&space=drive',a.token);
  fid=ids.ids?.[0];
  if(!/^[A-Za-z0-9_-]{10,}$/.test(fid||''))throw new GenError('drive_id_creation_failed');
  await jobUpdate(env,id,{output_id:fid});
 }
 const existing=await genFetch(api+'/'+encodeURIComponent(fid)+'?fields='+OUTPUT_FIELDS,a.token);
 if(existing.ok){const f=await existing.json();if(correctOutput(f,fid,bytes.length,folder,'imagegenJob',id)){await jobUpdate(env,id,{result_file:fid});return fid}throw new GenError('drive_output_conflict')}
 if(existing.status!==404)throw new GenError('drive_output_check_http_'+existing.status);
 const meta={id:fid,name:'AI_Image_Generator_'+id+'.png',mimeType:'image/png',parents:[folder],appProperties:{imagegenJob:id}};
 await jobState(env,id,'saving','將 PNG 上傳至指定 Google Drive 資料夾');
 const result=await uploadOutput(a.token,meta,bytes);
 await jobState(env,id,'saving','驗證 Drive 檔案擁有者、大小與輸出資料夾');
 if(!correctOutput(result,fid,bytes.length,folder,'imagegenJob',id))throw new GenError('drive_output_verify_failed');
 await jobUpdate(env,id,{result_file:fid});return fid;
}
function publicJob(r){return {id:r.id,stage:r.stage,detail:publicDetail(r),active:!!r.active,cancel_requested:!!r.cancel_requested,created:r.created,updated:r.updated,has_image:!!r.result_file,image:r.result_file?'/api/jobs/'+r.id+'/image':null,drive_url:r.result_file?'https://drive.google.com/open?id='+encodeURIComponent(r.result_file):null,cleanup_required:r.stage==='cleanup_failed',cleanup_retry_remaining:Math.max(0,3-(Number(r.cleanup_attempt)||0)),last_progress_phase:publicFailurePhase(r)??readProgress(r)?.phase??null,...((r.stage==='running'&&!r.cancel_requested||['cleanup','cleanup_failed','failed','cancelled'].includes(r.stage))?applyProgress({},readProgress(r),readProgress(r)?.mode||'push'):{})}}
const wfConfig={retries:{limit:3,delay:'15 seconds',backoff:'exponential'},timeout:'12 minutes'};
const shortConfig={retries:{limit:2,delay:'10 seconds',backoff:'exponential'},timeout:'3 minutes'};
// Complete retry config; retry is safe because the runtime launch script has a job-specific lock and PID marker.
const launchConfig={retries:{limit:1,delay:'5 seconds',backoff:'constant'},timeout:'2 minutes'};
function buildLaunchCode(id,cfg){
 const encoded=b64(new TextEncoder().encode(JSON.stringify(cfg)));
 const script='import json, base64\nCFG=json.loads(base64.urlsafe_b64decode("'+encoded+'==="))\n'+(cfg.fast?FAST_PY:MODEL_PY);
 return 'JOB_ID='+JSON.stringify(id)+'\nSCRIPT='+JSON.stringify(b64(new TextEncoder().encode(script)))+'\n'+LAUNCH_PY;
}
const failurePhaseLabels=['等待任務','帳號與 GPU 驗證','配置 GPU','建立 Jupyter 工作階段','啟動 Python','安裝套件','匯入套件與 CUDA','比對模型清單','傳輸模型權重','驗證模型檔案','VRAM / NF4 測試','載入 Transformer','載入 Text Encoder','載入 VAE','組合 Pipeline','逐步推論','生成 PNG','上傳 Google Drive','釋放 GPU'];
function failureCode(e){
 const m=String(e?.message||'');
 if(/too many subrequests/i.test(m))return 'worker_subrequest_limit';
 if(/(?:retries|retry).*(?:delay|config|invalid|required)|(?:delay|config).*(?:retries|retry)|invalid.*(?:step|timeout)/i.test(m))return 'workflow_step_config_invalid';
 // Workflow replay can deserialize custom errors as ordinary Error objects.
 if(/^(?:cancelled|generation_timeout|progress_heartbeat_timeout|python_(?:launch|inference)_failed|paid_colab_required|selected_gpu_or_shape_not_eligible|session_name_mismatch|model_folder_too_large|invalid_(?:runtime_(?:file|endpoint)|png|operation_name)|image_too_large|operation_pending|runtime_(?:connection_unavailable|creation_state_unconfirmed|deletion_not_confirmed|ownership_mismatch|spec_mismatch|spec_missing)|job_(?:credentials_unavailable|reauthorization_required|scope_missing|token_refresh_failed|update_invalid|insert_failed)|drive_(?:id_creation_failed|output_conflict|output_verify_failed|output_folder_not_configured|output_folder_not_writable)|cleanup_operation_failed|mcp_(?:incomplete_response|invalid_json|missing_structured_result|not_ready|response_id_mismatch|response_too_large|tool_(?:create_session|execute_code)_failed)|(?:mcp_http|google_http|cleanup_http|operation_wait_http|result_download_http|drive_output_folder_http|drive_output_check_http|drive_output_upload_http|colab_runtime_error)_\d{1,4}|mcp_rpc_(?:-?\d{1,8}|error))$/.test(m))return m;
 return safeError(e);
}
function publicDetail(row){return String(row.detail||'').replace(/^\[P\d{1,2}\] /,'')}
function publicFailurePhase(row){const m=String(row.detail||'').match(/^\[P(\d{1,2})\] /);return m?Number(m[1]):null}


const MONITOR_BATCH_SIZE=5, MAX_AUTO_CLEANUP_ATTEMPTS=3;
const TERMINAL_WORKFLOW=new Set(['complete','errored','terminated']);
function continuationId(id,kind,n=0){return kind==='monitor'?'m-'+id+'-'+n:kind==='save'?'s-'+id:'c-'+id+'-'+n}
function continuationParams(id,instance){
 if(instance===id)return {id};
 if(instance===continuationId(id,'save'))return {id,kind:'save'};
 for(const kind of ['monitor','cleanup']){
  const prefix=(kind==='monitor'?'m-':'c-')+id+'-';
  if(instance.startsWith(prefix)){
   const n=Number(instance.slice(prefix.length));
   if(Number.isInteger(n)&&n>=0&&n<=1000)return {id,kind,n};
  }
 }
 return null;
}
async function ensureInstance(env,id,instance){
 const params=continuationParams(id,instance);
 if(!params)throw new GenError('invalid_workflow_instance');
 try{await env.GENERATE_WORKFLOW.create({id:instance,params});return true}
 catch(e){try{const w=await env.GENERATE_WORKFLOW.get(instance);const st=await w.status();if(st?.status&&st.status!=='unknown')return true}catch{}return false}
}
async function transferWorkflow(env,id,parent,next,patch={}){
 // Atomically assign exactly one successor. Retries and concurrent requests cannot
 // overwrite an already-advanced pointer or launch another GPU.
 const allow=new Set(['stage','detail','cleanup_target_stage','cleanup_detail','cleanup_attempt','monitor_started']);
 const keys=Object.keys(patch);
 if(keys.some(k=>!allow.has(k)))throw new GenError('invalid_handoff');
 const row=await jobRow(env,id);if(!row?.active)return false;
 if((row.workflow_instance||row.id)!==next){
  if((row.workflow_instance||row.id)!==parent)return false;
  const sql='UPDATE imagegen_jobs SET workflow_instance=?,updated=?'+(keys.length?','+keys.map(k=>k+'=?').join(','):'')+' WHERE id=? AND active=1 AND COALESCE(workflow_instance,id)=?';
  const r=await env.OAUTH_DB.prepare(sql).bind(next,now(),...keys.map(k=>patch[k]),id,parent).run();
  if(r.meta?.changes!==1)return false;
 }
 // The pointer is durable even if this creation call fails. Reconciliation
 // can create the same successor without restarting generation.
 if(!await ensureInstance(env,id,next))throw new GenError('workflow_handoff_pending');
 return true;
}
async function scheduleCleanup(env,id,parent,finish,detail){
 const row=await jobRow(env,id);if(!row?.active)return false;
 const attempt=(Number(row.cleanup_attempt)||0)+1;
 const next=continuationId(id,'cleanup',attempt);
 return transferWorkflow(env,id,parent,next,{stage:'cleanup',detail:'獨立工作流程：正在釋放專屬 GPU',cleanup_target_stage:finish,cleanup_detail:String(detail||'').slice(0,350),cleanup_attempt:attempt});
}
async function recordJobFailure(env,id,error,phase){
 const row=await jobRow(env,id);let code=failureCode(error);
 if(row?.cancel_requested||code==='cancelled')return {finish:'cancelled',detail:'任務已取消'};
 if(row?.stage==='running'){const p=readProgress(row);if(p?.phase)phase=p.phase;if(p?.stage==='failed')code=String(p.detail||code).slice(0,220)}
 if(code==='progress_heartbeat_timeout'&&!readProgress(row))code='colab_process_not_started_or_no_report';
 return {finish:'failed',detail:'[P'+phase+'] '+(failurePhaseLabels[phase]||'執行任務')+'：'+code};
}
async function pollModelOnce(env,id){
 const row=await checkCancel(env,id);
 if(now()-(row.monitor_started||row.created)>=(row.fast_session?FAST_MAX_SECONDS:1800))return {error:'generation_timeout'};
 const fetched=await fetchJobProgress(env,id);
 let p=readProgress(row);
 if(fetched.p){if(!p||fetched.p.seq>=p.seq){p=fetched.p;await storePulledProgress(env,id,p)}}
 else if(!p)await jobState(env,id,'running','主動讀取 Colab 狀態（'+(fetched.error||'pending')+'）');
 if(p?.stage==='ready')return {ready:true};
 if(p?.stage==='failed')return {error:'python_inference_failed'};
 if(now()-(p?.received||row.monitor_started||row.created)>180)return {error:'progress_heartbeat_timeout'};
 return {ready:false};
}
async function runMonitorBatch(env,id,instance,batch,step){
 const owned=await step.do('verify monitor ownership',shortConfig,async()=>{
  const row=await jobRow(env,id);return !!(row?.active&&row.workflow_instance===instance&&row.stage==='running')
 });
 if(!owned)return {skipped:true};
 let ready=false;
 try{
  for(let i=0;i<MONITOR_BATCH_SIZE;i++){
   const state=await step.do('read progress sample '+i,launchConfig,async()=>pollModelOnce(env,id));
   if(state.error)throw new GenError(state.error);
   if(state.ready){ready=true;break}
   await step.sleep('next sample '+i,'10 seconds');
  }
 }catch(e){
  const failure=await step.do('capture monitor failure',shortConfig,async()=>recordJobFailure(env,id,e,4));
  await step.do('handoff to independent cleanup after monitor failure',shortConfig,async()=>scheduleCleanup(env,id,instance,failure.finish,failure.detail));
  return {cleanup:true};
 }
 const next=ready?continuationId(id,'save'):continuationId(id,'monitor',batch+1);
 await step.do('handoff to fresh workflow budget',shortConfig,async()=>transferWorkflow(env,id,instance,next,ready?{stage:'saving',detail:'傳輸並儲存圖片到 Google Drive'}:{}));
 return {next,ready};
}
async function runSaveJob(env,id,instance,step){
 const owned=await step.do('verify save ownership',shortConfig,async()=>{
  const row=await jobRow(env,id);return !!(row?.active&&row.workflow_instance===instance&&row.stage==='saving')
 });
 if(!owned)return {skipped:true};
 let finish='done',detail='圖片已儲存至您的 Google Drive';
 try{
  await step.do('save verified PNG to owner Drive',shortConfig,async()=>{const row=await checkCancel(env,id);if(row.fast_session){const f=await fastSession(env,id),r=await env.OAUTH_DB.prepare('SELECT count(*) AS n FROM imagegen_fast_results WHERE job_id=? AND ready=1').bind(id).first();if(!f||r.n!==f.requested_count||!row.result_file)throw new GenError('fast_results_incomplete');return true}await saveResult(env,id);return true});
 }catch(e){const f=await step.do('capture save failure',shortConfig,async()=>recordJobFailure(env,id,e,17));finish=f.finish;detail=f.detail}
 await step.do('handoff saved or failed job to independent cleanup',shortConfig,async()=>scheduleCleanup(env,id,instance,finish,detail));
 return {cleanup:true};
}
async function runCleanupJob(env,id,instance,step){
 const initial=await step.do('verify cleanup ownership',shortConfig,async()=>{
  const row=await jobRow(env,id);
  if(!row?.active||row.workflow_instance!==instance||!['cleanup','cleanup_failed'].includes(row.stage))return null;
  return {target:row.cleanup_target_stage||'failed',detail:row.cleanup_detail||'原任務未完成'};
 });
 if(!initial)return {skipped:true};
 try{
  await step.do('delete only job-owned GPU and verify independently',wfConfig,async()=>{
   const row=await jobRow(env,id);
   if(!row?.active)return true;
   if(row.workflow_instance!==instance)throw new GenError('runtime_ownership_mismatch');
   if(row.runtime)await cleanupRuntime(env,id);
   return true;
  });
  await step.do('finalize job only after Google verification',shortConfig,async()=>{
   const row=await jobRow(env,id);if(!row?.active)return true;
   if(row.workflow_instance!==instance)throw new GenError('runtime_ownership_mismatch');
   const finish=initial.target==='done'&&!row.result_file?'failed':initial.target;
   await jobUpdate(env,id,{active:0,stage:finish,detail:initial.detail+'；已確認專屬 GPU 釋放',cipher:null,manifest:null});
   return true;
  });
  return {gpu_released:true};
 }catch(e){
  await step.do('preserve cleanup lock and actual failure',shortConfig,async()=>{
   const row=await jobRow(env,id);
   if(row?.active&&row.workflow_instance===instance)await jobUpdate(env,id,{stage:'cleanup_failed',detail:'GPU 釋放未確認（'+failureCode(e)+'）；等待獨立清理重試'});
   return true;
  });
  return {gpu_released:false,error:failureCode(e)};
 }
}
async function reconcileJobs(env){
 // Cron watchdog: process only the configured user's active job; no GPU creation
 // except an already-authorized initial queued submission.
 const email=String(env.ALLOWED_GOOGLE_EMAIL).trim().toLowerCase();
 const result=await env.OAUTH_DB.prepare('SELECT id,stage,detail,active,workflow_instance,cleanup_target_stage,cleanup_detail,cleanup_attempt,updated,cancel_requested FROM imagegen_jobs WHERE email=? AND active=1 ORDER BY created LIMIT 3').bind(email).all();
 for(const row of result.results||[]){
  const id=row.id,instance=row.workflow_instance||id;
  try{
   if(row.stage==='cleanup_failed'){
    if((Number(row.cleanup_attempt)||0)<MAX_AUTO_CLEANUP_ATTEMPTS&&now()-row.updated>=30)
     await scheduleCleanup(env,id,instance,row.cleanup_target_stage||'failed',row.cleanup_detail||'原任務未完成');
    continue;
   }
   let st;try{st=await (await env.GENERATE_WORKFLOW.get(instance)).status()}catch{}
   if(!st||st.status==='unknown'){
    if(continuationParams(id,instance)&&(instance!==id||row.stage==='queued'))await ensureInstance(env,id,instance);
    // Never allocate a new runtime for a formerly running, now missing workflow.
    if(instance===id&&row.stage!=='queued'&&now()-row.updated>180)await scheduleCleanup(env,id,instance,row.cancel_requested?'cancelled':'failed','背景工作流程失去聯繫');
    continue;
   }
   if(TERMINAL_WORKFLOW.has(st.status)){
    if(row.stage==='cleanup'&&(Number(row.cleanup_attempt)||0)>=MAX_AUTO_CLEANUP_ATTEMPTS){
     await env.OAUTH_DB.prepare("UPDATE imagegen_jobs SET stage='cleanup_failed',detail=?,updated=? WHERE id=? AND active=1 AND workflow_instance=?").bind('GPU 清理自動重試已達上限；請按重試或確認 Google Runtime',now(),id,instance).run();
     continue;
    }
    // A normal handoff already changed this pointer. CAS prevents premature cleanup.
    await scheduleCleanup(env,id,instance,row.cleanup_target_stage||(row.cancel_requested?'cancelled':'failed'),row.cleanup_detail||'背景工作流程已結束；安全回收 GPU');
   }
  }catch{}
 }
}

async function outputProbeToken(env){
 const email=String(env.ALLOWED_GOOGLE_EMAIL).trim().toLowerCase();
 const rs=await env.OAUTH_DB.prepare('SELECT sid_hash,email,cipher,expires_at,revision FROM oauth_sessions WHERE email=? AND expires_at>? ORDER BY expires_at DESC,revision DESC LIMIT 5').bind(email,now()).all();
 for(const row of rs.results||[]){
  try{const data=await unseal(env,row);if(!goodToken(data.refresh)||!allScopes(data.scopes))continue;const a=await accessFor(env,{row,data});if(a.ok)return a.token}catch{}
 }
 throw new GenError('auth_required',401);
}
async function testOutputFolder(env,step,instance){
 const probe=await step.do('prepare disposable output folder probe',shortConfig,async()=>{
  const token=await outputProbeToken(env),folder=await validateOutputFolder(env,token);
  const ids=await googleJSON(DRIVE_FILES+'/generateIds?count=1&space=drive',token),fid=ids.ids?.[0];
  if(!/^[A-Za-z0-9_-]{10,}$/.test(fid||''))throw new GenError('drive_id_creation_failed');
  return {fid,folder};
 });
 const url=DRIVE_FILES+'/'+encodeURIComponent(probe.fid)+'?fields='+OUTPUT_FIELDS;
 const property='imagegenOutputProbe';
 let verified=false,writeError=null;
 try{
  verified=await step.do('write and verify disposable PNG using production upload',shortConfig,async()=>{
   const token=await outputProbeToken(env);
   const bytes=Uint8Array.from(atob('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+XnK0AAAAASUVORK5CYII='),x=>x.charCodeAt(0));
   const r=await genFetch(url,token);
   let f;
   if(r.ok)f=await r.json();
   else if(r.status===404)f=await uploadOutput(token,{id:probe.fid,name:'AI_Image_Generator_output_probe_'+instance+'.png',mimeType:'image/png',parents:[probe.folder.id],appProperties:{[property]:instance}},bytes);
   else throw new GenError('drive_output_check_http_'+r.status);
   if(!correctOutput(f,probe.fid,bytes.length,probe.folder.id,property,instance))throw new GenError('drive_output_verify_failed');
   return true;
  });
 }catch(e){writeError=failureCode(e)}
 const cleaned=await step.do('remove only disposable test PNG and confirm deletion',shortConfig,async()=>{
  const token=await outputProbeToken(env),r=await genFetch(url,token);
  if(r.status===404)return true;
  if(!r.ok)throw new GenError('drive_output_check_http_'+r.status);
  const f=await r.json();
  if(f.id!==probe.fid||!f.ownedByMe||f.appProperties?.[property]!==instance)throw new GenError('drive_output_conflict');
  const removed=await genFetch(DRIVE_FILES+'/'+encodeURIComponent(probe.fid),token,{method:'DELETE'});
  if(!removed.ok&&removed.status!==404)throw new GenError('google_http_'+removed.status);
  return (await genFetch(url,token)).status===404;
 });
 return {ok:verified&&cleaned,version:GEN_VERSION,folder:probe.folder.name,write_verified:verified,cleanup_verified:cleaned,error:writeError,no_gpu:true};
}
export class ImageGenerationWorkflow extends WorkflowEntrypoint{
 async run(event,step){
  let payload=event.payload; if(typeof payload==='string'){try{payload=JSON.parse(payload)}catch{payload=null}}
  if(payload?.selfTestFast===true&&/^v2-no-gpu-fast-\d{13}$/.test(String(event.instanceId||''))){
   return await step.do('verify fast schema and resumable Drive upload without GPU',shortConfig,async()=>{
    const token=await outputProbeToken(this.env),folder=await cacheFolder(this.env,token),ids=await googleJSON(DRIVE_FILES+'/generateIds?count=1&space=drive',token),fid=ids.ids?.[0];
    const c={file_id:fid,job_id:String(event.instanceId),cache_key:'0'.repeat(64),size:5,md5:'5d41402abc4b2a76b9719d911017c592',sha256:'2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824'};
    try{
     const url=await createResumable(token,folder,c),st=await uploadStatus(token,url,c.size,new TextEncoder().encode('hello').buffer,0);
     if(!st.complete||!cacheFileOK(st.file,c,folder))throw new GenError('nf4_probe_verify_failed');
     await this.env.OAUTH_DB.prepare('SELECT job_id,requested_count,pending,closed FROM imagegen_fast_sessions LIMIT 1').first();
     await this.env.OAUTH_DB.prepare('SELECT cache_key,state,sha256 FROM imagegen_nf4_uploads LIMIT 1').first();
     return {ok:true,version:GEN_VERSION,no_gpu:true,resumable:true};
    }finally{if(fid){const r=await genFetch(DRIVE_FILES+'/'+encodeURIComponent(fid)+'?fields='+CACHE_FIELDS,token);if(r.ok){const f=await r.json();if(f.appProperties?.imagegenCacheJob===c.job_id&&f.ownedByMe)await genFetch(DRIVE_FILES+'/'+encodeURIComponent(fid),token,{method:'DELETE'})}}}
   });
  }
  if(payload?.paidFastTest===true&&/^v2-paid-fast-test-\d{13}$/.test(String(event.instanceId||''))){
   const jobId=payload.jobId;
   if(!jidOK(jobId))throw new GenError('invalid_job');
   return await step.do('start explicitly authorized one GPU fast validation',shortConfig,async()=>{
    const env=this.env,email=String(env.ALLOWED_GOOGLE_EMAIL).trim().toLowerCase();
    const prev=await jobRow(env,jobId);if(prev){await ensureWorkflow(env,jobId);return {jobId,accepted:true}}
    const rows=await env.OAUTH_DB.prepare('SELECT sid_hash,email,cipher,expires_at,revision FROM oauth_sessions WHERE email=? AND expires_at>? ORDER BY expires_at DESC,revision DESC LIMIT 5').bind(email,now()).all();
    let session=null;
    for(const row of rows.results||[]){try{const data=await unseal(env,row);if(goodToken(data.refresh)&&allScopes(data.scopes)){const ss={row,data};const token=await accessFor(env,ss);if(token.ok){session=ss;break}}}catch{}}
    if(!session)throw new GenError('auth_required',401);
    const auth=await accessFor(env,session);if(!auth.ok)throw new GenError('auth_required',401);
    const specs=await colabJSON('/v1beta/runtimespecs',auth.token);
    const eligible=(specs.runtimeSpecs||[]).filter(x=>x.eligible&&x.key?.variant==='VARIANT_GPU'&&x.key?.shape==='SHAPE_STANDARD');
    const selected=eligible.find(x=>x.key.accelerator==='L4')||eligible.find(x=>x.key.accelerator==='T4');
    if(!selected)throw new GenError('selected_gpu_or_shape_not_eligible');
    const cfg={prompt:'A serene mountain lake at sunrise, landscape photography',gpu:selected.key.accelerator,shape:'SHAPE_STANDARD',width:512,height:512,steps:4,seed:42,count:2,keep_warm:false,build_cache:true,verify_cache:true,fast:true};
    await makeFastJob(env,jobId,session,cfg);
    const accepted=await ensureWorkflow(env,jobId);return {jobId,accepted,one_gpu:true,keep_warm:false,gpu:cfg.gpu,shape:cfg.shape};
   });
  }
  if(payload?.selfTestFolder===true&&/^v2-no-gpu-folder-\d{13}$/.test(String(event.instanceId||'')))return testOutputFolder(this.env,step,String(event.instanceId));
  if(payload?.selfTestChain===true&&String(event.instanceId||'').startsWith('v2-no-gpu-chain-')){
   const instance=String(event.instanceId);
   if(payload.child===true)return await step.do('verify fresh child invocation without allocating GPU',shortConfig,async()=>({ok:true,no_gpu:true,version:GEN_VERSION,child:true}));
   return await step.do('create separate child workflow without allocating GPU',shortConfig,async()=>{
    const child=instance+'-child';
    try{await this.env.GENERATE_WORKFLOW.create({id:child,params:{selfTestChain:true,child:true}})}catch(e){const w=await this.env.GENERATE_WORKFLOW.get(child);const st=await w.status();if(!st?.status||st.status==='unknown')throw e}
    return {ok:true,no_gpu:true,child};
   });
  }
  if(payload?.selfTest===true||String(event.instanceId||'').startsWith('v2-no-gpu-selftest-')){
   // Exercise the real Cloudflare step validator, not only a local mock. No Colab calls.
   let oldConfig;
   try{oldConfig=await step.do('reproduce former launch config',{retries:{limit:0},timeout:'2 minutes'},async()=>({accepted:true}));}
   catch(e){oldConfig={accepted:false,diagnostic:String(e?.message||e).slice(0,250)}}
   const launch=await step.do('verify corrected launch config and Python payload',launchConfig,async()=>{
    const id='12345678-1234-4123-8123-123456789012',code=buildLaunchCode(id,{id,prompt:'self-test',steps:1,manifest:[]});
    return {ok:code.includes('JOB_ID=')&&code.includes('SCRIPT=')&&code.includes('subprocess.Popen'),code_bytes:new TextEncoder().encode(code).length};
   });
   await step.sleep('verify durable wait','1 second');
   const db=await step.do('verify progress schema and database',shortConfig,async()=>{
    const r=await this.env.OAUTH_DB.prepare('SELECT 1 AS ok').first();
    await this.env.OAUTH_DB.prepare('SELECT progress_json,workflow_instance,monitor_started,cleanup_detail FROM imagegen_jobs LIMIT 1').first();
    return {ok:r?.ok===1};
   });
   const transport=await step.do('verify runtime proxy and MCP status decoding',shortConfig,async()=>{
    const id='12345678-1234-4123-8123-123456789012',runtime=jobRuntime(id);
    const info=runtimeInfo({name:runtime,connectionInfo:{url:'https://test.r.colab.dev',token:'dummy-local-test'}},runtime);
    let rejected=false;try{runtimeInfo({name:runtime,connectionInfo:{url:'https://test.r.colab.dev.example.org',token:'dummy'}},runtime)}catch{rejected=true}
    const x={stage:'weights',phase:8,seq:2,updated:now()-7,heartbeat:now()-3,bytes_done:40,bytes_total:100};
    const p=normalizeRuntimeProgress(parseStatusOutput({stdout:JSON.stringify(x)}),'mcp_pull');
    return {ok:info.url==='https://test.r.colab.dev'&&rejected&&p?.bytes_done===40&&p?.mode==='mcp_pull',heartbeat_age:p?now()-p.received:null};
   });
   const handoff=await step.do('verify bounded monitor and cleanup delegation',shortConfig,async()=>{
    const id='12345678-1234-4123-8123-123456789012';
    const m=continuationId(id,'monitor',2),c=continuationId(id,'cleanup',1);
    return {ok:MONITOR_BATCH_SIZE===5&&continuationParams(id,m)?.n===2&&continuationParams(id,c)?.kind==='cleanup',polls_per_instance:MONITOR_BATCH_SIZE,separate_cleanup:m!==c};
   });
   return {ok:launch.ok&&db.ok&&transport.ok&&handoff.ok,no_gpu:true,version:GEN_VERSION,launch,db,transport,handoff};
  }
  const id=payload?.id;if(!jidOK(id))throw Error('invalid_job');
  const env=this.env,instance=String(event.instanceId||id);
  if(payload?.kind==='monitor'&&instance===continuationId(id,'monitor',payload.n))return runMonitorBatch(env,id,instance,payload.n,step);
  if(payload?.kind==='save'&&instance===continuationId(id,'save'))return runSaveJob(env,id,instance,step);
  if(payload?.kind==='cleanup'&&instance===continuationId(id,'cleanup',payload.n))return runCleanupJob(env,id,instance,step);
  if(instance!==id)throw new GenError('invalid_workflow_instance');
  let failurePhase=1;
  try{
   await step.do('validate account and model source',shortConfig,async()=>{
    await checkCancel(env,id);
    const a=await jobAuth(env,id),cfg=a.data.cfg;
    await jobState(env,id,'checking','檢查 Colab 付費方案、GPU 資格與 Drive 模型');
    const sub=await colabJSON('/v1beta/subscription',a.token);
    await jobState(env,id,'checking','檢查可用 GPU 及 RAM 規格');
    if(!paidTier(sub.tier))throw new GenError('paid_colab_required');
    const ss=await colabJSON('/v1beta/runtimespecs',a.token);
    const spec=(ss.runtimeSpecs||[]).find(x=>x.eligible&&x.key?.variant==='VARIANT_GPU'&&x.key?.accelerator===cfg.gpu&&x.key?.shape===cfg.shape)?.key;
    if(!spec)throw new GenError('selected_gpu_or_shape_not_eligible');
    await jobState(env,id,'checking','檢查官方 Colab MCP 連線');
    const mcp=await mcpReady(a.token);if(!mcp.ok)throw new GenError('mcp_not_ready');
    await jobState(env,id,'checking','驗證指定 Drive 輸出資料夾寫入權限');
    await validateOutputFolder(env,a.token);
    await jobState(env,id,'checking','列出 Drive 模型檔案');
    const manifest=await modelManifest(env,a.token);
    await jobUpdate(env,id,{spec:JSON.stringify(spec),manifest:JSON.stringify(manifest),stage:'provisioning',detail:'申請 '+cfg.gpu+' GPU；不自動升級'});
    return {ok:true};
   });
   failurePhase=2;
   await step.do('provision assigned GPU',wfConfig,async()=>{await provision(env,id);return true});
   failurePhase=3;
   await step.do('create isolated Jupyter session',shortConfig,async()=>{
    await checkCancel(env,id);const a=await jobAuth(env,id);
    await jobState(env,id,'provisioning','GPU 已配置，建立 Jupyter 工作階段');
    const s=await mcpCall(a.token,'create_session',{parent:jobRuntime(id),sessionId:'imagegen'});
    if(s.name!==jobSession(id))throw new GenError('session_name_mismatch');
    await jobState(env,id,'running','啟動 Colab Python 子程序，等待第一筆回報');
    return true;
   });
   failurePhase=4;
   const launched=await step.do('launch isolated model process',launchConfig,async()=>{
    await checkCancel(env,id);const a=await jobAuth(env,id);
    const cfg={...a.data.cfg,id,manifest:JSON.parse(a.row.manifest||'[]'),endpoint:BASE+'/model-file/'+id,capability:await modelCap(env,id),...(a.row.fast_session?{fast:true,fast_endpoint:BASE+'/fast/'+id,fast_capability:await fastCap(env,id)}:{})};
    const code=buildLaunchCode(id,cfg);
    try{
     const r=await mcpCall(a.token,'execute_code',{session:jobSession(id),executionId:a.row.execution_id,code},AbortSignal.timeout(45000));
     if(r.executionError)throw new GenError('python_launch_failed');
    }catch(e){
     // An interrupted response does not prove the process did not launch.
     // Never submit the same generation again: wait for its authenticated report.
     await jobState(env,id,'running','啟動回應未確認（'+failureCode(e)+'），等待 Colab 實際進度回報');
    }
    return {time:now()};
   });
   await step.do('handoff initial launch to fresh monitor workflow',shortConfig,async()=>transferWorkflow(env,id,instance,continuationId(id,'monitor',0),{monitor_started:launched.time}));
   return {monitor:true};
  }catch(e){
   const failure=await step.do('record initial phase failure',shortConfig,async()=>recordJobFailure(env,id,e,failurePhase));
   await step.do('handoff initial failure to independent cleanup',shortConfig,async()=>scheduleCleanup(env,id,instance,failure.finish,failure.detail));
   return {cleanup:true};
  }

 }
}
async function ensureWorkflow(env,id){
 try{await env.GENERATE_WORKFLOW.create({id,params:{id}});return true}
 catch{try{const instance=await env.GENERATE_WORKFLOW.get(id);const status=await instance.status();return ['queued','running','paused','waiting','complete','errored','terminated','unknown'].includes(status.status)}catch{return false}}
}
const FAST_BATCH_LIMIT=20, FAST_WARM=300, FAST_MAX_SECONDS=3600, CACHE_CHUNK=16*1024*1024, CACHE_MAX=20*1024**3;
const cacheKeyOK=x=>typeof x==='string'&&/^[a-f0-9]{64}$/.test(x);
const fastConfigOK=x=>typeof x.prompt==='string'&&!!x.prompt.trim()&&x.prompt.length<=4000&&[x.width,x.height].every(n=>Number.isInteger(n)&&n>=256&&n<=1280&&n%16===0)&&Number.isInteger(x.steps)&&x.steps>=1&&x.steps<=12&&Number.isInteger(x.seed)&&x.seed>=0&&x.seed<=4294967295&&Number.isInteger(x.count)&&x.count>=1&&x.count<=FAST_BATCH_LIMIT;
async function fastCap(env,id){return b64(await crypto.subtle.sign('HMAC',await deployKey(env),new TextEncoder().encode('imagegen-fast:'+id)))}
async function fastAuth(req,env,id,allowClosed=false){
 const token=(req.headers.get('Authorization')||'').replace(/^Bearer /,'');
 if(!jidOK(id)||!/^[A-Za-z0-9_-]{43}$/.test(token)||!await crypto.subtle.verify('HMAC',await deployKey(env),decodeB64(token),new TextEncoder().encode('imagegen-fast:'+id)))throw new GenError('forbidden',403);
 const row=await jobRow(env,id);
 if(!row?.active||row.cancel_requested||row.stage!=='running')throw new GenError('job_inactive',409);
 const fs=await env.OAUTH_DB.prepare('SELECT * FROM imagegen_fast_sessions WHERE job_id=?').bind(id).first();
 if(!fs||(!allowClosed&&fs.closed)||now()-row.created>FAST_MAX_SECONDS)throw new GenError('fast_session_closed',409);
 return {row,fs};
}
async function fastSession(env,id){return env.OAUTH_DB.prepare('SELECT * FROM imagegen_fast_sessions WHERE job_id=?').bind(id).first()}
async function fastPublic(env,r){
 const v=publicJob(r);if(!r.fast_session)return v;const fs=await fastSession(env,r.id);
 if(!fs)return v;
 const results=await env.OAUTH_DB.prepare('SELECT n,file_id,seed FROM imagegen_fast_results WHERE job_id=? AND ready=1 ORDER BY n').bind(r.id).all();
 return {...v,fast:true,results:(results.results||[]).map(x=>({n:x.n,seed:x.seed,image:'/api/jobs/'+r.id+'/image?n='+x.n,drive_url:'https://drive.google.com/open?id='+encodeURIComponent(x.file_id)})),warm_until:r.active&&!r.cancel_requested&&!fs.closed&&!fs.pending?fs.warm_until:0,cache_state:fs.cache_state,requested_count:fs.requested_count,append_count:fs.append_count};
}
async function makeFastJob(env,id,s,cfg){
 const cipher=await seal(env,'job:'+id,s.row.email,{access:s.data.access,access_exp:s.data.access_exp,refresh:s.data.refresh,scopes:s.data.scopes,cfg});
 await env.OAUTH_DB.batch([
  env.OAUTH_DB.prepare('INSERT INTO imagegen_jobs(id,email,active,stage,detail,created,updated,cipher,execution_id,fast_session) VALUES(?,?,1,?,?,?,?,?,?,1)').bind(id,s.row.email,'queued','任務已排入佇列',now(),now(),cipher,crypto.randomUUID()),
  env.OAUTH_DB.prepare('INSERT INTO imagegen_fast_sessions(job_id,requested_count,keep_warm,cache_state) VALUES(?,?,?,?)').bind(id,cfg.count,cfg.keep_warm?1:0,cfg.build_cache?'checking':'disabled')
 ]);
}
async function cacheFolder(env,token){
 const id=String(env.DRIVE_NF4_FOLDER_ID||'');
 if(!/^[A-Za-z0-9_-]{10,}$/.test(id))throw new GenError('nf4_folder_not_configured');
 const f=await googleJSON(DRIVE_FILES+'/'+encodeURIComponent(id)+'?fields=id,mimeType,trashed,ownedByMe,capabilities(canAddChildren)',token);
 if(f.id!==id||f.mimeType!=='application/vnd.google-apps.folder'||f.trashed||!f.ownedByMe||!f.capabilities?.canAddChildren)throw new GenError('nf4_folder_not_writable');
 return id;
}
const CACHE_FIELDS='id,size,md5Checksum,ownedByMe,parents,appProperties,trashed';
function cacheFileOK(f,c,folder){
 return f.id===c.file_id&&f.ownedByMe===true&&!f.trashed&&f.parents?.length===1&&f.parents[0]===folder&&Number(f.size)===c.size&&f.md5Checksum===c.md5&&f.appProperties?.imagegenNF4===c.cache_key;
}
function cacheUploadURL(s){
 const u=new URL(s);
 if(u.protocol!=='https:'||u.username||u.password||u.hash||u.port||!['www.googleapis.com','upload.googleapis.com'].includes(u.hostname)||!u.pathname.startsWith('/upload/drive/v3/files')||!u.searchParams.has('upload_id'))throw new GenError('nf4_invalid_upload_session');
 return u.href;
}
async function createResumable(token,folder,c){
 const meta={id:c.file_id,name:'Z-Image-Turbo-NF4-'+c.cache_key.slice(0,16)+'-'+c.job_id+'.tar',mimeType:'application/x-tar',parents:[folder],appProperties:{imagegenNF4:c.cache_key,imagegenCacheJob:c.job_id}};
 const r=await genFetch('https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&fields='+CACHE_FIELDS,token,{method:'POST',headers:{'Content-Type':'application/json','X-Upload-Content-Type':'application/x-tar','X-Upload-Content-Length':String(c.size)},body:JSON.stringify(meta)});
 if(!r.ok)throw new GenError('nf4_upload_start_http_'+r.status);
 return cacheUploadURL(r.headers.get('Location')||'');
}
async function uploadStatus(token,url,size,body=null,offset=0){
 const n=body?.byteLength||0;
 const range=n?'bytes '+offset+'-'+(offset+n-1)+'/'+size:'bytes */'+size;
 const r=await genFetch(cacheUploadURL(url),token,{method:'PUT',headers:{'Content-Range':range,'Content-Type':'application/octet-stream'},body:n?body:new Uint8Array(0)});
 if(r.status===308){const h=r.headers.get('Range')||'';const m=h.match(/^bytes=0-(\d+)$/);return {offset:m?Number(m[1])+1:0,complete:false}}
 if(r.ok)return {offset:size,complete:true,file:await r.json()};
 throw new GenError('nf4_upload_http_'+r.status,r.status);
}
async function cacheReady(env,key,token){
 const c=await env.OAUTH_DB.prepare("SELECT * FROM imagegen_nf4_uploads WHERE cache_key=? AND state='ready' ORDER BY created DESC LIMIT 1").bind(key).first();
 if(!c)return null;
 try{const folder=await cacheFolder(env,token),f=await googleJSON(DRIVE_FILES+'/'+encodeURIComponent(c.file_id)+'?fields='+CACHE_FIELDS,token);return cacheFileOK(f,c,folder)?c:null}catch{return null}
}
async function fastCacheStart(env,id,body){
 if(!cacheKeyOK(body.key)||!Number.isSafeInteger(body.size)||body.size<1024||body.size>CACHE_MAX||!/^[a-f0-9]{32}$/.test(body.md5)||!/^[a-f0-9]{64}$/.test(body.sha256))throw new GenError('nf4_invalid_manifest',400);
 const a=await jobAuth(env,id),folder=await cacheFolder(env,a.token);
 const quota=await googleJSON('https://www.googleapis.com/drive/v3/about?fields=storageQuota',a.token);const q=quota.storageQuota;if(q?.limit&&Number(q.limit)-Number(q.usage||0)<body.size+64*1024**2)throw new GenError('nf4_drive_quota_insufficient',409);
 if(await cacheReady(env,body.key,a.token))return {ready:true,offset:body.size};
 let c=await env.OAUTH_DB.prepare('SELECT * FROM imagegen_nf4_uploads WHERE job_id=?').bind(id).first();
 if(!c){
  const ids=await googleJSON(DRIVE_FILES+'/generateIds?count=1&space=drive',a.token),fid=ids.ids?.[0];
  if(!/^[A-Za-z0-9_-]{10,}$/.test(fid||''))throw new GenError('drive_id_creation_failed');
  await env.OAUTH_DB.prepare("INSERT OR IGNORE INTO imagegen_nf4_uploads(job_id,cache_key,file_id,size,md5,sha256,state,created) VALUES(?,?,?,?,?,?,'building',?)").bind(id,body.key,fid,body.size,body.md5,body.sha256,now()).run();
  c=await env.OAUTH_DB.prepare('SELECT * FROM imagegen_nf4_uploads WHERE job_id=?').bind(id).first();
 }
 if(c.cache_key!==body.key||c.size!==body.size||c.md5!==body.md5||c.sha256!==body.sha256)throw new GenError('nf4_manifest_conflict',409);
 if(c.state==='ready')return {ready:true,offset:c.size};
 if(!c.cipher){
  const url=await createResumable(a.token,folder,c);
  await env.OAUTH_DB.prepare('UPDATE imagegen_nf4_uploads SET cipher=? WHERE job_id=? AND cipher IS NULL').bind(await seal(env,'cache:'+id,a.row.email,{url}),id).run();
 }
 return {ready:false,offset:c.uploaded||0};
}
async function fastCacheChunk(env,id,req,statusOnly=false){
 const a=await jobAuth(env,id),c=await env.OAUTH_DB.prepare('SELECT * FROM imagegen_nf4_uploads WHERE job_id=?').bind(id).first();
 if(!c)throw new GenError('nf4_upload_missing',409);
 if(c.state==='ready')return {ready:true,offset:c.size};
 if(!c.cipher)throw new GenError('nf4_upload_session_missing',409);
 const {url}=await unseal(env,{sid_hash:'cache:'+id,email:a.row.email,cipher:c.cipher});
 let bytes=null,offset=0;
 if(!statusOnly){
  offset=Number(req.headers.get('X-Offset'));
  const size=Number(req.headers.get('Content-Length'));
  if(!Number.isSafeInteger(offset)||offset<0||offset>=c.size||offset%262144||!Number.isInteger(size)||size<=0||size> CACHE_CHUNK||offset+size>c.size||(offset+size<c.size&&size%262144))throw new GenError('nf4_invalid_chunk',400);
  bytes=await req.arrayBuffer();if(bytes.byteLength!==size)throw new GenError('nf4_invalid_chunk',400);
 }
 let state;
 try{state=await uploadStatus(a.token,url,c.size,bytes,offset)}
 catch(e){
  // A final upload can succeed even if its response is lost. Verify the exact reserved ID.
  const r=await genFetch(DRIVE_FILES+'/'+encodeURIComponent(c.file_id)+'?fields='+CACHE_FIELDS,a.token);
  if(!r.ok)throw e;
  state={complete:true,offset:c.size,file:await r.json()};
 }
 if(state.complete){
  const folder=await cacheFolder(env,a.token);
  if(!cacheFileOK(state.file,c,folder))throw new GenError('nf4_verify_failed');
  await env.OAUTH_DB.batch([env.OAUTH_DB.prepare("UPDATE imagegen_nf4_uploads SET state='ready',uploaded=size,cipher=NULL WHERE job_id=?").bind(id),env.OAUTH_DB.prepare("UPDATE imagegen_fast_sessions SET cache_state='ready' WHERE job_id=?").bind(id)]);
  return {ready:true,offset:c.size};
 }
 if(state.offset<0||state.offset>c.size)throw new GenError('nf4_invalid_offset');
 await env.OAUTH_DB.prepare('UPDATE imagegen_nf4_uploads SET uploaded=? WHERE job_id=?').bind(state.offset,id).run();
 return {ready:false,offset:state.offset};
}
async function fastResult(env,id,n,req,fs){
 if(!Number.isInteger(n)||n<1||n>fs.requested_count)throw new GenError('invalid_result_number',400);
 const len=Number(req.headers.get('Content-Length')),seed=Number(req.headers.get('X-Seed'));
 if(!Number.isInteger(len)||len<8||len>12*1024*1024||!Number.isInteger(seed)||seed<0||seed>4294967295)throw new GenError('invalid_png',400);
 const bytes=new Uint8Array(await req.arrayBuffer());if(bytes.length!==len||![137,80,78,71,13,10,26,10].every((v,i)=>bytes[i]===v))throw new GenError('invalid_png',400);
 const a=await jobAuth(env,id),{id:folder}=await validateOutputFolder(env,a.token);
 let row=await env.OAUTH_DB.prepare('SELECT * FROM imagegen_fast_results WHERE job_id=? AND n=?').bind(id,n).first();
 if(!row){
  const ids=await googleJSON(DRIVE_FILES+'/generateIds?count=1&space=drive',a.token),fid=ids.ids?.[0];
  if(!/^[A-Za-z0-9_-]{10,}$/.test(fid||''))throw new GenError('drive_id_creation_failed');
  await env.OAUTH_DB.prepare('INSERT OR IGNORE INTO imagegen_fast_results(job_id,n,file_id,seed,size) VALUES(?,?,?,?,?)').bind(id,n,fid,seed,bytes.length).run();
  row=await env.OAUTH_DB.prepare('SELECT * FROM imagegen_fast_results WHERE job_id=? AND n=?').bind(id,n).first();
 }
 if(row.seed!==seed||row.size!==bytes.length)throw new GenError('drive_output_conflict');
 if(row.ready)return {ok:true,n};
 const fid=row.file_id,marker=id+':'+n;
 const old=await genFetch(DRIVE_FILES+'/'+encodeURIComponent(fid)+'?fields='+OUTPUT_FIELDS,a.token);
 let f;if(old.ok)f=await old.json();else if(old.status===404)f=await uploadOutput(a.token,{id:fid,name:'AI_Image_Generator_'+id+'_'+String(n).padStart(2,'0')+'.png',mimeType:'image/png',parents:[folder],appProperties:{imagegenJob:marker}},bytes);else throw new GenError('drive_output_check_http_'+old.status);
 if(!correctOutput(f,fid,bytes.length,folder,'imagegenJob',marker))throw new GenError('drive_output_verify_failed');
 await env.OAUTH_DB.batch([env.OAUTH_DB.prepare('UPDATE imagegen_fast_results SET ready=1 WHERE job_id=? AND n=?').bind(id,n),env.OAUTH_DB.prepare('UPDATE imagegen_jobs SET result_file=COALESCE(result_file,?),updated=? WHERE id=?').bind(fid,now(),id)]);
 return {ok:true,n};
}
async function handleFast(req,env,u){
 const m=u.pathname.match(/^\/fast\/([a-f0-9-]{36})\/(cache-lookup|cache-file|cache-start|cache-chunk|cache-status|cache-note|result|idle|next|close)(?:\/([a-f0-9]+))?$/);
 if(!m)return json({error:'not_found'},404);
 const [,id,action,arg]=m;
 try{
  const {row,fs}=await fastAuth(req,env,id,['close','idle'].includes(action));
  if(action==='cache-lookup'&&req.method==='GET'&&cacheKeyOK(arg)){
   const a=await jobAuth(env,id),c=await cacheReady(env,arg,a.token);
   return json({cache:c?{key:arg,size:c.size,sha256:c.sha256,md5:c.md5}:null});
  }
  if(action==='cache-file'&&req.method==='GET'&&cacheKeyOK(arg)){
   const a=await jobAuth(env,id),c=await env.OAUTH_DB.prepare("SELECT file_id,size FROM imagegen_nf4_uploads WHERE cache_key=? AND state='ready' ORDER BY created DESC LIMIT 1").bind(arg).first();
   if(!c)return json({error:'cache_missing'},404);
   const range=req.headers.get('Range'),match=range?.match(/^bytes=(\d+)-(\d+)$/);
   if(!match||Number(match[1])>Number(match[2])||Number(match[2])>=c.size||Number(match[2])-Number(match[1])+1>CACHE_CHUNK)return json({error:'invalid_range'},416);
   const r=await genFetch(DRIVE_FILES+'/'+encodeURIComponent(c.file_id)+'?alt=media',a.token,{headers:{Range:range}});
   if(r.status!==206)return json({error:'cache_download_failed'},502);
   const h=new Headers({'Content-Type':'application/octet-stream','Cache-Control':'no-store'});for(const k of ['Content-Length','Content-Range'])if(r.headers.has(k))h.set(k,r.headers.get(k));
   return new Response(r.body,{status:206,headers:h});
  }
  if(action==='next'&&req.method==='GET')return json({pending:fs.pending?JSON.parse(fs.pending):null,until:fs.warm_until,closed:!!fs.closed});
  if(req.method!=='POST')return json({error:'invalid_method'},405);
  if(action==='result')return json(await fastResult(env,id,Number(arg),req,fs));
  if(action==='cache-chunk')return json(await fastCacheChunk(env,id,req));
  if(action==='cache-status')return json(await fastCacheChunk(env,id,req,true));
  if(Number(req.headers.get('Content-Length')||0)>10000)return json({error:'request_too_large'},413);
  const raw=await req.text();if(raw.length>10000)return json({error:'request_too_large'},413);
  const body=raw?JSON.parse(raw):{};
  if(action==='cache-start'){
   if(!env.DRIVE_NF4_FOLDER_ID)throw new GenError('nf4_folder_not_configured');
   await env.OAUTH_DB.prepare("UPDATE imagegen_fast_sessions SET cache_state='building' WHERE job_id=?").bind(id).run();
   return json(await fastCacheStart(env,id,body));
  }
  if(action==='cache-note'){
   const state=['hit','miss','building','failed','disabled','ready'].includes(body.state)?body.state:'failed';
   await env.OAUTH_DB.prepare('UPDATE imagegen_fast_sessions SET cache_state=? WHERE job_id=?').bind(state,id).run();return json({ok:true});
  }
  if(action==='idle'){
   if(fs.closed)return json({until:0,closed:true});
   // Only the authenticated process may open a bounded window after all requested outputs are saved.
   const total=await env.OAUTH_DB.prepare('SELECT count(*) AS n FROM imagegen_fast_results WHERE job_id=? AND ready=1').bind(id).first();
   if(total.n!==fs.requested_count||body.completed!==total.n)return json({error:'results_incomplete'},409);
   if(fs.pending&&JSON.parse(fs.pending).id!==body.command)return json({error:'pending_command_mismatch'},409);
   const until=fs.keep_warm?Math.min(now()+FAST_WARM,row.created+FAST_MAX_SECONDS-90):0;
   await env.OAUTH_DB.prepare('UPDATE imagegen_fast_sessions SET pending=NULL,warm_until=?,closed=? WHERE job_id=? AND closed=0').bind(until,until>now()?0:1,id).run();
   return json({until:Math.max(0,until),closed:until<=now()});
  }
  if(action==='close'){
   await env.OAUTH_DB.prepare('UPDATE imagegen_fast_sessions SET closed=1,warm_until=0 WHERE job_id=? AND pending IS NULL').bind(id).run();
   const latest=await fastSession(env,id);return json({ok:!!latest.closed,pending:latest.pending?JSON.parse(latest.pending):null});
  }
  return json({error:'not_found'},404);
 }catch(e){return json({error:failureCode(e)},e.status||502)}
}

async function handleGenAPI(req,env,u){
 const s=await readSession(req,env);if(!s)return json({error:'auth_required',login:'/session'},401);
 if(!env.GENERATE_WORKFLOW)return json({error:'workflow_not_configured'},503);
 if(req.method==='GET'&&u.pathname==='/api/preflight'){
  const a=await accessFor(env,s);if(!a.ok)return json({error:a.reason||'auth_required'},401);
  try{
   const [sub,ss,mcp,folder]=await Promise.all([colabJSON('/v1beta/subscription',a.token),colabJSON('/v1beta/runtimespecs',a.token),mcpReady(a.token),validateOutputFolder(env,a.token).then(f=>({ok:true,name:f.name})).catch(e=>({ok:false,error:failureCode(e)}))]);
   const specs=(ss.runtimeSpecs||[]).filter(x=>x.eligible&&x.key?.variant==='VARIANT_GPU'&&['T4','L4','A100'].includes(x.key?.accelerator)&&['SHAPE_STANDARD','SHAPE_HIGHMEM'].includes(x.key?.shape)).map(x=>({gpu:x.key.accelerator,shape:x.key.shape}));
   return json({tier:sub.tier,paid:paidTier(sub.tier),mcp_ready:mcp.ok,mcp_error:mcp.error||null,output_ready:folder.ok,output_name:folder.name||null,output_error:folder.error||null,specs,compute_balance_available:false});
  }catch(e){return json({error:safeError(e)},502)}
 }
 if(req.method==='GET'&&u.pathname==='/api/bootstrap'){
  const jobs=await env.OAUTH_DB.prepare('SELECT * FROM imagegen_jobs WHERE email=? ORDER BY active DESC,created DESC LIMIT 10').bind(s.row.email).all();
  const csrf=await issueDeployToken(env,s.row.sid_hash);
  return json({account:s.row.email,refresh_available:goodToken(s.data.refresh),csrf,jobs:await Promise.all(jobs.results.map(j=>fastPublic(env,j)))});
 }
 if(req.method==='POST'&&u.pathname==='/api/jobs'){
  if(!validOrigin(req))return json({error:'invalid_origin'},403);
  if(Number(req.headers.get('Content-Length')||0)>20000)return json({error:'request_too_large'},413);
  let f;try{f=await req.json()}catch{return json({error:'invalid_json'},400)}
  if(await validateDeployToken(env,f.csrf,s.row.sid_hash))return json({error:'invalid_csrf'},403);
  if(!jidOK(f.id)||typeof f.prompt!=='string'||!f.prompt.trim()||f.prompt.length>4000||!['T4','L4','A100'].includes(f.gpu)||!['SHAPE_STANDARD','SHAPE_HIGHMEM'].includes(f.shape)||![f.width,f.height].every(n=>Number.isInteger(n)&&n>=256&&n<=1280&&n%16===0)||!(Number.isInteger(f.steps)&&f.steps>=1&&f.steps<=12)||!(Number.isInteger(f.seed)&&f.seed>=0&&f.seed<=4294967295)||f.allow_compute!==true)return json({error:'invalid_generation_parameters'},400);
  let existing=await jobRow(env,f.id);
  if(existing){if(existing.email!==s.row.email)return json({error:'not_found'},404);if(existing.stage==='queued')await ensureWorkflow(env,f.id);return json(await fastPublic(env,existing),200)}
  if(!goodToken(s.data.refresh))return json({error:'long_lived_token_required',login:'/auth/google/start'},401);
  const a=await accessFor(env,s);if(!a.ok)return json({error:a.reason||'auth_required',login:'/session'},401);
  try{await validateOutputFolder(env,a.token)}catch(e){return json({error:failureCode(e)},403)}
  const cfg={prompt:f.prompt.trim(),gpu:f.gpu,shape:f.shape,width:f.width,height:f.height,steps:f.steps,seed:f.seed,count:f.count??4,keep_warm:f.keep_warm!==false,build_cache:f.build_cache!==false,fast:true};
  if(!fastConfigOK(cfg))return json({error:'invalid_generation_parameters'},400);
  try{await makeFastJob(env,f.id,s,cfg)}
  catch{const active=await env.OAUTH_DB.prepare('SELECT * FROM imagegen_jobs WHERE email=? AND active=1').bind(s.row.email).first();if(active)return json({error:'active_job_exists',job:await fastPublic(env,active)},409);throw new GenError('job_insert_failed')}
  const accepted=await ensureWorkflow(env,f.id);
  if(!accepted)await jobUpdate(env,f.id,{detail:'工作流程暫時未確認；可重試提交相同任務（不重複建立 GPU）。'});
  return json(await fastPublic(env,await jobRow(env,f.id)),202);
 }
 const m=u.pathname.match(/^\/api\/jobs\/([a-f0-9-]{36})(?:\/(image|cancel|cleanup|retry|append|finish))?$/);
 if(!m||!jidOK(m[1]))return json({error:'not_found'},404);
 const id=m[1],row=await jobRow(env,id);
 if(!row||row.email!==s.row.email)return json({error:'not_found'},404);
 if(req.method==='GET'&&!m[2]){
  const v=await fastPublic(env,row);
  // The background Workflow reads and persists progress. Browser polls only D1,
  // preventing one GPU session from receiving concurrent status requests.
  if(row.stage==='running'&&!row.cancel_requested&&!v.report_received)v.report_error='等待後端主動讀取 Colab 狀態';
  return json(v);
 }
 if(req.method==='GET'&&m[2]==='image'){
  let fileId=row.result_file;const n=Number(u.searchParams.get('n')||0);if(n){if(!Number.isInteger(n)||n<1)return json({error:'invalid_result_number'},400);const result=await env.OAUTH_DB.prepare('SELECT file_id FROM imagegen_fast_results WHERE job_id=? AND n=? AND ready=1').bind(id,n).first();fileId=result?.file_id;}
  if(!fileId)return json({error:'image_not_ready'},404);
  const a=await accessFor(env,s);if(!a.ok)return json({error:'auth_required'},401);
  const r=await genFetch('https://www.googleapis.com/drive/v3/files/'+encodeURIComponent(fileId)+'?alt=media',a.token);
  if(!r.ok)return json({error:'image_download_failed'},r.status);
  return new Response(r.body,{headers:{...headers,'Content-Type':'image/png','Content-Disposition':'inline; filename="imagegen-'+id+'.png"'}})
 }
 if(req.method!=='POST'||!validOrigin(req))return json({error:'invalid_method_or_origin'},403);
 let f;try{f=await req.json()}catch{return json({error:'invalid_json'},400)}
 if(await validateDeployToken(env,f.csrf,s.row.sid_hash))return json({error:'invalid_csrf'},403);
 if(m[2]==='append'&&row.fast_session&&row.active&&row.stage==='running'&&!row.cancel_requested){
  const q={id:f.command_id,prompt:String(f.prompt||'').trim(),width:f.width,height:f.height,steps:f.steps,seed:f.seed,count:f.count??4};
  if(!jidOK(q.id)||!fastConfigOK(q)||f.allow_compute!==true)return json({error:'invalid_generation_parameters'},400);
  const fs=await fastSession(env,id);
  if(fs?.last_command===q.id)return json(await fastPublic(env,await jobRow(env,id)),200);
  const r=await env.OAUTH_DB.prepare("UPDATE imagegen_fast_sessions SET pending=?,last_command=?,requested_count=requested_count+?,append_count=append_count+1 WHERE job_id=? AND closed=0 AND pending IS NULL AND warm_until>? AND EXISTS(SELECT 1 FROM imagegen_jobs WHERE id=? AND active=1 AND cancel_requested=0 AND stage='running')").bind(JSON.stringify(q),q.id,q.count,id,now(),id).run();
  if(r.meta?.changes!==1)return json({error:'warm_session_unavailable'},409);
  return json(await fastPublic(env,await jobRow(env,id)),202);
 }
 if(m[2]==='finish'&&row.fast_session&&row.active){
  await env.OAUTH_DB.prepare('UPDATE imagegen_fast_sessions SET warm_until=0 WHERE job_id=? AND pending IS NULL').bind(id).run();
  return json(await fastPublic(env,await jobRow(env,id)));
 }
 if(m[2]==='retry'&&row.stage==='queued'){await ensureWorkflow(env,id);return json(await fastPublic(env,await jobRow(env,id)))}
 if(m[2]==='cancel'&&row.active){
  await jobUpdate(env,id,{cancel_requested:1,detail:'已要求取消，清理專屬 GPU'});
  // Do not terminate the durable workflow. It must finish cleanup even if the browser closes.
  return json(await fastPublic(env,await jobRow(env,id)));
 }
 if(m[2]==='cleanup'&&row.active&&row.stage==='cleanup_failed'){
  const a=await accessFor(env,s);if(!a.ok)return json({error:'auth_required'},401);
  if(!row.cipher)return json({error:'cleanup_credentials_missing'},409);
  const data=await unseal(env,{sid_hash:'job:'+id,email:row.email,cipher:row.cipher});
  await jobUpdate(env,id,{cipher:await seal(env,'job:'+id,row.email,{...data,access:s.data.access,access_exp:s.data.access_exp,refresh:s.data.refresh,scopes:s.data.scopes})});
  try{await scheduleCleanup(env,id,row.workflow_instance||id,row.cleanup_target_stage||'failed',row.cleanup_detail||'原任務未完成');return json(await fastPublic(env,await jobRow(env,id)),202)}
  catch(e){return json({error:'cleanup_not_confirmed'},502)}
 }
 return json({error:'invalid_job_action'},409);
}

const APP_JS="\n'use strict';\nconst $=id=>document.getElementById(id);\nconst labels={idle:'Pipeline 待命',queued:'已排入佇列',checking:'驗證帳號及 GPU',provisioning:'申請 GPU',running:'執行模型',environment:'安裝環境',weights:'準備模型',loading:'載入模型',inference:'生成圖片',saving:'儲存 PNG',ready:'圖片已生成',cleanup:'釋放 GPU',done:'完成',failed:'任務失敗',cancelled:'已取消',cleanup_failed:'GPU 清理待確認'};\nconst phases=['等待提交','帳號 / GPU / MCP / Drive 檢查','配置 GPU','建立 Jupyter 工作階段','啟動 Python','安裝套件','匯入套件 / CUDA','比對模型清單','傳輸模型權重','驗證模型檔案','VRAM / NF4 測試','載入 Transformer','載入 Text Encoder','載入 VAE','組合 Pipeline','逐步推論','生成 PNG','上傳 Google Drive','釋放 GPU','完成'];\nconst levels=[2,5,10,16,20,24,29,33,36,56,59,62,69,74,78,81,92,95,98,100];\nfunction phaseOf(j){\n if(j.stage==='done')return 19;\n if(j.stage==='cleanup'||j.stage==='cleanup_failed')return 18;\n if(j.stage==='saving')return 17;\n if(j.cancel_requested)return 18;\n if(j.stage==='checking')return 1;\n if(j.stage==='provisioning')return /Jupyter/.test(j.detail)?3:2;\n if(Number.isInteger(j.progress_phase))return Math.max(4,Math.min(16,j.progress_phase));\n const d=j.progress_detail||'';\n if(j.progress_stage==='environment')return 5;\n if(j.progress_stage==='weights')return j.bytes_total?8:7;\n if(j.progress_stage==='loading')return /Transformer/.test(d)?11:/Text Encoder/.test(d)?12:/VAE/.test(d)?13:10;\n if(j.progress_stage==='inference')return 15;\n if(['saving','ready'].includes(j.progress_stage))return 16;\n if(j.stage==='running')return 4;\n return 0;\n}\nconst errors={warm_session_unavailable:'Pipeline 已釋放、正在處理另一批，或工作階段已到時限。請等待後再開始。',drive_output_folder_not_configured:'尚未設定 Google Drive 輸出資料夾。',drive_output_folder_not_writable:'指定的 Google Drive 輸出資料夾無法寫入；請檢查資料夾權限。',drive_output_verify_failed:'圖片已上傳，但未通過輸出資料夾驗證。',workflow_step_config_invalid:'背景工作流程設定不相容',colab_process_not_started_or_no_report:'Colab Python 未啟動或未收到第一次回報',progress_heartbeat_timeout:'超過 3 分鐘未收到 Colab 心跳，已停止並清理專屬 GPU。',generation_timeout:'生圖超過任務時間上限，已停止並清理專屬 GPU。',paid_colab_required:'Google 回報帳號未訂閱 Pro / Pro+；請確認付費方案及 Compute Units。',selected_gpu_or_shape_not_eligible:'所選 GPU／RAM 規格不適用於目前帳號，請改選支援的規格。',long_lived_token_required:'需要首次取得 Refresh Token，請重新授權。',auth_required:'Google 授權已過期，請重新登入。',invalid_csrf:'授權表單逾時，請重新整理。',active_job_exists:'已有任務進行中，請等待完成或取消。',unexpected_service_error:'服務發生未預期的錯誤；請查看執行狀態。',python_inference_failed:'Python 推論失敗，請查看詳細狀態。',cleanup_not_confirmed:'仍無法確認 GPU 已釋放；請再試一次或到 Colab 管理 Runtime。',mcp_not_ready:'官方 Colab MCP 尚未可用；未啟動 GPU。請先檢查 Google Cloud 專案的 Colab API 與 OAuth 授權。'};\nlet current=null,lastPhase=0,lastProgress=0,lastJobId='',lastPoll=0,initial=false,pending=null,appendId=null,timer=null,lastImage='',lastGallery='',polling=false,availableSpecs=[];\nfunction setMsg(message,warning=false){$('message').textContent=message||'';$('message').className=warning?'alert warn':'alert';}\nfunction canAppend(j=current){return !!(j?.active&&!j.cancel_requested&&j.warm_until>Math.floor(Date.now()/1000));}\nlet screenLock=null,screenPending=false,screenWanted=false;\nasync function syncScreenLock(wanted=screenWanted){screenWanted=!!wanted;if(!screenWanted||document.visibilityState!==\"visible\"){if(screenLock){const old=screenLock;screenLock=null;try{await old.release()}catch{}}return;}if(screenLock||screenPending||!navigator.wakeLock)return;screenPending=true;try{const lock=await navigator.wakeLock.request(\"screen\");if(!screenWanted||document.visibilityState!==\"visible\"){await lock.release();return;}screenLock=lock;lock.addEventListener(\"release\",()=>{if(screenLock===lock)screenLock=null;});}catch{}finally{screenPending=false;}}\ndocument.addEventListener(\"visibilitychange\",()=>syncScreenLock());\nfunction setBusy(v){syncScreenLock(v);const warm=canAppend();$('generate').disabled=(v&&!warm)||!initial||(!warm&&!availableSpecs.some(x=>x.gpu===$('gpu').value&&x.shape===$('shape').value));$('generate').textContent=warm?'追加生圖（使用目前 Pipeline）':'開始自動生圖';for(const el of $('generate-form').querySelectorAll('textarea,input,select'))el.disabled=v&&(!warm||['gpu','shape','keep-warm','build-cache'].includes(el.id));}\nfunction fmtTime(t){return t?new Date(t*1000).toLocaleString('zh-TW',{hour12:false}):''}\nasync function call(url,options={}){\n const r=await fetch(url,{credentials:'same-origin',cache:'no-store',...options,headers:{Accept:'application/json',...(options.headers||{})}});\n let x;try{x=await r.json()}catch{throw Error('伺服器未回傳 JSON (HTTP '+r.status+')')}\n if(!r.ok){const e=Error(errors[x.error]||x.error||('HTTP '+r.status));e.data=x;e.status=r.status;throw e}\n return x;\n}\nasync function bootstrap(){return call('/api/bootstrap')}\nfunction draw(j){\n if(lastJobId!==j.id){lastJobId=j.id;lastPhase=0;lastProgress=0;}\n current=j;lastPoll=Date.now();setBusy(j.active);\n const terminal=['failed','cancelled'].includes(j.stage),cleaning=['cleanup','cleanup_failed'].includes(j.stage)||(j.active&&j.cancel_requested),pause=cleaning;\n const phase=terminal||cleaning?Math.max(j.last_progress_phase||0,lastPhase):phaseOf(j);\n const key=j.active&&j.cancel_requested?'cancelled':j.progress_stage||j.stage;\n $('badge').textContent=j.active&&j.cancel_requested?'取消／清理中':terminal||cleaning?labels[j.stage]:phases[phase]||labels[key]||key;\n if(j.progress_stage==='idle'&&j.active)$('badge').textContent='Pipeline 待命';\n $('badge').dataset.state=j.stage;\n let n=levels[phase]||0;\n if(phase===8&&j.bytes_total)n=36+Math.round(19*Math.min(1,(j.bytes_done||0)/j.bytes_total));\n if(phase===15&&j.total)n=81+Math.round(10*Math.min(1,(j.step||0)/j.total));\n if((terminal||cleaning)&&phase>=lastPhase){lastPhase=phase;lastProgress=Math.max(lastProgress,n)}\n if(!terminal&&!pause){lastProgress=Math.max(lastProgress,n);lastPhase=Math.max(lastPhase,phase)}\n $('bar').value=j.stage==='done'?100:lastProgress;\n $('percent').textContent=j.stage==='done'?'100%':terminal?'已停止':cleaning?'GPU 清理中 · 生圖 '+Math.min(99,lastProgress)+'%':Math.min(99,lastProgress)+'%';\n $('detail').textContent=j.active&&j.cancel_requested?'已要求取消，等待專屬 GPU 釋放':(terminal||cleaning?(errors[j.detail]||j.detail||''):(errors[j.progress_detail]||j.progress_detail||errors[j.detail]||j.detail||''));\n const measures=[j.fast?'圖片 '+(j.results?.length||0)+' / '+j.requested_count:'',j.gpu?'GPU '+j.gpu:'',j.source?'模型：'+j.source:'',Number.isFinite(j.vram_mb)?'VRAM '+j.vram_mb+' MiB':'',j.bytes_total?'權重 '+((j.bytes_done||0)/1e9).toFixed(2)+' / '+(j.bytes_total/1e9).toFixed(2)+' GB':'',j.files_total?'檔案 '+(j.files_done||0)+' / '+j.files_total:'',j.total?'推論 '+(j.step||0)+' / '+j.total:'','建立：'+fmtTime(j.created)];\n $('meta').textContent=measures.filter(Boolean).join(' · ');\n const list=$('phase-list');list.replaceChildren();\n if(!terminal||phase>0)for(let i=1;i<phases.length;i++){\n  const el=document.createElement('div');\n  const state=i===18&&cleaning?'●':i===18&&terminal?'✓':i<phase?'✓':i===phase?(j.stage==='done'?'✓':terminal||cleaning?'■':'●'):'○';\n  el.textContent=state+' '+phases[i];el.style.color=i===phase?'#9ed4ff':i<phase?'#83c7a0':'#8291a7';\n  if(i===phase)el.style.fontWeight='700';\n  list.appendChild(el);\n }\n updateLive();\n if(j.active&&!j.cancel_requested&&!j.cleanup_required)setMsg('任務執行中，進度將自動更新。');\n $('finish').hidden=!canAppend(j);\n const cacheLabels={checking:'檢查快取',hit:'已使用永久 NF4 快取',miss:'使用原始模型',building:'正在建立 NF4 快取',ready:'NF4 快取已完整保存',failed:'NF4 快取未完成（原始模型仍保留）',disabled:'不建立快取'};\n $('cache-status').textContent=j.fast?(cacheLabels[j.cache_state]||''):'';\n const gallery=j.results||[],galleryKey=j.id+':'+gallery.map(r=>r.n).join(',');\n if(lastGallery!==galleryKey){lastGallery=galleryKey;$('gallery').replaceChildren();for(const r of gallery){const a=document.createElement('button');a.type='button';a.textContent='第 '+r.n+' 張 · Seed '+r.seed;a.onclick=()=>{lastImage=r.image;$('image').src=r.image;$('image').hidden=false;$('placeholder').hidden=true;$('download').href=r.image;$('download').download='imagegen-'+j.id+'-'+r.n+'.png';$('download').hidden=false;$('drive').href=r.drive_url;$('drive').hidden=false};$('gallery').appendChild(a)}if(gallery.length)$('gallery').children[gallery.length-1].onclick()}\n $('cancel').hidden=!j.active||j.cancel_requested||j.stage==='cleanup'||j.stage==='cleanup_failed';\n $('cleanup').hidden=!j.cleanup_required;\n $('retry').hidden=j.stage!=='queued';\n if(!gallery.length&&j.has_image&&j.image!==lastImage){\n  lastImage=j.image;$('image').src=j.image;$('image').hidden=false;$('placeholder').hidden=true;$('download').href=j.image;$('download').download='imagegen-'+j.id+'.png';$('download').hidden=false;$('drive').href=j.drive_url;$('drive').hidden=false;\n }else if(!gallery.length&&!j.has_image&&lastImage){lastImage='';$('image').removeAttribute('src');$('image').hidden=true;$('placeholder').hidden=false;$('download').hidden=true;$('drive').hidden=true}\n if(!j.active){clearTimeout(timer);timer=null;pending=null;if(j.stage==='done')setMsg('生圖完成，PNG 已存入您的 Google Drive。');else if(j.stage==='cancelled')setMsg('任務已取消，GPU 已確認釋放。');else setMsg(errors[j.detail]||'任務未完成：'+j.detail,true);}\n else if(j.cleanup_required){clearTimeout(timer);timer=null;setMsg(j.cleanup_retry_remaining>0?'GPU 清理尚未確認，系統會自動重試（剩餘 '+j.cleanup_retry_remaining+' 次）；確認釋放前不會新建 GPU。':'GPU 清理自動重試已達上限，請按重試；確認釋放前不會新建 GPU。',true)}\n else if(canAppend(j))setMsg('Pipeline 已就緒：可修改 Prompt / Seed 並追加，或立即釋放 GPU。');\n else if(j.cancel_requested)setMsg('正在取消；等待後端確認 GPU 已釋放。');\n}\nfunction updateLive(){\n if(!current)return;\n const j=current,now=Math.floor(Date.now()/1000),elapsed=Math.max(0,now-j.created);\n const fmt=s=>Math.floor(s/60)+' 分 '+s%60+' 秒';\n const last=j.report_received||j.report_updated||0,age=last?Math.max(0,now-last):null;\n const warm=canAppend(j);if(warm){const remain=Math.max(0,j.warm_until-now);$('live').textContent='Pipeline 待命 · 剩餘 '+remain+' 秒後自動釋放 GPU · 已追加 '+(j.append_count??0)+' 次（不限次數）';return;}if(j.active&&j.warm_until&&j.warm_until<=now)setBusy(true);\n const status=j.stage==='running'&&!j.cancel_requested?(last?(age>45?'Colab 狀態可能已停滯（'+age+' 秒未收到新回報）':'Colab 最後心跳 '+age+' 秒前'):(j.report_error||'等待後端首次讀取 Colab 狀態；不虛增進度')):'後端狀態 '+fmtTime(j.updated);\n $('live').textContent=(j.active?'已執行 '+fmt(elapsed)+' · ':'')+status+(j.active&&Date.now()-lastPoll>25000?' · 網頁查詢暫未更新':'');\n $('live').style.color=j.active&&j.stage==='running'&&(age===null||age>45)?'#f3c28a':'#91a2b9';\n}\nsetInterval(updateLive,1000);\nfunction schedule(){clearTimeout(timer);if(document.visibilityState==='visible'&&navigator.onLine&&current?.active)timer=setTimeout(poll,current.cleanup_required?10000:5000)}\nasync function poll(){\n if(polling||!current?.id||!navigator.onLine||document.visibilityState!=='visible')return;\n polling=true;\n try{const j=await call('/api/jobs/'+current.id);draw(j)}\n catch(e){setMsg(e.status===401?'授權已過期，請重新登入。原生圖流程仍由後端處理。':'暫時無法查詢進度，正在重試：'+e.message,true);if(e.status===401){$('login').hidden=false;current=null}}\n finally{polling=false;schedule()}\n}\nasync function action(name){\n if(!current)return;const id=current.id;\n try{const b=await bootstrap();const j=await call('/api/jobs/'+id+'/'+name,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({csrf:b.csrf})});draw(j);schedule()}\n catch(e){setMsg(e.message,true)}\n}\n$('finish').onclick=()=>action('finish');$('cancel').onclick=()=>action('cancel');$('cleanup').onclick=()=>action('cleanup');$('retry').onclick=()=>action('retry');\n$('generate-form').onsubmit=async evt=>{\n evt.preventDefault();if((current?.active&&!canAppend())||!initial)return;\n if(canAppend()){try{const b=await bootstrap();appendId=appendId||crypto.randomUUID();const j=await call('/api/jobs/'+current.id+'/append',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({command_id:appendId,csrf:b.csrf,prompt:dynamicPrompt(),width:+$('width').value,height:+$('height').value,steps:+$('steps').value,seed:+$('seed').value,count:+$('count').value,allow_compute:true})});appendId=null;draw(j);schedule()}catch(e){setMsg(e.message,true);if(e.status===409)appendId=null;}return;}\n setBusy(true);setMsg('提交任務並驗證 Colab 資格…');\n try{\n  const b=await bootstrap();if(!b.refresh_available){$('login').hidden=false;throw Error(errors.long_lived_token_required)}\n  const p={id:pending?.id||crypto.randomUUID(),prompt:dynamicPrompt(),gpu:$('gpu').value,shape:$('shape').value,width:+$('width').value,height:+$('height').value,steps:+$('steps').value,seed:+$('seed').value,count:+$('count').value,keep_warm:$('keep-warm').value==='1',build_cache:$('build-cache').checked,allow_compute:true};\n  pending=p;\n  const j=await call('/api/jobs',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({...p,csrf:b.csrf})});\n  draw(j);schedule();\n }catch(e){if(e.data?.job){draw(e.data.job);schedule()}else{setBusy(false);setMsg(e.message+'；無法確認是否提交時，再按開始會使用同一任務 ID。',true);if(e.status===401)$('login').hidden=false;}}\n};\n$('random-seed').onclick=()=>{$('seed').value=crypto.getRandomValues(new Uint32Array(1))[0]};\n\nfunction updateAvailable(){\n const gpu=$('gpu').value,shape=$('shape').value;\n const ok=availableSpecs.some(x=>x.gpu===gpu&&x.shape===shape);\n $('generate').disabled=!initial||(!ok&&!canAppend())||!!current?.active&&!canAppend();\n if(initial&&!ok)$('preflight').textContent='目前選擇的 GPU／RAM 組合不可用；請選擇其他組合。';\n else if(initial)$('preflight').textContent='付費 Colab、MCP、輸出資料夾與所選 GPU 資格已確認。請自行確認 Compute Units 餘額。';\n}\n$('gpu').onchange=updateAvailable;$('shape').onchange=updateAvailable;\n(async()=>{try{\n const b=await bootstrap();$('account').textContent=b.account;$('auth-status').textContent=b.refresh_available?'已登入 · OAuth 自動續期':'短效授權 · 需重新授權';\n const j=b.jobs.find(x=>x.active)||b.jobs[0];if(j){draw(j);if(j.active)poll();else schedule()}\n if(!b.refresh_available){$('login').hidden=false;setMsg(errors.long_lived_token_required,true);$('preflight').textContent='請先取得長效 OAuth 授權。';return}\n const v=await call('/api/preflight');availableSpecs=v.specs||[];\n initial=v.paid&&v.mcp_ready&&availableSpecs.length>0&&v.output_ready===true;\n if(!v.paid)$('preflight').textContent=errors.paid_colab_required;\n else if(!v.mcp_ready)$('preflight').textContent=errors.mcp_not_ready+' '+(v.mcp_error||'');\n else if(!v.output_ready)$('preflight').textContent='Drive 輸出資料夾檢查失敗：'+(errors[v.output_error]||v.output_error||'無法寫入');\n else if(!availableSpecs.length)$('preflight').textContent='目前沒有可用的 GPU 規格。';\n if(initial){\n  // Never upgrade automatically to a more expensive accelerator.\n  const chosen=availableSpecs.find(x=>x.gpu===$('gpu').value&&x.shape===$('shape').value)||\n   availableSpecs.find(x=>x.gpu===$('gpu').value)||availableSpecs.find(x=>x.gpu==='T4'&&x.shape==='SHAPE_HIGHMEM')||availableSpecs.find(x=>x.gpu==='T4');\n  if(chosen){$('gpu').value=chosen.gpu;$('shape').value=chosen.shape}\n  for(const o of $('gpu').options)o.disabled=!availableSpecs.some(x=>x.gpu===o.value);\n  updateAvailable();\n }\n setBusy(!!current?.active);\n if(initial)updateAvailable();\n}catch(e){$('preflight').textContent='資格檢查失敗：'+e.message;setMsg(e.message,true);if(e.status===401)$('login').hidden=false}})();\n\n\nfunction dynamicPrompt(){return $('prompt').value.trim()+($('dynamic-pose').checked?'\\n[RANDOM_POSE]':'')+($('dynamic-seed').checked?'\\n[RANDOM_SEED]':'');}\n\nlet resuming=false;\nasync function resumeStatus(){\n if(resuming||polling||document.visibilityState!=='visible'||!navigator.onLine)return;\n resuming=true;clearTimeout(timer);\n try{\n  const b=await bootstrap();\n  const j=b.jobs.find(x=>x.active)||b.jobs[0];\n  if(j)draw(j);\n  updateLive();\n  await syncScreenLock(!!current?.active);\n }catch(e){setMsg(e.status===401?'請重新登入；已提交的任務仍由後端管理。':'重新同步失敗，稍後重試：'+e.message,true);if(e.status===401)$('login').hidden=false;}\n finally{resuming=false;schedule();}\n}\ndocument.addEventListener('visibilitychange',()=>{if(document.visibilityState==='visible')resumeStatus();else clearTimeout(timer);});\nwindow.addEventListener('focus',resumeStatus);\nwindow.addEventListener('pageshow',resumeStatus);\nwindow.addEventListener('online',resumeStatus);\nwindow.addEventListener('offline',()=>{clearTimeout(timer);setMsg('網路暫時中斷；已提交的任務仍由後端管理。');});\nsetInterval(()=>{if(document.visibilityState==='visible'&&navigator.onLine&&!current?.active)resumeStatus();},30000);\n";
export default {async scheduled(controller,env,ctx){await reconcileJobs(env)},async fetch(req,env){
 const u=new URL(req.url);if(u.origin!==BASE)return json({error:'invalid_origin'},403);if(u.pathname==='/imagegen-app.js'&&req.method==='GET')return new Response(APP_JS,{headers:{...headers,'Content-Type':'application/javascript; charset=utf-8'}});if(u.pathname.startsWith('/fast/'))return handleFast(req,env,u);if(u.pathname.startsWith('/job-progress/')){try{return await receiveProgress(req,env,u.pathname.slice(14))}catch{return json({error:'progress_write_failed'},502)}}if(u.pathname.startsWith('/model-file/')){try{const m=u.pathname.match(/^\/model-file\/([a-f0-9-]{36})\/([A-Za-z0-9_-]+)$/);return m?await serveModelFile(req,env,m[1],m[2]):json({error:'not_found'},404)}catch{return json({error:'model_transfer_failed'},502)}}if(u.pathname.startsWith('/api/')){try{return await handleGenAPI(req,env,u)}catch(e){return json({error:safeError(e)},e instanceof GenError?e.status:502)}}if(u.pathname==='/'&&req.method==='GET')return new Response(null,{status:303,headers:{...headers,Location:BASE+'/session'}});if(u.pathname==='/session/action'&&req.method==='POST'){try{return await sessionAction(req,env)}catch{return json({error:'session_action_failed'},502)}}if(u.pathname==='/session'&&req.method==='GET'){try{const s=await readSession(req,env);if(!s){if(requestCookie(req,LOGOUT_COOKIE)==='1'||u.searchParams.get('manual')==='1')return await sessionPage(env,null);return silentRedirect();}if(s.data.access_exp<=now()+60){const a=await accessFor(env,s);if(!a.ok){if(['reauthorization_required','refresh_token_missing'].includes(a.reason))return silentRedirect();return await sessionPage(env,s,a,[],502);}return await sessionPage(env,s,{ok:true,access_token_refreshed:a.refreshed,refresh_token_available:goodToken(s.data.refresh)});}return await sessionPage(env,s)}catch{return json({error:'session_store_unavailable'},503)}}if(req.method==='GET'&&(u.pathname==='/auth/google/start'||u.pathname==='/auth/google/silent'||u.pathname==='/deploy/notebook')){try{const existing=await readSession(req,env);if(existing&&!(u.pathname==='/auth/google/start'&&!goodToken(existing.data.refresh))&&!(u.pathname==='/auth/google/silent'&&existing.data.access_exp<=now()+60))return new Response(null,{status:303,headers:{...headers,Location:BASE+'/session'}})}catch{return json({error:'session_store_unavailable'},503)}}const deploying=u.pathname==='/deploy/notebook/start'&&req.method==='POST';if(deploying){const origin=req.headers.get('Origin');const site=req.headers.get('Sec-Fetch-Site');if(u.origin!==BASE||(origin&&origin!=='null'&&origin!==BASE)||(site&&site!=='same-origin'))return json({error:'invalid_origin',retry:BASE+'/deploy/notebook'},403);if((!origin||origin==='null')&&site!=='same-origin')return json({error:'invalid_origin',retry:BASE+'/deploy/notebook'},403);let csrf;try{csrf=(await req.formData()).get('csrf')}catch{return json({error:'invalid_deploy_form',retry:BASE+'/deploy/notebook'},400)}if(!ready(env))return json({error:'oauth_not_configured'},503);const reason=await validateDeployToken(env,csrf);if(reason)return json({error:'invalid_deploy_csrf',reason,retry:BASE+'/deploy/notebook?v=130'},403);}if(req.method!=='GET'&&!deploying)return json({error:'method_not_allowed'},405);if(u.pathname==='/deploy/notebook'&&req.method==='GET'){if(u.origin!==BASE)return json({error:'invalid_origin'},403);if(!ready(env))return json({error:'oauth_not_configured'},503);return deployPage(env);}
 if(u.pathname==='/'||u.pathname==='/health')return json({service:'ai-image-generator-free',version:GEN_VERSION+'-auto-colab',status:'online',oauth_ready:ready(env),config:config(env),callback:CALLBACK,gpu:'T4',width:768,height:1280,model:'Z-Image-Turbo',generation_enabled:!!env.GENERATE_WORKFLOW,mcp_probe_enabled:true,paid_colab_required:true,automatic_workflow:!!env.GENERATE_WORKFLOW,token_persistence:!!env.OAUTH_DB,session_endpoint:BASE+'/session',silent_oauth_enabled:true,oauth_strategy:'refresh_then_prompt_none',notebook_mode:true,notebook_deploy_enabled:true,requested_scopes:SCOPES.split(' ')},200,req.headers.get('Origin')==='https://sharnchen.github.io'?{'Access-Control-Allow-Origin':'https://sharnchen.github.io','Vary':'Origin'}:{});
 if(u.pathname==='/auth/google/start'||u.pathname==='/auth/google/silent'||deploying){
  const silent=u.pathname==='/auth/google/silent';
  if(u.origin!==BASE||!ready(env))return json({error:'oauth_not_configured',config:config(env)},503);
  const state=random(),verifier=random(),challenge=b64(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(verifier)));
  const q=new URLSearchParams({client_id:env.GOOGLE_CLIENT_ID,redirect_uri:CALLBACK,response_type:'code',scope:SCOPES,state,code_challenge:challenge,code_challenge_method:'S256',access_type:'offline',include_granted_scopes:'true',prompt:silent?'none':'consent select_account',login_hint:env.ALLOWED_GOOGLE_EMAIL});
  const authUrl='https://accounts.google.com/o/oauth2/v2/auth?'+q;
  const oauthCookie=cookieName+'='+state+'.'+verifier+'.'+(deploying?'deploy':silent?'silent':'check')+'; Path=/; Secure; HttpOnly; SameSite=Lax; Max-Age=900';
  if(deploying){
   const escapeAttr=s=>s.replace(/&/g,'&amp;').replace(/"/g,'&quot;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
   const html='<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>V1.3 Google 授權</title><h1>步驟 2：Google OAuth 授權</h1><p>部署表單驗證成功。請在本分頁繼續登入指定 Google 帳號，完成 Notebook 上傳。</p><p><a href="'+escapeAttr(authUrl)+'" rel="noreferrer">繼續 Google 登入及授權</a></p><p>請在 15 分鐘內完成授權，不要重新整理此 POST 結果頁。</p><p><a href="/deploy/notebook?v=130">重新開始部署</a></p></html>';
   return new Response(html,{status:200,headers:{...headers,'Content-Type':'text/html; charset=utf-8','Set-Cookie':oauthCookie,'Content-Security-Policy':"default-src 'none'; form-action 'none'; frame-ancestors 'none'; base-uri 'none'"}});
  }
  return new Response(null,{status:303,headers:{...headers,Location:authUrl,'Set-Cookie':oauthCookie}});
 }
 if(u.pathname==='/auth/google/callback'){
  const end=(body,status=200)=>json(body,status,{'Set-Cookie':clear});
  if(u.origin!==BASE||!ready(env))return end({error:'oauth_not_configured'},503);
  const [state,verifier,intent]=readCookie(req).split('.');
  if(!state||!verifier||state!==u.searchParams.get('state'))return end({error:'invalid_oauth_state',reason:!state||!verifier?'cookie_missing_or_expired':'state_mismatch',retry:BASE+'/auth/google/start'},400);
  const code=u.searchParams.get('code');if(!code||u.searchParams.has('error')){const rawError=u.searchParams.get('error');const reason=['login_required','interaction_required','consent_required','account_selection_required','access_denied'].includes(rawError)?rawError:'authorization_not_completed';if(intent==='silent')return sessionPage(env,null,{silent_login:false,reason,interactive_login_required:true},[clear],401);return end({error:reason},400);}
  let stage='token_request';
  try{
   const body=new URLSearchParams({client_id:env.GOOGLE_CLIENT_ID,client_secret:env.GOOGLE_CLIENT_SECRET,code,code_verifier:verifier,redirect_uri:CALLBACK,grant_type:'authorization_code'});
   const tr=await fetch('https://oauth2.googleapis.com/token',{method:'POST',headers:{'Content-Type':'application/x-www-form-urlencoded','Accept':'application/json'},body:body.toString(),redirect:'manual'});
   if(!tr.ok){let reason='unknown';try{const x=await tr.json();if(['invalid_client','invalid_grant','invalid_request','unauthorized_client','unsupported_grant_type','invalid_scope','access_denied','temporarily_unavailable'].includes(x.error))reason=x.error}catch{}return end({error:'token_exchange_failed',stage,http_status:tr.status,reason,retry:BASE+'/auth/google/start'},400)}
   stage='token_response';const t=await tr.json();if(!t.access_token)return end({error:'missing_access_token'},400);
   stage='userinfo_request';
   if(typeof t.access_token!=='string'||!/^[!-~]+$/.test(t.access_token))return end({error:'invalid_access_token_format'},502);
   const identityAttempts=[];
   let user=null,identityEndpoint=null;
   for(const [name,url] of [['oidc','https://openidconnect.googleapis.com/v1/userinfo'],['oauth2_v2','https://www.googleapis.com/oauth2/v2/userinfo']]){
    try{
     const r=await fetch(url,{method:'GET',headers:{Authorization:'Bearer '+t.access_token,Accept:'application/json'},redirect:'manual'});
     identityAttempts.push({endpoint:name,http_status:r.status});
     if(!r.ok)continue;
     const data=await r.json();
     const verified=name==='oidc'?data.email_verified:data.verified_email;
     if(typeof data.email!=='string'||typeof verified!=='boolean')continue;
     user={email:data.email,email_verified:verified};identityEndpoint=name;break;
    }catch(e){identityAttempts.push({endpoint:name,error_type:e instanceof TypeError?'TypeError':e instanceof SyntaxError?'SyntaxError':'Error'})}
   }
   if(!user)return end({error:'identity_check_failed',stage,attempts:identityAttempts,retry:BASE+'/auth/google/start'},502);
   if(user.email_verified!==true||String(user.email||'').toLowerCase()!==env.ALLOWED_GOOGLE_EMAIL.trim().toLowerCase()){if(intent==='silent')return sessionPage(env,null,{silent_login:false,reason:'account_not_allowed',interactive_login_required:true},[clear],403);return end({error:'account_not_allowed'},403);}
   stage='persist_session';
   const granted=String(t.scope||'').split(/\s+/).filter(Boolean);
   if(!allScopes(granted)){if(intent==='silent')return sessionPage(env,null,{silent_login:false,reason:'required_scope_missing',interactive_login_required:true},[clear],403);return end({error:'required_scope_missing',granted_scopes:granted},403);}
   if(intent!=='silent'&&!goodToken(t.refresh_token))return end({error:'refresh_token_missing',retry:BASE+'/auth/google/start'},400);
   const saved=await saveNewSession(req,env,user.email.toLowerCase(),t,intent==='silent');
   if(!saved)return end({error:'session_persistence_failed'},502);
   const cookies=[clear,sessionCookie(saved.sid,saved.session.row.expires_at-now()),logoutClear];
   let result={authorized:true,account:user.email,tokens_persisted:true,refresh_token_available:goodToken(saved.session.data.refresh),authorization_mode:intent==='silent'?'prompt_none':'interactive',drive_file_granted:true,gpu_created:false};
   try{
    if(intent==='deploy'){const deployment=await deployNotebook(t.access_token);result.deployment=deployment;if(deployment.ok)await updateSession(env,saved.session,{...saved.session.data,notebook:deployment.file_id});}
    else{Object.assign(result,await apiReport(env,t.access_token));const nb=await findNotebook(t.access_token);result.notebook=nb;if(nb.ok&&nb.found)await updateSession(env,saved.session,{...saved.session.data,notebook:nb.file_id});}
   }catch{result.operation_error='api_check_or_deployment_failed';}
   return sessionPage(env,saved.session,result,cookies);
  }catch(e){return end({error:'oauth_or_api_network_error',stage,error_type:e instanceof TypeError?'TypeError':e instanceof SyntaxError?'SyntaxError':'Error',retry:BASE+'/auth/google/start'},502)}
 }
 return json({error:'not_found'},404);
}};