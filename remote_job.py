# Executed inside a fresh Colab kernel. CFG supplied by controller; no refresh token.
import os, json, time, pathlib, hashlib, subprocess, sys, gc
from urllib.parse import quote
import requests
root = pathlib.Path('/content') / ('imagegen-' + CFG['id'])
root.mkdir(exist_ok=True)
status = root / 'status.json'
def report(stage, detail='', **kw):
    tmp = status.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(stage=stage, detail=detail, updated=time.time(), **kw)))
    tmp.replace(status)
def drive_get(path, **kwargs):
    r = requests.get('https://www.googleapis.com/drive/v3/'+path, headers={'Authorization':'Bearer '+CFG['drive_token']}, timeout=120, **kwargs)
    r.raise_for_status(); return r
def sync_folder(fid, target):
    target.mkdir(parents=True, exist_ok=True)
    page=None; seen=set()
    while True:
        params={'q':f"'{fid}' in parents and trashed = false",'fields':'nextPageToken,files(id,name,mimeType,size,md5Checksum)','pageSize':1000,'supportsAllDrives':'true','includeItemsFromAllDrives':'true'}
        if page: params['pageToken']=page
        data=drive_get('files',params=params).json()
        for item in data.get('files',[]):
            name=item['name']
            if name in seen or pathlib.Path(name).name!=name or name in ('.','..'): raise RuntimeError('Drive folder contains ambiguous or unsafe file names')
            seen.add(name); p=target/name
            if item['mimeType']=='application/vnd.google-apps.folder': sync_folder(item['id'],p); continue
            if item['mimeType'].startswith('application/vnd.google-apps.'): continue
            size=int(item.get('size',0)); count=0; digest=hashlib.md5(); last=0
            with drive_get('files/'+quote(item['id'],safe=''),params={'alt':'media','supportsAllDrives':'true'},stream=True) as r, p.open('wb') as f:
                for chunk in r.iter_content(4*1024*1024):
                    if not chunk: continue
                    f.write(chunk); digest.update(chunk); count+=len(chunk)
                    if time.monotonic()-last>2:
                        report('weights', name, bytes_done=count, bytes_total=size); last=time.monotonic()
            if (size and count!=size) or (item.get('md5Checksum') and digest.hexdigest()!=item['md5Checksum']): raise RuntimeError('Weight integrity check failed: '+name)
        page=data.get('nextPageToken')
        if not page: break
pipe=None
try:
    report('environment','Installing compatible inference packages')
    subprocess.run([sys.executable,'-m','pip','install','-q','diffusers>=0.36,<1','transformers>=4.57,<6','accelerate>=1.1,<2','safetensors','sentencepiece'],check=True,timeout=900,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    import torch
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    gpu=torch.cuda.get_device_name(0)
    report('weights','Reading model from Google Drive',gpu=gpu)
    model=root/'model'; sync_folder(CFG['folder'],model)
    if not (model/'model_index.json').is_file(): raise RuntimeError('Select the Diffusers Z-Image-Turbo folder containing model_index.json')
    for component in ('transformer','text_encoder','tokenizer','vae','scheduler'):
        if not (model/component).is_dir(): raise RuntimeError('Missing model component: '+component)
    report('loading','Loading Z-Image-Turbo pipeline',gpu=gpu)
    from diffusers import ZImagePipeline
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    pipe=ZImagePipeline.from_pretrained(str(model),torch_dtype=dtype,local_files_only=True,low_cpu_mem_usage=True)
    pipe.enable_model_cpu_offload()
    def callback(pipeline,step,timestep,kwargs):
        report('inference',f'Step {step+1}/{CFG["steps"]}',step=step+1,total=CFG['steps'],gpu=gpu,vram_mb=round(torch.cuda.memory_allocated()/1024**2)); return kwargs
    report('inference','Starting inference',step=0,total=CFG['steps'],gpu=gpu)
    image=pipe(prompt=CFG['prompt'],height=CFG['height'],width=CFG['width'],num_inference_steps=CFG['steps'],guidance_scale=0.0,generator=torch.Generator('cpu').manual_seed(CFG['seed']),callback_on_step_end=callback).images[0]
    report('saving','Saving PNG')
    image.save(root/'result.tmp',format='PNG'); (root/'result.tmp').replace(root/'result.png')
    report('unloading','Releasing pipeline')
    del image; del pipe; pipe=None; gc.collect(); torch.cuda.empty_cache()
    report('ready','Image ready for download',gpu=gpu)
except Exception as e:
    detail=type(e).__name__
    if isinstance(e,RuntimeError) and not isinstance(e,requests.RequestException): detail += ': '+str(e)[:400]
    if isinstance(e,requests.HTTPError): detail += ' HTTP '+str(e.response.status_code)
    report('failed',detail)
finally:
    if pipe is not None: del pipe
    gc.collect()
    if 'torch' in globals() and torch.cuda.is_available(): torch.cuda.empty_cache()
    CFG.pop('drive_token',None)
