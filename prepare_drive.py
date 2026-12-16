"""One-time model import; creates a new Drive folder, never overwrites existing models."""
import os, pathlib, argparse
from huggingface_hub import snapshot_download
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from app import creds
p=argparse.ArgumentParser(); p.add_argument('--local-model', help='Existing complete local Diffusers directory'); p.add_argument('--parent',help='Optional writable Drive parent ID'); args=p.parse_args()
root=pathlib.Path(args.local_model or snapshot_download('Tongyi-MAI/Z-Image-Turbo',token=os.environ.get('HF_TOKEN') or False))
if not (root/'model_index.json').is_file(): raise SystemExit('Missing model_index.json')
api=build('drive','v3',credentials=creds(),cache_discovery=False)
def mkdir(name,parent=None):
    body={'name':name,'mimeType':'application/vnd.google-apps.folder'}
    if parent: body['parents']=[parent]
    return api.files().create(body=body,fields='id',supportsAllDrives=True).execute()['id']
def upload(folder, parent):
    for f in sorted(folder.iterdir()):
        if f.name.startswith('.') or f.name.endswith('.md'): continue
        if f.is_dir(): upload(f,mkdir(f.name,parent)); continue
        req=api.files().create(body={'name':f.name,'parents':[parent]},media_body=MediaFileUpload(str(f),chunksize=16*1024*1024,resumable=True),fields='id',supportsAllDrives=True)
        result=None
        while result is None:
            status,result=req.next_chunk(num_retries=3)
            if status: print(f.name,round(status.progress()*100),'%',flush=True)
        print('Uploaded',f.name,flush=True)
fid=mkdir('Z-Image-Turbo',args.parent); print('New model folder ID:',fid,flush=True); upload(root,fid); print('Model folder ready:',fid)
