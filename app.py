import argparse, json, os, time, uuid, pathlib, threading, re, sys
from datetime import datetime, timezone
import requests, websocket
from fastapi import FastAPI, HTTPException, Request as WebRequest
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
BASE=pathlib.Path(__file__).resolve().parent
TOKEN=BASE/'.token.json'; ACTIVE=BASE/'.active-runtime.json'; OUTPUT=BASE/'outputs'; OUTPUT.mkdir(exist_ok=True)
API='https://colaboratory.googleapis.com'
SCOPES=['openid','https://www.googleapis.com/auth/userinfo.email','https://www.googleapis.com/auth/colaboratory','https://www.googleapis.com/auth/drive.readonly','https://www.googleapis.com/auth/drive.file']
LOCK=threading.RLock(); JOBS={}; app=FastAPI(); DEMO=os.getenv('IMAGEGEN_DEMO')=='1'
class APIError(Exception):
    def __init__(self, status, detail): self.status=status; super().__init__(f'HTTP {status}: {detail}')
class RuntimeLost(Exception): pass
def save_private(path,data):
    fd=os.open(str(path),os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600)
    with os.fdopen(fd,'w') as f: f.write(data)
    try: path.chmod(0o600)
    except OSError: pass
def creds():
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    if not TOKEN.exists(): raise RuntimeError('尚未授權：請先執行 python app.py auth')
    c=Credentials.from_authorized_user_file(str(TOKEN),SCOPES)
    if not c.valid:
        c.refresh(Request()); save_private(TOKEN,c.to_json())
    return c
def api(method,path,**kwargs):
    r=requests.request(method,API+path,headers={'Authorization':'Bearer '+creds().token},timeout=45,**kwargs)
    if not r.ok:
        try: detail=r.json()['error']['status']
        except Exception: detail='Google API request failed'
        raise APIError(r.status_code,detail)
    return r.json() if r.content else {}
def account():
    if DEMO: return {'email':'demo (no Google access)','demo':True}
    c=creds(); r=requests.get('https://openidconnect.googleapis.com/v1/userinfo',headers={'Authorization':'Bearer '+c.token},timeout=15); r.raise_for_status(); return {'email':r.json().get('email','authorized')}
def update(j,stage,detail='',**kw):
    with LOCK:
        j.update(stage=stage,detail=detail,updated=time.time(),**kw)
        if not j['logs'] or j['logs'][-1]['detail']!=detail or j['logs'][-1]['stage']!=stage:
            j['logs'].append(dict(time=time.strftime('%H:%M:%S'),stage=stage,detail=detail)); j['logs']=j['logs'][-300:]
def operation(op):
    deadline=time.monotonic()+600
    while not op.get('done'):
        if time.monotonic()>deadline: raise RuntimeError('Runtime operation timeout; cleanup required')
        time.sleep(3); op=api('GET','/v1/'+op['name'])
    if op.get('error'): raise RuntimeError('Colab operation failed: '+str(op['error'].get('code')))
    return op.get('response',{})
def remove_runtime(name):
    if not re.fullmatch(r'runtimes/imagegen-[a-f0-9]{24}',name): raise RuntimeError('Refusing to delete unrelated runtime')
    if ACTIVE.exists():
        rec=json.loads(ACTIVE.read_text())
        if rec.get('runtime')==name and rec.get('requestId') and not rec.get('operation'):
            op=api('POST','/v1beta/runtimes',params={'requestId':rec['requestId'],'runtimeId':name.split('/')[1]},json={'runtimeSpec':rec['runtimeSpec']})
            if op.get('name'):
                rec['operation']=op['name']; save_private(ACTIVE,json.dumps(rec))
        if rec.get('runtime')==name and rec.get('operation'):
            op=api('GET','/v1/'+rec['operation'])
            try: operation(op)
            except RuntimeError:
                op=api('GET','/v1/'+rec['operation'])
                if not op.get('done'): raise
    for i in range(3):
        try:
            op=api('DELETE','/v1beta/'+name)
            if op.get('name','').startswith('operations/'): operation(op)
            try: api('GET','/v1beta/'+name)
            except APIError as e:
                if e.status==404: return
                raise
        except APIError as e:
            if e.status==404: return
            if e.status not in (429,500,502,503,504): raise
        except requests.RequestException: pass
        time.sleep(2**i)
    raise RuntimeError('Runtime deletion not confirmed; use cleanup command')
PROXY_CACHE={}
def proxy(name,method,path,**kwargs):
    for attempt in range(2):
        now=time.monotonic(); entry=PROXY_CACHE.get(name)
        if not entry or now-entry[0]>30:
            entry=(now,api('GET','/v1beta/'+name)['connectionInfo']); PROXY_CACHE[name]=entry
        info=entry[1]; url=info['url'].rstrip('/')
        if not url.startswith('https://'): raise RuntimeError('Invalid runtime URL')
        r=requests.request(method,url+path,headers={'X-Colab-Runtime-Proxy-Token':info['token']},timeout=45,**kwargs)
        if r.status_code in (401,403):
            PROXY_CACHE.pop(name,None)
            if method=='GET' and attempt==0: continue
        return r
def submit(name,code):
    r=proxy(name,'POST','/api/kernels',json={'name':'python3'}); r.raise_for_status(); kernel=r.json()['id']
    info=api('GET','/v1beta/'+name)['connectionInfo']; sid=uuid.uuid4().hex
    from urllib.parse import urlencode
    url=info['url'].rstrip('/').replace('https://','wss://',1)+f'/api/kernels/{kernel}/channels?'+urlencode({'session_id':sid,'colab-runtime-proxy-token':info['token']})
    ws=websocket.create_connection(url,header=['X-Colab-Runtime-Proxy-Token: '+info['token']],timeout=20,suppress_origin=True)
    msg={'header':{'msg_id':uuid.uuid4().hex,'username':'imagegen','session':sid,'date':datetime.now(timezone.utc).isoformat(),'msg_type':'execute_request','version':'5.3'},'parent_header':{},'metadata':{},'content':{'code':code,'silent':False,'store_history':False,'allow_stdin':False,'stop_on_error':True,'user_expressions':{}},'channel':'shell','buffers':[]}
    try: ws.send(json.dumps(msg)); return ws,msg['header']['msg_id']
    except Exception: ws.close(); raise
def poll_remote(j,name,ws,mid):
    deadline=time.monotonic()+5400; last=time.monotonic(); root='/files/content/imagegen-'+j['id']; got_status=False
    try:
        while time.monotonic()<deadline:
            if j['cancel']: raise RuntimeError('Cancelled')
            try:
                if ws:
                    ws.settimeout(.2)
                    try:
                        raw=ws.recv(); msg=json.loads(raw) if isinstance(raw,str) else {}
                        if msg.get('parent_header',{}).get('msg_id')==mid and msg.get('msg_type',msg.get('header',{}).get('msg_type'))=='error':
                            raise RuntimeError('Remote Python execution failed: '+str(msg.get('content',{}).get('ename','error')))
                    except websocket.WebSocketTimeoutException: pass
                    except (websocket.WebSocketException,OSError): ws.close(); ws=None
                r=proxy(name,'GET',root+'/status.json')
                if r.status_code==200:
                    s=r.json(); got_status=True; last=time.monotonic()
                    update(j,s['stage'],s.get('detail',''),metrics={k:v for k,v in s.items() if k not in ('stage','detail','updated')})
                    if s['stage']=='failed': raise RuntimeError(s['detail'])
                    if s['stage']=='ready':
                        img=proxy(name,'GET',root+'/result.png'); img.raise_for_status()
                        if not img.content.startswith(b'\x89PNG\r\n\x1a\n'): raise RuntimeError('Invalid image response')
                        (OUTPUT/(j['id']+'.png')).write_bytes(img.content); j['image']=True; return
                elif r.status_code not in (404,429,500,502,503,504): r.raise_for_status()
            except APIError as e:
                if e.status==404: raise RuntimeLost('Runtime was reclaimed')
                if e.status not in (429,500,502,503,504): raise
            except requests.RequestException: pass
            if time.monotonic()-last>180 or (not got_status and time.monotonic()-last>90): raise RuntimeError('No progress response; stopping rather than duplicate inference')
            time.sleep(2)
        raise RuntimeError('Maximum job duration reached')
    finally:
        if ws: ws.close()
class Generate(BaseModel):
    prompt:str=Field(min_length=1,max_length=4000)
    folder:str=Field(pattern=r'^[A-Za-z0-9_-]{10,200}$')
    gpu:str=Field(default='T4',pattern=r'^(T4|L4|A100)
    width:int=Field(default=768,ge=256,le=1024,multiple_of=16)
    height:int=Field(default=1280,ge=256,le=1280,multiple_of=16)
    steps:int=Field(default=9,ge=1,le=12)
    seed:int=Field(default=42,ge=0,le=2**32-1)
def run(j,params):
    try:
        if DEMO:
            for stage,label in [('auth','Demo only'),('runtime','Mock runtime'),('environment','Mock setup'),('weights','Mock Drive read'),('loading','Mock load')]:
                if j['cancel']: raise RuntimeError('Cancelled')
                update(j,stage,label); time.sleep(.5)
            for step in range(1,params.steps+1):
                if j['cancel']: raise RuntimeError('Cancelled')
                update(j,'inference',f'Mock step {step}/{params.steps}',metrics={'step':step,'total':params.steps}); time.sleep(.2)
            for stage in ('saving','unloading','ready','cleanup'):
                if j['cancel']: raise RuntimeError('Cancelled')
                update(j,stage,'Mock only'); time.sleep(.25)
            update(j,'done','模擬完成（未生成圖片、未使用 GPU）',terminal=True); return
        update(j,'auth','Checking account and Drive access'); account()
        rr=requests.get('https://www.googleapis.com/drive/v3/files/'+params.folder,params={'fields':'id,mimeType,name','supportsAllDrives':'true'},headers={'Authorization':'Bearer '+creds().token},timeout=30); rr.raise_for_status()
        if rr.json()['mimeType']!='application/vnd.google-apps.folder': raise RuntimeError('Drive folder ID is not a folder')
        specs=api('GET','/v1beta/runtimespecs').get('runtimeSpecs',[])
        candidates=[]
        for spec in specs:
            key=spec.get('key',spec.get('runtimeSpec',{}))
            if spec.get('eligible') and key.get('variant')=='VARIANT_GPU' and key.get('accelerator')==params.gpu: candidates.append(key)
        if not candidates: raise RuntimeError('Selected GPU is not eligible for this account')
        candidates.sort(key=lambda k:k.get('shape')!='SHAPE_HIGHMEM'); spec=candidates[0]
        for attempt in range(4):
            if j['cancel']: raise RuntimeError('Cancelled')
            name='runtimes/imagegen-'+uuid.uuid4().hex[:24]; save_private(ACTIVE,json.dumps({'runtime':name,'account':account()['email']}))
            lost=False; success=False; err=None
            try:
                update(j,'runtime',f'Creating {params.gpu} GPU (attempt {attempt+1}/4)',runtime=name,retries=attempt)
                reqid=str(uuid.uuid4()); payload={'runtimeSpec':spec}; rec=json.loads(ACTIVE.read_text()); rec['requestId']=reqid; rec['runtimeSpec']=spec; save_private(ACTIVE,json.dumps(rec))
                for n in range(3):
                    try: op=api('POST','/v1beta/runtimes',params={'requestId':reqid,'runtimeId':name.split('/')[1]},json=payload); break
                    except APIError as e:
                        if n==0 and e.status in (400,401,403,404,429):
                            rec=json.loads(ACTIVE.read_text()); rec.pop('requestId',None); save_private(ACTIVE,json.dumps(rec))
                        raise
                    except requests.RequestException:
                        if n==2: raise
                        time.sleep(2**n)
                if op.get('name'):
                    rec=json.loads(ACTIVE.read_text()); rec['operation']=op['name']; save_private(ACTIVE,json.dumps(rec))
                operation(op)
                if j['cancel']: raise RuntimeError('Cancelled')
                cfg=params.model_dump()|{'id':j['id'],'drive_token':creds().token}
                update(j,'environment','Starting Python kernel')
                ws,mid=submit(name,'CFG = '+repr(cfg)+'\n'+(BASE/'remote_job.py').read_text()); cfg.pop('drive_token',None)
                poll_remote(j,name,ws,mid); success=True
            except RuntimeLost as e: lost=True; err=str(e)
            except Exception as e: err=str(e)[:240] if isinstance(e,(RuntimeError,APIError)) else type(e).__name__+' (credentials hidden)'
            finally:
                update(j,'cleanup','Deleting owned GPU runtime')
                try: remove_runtime(name); ACTIVE.unlink(missing_ok=True)
                except Exception: update(j,'cleanup_failed','GPU release not confirmed; run python app.py cleanup before retrying',terminal=True); return
                finally: PROXY_CACHE.pop(name,None)
            if success: update(j,'done','Image saved; GPU runtime released',terminal=True); return
            if not lost or attempt==3: raise RuntimeError(err or 'Job failed')
            update(j,'recovery',f'Runtime lost; retry {attempt+1}/3'); time.sleep(5*2**attempt)
    except Exception as e:
        message='Cancelled' if j['cancel'] else (str(e)[:300] if isinstance(e,(RuntimeError,APIError)) else type(e).__name__+' (see configuration)')
        update(j,'cancelled' if j['cancel'] else 'failed',message,terminal=True)
@app.middleware('http')
async def local_only(request:WebRequest,call_next):
    if request.headers.get('host','').split(':')[0] not in ('127.0.0.1','localhost'): return JSONResponse({'detail':'Local access only'},403)
    if request.method not in ('GET','HEAD') and request.headers.get('origin') not in ('http://127.0.0.1:8765','http://localhost:8765'): return JSONResponse({'detail':'Invalid origin'},403)
    response=await call_next(request); response.headers['Cache-Control']='no-store'; return response
@app.get('/')
def index(): return HTMLResponse((BASE/'index.html').read_text())
@app.get('/api/account')
def get_account():
    try: return account()
    except Exception: return {'email':None,'detail':'尚未授權或授權失效；請執行 python app.py auth'}
@app.post('/api/jobs')
def start(p:Generate):
    with LOCK:
        if ACTIVE.exists() or any(not j['terminal'] for j in JOBS.values()): raise HTTPException(409,'Active job or cleanup pending')
        j={'id':uuid.uuid4().hex,'stage':'queued','detail':'Queued','terminal':False,'cancel':False,'image':False,'logs':[],'started':time.time(),'metrics':{}}; JOBS[j['id']]=j
        threading.Thread(target=run,args=(j,p),daemon=True).start(); return {'id':j['id']}
@app.get('/api/jobs/{jid}')
def status(jid:str):
    with LOCK:
        if jid not in JOBS: raise HTTPException(404)
        return dict(JOBS[jid])
@app.post('/api/jobs/{jid}/cancel')
def cancel(jid:str):
    with LOCK:
        if jid not in JOBS: raise HTTPException(404)
        JOBS[jid]['cancel']=True; return {'ok':True}
@app.get('/api/jobs/{jid}/image')
def image(jid:str):
    if not re.fullmatch('[a-f0-9]{32}',jid): raise HTTPException(404)
    p=OUTPUT/(jid+'.png')
    if not p.exists(): raise HTTPException(404)
    return FileResponse(p,media_type='image/png')
if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('command',choices=['auth','serve','cleanup'],nargs='?',default='serve'); args=parser.parse_args()
    if args.command=='auth':
        from google_auth_oauthlib.flow import InstalledAppFlow
        if ACTIVE.exists(): sys.exit('Finish cleanup before switching accounts')
        flow=InstalledAppFlow.from_client_secrets_file(str(BASE/'client_secret.json'),SCOPES)
        c=flow.run_local_server(port=0,prompt='select_account consent',access_type='offline'); save_private(TOKEN,c.to_json()); print(account()['email'])
    elif args.command=='cleanup':
        if ACTIVE.exists():
            x=json.loads(ACTIVE.read_text())
            if account()['email']!=x['account']: sys.exit('Use original account to release this runtime')
            remove_runtime(x['runtime']); ACTIVE.unlink(); print('Runtime released')
        else: print('No pending runtime')
    else:
        import uvicorn; uvicorn.run(app,host='127.0.0.1',port=8765)
)
    width:int=Field(default=768,ge=256,le=1024,multiple_of=16)
    height:int=Field(default=768,ge=256,le=1024,multiple_of=16)
    steps:int=Field(default=9,ge=1,le=12)
    seed:int=Field(default=42,ge=0,le=2**32-1)
def run(j,params):
    try:
        if DEMO:
            for stage,label in [('auth','Demo only'),('runtime','Mock runtime'),('environment','Mock setup'),('weights','Mock Drive read'),('loading','Mock load')]:
                if j['cancel']: raise RuntimeError('Cancelled')
                update(j,stage,label); time.sleep(.5)
            for step in range(1,params.steps+1):
                if j['cancel']: raise RuntimeError('Cancelled')
                update(j,'inference',f'Mock step {step}/{params.steps}',metrics={'step':step,'total':params.steps}); time.sleep(.2)
            for stage in ('saving','unloading','ready','cleanup'):
                if j['cancel']: raise RuntimeError('Cancelled')
                update(j,stage,'Mock only'); time.sleep(.25)
            update(j,'done','模擬完成（未生成圖片、未使用 GPU）',terminal=True); return
        update(j,'auth','Checking account and Drive access'); account()
        rr=requests.get('https://www.googleapis.com/drive/v3/files/'+params.folder,params={'fields':'id,mimeType,name','supportsAllDrives':'true'},headers={'Authorization':'Bearer '+creds().token},timeout=30); rr.raise_for_status()
        if rr.json()['mimeType']!='application/vnd.google-apps.folder': raise RuntimeError('Drive folder ID is not a folder')
        specs=api('GET','/v1beta/runtimespecs').get('runtimeSpecs',[])
        candidates=[]
        for spec in specs:
            key=spec.get('key',spec.get('runtimeSpec',{}))
            if spec.get('eligible') and key.get('variant')=='VARIANT_GPU' and key.get('accelerator')==params.gpu: candidates.append(key)
        if not candidates: raise RuntimeError('Selected GPU is not eligible for this account')
        candidates.sort(key=lambda k:k.get('shape')!='SHAPE_HIGHMEM'); spec=candidates[0]
        for attempt in range(4):
            if j['cancel']: raise RuntimeError('Cancelled')
            name='runtimes/imagegen-'+uuid.uuid4().hex[:24]; save_private(ACTIVE,json.dumps({'runtime':name,'account':account()['email']}))
            lost=False; success=False; err=None
            try:
                update(j,'runtime',f'Creating {params.gpu} GPU (attempt {attempt+1}/4)',runtime=name,retries=attempt)
                reqid=str(uuid.uuid4()); payload={'runtimeSpec':spec}; rec=json.loads(ACTIVE.read_text()); rec['requestId']=reqid; rec['runtimeSpec']=spec; save_private(ACTIVE,json.dumps(rec))
                for n in range(3):
                    try: op=api('POST','/v1beta/runtimes',params={'requestId':reqid,'runtimeId':name.split('/')[1]},json=payload); break
                    except APIError as e:
                        if n==0 and e.status in (400,401,403,404,429):
                            rec=json.loads(ACTIVE.read_text()); rec.pop('requestId',None); save_private(ACTIVE,json.dumps(rec))
                        raise
                    except requests.RequestException:
                        if n==2: raise
                        time.sleep(2**n)
                if op.get('name'):
                    rec=json.loads(ACTIVE.read_text()); rec['operation']=op['name']; save_private(ACTIVE,json.dumps(rec))
                operation(op)
                if j['cancel']: raise RuntimeError('Cancelled')
                cfg=params.model_dump()|{'id':j['id'],'drive_token':creds().token}
                update(j,'environment','Starting Python kernel')
                ws,mid=submit(name,'CFG = '+repr(cfg)+'\n'+(BASE/'remote_job.py').read_text()); cfg.pop('drive_token',None)
                poll_remote(j,name,ws,mid); success=True
            except RuntimeLost as e: lost=True; err=str(e)
            except Exception as e: err=str(e)[:240] if isinstance(e,(RuntimeError,APIError)) else type(e).__name__+' (credentials hidden)'
            finally:
                update(j,'cleanup','Deleting owned GPU runtime')
                try: remove_runtime(name); ACTIVE.unlink(missing_ok=True)
                except Exception: update(j,'cleanup_failed','GPU release not confirmed; run python app.py cleanup before retrying',terminal=True); return
                finally: PROXY_CACHE.pop(name,None)
            if success: update(j,'done','Image saved; GPU runtime released',terminal=True); return
            if not lost or attempt==3: raise RuntimeError(err or 'Job failed')
            update(j,'recovery',f'Runtime lost; retry {attempt+1}/3'); time.sleep(5*2**attempt)
    except Exception as e:
        message='Cancelled' if j['cancel'] else (str(e)[:300] if isinstance(e,(RuntimeError,APIError)) else type(e).__name__+' (see configuration)')
        update(j,'cancelled' if j['cancel'] else 'failed',message,terminal=True)
@app.middleware('http')
async def local_only(request:WebRequest,call_next):
    if request.headers.get('host','').split(':')[0] not in ('127.0.0.1','localhost'): return JSONResponse({'detail':'Local access only'},403)
    if request.method not in ('GET','HEAD') and request.headers.get('origin') not in ('http://127.0.0.1:8765','http://localhost:8765'): return JSONResponse({'detail':'Invalid origin'},403)
    response=await call_next(request); response.headers['Cache-Control']='no-store'; return response
@app.get('/')
def index(): return HTMLResponse((BASE/'index.html').read_text())
@app.get('/api/account')
def get_account():
    try: return account()
    except Exception: return {'email':None,'detail':'尚未授權或授權失效；請執行 python app.py auth'}
@app.post('/api/jobs')
def start(p:Generate):
    with LOCK:
        if ACTIVE.exists() or any(not j['terminal'] for j in JOBS.values()): raise HTTPException(409,'Active job or cleanup pending')
        j={'id':uuid.uuid4().hex,'stage':'queued','detail':'Queued','terminal':False,'cancel':False,'image':False,'logs':[],'started':time.time(),'metrics':{}}; JOBS[j['id']]=j
        threading.Thread(target=run,args=(j,p),daemon=True).start(); return {'id':j['id']}
@app.get('/api/jobs/{jid}')
def status(jid:str):
    with LOCK:
        if jid not in JOBS: raise HTTPException(404)
        return dict(JOBS[jid])
@app.post('/api/jobs/{jid}/cancel')
def cancel(jid:str):
    with LOCK:
        if jid not in JOBS: raise HTTPException(404)
        JOBS[jid]['cancel']=True; return {'ok':True}
@app.get('/api/jobs/{jid}/image')
def image(jid:str):
    if not re.fullmatch('[a-f0-9]{32}',jid): raise HTTPException(404)
    p=OUTPUT/(jid+'.png')
    if not p.exists(): raise HTTPException(404)
    return FileResponse(p,media_type='image/png')
if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('command',choices=['auth','serve','cleanup'],nargs='?',default='serve'); args=parser.parse_args()
    if args.command=='auth':
        from google_auth_oauthlib.flow import InstalledAppFlow
        if ACTIVE.exists(): sys.exit('Finish cleanup before switching accounts')
        flow=InstalledAppFlow.from_client_secrets_file(str(BASE/'client_secret.json'),SCOPES)
        c=flow.run_local_server(port=0,prompt='select_account consent',access_type='offline'); save_private(TOKEN,c.to_json()); print(account()['email'])
    elif args.command=='cleanup':
        if ACTIVE.exists():
            x=json.loads(ACTIVE.read_text())
            if account()['email']!=x['account']: sys.exit('Use original account to release this runtime')
            remove_runtime(x['runtime']); ACTIVE.unlink(); print('Runtime released')
        else: print('No pending runtime')
    else:
        import uvicorn; uvicorn.run(app,host='127.0.0.1',port=8765)
