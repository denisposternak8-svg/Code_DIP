import argparse,hashlib,json,os,shutil,subprocess,sys,time,zipfile,webbrowser
from pathlib import Path
from urllib.request import Request,urlopen
import benchmark as b
ROOT=Path(__file__).resolve().parent
MODELS=ROOT/'models';RUNTIME=ROOT/'runtime/prism';RESULTS=ROOT/'results'
BNAME='Ternary-Bonsai-2-27B-PQ2_0.gguf'
BURL='https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/resolve/6ed5e12bf84b7a63069882c91dd9e9218647d17b/'+BNAME
BHASH='3907dc1658db1f78a9826bf8d5bcb8dc65db0d466388937af57f2294fae62ec1'
BSIZE=7206168928
QTAG='qwen4:35b-a3b';QALIASES=('qwen4-35b-a3b:latest',QTAG)
def run(cmd,**kw):
    print('>',*map(str,cmd),flush=True);return subprocess.check_call(list(map(str,cmd)),cwd=ROOT,**kw)
def get(url,body=None,timeout=5):
    with urlopen(Request(url,data=json.dumps(body).encode() if body is not None else None,headers={'Content-Type':'application/json'}),timeout=timeout) as f:return json.load(f)
def executable(name,extra=()):
    path=shutil.which(name)
    if path:return path
    for p in extra:
        if Path(p).is_file():return str(p)
    raise RuntimeError('Not found: '+name)
def ollama_exe():return executable('ollama.exe',[Path(os.environ.get('LOCALAPPDATA',''))/'Programs/Ollama/ollama.exe'])
def tags():return get('http://127.0.0.1:11434/api/tags')['models']
def start_ollama():
    try:tags();return
    except Exception:pass
    exe=ollama_exe()
    log=(RESULTS/'ollama_server.log').open('a',encoding='utf8')
    subprocess.Popen([exe,'serve'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    for _ in range(60):
        try:tags();return
        except Exception:time.sleep(1)
    raise RuntimeError('Ollama did not start; check results/ollama_server.log')
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def download(url,path,size,sha):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and path.stat().st_size==size and digest(path)==sha:print('OK',path.name);return
    tmp=path.with_suffix(path.suffix+'.partial')
    need=max(0,size-(tmp.stat().st_size if tmp.exists() else 0))
    if shutil.disk_usage(path.parent).free<need+2*2**30:raise RuntimeError('Not enough disk for '+path.name)
    # curl resumes partial downloads; verify before making a file visible.
    cmd=['curl.exe','--fail','--location','--retry','3','--continue-at','-','--output',str(tmp),url]
    run(cmd)
    if tmp.stat().st_size!=size or digest(tmp)!=sha:raise RuntimeError('Checksum/size mismatch: '+str(tmp))
    tmp.replace(path)
def audit():
    RESULTS.mkdir(exist_ok=True);r={'disk_free_GiB':round(shutil.disk_usage(ROOT).free/2**30,1),'python':sys.version,'root':str(ROOT)}
    for key,cmd in {'gpu':['nvidia-smi','--query-gpu=name,memory.total,memory.free,driver_version','--format=csv'],'ram':['powershell.exe','-NoProfile','-Command','(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory']}.items():
        try:r[key]=subprocess.check_output(cmd,text=True,timeout=20).strip()
        except Exception as exc:r[key]=str(exc)
    try:r['ollama']=tags()
    except Exception as exc:r['ollama']=str(exc)
    b.save(RESULTS/'hardware.json',r);print(json.dumps(r,ensure_ascii=False,indent=2));return r
def prepare():
    RESULTS.mkdir(exist_ok=True);MODELS.mkdir(exist_ok=True);audit()
    # Keep verified originals and pinned release assets.
    download(BURL,MODELS/BNAME,BSIZE,BHASH)
    release=json.loads((ROOT/'prism_release.json').read_text(encoding='utf-8-sig'))
    cache=ROOT/'downloads';cache.mkdir(exist_ok=True)
    stamp=RUNTIME/'release_verified.json'
    if not stamp.exists() or not (RUNTIME/'llama-server.exe').is_file():
        RUNTIME.mkdir(parents=True,exist_ok=True)
        for a in release:
            p=cache/a['name'];download(a['browser_download_url'],p,a['size'],a['digest'].split(':')[1])
            with zipfile.ZipFile(p) as z:
                for info in z.infolist():
                    if info.is_dir():continue
                    # Official distribution is flat or contains a wrapper directory.
                    name=Path(info.filename).name
                    if not name:continue
                    with z.open(info) as f,(RUNTIME/name).open('wb') as o:shutil.copyfileobj(f,o)
        if not (RUNTIME/'llama-server.exe').is_file():raise RuntimeError('llama-server.exe missing')
        b.save(stamp,release)
    else:print('OK PrismML runtime')
    start_ollama();models=tags()
    if not any(x['name'] in QALIASES for x in models):
        # Ollama model storage may be on another volume. Check default location.
        target=Path(os.environ.get('OLLAMA_MODELS',str(Path.home()/'.ollama/models')))
        while not target.exists():target=target.parent
        if shutil.disk_usage(target).free<40*10**9:raise RuntimeError('Not enough disk for Qwen 4 (~37 GB).')
        run([ollama_exe(),'pull',QTAG])
    else:print('OK Qwen installed')
    audit();print('Preparation complete; models are tested separately.')
def unload_qwen():
    try:
        for m in get('http://127.0.0.1:11434/api/ps')['models']:
            if m['name'] in QALIASES:get('http://127.0.0.1:11434/api/generate',{'model':m['name'],'keep_alive':0},timeout=30)
    except Exception:pass
def bench(backend,api,model,fingerprint,run_prefix,patent=False):
    folder=RESULTS/(run_prefix+'_'+hashlib.sha256(fingerprint.encode()).hexdigest()[:10]);folder.mkdir(parents=True,exist_ok=True)
    b.save(folder/'model_identity.json',{'model':model,'fingerprint':fingerprint})
    cmd=[sys.executable,ROOT/('patent232.py' if patent=='filtered' else 'patent231.py' if patent=='direct' else 'patent23.py' if patent else 'benchmark.py'),'--backend',backend,'--api',api,'--model',model,'--run',folder.name]
    if patent:cmd+=['--identity',fingerprint]
    run(cmd)
    webbrowser.open((folder/'report.html').as_uri())
def qwen(patent=False):
    start_ollama();m=next((x for alias in QALIASES for x in tags() if x['name']==alias),None)
    if not m:raise RuntimeError('First run preparation.')
    try:bench('ollama','http://127.0.0.1:11434',m['name'],m['digest'],'v232_qwen35' if patent=='filtered' else 'v231_qwen35' if patent=='direct' else 'v23_qwen35' if patent else 'qwen35_base',patent)
    finally:unload_qwen()
def bonsai(patent=False):
    unload_qwen();p=MODELS/BNAME;exe=RUNTIME/'llama-server.exe'
    if not p.is_file() or not exe.is_file():raise RuntimeError('First run preparation.')
    if p.stat().st_size!=BSIZE or digest(p)!=BHASH:raise RuntimeError('Bonsai checksum mismatch.')
    api='http://127.0.0.1:18087';model='Bonsai-2-27B'
    import socket
    with socket.socket() as s:s.bind(('127.0.0.1',18087))
    log=(RESULTS/'bonsai_server.log').open('a',encoding='utf8')
    proc=subprocess.Popen([str(exe),'-m',str(p),'--host','127.0.0.1','--port','18087','-c','16384' if patent else '4096','-ngl','99','--parallel','1','--alias',model],cwd=RUNTIME,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    try:
        for _ in range(300):
            if proc.poll() is not None:raise RuntimeError('Bonsai server exited; see results/bonsai_server.log')
            try:
                if any(x['id']==model for x in get(api+'/v1/models')['data']):break
            except Exception:pass
            time.sleep(1)
        else:raise RuntimeError('Bonsai startup timeout')
        bench('llama',api,model,BHASH,'v232_bonsai27' if patent=='filtered' else 'v231_bonsai27' if patent=='direct' else 'v23_bonsai27' if patent else 'bonsai27_base',patent)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=30)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
        log.close()
def compare():
    from html import escape
    RESULTS.mkdir(exist_ok=True);rows=[]
    for p in sorted(RESULTS.glob('*/summary.json')):
        r=json.loads(p.read_text(encoding='utf8'))
        if 'metrics' in r:rows.append({'run':p.parent.name,**r})
    b.save(RESULTS/'comparison.json',rows)
    h=['<!doctype html><meta charset=utf-8><title>Model comparison</title><style>body{font:16px system-ui;margin:30px}td,th{padding:10px;border:1px solid #bbb}table{border-collapse:collapse}</style><h1>Сравнение без E5</h1><p>F1 слов — приближение, не экспертная физическая проверка. HF до/после отдельно от GGUF.</p><table><tr><th>Прогон</th><th>Обработано</th><th>Ошибки</th><th>с/запись</th>'+''.join('<th>'+x+' F1</th>' for x in b.FIELDS)+'</tr>']
    for r in rows:
        n=escape(r['run']);h.append(f'<tr><td><a href="{n}/report.html">{n}</a></td><td>{r["processed"]}/{r["total"]}</td><td>{r["errors"]}</td><td>{r["mean_seconds"] or 0:.2f}</td>'+''.join(f'<td>{100*(r["metrics"][k]["token_f1"] or 0):.1f}%</td>' for k in b.FIELDS)+'</tr>')
    p=RESULTS/'comparison.html';p.write_text(''.join(h)+'</table>',encoding='utf8');webbrowser.open(p.as_uri())
if __name__=='__main__':
    RESULTS.mkdir(exist_ok=True)
    try:{'prepare':prepare,'audit':audit,'qwen':qwen,'bonsai':bonsai,'compare':compare,'patent_qwen':lambda:qwen(True),'patent_bonsai':lambda:bonsai(True),'patent_direct_qwen':lambda:qwen('direct'),'patent_direct_bonsai':lambda:bonsai('direct'),'patent_filtered_qwen':lambda:qwen('filtered'),'patent_filtered_bonsai':lambda:bonsai('filtered'),'patent_compare':lambda:__import__('patent23').compare_runs()}[sys.argv[1]]()
    except Exception as e:print('ERROR:',e);sys.exit(1)
