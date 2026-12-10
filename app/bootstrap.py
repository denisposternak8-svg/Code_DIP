import os, sys, pathlib, subprocess, hashlib, urllib.request
ROOT=pathlib.Path(__file__).resolve().parents[1]
WEIGHTS=ROOT/'runtime/e5/model.safetensors'
SHA='1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477'
URL='https://huggingface.co/intfloat/multilingual-e5-small/resolve/614241f622f53c4eeff9890bdc4f31cfecc418b3/model.safetensors?download=true'
SIZE=470641600
def run(cmd,env=None):
    subprocess.check_call([str(x) for x in cmd],cwd=ROOT,env=env)
def valid_weights():
    if not WEIGHTS.is_file() or WEIGHTS.stat().st_size!=SIZE:return False
    with WEIGHTS.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()==SHA
def download_weights(python):
    if valid_weights():return
    print('Первый запуск: скачивается E5 (470 МБ), поисковая модель.',flush=True)
    code="from huggingface_hub import hf_hub_download; hf_hub_download('intfloat/multilingual-e5-small', 'model.safetensors', revision='614241f622f53c4eeff9890bdc4f31cfecc418b3', local_dir="+repr(str(WEIGHTS.parent))+")"
    env={**os.environ,'HF_HUB_DISABLE_XET':'1','HF_HUB_OFFLINE':'0','TRANSFORMERS_OFFLINE':'0'}
    try:run([python,'-c',code],env)
    except subprocess.CalledProcessError:
        print('Повтор загрузки напрямую...',flush=True)
        tmp=WEIGHTS.with_suffix('.partial')
        with urllib.request.urlopen(URL,timeout=120) as r,tmp.open('wb') as f:
            while True:
                b=r.read(1024*1024)
                if not b:break
                f.write(b)
        tmp.replace(WEIGHTS)
    if not valid_weights():raise RuntimeError('Контрольная сумма E5 не совпала.')
def ready(python):
    if not pathlib.Path(python).is_file():return False
    return subprocess.run([str(python),'-c','import torch,numpy,pymorphy3,sentence_transformers; print("RAG dependencies OK")'],cwd=ROOT).returncode==0
def setup():
    if not (3,11)<=sys.version_info[:2]<=(3,14):raise RuntimeError('Нужен Python 3.11–3.14, рекомендуется 3.12.')
    local=ROOT/'.venv/Scripts/python.exe'
    if not local.exists():
        # Reuse a tested v21 virtual environment or already installed dependencies, never modify them.
        candidates=[x/'.venv/Scripts/python.exe' for x in ROOT.parent.iterdir() if x.is_dir() and x.name.startswith('Комплект v21')]
        candidates.append(pathlib.Path(sys.executable))
        for python in candidates:
            if ready(python):
                print('Используется существующая среда:',python,flush=True)
                download_weights(python);return python
        print('Создаётся локальная среда Python.',flush=True)
        run([sys.executable,'-m','venv',ROOT/'.venv'])
    if not ready(local):
        print('Первый запуск: установка библиотек RAG.',flush=True)
        run([local,'-m','pip','install','--disable-pip-version-check','torch==2.15.0','--index-url','https://download.pytorch.org/whl/cpu'])
        run([local,'-m','pip','install','--disable-pip-version-check','-r',ROOT/'requirements.txt'])
        if not ready(local):raise RuntimeError('Не удалось подготовить зависимости Python.')
    download_weights(local)
    return local
if __name__=='__main__':
    try:
        mode=sys.argv[1]
        python=sys.executable if mode=='view' else setup()
        run([python,'-B','-s',ROOT/'app/external.py',mode])
    except Exception as e:
        print('Ошибка запуска:',e,file=sys.stderr);sys.exit(1)

