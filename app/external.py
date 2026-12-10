"""v21 external llama.cpp runner. All inference stays on the local computer."""
import argparse, hashlib, json, os, re, sys, threading, time, webbrowser, subprocess, atexit, shutil
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from urllib.error import HTTPError
import main
from pipeline import request_for

ROOT=main.ROOT
TESTS=('v22-rag','v22-direct')
def endpoint(value):
    value=value.strip().rstrip('/')
    if value.endswith('/v1'):value=value[:-3]
    p=urlparse(value)
    if p.scheme!='http' or p.hostname not in ('127.0.0.1','localhost','::1') or p.username or p.password or p.path or p.query or p.fragment:
        raise ValueError('Нужен локальный адрес, например http://127.0.0.1:8080')
    return value
def get_json(url, payload=None, timeout=10):
    req=Request(url,data=json.dumps(payload).encode() if payload is not None else None,
                headers={'Content-Type':'application/json'})
    try:
        with urlopen(req,timeout=timeout) as resp:return json.load(resp)
    except HTTPError as e:
        raise RuntimeError(f'HTTP {e.code}: '+e.read().decode('utf8',errors='replace')[:800]) from e
SETTINGS=ROOT/'launch_settings.json'

def load_settings():
    try:return main.read(SETTINGS)
    except (OSError, ValueError):return {}

def backend_for(api):
    try:
        data=get_json(api+'/api/tags',timeout=1.5)
        if isinstance(data.get('models'),list):return 'ollama'
    except Exception:pass
    return 'llama.cpp'

def discover_server(saved):
    urls=[saved.get('api','')]+[f'http://127.0.0.1:{port}' for port in (11434,8080,8000,8081,1234,8771)]
    for url in dict.fromkeys(urls):
        if not url:continue
        try:
            url=endpoint(url)
            models=list_models(url,timeout=1.5)
            if not models:continue
            if saved.get('api')==url and saved.get('model') in models:return url,saved['model']
            qwen=[m for m in models if 'qwen' in m.lower()]
            model=qwen[0] if len(qwen)==1 else models[0] if len(models)==1 else choose(models,'Выберите модель:')
            return url,model
        except (OSError,ValueError,RuntimeError,KeyError):continue
    return None

def try_start_ollama():
    exe=shutil.which('ollama')
    if not exe:
        candidate=Path(os.environ.get('LOCALAPPDATA',''))/'Programs/Ollama/ollama.exe'
        if candidate.is_file():exe=str(candidate)
    if not exe:return None
    api='http://127.0.0.1:11434'
    env={**os.environ,'OLLAMA_HOST':'127.0.0.1:11434'}
    logpath=ROOT/'results'/'ollama-local.log'
    logpath.parent.mkdir(parents=True,exist_ok=True)
    with logpath.open('a',encoding='utf8') as log:
        proc=subprocess.Popen([exe,'serve'],env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    def stop_owned():
        if proc.poll() is None:proc.terminate()
    atexit.register(stop_owned)
    for _ in range(30):
        try:
            models=list_models(api,timeout=1.5)
            if models:
                qwen=[m for m in models if 'qwen' in m.lower()]
                return api,qwen[0] if len(qwen)==1 else choose(models,'Выберите модель Ollama:')
        except Exception:pass
        if proc.poll() is not None:break
        time.sleep(1)
    return None

def file_prompt(title,pattern):
    try:
        import tkinter as tk
        from tkinter.filedialog import askopenfilename
        window=tk.Tk();window.withdraw();window.attributes('-topmost',True)
        value=askopenfilename(title=title,filetypes=[(title,pattern)],parent=window)
        window.destroy()
        if value:return Path(value).resolve()
    except Exception:pass
    return Path(input(title+': ').strip().strip('"')).resolve()

def start_existing(api,saved=None):
    saved=saved or {}
    exe=Path(saved.get('exe',''))
    model=Path(saved.get('gguf',''))
    if not (exe.is_file() and exe.name.lower()=='llama-server.exe' and model.is_file() and model.suffix.lower()=='.gguf'):
        print('Сервер не отвечает. Выберите установленный llama-server и файл GGUF.')
        if input('Запустить установленную модель? [д/N]: ').strip().lower() not in ('д','да','y','yes'):
            raise RuntimeError('Сначала запустите модель руководителя в llama-server.')
        exe=file_prompt('Выберите llama-server.exe','llama-server.exe')
        model=file_prompt('Выберите файл модели GGUF','*.gguf')
        ctx=input('Размер контекста [16384]: ').strip() or '16384'
        layers=input('Число GPU-слоёв (Enter — настройки llama.cpp по умолчанию): ').strip()
    else:
        ctx=str(saved.get('ctx',16384));layers=str(saved.get('layers',''))
        print('Запуск сохранённой конфигурации:',model.name)
    if not exe.is_file() or exe.name.lower()!='llama-server.exe':raise ValueError('Файл llama-server.exe не найден')
    if not model.is_file() or model.suffix.lower()!='.gguf':raise ValueError('Файл GGUF не найден')
    if not ctx.isdigit() or (layers and not layers.isdigit()):raise ValueError('Нужны целые числа')
    port=urlparse(api).port or 80
    command=[str(exe),'-m',str(model),'--host','127.0.0.1','--port',str(port),'-c',ctx]
    if layers:command+=['-ngl',layers]
    logpath=ROOT/'results'/'llama-server-local.log'
    logpath.parent.mkdir(parents=True,exist_ok=True)
    with logpath.open('a',encoding='utf8') as log:
        proc=subprocess.Popen(command,cwd=exe.parent,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    def stop_owned():
        if proc.poll() is None:proc.terminate()
    atexit.register(stop_owned)
    print('Ожидание загрузки модели. Журнал:',logpath,flush=True)
    for _ in range(240):
        if proc.poll() is not None:raise RuntimeError('llama-server завершился. Проверьте '+str(logpath))
        try:
            data=get_json(api+'/v1/models',timeout=2)
            if data.get('data'):
                return dict(api=api,exe=str(exe),gguf=str(model),ctx=ctx,layers=layers)
        except Exception:pass
        time.sleep(1)
    raise RuntimeError('Истекло время загрузки модели. Проверьте '+str(logpath))

def profile_for(model):
    slug=re.sub(r'[^a-zA-Z0-9._-]+','_',Path(model.replace('\\','/')).name)[:60].strip('._') or 'model'
    return slug+'_'+hashlib.sha256(model.encode()).hexdigest()[:10]
def choose(options, title):
    if len(options)==1:return options[0]
    print(title)
    for i,name in enumerate(options,1):print(f'{i}. {name}')
    while True:
        s=input('Номер: ').strip()
        if s.isdigit() and 1<=int(s)<=len(options):return options[int(s)-1]
def list_models(api,timeout=10):
    if backend_for(api)=='ollama':
        return [x.get('name') or x.get('model') for x in get_json(api+'/api/tags',timeout=timeout).get('models',[]) if x.get('name') or x.get('model')]
    return [x['id'] for x in get_json(api+'/v1/models',timeout=timeout).get('data',[]) if x.get('id')]
def resolve_model(api,model=None):
    models=list_models(api)
    if not models:raise RuntimeError('Сервер не вернул ни одной локальной модели.')
    if model:
        if model not in models:raise RuntimeError('Модель не найдена на сервере: '+model)
        return model
    qwen=[m for m in models if 'qwen' in m.lower()]
    return qwen[0] if len(qwen)==1 else choose(models,'Выберите локальную модель:')
def ollama_payload(req):
    return dict(model=req['model'],messages=req['messages'],format=req['response_format']['json_schema']['schema'],
                stream=False,think=False,keep_alive='15m',
                options=dict(temperature=req['temperature'],seed=req['seed'],num_predict=req['max_tokens'],num_ctx=16384))
def model_completion(api,backend,req):
    if backend=='ollama':
        payload=ollama_payload(req)
        raw=get_json(api+'/api/chat',payload,timeout=1200)
        if not raw.get('done'):raise ValueError('Ollama вернула незавершённый ответ')
        return raw,dict(finish_reason=raw.get('done_reason'),message=raw['message']),payload
    raw=get_json(api+'/v1/chat/completions',req,timeout=1200)
    return raw,raw['choices'][0],req
def payload_for(source,cards,model):
    payload=request_for(source,cards)
    payload['model']=model
    # Higher cap for v21 only; no freeform answers or automatic acceptance.
    payload['max_tokens']=1200
    return payload
def worker(test,api,model,profile):
    folder=main.RESULT_ROOT/test;folder.mkdir(parents=True,exist_ok=True)
    try:
        from architecture22 import request,full_chunks,rag_results,direct_results,NameIndex,merge
        from architecture22 import RAG_PROMPT,DIRECT_PROMPT
        main.state(test=test,stage='Проверка подключения',patent=None,started=None,model=model)
        plan=main.read(main.plan_path(test))
        backend=backend_for(api)
        rag=test=='v22-rag'
        config=dict(model=model,api=api,backend=backend,version=test,temperature=0,seed=42,max_tokens=1800,
            context=16384,catalog_sha256=hashlib.sha256((ROOT/'data/catalog.json').read_bytes()).hexdigest(),
            plan_sha256=hashlib.sha256(main.plan_path(test).read_bytes()).hexdigest(),
            prompt_sha256=hashlib.sha256((RAG_PROMPT if rag else DIRECT_PROMPT).encode()).hexdigest())
        config['method_sha256']=hashlib.sha256((Path(__file__).parent/'architecture22.py').read_bytes()).hexdigest()
        if rag:config['retrieval_sha256']=hashlib.sha256((Path(__file__).parent/'retrieval22.py').read_bytes()).hexdigest()
        if backend=='ollama':
            try:
                details=next((m for m in get_json(api+'/api/tags').get('models',[]) if (m.get('name') or m.get('model'))==model),{})
                config['model_digest']=details.get('digest')
                config['model_details']=details.get('details')
            except Exception:pass
        conf=folder/'configuration.json'
        if conf.exists() and main.read(conf)!=config:raise RuntimeError('Конфигурация изменилась; выберите другой профиль.')
        main.write(conf,config)
        if all((folder/(r['patent']+'.json')).exists() and not main.read(folder/(r['patent']+'.json')).get('error') for r in plan):
            main.state(stage='Прогон завершён');return
        os.environ['HF_HUB_OFFLINE']=os.environ['TRANSFORMERS_OFFLINE']='1'
        if rag:
            main.state(stage='Загрузка поискового индекса')
            import torch
            from retrieval22 import Retriever21
            torch.set_num_threads(2)
            retriever=Retriever21(str(ROOT/'runtime/e5'))
        else:
            main.state(stage='Загрузка справочника для сопоставления после извлечения')
            from unified import load_catalog
            index=NameIndex(load_catalog()[0])
        for row in plan:
            if main.STOP.is_set():break
            pid=row['patent'];path=folder/(pid+'.json')
            if path.exists() and not main.read(path).get('error'):continue
            main.state(stage='Обработка',patent=pid,started=time.time())
            t=time.monotonic();record=dict(patent=pid,model=model,version=test,profile=profile,chunks=[])
            results=[];model_time=0;mapping_time=0;search_time=0
            try:
                st=time.monotonic()
                if rag:
                    source,cards=retriever.prepare(row['source'],row['full_text'])
                    sources=[source];record['candidate_ids']=list(cards)
                else:
                    sources=full_chunks(row['full_text'],row.get('field','описания'));cards=None
                    if not sources:raise ValueError('Пустой текст патента')
                search_time=time.monotonic()-st
                record['chunk_count']=len(sources)
                for i,source in enumerate(sources,1):
                    req=request(source,model,cards)
                    own=dict(index=i,total=len(sources),request=req)
                    record['chunks'].append(own)
                    mt=time.monotonic()
                    raw,choice,sent=model_completion(api,backend,req)
                    duration=time.monotonic()-mt; model_time+=duration
                    own.update(raw=raw,api_request=sent,model_seconds=round(duration,3))
                    if choice['finish_reason']!='stop':
                        # One targeted retry for length truncation, retaining both attempts.
                        if choice['finish_reason']=='length':
                            retry=request(source,model,cards,max_tokens=3000);mt=time.monotonic()
                            raw2,choice2,sent2=model_completion(api,backend,retry);dt=time.monotonic()-mt;model_time+=dt
                            own['retry']=dict(request=retry,raw=raw2,api_request=sent2,model_seconds=round(dt,3))
                            raw,choice,sent=raw2,choice2,sent2
                        if choice['finish_reason']!='stop':raise ValueError('Незавершённый ответ, фрагмент '+str(i)+': '+str(choice['finish_reason']))
                    parsed=json.loads(choice['message']['content'])
                    items=parsed['findings']
                    if not isinstance(items,list):raise ValueError('findings должен быть массивом')
                    st=time.monotonic(); resolved=rag_results(items,source,cards) if rag else direct_results(items,source,index)
                    mapping_time+=time.monotonic()-st
                    own['results']=resolved;results.extend(resolved)
                record['results']=merge(results)
            except Exception as exc:
                record['error']=str(exc);record['results']=merge(results)
            record['selected_ids']=sorted({x['selected_id'] for x in results if x.get('selected_id')})
            record['search_seconds']=round(search_time,3);record['mapping_seconds']=round(mapping_time,3)
            record['model_seconds']=round(model_time,3);record['total_seconds']=round(time.monotonic()-t,2)
            if len(record['chunks'])==1:
                c=record['chunks'][0]
                record.update(request=c.get('request'),raw=c.get('raw'),api_request=c.get('api_request'))
            main.write(path,record)
            if record.get('error','').startswith('HTTP ') or 'urlopen error' in record.get('error',''):
                raise RuntimeError('Проверьте сервер: '+record['error'])
        main.state(stage='Остановлено' if main.STOP.is_set() else 'Прогон завершён',patent=None,started=None)
    except Exception as exc:main.state(stage='Ошибка',error=str(exc),patent=None,started=None)
    finally:main.write(folder/'status.json',dict(main.STATE))

def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('test',choices=(*TESTS,'view'))
    parser.add_argument('--api')
    parser.add_argument('--model')
    parser.add_argument('--profile')
    parser.add_argument('--no-browser',action='store_true')
    args=parser.parse_args()
    for name in ('catalog.json','v20.json'):
        if not (ROOT/'data'/name).is_file():raise RuntimeError('Нет data/'+name+'. Распакуйте полный комплект с данными.')
    if args.test=='view':
        profiles=[p.name for p in (ROOT/'results').glob('*') if p.is_dir() and (p/'profile.json').exists()]
        if not profiles:print('Пока нет результатов внешней модели.');return
        profile=args.profile or choose(profiles,'Выберите профиль результатов:')
        model=main.read(ROOT/'results'/profile/'profile.json')['model'];api=None
    else:
        saved=load_settings()
        detected=None if args.api or args.model else discover_server(saved)
        if not detected and not args.api and not args.model and not saved.get('exe'):
            detected=try_start_ollama()
        if detected:
            api,model=detected
            print('Автоматически обнаружена модель:',model,'по адресу',api,flush=True)
        elif args.api:
            api=endpoint(args.api);model=resolve_model(api,args.model)
        else:
            api=endpoint(saved.get('api') or 'http://127.0.0.1:8080')
            if not saved.get('exe'):
                user_api=input('Сервер не обнаружен. Укажите адрес, если он уже запущен [Enter — 8080]: ').strip()
                if user_api:api=endpoint(user_api)
            try:model=resolve_model(api,args.model)
            except Exception:
                saved=start_existing(api,saved)
                model=resolve_model(api,args.model)
        if not args.api:
            main.write(SETTINGS,{**saved,'api':api,'model':model})
        profile=args.profile or profile_for(backend_for(api)+'_'+model)
    if not re.fullmatch(r'[A-Za-z0-9_.-]{1,100}',profile) or profile in ('.','..'):raise ValueError('Некорректный профиль')
    main.RESULT_ROOT=ROOT/'results'/profile;main.RESULT_ROOT.mkdir(parents=True,exist_ok=True)
    meta=main.RESULT_ROOT/'profile.json'
    if meta.exists() and main.read(meta)['model']!=model:raise ValueError('Профиль принадлежит другой модели')
    if not meta.exists():main.write(meta,dict(model=model,profile=profile))
    main.TESTS=TESTS
    main.HTML_PATH=ROOT/"app/index22.html"
    main.state(model=model,stage='Просмотр результатов' if args.test=='view' else 'Подготовка')
    main.PORT=8770
    server=main.ThreadingHTTPServer(('127.0.0.1',main.PORT),main.Handler)
    task=None
    if args.test!='view':
        task=threading.Thread(target=worker,args=(args.test,api,model,profile));task.start()
    url=f'http://127.0.0.1:{main.PORT}/?test={args.test if args.test!="view" else "v22-rag"}'
    print('Модель:',model,'Профиль:',profile,'Отчёт:',url,flush=True)
    if not args.no_browser:webbrowser.open(url)
    try:server.serve_forever()
    except KeyboardInterrupt:main.STOP.set()
    finally:
        server.server_close()
        if task:task.join()
if __name__=='__main__':
    try:run()
    except Exception as exc:print('Ошибка:',exc, file=sys.stderr);sys.exit(1)







