import argparse,json,re,time,statistics,hashlib,collections,html
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.parse import urlparse
ROOT=Path(__file__).resolve().parent
FIELDS=('name','input_params','object','output_params')
SYSTEM='Извлеки из данного описания физический эффект. Верни общепринятое название, входное физическое воздействие, объект и выходную физическую величину или явление. Указывай только обоснованные текстом сведения, не выдумывай конкретные значения, единицы, материалы или свойства. Если данных для поля нет, укажи пустую строку. Ответ — один JSON с полями name, input_params, object, output_params без дополнительных полей.'
SCHEMA={'type':'object','properties':{k:{'type':'string'} for k in FIELDS},'required':list(FIELDS),'additionalProperties':False}
def user_text(s):return 'Описание физического эффекта:\n'+s
def read_rows(split):return [json.loads(s) for s in (ROOT/'data'/f'{split}.jsonl').read_text(encoding='utf8').splitlines()]
def norm(s):return re.findall(r'[а-яёa-z0-9]+',s.casefold().replace('ё','е'))
def score(g,p):
    a,b=norm(g),norm(p)
    common=sum((collections.Counter(a)&collections.Counter(b)).values())
    return {'exact':bool(a) and a==b,'token_f1':2*common/(len(a)+len(b)) if a or b else 0}
def request(model,text,backend,context):
    msg=[{'role':'system','content':SYSTEM},{'role':'user','content':user_text(text)}]
    if backend=='ollama':return {'model':model,'messages':msg,'format':SCHEMA,'stream':False,'think':False,'options':{'temperature':0,'seed':42,'num_predict':700,'num_ctx':context}}
    return {'model':model,'messages':msg,'temperature':0,'seed':42,'max_tokens':700,'chat_template_kwargs':{'enable_thinking':False},'response_format':{'type':'json_schema','json_schema':{'name':'effect','schema':SCHEMA}}}
def call(api,backend,payload):
    endpoint='/api/chat' if backend=='ollama' else '/v1/chat/completions'
    q=Request(api+endpoint,data=json.dumps(payload,ensure_ascii=False).encode(),headers={'Content-Type':'application/json'})
    with urlopen(q,timeout=1200) as r:return json.load(r)
def parse(raw,backend):
    if backend=='ollama':
        if not raw.get('done') or raw.get('done_reason')!='stop':raise ValueError('Incomplete Ollama response')
        content=raw['message']['content']
    else:
        c=raw['choices'][0]
        if c.get('finish_reason')!='stop':raise ValueError('Incomplete response')
        content=c['message']['content']
    obj=json.loads(content)
    if not isinstance(obj,dict) or set(obj)!=set(FIELDS) or any(not isinstance(obj[k],str) for k in FIELDS):raise ValueError('Invalid output schema')
    return obj
def save(p,r):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf8');tmp.replace(p)
def report(folder,rows):
    results=[json.loads((folder/f"{r['idfe']}.json").read_text(encoding='utf8')) for r in rows if (folder/f"{r['idfe']}.json").exists()]
    valid=[r for r in results if 'prediction' in r]
    summary={'processed':len(results),'total':len(rows),'valid':len(valid),'errors':len(results)-len(valid),'seconds':sum(r['seconds'] for r in results),'mean_seconds':statistics.mean(r['seconds'] for r in results) if results else None,'metrics':{k:{'exact':sum(r['metrics'][k]['exact'] for r in valid)/len(results) if results else None,'token_f1':sum(r['metrics'][k]['token_f1'] for r in valid)/len(results) if results else None} for k in FIELDS}}
    save(folder/'summary.json',summary)
    e=lambda v:html.escape(str(v))
    parts=['<!doctype html><meta charset=utf-8><title>Тест без E5</title><style>body{font:16px system-ui;max-width:1120px;margin:30px auto}article{border:1px solid #ccc;padding:16px;margin:12px}pre{white-space:pre-wrap;overflow-wrap:anywhere}td,th{border:1px solid #ddd;padding:8px;vertical-align:top}table{border-collapse:collapse;width:100%}</style><h1>Тест структуры ФЭ без E5</h1><p>Автоматическое совпадение слов не является оценкой физической правильности. Ошибки включены в знаменатель.</p><pre>'+e(json.dumps(summary,ensure_ascii=False,indent=2))+'</pre>']
    for i,r in enumerate(results,1):
        parts.append(f'<article><h2>{i}. IDFE {e(r["idfe"])} — {r["seconds"]:.2f} с</h2><details><summary>Входной текст и полный запрос</summary><pre>{e(r["text"])}\n{e(json.dumps(r["request"],ensure_ascii=False,indent=2))}</pre></details>')
        if 'prediction' in r:
            parts.append('<table><tr><th>Поле</th><th>Эталон</th><th>Ответ</th><th>F1 слов</th></tr>'+''.join(f'<tr><td>{k}</td><td>{e(r["gold"][k])}</td><td>{e(r["prediction"][k])}</td><td>{r["metrics"][k]["token_f1"]:.2f}</td></tr>' for k in FIELDS)+'</table>')
        else:parts.append('<p>Ошибка: '+e(r.get('error'))+'</p>')
        parts.append('<details><summary>Сырой ответ</summary><pre>'+e(json.dumps(r.get('raw'),ensure_ascii=False,indent=2))+'</pre></details></article>')
    (folder/'report.html').write_text(''.join(parts),encoding='utf8')
def main():
    a=argparse.ArgumentParser();a.add_argument('--backend',choices=['ollama','llama'],required=True);a.add_argument('--api',required=True);a.add_argument('--model',required=True);a.add_argument('--run',required=True);a.add_argument('--split',choices=['validation','test'],default='test');a.add_argument('--limit',type=int);a.add_argument('--context',type=int,default=4096);args=a.parse_args()
    api=args.api.rstrip('/');u=urlparse(api)
    if u.scheme!='http' or u.hostname not in ('localhost','127.0.0.1','::1') or u.path or u.query or u.username: a.error('Use local server root URL')
    if not re.fullmatch(r'[a-zA-Z0-9_-]+',args.run):a.error('Invalid run name')
    rows=read_rows(args.split);rows=rows[:args.limit] if args.limit else rows
    folder=ROOT/'results'/args.run;folder.mkdir(parents=True,exist_ok=True)
    conf={'model':args.model,'backend':args.backend,'api':api,'split':args.split,'ids':[r['idfe'] for r in rows],'context':args.context,'prompt_sha256':hashlib.sha256(SYSTEM.encode()).hexdigest(),'data_sha256':hashlib.sha256((ROOT/'data'/f'{args.split}.jsonl').read_bytes()).hexdigest()}
    p=folder/'configuration.json'
    if p.exists() and json.loads(p.read_text(encoding='utf8'))!=conf:raise ValueError('Run configuration changed; choose new name')
    save(p,conf)
    for i,r in enumerate(rows,1):
        path=folder/f"{r['idfe']}.json"
        if path.exists():continue
        payload=request(args.model,r['text'],args.backend,args.context);out={**r,'request':payload};t=time.monotonic()
        try:
            out['raw']=call(api,args.backend,payload);out['prediction']=parse(out['raw'],args.backend);out['metrics']={k:score(r['gold'][k],out['prediction'][k]) for k in FIELDS}
        except Exception as exc:out['error']=str(exc)
        out['seconds']=round(time.monotonic()-t,3);save(path,out);report(folder,rows);print(f'{i}/{len(rows)} IDFE {r["idfe"]}: {out["seconds"]}s',flush=True)
if __name__=='__main__':main()
