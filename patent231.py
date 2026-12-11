"""v23.1: direct multi-chunk extraction, then lexical ID mapping. No retrieval before generation."""
import argparse,hashlib,json,re,time,sys
from pathlib import Path
from urllib.parse import urlparse
import benchmark as b
import patent23 as common
ROOT=Path(__file__).resolve().parent
VERSION='v23.1'
PROMPT="""Извлеки из представленных предложений патента физические эффекты, в первую очередь лежащие в основе принципа действия заявленного изобретения. Справочника и списка кандидатов нет: самостоятельно назови каждый эффект общепринятым физическим термином на русском. Не придумывай эффект, не называй техническую функцию, прибор, операцию или отдельную физическую величину эффектом без описания физического явления. Если точное название неизвестно, кратко опиши физический механизм. role: основной — непосредственно обеспечивает заявленный принцип действия; вспомогательный — используется в заявляемом решении, но не основной; аналог — описывает предшествующее решение; нежелательный — паразитное проявление; неясно — недостаточно сведений. Не объявляй основным эффект только из-за его упоминания. Укажи номера предложений и короткую дословную цитату из одного из них, подтверждающую эффект. Если есть отдельное основание роли, укажи role_sentence и дословную role_quote, иначе 0 и пустую строку. Не придумывай цитаты. Если подтверждений нет, верни пустой findings. Не дублируй эффект с одинаковой ролью. Верни только JSON findings с полями effect, role, sentences, quote, role_sentence, role_quote."""
def chunks(text,budget=14000):
    """Cover every non-whitespace character, overlap one original segment at edges."""
    segments=common.split(text);out=[];i=0
    while i<len(segments):
        start=i;end=i;size=0
        while end<len(segments) and (size+len(segments[end])<=budget or end==start):
            size+=len(segments[end]);end+=1
        out.append({'sentences':{str(j+1):segments[j] for j in range(start,end)}})
        if end==len(segments):break
        i=max(start+1,end-1)
    cov={'segments_total':len(segments),'segments_sent':len({k for p in out for k in p['sentences']}),'chars_total':sum(map(len,segments)),'chars_sent':sum(len(segments[int(k)-1]) for k in {k for p in out for k in p['sentences']}),'chunks':len(out)}
    return out,cov
def request(model,payload,backend,limit=1800):
    sc=common.schema(0);obj=sc['properties']['findings']['items'];obj['properties'].pop('pick');obj['required'].remove('pick')
    msg=[{'role':'system','content':PROMPT},{'role':'user','content':json.dumps(payload,ensure_ascii=False)}]
    if backend=='ollama':return {'model':model,'messages':msg,'format':sc,'think':False,'stream':False,'options':{'temperature':0,'seed':42,'num_predict':limit,'num_ctx':16384}}
    if backend=='hf':return {'messages':msg,'max_new_tokens':limit,'do_sample':False}
    return {'model':model,'messages':msg,'temperature':0,'seed':42,'max_tokens':limit,'chat_template_kwargs':{'enable_thinking':False},'response_format':{'type':'json_schema','json_schema':{'name':'findings','schema':sc}}}
def validate(item,payload,index):
    if not isinstance(item,dict):return {'raw_item':item,'status':'отклонено','reason':'Не объект'}
    r=index.validate({**item,'pick':0},payload,[])
    r['raw_item']=item
    # Preserve original evidence of an unmapped name for review; never assign guessed IDs.
    if r.get('status')=='не сопоставлен':
        ss=payload['sentences'];ids=item.get('sentences',[])
        if isinstance(ids,list):
            proof=next(((i,common.literal(item.get('quote'),ss[str(i)])) for i in ids if type(i) is int and str(i) in ss and common.literal(item.get('quote'),ss[str(i)])),None)
            if proof:r.update(evidence_sentence=proof[0],evidence=ss[str(proof[0])],quote=proof[1],name=item.get('effect',''))
            else:r.update(status='отклонено',reason='Нет дословной цитаты в указанном предложении')
    return r
def run(model,backend,folder,generate,limit=None,identity=None,version=VERSION,selector=chunks,selector_path=None):
    t=time.monotonic();index=common.Index();plan=json.loads(common.PLAN.read_text(encoding='utf8'));plan=plan[:limit] if limit else plan;folder.mkdir(parents=True,exist_ok=True)
    conf={'version':version,'model':model,'backend':backend,'identity':identity,'ids':[r['patent'] for r in plan],'plan_sha256':hashlib.sha256(common.PLAN.read_bytes()).hexdigest(),'catalog_sha256':hashlib.sha256(common.CAT.read_bytes()).hexdigest(),'prompt_sha256':hashlib.sha256(PROMPT.encode()).hexdigest(),'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'selector_sha256':hashlib.sha256(Path(selector_path or __file__).read_bytes()).hexdigest(),'validator_sha256':hashlib.sha256(Path(common.__file__).read_bytes()).hexdigest(),'index_startup_seconds':round(time.monotonic()-t,3)}
    cp=folder/'configuration.json'
    if cp.exists():
        old=json.loads(cp.read_text(encoding='utf8'))
        if {k:v for k,v in old.items() if k!='index_startup_seconds'}!={k:v for k,v in conf.items() if k!='index_startup_seconds'}:raise RuntimeError('Run settings changed; choose a new folder')
    else:b.save(cp,conf)
    common.report(folder,plan,version)
    for i,row in enumerate(plan,1):
        pid=row['patent'];file=folder/(pid+'.json');r=json.loads(file.read_text(encoding='utf8')) if file.exists() else None
        if r and r.get('completed'):continue
        st=time.monotonic();payloads,cov=selector(row['full_text']);preparation=time.monotonic()-st
        if not payloads:raise RuntimeError('Empty patent text: '+pid)
        if r is None:
            expert=[{'name':x['name'],'number':x['number'],'id':x.get('unified_id') or index.expert.get((pid,str(x['number'])))} for x in row['expert']]
            r={'patent':pid,'version':version,'expert':expert,'expected_ids':sorted({x['id'] for x in expert if x['id']}),'coverage':cov,'chunks':[],'completed':False,'selected_ids':[],'accepted_ids':[],'primary_ids':[],'findings':[],'search_seconds':0.,'preparation_seconds':round(preparation,4),'model_seconds':0.,'mapping_seconds':0.,'total_seconds':round(preparation,4)}
        for j,payload in enumerate(payloads,1):
            if j<=len(r['chunks']):continue
            req=request(model,payload,backend);rec={'index':j,'total':len(payloads),'request':req,'model_seconds':0.,'mapping_seconds':0.,'findings':[]};start=time.monotonic();mt=time.monotonic()
            try:
                try:raw=generate(req);rec['raw']=raw
                finally:rec['model_seconds']=round(time.monotonic()-mt,4)
                try:items=common.parse(raw,backend)
                except ValueError:
                    reason=raw.get('done_reason') if backend=='ollama' and isinstance(raw,dict) else raw.get('choices',[{}])[0].get('finish_reason') if backend=='llama' and isinstance(raw,dict) else None
                    if reason!='length':raise
                    retry=request(model,payload,backend,limit=3000);rec['retry']={'request':retry};mt2=time.monotonic()
                    try:raw2=generate(retry);rec['retry']['raw']=raw2
                    finally:rec['model_seconds']+=round(time.monotonic()-mt2,4)
                    items=common.parse(raw2,backend)
                mt=time.monotonic()
                rec['findings']=[validate(item,payload,index) for item in items];rec['mapping_seconds']=round(time.monotonic()-mt,4)
            except Exception as exc:rec['error']=str(exc)
            rec['total_seconds']=round(time.monotonic()-start,4)
            r['chunks'].append(rec)
            r['model_seconds']=sum(c['model_seconds'] for c in r['chunks']);r['mapping_seconds']=sum(c['mapping_seconds'] for c in r['chunks']);r['total_seconds']=round(r['preparation_seconds']+sum(c['total_seconds'] for c in r['chunks']),3)
            r['findings']=[{**f,'chunk':c['index']} for c in r['chunks'] for f in c['findings']]
            r['selected_ids']=sorted({f['selected_id'] for f in r['findings'] if f.get('selected_id')});r['accepted_ids']=sorted({f['proposed_id'] for f in r['findings'] if f.get('proposed_id')});r['primary_ids']=sorted({f['proposed_id'] for f in r['findings'] if f.get('proposed_id') and f.get('role')=='основной' and f.get('role_supported') and not f.get('role_conflict')})
            r['chunk_errors']=sum('error' in c for c in r['chunks'])
            if r['chunk_errors']:r['error']=f"{r['chunk_errors']} failed chunks"
            r['completed']=len(r['chunks'])==len(payloads);b.save(file,r)
            print(f'{i}/{len(plan)} {pid} fragment {j}/{len(payloads)} {rec["total_seconds"]}s',flush=True)
        common.report(folder,plan,version)
    return folder/'report.html'
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--backend',choices=['ollama','llama'],required=True);a.add_argument('--api',required=True);a.add_argument('--model',required=True);a.add_argument('--run',required=True);a.add_argument('--identity',required=True);a.add_argument('--limit',type=int);args=a.parse_args()
    u=urlparse(args.api)
    if u.scheme!='http' or u.hostname not in ('127.0.0.1','localhost','::1') or u.path or u.query or u.username:raise ValueError('Local API only')
    if not re.fullmatch(r'[a-zA-Z0-9_-]+',args.run):raise ValueError('Invalid run')
    run(args.model,args.backend,ROOT/'results'/args.run,lambda q:b.call(args.api,args.backend,q),args.limit,args.identity)
