"""v23: full-text lexical retrieval, LLM selection/open naming, evidence and role review. No E5."""
import argparse,collections,functools,hashlib,html,json,math,re,time,sys
from pathlib import Path
from urllib.parse import urlparse
import benchmark as b
ROOT=Path(__file__).resolve().parent
PLAN=ROOT/'data/v20.json';CAT=ROOT/'data/catalog.json'
ROLES=['основной','вспомогательный','аналог','нежелательный','неясно']
PROMPT="""Определи физические эффекты, лежащие в основе принципа действия заявленного изобретения. Тебе даны пронумерованные предложения из патента и карточки-кандидаты справочника. Карточки — подсказки, не доказательства. Выбирай эффект, если назван или имеется именно его отличительный физический механизм. Не смешивай физический эффект с компонентом, задачей или технической операцией. Если подходящей карточки нет, верни pick=0 и общепринятое название в effect. Иначе pick — порядковый номер карточки, effect — пустая строка. role: основной — эффект непосредственно обеспечивает заявленный принцип действия; вспомогательный — используется в заявленном решении, но не основной; аналог — описывает прежнее решение; нежелательный — паразитное проявление; неясно — недостаточно сведений. Особое внимание основным эффектам; явно отделяй прочие. Не объявляй основным эффект только из-за его упоминания. Укажи номера предложений и короткую дословную цитату из одного из них, раскрывающую физическое явление или механизм. При наличии отдельного текстового основания роли укажи его номер и дословную цитату в role_sentence/role_quote, иначе 0 и пустую строку. Не придумывай цитаты. Если эффект не подтверждается, пропусти. Не повторяй одну карточку с одинаковой ролью. Только JSON findings."""
TOKEN=re.compile(r'[а-яёa-z0-9]+',re.I)
STOP=set('и в на при с из к по от для до не это как или что быть тот этот один такой также который его ее они между более менее может включать эффект явление способ устройство система установка процесс метод параметр величина значение обеспечение применение результат работа данный известный'.split())
PHYS=re.compile(r'температур|давлен|свет|поляризац|магнит|электр|ток|тепл|луч|волна|сопротивлен|вязкост|плотност|сил[ауые]|напряж|заряд|пол[еяю]|излучен|частот|деформ|диффуз|трени|мас[с]|скорост|индукц|резонанс',re.I)
CHANGE=re.compile(r'измен|возник|увелич|уменьш|сниж|повыш|поворот|вращ|отраж|прелом|поглощ|выдел|выталки|индуц|преобраз|разлага|завис|нагрев|охлажд|деформ|сжим|расшир|перемещ|колеб|генерир|образу|происход|действ',re.I)
MARK=re.compile(r'техническ\w* результат|принцип\w* действ|работает следующим|предлагаем|заявляем|согласно изобретен|в данном изобретен|сущност|осуществл',re.I)
ANALOG=re.compile(r'известн|прототип|аналог|недостаток',re.I)
@functools.lru_cache(maxsize=200000)
def lemma(w):
    import pymorphy3
    if not hasattr(lemma,'morph'):lemma.morph=pymorphy3.MorphAnalyzer()
    w=w.casefold().replace('ё','е')
    return lemma.morph.parse(w)[0].normal_form if re.fullmatch('[а-я-]+',w) else w
def words(s):return tuple(lemma(x.group()) for x in TOKEN.finditer(s))
def content(ws):return [w for w in ws if len(w)>=3 and w not in STOP]
def literal(q,s):
    if not isinstance(q,str) or len(q.strip())<4:return ''
    m=re.search(r'\s+'.join(re.escape(w) for w in q.strip().split()),s,re.I)
    return m.group() if m else ''
def split(text):
    # Segment each paragraph, preserving all text including unpunctuated long segments.
    out=[]
    for p in re.split(r'\n\s*\n',text):
        for s in re.split(r'(?<=[.!?])\s+(?=[А-ЯЁA-Z0-9])',p):
            s=s.strip()
            while len(s)>1250:
                j=s.rfind(' ',0,1250);j=j if j>0 else 1250
                out.append(s[:j]);s=s[j:].lstrip()
            if s:out.append(s)
    return out
def title_aliases(name,aliases):
    return list(dict.fromkeys([name,*aliases,*[p.strip() for p in re.split(r'\s+или\s+|[();]',name) if len(p.strip())>=5]]))
class Index:
    def __init__(self):
        raw=json.loads(CAT.read_text(encoding='utf8'))['effects'];self.cards={};self.expert={};self.alias_index=collections.defaultdict(set);self.first=collections.defaultdict(list);self.post=collections.defaultdict(dict)
        for r in raw:
            k=r['id'];name=r['search_name'];aliases=title_aliases(name,r.get('search_aliases',[])+[r['name']]);c={'name':name,'definition':r.get('search_description',''),'features':r.get('search_features',''),'aliases':aliases}
            self.cards[k]=c
            for s in r['sources']:
                if s['source'].startswith('Эксперт/'): self.expert[(s['record_key'].partition(':')[0],str(s['number']))]=k
            names=set(words(a) for a in aliases if a.strip())
            for n in names:
                if not n or not content(n):continue
                self.alias_index[n].add(k)
                if len(n)>1 or len(n[0])>=6:self.first[n[0]].append((n,k))
            counts=collections.Counter(content(words(' '.join([name,' '.join(aliases),c['definition'][:600],c['features'][:300]]))))
            for w,n in counts.items():self.post[w][k]=min(n,3)
        self.idf={w:math.log(1+(len(self.cards)-len(v)+.5)/(len(v)+.5)) for w,v in self.post.items()}
    def names_in(self,ws):
        hits={}
        for j,w in enumerate(ws):
            for phrase,k in self.first.get(w,[]):
                if ws[j:j+len(phrase)]==phrase:hits[k]=max(hits.get(k,0),len(phrase))
        return hits
    def prepare(self,text):
        doc=split(text);best={};named={};window_scores={};witnesses=collections.defaultdict(list)
        for i,s in enumerate(doc):
            ws=words(s);hits=self.names_in(ws);sc=collections.defaultdict(float)
            for w in set(content(ws)):
                postings=self.post.get(w,{})
                if len(postings)>550:continue
                for k,n in postings.items():sc[k]+=self.idf[w]*(1+.2*(n-1))
            for k,n in hits.items():
                named[k]=max(named.get(k,0),n);sc[k]+=12+4*n
            ranked=sorted(sc.items(),key=lambda p:(-p[1],p[0]))[:8]
            for k,val in ranked:
                if val>best.get(k,0):best[k]=val
                witnesses[k].append((val,i))
            window_scores[i]=(ranked[0][1] if ranked else 0)+4*bool(PHYS.search(s) and CHANGE.search(s))+5*bool(MARK.search(s))
        # Reserve half for exact mentions and the remainder for distinctive lexical evidence.
        chosen=[]
        def add(k):
            if k not in chosen and len(chosen)<24:chosen.append(k)
        for k in sorted(named,key=lambda k:(-named[k],-best.get(k,0),k))[:12]:add(k)
        for k in sorted(best,key=lambda k:(-best[k],k)):add(k)
        # Select contextual windows for each candidate plus high-ranked technical/result passages.
        picked=set();budget=7800
        def put(i,neighbors=True):
            nonlocal budget
            if not 0<=i<len(doc):return
            for j in ([i,i-1,i+1] if neighbors else [i]):
                if 0<=j<len(doc) and j not in picked and len(doc[j])<=budget:
                    picked.add(j);budget-=len(doc[j])
        # Prefer own invention/operation markers, but retain origin context for analogs too.
        for i in sorted((i for i in range(len(doc)) if MARK.search(doc[i])),key=lambda i:(-window_scores[i],i))[:3]:put(i)
        for k in chosen:
            if witnesses[k]:put(max(witnesses[k],key=lambda x:(x[0]+5*bool(MARK.search(doc[x[1]])),-x[1]))[1])
        for i in sorted(window_scores,key=lambda i:(-window_scores[i],i)):put(i)
        sentences={str(i+1):doc[i] for i in sorted(picked)}
        cards=[{'n':j+1,'name':self.cards[k]['name'][:180],'definition':self.cards[k]['definition'][:220],'aliases':[a[:120] for a in self.cards[k]['aliases'][1:4]],'features':self.cards[k]['features'][:110]} for j,k in enumerate(chosen)]
        return {'sentences':sentences,'cards':cards},chosen,{'segments_total':len(doc),'segments_sent':len(picked),'chars_total':sum(map(len,doc)),'chars_sent':sum(len(s) for s in sentences.values()),'named_candidates_total':len(named)}
    def map_name(self,name):
        return sorted(self.alias_index.get(words(name),set()))
    def validate(self,item,payload,chosen):
        if not isinstance(item,dict):return {'raw_item':item,'status':'отклонено','reason':'Не объект'}
        r={'raw_item':item,'selected_id':None,'proposed_id':None,'role':item.get('role'),'status':'отклонено','reason':None}
        pick=item.get('pick');name=item.get('effect','')
        if type(pick) is int and 1<=pick<=len(chosen):key=chosen[pick-1]
        elif pick==0 and isinstance(name,str) and name.strip():
            matches=self.map_name(name);r['mapping_candidates']=matches
            if len(matches)!=1:r.update(status='не сопоставлен',reason='Название не имеет однозначного соответствия');return r
            key=matches[0]
        else:r['reason']='Недопустимый номер';return r
        c=self.cards[key];r.update(selected_id=key,name=c['name'])
        if r['role'] not in ROLES:r['reason']='Недопустимая роль';return r
        ss=payload['sentences'];ids=item.get('sentences',[])
        if not isinstance(ids,list):r['reason']='Нет номеров предложений';return r
        ids=[str(i) for i in ids if type(i) is int and str(i) in ss]
        q=item.get('quote');proof=next(((i,literal(q,ss[i])) for i in ids if literal(q,ss[i])),None)
        if not proof:r['reason']='Нет дословной цитаты в указанном предложении';return r
        i,quote=proof;sent=ss[i];r.update(evidence_sentence=int(i),evidence=sent,quote=quote)
        name_hit=key in self.names_in(words(sent))
        overlap=set(content(words(quote)))&set(content(words(c['name']+' '+c['definition']+' '+c['features'])))
        if not name_hit and not (len(content(words(quote)))>=3 and (len(overlap)>=2 or (PHYS.search(quote) and CHANGE.search(quote)))):
            r['reason']='Нет названия или достаточно конкретного физического признака';return r
        r.update(proposed_id=key,status='название в тексте' if name_hit else 'механизм требует смысловой проверки',support='name' if name_hit else 'mechanism')
        ri=item.get('role_sentence');rq=item.get('role_quote','')
        role_evidence=literal(rq,ss.get(str(ri),'')) if type(ri) is int else ''
        r.update(role_evidence=role_evidence,role_sentence=ri if role_evidence else None)
        # Keep model role and distinction; a role citation does not prove causal relevance.
        r['role_supported']=bool(role_evidence)
        r['role_conflict']=bool(r['role']=='основной' and ANALOG.search(sent) and not MARK.search(sent) and not role_evidence)
        return r
def schema(n):
    fields={'pick':{'type':'integer','minimum':0,'maximum':n},'effect':{'type':'string','maxLength':160},'role':{'type':'string','enum':ROLES},'sentences':{'type':'array','items':{'type':'integer'},'minItems':1,'maxItems':5},'quote':{'type':'string','maxLength':280},'role_sentence':{'type':'integer','minimum':0},'role_quote':{'type':'string','maxLength':280}}
    return {'type':'object','properties':{'findings':{'type':'array','maxItems':16,'items':{'type':'object','properties':fields,'required':list(fields),'additionalProperties':False}}},'required':['findings'],'additionalProperties':False}
def request(model,payload,backend,limit=1800):
    msg=[{'role':'system','content':PROMPT},{'role':'user','content':json.dumps(payload,ensure_ascii=False)}];sc=schema(len(payload['cards']))
    if backend=='ollama':return {'model':model,'messages':msg,'format':sc,'think':False,'stream':False,'options':{'temperature':0,'seed':42,'num_predict':limit,'num_ctx':16384}}
    if backend=='hf':return {'messages':msg,'max_new_tokens':limit,'do_sample':False}
    return {'model':model,'messages':msg,'temperature':0,'seed':42,'max_tokens':limit,'chat_template_kwargs':{'enable_thinking':False},'response_format':{'type':'json_schema','json_schema':{'name':'findings','schema':sc}}}
def parse(raw,backend):
    if backend=='hf':content=raw
    elif backend=='ollama':
        if not raw.get('done') or raw.get('done_reason')!='stop':raise ValueError('Incomplete Ollama response: '+str(raw.get('done_reason')))
        content=raw['message']['content']
    else:
        c=raw['choices'][0]
        if c.get('finish_reason')!='stop':raise ValueError('Incomplete response: '+str(c.get('finish_reason')))
        content=c['message']['content']
    o=json.loads(content)
    if not isinstance(o,dict) or set(o)!={'findings'} or not isinstance(o['findings'],list):raise ValueError('Invalid findings')
    return o['findings']
def report(folder,plan,version="v23"):
    rs=[json.loads((folder/(r['patent']+'.json')).read_text(encoding='utf8')) for r in plan if (folder/(r['patent']+'.json')).is_file()]
    rs=[r for r in rs if r.get('completed',True)]
    def pairs(r,flag):return set(r.get(flag,[]))
    n=sum(len(r['expected_ids']) for r in rs);candidate=sum(len(pairs(r,'candidate_ids')&pairs(r,'expected_ids')) for r in rs);raw=sum(len(pairs(r,'selected_ids')&pairs(r,'expected_ids')) for r in rs);match=sum(len(pairs(r,'accepted_ids')&pairs(r,'expected_ids')) for r in rs);primary=sum(len(pairs(r,'primary_ids')&pairs(r,'expected_ids')) for r in rs)
    total=sum(len(r.get('accepted_ids',[])) for r in rs);primary_total=sum(len(r.get('primary_ids',[])) for r in rs)
    summary={'version':version,'processed':len(rs),'total':len(plan),'errors':sum('error' in r for r in rs),'expert_total':n,'candidate_matches':candidate if version=='v23' else None,'raw_matches':raw,'matched':match,'accepted_total':total,'additional':total-match,'primary_matched':primary,'primary_total':primary_total,'recall':match/n if n else None,'agreement':match/total if total else None,'mean_seconds':sum(r['total_seconds'] for r in rs)/len(rs) if rs else None,'search_seconds':sum(r['search_seconds'] for r in rs),'model_seconds':sum(r['model_seconds'] for r in rs),'mapping_seconds':sum(r['mapping_seconds'] for r in rs),'request_count':sum((len(r.get('chunks',[]))+sum('retry' in c for c in r.get('chunks',[]))) if version in ('v23.1','v23.2') else int('request' in r) for r in rs),'chunk_errors':sum(r.get('chunk_errors',0) for r in rs),'preparation_seconds':sum(r.get('preparation_seconds',0) for r in rs),'text_coverage':sum(r.get('coverage',{}).get('chars_sent',0) for r in rs)/max(1,sum(r.get('coverage',{}).get('chars_total',0) for r in rs))}
    b.save(folder/'summary.json',summary);e=lambda x:html.escape(str(x))
    h=['<!doctype html><meta charset=utf-8><title>'+e(version)+'</title><style>body{font:16px system-ui;max-width:1200px;margin:24px auto}article{border:1px solid #b9c0c8;padding:16px;margin:12px}pre{white-space:pre-wrap;overflow-wrap:anywhere}td,th{padding:7px;border:1px solid #ccc;vertical-align:top}table{border-collapse:collapse;width:100%}</style><h1>'+e(version)+' — патенты без E5</h1><p>Совпадение с разметкой — не подтверждение роли или физической корректности. Основные эффекты отдельно; дополнительные требуют экспертной проверки.</p><pre>'+e(json.dumps(summary,ensure_ascii=False,indent=2))+'</pre>']
    for i,r in enumerate(rs,1):
        ex={x['id']:x['name'] for x in r['expert'] if x['id']};matches=pairs(r,'expected_ids')&pairs(r,'accepted_ids')
        h.append(f'<article><h2>{i}/{len(plan)} {e(r["patent"])} — {r["total_seconds"]:.2f} с</h2><p>Эксперты: {e("; ".join(k+" "+v for k,v in ex.items()))}</p><p>Совпало: {e("; ".join(k+" "+ex[k] for k in sorted(matches)) or "нет")}</p><p>Охват: {e(r.get("coverage"))}; ошибка: {e(r.get("error","нет"))}</p><table><tr><th>ID / эффект</th><th>Роль модели</th><th>Статус</th><th>Цитата / основание роли</th></tr>')
        for f in r.get('findings',[]):h.append(f'<tr><td>{e(f.get("selected_id",""))} {e(f.get("name",f.get("raw_item","")))}</td><td>{e(f.get("role"))}</td><td>{e(f.get("status"))} {e(f.get("reason") or "")}</td><td>{e(f.get("quote",""))}<br>{e(f.get("role_evidence",""))}</td></tr>')
        h.append('</table><details><summary>Полный запрос, кандидаты, ответ и проверка</summary><pre>'+e(json.dumps(r,ensure_ascii=False,indent=2))+'</pre></details></article>')
    (folder/'report.html').write_text(''.join(h),encoding='utf8')
def run(model,backend,folder,generate,limit=None,identity=None):
    start=time.monotonic();index=Index();plan=json.loads(PLAN.read_text(encoding='utf8'));plan=plan[:limit] if limit else plan;folder.mkdir(parents=True,exist_ok=True)
    conf={'version':'v23','model':model,'backend':backend,'identity':identity,'ids':[r['patent'] for r in plan],'plan_sha256':hashlib.sha256(PLAN.read_bytes()).hexdigest(),'catalog_sha256':hashlib.sha256(CAT.read_bytes()).hexdigest(),'prompt_sha256':hashlib.sha256(PROMPT.encode()).hexdigest(),'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'index_startup_seconds':round(time.monotonic()-start,3)}
    p=folder/'configuration.json'
    if p.exists():
        old=json.loads(p.read_text(encoding='utf8'))
        if {k:v for k,v in old.items() if k!='index_startup_seconds'}!={k:v for k,v in conf.items() if k!='index_startup_seconds'}:raise RuntimeError('Run settings differ; use new folder')
    else:b.save(p,conf)
    report(folder,plan)
    for i,row in enumerate(plan,1):
        pid=row['patent'];file=folder/(pid+'.json')
        if file.exists():continue
        t=time.monotonic();expert=[{'name':x['name'],'number':x['number'],'id':x.get('unified_id') or index.expert.get((pid,str(x['number'])))} for x in row['expert']];r={'patent':pid,'expert':expert,'expected_ids':sorted({x['id'] for x in expert if x['id']}),'selected_ids':[],'accepted_ids':[],'primary_ids':[],'search_seconds':0.,'model_seconds':0.,'mapping_seconds':0.,'findings':[]}
        try:
            st=time.monotonic();payload,chosen,cov=index.prepare(row['full_text']);r.update(candidate_ids=chosen,coverage=cov,search_seconds=round(time.monotonic()-st,4));req=request(model,payload,backend);r['request']=req
            mt=time.monotonic()
            try:raw=generate(req);r['raw']=raw
            finally:r['model_seconds']=round(time.monotonic()-mt,4)
            items=parse(raw,backend)
            mt=time.monotonic();r['findings']=[index.validate(f,payload,chosen) for f in items];r['mapping_seconds']=round(time.monotonic()-mt,4)
            r['selected_ids']=sorted({f['selected_id'] for f in r['findings'] if f.get('selected_id')});r['accepted_ids']=sorted({f['proposed_id'] for f in r['findings'] if f.get('proposed_id')});r['primary_ids']=sorted({f['proposed_id'] for f in r['findings'] if f.get('proposed_id') and f.get('role')=='основной' and f.get('role_supported') and not f.get('role_conflict')})
        except Exception as exc:r['error']=str(exc)
        r['total_seconds']=round(time.monotonic()-t,3);b.save(file,r);report(folder,plan);print(f'{i}/{len(plan)} {pid}: {r["total_seconds"]}s',flush=True)
    return folder/'report.html'
def compare_runs():
    import webbrowser
    results=ROOT/'results';results.mkdir(exist_ok=True);rows=[]
    for f in sorted(results.glob('*/summary.json')):
        r=json.loads(f.read_text(encoding='utf8'))
        if r.get('version') in ('v23','v23.1','v23.2'):rows.append({'run':f.parent.name,**r})
    cols=['version','processed','expert_total','candidate_matches','raw_matches','matched','accepted_total','additional','primary_matched','primary_total','mean_seconds','request_count','text_coverage','errors']
    h=['<!doctype html><meta charset=utf-8><title>v23 comparison</title><style>body{font:16px system-ui;margin:24px}th,td{padding:8px;border:1px solid #bbb}table{border-collapse:collapse}</style><h1>v22 / v23 / v23.1 / v23.2 — сравнение на 69 патентах</h1><p>v22 Qwen/E5: 69/69, 87/94 кандидаты, 83/94 выбраны, 80/94 с текстовой опорой, 177 находок, 97 вне разметки, 9,27 с/патент. Роли v22 не сопоставимы с новым основным подмножеством. Сравнение влияния LoRA — HF base/after.</p><table><tr><th>Прогон</th>'+''.join('<th>'+k+'</th>' for k in cols)+'</tr>']
    historical={'version':'v22','processed':69,'expert_total':94,'candidate_matches':87,'raw_matches':83,'matched':80,'accepted_total':177,'additional':97,'primary_matched':None,'primary_total':None,'mean_seconds':9.27,'request_count':69,'text_coverage':None,'errors':0}
    b.save(results/'v23_comparison.json',[{'run':'historical_v22_qwen',**historical},*rows])
    h.append('<tr><td>Qwen — исторический v22</td>'+''.join('<td>'+html.escape(str(historical[k]) if historical[k] is not None else '—')+'</td>' for k in cols)+'</tr>')
    for r in rows:
        n=html.escape(r['run']);h.append(f'<tr><td><a href="{n}/report.html">{n}</a></td>'+''.join('<td>'+html.escape(str(round(r[k],3) if isinstance(r[k],float) else r[k] if r[k] is not None else '—'))+'</td>' for k in cols)+'</tr>')
    p=results/'v23_comparison.html';p.write_text(''.join(h)+'</table>',encoding='utf8');webbrowser.open(p.as_uri())

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--backend',choices=['ollama','llama'],required=True);a.add_argument('--api',required=True);a.add_argument('--model',required=True);a.add_argument('--run',required=True);a.add_argument('--identity',required=True);a.add_argument('--limit',type=int);args=a.parse_args()
    u=urlparse(args.api)
    if u.scheme!='http' or u.hostname not in ('127.0.0.1','localhost','::1') or u.path or u.query or u.username:raise ValueError('Local API only')
    if not re.fullmatch(r'[a-zA-Z0-9_-]+',args.run):raise ValueError('Invalid run')
    run(args.model,args.backend,ROOT/'results'/args.run,lambda q:b.call(args.api,args.backend,q),args.limit,args.identity)
