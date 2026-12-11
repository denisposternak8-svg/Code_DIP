from pathlib import Path
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
import json,threading,uuid,time,urllib.parse,os,tempfile,traceback
from assessments import automatic_assessment
from core import ROOT,HERE,CRITERIA,WEIGHTS,PhysicalEffectExtractor,shortlist,evaluate,validate_extraction
from thesaurus import get_thesaurus
import retrieval
DATA=Path(os.environ.get('FE_MODULE_DATA',str(ROOT/'БД/Демо модуля ФЭ_v05')));DATA.mkdir(parents=True,exist_ok=True)
THESAURUS=get_thesaurus() # Fail visibly if the required terminology sources are unavailable.
MANIFEST=ROOT/'НАРАБОТКИ/Контрольный тест ФЭ/Кандидаты_50_v01/Реестр кандидатов.json'
CANDIDATES=json.loads(MANIFEST.read_text(encoding='utf-8'))
CARDS=json.loads((ROOT/'НАРАБОТКИ/Локальный ИИ/Тест Bonsai 2/cards.json').read_text(encoding='utf-8'))
CARDMAP={c['IDFE']:c for c in CARDS}
STATE=DATA/'state.json';LOCK=threading.Lock();MODEL_LOCK=threading.Lock();JOBS={}
def write_json(path,value):
 path.parent.mkdir(parents=True,exist_ok=True)
 pending=path.with_name(path.name+'.'+uuid.uuid4().hex+'.pending')
 with pending.open('w',encoding='utf-8') as stream:
  json.dump(value,stream,ensure_ascii=False,indent=2);stream.flush();os.fsync(stream.fileno())
 for delay in (0,.1,.3,.7):
  time.sleep(delay)
  try:os.replace(pending,path);return path
  except PermissionError:pass
 return pending

def state():
 candidates=[p for p in [STATE,*DATA.glob('state.json.*.pending')] if p.exists()]
 if not candidates:return {'findings':[],'scores':{}}
 latest=max(candidates,key=lambda p:p.stat().st_mtime_ns)
 return json.loads(latest.read_text(encoding='utf-8'))

def export_snapshot(s):
 return {'schema':'fe-demo-8-thesaurus-v05','thesaurus':THESAURUS.audit,'weights':WEIGHTS,'findings':s['findings'],
  'fact_reviews':s.get('fact_reviews',[]),'evaluations':[evaluate(id,s['findings'],scores) for id,scores in s['scores'].items()],
  'updated_at':time.strftime('%Y-%m-%d %H:%M:%S')}

def save(s):
 write_json(STATE,s)
 write_json(DATA/'Экспорт.json',export_snapshot(s))

def persist_result(job,result):
 result['automatic_assessment']=automatic_assessment(result,state()['findings'])
 result['job_id']=job
 result['saved_at']=time.strftime('%Y-%m-%d %H:%M:%S')
 path=write_json(DATA/(job+'.json'),result)
 result['saved_file']=str(path)
 write_json(DATA/'Последний результат.json',result)
 with LOCK:save(state())
 return result

def record(pid):
 c=next((c for c in CANDIDATES if c['patent_id']==pid),None)
 if not c:raise ValueError('Неизвестный патент')
 paths=[Path(c['source_text']).with_suffix('.json'),
        ROOT/'НАРАБОТКИ/Комплект для ПК руководителя_v01/data/patents'/(pid+'.json')]
 path=next((p for p in paths if p.exists()),None)
 if path is None:raise ValueError('Отсутствует исходный JSON патента '+pid)
 raw=path.read_bytes();value=json.loads(raw.decode('utf-8-sig'))
 if value.get('patent_id')!=pid:raise ValueError('Номер патента не соответствует исходному файлу')
 import hashlib
 value['_source']={'file':str(path),'sha256':hashlib.sha256(raw).hexdigest(),'manifest_fallback':path!=paths[0]}
 return value
import facts
import candidate_check
def analysis_job(job,pid,field,start,end):
 try:
  with MODEL_LOCK:
   JOBS[job]['status']='running';JOBS[job]['stage']='Извлечение физического механизма';r=record(pid);text=r[field][start:end]
   result=PhysicalEffectExtractor().extract_physical(text)
   search_started=time.perf_counter()
   candidates=retrieval.shortlist(result['extraction'],CARDS) if result.get('validation')=='needs_review' else []
   result.update(candidates=candidates,search_version='thesaurus-v05',thesaurus_audit=THESAURUS.audit,
                 search_seconds=round(time.perf_counter()-search_started,3),patent_id=pid,field=field,start=start,end=end,text=text)
   result['pipeline']='mechanism-application-thesaurus-v02'
   result['metadata']={key:r.get(key) for key in ('patent_id','title','publications','classifications','url')}
   result['metadata']['source']=r['_source']
   result['stage']='mechanism_extracted'
   write_json(DATA/(job+'.json'),result)
   if candidates:
    JOBS[job]['stage']='Проверка кандидатов справочника'
    window={'text':text,'extraction':result['extraction'],'presented_candidates':[
      {key:c[key] for key in ('IDFE','name','textInp','textObj','textOut')} for c in candidates]}
    def save_checks(checks):
     result['candidate_checks']=checks
     write_json(DATA/(job+'.json'),result)
    started=time.perf_counter()
    checks=candidate_check.request_window(window,save_checks)
    result['candidate_checks']=checks
    accepted=[c['IDFE'] for c in checks if c.get('supported')]
    result['matching_value']={'IDFE':accepted[0] if len(accepted)==1 else None,
      'candidate_IDFEs':accepted,'decision':'needs_review',
      'reason':'Предварительно поддержанные карточки: '+(', '.join(accepted) or 'нет')}
    result['matching_seconds']=time.perf_counter()-started
   JOBS[job]['stage']='Извлечение условий и свидетельств из документа'
   result['stage']='application_facts'
   def save_facts(value):
    result['application_facts']=value
    write_json(DATA/(job+'.json'),result)
   # Extract conditions even when a mechanism or IDFE is unresolved.
   result['application_facts']=facts.extract(r,result.get('extraction') or {},save_facts)
   for index,fact in enumerate(result['application_facts']['facts']):
    fact.update(fact_id=job+'-'+str(index),patent_id=pid,mechanism_reference=job,IDFE=None)
   result['stage']='completed'
   result=persist_result(job,result)
   JOBS[job].update(status='done',result=result)
 except Exception as e:
  failure={'patent_id':pid,'field':field,'start':start,'end':end,'validation':'error','validation_error':str(e),'candidates':[]}
  persist_result(job,failure)
  JOBS[job].update(status='error',error=str(e),result=failure)
class Handler(BaseHTTPRequestHandler):
 def log_message(self,*args):pass
 def send(self,obj,status=200):
  data=json.dumps(obj,ensure_ascii=False).encode();self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
 def do_GET(self):
  q=urllib.parse.urlparse(self.path);params=urllib.parse.parse_qs(q.query)
  try:
   if q.path=='/':
    b=(HERE/'index.html').read_bytes();self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8');self.end_headers();self.wfile.write(b)
   elif q.path=='/api/init':self.send({'patents':[{k:r[k] for k in ['patent_id','title','group']} for r in CANDIDATES],'criteria':CRITERIA,'weights':WEIGHTS,'state':state(),'thesaurus':THESAURUS.audit,'cards':[{k:c[k] for k in ['IDFE','name']} for c in CARDS]})
   elif q.path=='/api/thesaurus':
    if params.get('id'):self.send(THESAURUS.describe(params['id'][0]))
    else:self.send({'audit':THESAURUS.audit,'matches':[THESAURUS.describe(h['id']) for h in THESAURUS.match(params.get('q',[''])[0],30)]})
   elif q.path=='/api/patent':self.send(record(params['id'][0]))
   elif q.path=='/api/card':self.send(CARDMAP[params['id'][0]])
   elif q.path=='/api/latest':
    path=DATA/'Последний результат.json'
    files=[p for p in [path,*DATA.glob('Последний результат.json.*.pending')] if p.exists()]
    if not files:self.send(None)
    else:
     value=json.loads(max(files,key=lambda p:p.stat().st_mtime_ns).read_text(encoding='utf-8'))
     reviews={r['fact_id']:r for r in state().get('fact_reviews',[])}
     for fact in value.get('application_facts',{}).get('facts',[]):
      review=reviews.get(fact.get('fact_id'))
      if review:fact['human_review']={key:review[key] for key in ('decision','IDFE','reviewer','reviewed_at')}
     value.setdefault('automatic_assessment',automatic_assessment(value,state()['findings']))
     self.send(value)
   elif q.path=='/api/job':self.send(JOBS[params['id'][0]])
   elif q.path=='/api/health':
    try:ready=PhysicalEffectExtractor().available()
    except Exception:ready=False
    self.send({'model_ready':ready})
   elif q.path=='/api/export':
    s=state();self.send({'schema':'fe-demo-v01','findings':s['findings'],'fact_reviews':s.get('fact_reviews',[]),'evaluations':[evaluate(id,s['findings'],scores) for id,scores in s['scores'].items()],'note':'Предварительный JSON для согласования с Климовым; не импорт OWL/Neo4j'})
   else:self.send({'error':'Не найдено'},404)
  except Exception as e:self.send({'error':str(e)},400)
 def do_POST(self):
  # JSON-only local mutations; reject cross-origin browser calls.
  if self.headers.get('Origin') not in [None,'http://127.0.0.1:8095','http://localhost:8095']:return self.send({'error':'Origin rejected'},403)
  try:
   if 'application/json' not in self.headers.get('Content-Type',''):raise ValueError('Ожидается JSON')
   length=int(self.headers.get('Content-Length',0))
   if length>1000000:raise ValueError('Слишком большой запрос')
   b=json.loads(self.rfile.read(length))
   if self.path=='/api/analyze':
    if any(j['status'] in ['running','queued'] for j in JOBS.values()):raise ValueError('Предыдущий запрос ещё обрабатывается')
    r=record(b['patent_id']);field=b['field']
    if field not in ['abstract','description','claims']:raise ValueError('Неверный раздел')
    start=int(b['start']);end=int(b['end'])
    if not 0<=start<end<=len(r[field]) or not 20<=end-start<=4500:raise ValueError('Нужен фрагмент 20–4500 символов внутри раздела')
    job=uuid.uuid4().hex;JOBS[job]={'status':'queued'};threading.Thread(target=analysis_job,args=(job,b['patent_id'],field,start,end),daemon=True).start();self.send({'job':job})
   elif self.path=='/api/search':self.send(retrieval.shortlist(b.get('mechanism',b.get('text','')),CARDS))
   elif self.path=='/api/confirm':
    r=record(b['patent_id']);id=str(b['IDFE'])
    if id not in CARDMAP:raise ValueError('Неизвестный IDFE')
    if b['field'] not in ['abstract','description','claims']:raise ValueError('Неверный раздел')
    value={k:b.get(k) for k in ['input','object','output','evidence','effect_name']};validate_extraction(value,r[b['field']])
    if not value['evidence']:raise ValueError('Нельзя подтвердить пустое извлечение')
    if not b.get('reviewer','').strip():raise ValueError('Укажи проверяющего')
    finding=dict(value,IDFE=id,patent_id=b['patent_id'],field=b['field'],reviewer=b['reviewer'],confirmed_at=time.strftime('%Y-%m-%d %H:%M:%S'),status='user_confirmed',source_url=r['url'],origin='manual_review',thesaurus_terms=THESAURUS.mechanism(value),thesaurus_version=THESAURUS.audit['version'])
    with LOCK:
     s=state()
     if not any(all(f.get(k)==finding[k] for k in ['IDFE','patent_id','field','evidence']) for f in s['findings']):s['findings'].append(finding)
     save(s)
    self.send({'ok':True,'state':s})
   elif self.path=='/api/review_fact':
    job=str(b['job_id'])
    if len(job)!=32 or any(c not in '0123456789abcdef' for c in job):raise ValueError('Неверный анализ')
    files=[p for p in [DATA/(job+'.json'),*DATA.glob(job+'.json.*.pending')] if p.exists()]
    if not files:raise ValueError('Результат анализа отсутствует')
    analysis=json.loads(max(files,key=lambda p:p.stat().st_mtime_ns).read_text(encoding='utf-8'))
    index=int(b['index'])
    facts_list=analysis.get('application_facts',{}).get('facts',[])
    if not 0<=index<len(facts_list):raise ValueError('Факт отсутствует')
    decision=b['decision']
    if decision not in ['accepted','rejected']:raise ValueError('Неверное решение')
    if not str(b.get('reviewer','')).strip():raise ValueError('Укажи проверяющего')
    effect=str(b.get('IDFE') or '')
    if decision=='accepted' and effect not in CARDMAP:raise ValueError('Для связи укажи существующий IDFE')
    review={'fact_id':job+'-'+str(index),'job_id':job,'fact':facts_list[index],
      'decision':decision,'IDFE':effect if decision=='accepted' else None,
      'reviewer':b['reviewer'],'reviewed_at':time.strftime('%Y-%m-%d %H:%M:%S')}
    with LOCK:
     st=state();reviews=[r for r in st.get('fact_reviews',[]) if r['fact_id']!=review['fact_id']]
     reviews.append(review);st['fact_reviews']=reviews;save(st)
    self.send({'ok':True,'review':review})
   elif self.path=='/api/evaluate':
    id=str(b['IDFE'])
    if id not in CARDMAP:raise ValueError('Неизвестный IDFE')
    with LOCK:
     s=state()
     if not any(str(f['IDFE'])==id for f in s['findings']):raise ValueError('Сначала подтверди хотя бы одну находку этого эффекта')
     result=evaluate(id,s['findings'],b['scores']);s['scores'][id]=b['scores'];save(s)
    self.send(result)
   else:self.send({'error':'Не найдено'},404)
  except Exception as e:self.send({'error':str(e)},400)
if __name__=='__main__':
 if not (DATA/'Последний результат.json').exists():
  previous=[p for p in DATA.glob('*.json') if len(p.stem)==32 and all(c in '0123456789abcdef' for c in p.stem)]
  if previous:
   latest=max(previous,key=lambda p:p.stat().st_mtime_ns)
   previous_result=json.loads(latest.read_text(encoding='utf-8'))
   previous_result['saved_file']=str(latest)
   previous_result['automatic_assessment']=automatic_assessment(previous_result,state()['findings'])
   write_json(DATA/'Последний результат.json',previous_result)
 with LOCK:save(state())
 print('http://127.0.0.1:8095',flush=True)
 ThreadingHTTPServer(('127.0.0.1',8095),Handler).serve_forever()
