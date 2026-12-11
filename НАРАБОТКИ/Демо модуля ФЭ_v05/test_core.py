import unittest,tempfile,json,threading,urllib.request,urllib.error
from pathlib import Path
from core import validate_extraction,evaluate,shortlist
import server

class DemoTests(unittest.TestCase):
 def test_placeholder_blocked(self):
  with self.assertRaises(ValueError):validate_extraction(dict(input='входное воздействие',object='x',output='y',evidence='abc',effect_name=None),'abc')
 def test_changed_quote_blocked(self):
  with self.assertRaises(ValueError):validate_extraction(dict(input='a',object='b',output='c',evidence='different',effect_name=None),'abc')
 def test_insufficient(self):self.assertEqual(validate_extraction(dict.fromkeys(['input','object','output','evidence','effect_name']),'abc'),'insufficient')
 def test_missing_not_zero(self):
  r=evaluate('26',[],{'K1':{'value':0,'basis':'источник'}})
  self.assertEqual(r['coverage'],1);self.assertEqual(r['partial_mean'],0);self.assertIsNone(r['integral'])
 def test_complete_integral(self):self.assertEqual(evaluate('26',[],{f'K{i}':{'value':.5,'basis':'источник'} for i in range(1,9)})['integral'],.5)
 def test_proposed_weights(self):
  scores={f'K{i}':{'value':0,'basis':'test'} for i in range(1,9)}
  scores['K4']['value']=1
  self.assertEqual(evaluate('244',[],scores)['integral'],.2)
  r=evaluate('244',[],{'K1':{'value':1,'basis':'test'},'K4':{'value':0,'basis':'test'}})
  self.assertAlmostEqual(r['partial_mean'],.375)
  self.assertAlmostEqual(r['weight_coverage'],.32)
 def test_numbered_evidence_preserves_original(self):
  from core import numbered
  text='Поле действует на кристалл.Он меняет размер.'
  values={'input':'поле','object':'кристалл','output':'размер','effect_name':None,'evidence_ids':[1,2]}
  result=numbered.materialize(values,text)
  self.assertTrue(all(span['text']==text[span['start']:span['end']] for span in result['evidence_spans']))
  with self.assertRaises(ValueError):numbered.materialize(dict(values,evidence_ids=[999]),text)
 def test_automatic_report_does_not_invent_scores(self):
  from assessments import automatic_assessment
  result=automatic_assessment({'validation':'invalid'},[])
  self.assertEqual(len(result['criteria']),8)
  self.assertIsNone(result['integral'])
  self.assertTrue(all(item['value'] is None and item['basis'] for item in result['criteria']))
 def test_result_and_export_are_saved(self):
  original_data,original_state=server.DATA,server.STATE
  try:
   with tempfile.TemporaryDirectory() as folder:
    server.DATA=Path(folder);server.STATE=server.DATA/'state.json'
    r=server.persist_result('testjob',{'validation':'invalid','validation_error':'test','candidates':[]})
    self.assertTrue((server.DATA/'Последний результат.json').exists())
    self.assertTrue((server.DATA/'Экспорт.json').exists())
    self.assertEqual(len(r['automatic_assessment']['criteria']),8)
  finally:server.DATA,server.STATE=original_data,original_state
 def test_piezo_candidate_retrieval(self):
  cs=shortlist('импульсная электрическая нагрузка пьезоэлектрический элемент изменение расстояния между торцами',server.CARDS)
  self.assertIn('244',[c['IDFE'] for c in cs])
 def test_api_persistence_and_evidence(self):
  original=server.STATE;original_data=server.DATA
  with tempfile.TemporaryDirectory() as temp:
   server.STATE=Path(temp)/'state.json';server.DATA=Path(temp);http=server.ThreadingHTTPServer(('127.0.0.1',0),server.Handler)
   threading.Thread(target=http.serve_forever,daemon=True).start();url=f'http://127.0.0.1:{http.server_port}'
   def post(path,b):
    req=urllib.request.Request(url+path,data=json.dumps(b).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req) as r:return json.load(r)
   try:
    r=server.record('RU2191942C2');quote='при приложении к его электродам импульсной электрической нагрузки'
    self.assertIn(quote,r['abstract'])
    b=dict(patent_id=r['patent_id'],field='abstract',IDFE='244',input='импульсная электрическая нагрузка',object='пьезоэлектрический элемент',output='изменение расстояния между торцами',evidence=quote,effect_name=None,reviewer='TEST ONLY')
    post('/api/confirm',b);post('/api/confirm',b);self.assertEqual(len(server.state()['findings']),1)
    post('/api/evaluate',{'IDFE':'244','scores':{'K3':{'value':.25,'basis':'TEST ONLY'}}})
    saved=json.loads(server.STATE.read_text(encoding='utf-8'));self.assertEqual(saved['scores']['244']['K3']['value'],.25)
    with self.assertRaises(urllib.error.HTTPError):post('/api/confirm',dict(b,evidence='made up'))
    with urllib.request.urlopen(url+'/api/export') as r:export=json.load(r)
    self.assertIsNone(export['evaluations'][0]['integral']);self.assertEqual(export['findings'][0]['IDFE'],'244')
   finally:http.shutdown();http.server_close();server.STATE=original;server.DATA=original_data
if __name__=='__main__':unittest.main(verbosity=2)
