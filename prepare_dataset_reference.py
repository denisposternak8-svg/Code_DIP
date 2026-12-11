import csv,json,random,re,hashlib,collections,unicodedata
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SRC=ROOT.parent/'Экспертный тест RAG_v01/physical_effect_rag-main/data/parsed_effects.csv'
FIELDS=('name','input_params','object','output_params')
SEED=42
def norm(s): return ' '.join(re.findall(r'[а-яёa-z0-9]+',unicodedata.normalize('NFKC',s).casefold().replace('ё','е')))
def write(p,items):
    with p.open('w',encoding='utf8') as f:
        for item in items:f.write(json.dumps(item,ensure_ascii=False)+'\n')
def main():
    data=ROOT/'data';data.mkdir(exist_ok=True)
    rows=list(csv.DictReader(SRC.open(encoding='utf-8-sig',newline='')))
    good=[r for r in rows if all((r[k] or '').strip() for k in (*FIELDS,'description','id'))]
    assert len(good)==1198
    parent=list(range(len(good)))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[b]=a
    names={}; texts={}; grams=[]; index=collections.defaultdict(list)
    for i,r in enumerate(good):
        for table,key in [(names,norm(r['name'])),(texts,norm(r['description']))]:
            if key in table:union(i,table[key])
            else:table[key]=i
        ts=norm(r['description']).split(); g=set(zip(ts,ts[1:],ts[2:])); grams.append(g)
        possible=set(j for v in g for j in index[v])
        for j in possible:
            h=grams[j]
            if g and h and len(g&h)/len(g|h)>=.75:union(i,j)
        for v in g:index[v].append(i)
    groups=collections.defaultdict(list)
    for i,r in enumerate(good):groups[find(i)].append(r)
    shuffled=list(groups.values());random.Random(SEED).shuffle(shuffled)
    buckets={k:[] for k in ('train','validation','test')}; limits={'train':1050,'validation':98,'test':50}
    for group in shuffled:
        for k in ('test','validation','train'):
            if len(buckets[k])+len(group)<=limits[k]:buckets[k].extend(group);break
        else:raise RuntimeError('Cannot fit grouped split')
    assert {k:len(v) for k,v in buckets.items()}==limits
    from benchmark import SYSTEM, user_text
    assignment=[]
    for k,rs in buckets.items():
        rs.sort(key=lambda r:int(r['id']))
        records=[{'idfe':r['id'],'text':r['description'].strip(),'gold':{f:r[f].strip() for f in FIELDS}} for r in rs]
        write(data/(k+'.jsonl'),records)
        if k!='test':
            write(data/(k+'_chat.jsonl'),[{'messages':[{'role':'system','content':SYSTEM},{'role':'user','content':user_text(r['text'])},{'role':'assistant','content':json.dumps(r['gold'],ensure_ascii=False)}]} for r in records])
        assignment.extend({'idfe':r['id'],'split':k} for r in rs)
    manifest={'seed':SEED,'source_sha256':hashlib.sha256(SRC.read_bytes()).hexdigest(),'counts':limits,'groups':len(groups),'multi_record_groups':sum(len(x)>1 for x in groups.values()),'excluded':[{'idfe':r['id'],'missing':[k for k in (*FIELDS,'description') if not r[k].strip()]} for r in rows if r not in good],'assignments':assignment,'group_rule':'normalized exact name or description, or word trigram Jaccard >=0.75; not exhaustive semantic deduplication'}
    (data/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
    print(limits,'groups',len(groups),'multi',manifest['multi_record_groups'])
if __name__=='__main__':main()
