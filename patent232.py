"""v23.2 — direct extraction after deterministic, catalogue-free text filtering."""
import re,json,hashlib,time
from pathlib import Path
import patent23 as common
import patent231 as direct
VERSION='v23.2'
BUDGET=10000
# Broad cues of patent exposition and physics; no individual effect names, cards or expert labels.
SECTION=re.compile(r'принцип\w*\s+действ|работает\s+следующ|работа\s+устройств|осуществлен\w*\s+(?:способ|изобретен)|предлагаем|заявляем|техническ\w*\s+результат|сущност\w*\s+изобретен|в\s+данном\s+изобретен|согласно\s+изобретен|при\s+реализац',re.I)
CAUSE=re.compile(r'вследствие|обусловлен|под\s+действием|воздействи|приводит\s+к|позволяет\s+получ|в\s+результате|за\s+счет|зависит\s+от|по\s+мере|при\s+(?:увеличен|уменьшен|изменен|нагрев|охлажд|подач)|причин|взаимодейств',re.I)
QUANTITY=re.compile(r'\b\d+(?:[.,]\d+)?\s*(?:к?гц|мгц|ггц|па|кпа|мпа|кв|вт|квт|мв|м?а|мкм|нм|мм|°\s*[сc]|кельвин|тл|н/м|дж)\b',re.I)
def chunks(text,budget=BUDGET):
    doc=common.split(text);n=len(doc);total=sum(map(len,doc))
    if not doc:return [],{'segments_total':0,'segments_sent':0,'chars_total':0,'chars_sent':0,'chunks':0}
    # Score segments solely by textual cues and neighboring structure.
    scores=[]
    last_own=-1000;last_analog=-1000
    for i,s in enumerate(doc):
        own=bool(SECTION.search(s));analog=bool(common.ANALOG.search(s))
        if own:last_own=i
        if analog and not own:last_analog=i
        own_context=(i-last_own<=5 and last_own>=last_analog)
        analog_context=(i-last_analog<=4 and last_analog>last_own)
        phys=bool(common.PHYS.search(s));change=bool(common.CHANGE.search(s));cause=bool(CAUSE.search(s));quantity=bool(QUANTITY.search(s))
        val=8*own+5*(phys and change)+4*cause+2*phys+2*quantity+3*own_context-3*analog_context
        # Avoid selecting lengthy inventories simply by number of words.
        if len(s)<35:val-=1
        scores.append(val)
    picked=set();remaining=budget
    def take(i):
        nonlocal remaining
        if 0<=i<n and i not in picked and len(doc[i])<=remaining:picked.add(i);remaining-=len(doc[i]);return True
        return False
    def window(i):
        if take(i):
            take(i-1);take(i+1)
    if total<=budget:picked=set(range(n));remaining=budget-total
    else:
        # Reserve a small portion of context for representative introduction and strong operation markers.
        for i in range(min(2,n)):take(i)
        section_ids=sorted((i for i,s in enumerate(doc) if SECTION.search(s)),key=lambda i:(-scores[i],i))
        for i in section_ids[:4]:window(i)
        # One representative from each of four-position bands prevents a single passage dominating.
        for lo in range(0,n,max(1,(n+3)//4)):
            hi=min(n,lo+max(1,(n+3)//4))
            i=max(range(lo,hi),key=lambda i:(scores[i],-i))
            if scores[i]>0:window(i)
        for i in sorted(range(n),key=lambda i:(-scores[i],i)):
            if remaining<35:break
            window(i)
    chosen=sorted(picked)
    cov={'segments_total':n,'segments_sent':len(chosen),'chars_total':total,'chars_sent':sum(len(doc[i]) for i in chosen),'chunks':1,'selected_sentence_ids':[i+1 for i in chosen],'filter':'section/causality/physics/quantities; no catalogue; budget '+str(budget)}
    return [{'sentences':{str(i+1):doc[i] for i in chosen}}],cov
def run(model,backend,folder,generate,limit=None,identity=None):
    return direct.run(model,backend,folder,generate,limit,identity,version=VERSION,selector=chunks,selector_path=Path(__file__))
if __name__=='__main__':
    import argparse
    from urllib.parse import urlparse
    import benchmark as b
    a=argparse.ArgumentParser();a.add_argument('--backend',choices=['ollama','llama'],required=True);a.add_argument('--api',required=True);a.add_argument('--model',required=True);a.add_argument('--run',required=True);a.add_argument('--identity',required=True);a.add_argument('--limit',type=int);args=a.parse_args()
    u=urlparse(args.api)
    if u.scheme!='http' or u.hostname not in ('127.0.0.1','localhost','::1') or u.path or u.query or u.username:raise ValueError('Local API only')
    if not re.fullmatch(r'[a-zA-Z0-9_-]+',args.run):raise ValueError('Invalid run')
    run(args.model,args.backend,Path(__file__).resolve().parent/'results'/args.run,lambda q:b.call(args.api,args.backend,q),args.limit,args.identity)
