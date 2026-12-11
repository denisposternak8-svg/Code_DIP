"""Role-preserving terminology reranking, retaining the previous lexical baseline."""
from functools import lru_cache
import importlib.util
from pathlib import Path
from thesaurus import get_thesaurus

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('lexical_v04',ROOT/'НАРАБОТКИ/Анализ ФЭ_v04/core.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)

@lru_cache(maxsize=2000)
def card_terms(fid,inp,obj,out):
    return get_thesaurus().mechanism(dict(input=inp,object=obj,output=out))

def overlap(query,card):
    qi={h['id'] for h in query if h['retrieval_eligible']};ci={h['id'] for h in card if h['retrieval_eligible']}
    exact=sorted(qi&ci)
    # Exact same nodes only. Common parent and sibling do not imply equivalence.
    return len(exact),exact

def shortlist(value,cards,limit=12):
    if isinstance(value,str):value={'input':'','object':'','output':'','effect_name':value,'evidence':value}
    thes=get_thesaurus();query=thes.mechanism(value)
    ranked=base.shortlist(value,cards,len(cards));scores={c['IDFE']:c.get('lexical_score',0) for c in ranked}
    candidates=[]
    for c in cards:
        ct=card_terms(c['IDFE'],c.get('textInp',''),c.get('textObj',''),c.get('textOut',''))
        evidence={};support=0;reverse=0
        for role in ('input','object','output'):
            n,ids=overlap(query[role],ct[role]);evidence[role]=ids
            support+=min(n,3)*(1 if role=='object' else 2)
        reverse=overlap(query['input'],ct['output'])[0]+overlap(query['output'],ct['input'])[0]
        lexical=scores.get(c['IDFE'],0)
        if lexical or support:
            candidates.append(dict(c,lexical_score=lexical,thesaurus_score=support,
                reverse_role_overlap=reverse,thesaurus_support=evidence,
                thesaurus_terms=ct,retrieval_score=lexical+2.0*support-1.0*min(reverse,4),
                retrieval_version='role-thesaurus-v01'))
    # This rank is a search heuristic, not an assessment or a confirmation.
    return sorted(candidates,key=lambda c:(-c['retrieval_score'],-c['thesaurus_score'],int(c['IDFE'])))[:limit]
