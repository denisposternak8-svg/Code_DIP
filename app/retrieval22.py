"""v21: diversified retrieval from the complete description, no expert labels used."""
import collections
import math
import re
import numpy as np
from unified import UnifiedRetriever, names, normalize_title, validate, PHYSICAL_TERM, PHYSICAL_CHANGE
from validation import tokens, lemma, name_quote

COMMON = {'эффект','явление','сила','энергия','давление','температура','свет','течение','движение','напряжение','измерение','излучение','колебания','волна','нагрев','охлаждение','система','устройство','вещество','материал','изменение','сопротивление'}
def terms(text): return tuple(lemma(t.group()) for t in tokens(text))

def split(full):
    out=[]
    for para in full.split('\n\n'):
        for sentence in re.split(r'(?<=[.!?])\s+(?=[А-ЯЁA-Z0-9])',para):
            if len(sentence.strip())>=20: out.append(sentence.strip())
    return out

class Retriever21(UnifiedRetriever):
    def __init__(self, embedding_model):
        super().__init__(embedding_model)
        self.phrases=collections.defaultdict(list)
        self.single={}
        for key, card in self.cards.items():
            for alias in set(names(card)+[card['name']]+card.get('aliases',[])):
                t=terms(alias)
                if not t: continue
                if len(t)==1:
                    if len(t[0])<6 or t[0] in COMMON or not re.fullmatch('[а-яё-]+',t[0]):continue
                    self.single.setdefault(key,[]).append(alias)
                self.phrases[t[0]].append((t,key))
        for k in self.phrases:
            self.phrases[k]=list(set(self.phrases[k]))
        # Index individual rare terms, so non-contiguous and inflected names can
        # be proposed even when the complete name is absent.
        self.partial=collections.defaultdict(set)
        for key,card in self.cards.items():
            for alias in names(card)+[card['name']]:
                phrase=tuple(w for w in terms(alias) if len(w)>=4 and w not in COMMON and w not in {'эффект','явление','зависимость','изменение','способ','процесс','метод','характеристика','свойство'})
                if not phrase:continue
                for w in set(phrase):self.partial[w].add((key,phrase))
        self.df={w:len({key for key,_ in pairs}) for w,pairs in self.partial.items()}
    def prepare(self,source,full_text):
        doc=split(full_text)
        norm=[terms(s) for s in doc]
        hits=collections.defaultdict(dict)
        for i,ts in enumerate(norm):
            for j,w in enumerate(ts):
                for phrase,key in self.phrases.get(w,[]):
                    if ts[j:j+len(phrase)]==phrase:
                        hits[key][i]=max(hits[key].get(i,0),len(phrase))
        # Retain v20 input and supplement a bounded number of diverse windows.
        groups=list(source['paragraphs'].values())
        passages=[' '.join(source['sentences'][str(i)] for i in group) for group in groups]
        windows=[]
        for i in range(len(doc)):
            if i%2==0 or any(i in h for h in hits.values()):
                context=' '.join(doc[max(0,i-1):i+2])
                score=(2*bool(PHYSICAL_TERM.search(doc[i]))+2*bool(PHYSICAL_CHANGE.search(doc[i]))+
                       sum(1 for h in hits.values() if i in h))
                windows.append((score,i,context[:1400]))
        # Avoid a huge prompt or dominant repeated paragraphs.
        ranked=sorted(windows,key=lambda w:(-w[0],w[1]))
        chosen=[]
        for w in ranked:
            if all(abs(w[1]-x[1])>1 for x in chosen):
                chosen.append(w)
            if len(chosen)>=24:break
        passages += [w[2] for w in chosen]
        if not passages: passages=[full_text[:1400]]
        q=self.embedder.encode(['query: '+p for p in passages],normalize_embeddings=True,show_progress_bar=False)
        scores=q@self.vectors.T
        # Direct named hits, then independent passage leaders and global E5 neighbours.
        direct=sorted(hits,key=lambda k:(-max(hits[k].values()),-min(3,len(hits[k])),k))
        cap=min(24,max(16,len(direct)+8))
        selected={}; titles=set()
        def add(key,kind):
            title=normalize_title(self.cards[key]['name'])
            if len(selected)<cap and key not in selected and title not in titles:
                selected[key]={**self.cards[key],'search':kind};titles.add(title)
        for key in direct[:max(8,cap-5)]:add(key,'название по полному описанию')
        # Prefer high-scoring semantic candidates at diverse passages, not only one global peak.
        best=np.max(scores,axis=0)
        leaders=[]
        for p in range(scores.shape[0]):
            for j in np.argsort(-scores[p])[:4]:
                leaders.append((float(scores[p,j]),int(j)))
        for _,j in sorted(leaders,reverse=True):
            add(self.ids[j],'E5 по отдельным фрагментам')
            if len(selected)>=cap-4:break
        for j in np.argsort(-best):
            add(self.ids[int(j)],'E5 общий')
            if len(selected)>=cap:break
        # Keep all initial candidates, then extend by up to eight distinct
        # lexical/semantic alternatives. This never removes initial candidates.
        cap=min(32,cap+8)
        partial_rank={}
        for i,ts in enumerate(norm):
            words=set(ts)
            if not words:continue
            for w in words:
                if self.df.get(w,999)>32:continue
                for key,phrase in self.partial.get(w,()):
                    if key in selected:continue
                    match=words&set(phrase)
                    rare=max((1/(1+self.df.get(t,999)) for t in match),default=0)
                    if len(match)>=2 and len(match)>=max(2,math.ceil(0.60*len(set(phrase)))):
                        score=2+len(match)/max(1,len(set(phrase)))+rare
                    elif len(match)==1 and len(w)>=7 and self.df.get(w,999)<=5 and (PHYSICAL_TERM.search(doc[i]) or PHYSICAL_CHANGE.search(doc[i])):
                        score=1+rare
                    else:continue
                    old=partial_rank.get(key)
                    if not old or score>old[0]:partial_rank[key]=(score,i)
        for key,(_score,i) in sorted(partial_rank.items(),key=lambda pair:(-pair[1][0],pair[0]))[:6]:
            add(key,'редкие слова и неполное название')
            if key in selected and key not in hits:hits[key][i]=1
        for j in np.argsort(-best):
            add(self.ids[int(j)],'дополнительный E5')
            if len(selected)>=cap:break
        result={**source,'sentences':dict(source['sentences']),'paragraphs':dict(source['paragraphs'])}
        existing=set(result['sentences'].values())
        budget=6000
        def append_window(i):
            nonlocal budget
            if i<0 or i>=len(doc):return
            group=[s for s in doc[max(0,i-1):i+2] if s not in existing]
            if sum(map(len,group))>budget:
                group=[doc[i]] if doc[i] not in existing and len(doc[i])<=budget else []
            if not group:return
            ids=[]
            for s in group:
                n=max(map(int,result['sentences']),default=0)+1
                result['sentences'][str(n)]=s;existing.add(s);ids.append(n);budget-=len(s)
            result['paragraphs']['v21.'+str(ids[0])]=ids
        # Give each selected named card a witness first; then semantic nearest windows.
        for key in selected:
            if key in hits:
                i=max(hits[key],key=lambda j:(hits[key][j],bool(PHYSICAL_CHANGE.search(doc[j])),-j))
                if doc[i] not in existing:append_window(i)
        for key in selected:
            if chosen:
                j=self.ids.index(key)
                best_window=int(np.argmax(scores[len(groups):,j]))
                append_window(chosen[best_window][1])
        return result,selected

def validate21(item, source, cards):
    result=validate(item,source,cards)
    if result.get('proposed_id'):return result
    # Single-word catalogue names can be exact but ambiguous; require context and flag for review.
    key=item.get('id'); card=cards.get(key)
    if not card or normalize_title(item.get('name',''))!=normalize_title(card['name']):return result
    if len(tokens(card['name']))!=1:return result
    for i in item.get('sentences',[]):
        sentence=source['sentences'].get(str(i),'')
        quote=name_quote(card['name'],sentence)
        if quote and PHYSICAL_TERM.search(sentence) and PHYSICAL_CHANGE.search(sentence):
            return dict(item=item,proposed_id=key,status='требует смысловой проверки',reason='Однословное название, физический контекст требует проверки',
                evidence={str(i):sentence},witnesses=[dict(sentence=i,quote=quote,type='название',role='неясно',context={str(i):sentence},recovered=False)])
    return result


