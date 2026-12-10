"""Two experimentally comparable extraction variants: numbered RAG and direct extraction."""
import collections, difflib, json, re
from validation import lemma,tokens,name_quote
from unified import load_catalog, normalize_title, names, PHYSICAL_CHANGE, PHYSICAL_TERM, ANALOG, APPLICATION, NEGATIVE

RAG_PROMPT="""Найди в тексте патента физические эффекты, включая эффекты в известных решениях и нежелательные явления. Тебе дан список пронумерованных карточек. Выбирай только карточки, которые действительно описаны или прямо названы в тексте. Номер pick — только целое число из списка; НЕ название, НЕ текст, НЕ идентификатор FE. Укажи номера предложений с доказательством и скопируй короткую точную цитату из одного из них. Не придумывай цитату. Если название не встречается, цитата должна описывать именно отличительный физический механизм. Не выбирай карточку только из-за общих слов. Один номер карточки — одна находка; можно перечислить несколько предложений. Если ничего нет, верни пустой findings. Не выводи никаких иных полей."""
DIRECT_PROMPT="""Извлеки из данного фрагмента патентного текста физические эффекты или явно описанные физические механизмы, включая известные решения и нежелательные проявления. Никакого справочника нет. Для каждого эффекта укажи краткое общепринятое название на русском; если название не известно, кратко назови физический механизм, не придумывай собственную теорию. Укажи номера предложений и скопируй точную цитату из одного из них. Не принимай общие технические действия, цели, названия компонентов, параметры и перечисления за физический эффект без соответствующего механизма. Если автор явно называет технический эффект/метод, допустимо извлечь его отдельно. Не повторяй одно явление. При отсутствии доказательств оставь findings пустым. Не выводи дополнительных полей."""
GENERIC={'эффект','явление','сила','энергия','давление','температура','свет','течение','движение','система','устройство','изменение','вещество','материал','поле','процесс','метод','способ','работа','параметр','величина','значение'}
STOP={'и','в','на','при','с','из','к','по','от','для','до','не','это','как','или','что','быть','тот','этот'}
def norm_words(s):return tuple(lemma(t.group()) for t in tokens(s))
def meaningful(s):return {w for w in norm_words(s) if len(w)>2 and w not in GENERIC and w not in STOP}
def card_aliases(c):
    return list(dict.fromkeys([c['name']]+names(c)+c.get('aliases',[])))
def request(source, model, cards=None, max_tokens=1800):
    rag=cards is not None
    common=dict(sentences={'type':'array','items':{'type':'integer'},'minItems':1,'maxItems':5},
                quote={'type':'string','maxLength':240})
    if rag:
        props={'pick':{'type':'integer','enum':list(range(1,len(cards)+1))},**common}
        payload={'sentences':source['sentences'],'cards':[{'n':i,'name':c['name'],'definition':c['definition'][:300],
                  'aliases':c.get('aliases',[])[:5],'features':c.get('features','')[:160]} for i,c in enumerate(cards.values(),1)]}
    else:
        props={'effect':{'type':'string','maxLength':160},**common}
        payload={'sentences':source['sentences']}
    schema={'type':'object','properties':{'findings':{'type':'array','maxItems':16,'items':{'type':'object','properties':props,
        'required':list(props),'additionalProperties':False}}},'required':['findings'],'additionalProperties':False}
    return dict(model=model,temperature=0,seed=42,max_tokens=max_tokens,
        chat_template_kwargs={'enable_thinking':False},
        messages=[dict(role='system',content=RAG_PROMPT if rag else DIRECT_PROMPT),dict(role='user',content=json.dumps(payload,ensure_ascii=False))],
        response_format={'type':'json_schema','json_schema':{'name':'findings','schema':schema}})
def full_chunks(text,field='описания',limit=8000):
    """Cover all non-whitespace characters; overlap one segment without changing IDs."""
    parts=[]
    for paragraph in re.split(r'\n\s*\n',text):
        for sentence in re.split(r'(?<=[.!?])\s+(?=[А-ЯЁA-Z0-9])',paragraph):
            sentence=sentence.strip()
            while len(sentence)>1800:
                pos=sentence.rfind(' ',0,1800)
                if pos<1:pos=1800
                parts.append(sentence[:pos]);sentence=sentence[pos:].lstrip()
            if sentence:parts.append(sentence)
    if not parts:return []
    out=[];i=0
    while i<len(parts):
        start=i;end=i;size=0
        while end<len(parts) and (size+len(parts[end])<=limit or end==start):
            size+=len(parts[end]);end+=1
        ids=list(range(start+1,end+1))
        out.append({'field':field,'sentences':{str(j):parts[j-1] for j in ids},'paragraphs':{'full':ids}})
        if end==len(parts):break
        i=max(start+1,end-1)
    return out
def literal_quote(quote,sentence):
    if not isinstance(quote,str) or len(quote.strip())<3:return ''
    pattern=r'\s+'.join(re.escape(w) for w in quote.strip().split())
    m=re.search(pattern,sentence,re.I)
    return m.group() if m else ''
def role_for(sentence,field):
    if field=='формула':return 'применение'
    if NEGATIVE.search(sentence):return 'нежелательное'
    if ANALOG.search(sentence) and not APPLICATION.search(sentence):return 'аналог'
    if APPLICATION.search(sentence) and not ANALOG.search(sentence):return 'применение'
    return 'неясно'
def resolve_evidence(item,key,card,source,kind,model_name=None):
    name=card['name'] if card else model_name or ''
    cit=[]
    for v in item.get('sentences',[]) if isinstance(item.get('sentences'),list) else []:
        try:i=int(v)
        except (ValueError,TypeError):continue
        if str(i) in source['sentences'] and i not in cit:cit.append(i)
    sent=source['sentences'];quote=item.get('quote','')
    result=dict(item={'name':name,'id':key or '', 'sentences':cit,'quote':quote,'role':'неясно'},
                selected_id=key,proposed_id=None,status='отклонено',reason=None,witnesses=[],evidence={str(i):sent[str(i)] for i in cit})
    if model_name is not None:result['model_name']=model_name
    if not card:
        result.update(status='не сопоставлен',reason='Неоднозначное или отсутствующее соответствие каталогу')
        # Preserve evidence even when ID is not available.
        for i in cit:
            q=literal_quote(quote,sent[str(i)])
            if q:result['witnesses'].append(dict(sentence=i,quote=q,type='цитата',role=role_for(sent[str(i)],source.get('field')),recovered=False))
        return result
    variants=[a for a in card_aliases(card) if meaningful(a)]
    # Verify literal named mentions anywhere in the text actually submitted to the model.
    # A recovered quotation is always explicitly indicated.
    for i in cit+[int(k) for k in sent if int(k) not in cit]:
        s=sent[str(i)]
        matches=[(a,name_quote(a,s)) for a in variants]
        matches=[(a,q) for a,q in matches if q]
        if matches:
            a,q=max(matches,key=lambda p:len(tokens(p[0])))
            typ='название' if len(tokens(a))>=2 else 'однословное название'
            result['evidence'][str(i)]=s
            result['witnesses'].append(dict(sentence=i,quote=q,type=typ,role=role_for(s,source.get('field')),recovered=i not in cit))
            if len(result['witnesses'])>=3:break
    # If a name is not literally present, require a genuine quotation and physical/technical specificity.
    if not result['witnesses']:
        for i in cit:
            s=sent[str(i)];q=literal_quote(quote,s)
            if not q:continue
            terms=meaningful(q);overlap=terms&meaningful(card['name']+' '+card['definition']+' '+card.get('features',''))
            if len(terms)>=3 and ((PHYSICAL_CHANGE.search(q) and PHYSICAL_TERM.search(q)) or len(overlap)>=2):
                result['witnesses'].append(dict(sentence=i,quote=q,type='физический признак',role=role_for(s,source.get('field')),recovered=False))
    witnesses=result['witnesses']
    if witnesses:
        result['proposed_id']=key
        result['status']='название подтверждено текстом' if any(w['type']=='название' for w in witnesses) else 'требует смысловой проверки'
    else:result['reason']='Не найдено название или дословная содержательная цитата'
    return result

class NameIndex:
    """No expert lookup and no embedding retrieval; catalogue mapping occurs after extraction."""
    def __init__(self,cards):
        self.cards=cards
        self.exact=collections.defaultdict(set);self.primary=collections.defaultdict(set)
        self.terms=collections.defaultdict(set)
        self.aliases={}
        for key,c in cards.items():
            self.primary[norm_words(c['name'])].add(key)
            values=[a for a in card_aliases(c) if meaningful(a)]
            self.aliases[key]=values
            for a in values:
                self.exact[norm_words(a)].add(key)
                for w in meaningful(a):self.terms[w].add(key)
    def match(self,name,source):
        if not isinstance(name,str) or not meaningful(name):return None,[],'нет конкретного названия'
        n=norm_words(name);keys=self.primary.get(n,set()) or self.exact.get(n,set())
        if len(keys)==1:return next(iter(keys)),list(keys),'точное название/синоним'
        if len(keys)>1:
            return None,sorted(keys),'неоднозначное название'
        # Approximate lexical candidates are review-only, unless the unique high-confidence
        # catalogue name is explicitly witnessed in the submitted text.
        if not meaningful(name):return None,[],'не сопоставлен'
        w=meaningful(name);possible=set().union(*(self.terms.get(t,set()) for t in w))
        ranked=[]
        for key in possible:
            score=0.0
            for a in self.aliases[key]:
                v=meaningful(a);j=len(w&v)/len(w|v) if w|v else 0
                seq=difflib.SequenceMatcher(None,normalize_title(name),normalize_title(a)).ratio()
                score=max(score,0.6*j+0.4*seq)
            ranked.append((score,key))
        ranked.sort(reverse=True);suggestions=[k for s,k in ranked[:3] if s>=0.45]
        if ranked and ranked[0][0]>=0.84 and (len(ranked)==1 or ranked[0][0]-ranked[1][0]>=0.08):
            key=ranked[0][1]
            if any(name_quote(a,s) for a in self.aliases[key] if len(tokens(a))>=2 for s in source['sentences'].values()):
                return key,suggestions,'приближённое имя и буквальное подтверждение'
        return None,suggestions,'приближённые кандидаты требуют ручной проверки'

def rag_results(items,source,cards):
    keys=list(cards);out=[]
    for item in items:
        if not isinstance(item,dict):continue
        value=item.get('pick')
        p=int(value) if (type(value) is int or isinstance(value,str) and value.isdigit()) else 0
        key=keys[p-1] if 1<=p<=len(keys) else None
        r=resolve_evidence(item,key,cards.get(key),source,'rag')
        r['raw_item']=item;out.append(r)
    return out
def direct_results(items,source,index):
    out=[]
    for item in items:
        if not isinstance(item,dict):continue
        name=item.get('effect','');key,suggestions,method=index.match(name,source)
        r=resolve_evidence(item,key,index.cards.get(key),source,'direct',name)
        r.update(raw_item=item,mapping_method=method,mapping_candidates=suggestions)
        out.append(r)
    return out
def merge(results):
    # Keep best evidence for each mapped ID, and preserve unmatched/rejected rows separately.
    best={};rest=[]
    for r in results:
        key=r.get('proposed_id')
        if not key:rest.append(r);continue
        if key not in best:best[key]=r;continue
        b=best[key]
        b['evidence'].update(r['evidence'])
        for w in r['witnesses']:
            if w not in b['witnesses']:b['witnesses'].append(w)
        if r['status']=='название подтверждено текстом':b['status']=r['status']
    return list(best.values())+rest


