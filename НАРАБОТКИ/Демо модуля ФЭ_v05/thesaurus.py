"""Typed terminology: XML parent tree and allowed-child graph are kept separate.

Terminology supports retrieval and validation; it never proves a mechanism or K6.
"""
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import unicodedata
import xml.etree.ElementTree as ET
import pymorphy3

ROOT = Path(__file__).resolve().parents[2]
XML = ROOT/'БД/Материалы руководителя/2026-11-09/Thes (1).xml'
LINKS = ROOT/'БД/Исходные базы и выгрузки/sofi_ThesChild.json'
VERSION = 'thesaurus-integrated-v01'
ALIAS_VERSION = 'curated-terminology-v01'
STOP = {'или','для','при','как','над','под','его','это','величин','параме','свойст','особен','прочие','другие','воздей','характ','словар','объект','описан','физиче','количе','времен','простр'}
GENERIC = {'ROOT','VOCBL','ACTIONS','ALLACTIONS','DESCOBJECT','CHARACTER','CHANGE','CONST','INC','DEC','MONO','POLY'}

# Explicit additions, not synonyms claimed to exist in the supplied XML.
# Context nodes sharing a label remain distinct. No sibling expansion is used.
ALIASES = {
    'VOZ1': ['электрическое поле','электрополе'],
    'VOZ2': ['магнитное поле'],
    'VOZ4': ['механическое воздействие'],
    'VOZ6': ['тепловой поток','поток тепла'],
    'VOZ8': ['акустические волны','ультразвуковые волны','ультразвуковые колебания','ультразвук','упругие волны'],
    'VOZ9': ['электромагнитное излучение'],
    'VOZ10': ['электрический ток','электроток'],
    'E10': ['пьезоэлектрический материал','пьезоэлектрическая керамика','пьезокерамика','пьезоэлемент'],
    'E11': ['пироэлектрический материал'],
    'E12': ['сегнетоэлектрический материал'],
    'F2': ['жидкость'],
    'VOZ11_FIZVEL_R2_1': ['температура','рабочая температура','температурный диапазон'],
    'VOZ11_FIZVEL_R2_3': ['разность температур','перепад температур'],
    'VOZ11_FIZVEL_R2_16': ['давление','рабочее давление'],
    'VOZ11_FIZVEL_R2_17': ['разность давлений','перепад давления','перепад давлений'],
    'VOZ11_FIZVEL_R1_25': ['динамическая вязкость'],
    'VOZ11_FIZVEL_R1_26': ['кинематическая вязкость'],
    'VOZ11_FIZVEL_R3_1': ['электрический заряд'],
    'VOZ11_FIZVEL_R3_7': ['электрическая емкость'],
    'VOZ11_FIZVEL_R3_8': ['электрическое сопротивление','электросопротивление'],
    'VOZ11_FIZVEL_R3_9': ['электрическая проводимость','электропроводность'],
    'VOZ1_FIZVEL_1': ['напряженность электрического поля'],
    'VOZ2_FIZVEL_2': ['напряженность магнитного поля'],
}

def normalize(text):
    text = unicodedata.normalize('NFKC',str(text or '')).lower().replace('ё','е')
    text = re.sub(r'эл\.(?=\s|п)', 'электрическое ',text)
    text = re.sub(r'магн\.', 'магнитное ',text)
    text = re.sub(r'механич\.', 'механическое ',text)
    text = re.sub(r'электрич\.|электр\.', 'электрическое ',text)
    text = re.sub(r'кинематич\.', 'кинематическая ',text)
    return text

@lru_cache(maxsize=1)
def morphology():return pymorphy3.MorphAnalyzer()

@lru_cache(maxsize=20000)
def lemma(word):
    return morphology().parse(word)[0].normal_form if re.fullmatch('[а-я]+',word) else word

def terms(text):
    # Full lemmas: truncating "электрический" and "электролит" to six
    # letters wrongly merges unrelated concepts.
    return {lemma(w) for w in re.findall(r'[а-яa-z]{3,}', normalize(text)) if lemma(w)[:6] not in STOP}

def family(text):
    """Recognise unambiguous parameter families; qualifiers are not erased."""
    s=normalize(text)
    if 'температур' in s:
        if 'градиент' in s:return 'temperature_gradient'
        if 'скорость' in s and 'измен' in s:return 'temperature_rate'
        return 'temperature'
    if 'давлен' in s:return 'pressure_gradient' if 'градиент' in s else 'pressure'
    if 'вязк' in s:
        if 'кинемат' in s:return 'kinematic_viscosity'
        if 'динамич' in s:return 'dynamic_viscosity'
        return None
    if 'частот' in s:
        return 'angular_frequency' if any(x in s for x in ('кругов','циклич','углов')) else 'frequency'
    if 'длина волн' in s:return 'length'
    if 'напряженност' in s and 'электр' in s:return 'electric_field'
    if 'напряженност' in s and 'магнит' in s:return 'magnetic_field'
    if 'магнитн' in s and 'индукц' in s:return 'magnetic_induction'
    if 'напряжен' in s and 'механич' in s:return 'pressure'
    if 'напряжени' in s and 'напряженнос' not in s and any(x in s for x in ('электр','питани','вольт')):return 'voltage'
    if 'сила' in s and 'ток' in s:return 'current'
    return None

UNITS={
    'temperature_gradient': {'к/м','k/m','°c/м','°с/м','°c/m'},
    'temperature_rate': {'к/с','k/s','°c/с','°с/с','°c/s'},
    'pressure_gradient': {'па/м','pa/m','кпа/м','kpa/m','мпа/м','mpa/m'},
    'temperature': {'к','k','°c','°с','c','с','℃','°f'},
    'pressure': {'па','pa','кпа','kpa','мпа','mpa','гпа','gpa','бар','bar','атм','atm','ммртст','mmhg'},
    'voltage': {'в','v','кв','kv','мв','mv'},
    'electric_field': {'в/м','v/m','кв/м','kv/m','мв/м','mv/m'},
    'magnetic_field': {'а/м','a/m','ка/м','ka/m','э','oe','oersted'},
    'magnetic_induction': {'тл','t','мтл','mt','гс','g'},
    'current': {'а','a','ма','ma','мка','ua','µa','ка','ka'},
    'frequency': {'гц','hz','кгц','khz','мгц','mhz','ггц','ghz','с^-1','s^-1','1/с','1/s'},
    'angular_frequency': {'рад/с','rad/s','с^-1','s^-1','1/с','1/s'},
    'length': {'м','m','мм','mm','см','cm','мкм','µm','um','нм','nm'},
    'dynamic_viscosity': {'па*с','pa*s','мпа*с','mpa*s','п','p','сп','cp'},
    'kinematic_viscosity': {'м^2/с','m^2/s','мм^2/с','mm^2/s','ст','st','сст','cst'},
}
def normalize_unit(unit):
    text=str(unit or '').replace('²','^2').replace('⁻¹','^-1')
    return unicodedata.normalize('NFKC',text).lower().replace('·','*').replace('⋅','*').replace('μ','µ').replace('−','-').replace('**','^').replace(' ','').replace('.','')

class Thesaurus:
    def __init__(self,xml=XML,links=LINKS):
        self.xml=Path(xml);self.links_path=Path(links)
        root=ET.parse(self.xml).getroot();self.nodes={}
        for element in root:
            if element.tag.split('}')[-1]!='Thes':continue
            n={c.tag.split('}')[-1]:(c.text or '').strip() for c in element}
            if not n.get('id') or not n.get('name'):raise ValueError('Тезаурус: отсутствует ID или название')
            if n['id'] in self.nodes:raise ValueError('Тезаурус: повтор ID '+n['id'])
            self.nodes[n['id']]={'id':n['id'],'name':n['name'],'parent':n.get('parent') or None}
        if not self.nodes:raise ValueError('Тезаурус пуст')
        self.children=defaultdict(list);self.allowed=defaultdict(list)
        for i,n in self.nodes.items():
            p=n['parent']
            if p and p not in self.nodes:raise ValueError('Неизвестный родитель '+p)
            if p:self.children[p].append(i)
            self.path(i) # Cycle check, independent of allowed-child graph.
        links_data=json.loads(self.links_path.read_text(encoding='utf-8-sig'))
        for link in links_data:
            a,b=link['nodeID'],link['childID']
            if a not in self.nodes or b not in self.nodes:raise ValueError('Неизвестный узел связи тезауруса')
            self.allowed[a].append({'id':b,'order':link.get('order')})
        if any(i not in self.nodes for i in ALIASES):raise ValueError('Дополнительный вариант ссылается на неизвестный термин')
        self.patterns=defaultdict(list);self.anchors=defaultdict(set)
        patterns=[];freq=Counter()
        for i,n in self.nodes.items():
            names=[('xml_label',re.sub(r'\([^)]*\)',' ',n['name']))]+[('curated_alias',a) for a in ALIASES.get(i,[])]
            for source,name in names:
                ts=terms(name)
                if ts and i not in GENERIC:patterns.append((i,ts,source,name));freq.update(ts)
        for i,ts,source,name in patterns:
            anchor=min(ts,key=lambda t:(freq[t],-len(t),t))
            self.anchors[anchor].add(i);self.patterns[i].append((ts,source,name))
        self.audit={'version':VERSION,'alias_version':ALIAS_VERSION,'nodes':len(self.nodes),
            'parent_edges':sum(bool(n['parent']) for n in self.nodes.values()),
            'allowed_child_edges':len(links_data),'roots':[i for i,n in self.nodes.items() if not n['parent']],
            'xml_sha256':hashlib.sha256(self.xml.read_bytes()).hexdigest(),
            'links_sha256':hashlib.sha256(self.links_path.read_bytes()).hexdigest(),
            'xml_file':str(self.xml),'links_file':str(self.links_path),
            'curated_aliases':sum(map(len,ALIASES.values())),
            'matching':'full_lemmas_and_explicit_aliases; no automatic sibling expansion',
            'warnings':['Единицы исходного тезауруса сохраняются как написаны; они могут содержать ошибки. Проверка размерностей использует отдельные правила.','Связи ThesChild задают допустимые вложенные признаки и не считаются синонимами или связями равенства.']}

    def path(self,node):
        result=[];seen=set()
        while node:
            if node in seen:raise ValueError('Цикл родительских связей '+node)
            seen.add(node);result.append(node);node=self.nodes[node]['parent']
        return list(reversed(result))

    def describe(self,node):
        n=self.nodes[node];path=self.path(node)
        return dict(n,path=[{'id':i,'name':self.nodes[i]['name']} for i in path],
                    children=[self.nodes[i] for i in self.children[node]],
                    allowed_children=[dict(self.nodes[x['id']],order=x['order']) for x in self.allowed[node]])

    @lru_cache(maxsize=12000)
    def _match(self,text):
        ts=terms(text);possible=set()
        for t in ts:possible.update(self.anchors.get(t,()))
        hits=[]
        for i in sorted(possible):
            for pattern,source,alias in self.patterns[i]:
                if pattern<=ts:
                    hits.append({'id':i,'name':self.nodes[i]['name'],'matched_label':alias,
                        'match_source':source,'specificity':len(pattern),'parent':self.nodes[i]['parent'],
                        'path_ids':self.path(i),'quantity_family':family(self.nodes[i]['name'])});break
        return tuple(sorted(hits,key=lambda x:(-x['specificity'],-len(x['path_ids']),x['id'])))

    def match(self,text,limit=None):
        # Copy cached values: callers must not change shared terminology records.
        hits=[dict(h,path_ids=list(h['path_ids']),qualifiers=self.qualifiers(h['id'],text)) for h in self._match(str(text or ''))]
        actions={h['id'] for h in hits if re.fullmatch(r'VOZ\d+',h['id'])}
        for h in hits:
            action=re.match(r'(VOZ\d+)_',h['id'])
            context=action.group(1) if action else None
            h['context_action']=context
            h['context_status']='explicit' if context in actions else 'unspecified' if context and context!='VOZ11' else 'general'
            h['retrieval_eligible']=not ('_VREM' in h['id'] or h['id'] in {'C','CD','CE','CF','D','E','F'})
        return hits if limit is None else hits[:limit]

    @lru_cache(maxsize=6000)
    def allowed_path(self,start,end):
        queue=[(start,[start])];seen={start}
        for node,path in queue:
            if node==end:return path
            for edge in self.allowed[node]:
                if edge['id'] not in seen:
                    seen.add(edge['id']);queue.append((edge['id'],path+[edge['id']]))
        return None

    def qualifiers(self,node,text):
        patterns={'DEC':r'сниж\w*|уменьш\w*|пониж\w*','INC':r'повыш\w*|увелич\w*|возраст\w*','CONST':r'постоян\w*|неизмен\w*'}
        result=[]
        for i,pattern in patterns.items():
            hit=re.search(pattern,normalize(text));path=self.allowed_path(node,i) if hit else None
            if path:result.append({'id':i,'name':self.nodes[i]['name'],'surface':hit.group(),
                'allowed_path':path,'attachment':'cooccurrence_needs_review'})
        return result

    def mechanism(self,value):
        return {role:self.match(value.get(role,''),24) for role in ('input','object','output')}

    def hints(self,text,limit=12):
        return [{'id':h['id'],'name':h['name'],'context_status':h['context_status']} for h in self.match(text) if h['retrieval_eligible']][:limit]

    def compact_mechanism(self,value):
        return {role:[{'id':h['id'],'name':h['name'],
            'qualifiers':[q['id'] for q in h['qualifiers']]} for h in hits[:6]]
            for role,hits in self.mechanism(value).items()}

    def check_unit(self,parameter,unit):
        f=family(parameter)
        if not unit:return {'status':'not_stated','family':f,'unit':unit}
        if f not in UNITS:return {'status':'unresolved_parameter','family':f,'unit':unit}
        norm=normalize_unit(unit)
        if norm in UNITS[f]:return {'status':'compatible','family':f,'unit':unit,'normalized_unit':norm}
        # Unknown symbol is not sufficient to prove incompatibility.
        known={k for k,units in UNITS.items() if norm in units}
        return {'status':'dimension_conflict' if known else 'unknown_unit','family':f,'unit':unit,
                'normalized_unit':norm,'recognized_families':sorted(known),'needs_review':True}

    def fact(self,item):
        unit=self.check_unit(item['parameter'],item.get('unit'))
        matches=self.match(item['parameter'],24)
        warnings=[]
        # Preserve the source error instead of silently propagating Pa*s as kinematic viscosity.
        if any(h['id']=='VOZ11_FIZVEL_R1_26' for h in matches):
            warnings.append('В исходном названии кинематической вязкости указаны Па*с; это требует исправления источника, исходная запись сохранена.')
        if unit.get('needs_review'):warnings.append('Нужна проверка единицы и физической величины: '+unit['status'])
        return {'parameter_terms':matches,'subject_terms':self.match(item['subject'],16),
                'unit_check':unit,'warnings':warnings,'version':VERSION,'alias_version':ALIAS_VERSION}

@lru_cache(maxsize=1)
def get_thesaurus():return Thesaurus()
