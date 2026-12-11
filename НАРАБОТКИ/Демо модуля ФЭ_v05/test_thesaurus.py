"""Terminology regressions. No model requests, patent runs or training."""
import json
from pathlib import Path
import unittest
from thesaurus import get_thesaurus, family

ROOT=Path(__file__).resolve().parents[2]

class TerminologyChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.t=get_thesaurus()

    def ids(self,text):return {h['id'] for h in self.t.match(text)}

    def test_complete_source_graph(self):
        self.assertEqual(len(self.t.nodes),549)
        self.assertEqual(self.t.audit['parent_edges'],548)
        self.assertEqual(self.t.audit['allowed_child_edges'],1056)
        self.assertEqual(self.t.audit['roots'],['ROOT'])

    def test_morphology_and_electrical_false_friends(self):
        ids=self.ids('электрическим током')
        self.assertIn('VOZ10',ids)
        self.assertNotIn('E3',ids) # electrolytes must not match "электр..." prefix
        self.assertNotIn('VOZ1',ids) # current does not imply electric-field mention
        self.assertNotIn('VOZ11_FIZVEL_R3_8',ids)

    def test_different_contexts_are_preserved(self):
        ids=self.ids('давления')
        self.assertIn('VOZ11_FIZVEL_R2_16',ids)
        self.assertIn('VOZ5_FIZVEL_5',ids)

    def test_children_are_not_invented_from_parent(self):
        ids=self.ids('жидкость')
        self.assertIn('F2',ids)
        self.assertNotIn('F10',ids) # no inference of quantum liquid

    def test_changes_use_allowed_graph(self):
        h=next(h for h in self.t.match('снижение динамической вязкости') if h['id']=='VOZ11_FIZVEL_R1_25')
        self.assertEqual(h['qualifiers'][0]['id'],'DEC')
        self.assertEqual(h['qualifiers'][0]['allowed_path'][-1],'DEC')
        self.assertEqual(h['qualifiers'][0]['attachment'],'cooccurrence_needs_review')

    def test_gradients_are_not_absolute_temperature(self):
        self.assertEqual(family('градиент температуры'),'temperature_gradient')
        self.assertEqual(self.t.check_unit('градиент температуры','К/м')['status'],'compatible')
        self.assertEqual(self.t.check_unit('температура','МПа')['status'],'dimension_conflict')

    def test_viscosity_source_typo_is_not_copied_as_a_rule(self):
        f=self.t.fact({'subject':'масло','parameter':'кинематическая вязкость','unit':'Па*с'})
        self.assertEqual(f['unit_check']['status'],'dimension_conflict')
        self.assertTrue(f['warnings'])
        self.assertEqual(self.t.check_unit('кинематическая вязкость','мм²/с')['status'],'compatible')

    def test_unknown_is_not_a_contradiction(self):
        self.assertEqual(self.t.check_unit('вязкость','Па*с')['status'],'unresolved_parameter')
        self.assertEqual(self.t.check_unit('температура','неизвестно')['status'],'unknown_unit')
        self.assertIsNone(family('напряжение')) # electric vs mechanical cannot be guessed

    def test_prompt_hints_have_a_bound(self):
        self.assertLessEqual(len(self.t.hints('температура давление электрический ток магнитное поле жидкость',3)),3)

    def test_role_order_is_preserved_in_search(self):
        import retrieval
        cards=json.loads((ROOT/'НАРАБОТКИ/Локальный ИИ/Тест Bonsai 2/cards.json').read_text(encoding='utf-8'))
        selected=[c for c in cards if c['IDFE'] in ('26','244')]
        value={'input':'электрическое поле','object':'пьезокерамика','output':'механическая деформация','evidence':'','effect_name':None}
        ids=[c['IDFE'] for c in retrieval.shortlist(value,selected)]
        self.assertEqual(ids[0],'244')

    def test_sourced_fact_keeps_role_and_exact_quote(self):
        import facts
        text='Температура изготовления образца составляет 80 °C.'
        value={'facts':[{'category':'operating_condition','subject':'образец','parameter':'температура',
            'value_text':'80','unit':'°C','role':'manufacture','context':'application',
            'relation':'uncertain','sentence_ids':[1]}]}
        row=facts.materialize(value,{'text':text,'field':'description','start':30})[0]
        self.assertEqual(row['role'],'manufacture')
        self.assertEqual(row['evidence'][0]['text'],text)
        self.assertEqual(row['evidence'][0]['start'],30)
        self.assertEqual(row['terminology']['unit_check']['status'],'compatible')
        self.assertEqual(row['status'],'needs_review')

    def test_units_are_checked_without_rewriting_source(self):
        import facts
        text='Температура объекта составляет 80 МПа.'
        value={'facts':[{'category':'operating_condition','subject':'объект','parameter':'температура',
            'value_text':'80','unit':'МПа','role':'unspecified','context':'application',
            'relation':'uncertain','sentence_ids':[1]}]}
        row=facts.materialize(value,{'text':text,'field':'description','start':0})[0]
        self.assertEqual(row['unit'],'МПа')
        self.assertEqual(row['terminology']['unit_check']['status'],'dimension_conflict')
        self.assertTrue(row['terminology']['warnings'])

if __name__=='__main__':unittest.main()
