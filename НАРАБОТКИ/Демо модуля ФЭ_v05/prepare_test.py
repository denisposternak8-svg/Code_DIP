"""Explicitly invoked future comparison. Importing this file never calls a model."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASELINE = ROOT/'НАРАБОТКИ/Контрольный тест ФЭ/Bonsai_25_v04'

def run(count):
    import server
    output = ROOT/'НАРАБОТКИ/Контрольный тест ФЭ'/time.strftime('Механизмы_и_условия_%Y%m%d_%H%M%S')
    output.mkdir(exist_ok=False)
    source_manifest = json.loads((BASELINE/'manifest.json').read_text(encoding='utf8'))[:count]
    provenance = {'pipeline':'mechanism-application-thesaurus-v02', 'patents':count,
                  'selected_from':'первые документы разработки предыдущего прогона',
                  'thesaurus':server.THESAURUS.audit, 'source_code':{file.name:hashlib.sha256(file.read_bytes()).hexdigest()
                                 for file in HERE.glob('*.py')}}
    server.write_json(output/'config.json', provenance)
    results = []
    for item in source_manifest:
        patent_id = item['patent_id']
        raw = server.record(patent_id)
        source_hash = hashlib.sha256(Path(item['source_record']).read_bytes()).hexdigest()
        if source_hash != item['source_sha256']:
            raise ValueError('Исходный патент изменён '+patent_id)
        previous_path = BASELINE/'Результаты'/f"{item['number']:03d}_{patent_id}.json"
        previous = json.loads(previous_path.read_text(encoding='utf8'))
        # Preserve original windows for a paired comparison. Additional facts are searched in other sections.
        for window in item['windows']:
            if raw[window['field']][window['start']:window['end']] != window['text']:
                raise ValueError('Изменён фрагмент патента')
            job = server.uuid.uuid4().hex
            server.JOBS[job] = {'status':'queued'}
            started = time.perf_counter()
            server.analysis_job(job, patent_id, window['field'], window['start'], window['end'])
            result = server.JOBS[job]
            result['total_seconds'] = round(time.perf_counter()-started, 3)
            result['baseline'] = next((w for w in previous['windows'] if w['field']==window['field']), None)
            server.write_json(output/(job+'.json'), result)
            results.append(result)
            lines=['# Сравнение механизмов и условий', '',
                   'Прежний конвейер и новый этап фактов проверяются на одинаковых выбранных фрагментах. Дополнительные окна нового этапа перечислены в протоколе. Экспертные метрики требуют разметки.', '']
            for entry in results:
                new=entry.get('result', {})
                facts=new.get('application_facts', {})
                lines.extend([new.get('patent_id', '')+' '+new.get('field', ''),
                    'Статус '+entry['status'], 'Полное время '+str(entry['total_seconds'])+' с',
                    'Новый механизм '+json.dumps(new.get('extraction'),ensure_ascii=False),
                    'Прежний механизм '+json.dumps((entry.get('baseline') or {}).get('extraction'),ensure_ascii=False),
                    'Фактов '+str(len(facts.get('facts',[]))),
                    'Ошибок извлечения фактов '+str(sum('error' in a for a in facts.get('attempts',[]))),
                    'Полные факты и координаты сохранены в JSON.', ''])
            server.write_json(output/'progress.json',{'completed_fragments':len(results),
                                                     'total_patents':count,'status':'running'})
            server.write_json(output/'results.json',results)
            server.write_json(output/'report_data.json',{'lines':lines})
            (output/'Отчёт.md').write_text('\n\n'.join(lines),encoding='utf8')
    server.write_json(output/'progress.json',{'completed_fragments':len(results),
                                             'total_patents':count,'status':'completed'})

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description='Подготовленное сравнение. Модель вызывается только с --run.')
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--patents',type=int,choices=[1,5,25],default=5)
    args=parser.parse_args()
    if not args.run:
        parser.print_help()
        sys.exit(0)
    run(args.patents)
