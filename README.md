# Diplom — практическая реализуемость физических эффектов

Рабочий репозиторий диплома. Каждая ветка содержит самостоятельный набор материалов.

| Ветка | Содержимое |
|---|---|
| [architecture-stable](https://github.com/denisposternak8-svg/Diplom/tree/architecture-stable) | Проверенная v22, 69 патентов, Qwen: 80/94 совпадений. |
| [architecture-experiments](https://github.com/denisposternak8-svg/Diplom/tree/architecture-experiments) | Полный Windows-комплект v23, v23.1, v23.2 без E5, 50 описаний, 69 патентов, обучение Bonsai. |
| [training](https://github.com/denisposternak8-svg/Diplom/tree/training) | Выборки 1050/98/50, тесты описаний и код обучения. |
| [module](https://github.com/denisposternak8-svg/Diplom/tree/module) | Прототип программного модуля v05 и необходимые данные. |
| [documents](https://github.com/denisposternak8-svg/Diplom/tree/documents) | Текст диплома, критерии, отчёты, планы, презентации. |
| [supervisor-materials](https://github.com/denisposternak8-svg/Diplom/tree/supervisor-materials) | Исходные материалы руководителя, примеры, исходные базы, реестр разметки. |
| [test-results](https://github.com/denisposternak8-svg/Diplom/tree/test-results) | Сохранённые результаты экспериментов и разборы. |

## Как скачать одну ветку

Откройте нужную ветку и выберите Code → Download ZIP. Для Git:

    git clone --single-branch --branch architecture-experiments https://github.com/denisposternak8-svg/Diplom.git

Для загрузки только актуального снимка добавить --depth 1. Ветки разделены по назначению, общую историю сохраняем. Веса ИИ, локальные окружения и установленное ПО не включены. Архив более ранних материалов: [Diplom_Archiv](https://github.com/denisposternak8-svg/Diplom_Archiv).

## Состояние
v22 — ранее проверенная система. v23/v23.1/v23.2 — экспериментальные режимы без E5, реальные прогоны пока не получены. Основной модуль оценки ещё предстоит синхронизировать с новой архитектурой и согласованием критериев. Для обучения Bonsai 27B стандартный QLoRA на 12 ГБ VRAM не помещается, требуется проверенная конфигурация с большим ресурсом.
