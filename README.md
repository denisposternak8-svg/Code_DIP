# Code_DIP — RAG v20 / v20.1

Программный код экспериментов по извлечению физических эффектов из патентных документов с Bonsai 2 27B.

- app/main.py — локальный HTTP-сервер, запуск модели, сохранение JSON и просмотр результатов.
- app/pipeline.py — промт и JSON Schema.
- app/unified.py — поиск карточек единого справочника, сопоставление и проверка.
- app/validation.py — лингвистическая проверка.
- app/index.html — локальный отчёт с таймером.
- app/launcher.cs — исходник Windows-лаунчера.

Для запуска необходимы локальные данные и переносимый комплект, передаваемый отдельно:
data/catalog.json, data/v20.json, data/v20.1.json, runtime/e5, runtime/cuda, runtime/python, models/Bonsai-2-27B.gguf. Файлы весов, библиотеки, патентные данные и разметка не входят в репозиторий.

Запуск из корня полного комплекта:
- runtime/python/python.exe -B -s app/main.py v20
- runtime/python/python.exe -B -s app/main.py v20.1
- runtime/python/python.exe -B -s app/main.py view

Движок: PrismML llama.cpp Windows CUDA 12.4, release prism-b12335-2a9effa. Для GPU требуется совместимый драйвер NVIDIA. Итоги хранятся в results/<test>/, отчёт открывается на http://127.0.0.1:8770.
