# Legal Assistant RAG

Модульный MVP evidence-grounded ассистента для банковских юристов. Система принимает PDF, DOCX, TXT и HTML, сохраняет метаданные и legal chunks в SQLite, объединяет BM25 и FAISS-поиск через RRF и формирует ответы только по доступным фрагментам. При недостаточных или противоречивых доказательствах API возвращает `INSUFFICIENT_EVIDENCE` или `PARTIAL`.

## Архитектура

`Upload -> Parser -> Legal chunking -> SQLite -> BM25 + FAISS -> RRF -> Evidence gate -> LLM -> Citation verification -> Response`

Внешняя LLM отключена по умолчанию: без настроенных переменных `LLM_*` сервис работает в офлайн-режиме и не отправляет документы наружу. Индексы и база находятся в `/app/data` и сохраняются в Docker volume.

## Запуск через Docker

```bash
cp .env.example .env
docker compose up --build
```

Единственный компонент слушает порт `8000`. Swagger: `http://127.0.0.1:8000/docs`. Остановка: `docker compose down`; данные сохраняются в volume `legal-assistant-data`.

Локальный запуск без Docker: `python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/uvicorn app.main:app --reload`.

## Переменные окружения

| Переменная | Назначение | Значение по умолчанию |
| --- | --- | --- |
| `API_KEY` | MVP-аутентификация через `X-API-Key` | пусто, auth отключена |
| `DATA_DIR` | SQLite и данные индексов | `./data` |
| `INDEX_DIR` | каталог индексов | `${DATA_DIR}/indexes` |
| `MAX_UPLOAD_BYTES` | лимит загрузки | `20971520` |
| `LLM_BASE_URL` | base URL OpenAI-compatible Chat Completions | пусто |
| `LLM_MODEL` | имя модели внешнего сервиса | пусто |
| `LLM_API_KEY` | ключ внешнего LLM-провайдера | пусто |
| `LLM_TIMEOUT` | timeout запроса к LLM | `30` |
| `LLM_TEMPERATURE` | temperature запроса к LLM | `0` |

В `.env` нужно заменить `API_KEY=change-me` на локальный секрет. Для подключения внешней LLM укажите `LLM_BASE_URL`, затем `LLM_MODEL`, затем `LLM_API_KEY`; рабочие ключи не добавляются в репозиторий. Передача банковских документов внешнему провайдеру допустима только при явном разрешении организации.

`API_KEY` включает простую MVP-аутентификацию через `X-API-Key`; это не замена production IAM. По умолчанию LLM не вызывается внешне. Для OpenAI-compatible chat completions задайте `LLM_BASE_URL`, `LLM_MODEL` и `LLM_API_KEY`. Передача банковских документов внешнему провайдеру допустима только при явном разрешении организации.

## API

```bash
curl -H 'X-API-Key: change-me' -F file=@regulation.txt \
	-F version=2026-01 -F jurisdiction=RU http://127.0.0.1:8000/documents
curl -H 'X-API-Key: change-me' -H 'Content-Type: application/json' \
	-d '{"query":"Какие документы вправе запросить банк?"}' http://127.0.0.1:8000/search
curl -H 'X-API-Key: change-me' -H 'Content-Type: application/json' \
	-d '{"question":"Какие документы вправе запросить банк?"}' http://127.0.0.1:8000/ask
```

## Проверка основного сценария

После `docker compose up --build` выполните по порядку:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/ready
curl -H 'X-API-Key: change-me' -F file=@regulation.txt \
	-F version=2026-01 -F jurisdiction=RU http://127.0.0.1:8000/documents
curl -H 'X-API-Key: change-me' -H 'Content-Type: application/json' \
	-d '{"query":"Какие документы вправе запросить банк?"}' http://127.0.0.1:8000/search
curl -H 'X-API-Key: change-me' -H 'Content-Type: application/json' \
	-d '{"question":"Какие документы вправе запросить банк?"}' http://127.0.0.1:8000/ask
```

Ожидаемый результат: загрузка возвращает `201`, поиск содержит `chunk_id` и `document_id`, а `/ask` возвращает `status`, `citations`, `missing_information`, `limitations` и `request_id`. Для неподтвержденного вопроса ожидается отказ, а не внешний юридический ответ.

Поддерживаются PDF, DOCX, TXT и HTML. Для сканированных PDF без текстового слоя загрузка не падает: документ помечается как требующий OCR, но usable chunks не создаются. Дубликаты определяются SHA-256. SQLite хранит метаданные и chunks, индекс пересобирается при изменениях и восстанавливается при старте.

## Тесты

```bash
pytest -q
```

Офлайн-тесты используют deterministic hash embeddings и не заявляют успешность интеграции с реальной LLM. Команда проверки: `pytest -q`.

## Известные ограничения

Сканированные PDF явно помечаются как требующие OCR, но OCR в MVP не включен. MVP-аутентификация через один API key не является production IAM; document ACL сейчас ограничен workspace owner. Семантическая поддержка claims требует отдельного entailment-модуля и не заменяет юридическую экспертизу. Для production также нужны миграции БД, encrypted storage, аудит доступа и измерение Recall@K/citation validity/latency на обезличенном корпусе.