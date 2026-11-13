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

## Сабмит на платформу

Автоматическую проверку проходит не сервис, а `solution.py`: он читает `DATA_DIR/questions.csv` и базу знаний
(`kb.zip` / `knowledge-base.zip`) и пишет `./submission.csv`. Ядро — пакет `legal_rag/`:

`kb.zip -> структурная нарезка -> BM25 + FAISS (bge-m3) -> RRF -> [реранкер] -> контекст -> LLM -> submission.csv`

- **Нарезка** по разделам договоров, статьям и пунктам законов; мелкие пункты склеиваются до ~1200 символов.
- **Поиск**: 50 лучших фрагментов после RRF -> реранкер (оценивает куски до 600 символов, фрагмент получает оценку
  лучшего куска) -> 12 фрагментов, не больше 4 от одного документа. Реранкер недоступен — порядок RRF.
- **Контекст**: найденные фрагменты, короткие документы (до 6 000 символов) целиком; к найденному документу компании —
  связанные целиком (доп. соглашения к договору, другие редакции регламента); перечень всех документов базы.
  Документы компании, не найденные поиском, в контекст не идут (раньше шли все — `RAG_CORPORATE_FULL=1`).
- **Надёжность**: ограниченные повторы на 429/5xx; если генерация не удалась — вторая попытка с коротким контекстом
  и запасом токенов, затем честный отказ «надёжно ответить не удалось» с цитатой ближайшего фрагмента
  (или без неё, если фрагмент слабо похож на вопрос); бюджет 17 минут, `submission.csv` пишется сразу и обновляется по ходу,
  в конце `solution.py` проверяет формат по регламенту.

Сборка и проверка (подробный порядок — в `AGENTS.md`, раздел 4):

```bash
python scripts/build_submission.py                     # dist/submission-<commit>.zip, только из коммита
scripts/run_submission_docker.sh dist/submission-<commit>.zip path/to/data   # прогон как на платформе
```

Локально вместо прокси платформы подойдёт любой OpenAI-совместимый сервер, например LM Studio:

```bash
LLM_BASE_URL=http://127.0.0.1:1234/v1 LLM_MODEL=qwen/qwen3.8-27b \
EMB_MODEL=text-embedding-nomic-embed-text-v1.5 MAX_TOKENS=4096 MAX_WORKERS=1 RAG_REQUEST_TIMEOUT=600 \
python solution.py --data-dir path/to/data --sample 4 --output /tmp/submission.csv   # 4 случайных вопроса
```

Ручки для абляций (переменные окружения, платформенные `TOP_K` и `CHUNKER` не используются):

| Переменная | Назначение | По умолчанию |
| --- | --- | --- |
| `RAG_TOP_K` | сколько фрагментов брать после RRF (без реранкера) | `12` |
| `RAG_MAX_CHUNKS_PER_DOC` | не больше стольких фрагментов от одного документа среди отобранных (с реранкером и без); `0` — без лимита | `4` |
| `RAG_USE_EMBEDDINGS` | плотный поиск через `EMB_MODEL`; `0` — только BM25 | `1` |
| `RAG_CONTEXT_MODE` | `docs` — короткие документы целиком; `chunks` — только фрагменты | `docs` |
| `RAG_FULL_DOC_MAX_CHARS` | порог «короткого» документа для режима `docs` | `6000` |
| `RAG_CONTEXT_MAX_CHARS` | бюджет контекста в символах (при `RAG_CORPORATE_FULL=1` — только для норм) | `24000` |
| `RAG_CORPORATE_FULL` | все документы компании целиком в каждом запросе, даже не найденные поиском; нормы — найденными фрагментами | `0` |
| `RAG_CORPORATE_MAX_CHARS` | отдельный бюджет для документов компании; не влезший документ идёт обычным путём или пропускается | `40000` |
| `RAG_META_HEADERS` | в заголовке блока контекста — подпись из метаданных (вид, №, дата, стороны, статус редакции) вместо имени файла | `1` |
| `RAG_RELATED_DOCS` | к найденному документу компании сразу после него — связанные целиком (не длиннее `RAG_FULL_DOC_MAX_CHARS`): доп. соглашения к договору, договор к доп. соглашению, другие редакции | `1` |
| `RAG_CATALOG` | перечень всех документов базы (подписи из метаданных) в каждом запросе + правило: нет в перечне — нет в базе | `1` |
| `RAG_FALLBACK_CONTEXT_CHARS` | контекст второй попытки, если первая генерация не удалась | `5000` |
| `RAG_RERANK`, `RAG_RERANK_POOL`, `RAG_RERANK_TOP_N` | реранкер `RERANKER_MODEL`: `POOL` лучших фрагментов после RRF -> реранкер -> `TOP_N` в контекст (вместо `RAG_TOP_K`); на старте проба идентификатора, после 3 сбоев подряд — порядок RRF | `1`, `50`, `12` |
| `RAG_RERANK_PIECE_CHARS` | реранкер оценивает куски фрагмента до стольких символов (по предложениям, с шапкой документа и раздела); оценка фрагмента — лучший кусок, в контекст идёт фрагмент целиком; `0` — фрагменты целиком | `600` |
| `RAG_RERANK_TIMEOUT`, `RAG_RERANKER_FALLBACKS` | тайм-аут вызова реранкера; запасные идентификаторы, если прокси не принял `RERANKER_MODEL` | `30`, `qwen/qwen3-reranker-8b,Qwen/Qwen3-Reranker-8B` |
| `RAG_MIN_MAX_TOKENS` | нижний порог `max_tokens` поверх `MAX_TOKENS` платформы (рассуждение модели тратит тот же лимит); `0` — как у платформы | `4096` |
| `RAG_DECOMPOSE` | декомпозиция: планировщик делит вопрос на подвопросы; один — прежний путь, несколько — свой поиск и ответ на каждый (зависимые — по цепочке), затем сборка из ответов без новых фактов; любой сбой — прежний путь | `0` |
| `RAG_DECOMPOSE_MAX_PARTS`, `RAG_DECOMPOSE_TOP_N`, `RAG_DECOMPOSE_CONTEXT_CHARS` | не больше частей (иначе прежний путь); фрагментов и символов контекста на подвопрос | `4`, `12`, `24000` |
| `RAG_DECOMPOSE_CHECK` | ссылки подответа (№ документа, статья, пункт) ищутся в его контексте без модели; не нашлись — один повтор с замечанием, снова нет — сборщик получает отметку «не подтверждено» | `1` |
| `RAG_PLANNER_MAX_TOKENS`, `RAG_PLANNER_REASONING_EFFORT` | лимит токенов и `reasoning_effort` планировщика (`default` — не отправлять) | `8192`, `low` |
| `RAG_DECOMPOSE_RESERVE_SEC` | не начинать декомпозицию, если до дедлайна прогона меньше стольких секунд | `300` |
| `RAG_REASONING_EFFORT` | `reasoning_effort` для модели (`low`, `medium`, ...); при 400 от прокси отключается | пусто, не отправляется |
| `RAG_TIME_BUDGET_SEC` | после этого времени новые вопросы получают заглушку | `1020` |
| `RAG_REQUEST_TIMEOUT`, `RAG_MAX_RETRIES` | тайм-аут и число повторов одного запроса | `120`, `4` |

Перед сабмитом версию стоит прогнать локальным бенчмарком: `python -m bench run --label <имя> --demo-dir <материалы>`
(ответы через `solution.py`, LLM-судья по алгоритму регламента, сравнение версий) — см. [`bench/README.md`](bench/README.md).

## Тесты

```bash
pip install -r requirements-dev.txt   # requirements.txt организаторов + pytest
pytest -q
```

`requirements.txt` — разрешённый набор организаторов, его не меняем; инструменты разработки — в `requirements-dev.txt`.
Офлайн-тесты используют deterministic hash embeddings и не заявляют успешность интеграции с реальной LLM. Команда проверки: `pytest -q`.

## Известные ограничения

Сканированные PDF явно помечаются как требующие OCR, но OCR в MVP не включен. MVP-аутентификация через один API key не является production IAM; document ACL сейчас ограничен workspace owner. Семантическая поддержка claims требует отдельного entailment-модуля и не заменяет юридическую экспертизу. Для production также нужны миграции БД, encrypted storage, аудит доступа и измерение Recall@K/citation validity/latency на обезличенном корпусе.