#!/usr/bin/env bash
# Прогон собранного ZIP-сабмита в условиях, близких к платформе:
# Python 3.11, только содержимое архива, зависимости из его requirements.txt,
# 8 CPU / 16 ГБ, DATA_DIR смонтирован только на чтение, без pip install из кода.
#
#   scripts/run_submission_docker.sh dist/submission-<commit>.zip path/to/data [аргументы solution.py]
#
# LLM-прокси задаётся переменными LLM_BASE_URL / LLM_API_KEY / LLM_MODEL / EMB_MODEL
# (localhost хоста внутри контейнера — host.docker.internal). Результат: ./submission.csv.
set -euo pipefail

ZIP=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
DATA=$(cd "$2" && pwd)
shift 2
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
unzip -q "$ZIP" -d "$WORK"

IMAGE="legal-rag-submission-env:$(shasum "$WORK/requirements.txt" | cut -c1-12)"
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  printf 'FROM python:3.11-slim\nCOPY requirements.txt /tmp/\nRUN pip install --no-cache-dir -r /tmp/requirements.txt\n' \
    | docker build -q -t "$IMAGE" -f - "$WORK" >/dev/null
fi

LLM_BASE_URL=${LLM_BASE_URL:-}
LLM_BASE_URL=${LLM_BASE_URL/127.0.0.1/host.docker.internal}
LLM_BASE_URL=${LLM_BASE_URL/localhost/host.docker.internal}

docker run --rm --cpus 8 --memory 16g \
  -v "$WORK:/app:ro" -v "$DATA:/data:ro" -v "$PWD:/out" -w /out \
  -e DATA_DIR=/data -e LLM_BASE_URL="$LLM_BASE_URL" -e LLM_API_KEY="${LLM_API_KEY:-}" \
  -e LLM_MODEL="${LLM_MODEL:-}" -e EMB_MODEL="${EMB_MODEL:-}" \
  -e MAX_TOKENS -e MAX_WORKERS -e TEMPERATURE -e RAG_REQUEST_TIMEOUT -e RAG_TIME_BUDGET_SEC \
  "$IMAGE" python /app/solution.py "$@"
