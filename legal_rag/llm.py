"""Клиент OpenAI-совместимого прокси: chat, embeddings, rerank.

Ограниченное число повторов с экспоненциальной паузой на 429 / 5xx / сетевых ошибках,
с учётом общего дедлайна прогона. Ключи не логируются.
"""

from __future__ import annotations

import random
import re
import sys
import time

import httpx
import numpy as np

RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
THINK_RE = re.compile(r"<think>.*?</think>", re.S)


class LLMError(RuntimeError):
    def __init__(self, message: str, status: int | None = None, truncated: bool = False) -> None:
        super().__init__(message)
        self.status = status
        self.truncated = truncated  # модель упёрлась в max_tokens (например, ушла в рассуждения)


class LLMClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout: float = 60.0,
        max_retries: int = 3,
        deadline: float | None = None,
        embed_key: str | None = None,
        rerank_key: str | None = None,
    ) -> None:
        if not base_url:
            raise LLMError("Не задан LLM_BASE_URL (или OPENAI_BASE_URL)")
        self.base_url = base_url.rstrip("/")
        self.keys = {"chat": api_key, "embed": embed_key or api_key, "rerank": rerank_key or api_key}
        self.max_retries = max_retries
        self.deadline = deadline  # time.monotonic(), после которого новые попытки не делаем
        self.http = httpx.Client(timeout=timeout)
        # Доп. параметры генерации (например, reasoning_effort). Если прокси их не понимает
        # и отвечает 400, отключаем их для всех следующих запросов.
        self.chat_extra: dict = {}
        self.chat_extra_rejected = False

    def close(self) -> None:
        self.http.close()

    def _post(
        self, path: str, kind: str, payload: dict, timeout: float | None = None, max_retries: int | None = None
    ) -> dict:
        """timeout / max_retries — свои пределы для вспомогательных вызовов (планировщик, реранкер),
        чтобы сбой необязательного шага не съедал бюджет времени прогона."""
        headers = {"Authorization": f"Bearer {self.keys[kind]}"} if self.keys[kind] else {}
        retries = self.max_retries if max_retries is None else max_retries
        options = {} if timeout is None else {"timeout": timeout}
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            if self.deadline is not None and time.monotonic() > self.deadline:
                raise LLMError(f"{path}: истёк бюджет времени") from last_error
            try:
                response = self.http.post(self.base_url + path, json=payload, headers=headers, **options)
                if response.status_code in RETRY_STATUS:
                    raise httpx.HTTPStatusError(f"HTTP {response.status_code}", request=response.request, response=response)
                response.raise_for_status()
                return response.json()
            except (httpx.TransportError, httpx.HTTPStatusError, ValueError) as exc:
                last_error = exc
                status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
                if status is not None and status not in RETRY_STATUS:
                    body = exc.response.text[:300].replace("\n", " ")
                    raise LLMError(f"{path}: HTTP {status}: {body}", status=status) from exc
                if attempt == retries:
                    break
                # 429 от общего прокси на хакатоне — ждём дольше, но не дольше дедлайна
                base = 4.0 if status == 429 else 1.0
                delay = min(20.0, base * 2**attempt) + random.uniform(0, 1.0)
                if self.deadline is not None:
                    delay = min(delay, max(0.0, self.deadline - time.monotonic()))
                retry_after = exc.response.headers.get("retry-after") if status else None
                if retry_after and retry_after.replace(".", "", 1).isdigit():
                    delay = min(30.0, float(retry_after))
                print(f"{path}: попытка {attempt + 1} не удалась ({type(exc).__name__} {status or ''}), пауза {delay:.1f} c", file=sys.stderr)
                time.sleep(delay)
        raise LLMError(f"{path}: исчерпаны повторы") from last_error

    def chat(
        self,
        messages: list[dict],
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        *,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra: dict | None = None,
    ) -> str:
        """extra — параметры только этого вызова (например, reasoning_effort=low для планировщика);
        они перекрывают общие chat_extra и так же отключаются, если прокси их не принимает."""
        payload = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        extras = {**self.chat_extra, **(extra or {})}
        post = lambda body: self._post("/chat/completions", "chat", body, timeout, max_retries)  # noqa: E731
        if extras and not self.chat_extra_rejected:
            try:
                result = post({**payload, **extras})
            except LLMError as exc:
                if exc.status not in (400, 422):
                    raise
                self.chat_extra_rejected = True
                print(f"Прокси не принял {sorted(extras)} ({exc}); дальше без них", file=sys.stderr)
                result = post(payload)
        else:
            result = post(payload)
        try:
            choice = result["choices"][0]
            content = choice["message"].get("content") or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("chat: неожиданный формат ответа") from exc
        truncated = choice.get("finish_reason") == "length"
        content = THINK_RE.sub("", content)
        if "<think>" in content:  # рассуждение не закрыто — ответа нет
            content = ""
        content = content.strip()
        if not content:
            raise LLMError(f"chat: пустой ответ (finish_reason={choice.get('finish_reason')})", truncated=truncated)
        return content

    def embed(self, texts: list[str], model: str) -> np.ndarray:
        result = self._post("/embeddings", "embed", {"model": model, "input": texts, "encoding_format": "float"})
        data = result.get("data") or []
        if len(data) != len(texts):
            raise LLMError(f"embeddings: получено {len(data)} векторов из {len(texts)}")
        ordered = sorted(enumerate(data), key=lambda p: int(p[1].get("index", p[0])))
        return np.asarray([item["embedding"] for _, item in ordered], dtype="float32")

    def rerank(
        self,
        query: str,
        documents: list[str],
        model: str,
        top_n: int,
        *,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> list[tuple[int, float]]:
        payload = {"model": model, "query": query, "documents": documents, "top_n": min(top_n, len(documents))}
        result = self._post("/rerank", "rerank", payload, timeout, max_retries)
        items = result.get("results", result.get("data", []))
        ranked = [(int(i["index"]), float(i.get("relevance_score", i.get("score", 0.0)))) for i in items]
        return [(i, s) for i, s in ranked if 0 <= i < len(documents)]
