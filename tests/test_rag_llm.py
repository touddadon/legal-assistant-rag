import json
import time

import httpx
import pytest

import legal_rag.llm as llm_module
from legal_rag.config import Settings
from legal_rag.llm import LLMClient, LLMError


def make_client(handler, **kwargs) -> LLMClient:
    client = LLMClient("http://proxy/v1", "secret", **kwargs)
    client.http = httpx.Client(transport=httpx.MockTransport(handler))
    return client


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm_module.time, "sleep", lambda _: None)


def test_chat_strips_think_and_sends_auth():
    def handler(request):
        assert request.headers["authorization"] == "Bearer secret"
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(200, json={"choices": [{"message": {"content": "<think>хм</think> Ответ."}}]})

    assert make_client(handler).chat([{"role": "user", "content": "?"}], "m") == "Ответ."


def test_retries_on_429_then_succeeds():
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) < 3:
            return httpx.Response(429)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    assert make_client(handler, max_retries=3).chat([], "m") == "ok"
    assert len(calls) == 3


def test_retries_are_bounded():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(503)

    with pytest.raises(LLMError):
        make_client(handler, max_retries=2).chat([], "m")
    assert len(calls) == 3


def test_client_error_is_not_retried():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(401)

    with pytest.raises(LLMError):
        make_client(handler, max_retries=3).chat([], "m")
    assert len(calls) == 1


def test_deadline_stops_requests():
    client = make_client(lambda r: httpx.Response(200, json={}), deadline=time.monotonic() - 1)
    with pytest.raises(LLMError):
        client.chat([], "m")


def test_embed_orders_by_index():
    def handler(request):
        return httpx.Response(200, json={"data": [{"index": 1, "embedding": [0, 1]}, {"index": 0, "embedding": [1, 0]}]})

    vectors = make_client(handler).embed(["a", "b"], "emb")
    assert vectors.tolist() == [[1, 0], [0, 1]]


def test_rerank_parses_results():
    def handler(request):
        return httpx.Response(200, json={"results": [{"index": 2, "relevance_score": 0.9}, {"index": 7, "relevance_score": 0.1}]})

    assert make_client(handler).rerank("q", ["a", "b", "c"], "r", 2) == [(2, 0.9)]


def test_settings_env_aliases(monkeypatch):
    for name in ("LLM_MODEL", "LLM_BASE_URL", "BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GEN_MODEL", "deepseek")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://x/v1/")
    monkeypatch.setenv("MAX_WORKERS", "MAX_WORKERS")
    settings = Settings()
    assert settings.model == "deepseek"
    assert settings.base_url == "http://x/v1"
    assert settings.max_workers == 4
    assert "secret" not in settings.summary()


def test_max_tokens_floor_over_platform_value(monkeypatch):
    monkeypatch.delenv("RAG_MIN_MAX_TOKENS", raising=False)
    monkeypatch.setenv("MAX_TOKENS", "1024")
    assert Settings().max_tokens == 4096
    monkeypatch.setenv("MAX_TOKENS", "6000")
    assert Settings().max_tokens == 6000  # большее значение платформы не урезаем
    monkeypatch.setenv("MAX_TOKENS", "1024")
    monkeypatch.setenv("RAG_MIN_MAX_TOKENS", "0")
    assert Settings().max_tokens == 1024


def test_client_error_message_has_body_and_status():
    client = make_client(lambda r: httpx.Response(400, text="context length exceeded"))
    with pytest.raises(LLMError) as info:
        client.chat([], "m")
    assert info.value.status == 400 and "context length exceeded" in str(info.value)


def test_empty_answer_cut_by_max_tokens_is_marked_truncated():
    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": "<think>долго думаю"}, "finish_reason": "length"}]})

    with pytest.raises(LLMError) as info:
        make_client(handler).chat([], "m")
    assert info.value.truncated


def test_rejected_extra_params_are_dropped_once():
    seen = []

    def handler(request):
        body = request.read().decode()
        seen.append("reasoning_effort" in body)
        if "reasoning_effort" in body:
            return httpx.Response(400, text="unsupported parameter: reasoning_effort")
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    client = make_client(handler)
    client.chat_extra = {"reasoning_effort": "low"}
    assert client.chat([], "m") == "ok"
    assert client.chat([], "m") == "ok"
    assert seen == [True, False, False]


def test_per_call_extra_params_and_their_rejection():
    bodies = []

    def handler(request):
        body = json.loads(request.read().decode())
        bodies.append(body.get("reasoning_effort"))
        if body.get("reasoning_effort") == "low":
            return httpx.Response(422, text="unsupported parameter")
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    client = make_client(handler)
    assert client.chat([], "m") == "ok"  # без extra параметр не отправляется
    assert client.chat([], "m", extra={"reasoning_effort": "low"}) == "ok"  # 422 -> повтор без него
    assert client.chat([], "m", extra={"reasoning_effort": "low"}) == "ok"  # больше не отправляется
    assert bodies == [None, "low", None, None]
