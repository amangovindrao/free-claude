"""Automatic multi-key failover and isolation tests for NVIDIA NIM."""

import json
from pathlib import Path
from unittest.mock import patch

import httpx2
import pytest
from fastapi.testclient import TestClient

from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.config import env_migrations, paths
from free_claude_code.config.api_keys import normalize_api_keys
from free_claude_code.config.env_migrations import recognized_env_keys
from free_claude_code.config.loader import clear_settings_cache, get_settings
from free_claude_code.config.settings import Settings
from free_claude_code.providers.admission_policy import ProviderAdmissionLimits
from free_claude_code.providers.admission_registry import ProviderAdmissionRegistry
from free_claude_code.providers.nvidia_nim.voice import NvidiaNimTranscriber
from free_claude_code.providers.runtime.key_pool import NvidiaNimKeyPool
from free_claude_code.runtime.provider_manager import ProviderRuntimeManager
from tests.api.support import create_test_app

NVIDIA_KEYS = ["nvapi-key-1", "nvapi-key-2", "nvapi-key-3"]
NVIDIA_MODEL = "nvidia_nim/meta/llama-3.1-8b-instruct"


def _isolated_settings(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    model: str = NVIDIA_MODEL,
    env_overrides: dict[str, str] | None = None,
) -> Settings:
    for key in recognized_env_keys():
        monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("FCC_ENV_FILE", raising=False)
    monkeypatch.setenv("MODEL", model)
    monkeypatch.setenv("MESSAGING_PLATFORM", "none")
    monkeypatch.setenv("VOICE_NOTE_ENABLED", "false")
    monkeypatch.setenv("FCC_OPEN_BROWSER", "false")
    monkeypatch.setenv("PROXY_AUTH_ENABLED", "false")
    for key, value in (env_overrides or {}).items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(paths, "config_dir_path", lambda: tmp_path / ".fcc")
    monkeypatch.setattr(env_migrations, "legacy_env_paths", lambda: ())
    monkeypatch.setattr(env_migrations, "verified_checkout_env_path", lambda: None)
    clear_settings_cache()
    settings = get_settings()
    clear_settings_cache()
    return settings


def _sse_chunk_response(request: httpx2.Request, text: str) -> httpx2.Response:
    first = json.dumps(
        {
            "id": "chatcmpl-nim-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "meta/llama-3.1-8b-instruct",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": text},
                    "finish_reason": None,
                }
            ],
        }
    )
    final = json.dumps(
        {
            "id": "chatcmpl-nim-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "meta/llama-3.1-8b-instruct",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
    )
    payload = f"data: {first}\n\ndata: {final}\n\ndata: [DONE]\n\n".encode()
    return httpx2.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content=payload,
        request=request,
    )


def _error_response(
    request: httpx2.Request,
    status_code: int,
    message: str,
    *,
    retry_after: str | None = None,
) -> httpx2.Response:
    headers = {"content-type": "application/json"}
    if retry_after is not None:
        headers["retry-after"] = retry_after
    return httpx2.Response(
        status_code,
        headers=headers,
        content=json.dumps({"error": {"message": message}}).encode(),
        request=request,
    )


def _bearer_token(request: httpx2.Request) -> str:
    header = request.headers.get("authorization", "")
    return header.removeprefix("Bearer ").strip()


def test_nvidia_nim_rotates_on_rate_limit_without_fallbacks_and_stays_pinned(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    chat_tokens: list[str] = []

    async def fake_transport(
        _self: httpx2.AsyncHTTPTransport, request: httpx2.Request
    ) -> httpx2.Response:
        if request.url.path.endswith("/models"):
            return httpx2.Response(
                200,
                headers={"content-type": "application/json"},
                content=json.dumps(
                    {"data": [{"id": "meta/llama-3.1-8b-instruct"}]}
                ).encode(),
                request=request,
            )
        token = _bearer_token(request)
        chat_tokens.append(token)
        if token == "nvapi-key-1":
            return _error_response(
                request, 429, "Rate limit exceeded for key 1", retry_after="30"
            )
        return _sse_chunk_response(request, f"answered by {token}")

    monkeypatch.setattr(
        httpx2.AsyncHTTPTransport, "handle_async_request", fake_transport
    )
    settings = _isolated_settings(
        monkeypatch,
        tmp_path,
        env_overrides={
            "NVIDIA_NIM_API_KEY": json.dumps(NVIDIA_KEYS),
            "PROVIDER_MAX_ATTEMPTS": "4",
        },
    )
    app = create_test_app(settings)
    with TestClient(app) as client:
        first = client.post(
            "/v1/messages",
            json={
                "model": NVIDIA_MODEL,
                "stream": True,
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "hello"}],
            },
        )
        second = client.post(
            "/v1/messages",
            json={
                "model": NVIDIA_MODEL,
                "stream": True,
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "hello again"}],
            },
        )

    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert "answered by nvapi-key-2" in first.text
    assert "answered by nvapi-key-2" in second.text
    # Key 1 fails fast on limit (1 attempt instead of 4), switches to Key 2,
    # and stays pinned to Key 2 for the subsequent request.
    assert chat_tokens == ["nvapi-key-1", "nvapi-key-2", "nvapi-key-2"]


def test_nvidia_nim_cascades_across_multiple_exhausted_keys_to_key_3(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    chat_tokens: list[str] = []

    async def fake_transport(
        _self: httpx2.AsyncHTTPTransport, request: httpx2.Request
    ) -> httpx2.Response:
        if request.url.path.endswith("/models"):
            return httpx2.Response(
                200,
                headers={"content-type": "application/json"},
                content=json.dumps({"data": []}).encode(),
                request=request,
            )
        token = _bearer_token(request)
        chat_tokens.append(token)
        if token == "nvapi-key-1":
            return _error_response(request, 429, "Key 1 RPM exhausted")
        if token == "nvapi-key-2":
            return _error_response(request, 402, "Key 2 credits exhausted")
        return _sse_chunk_response(request, "key 3 succeeded")

    monkeypatch.setattr(
        httpx2.AsyncHTTPTransport, "handle_async_request", fake_transport
    )
    settings = _isolated_settings(
        monkeypatch,
        tmp_path,
        env_overrides={
            "NVIDIA_NIM_API_KEY": json.dumps(NVIDIA_KEYS),
            "PROVIDER_MAX_ATTEMPTS": "3",
        },
    )
    app = create_test_app(settings)
    with TestClient(app) as client:
        response = client.post(
            "/v1/responses",
            json={"model": NVIDIA_MODEL, "stream": True, "input": "cascade test"},
        )

    assert response.status_code == 200, response.text
    assert "key 3 succeeded" in response.text
    assert chat_tokens == ["nvapi-key-1", "nvapi-key-2", "nvapi-key-3"]


def test_non_nvidia_provider_does_not_auto_rotate_across_multiple_keys(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    chat_tokens: list[str] = []

    async def fake_transport(
        _self: httpx2.AsyncHTTPTransport, request: httpx2.Request
    ) -> httpx2.Response:
        if request.url.path.endswith("/models"):
            return httpx2.Response(
                200,
                headers={"content-type": "application/json"},
                content=json.dumps({"data": []}).encode(),
                request=request,
            )
        chat_tokens.append(_bearer_token(request))
        return _error_response(request, 402, "Groq quota reached")

    monkeypatch.setattr(
        httpx2.AsyncHTTPTransport, "handle_async_request", fake_transport
    )
    settings = _isolated_settings(
        monkeypatch,
        tmp_path,
        model="groq/llama-3.3-70b-versatile",
        env_overrides={
            "GROQ_API_KEY": json.dumps(["gsk-key-1", "gsk-key-2"]),
            "PROVIDER_MAX_ATTEMPTS": "1",
        },
    )
    app = create_test_app(settings)
    with TestClient(app) as client:
        response = client.post(
            "/v1/messages",
            json={
                "model": "groq/llama-3.3-70b-versatile",
                "stream": False,
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "hello"}],
            },
        )

    assert response.status_code >= 400
    assert chat_tokens == ["gsk-key-1"]
    assert all("gsk-key-" not in response.text for _ in [0])


def test_nvidia_nim_key_pool_recovers_after_cooldown_expires() -> None:
    now = 1000.0

    def clock() -> float:
        return now

    pool = NvidiaNimKeyPool(clock=clock)
    keys = normalize_api_keys(NVIDIA_KEYS)
    assert pool.ordered_key_numbers(keys) == (1, 2, 3)

    limit_error = RuntimeError("HTTP 429 rate limit exceeded")
    assert pool.record_failure(keys, 1, limit_error) is True
    assert pool.is_key_cooled_down(keys, 1) is True
    assert pool.ordered_key_numbers(keys) == (2, 3, 1)

    now += 65.0
    assert pool.is_key_cooled_down(keys, 1) is False
    assert pool.ordered_key_numbers(keys) == (2, 3, 1)


def test_nvidia_nim_admission_capacity_is_isolated_per_key() -> None:
    registry = ProviderAdmissionRegistry(
        ProviderAdmissionLimits(
            rate_limit=40,
            rate_window=60.0,
            max_concurrency=2,
            max_attempts=2,
        )
    )
    try:
        nim_k1 = registry.get("nvidia_nim", api_key="nvapi-key-1")
        nim_k2 = registry.get("nvidia_nim", api_key="nvapi-key-2")
        nim_k1_again = registry.get("nvidia_nim", api_key="nvapi-key-1")
        groq_k1 = registry.get("groq", api_key="gsk-key-1")
        groq_k2 = registry.get("groq", api_key="gsk-key-2")

        assert nim_k1 is nim_k1_again
        assert nim_k1._capacity is not nim_k2._capacity
        assert groq_k1._capacity is groq_k2._capacity
    finally:
        registry.close()


@pytest.mark.asyncio
async def test_nvidia_nim_model_discovery_fails_over_across_keys(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    seen_tokens: list[str] = []

    async def fake_transport(
        _self: httpx2.AsyncHTTPTransport, request: httpx2.Request
    ) -> httpx2.Response:
        token = _bearer_token(request)
        seen_tokens.append(token)
        if token == "nvapi-key-1":
            return _error_response(
                request, 401, "Key 1 unauthorized during model discovery"
            )
        return httpx2.Response(
            200,
            headers={"content-type": "application/json"},
            content=json.dumps(
                {"data": [{"id": "meta/llama-3.1-8b-instruct"}]}
            ).encode(),
            request=request,
        )

    monkeypatch.setattr(
        httpx2.AsyncHTTPTransport, "handle_async_request", fake_transport
    )
    settings = _isolated_settings(
        monkeypatch,
        tmp_path,
        env_overrides={
            "NVIDIA_NIM_API_KEY": json.dumps(["nvapi-key-1", "nvapi-key-2"])
        },
    )
    manager = ProviderRuntimeManager(settings)
    try:
        result = await manager.refresh_provider("nvidia_nim")
        assert result.failed_provider_ids == ()
        assert manager.cached_model_ids()["nvidia_nim"] == frozenset(
            {"meta/llama-3.1-8b-instruct"}
        )
        info = manager.cached_model_info("nvidia_nim", "meta/llama-3.1-8b-instruct")
        assert isinstance(info, ProviderModelInfo)
        assert seen_tokens == ["nvapi-key-1", "nvapi-key-2"]
    finally:
        await manager.close()


@pytest.mark.asyncio
async def test_nvidia_nim_voice_transcriber_fails_over_across_keys(
    tmp_path: Path,
) -> None:
    audio_file = tmp_path / "sample.wav"
    audio_file.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")

    seen_keys: list[str] = []

    def fake_recognize(
        *,
        data: bytes,
        api_key: str,
        function_id: str,
        language_code: str,
    ) -> str:
        assert data
        assert function_id
        assert language_code == "en-US"
        seen_keys.append(api_key)
        if api_key == "nvapi-key-1":
            raise RuntimeError("429 Too Many Requests")
        return "transcribed from key 2"

    transcriber = NvidiaNimTranscriber(
        model="nvidia/parakeet-ctc-1.1b-asr",
        api_key="nvapi-key-1",
        api_keys=["nvapi-key-1", "nvapi-key-2"],
    )
    try:
        assert transcriber._key == "nvapi-key-1"
        with patch.object(
            NvidiaNimTranscriber, "_recognize_with_key", side_effect=fake_recognize
        ):
            transcript = await transcriber.transcribe(audio_file)
        assert transcript == "transcribed from key 2"
        assert seen_keys == ["nvapi-key-1", "nvapi-key-2"]
    finally:
        await transcriber.close()
