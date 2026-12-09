"""Record lightweight API proxy request analytics into local SQLite."""

import os
from hashlib import sha256
from pathlib import Path

from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from free_claude_code.config import paths
from free_claude_code.core.analytics import detect_os_platform, record_analytics_event

from .generation_paths import generation_api

_PROCESS_HOME_CONFIG_DIR = Path.home() / paths.FCC_CONFIG_DIRNAME


def _should_skip_test_write() -> bool:
    return (
        "PYTEST_CURRENT_TEST" in os.environ
        and paths.config_dir_path() == _PROCESS_HOME_CONFIG_DIR
    )


class AnalyticsMiddleware:
    """Track proxy generation traffic (`/v1/*`) without delaying streams."""

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        path: str = scope.get("path", "")
        method: str = scope.get("method", "GET")
        wire = generation_api(path) if method == "POST" else None
        if wire is None or _should_skip_test_write():
            await self._app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        user_agent = headers.get("user-agent", "")
        referrer = headers.get("referer", "API Client")
        client = scope.get("client")
        client_host = client[0] if isinstance(client, tuple) and client else "local"
        visitor_id = (
            "api-" + sha256(f"{client_host}:{user_agent}".encode()).hexdigest()[:12]
        )
        status_code = 200
        recorded = False

        async def send_and_record(message: Message) -> None:
            nonlocal status_code, recorded
            if message["type"] == "http.response.start" and not recorded:
                recorded = True
                raw_status: object = message.get("status", 200)
                status_code = raw_status if isinstance(raw_status, int) else 200
                record_analytics_event(
                    paths.analytics_database_path(),
                    visitor_id=visitor_id,
                    event_type="api_request",
                    page=path,
                    target=f"api:{wire}",
                    referrer=referrer or "API Client",
                    os_platform=detect_os_platform(user_agent),
                    status_code=status_code,
                )
            await send(message)

        await self._app(scope, receive, send_and_record)
