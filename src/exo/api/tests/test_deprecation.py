# pyright: reportAny=false
import asyncio
from typing import Any

from exo.api.deprecation import DeprecatedAliasMiddleware


def run_middleware(path: str) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []

    async def app(scope: Any, receive: Any, send: Any) -> None:
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"application/json")],
            }
        )
        await send({"type": "http.response.body", "body": b"{}"})

    async def receive() -> dict[str, str]:
        return {"type": "http.request"}

    async def send(message: dict[str, Any]) -> None:
        messages.append(message)

    middleware = DeprecatedAliasMiddleware(app)
    asyncio.run(
        middleware(
            {"type": "http", "path": path},
            receive,
            send,
        )
    )
    return messages


def test_deprecated_ollama_alias_response_has_warning_headers() -> None:
    messages = run_middleware("/ollama/api/api/chat")
    headers = dict(messages[0]["headers"])

    assert headers[b"deprecation"] == b"true"
    assert b"/ollama/api/chat" in headers[b"warning"]
    assert b"issues/2314" in headers[b"link"]
    assert headers[b"content-type"] == b"application/json"


def test_canonical_ollama_path_has_no_deprecation_headers() -> None:
    messages = run_middleware("/ollama/api/chat")
    headers = dict(messages[0]["headers"])

    assert b"deprecation" not in headers
    assert b"warning" not in headers
