from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from starlette.types import ASGIApp, Message, Receive, Scope, Send

DEPRECATED_OLLAMA_ALIASES = {
    "/ollama/api/api/chat": "/ollama/api/chat",
    "/ollama/api/api/tags": "/ollama/api/tags",
}
DEPRECATION_ISSUE_URL = "https://github.com/exo-explore/exo/issues/2314"


class DeprecatedAliasMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        replacement = (
            DEPRECATED_OLLAMA_ALIASES.get(scope["path"])
            if scope["type"] == "http"
            else None
        )
        if replacement is None:
            await self.app(scope, receive, send)
            return

        async def send_with_deprecation_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                headers.extend(
                    [
                        (b"deprecation", b"true"),
                        (
                            b"warning",
                            f'299 - "Deprecated alias; use {replacement}"'.encode("ascii"),
                        ),
                        (
                            b"link",
                            f'<{DEPRECATION_ISSUE_URL}>; rel="deprecation"'.encode("ascii"),
                        ),
                    ]
                )
                message = {**message, "headers": headers}

            await send(message)

        await self.app(scope, receive, send_with_deprecation_headers)
