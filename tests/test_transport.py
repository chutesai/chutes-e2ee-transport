import httpx
import pytest

from chutes_e2ee.transport import (
    AsyncChutesE2EETransport,
    ChutesE2EETransport,
    _process_sse_line,
)


class _PassThroughTransport(httpx.BaseTransport):
    def __init__(self) -> None:
        self.seen_request: httpx.Request | None = None

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self.seen_request = request
        return httpx.Response(status_code=204, request=request)

    def close(self) -> None:
        return None


class _AsyncPassThroughTransport(httpx.AsyncBaseTransport):
    def __init__(self) -> None:
        self.seen_request: httpx.Request | None = None

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.seen_request = request
        return httpx.Response(status_code=204, request=request)

    async def aclose(self) -> None:
        return None


def test_sync_transport_passes_through_unread_streaming_request() -> None:
    inner = _PassThroughTransport()
    transport = ChutesE2EETransport(
        api_key="cpk_test",
        api_base="https://api.example.com",
        inner=inner,
    )
    request = httpx.Request(
        "POST",
        "https://api.example.com/upload",
        content=iter([b"part1", b"part2"]),
    )

    response = transport.handle_request(request)

    assert response.status_code == 204
    assert inner.seen_request is request


@pytest.mark.asyncio
async def test_async_transport_passes_through_unread_streaming_request() -> None:
    inner = _AsyncPassThroughTransport()
    transport = AsyncChutesE2EETransport(
        api_key="cpk_test",
        api_base="https://api.example.com",
        inner=inner,
    )
    request = httpx.Request(
        "POST",
        "https://api.example.com/upload",
        content=iter([b"part1", b"part2"]),
    )

    response = await transport.handle_async_request(request)

    assert response.status_code == 204
    assert inner.seen_request is request


def test_process_sse_line_emits_error_for_invalid_e2e_init_payload() -> None:
    outputs = list(
        _process_sse_line(
            'data: {"e2e_init":"not base64"}',
            response_sk=b"\x00" * 32,
            stream_key_holder=[None],
        )
    )
    assert len(outputs) == 1
    assert b'"error"' in outputs[0]
    assert b"Invalid base64 e2e_init payload" in outputs[0]


def test_process_sse_line_emits_error_for_invalid_e2e_chunk_payload() -> None:
    outputs = list(
        _process_sse_line(
            'data: {"e2e":"not base64"}',
            response_sk=b"\x00" * 32,
            stream_key_holder=[b"\x00" * 32],
        )
    )
    assert len(outputs) == 1
    assert b'"error"' in outputs[0]
    assert b"Invalid base64 e2e stream chunk" in outputs[0]
