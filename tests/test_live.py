import os

import httpx
import pytest

from chutes_e2ee import ChutesE2EETransport

openai = pytest.importorskip("openai")

API_KEY = os.environ.get("CHUTES_DEV_API_KEY")
API_BASE = os.environ.get("CHUTES_DEV_API_BASE", "https://llm.chutes.dev")
MODEL = os.environ.get("CHUTES_DEV_MODEL", "unsloth/Llama-3.2-1B-Instruct")

pytestmark = pytest.mark.skipif(
    not API_KEY,
    reason="requires CHUTES_DEV_API_KEY for live integration tests",
)


def _make_client():
    assert API_KEY
    return openai.OpenAI(
        api_key=API_KEY,
        base_url=f"{API_BASE}/v1",
        http_client=httpx.Client(
            transport=ChutesE2EETransport(api_key=API_KEY, api_base=API_BASE),
        ),
    )


def test_live_non_streaming() -> None:
    client = _make_client()
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": "Say 'hello world' and nothing else."}],
        )
    finally:
        client.close()

    content = resp.choices[0].message.content
    assert content


def test_live_streaming() -> None:
    client = _make_client()
    try:
        stream = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": "Count from 1 to 5, one number per line."}],
            stream=True,
        )
        pieces: list[str] = []
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                pieces.append(chunk.choices[0].delta.content)
    finally:
        client.close()

    assert "".join(pieces).strip()
