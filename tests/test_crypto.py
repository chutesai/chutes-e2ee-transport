import base64

import pytest

from chutes_e2ee import crypto


def test_build_e2ee_request_rejects_invalid_pubkey_base64() -> None:
    with pytest.raises(ValueError, match="Invalid base64 chute E2EE public key"):
        crypto.build_e2ee_request("!!not-base64!!", {"model": "x"})


def test_decrypt_response_rejects_too_short_blob() -> None:
    min_size = getattr(
        crypto,
        "MIN_RESPONSE_BLOB_SIZE",
        crypto.MLKEM_CT_SIZE + 12 + crypto.TAG_SIZE,
    )
    short_blob = b"\x00" * (min_size - 1)
    with pytest.raises(ValueError, match="Encrypted response is too short"):
        crypto.decrypt_response(short_blob, response_sk=b"\x00" * 32)


def test_decrypt_stream_init_rejects_invalid_base64() -> None:
    with pytest.raises(ValueError, match="Invalid base64 e2e_init payload"):
        crypto.decrypt_stream_init(response_sk=b"\x00" * 32, mlkem_ct_b64="not base64")


def test_decrypt_stream_chunk_rejects_invalid_base64() -> None:
    with pytest.raises(ValueError, match="Invalid base64 e2e stream chunk"):
        crypto.decrypt_stream_chunk(enc_chunk_b64="%%%%", stream_key=b"\x00" * 32)


def test_decrypt_stream_chunk_rejects_too_short_chunk() -> None:
    min_size = getattr(crypto, "MIN_STREAM_CHUNK_SIZE", 12 + crypto.TAG_SIZE)
    short = base64.b64encode(b"\x00" * (min_size - 1)).decode()
    with pytest.raises(ValueError, match="Encrypted stream chunk is too short"):
        crypto.decrypt_stream_chunk(enc_chunk_b64=short, stream_key=b"\x00" * 32)
