import asyncio
import threading
import time

import pytest

from chutes_e2ee.discovery import DiscoveryManager, DiscoveryResult, InstanceInfo


class _SyncSingleFlightDiscoveryManager(DiscoveryManager):
    def __init__(self) -> None:
        super().__init__(api_base="https://api.example.com", api_key="cpk_test")
        self.fetch_calls = 0
        self._fetch_calls_lock = threading.Lock()

    def _fetch_instances(self, chute_id: str, client) -> DiscoveryResult:  # type: ignore[override]
        with self._fetch_calls_lock:
            self.fetch_calls += 1
            fetch_index = self.fetch_calls

        time.sleep(0.05)
        return DiscoveryResult(
            instances=[
                InstanceInfo(
                    instance_id=f"inst-{fetch_index}",
                    e2e_pubkey="ignored",
                    nonces=[f"nonce-{i}" for i in range(100)],
                )
            ],
            nonce_expires_at=time.time() + 60,
        )


class _AsyncSingleFlightDiscoveryManager(DiscoveryManager):
    def __init__(self) -> None:
        super().__init__(api_base="https://api.example.com", api_key="cpk_test")
        self.fetch_calls = 0
        self._fetch_calls_lock = threading.Lock()

    async def _fetch_instances_async(self, chute_id: str, client) -> DiscoveryResult:  # type: ignore[override]
        with self._fetch_calls_lock:
            self.fetch_calls += 1
            fetch_index = self.fetch_calls

        await asyncio.sleep(0.05)
        return DiscoveryResult(
            instances=[
                InstanceInfo(
                    instance_id=f"inst-{fetch_index}",
                    e2e_pubkey="ignored",
                    nonces=[f"nonce-{i}" for i in range(100)],
                )
            ],
            nonce_expires_at=time.time() + 60,
        )


class _ModelsResponse:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._payload


class _CountingModelsClient:
    def __init__(self) -> None:
        self.calls = 0

    async def get(self, *args, **kwargs) -> _ModelsResponse:
        self.calls += 1
        await asyncio.sleep(0.05)
        return _ModelsResponse({"data": [{"id": "model-a", "chute_id": "chute-1"}]})


class _InstancesResponse:
    def __init__(self, payload: object) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> object:
        return self._payload


class _MalformedInstancesClient:
    def __init__(self, payload: object) -> None:
        self._payload = payload

    def get(self, *args, **kwargs) -> _InstancesResponse:
        return _InstancesResponse(self._payload)


class _AsyncMalformedInstancesClient:
    def __init__(self, payload: object) -> None:
        self._payload = payload

    async def get(self, *args, **kwargs) -> _InstancesResponse:
        return _InstancesResponse(self._payload)


def test_sync_nonce_discovery_single_flight() -> None:
    manager = _SyncSingleFlightDiscoveryManager()
    results: list[str] = []
    errors: list[Exception] = []

    def worker() -> None:
        try:
            _, nonce = manager.get_nonce("chute-1", client=None)  # type: ignore[arg-type]
            results.append(nonce)
        except Exception as exc:  # pragma: no cover - diagnostic path
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not errors
    assert manager.fetch_calls == 1
    assert len(results) == 20
    assert len(set(results)) == 20


@pytest.mark.asyncio
async def test_async_nonce_discovery_single_flight() -> None:
    manager = _AsyncSingleFlightDiscoveryManager()

    async def worker() -> str:
        _, nonce = await manager.get_nonce_async("chute-1", client=None)  # type: ignore[arg-type]
        return nonce

    results = await asyncio.gather(*[worker() for _ in range(20)])

    assert manager.fetch_calls == 1
    assert len(results) == 20
    assert len(set(results)) == 20


@pytest.mark.asyncio
async def test_async_model_map_refresh_single_flight() -> None:
    manager = DiscoveryManager(api_base="https://api.example.com", api_key="cpk_test")
    client = _CountingModelsClient()

    results = await asyncio.gather(
        *[manager.resolve_chute_id_async("model-a", client=client) for _ in range(20)]  # type: ignore[arg-type]
    )

    assert all(chute_id == "chute-1" for chute_id in results)
    assert client.calls == 1


def test_sync_fetch_instances_rejects_malformed_payload() -> None:
    manager = DiscoveryManager(api_base="https://api.example.com", api_key="cpk_test")
    bad_client = _MalformedInstancesClient({"instances": [{"instance_id": "a"}]})

    with pytest.raises(RuntimeError, match="Malformed /e2e/instances response"):
        manager._fetch_instances("chute-1", bad_client)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_async_fetch_instances_rejects_malformed_payload() -> None:
    manager = DiscoveryManager(api_base="https://api.example.com", api_key="cpk_test")
    bad_client = _AsyncMalformedInstancesClient({"instances": [{"instance_id": "a"}]})

    with pytest.raises(RuntimeError, match="Malformed /e2e/instances response"):
        await manager._fetch_instances_async("chute-1", bad_client)  # type: ignore[arg-type]
