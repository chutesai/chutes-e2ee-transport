"""
Instance discovery, nonce management, and model-name resolution for Chutes E2EE.
"""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass, field

import httpx


@dataclass
class InstanceInfo:
    instance_id: str
    e2e_pubkey: str  # base64
    nonces: list[str]


@dataclass
class DiscoveryResult:
    instances: list[InstanceInfo]
    nonce_expires_at: float  # unix timestamp


@dataclass
class _CachedNonces:
    """Per-chute nonce pool with expiry tracking."""

    instances: list[InstanceInfo]
    expires_at: float
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def take_nonce(self) -> tuple[InstanceInfo, str] | None:
        """Consume one nonce, returning (instance, nonce) or None if exhausted/expired."""
        with self._lock:
            if time.time() >= self.expires_at:
                return None
            for inst in self.instances:
                if inst.nonces:
                    return inst, inst.nonces.pop(0)
        return None

    @property
    def remaining(self) -> int:
        return sum(len(i.nonces) for i in self.instances)

    @property
    def expired(self) -> bool:
        return time.time() >= self.expires_at


class DiscoveryManager:
    """Manages instance discovery, nonce caching, and model-name resolution.

    This class is thread-safe and shared across requests within a transport.
    """

    def __init__(self, api_base: str, api_key: str):
        self._api_base = api_base.rstrip("/")
        self._api_key = api_key
        self._auth_headers = {"Authorization": f"Bearer {api_key}"}

        # chute_id -> _CachedNonces
        self._nonce_cache: dict[str, _CachedNonces] = {}
        self._cache_lock = threading.Lock()
        self._nonce_fetch_locks: dict[str, threading.Lock] = {}
        self._nonce_fetch_locks_lock = threading.Lock()

        self._async_nonce_fetch_locks: dict[str, asyncio.Lock] = {}
        self._async_nonce_fetch_locks_lock = threading.Lock()

        # model_name -> chute_id (populated lazily from /v1/models)
        self._model_map: dict[str, str] = {}
        self._model_map_loaded_at: float = 0
        self._model_map_lock = threading.Lock()
        self._async_model_map_lock: asyncio.Lock | None = None
        self._async_model_map_lock_init_lock = threading.Lock()
        self._MODEL_MAP_TTL = 300  # refresh every 5 min

    # ------------------------------------------------------------------
    # Model name -> chute_id resolution
    # ------------------------------------------------------------------

    def resolve_chute_id(self, model: str, client: httpx.Client) -> str:
        """Resolve a model name to a chute_id UUID.

        If *model* looks like a UUID it is returned as-is. Otherwise we
        look it up via the /v1/models listing (cached). Raises if not found.
        """
        if self._looks_like_uuid(model):
            return model

        self._maybe_refresh_model_map(client)
        chute_id = self._model_map.get(model)
        if chute_id:
            return chute_id

        # Force a refresh in case the map was stale.
        self._model_map_loaded_at = 0
        self._maybe_refresh_model_map(client)
        chute_id = self._model_map.get(model)
        if chute_id:
            return chute_id

        raise ValueError(
            f"Could not resolve model {model!r} to a chute_id. "
            "Check that the model name is correct and available at /v1/models."
        )

    def _maybe_refresh_model_map(self, client: httpx.Client) -> None:
        now = time.time()
        if now - self._model_map_loaded_at < self._MODEL_MAP_TTL:
            return
        with self._model_map_lock:
            if now - self._model_map_loaded_at < self._MODEL_MAP_TTL:
                return
            resp = client.get(
                f"{self._api_base}/v1/models",
                headers=self._auth_headers,
                timeout=15,
            )
            resp.raise_for_status()
            data = resp.json().get("data", [])
            new_map: dict[str, str] = {}
            for entry in data:
                model_id = entry.get("id")
                chute_id = entry.get("chute_id")
                if model_id and chute_id:
                    new_map[model_id] = chute_id
            self._model_map = new_map
            self._model_map_loaded_at = time.time()

    # ------------------------------------------------------------------
    # Instance discovery + nonce management
    # ------------------------------------------------------------------

    def get_nonce(self, chute_id: str, client: httpx.Client) -> tuple[InstanceInfo, str]:
        """Get an (instance, nonce) pair, fetching new ones if needed."""
        with self._cache_lock:
            cached = self._nonce_cache.get(chute_id)

        if cached and not cached.expired:
            result = cached.take_nonce()
            if result:
                return result

        with self._get_nonce_fetch_lock(chute_id):
            with self._cache_lock:
                cached = self._nonce_cache.get(chute_id)
            if cached and not cached.expired:
                result = cached.take_nonce()
                if result:
                    return result

            discovery = self._fetch_instances(chute_id, client)
            cached = _CachedNonces(
                instances=discovery.instances,
                expires_at=discovery.nonce_expires_at,
            )
            with self._cache_lock:
                self._nonce_cache[chute_id] = cached

            result = cached.take_nonce()
            if not result:
                raise RuntimeError(
                    f"No nonces available for chute {chute_id}. "
                    "The chute may have no active E2EE-capable instances."
                )
            return result

    def _fetch_instances(self, chute_id: str, client: httpx.Client) -> DiscoveryResult:
        resp = client.get(
            f"{self._api_base}/e2e/instances/{chute_id}",
            headers=self._auth_headers,
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            raise RuntimeError("Malformed /e2e/instances response: expected JSON object")

        instances_data = data.get("instances")
        if not isinstance(instances_data, list):
            raise RuntimeError("Malformed /e2e/instances response: 'instances' must be a list")

        instances: list[InstanceInfo] = []
        for inst in instances_data:
            if not isinstance(inst, dict):
                raise RuntimeError("Malformed /e2e/instances response: instance entry must be an object")

            instance_id = inst.get("instance_id")
            e2e_pubkey = inst.get("e2e_pubkey")
            nonces = inst.get("nonces")
            if not isinstance(instance_id, str) or not instance_id:
                raise RuntimeError("Malformed /e2e/instances response: missing 'instance_id'")
            if not isinstance(e2e_pubkey, str) or not e2e_pubkey:
                raise RuntimeError("Malformed /e2e/instances response: missing 'e2e_pubkey'")
            if not isinstance(nonces, list) or not all(isinstance(n, str) for n in nonces):
                raise RuntimeError("Malformed /e2e/instances response: 'nonces' must be list[str]")

            instances.append(
                InstanceInfo(
                    instance_id=instance_id,
                    e2e_pubkey=e2e_pubkey,
                    nonces=list(nonces),
                )
            )
        nonce_expires_in = data.get("nonce_expires_in", 55)
        try:
            nonce_ttl = max(float(nonce_expires_in), 0.0)
        except (TypeError, ValueError):
            nonce_ttl = 55.0
        return DiscoveryResult(
            instances=instances,
            nonce_expires_at=time.time() + nonce_ttl,
        )

    # ------------------------------------------------------------------
    # Async variants
    # ------------------------------------------------------------------

    async def resolve_chute_id_async(self, model: str, client: httpx.AsyncClient) -> str:
        if self._looks_like_uuid(model):
            return model

        await self._maybe_refresh_model_map_async(client)
        chute_id = self._model_map.get(model)
        if chute_id:
            return chute_id

        # Force refresh.
        self._model_map_loaded_at = 0
        await self._maybe_refresh_model_map_async(client)
        chute_id = self._model_map.get(model)
        if chute_id:
            return chute_id

        raise ValueError(
            f"Could not resolve model {model!r} to a chute_id. "
            "Check that the model name is correct and available at /v1/models."
        )

    async def _maybe_refresh_model_map_async(self, client: httpx.AsyncClient) -> None:
        now = time.time()
        if now - self._model_map_loaded_at < self._MODEL_MAP_TTL:
            return
        async with self._get_async_model_map_lock():
            now = time.time()
            if now - self._model_map_loaded_at < self._MODEL_MAP_TTL:
                return

            resp = await client.get(
                f"{self._api_base}/v1/models",
                headers=self._auth_headers,
                timeout=15,
            )
            resp.raise_for_status()
            data = resp.json().get("data", [])
            new_map: dict[str, str] = {}
            for entry in data:
                model_id = entry.get("id")
                chute_id = entry.get("chute_id")
                if model_id and chute_id:
                    new_map[model_id] = chute_id
            self._model_map = new_map
            self._model_map_loaded_at = time.time()

    async def get_nonce_async(
        self, chute_id: str, client: httpx.AsyncClient
    ) -> tuple[InstanceInfo, str]:
        with self._cache_lock:
            cached = self._nonce_cache.get(chute_id)

        if cached and not cached.expired:
            result = cached.take_nonce()
            if result:
                return result

        async with self._get_async_nonce_fetch_lock(chute_id):
            with self._cache_lock:
                cached = self._nonce_cache.get(chute_id)
            if cached and not cached.expired:
                result = cached.take_nonce()
                if result:
                    return result

            discovery = await self._fetch_instances_async(chute_id, client)
            cached = _CachedNonces(
                instances=discovery.instances,
                expires_at=discovery.nonce_expires_at,
            )
            with self._cache_lock:
                self._nonce_cache[chute_id] = cached

            result = cached.take_nonce()
            if not result:
                raise RuntimeError(
                    f"No nonces available for chute {chute_id}. "
                    "The chute may have no active E2EE-capable instances."
                )
            return result

    async def _fetch_instances_async(
        self, chute_id: str, client: httpx.AsyncClient
    ) -> DiscoveryResult:
        resp = await client.get(
            f"{self._api_base}/e2e/instances/{chute_id}",
            headers=self._auth_headers,
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            raise RuntimeError("Malformed /e2e/instances response: expected JSON object")

        instances_data = data.get("instances")
        if not isinstance(instances_data, list):
            raise RuntimeError("Malformed /e2e/instances response: 'instances' must be a list")

        instances: list[InstanceInfo] = []
        for inst in instances_data:
            if not isinstance(inst, dict):
                raise RuntimeError("Malformed /e2e/instances response: instance entry must be an object")

            instance_id = inst.get("instance_id")
            e2e_pubkey = inst.get("e2e_pubkey")
            nonces = inst.get("nonces")
            if not isinstance(instance_id, str) or not instance_id:
                raise RuntimeError("Malformed /e2e/instances response: missing 'instance_id'")
            if not isinstance(e2e_pubkey, str) or not e2e_pubkey:
                raise RuntimeError("Malformed /e2e/instances response: missing 'e2e_pubkey'")
            if not isinstance(nonces, list) or not all(isinstance(n, str) for n in nonces):
                raise RuntimeError("Malformed /e2e/instances response: 'nonces' must be list[str]")

            instances.append(
                InstanceInfo(
                    instance_id=instance_id,
                    e2e_pubkey=e2e_pubkey,
                    nonces=list(nonces),
                )
            )
        nonce_expires_in = data.get("nonce_expires_in", 55)
        try:
            nonce_ttl = max(float(nonce_expires_in), 0.0)
        except (TypeError, ValueError):
            nonce_ttl = 55.0
        return DiscoveryResult(
            instances=instances,
            nonce_expires_at=time.time() + nonce_ttl,
        )

    @staticmethod
    def _looks_like_uuid(s: str) -> bool:
        parts = s.split("-")
        if len(parts) != 5:
            return False
        try:
            int(s.replace("-", ""), 16)
            return len(s) == 36
        except ValueError:
            return False

    def _get_nonce_fetch_lock(self, chute_id: str) -> threading.Lock:
        with self._nonce_fetch_locks_lock:
            lock = self._nonce_fetch_locks.get(chute_id)
            if lock is None:
                lock = threading.Lock()
                self._nonce_fetch_locks[chute_id] = lock
            return lock

    def _get_async_nonce_fetch_lock(self, chute_id: str) -> asyncio.Lock:
        with self._async_nonce_fetch_locks_lock:
            lock = self._async_nonce_fetch_locks.get(chute_id)
            if lock is None:
                lock = asyncio.Lock()
                self._async_nonce_fetch_locks[chute_id] = lock
            return lock

    def _get_async_model_map_lock(self) -> asyncio.Lock:
        with self._async_model_map_lock_init_lock:
            if self._async_model_map_lock is None:
                self._async_model_map_lock = asyncio.Lock()
            return self._async_model_map_lock
