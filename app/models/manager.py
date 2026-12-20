"""VRAM-aware model manager.

- Loads are serialized (one at a time) behind a single lock.
- Resident models are kept in LRU order; before a load, least-recently-used
  models that are not in use are evicted until the new model fits the budget.
- `async with manager.use("id") as m:` pins a model for the duration of a stage
  so it can't be evicted mid-inference.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from . import loaders
from .loaders import LoadedModel, ModelLoadError
from .registry import ModelRegistry

log = logging.getLogger(__name__)


class ModelManager:
    def __init__(self, registry: ModelRegistry, *, device: str, budget_mb: int,
                 loader_kwargs: dict[str, Any] | None = None):
        self.registry = registry
        self.device = device
        self.budget_mb = max(0, budget_mb)
        self.loader_kwargs = loader_kwargs or {}
        self._resident: OrderedDict[str, LoadedModel] = OrderedDict()
        self._pins: dict[str, int] = {}
        self._last_used: dict[str, float] = {}
        self._lock = asyncio.Lock()

    # ---- accounting -------------------------------------------------------
    @property
    def used_mb(self) -> int:
        return sum(m.vram_mb for m in self._resident.values())

    def _charge_for(self, model_id: str) -> int:
        spec = self.registry.get(model_id)
        if self.device != "cuda" and not spec.external:
            return 0  # CPU: RAM, not VRAM; don't block on the budget
        return spec.resident_mb

    def status(self) -> dict:
        return {
            "device": self.device,
            "budget_mb": self.budget_mb,
            "used_mb": self.used_mb,
            "resident": [
                {"id": mid, "vram_mb": m.vram_mb, "pinned": self._pins.get(mid, 0) > 0,
                 "last_used": self._last_used.get(mid)}
                for mid, m in self._resident.items()
            ],
        }

    def is_loaded(self, model_id: str) -> bool:
        return model_id in self._resident

    # ---- eviction ---------------------------------------------------------
    async def _evict_until_fits(self, need_mb: int) -> None:
        if need_mb > self.budget_mb and self.device == "cuda":
            raise ModelLoadError(
                f"model needs ~{need_mb} MB but the VRAM budget is {self.budget_mb} MB; "
                "set offload in models.yaml or pick a smaller model")
        for mid in list(self._resident.keys()):  # oldest first
            if self.used_mb + need_mb <= self.budget_mb:
                return
            if self._pins.get(mid, 0) > 0:
                continue
            await self._unload(mid)
        if self.used_mb + need_mb > self.budget_mb and self.device == "cuda":
            raise ModelLoadError("not enough VRAM: remaining models are pinned by running stages")

    async def _unload(self, model_id: str) -> None:
        m = self._resident.pop(model_id, None)
        if m is not None:
            log.info("evicting %s (%d MB)", model_id, m.vram_mb)
            await asyncio.to_thread(m.unload)

    # ---- public API -------------------------------------------------------
    async def get(self, model_id: str) -> LoadedModel:
        async with self._lock:
            if model_id in self._resident:
                self._resident.move_to_end(model_id)
                self._last_used[model_id] = time.time()
                return self._resident[model_id]
            spec = self.registry.get(model_id)
            if not spec.enabled:
                raise ModelLoadError(f"model '{model_id}' is disabled in models.yaml")
            charge = self._charge_for(model_id)
            await self._evict_until_fits(charge)
            m = await asyncio.to_thread(loaders.load, spec, self.device, **self.loader_kwargs)
            m.vram_mb = charge  # single source of truth for accounting
            self._resident[model_id] = m
            self._last_used[model_id] = time.time()
            return m

    @asynccontextmanager
    async def use(self, model_id: str) -> AsyncIterator[LoadedModel]:
        self._pins[model_id] = self._pins.get(model_id, 0) + 1  # pin before load
        try:
            yield await self.get(model_id)
        finally:
            self._pins[model_id] -= 1
            self._last_used[model_id] = time.time()

    async def unload(self, model_id: str) -> None:
        async with self._lock:
            await self._unload(model_id)

    async def unload_all(self) -> None:
        async with self._lock:
            for mid in list(self._resident):
                await self._unload(mid)
