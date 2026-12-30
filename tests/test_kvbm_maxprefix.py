# SPDX-License-Identifier: Apache-2.0
"""Regression tests for KVBM prefix scoring and MaxPrefix routing."""

import logging
from types import SimpleNamespace

import numpy as np
import pytest
import simpy

from opal.kvcache.kvbm import KVBM
from opal.kvcache.kvc_manager import (
    OpalEngineMetadata,
    OpalMemoryObj,
    OpalStorageBackend,
    OpalTokenDatabase,
)
from opal.router.router import Router

CHUNK_SIZE = 4


class _ImmediateDevice:
    def __init__(self, env: simpy.Environment):
        self.env = env
        self.capacity_remaining_bytes = 1 << 20

    def process_one_request(self, request):
        request.event = simpy.Event(self.env)
        request.event.succeed()


def _make_token_db(worker_id: int = 1) -> OpalTokenDatabase:
    metadata = OpalEngineMetadata("test-model", 1, worker_id, "vllm", "fp16", (1, 2, CHUNK_SIZE, 1, 1))
    return OpalTokenDatabase(CHUNK_SIZE, metadata)


def _make_kvbm(token_db: OpalTokenDatabase) -> KVBM:
    kvbm = KVBM.__new__(KVBM)
    kvbm.log = logging.getLogger("test-kvbm")
    kvbm._tdb = token_db
    kvbm._worker_state = {}
    kvbm._chunk_to_workers = {}
    return kvbm


def _submit_put(backend: OpalStorageBackend, key):
    memory_obj = OpalMemoryObj(size=64, tokens=CHUNK_SIZE, location_tier="gpu")
    put_task = backend.submit_put_task(key, memory_obj)
    next(put_task)
    try:
        put_task.send(None)
    except StopIteration as stop:
        return stop.value
    raise AssertionError("submit_put_task did not complete")


def _insert_into_kvbm(env: simpy.Environment, make_key: bool = False, worker_id: int = 1):
    token_db = _make_token_db(worker_id)
    backend = OpalStorageBackend(None, None, _ImmediateDevice(env), worker_id, 0, "CPUMemory")
    kvbm = _make_kvbm(token_db)
    tokens = list(range(2 * CHUNK_SIZE))
    keys = [key for _, _, key in token_db.process_tokens(tokens, make_key=make_key)]
    events = [_submit_put(backend, key) for key in keys]
    kvbm.process_kvc_events(events)
    return kvbm, tokens


def test_scorer_uses_deterministic_chunk_digest():
    env = simpy.Environment()
    token_db = _make_token_db()
    backend = OpalStorageBackend(None, None, _ImmediateDevice(env), 1, 0, "CPUMemory")
    tokens = list(range(2 * CHUNK_SIZE))
    keys = [key for _, _, key in token_db.process_tokens(tokens)]

    events = [_submit_put(backend, key) for key in keys]

    assert [event.chunk_hash for event in events] == keys
    assert all(isinstance(event.chunk_hash, bytes) for event in events)


@pytest.mark.parametrize("make_key", [False, True], ids=["chunk_digest", "cache_key"])
def test_scorer_matches_chunks_inserted_through_storage_backend(make_key):
    env = simpy.Environment()
    kvbm, tokens = _insert_into_kvbm(env, make_key=make_key)

    scores = kvbm.scorer(SimpleNamespace(hash_ids=tokens))

    assert scores == {1: 1.0}


@pytest.mark.parametrize("make_key", [False, True], ids=["chunk_digest", "cache_key"])
def test_maxprefix_routes_to_worker_with_cached_prefix(make_key):
    env = simpy.Environment()
    kvbm, tokens = _insert_into_kvbm(env, make_key=make_key)
    cached_worker = object()
    other_worker = object()

    router = Router.__new__(Router)
    router._kvbm = kvbm
    router.rng = np.random.default_rng(0)
    router._active_workers = {1: cached_worker, 2: other_worker}
    router._active_worker_ids = [1, 2]
    router._policy_random = lambda req=None: other_worker

    selected = router._policy_maxprefix(SimpleNamespace(hash_ids=tokens))

    assert selected is cached_worker
