# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest
import simpy

from opal.core.request import LLMRequest
from opal.workloads.rag_workload import RAGWorkload


@pytest.fixture
def fake_env():
    class MockEnv:
        def __init__(self):
            self.simpy_env = simpy.Environment()
            self.simulation_time = -1

        def get_fresh_random_variable(self):
            return np.random.default_rng(42)

        def are_we_done(self):
            return False

    return MockEnv()


def make_workload(fake_env, **params):
    workload_params = {
        "workload_params": {
            "num_documents": 10,
            "document_size": 128,
            "system_prompt_size": 32,
            "docs_per_request": 4,
            "output_tokens": 8,
            "request_rate": 1.0,
            "total_requests": 5,
            **params,
        }
    }
    return RAGWorkload(fake_env, stage_id=0, workload_params=workload_params, req_router=None)


class TestRAGWorkload:
    def test_rejects_docs_per_request_over_num_documents(self, fake_env):
        with pytest.raises(ValueError):
            make_workload(fake_env, num_documents=4, docs_per_request=5)

    def test_request_hashes_include_system_prompt_and_documents(self, fake_env):
        workload = make_workload(fake_env)
        hash_ids = workload._build_request_hashes()

        assert hash_ids[: workload.system_prompt_size] == workload._system_prompt_hashes
        assert len(hash_ids) == workload.system_prompt_size + workload.docs_per_request * workload.document_size

    def test_document_hashes_are_cached_and_reused(self, fake_env):
        workload = make_workload(fake_env)
        first = workload._get_or_create_doc_hashes(0)
        second = workload._get_or_create_doc_hashes(0)

        assert first == second
        assert len(workload._doc_hash_table) == 1

    def test_document_hashes_are_disjoint_across_documents(self, fake_env):
        workload = make_workload(fake_env)
        doc0 = set(workload._get_or_create_doc_hashes(0))
        doc1 = set(workload._get_or_create_doc_hashes(1))

        assert doc0.isdisjoint(doc1)

    def test_generate_requests_stops_after_total_requests(self, fake_env):
        workload = make_workload(fake_env, total_requests=3)
        submitted = []

        class FakeQueue:
            def put(self, request):
                submitted.append(request)
                return fake_env.simpy_env.event().succeed()

        workload.req_router = type("R", (), {"input_queue": FakeQueue()})()
        fake_env.simpy_env.process(workload.generate_requests())
        fake_env.simpy_env.run()

        assert workload.is_finished
        assert workload.request_id == 3
        assert len(submitted) == 3
        assert all(isinstance(r, LLMRequest) for r in submitted)

    def test_default_user_request_size_preserves_hashes_across_requests(self, fake_env):
        workload = make_workload(fake_env, num_documents=4, docs_per_request=4)
        first = workload._build_request_hashes()
        second = workload._build_request_hashes()

        expected_len = workload.system_prompt_size + workload.docs_per_request * workload.document_size
        assert workload.user_request_size == 0
        assert len(first) == expected_len
        assert first == second

    def test_rejects_negative_user_request_size(self, fake_env):
        with pytest.raises(ValueError):
            make_workload(fake_env, user_request_size=-1)

    @pytest.mark.parametrize("bad_value", [True, False])
    def test_rejects_bool_user_request_size(self, fake_env, bad_value):
        with pytest.raises(ValueError):
            make_workload(fake_env, user_request_size=bad_value)

    def test_user_request_size_appends_unique_trailing_hashes(self, fake_env):
        workload = make_workload(fake_env, num_documents=4, docs_per_request=4, user_request_size=16)
        first = workload._build_request_hashes()
        second = workload._build_request_hashes()

        prefix_len = workload.system_prompt_size + workload.docs_per_request * workload.document_size
        assert first[:prefix_len] == second[:prefix_len]

        suffix1 = set(first[prefix_len:])
        suffix2 = set(second[prefix_len:])
        assert len(suffix1) == workload.user_request_size
        assert len(suffix2) == workload.user_request_size
        assert suffix1.isdisjoint(suffix2)

        sys_hashes = set(workload._system_prompt_hashes)
        doc_hashes = set().union(*workload._doc_hash_table.values())
        assert suffix1.isdisjoint(sys_hashes)
        assert suffix2.isdisjoint(sys_hashes)
        assert suffix1.isdisjoint(doc_hashes)
        assert suffix2.isdisjoint(doc_hashes)

        lazy_workload = make_workload(fake_env, num_documents=6, docs_per_request=2, user_request_size=16)
        req_hashes = lazy_workload._build_request_hashes()
        lazy_prefix_len = (
            lazy_workload.system_prompt_size + lazy_workload.docs_per_request * lazy_workload.document_size
        )
        req_suffix = set(req_hashes[lazy_prefix_len:])
        all_doc_hashes = set()
        for doc_idx in range(lazy_workload.num_documents):
            all_doc_hashes.update(lazy_workload._get_or_create_doc_hashes(doc_idx))
        assert req_suffix.isdisjoint(all_doc_hashes)
        assert req_suffix.isdisjoint(lazy_workload._system_prompt_hashes)

    def test_generate_requests_sets_input_length_with_user_request_size(self, fake_env):
        workload = make_workload(fake_env, total_requests=2, user_request_size=16)
        submitted = []

        class FakeQueue:
            def put(self, request):
                submitted.append(request)
                return fake_env.simpy_env.event().succeed()

        workload.req_router = type("R", (), {"input_queue": FakeQueue()})()
        fake_env.simpy_env.process(workload.generate_requests())
        fake_env.simpy_env.run()

        expected_len = (
            workload.system_prompt_size
            + workload.docs_per_request * workload.document_size
            + workload.user_request_size
        )
        assert len(submitted) == 2
        assert all(r.input_length == expected_len for r in submitted)
        assert all(len(r.hash_ids) == expected_len for r in submitted)
