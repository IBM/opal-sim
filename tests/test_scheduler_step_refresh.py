# SPDX-License-Identifier: Apache-2.0
"""Regression test: the scheduler refreshes its batch on intermediate steps."""

import copy
import logging
from pathlib import Path

from opal.config.opal_config import OpalConfig
from opal.core.environment import OpalSimulatorEnvironment

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_chunked_prefill_refreshes_budget_and_blocks_on_intermediate_steps(tmp_path):
    logging.disable(logging.CRITICAL)
    base = OpalConfig()
    base.initialize(str(CONFIGS / "defaults.json"))
    cfg = OpalConfig()
    cfg.initialize(str(CONFIGS / "RAG_KVCtiers-HBM.json"))
    cfg._config["model"] = copy.deepcopy(base._config["model"])
    cfg._config["simulation"].update(show_progress=False, num_workers=1)
    cfg._config["worker"]["vllm_params"].update(
        max_num_batched_tokens=2048,
        chunked_prefill=True,
        block_size=16,
        enable_gpu_apc=True,
    )
    cfg._config["workload"]["stages"][0]["workload_params"].update(
        total_requests=2,
        request_rate=0.2,
        num_documents=1,
        docs_per_request=1,
        system_prompt_size=500,
        document_size=2000,
        output_tokens=10,
    )

    env = OpalSimulatorEnvironment(cfg, output_dir=str(tmp_path))
    worker = next(iter(env.router._active_workers.values()))
    steps = []
    original = worker._calculate_batch_time

    def spy(batch):
        t = original(batch)
        steps.append(
            (
                dict(batch.request_tokens),
                [
                    (r.phase.value, r.prompt_processed, r.allocated_blocks)
                    for r in batch.prefill_requests + batch.decode_requests
                ],
            )
        )
        return t

    worker._calculate_batch_time = spy
    env.run(None)

    # Step 2 is an intermediate prefill chunk: the budget must be recomputed
    # from the remaining prompt, not reused from step 1.
    assert list(steps[1][0].values())[0] < 2048
    assert steps[1][1][0][2] > 128
