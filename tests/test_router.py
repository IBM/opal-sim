# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

from opal.config.opal_config import OpalConfig
from opal.core.opal import OpalSimulator


def test_least_loaded_dispatches_to_idle_worker(tmp_path, monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parent.parent)
    config = OpalConfig()
    config.initialize("configs/defaults.json")
    cfg = config._config
    cfg["simulation"]["num_workers"] = 2
    cfg["router"]["router_params"]["policy"] = "LeastLoaded"
    stages = cfg["workload"]["stages"][:1]
    cfg["workload"]["stages"] = stages
    # The second request arrives while the first worker is still busy.
    stages[0]["workload_params"].update(total_requests=2, request_rate=10000)

    opal = OpalSimulator.from_config(config=config, output_dir=str(tmp_path))
    opal.run(10)

    assert opal.sim.router.cumulative_finished == 2
    assert list(opal.sim.router._stats_request_allocated_per_worker.values()) == [1, 1]
