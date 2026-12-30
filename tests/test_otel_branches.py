# SPDX-License-Identifier: Apache-2.0
"""Closed-loop replay of concurrent agents sharing a session slot."""

import json
from types import SimpleNamespace

import pytest
import simpy

from opal.workloads.otel_tokenizer import OtelTokenizer
from opal.workloads.workload import Otel
from tools.agentic.tokenizer import tokenize_session


def span(name, start):
    return {
        "span_id": name,
        "start_time": f"2026-01-01T00:00:{start:02d}Z",
        "end_time": f"2026-01-01T00:00:{start + 1:02d}Z",
        "attributes": {"gen_ai.input.messages": "[]"},
    }


def replay(params, **durations):
    env = simpy.Environment()
    opal = SimpleNamespace(simpy_env=env, get_fresh_random_variable=lambda: None, are_we_done=lambda: False)
    submitted = {}

    def put(request):
        submitted[request.span_id] = (request.session_id, env.now)
        duration = durations.get(request.span_id, 3)
        env.timeout(duration).callbacks.append(lambda _: request.mark_completed())
        return env.event().succeed()

    router = SimpleNamespace(input_queue=SimpleNamespace(put=put))
    workload = Otel(opal, 0, {"workload_params": params}, router)
    env.process(workload.generate_requests())
    env.run()

    assert workload.is_finished
    assert workload.generated_requests == len(submitted)
    return submitted


@pytest.mark.parametrize("pretokenized", [False, True])
def test_branches_share_session_slot_and_wait_only_for_their_own_turns(tmp_path, monkeypatch, pretokenized):
    sessions = [
        {"trace_id": "first", "spans": [span("first", 0)]},
        {
            "trace_id": "agent",
            "spans": [span("main", 10), span("main2", 12)],
            "branches": [
                {"spans": [span("a2", 14), span("a", 11)]},
                {"spans": [span("b", 11)]},
                {"spans": [{"attributes": {}}]},
            ],
        },
        {"trace_id": "last", "spans": [span("last", 0)]},
    ]
    tokenizer = SimpleNamespace(tokenize_messages=lambda *args, **kwargs: [42])
    if pretokenized:
        sessions = [tokenize_session(tokenizer, session) for session in sessions]
    else:
        monkeypatch.setattr(OtelTokenizer, "__init__", lambda self, name: None)
        monkeypatch.setattr(OtelTokenizer, "tokenize_messages", tokenizer.tokenize_messages)
    trace = tmp_path / "sessions.jsonl"
    trace.write_text("".join(json.dumps(session) + "\n" for session in sessions))
    params = {
        "trace_file": str(trace),
        "pretokenized": pretokenized,
        "tokenizer": "unused",
        "max_concurrent_sessions": 1,
        "multiplier_to_sec": 2,
        "inter_turn_multiplier": 0.5,
    }
    submitted = replay(params, a=6)

    # The agent starts at t=3. Both branches start two seconds later.
    # The last session waits for a2, even though main2 finishes at t=10.
    assert submitted == {
        "first": ("first", 0),
        "main": ("agent", 3),
        "a": ("agent", 5),
        "b": ("agent", 5),
        "main2": ("agent", 7),
        "a2": ("agent", 13),
        "last": ("last", 16),
    }


@pytest.mark.parametrize("branched", [False, True])
def test_single_json_keeps_span_limit_unless_branched(tmp_path, monkeypatch, branched):
    session = {"trace_id": "test", "spans": [span("main", 0), span("second", 1)]}
    if branched:
        session["branches"] = [{"spans": [span("child", 1)]}]
    trace = tmp_path / "session.json"
    trace.write_text(json.dumps(session))
    monkeypatch.setattr(OtelTokenizer, "__init__", lambda self, name: None)
    monkeypatch.setattr(OtelTokenizer, "tokenize_messages", lambda *args, **kwargs: [42])
    params = {"trace_file": str(trace), "tokenizer": "unused", "total_requests": 1}
    submitted = replay(params)
    assert set(submitted) == ({"main", "second", "child"} if branched else {"main"})
