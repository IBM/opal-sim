import pytest

from opal.llm_inference.config_loader import UnsupportedModelError, estimate_params


def _base_hybrid_cfg(pattern):
    return {
        "model_type": "nemotron_h",
        "hidden_size": 128,
        "vocab_size": 256,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 1024,
        "torch_dtype": "bfloat16",
        "state_size": 16,
        "conv_kernel": 4,
        "expand": 2,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 64,
        "hybrid_override_pattern": pattern,
    }


@pytest.mark.parametrize(
    "pattern,expected_moe_layers",
    [
        ("MEM*", 1),
        ("MEEM*", 2),
        (["m", "moe", "*"], 1),
    ],
)
def test_estimate_params_accepts_moe_pattern_tokens(pattern, expected_moe_layers):
    est = estimate_params(_base_hybrid_cfg(pattern))
    assert est.moe is not None
    assert est.moe.moe_layers == expected_moe_layers
    assert est.total > est.active > 0


def test_estimate_params_accepts_dense_mlp_pattern_token():
    cfg = _base_hybrid_cfg("M-M*")
    cfg["intermediate_size"] = 256
    cfg.pop("n_routed_experts")
    cfg.pop("num_experts_per_tok")
    cfg.pop("moe_intermediate_size")
    est = estimate_params(cfg)
    assert est.moe is None
    assert est.total == est.active > 0


def test_estimate_params_mixed_dense_and_moe_pattern():
    cfg = _base_hybrid_cfg("M-E*")
    cfg["intermediate_size"] = 256
    est = estimate_params(cfg)
    assert est.moe is not None
    assert est.moe.moe_layers == 1
    assert est.total > est.active > 0


def test_estimate_params_mixed_dense_requires_intermediate_size():
    cfg = _base_hybrid_cfg("M-E*")
    with pytest.raises(UnsupportedModelError):
        estimate_params(cfg)


def test_estimate_params_moe_token_rejects_zero_experts():
    cfg = _base_hybrid_cfg("MEM*")
    cfg["n_routed_experts"] = 0
    with pytest.raises(UnsupportedModelError):
        estimate_params(cfg)
