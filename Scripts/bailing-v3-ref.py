# Usage: MLX_LM_SRC=~/src/mlx-lm python Scripts/bailing-v3-ref.py /tmp/bv3 && BAILING_V3_FIXTURE=/tmp/bv3 ./build.sh test --filter BailingMoeV3Tests
"""Tiny random Bailing V3 (Ling 3.x) parity fixture for the Swift port.

Writes config.json + model.safetensors (torch-layout keys: kv_b_proj, per-expert
weights, KDA dense, [C,1,K] convs) and ref.safetensors with logits for a prefill
of 7 tokens followed by 3 single-token decode steps.
"""
import json, sys, os
# MLX_LM_SRC: checkout of ml-explore/mlx-lm main (needs models/bailing_moe_v3).
sys.path.insert(0, os.environ.get("MLX_LM_SRC", "."))
import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.models.bailing_moe_v3 import Model, ModelArgs
import mlx_lm.models.bailing_moe_v3.layers as L

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
cfg = dict(
    model_type="bailing_hybrid", architectures=["BailingMoeV3ForCausalLM"],
    vocab_size=256, hidden_size=128, intermediate_size=192, moe_intermediate_size=64,
    moe_shared_expert_intermediate_size=64, num_hidden_layers=7, num_attention_heads=4,
    num_key_value_heads=4, num_experts=16, num_experts_per_tok=4, num_shared_experts=1,
    first_k_dense_replace=2, n_group=4, topk_group=2, routed_scaling_factor=2.5,
    layer_group_size=3, head_dim=32, q_lora_rank=None, kv_lora_rank=64,
    qk_nope_head_dim=32, qk_rope_head_dim=16, v_head_dim=32, short_conv_kernel_size=4,
    kda_lower_bound=-5.0, kda_safe_gate=True, no_kda_lora=True, rms_norm_eps=1e-6,
    rope_theta=6000000.0, max_position_embeddings=4096, rope_interleave=True,
    tie_word_embeddings=False,
    expert_swiglu_limit_list=[0, 0, 0, 0, 0, 0.05, 0.05],
    share_expert_swiglu_limit_list=[0, 0, 0, 0, 0.05, 0.05, 0.05],
)
json.dump(cfg, open(f"{out}/config.json", "w"), indent=1)

mx.random.seed(0)
args = ModelArgs.from_dict(cfg)
model = Model(args)
params = dict(tree_flatten(model.parameters()))
params = {k: (mx.random.normal(v.shape) * 0.08).astype(mx.float32) for k, v in params.items()}
for k in params:
    if k.endswith("norm.weight") or k.endswith("layernorm.weight"):
        params[k] = 1.0 + params[k]
    if k.endswith("A_log"):
        params[k] = mx.random.uniform(-1, 1, params[k].shape)
model.load_weights(list(params.items()))

# Clamp: reference clamps per hermitdave bailing_hybrid.py / HF.
def clamped(limit):
    def f(x, gate):  # SwitchGLU activation signature (x_up, x_gate)
        return mx.minimum(L.nn.silu(gate), limit) * mx.clip(x, -limit, limit)
    return f
class CA(L.nn.Module):
    def __init__(s, lim): super().__init__(); s.lim = lim
    def __call__(s, x, gate): return clamped(s.lim)(x, gate)
class CM(L.nn.Module):
    def __init__(s, inner, lim):
        super().__init__(); s.gate_proj, s.up_proj, s.down_proj, s.lim = inner.gate_proj, inner.up_proj, inner.down_proj, lim
    def __call__(s, x):
        return s.down_proj(mx.minimum(L.nn.silu(s.gate_proj(x)), s.lim) * mx.clip(s.up_proj(x), -s.lim, s.lim))
for i, layer in enumerate(model.layers):
    e, sh = cfg["expert_swiglu_limit_list"][i], cfg["share_expert_swiglu_limit_list"][i]
    if hasattr(layer.mlp, "switch_mlp"):
        if e: layer.mlp.switch_mlp.activation = CA(e)
        if sh: layer.mlp.shared_experts = CM(layer.mlp.shared_experts, sh)
    elif sh:
        layer.mlp = CM(layer.mlp, sh)

tokens = mx.array([[3, 17, 200, 45, 9, 128, 77]])
cache = model.make_cache()
logits = [model(tokens, cache=cache)[0]]
for t in [11, 250, 5]:
    logits.append(model(mx.array([[t]]), cache=cache)[0])
ref = mx.concatenate(logits, axis=0)
mx.save_safetensors(f"{out}/ref.safetensors", {"logits": ref, "tokens": mx.array([3, 17, 200, 45, 9, 128, 77, 11, 250, 5], dtype=mx.int32)})

# Re-export in torch / teejer layout so the Swift sanitize path is exercised.
H, nope = cfg["num_attention_heads"], cfg["qk_nope_head_dim"]
w = {}
for k, v in params.items():
    if ".embed_q." in k or ".unembed_out." in k:
        continue
    if ".switch_mlp." in k:
        pre, rest = k.split(".switch_mlp.")
        for e in range(v.shape[0]):
            w[f"{pre}.experts.{e}.{rest}"] = v[e]
        continue
    if "_conv1d.weight" in k:
        w[k] = v.swapaxes(1, 2)  # MLX [C,K,1] -> torch [C,1,K]
        continue
    li = int(k.split(".")[2]) if k.startswith("model.layers.") else -1
    if li >= 0 and model.layers[li].is_linear and ".attention.o_proj." in k:
        w[k.replace(".o_proj.", ".dense.")] = v
        continue
    w[k] = v
for i, layer in enumerate(model.layers):
    if layer.is_linear:
        continue
    p = f"model.layers.{i}.attention"
    wk = params[f"{p}.embed_q.weight"].swapaxes(-1, -2)  # [H, nope, r]
    wv = params[f"{p}.unembed_out.weight"]               # [H, v, r]
    w[f"{p}.kv_b_proj.weight"] = mx.concatenate([wk, wv], axis=1).reshape(-1, wk.shape[-1])
w["model.layers.7.eh_proj.weight"] = mx.zeros((4, 4))  # MTP head, must be dropped
mx.save_safetensors(f"{out}/model.safetensors", {k: v.astype(mx.bfloat16) if False else v for k, v in w.items()})
print("saved", len(w), "tensors; ref", ref.shape, "argmax", ref.argmax(-1).tolist())
