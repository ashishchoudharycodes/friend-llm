"""Export FriendLLMV42 to dynamically quantized INT8 (QUInt8) ONNX for browser inference.

Outputs:
    web/models/friend_llm_int8.onnx
    web/models/base_tokenizer/
    web/models/vocab_map.json
"""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_runtime import DEFAULT_CHECKPOINT_PATH, FriendLLMV42, load_checkpoint_bundle  # noqa: E402


class FriendLLMV42OnnxWrapper(nn.Module):
    """Single-graph ONNX wrapper using standard matmul, expand/reshape GQA, and causal mask buffer."""

    def __init__(self, model: FriendLLMV42):
        super().__init__()
        self.model = model
        self.d_model = model.d_model
        self.n_heads = model.n_heads
        self.n_kv_heads = model.n_kv_heads
        self.n_rep = model.n_heads // model.n_kv_heads
        self.head_dim = model.head_dim
        self.mid_layer = model.mid_layer
        self.inv_sqrt_d = float(self.head_dim ** -0.5)

        max_seq = model.max_seq_len
        self.register_buffer("rope_cos", model.rope_cos.float().clone(), persistent=False)
        self.register_buffer("rope_sin", model.rope_sin.float().clone(), persistent=False)

        mask = torch.triu(
            torch.full((max_seq, max_seq), -1e4, dtype=torch.float32),
            diagonal=1,
        )
        self.register_buffer("causal_mask", mask[None, None, :, :], persistent=False)

    def _rmsnorm(self, x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        rms = torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps)
        return x * rms * weight

    def _rope(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, bsz: int, heads: int, seq_len: int) -> torch.Tensor:
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        out_even = x_even * cos - x_odd * sin
        out_odd = x_even * sin + x_odd * cos
        return torch.stack((out_even, out_odd), dim=-1).reshape(bsz, heads, seq_len, self.head_dim)

    def _block(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: torch.Tensor,
        bsz: int,
        seq_len: int,
    ) -> torch.Tensor:
        h = self._rmsnorm(x, layer.attn_norm.weight, layer.attn_norm.eps)

        q = layer.attn.wq(h).reshape(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = layer.attn.wk(h).reshape(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = layer.attn.wv(h).reshape(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = self._rope(q, cos, sin, bsz, self.n_heads, seq_len)
        k = self._rope(k, cos, sin, bsz, self.n_kv_heads, seq_len)

        if self.n_rep > 1:
            k = k.unsqueeze(2).expand(bsz, self.n_kv_heads, self.n_rep, seq_len, self.head_dim).reshape(
                bsz, self.n_heads, seq_len, self.head_dim
            )
            v = v.unsqueeze(2).expand(bsz, self.n_kv_heads, self.n_rep, seq_len, self.head_dim).reshape(
                bsz, self.n_heads, seq_len, self.head_dim
            )

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.inv_sqrt_d + mask
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, seq_len, self.d_model)
        x = x + layer.attn.wo(out)

        hf = self._rmsnorm(x, layer.ffn_norm.weight, layer.ffn_norm.eps)
        gate = layer.ffn.w_gate(hf)
        up = layer.ffn.w_up(hf)
        x = x + layer.ffn.w_down((gate * torch.sigmoid(gate)) * up)
        return x

    def forward(
        self,
        input_ids: torch.Tensor,
        emo_vec: torch.Tensor,
        film_scale: torch.Tensor,
    ):
        bsz = input_ids.shape[0]
        seq_len = input_ids.shape[1]

        cos = self.rope_cos[:, :, :seq_len, :]
        sin = self.rope_sin[:, :, :seq_len, :]
        mask = self.causal_mask[:, :, :seq_len, :seq_len]

        x = self.model.tok_emb(input_ids)
        for i in range(self.mid_layer):
            x = self._block(self.model.layers[i], x, cos, sin, mask, bsz, seq_len)

        # Probe emotion from mid_norm at [friend] token (index -2).
        h_mid = self._rmsnorm(x, self.model.mid_norm.weight, self.model.mid_norm.eps)
        aux_raw = self.model.aux_emotion_head(h_mid[:, -2, :])
        aux_emo_vec = torch.cat(
            [
                torch.sigmoid(aux_raw[:, :27]),
                torch.tanh(aux_raw[:, 27:28]),
                torch.sigmoid(aux_raw[:, 28:34]),
            ],
            dim=-1,
        )

        # Mid-layer FiLM modulated by scalar film_scale ([0.0] for probe, [1.0] for generation).
        fb = self.model.emo_feedback(emo_vec)
        scale = fb[:, : self.d_model]
        shift = fb[:, self.d_model :]
        g = 0.25 * film_scale.reshape(1, 1, 1)
        x = x * (1.0 + g * torch.tanh(scale.unsqueeze(1))) + g * torch.tanh(shift.unsqueeze(1))

        for i in range(self.mid_layer, self.model.n_layers):
            x = self._block(self.model.layers[i], x, cos, sin, mask, bsz, seq_len)

        h_final = self._rmsnorm(x, self.model.norm.weight, self.model.norm.eps)
        last_logits = self.model.lm_head(h_final[:, -1, :])
        return last_logits, aux_emo_vec


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    denom = np.linalg.norm(af) * np.linalg.norm(bf)
    if denom == 0.0:
        return 1.0
    return float(np.dot(af, bf) / denom)


def _find_excluded_nodes(onnx_path: Path) -> List[str]:
    proto = onnx.load(str(onnx_path))
    excluded: List[str] = []
    for node in proto.graph.node:
        if node.op_type in ("MatMul", "Gemm"):
            if "aux_emotion_head" in node.name or "emo_feedback" in node.name:
                excluded.append(node.name)
    return excluded


def export_all(
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
    out_dir: Path = ROOT / "web" / "models",
) -> Dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / "_tmp_friend_llm_fp32.onnx"
    int8_path = out_dir / "friend_llm_int8.onnx"
    tok_dir = out_dir / "base_tokenizer"
    vocab_path = out_dir / "vocab_map.json"

    model, tok, meta = load_checkpoint_bundle(checkpoint_path, device="cpu")
    model.float().eval()
    wrapper = FriendLLMV42OnnxWrapper(model).float().eval()

    dummy_ids = torch.tensor([[1, 9, 70, 17, 19, 10, 3, 200, 201, 4, 70, 202]], dtype=torch.long)
    dummy_emo = torch.zeros((1, 34), dtype=torch.float32)
    dummy_scale = torch.tensor([1.0], dtype=torch.float32)

    export_kwargs = dict(
        input_names=["input_ids", "emo_vec", "film_scale"],
        output_names=["last_logits", "aux_emo_vec"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq_len"},
            "emo_vec": {0: "batch"},
            "last_logits": {0: "batch"},
            "aux_emo_vec": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(wrapper, (dummy_ids, dummy_emo, dummy_scale), str(fp32_path), **export_kwargs)

    # Check node names so aux_emotion_head and emo_feedback stay in FP32.
    excluded_nodes = _find_excluded_nodes(fp32_path)
    print(f"FP32 ONNX size: {fp32_path.stat().st_size / (1024 * 1024):.2f} MB")
    print(f"Excluding from INT8 quantization: {excluded_nodes}")

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
        nodes_to_exclude=excluded_nodes,
    )

    # Verify parity across two lengths and both film_scale values.
    sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    test_cases = [
        ([1, 9, 70, 17, 19, 10, 3] + tok.encode_text("tu abhi kya kar raha hai?") + [4, 70], 0.0),
        ([1, 9, 70, 17, 19, 10, 3] + tok.encode_text("yaar aaj ka din bahut bakwaas gaya, mood off hai") + [4, 70], 1.0),
        ([1, 9, 71, 18, 22, 10, 3] + tok.encode_text("OMG I finally got the job! Best day ever!") + [4, 71], 1.0),
    ]

    cos_sims: List[float] = []
    emo_max_errs: List[float] = []
    with torch.inference_mode():
        for ids_list, fs_val in test_cases:
            ids_t = torch.tensor([ids_list], dtype=torch.long)
            probe_emo, _ = model.probe_emotion(ids_t, token_pos=-2)
            pt_logits = model(ids_t, fixed_emo_vec=probe_emo, film_scale=fs_val)[:, -1, :].numpy()
            pt_emo = probe_emo.numpy()

            ort_logits, ort_emo = sess_int8.run(
                None,
                {
                    "input_ids": np.array([ids_list], dtype=np.int64),
                    "emo_vec": pt_emo.astype(np.float32),
                    "film_scale": np.array([fs_val], dtype=np.float32),
                },
            )
            cos_sims.append(_cosine_similarity(pt_logits, ort_logits))
            emo_max_errs.append(float(np.max(np.abs(pt_emo - ort_emo))))

    # Remove intermediate FP32 ONNX artifact after parity verification.
    if fp32_path.exists():
        fp32_path.unlink()

    # Export base tokenizer and vocab map.
    tok_dir.mkdir(parents=True, exist_ok=True)
    tok.base.save_pretrained(str(tok_dir))

    vocab_map = {
        "vocab_size": tok.vocab_size,
        "max_seq_len": meta["cfg"]["max_seq_len"],
        "s2t": tok.s2t,
        "special_tokens": tok.special_tokens,
        "nl_token_ids": tok.newline_token_ids_list,
        "byte2s": {str(k): int(v) for k, v in sorted(tok.byte2sid.items())},
        "common_token_ids": sorted(tok.common_token_ids),
        "jsonl_27": meta["jsonl_27"],
        "affect_7_names": meta["affect_7_names"],
    }
    vocab_path.write_text(json.dumps(vocab_map, separators=(",", ":")), encoding="utf-8")

    # Report sizes
    tok_bytes = sum(p.stat().st_size for p in tok_dir.rglob("*") if p.is_file())
    summary = {
        "int8_onnx_mb": round(int8_path.stat().st_size / (1024 * 1024), 2),
        "vocab_map_mb": round(vocab_path.stat().st_size / (1024 * 1024), 3),
        "base_tokenizer_mb": round(tok_bytes / (1024 * 1024), 2),
        "excluded_nodes": excluded_nodes,
        "min_logit_cosine_sim": round(min(cos_sims), 6),
        "mean_logit_cosine_sim": round(sum(cos_sims) / len(cos_sims), 6),
        "max_emo_abs_err": round(max(emo_max_errs), 6),
        "per_case_cosine_sim": [round(x, 6) for x in cos_sims],
        "per_case_emo_max_err": [round(x, 6) for x in emo_max_errs],
    }

    print("\n=== ONNX INT8 Export Summary ===")
    print(f"web/models/friend_llm_int8.onnx : {summary['int8_onnx_mb']:.2f} MB")
    print(f"web/models/vocab_map.json       : {summary['vocab_map_mb']:.3f} MB")
    print(f"web/models/base_tokenizer/      : {summary['base_tokenizer_mb']:.2f} MB")
    print(f"Excluded FP32 nodes             : {excluded_nodes}")
    print(f"Logit cosine sim (per case)     : {summary['per_case_cosine_sim']}")
    print(f"Emotion max abs err (per case)  : {summary['per_case_emo_max_err']}")
    print(f"Min logit cosine sim            : {summary['min_logit_cosine_sim']:.6f}")
    print(f"Max emotion abs err             : {summary['max_emo_abs_err']:.6f}")
    return summary


if __name__ == "__main__":
    export_all()
