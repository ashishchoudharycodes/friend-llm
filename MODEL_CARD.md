# Model Card: FriendLLM-28M (`FriendLLMV42`)

- Author: Ashish Choudhary
- GitHub: https://github.com/ashishchoudharycodes/friend-llm
- Hugging Face: https://huggingface.co/ashishchoudharycodes/friend-llm-28m
- Browser Demo: https://ashishchoudharycodes.github.io/friend-llm/
- License: MIT

## Overview

FriendLLM-28M (`FriendLLMV42`) is a 28,898,338-parameter (28.89M) decoder-only Transformer trained from random initialization on a single NVIDIA T4 for short spoken-style English and Romanized Hindi (Hinglish) chat. It combines a mid-layer 34-dimensional emotion/affect head at Layer 4 with clamped mid-layer FiLM conditioning into Layers 4-7.

## Architecture

| Parameter | Value |
| --- | --- |
| Unique parameters | 28,898,338 (28.89M) |
| Embedding tying | `lm_head.weight = tok_emb.weight` |
| Layers | 8 |
| `d_model` | 512 |
| Attention | GQA, 8 Q heads / 2 KV heads (`head_dim=64`) |
| FFN | SwiGLU, `hidden=1408`, no bias |
| Normalization | RMSNorm (`eps=1e-6`) |
| Positional encoding | Interleaved RoPE (`theta=10000`, `max_seq_len=1024`) |
| Vocabulary | 12,288 pruned spoken BPE tokens (73 control slots + 12,160 word/subword/byte slots) |
| Base tokenizer | `Qwen/Qwen3-4B-Base` mapped via `s2t` with char and UTF-8 byte fallback |
| `aux_emotion_head` | `Linear(512 -> 34)` reading `mid_norm(Layer 4)` at `[friend]` (index `-2`) |
| `emo_feedback` | `Linear(34 -> 1024)` applied as clamped FiLM: `x * (1 + 0.25 * tanh(scale)) + 0.25 * tanh(shift)` |

### 34-Dim Emotion & Affect Schema

- `0..26` (sigmoid): 27 GoEmotions probabilities (`admiration` through `surprise`).
- `27` (tanh): `valence` in `[-1, 1]`.
- `28..33` (sigmoid): `arousal`, `dominance`, `intensity`, `empathy_need`, `playfulness`, `warmth`.

## Prompt Format

```text
<bos> [ctx] [gender:{male|female|any}] [bond:{1..5}] [gap:{now|mins|hrs|days}] [/ctx]
[user] <turn_1> [friend] [gender:{g}] <reply_1> <eos>
...
[user] <current_turn> [friend] [gender:{g}]
```

Inputs are cleaned before tokenization (curly quotes/dashes normalized, 2+ letter ALL-CAPS words lowercased, 3+ repeated letters collapsed to 2).

## Artifacts

| File | Size | Precision / Notes |
| --- | --- | --- |
| `friend_llm_28m_final_fp16.pt` | 70.4 MB | FP16 PyTorch checkpoint (`stage2_v51_masked_aux_midfilm`) |
| `friend_llm_int8.onnx` | 38.09 MB | Dynamic QUInt8 ONNX (opset 17); `/aux_emotion_head/Gemm` and `/emo_feedback/Gemm` kept in FP32 |
| `vocab_map.json` | 0.071 MB | `s2t`, special tokens, newline/common token IDs, byte fallback table, emotion names |
| `base_tokenizer/` | 10.90 MB | Saved `Qwen/Qwen3-4B-Base` tokenizer files for `@huggingface/transformers` |

## Training Progression (Single NVIDIA T4, From Scratch)

| Stage | Training Setup | Val Reply CE | Aux BCE | Affect MAE |
| --- | --- | --- | --- | --- |
| Stage 1 | TinyStories + DailyDialog (zero-shot) | 4.225 | - | - |
| Stage 1.5 | 20.0M-token bridge: EmpatheticDialogues, SODA, Hinglish-1M (zero-shot) | 3.820 | - | - |
| Stage 2 v4.2 | 1,867 labeled dialogues + Mid-Layer FiLM + Top-32 KL | 2.993 | 0.327 | 0.109 |
| Stage 2 v5.1 (released) | 1,867 labeled + 1,800 masked-aux everyday dialogues + 114 small-talk anchors | 3.030 | 0.320 | 0.106 |

### Why Masked-Aux in Stage 2 v5.1

The 1,800 everyday dialogues added conversational coverage without emotion labels and were aux-masked (`sup_aux=False`) so noisy pseudo-labels would not degrade the Layer-4 probe. The 114 small-talk anchors retained lightweight neutral emotion targets to calibrate calm greetings and short everyday exchanges. As a result, `Aux BCE` improved from `0.327` to `0.320` and `Affect MAE` improved from `0.109` to `0.106` with only a `0.037` CE shift on the labeled validation split.

### Why ONNX Keeps `aux_emotion_head` and `emo_feedback` in FP32

Both layers are small (`512x34` and `34x1024`) and sit directly on the bounded nonlinearity path (`sigmoid`/`tanh` for the emotion readout and `0.25 * tanh` FiLM scaling across Layers 4-7). Dynamic INT8 quantization of those matrices introduces disproportionate step error on bounded affect signals while saving negligible disk size, so `scripts/export_onnx.py` excludes `/aux_emotion_head/Gemm` and `/emo_feedback/Gemm` from quantization.

## Runtime Controls & Guards

- **Neutral-bond probe**: probes emotion using `[bond:4]` and generates with the user-selected `[bond:1..5]`.
- **3-turn rolling window**: caps prompt history to the last 3 turns to limit state drift and farewell collapse.
- **Best-of-N reranking**: defaults to `N=8` (CUDA), `N=4` (CPU PyTorch / WebGPU), `N=2` (browser WASM with `maxNew=36`, active-only batching, and early exit when `min(2, N)` finish at `step >= 16`). Temperatures spread across `[0.52, 0.72]`, `top_k=35`, `top_p=0.85`, local repetition penalty `1.12` (last 28 tokens), cross-turn penalty `1.10` (non-common tokens from last 2 bot replies).
- **Reranking terms**: Hindi gender lock (`-10.0`), unprompted farewell (`-7.0`), bidirectional mood clash (`-6.0`), unprompted drama nouns (`-6.0`), near-duplicate (`-6.0`), cross-turn 2-word bigram repeat (`-4.5`), within-reply trigram repeat (`-3.5`), Hinglish/English match (`+1.25 / -1.25`), short non-greeting reply (`-1.0`), short-prompt verbosity (`-2.0`).
- **Hinglish detection**: strong Roman-Hindi marker set (1+ match triggers Hinglish) or 2+ general Hinglish markers.
- **Deterministic `ConversationMemory`**: checks `ASK_CREATOR_RE`, `ASK_IDENTITY_RE`, and `ASK_BOT_NAME_RE` before `ASK_NAME_RE` and `NAME_PATTERNS` so bot name and developer queries are also answered deterministically without colliding with user-name memory; extracts English/Hinglish introductions or 1-word answers after a bot name question (inheriting prior user language), and resets cleanly on `reset()`.

## Intended vs Out-of-Scope Uses

**Intended:**
- Local experimentation with small-scale bilingual conversational modeling, mid-layer emotion probing, FiLM conditioning, and client-side INT8 ONNX deployment.
- Research demos and educational inspection of GQA + SwiGLU + RoPE architectures from scratch.

**Out of scope:**
- Mental-health therapy, crisis intervention, medical, legal, or financial advice.
- Factual QA, arithmetic, coding, or long-context recall.
- Production deployment requiring safety guarantees (no RLHF or safety alignment was performed).
