# FriendLLM-28M (`FriendLLMV42`)

A 28.89M-parameter (`28,898,338`) decoder-only Transformer trained from random initialization for short English and Romanized Hindi (Hinglish) friend chat, with Layer-4 emotion/affect probing, clamped mid-layer FiLM conditioning, a PyTorch runtime, an INT8 ONNX exporter, and a zero-backend browser demo.

- Weights (Hugging Face): https://huggingface.co/ashishchoudharycodes/friend-llm-28m
- Live browser demo (GitHub Pages): https://ashishchoudharycodes.github.io/friend-llm/
- Source repository (GitHub): https://github.com/ashishchoudharycodes/friend-llm

## Architecture

| Component | Specification |
| --- | --- |
| Parameters | 28,898,338 (28.89M unique, tied `tok_emb` / `lm_head`) |
| Layers | 8 (`layers[0..3]` encoder half, `layers[4..7]` conditioned half) |
| Hidden size (`d_model`) | 512 |
| Attention | GQA: 8 Q heads, 2 KV heads (`head_dim=64`) |
| FFN | SwiGLU, `hidden=1408`, no bias |
| Normalization | RMSNorm (`eps=1e-6`) |
| Positional encoding | Interleaved RoPE (`theta=10000`, `max_seq_len=1024`) |
| Vocabulary | 12,288 pruned spoken BPE tokens (73 control slots + 12,160 word/subword/byte slots) |
| Emotion head | `aux_emotion_head`: `Linear(512 -> 34)` on `mid_norm(Layer 4)` at `[friend]` token |
| Conditioning | Clamped mid-layer FiLM: `x * (1 + 0.25 * tanh(scale)) + 0.25 * tanh(shift)` |
| Artifacts | `friend_llm_28m_final_fp16.pt` (70.4 MB FP16), `friend_llm_int8.onnx` (38.09 MB QUInt8; aux/FiLM in FP32) |

## Inference Pipeline

```text
user message + last 3 turns + [gender, bond, gap]
    -> PrunedSpokenTokenizer (char + UTF-8 byte fallback)
    -> ConversationMemory (ASK_NAME_RE checked before NAME_PATTERNS; language stickiness)
    -> neutral-bond probe ([bond:4]) -> layers[0..3] -> mid_norm -> aux_emotion_head
       -> 34-dim vector (27 GoEmotions sigmoid + valence tanh + 6 affect dims sigmoid)
    -> real-bond prefix ([bond:b]) -> layers[0..3] -> clamped FiLM -> layers[4..7] -> norm -> lm_head
    -> Best-of-N sampling (temps 0.52..0.72, top_k=35, top_p=0.85, local rep=1.12, cross-turn=1.10)
    -> reranker (gender lock, farewell guard, mood clash, drama nouns, repeat guards, lang match, length)
```

## Training Stages

Trained from random initialization on a single NVIDIA T4.

| Stage | Data / Method | Val Reply CE | Aux BCE | Affect MAE |
| --- | --- | --- | --- | --- |
| Stage 1 | TinyStories + DailyDialog (zero-shot) | 4.225 | - | - |
| Stage 1.5 | 20.0M-token bridge: EmpatheticDialogues, SODA, Hinglish-1M (zero-shot) | 3.820 | - | - |
| Stage 2 v4.2 | 1,867 labeled dialogues + Mid-Layer FiLM + Top-32 KL | 2.993 | 0.327 | 0.109 |
| Stage 2 v5.1 (released) | 1,867 labeled + 1,800 masked-aux everyday dialogues + 114 small-talk anchors | 3.030 | 0.320 | 0.106 |

## Local Python Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt
```

Download the FP16 checkpoint from Hugging Face:

```powershell
.\.venv\Scripts\python.exe -c "from huggingface_hub import hf_hub_download; hf_hub_download('ashishchoudharycodes/friend-llm-28m', 'friend_llm_28m_final_fp16.pt', local_dir='.')"
```

Run tests, 10-turn replay, or the Gradio UI:

```powershell
.\.venv\Scripts\pytest.exe -v -s
.\.venv\Scripts\python.exe test_model.py --replay-only
.\.venv\Scripts\python.exe app.py --host 127.0.0.1 --port 7860
```

## ONNX Export and Browser Demo

```powershell
.\.venv\Scripts\python.exe -m pip install --no-cache-dir onnx onnxruntime ruff
.\.venv\Scripts\python.exe scripts\export_onnx.py
python -m http.server 8000 --directory web
```

Open `http://127.0.0.1:8000`. On `localhost`/`127.0.0.1`, the browser client loads from `./models`; on GitHub Pages, it fetches from `https://huggingface.co/ashishchoudharycodes/friend-llm-28m/resolve/main` with Cache API persistence. On `wasm`, Best-of-N defaults to `2` with `maxNew=36`, active-only batching, and early stopping once `min(2, N)` candidates finish at `step >= 16`; on `webgpu`, Best-of-N defaults to `4`.

## Repository Layout

- `model_runtime.py`: `FriendLLMV42`, `PrunedSpokenTokenizer`, `ConversationMemory`, `FriendChatSession`.
- `app.py`: Local Gradio 6 console with live telemetry and Layer-4 FiLM toggle.
- `test_model.py`: Evaluation suite and 10-turn replay (`pytest` and CLI).
- `scripts/export_onnx.py`: ONNX opset-17 export, dynamic QUInt8 quantization (FP32 aux/FiLM), parity verification, tokenizer export.
- `web/`: Zero-backend `onnxruntime-web` + `@huggingface/transformers` browser client.
- `MODEL_CARD.md`: Detailed technical model card.
- `CONTRIBUTING.md`: Contribution and verification guidelines.

## Limitations

- Small capacity (28.89M): weak factual recall, math, reasoning, and multi-hop instructions.
- Romanized script only (English and Romanized Hindi); Devanagari input is not well supported by the training distribution.
- Name memory is handled by the deterministic `ConversationMemory` runtime layer, not parametric model recall.
- No RLHF or safety alignment was performed; outputs rely on lightweight heuristic reranking guards.
- History is capped to the last 3 turns to limit state drift and farewell collapse.
- The browser client runs a non-KV-cached ONNX graph for WebGPU/WASM portability, so CPU WASM latency is higher than the KV-cached PyTorch runtime.

## License

MIT License. Copyright (c) 2026 Ashish Choudhary. See [LICENSE](LICENSE).
