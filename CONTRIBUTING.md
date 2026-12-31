# Contributing

Contributions to runtime code, tests, ONNX export tooling, and the browser demo are welcome.

## Local Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-cache-dir onnx onnxruntime ruff
```

## Download Checkpoint

Do not commit weights to git. Download the checkpoint locally from Hugging Face:

```powershell
.\.venv\Scripts\python.exe -c "from huggingface_hub import hf_hub_download; hf_hub_download('ashishchoudharycodes/friend-llm-28m', 'friend_llm_28m_final_fp16.pt', local_dir='.')"
```

## Checks Before Opening a PR

1. Run lint:
   ```powershell
   .\.venv\Scripts\ruff.exe check .
   ```
2. Run the evaluation and unit test suite:
   ```powershell
   .\.venv\Scripts\pytest.exe -v -s
   ```
3. If modifying `FriendLLMV42` or `scripts/export_onnx.py`, re-run the exporter and verify PyTorch FP32 vs ONNX INT8 parity (logit cosine similarity and emotion head max absolute error):
   ```powershell
   .\.venv\Scripts\python.exe scripts\export_onnx.py
   ```
4. Keep binary model artifacts (`*.pt`, `*.onnx`, `web/models/`) out of git commits.
5. Keep documentation concise and factual.
