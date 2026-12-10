# Environment (recorded 2026-12-10)
- GPU: 1x 40 GB MIG slice of an H100 80GB (MIG GI 2).
- Python 3.12.3, system torch 2.14.0a0 (NVIDIA build), venv `.venv` with --system-site-packages.
- transformers 5.27.0, huggingface_hub 2.6.0, accelerate (latest).
- Official Coconut code cloned to third_party/coconut at commit 27273cb (not committed; re-clone with
  `git clone https://github.com/facebookresearch/coconut.git third_party/coconut`).
- T5Gemma checkpoints are gated on HF; token via `hf auth login`.
