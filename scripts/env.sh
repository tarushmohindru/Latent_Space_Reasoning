# Source before any run: venv + include path so Triton (used by torch native ops) can compile its CUDA driver shim.
source /root/latent_research/.venv/bin/activate
export CPATH=/usr/local/cuda/targets/x86_64-linux/include${CPATH:+:$CPATH}
export PYTHONWARNINGS=ignore
export TOKENIZERS_PARALLELISM=false
export TRITON_PTXAS_PATH=/usr/local/cuda-13.4/bin/ptxas
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
