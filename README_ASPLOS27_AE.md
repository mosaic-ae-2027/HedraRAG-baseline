# HedraRAG — ASPLOS '27 AE Setup Guide (`ASPLOS27-AE` Branch)

This branch adapts [HedraRAG_AE](https://github.com/Leo9660/HedraRAG_AE) (SOSP '25) for the **Mosaic (ASPLOS '27)** Artifact Evaluation. It preserves the upstream HedraRAG codebase and adds:

1. **FAISS Editable-Install Fix (`Install.sh`, `faiss/install.sh`)**: Fixes the PEP 660 editable install issue for the customized FAISS 1.9.0 Python bindings (`python setup.py develop`).
2. **Configurable HTTP Retrieval Server (`HedraRAG/heterag/retriever/retrieval_server.py`, `retrieval_launch.sh`)**: Exposes HedraRAG retrieval over HTTP for agent trace replay with configurable `--spec_total_size` (default `8`) and environment-variable path overrides.

> **Scope note (single-GPU baseline)**: As noted in Mosaic Sec. 9.1, upstream HedraRAG is evaluated on the single-GPU RTX 4090 testbed because its co-located serving runtime does not support multi-GPU tensor-parallel deployments.

---

## 1. Prerequisites

- **OS**: Linux x86_64 (tested on Ubuntu 22.04 / 24.04 LTS)
- **GPU**: Single NVIDIA GPU with CUDA 12.x (e.g., RTX 4090 24 GB or A800 80 GB)
- **Conda**: Miniconda or Anaconda
- **Build Toolchain**: GCC/G++, CMake >= 3.24, NVCC 12.x, SWIG 4.3.0, Intel MKL

---

## 2. Clone the Repository

```bash
git clone -b ASPLOS27-AE https://github.com/mosaic-ae-2027/HedraRAG-baseline.git HedraRAG_AE
cd HedraRAG_AE
```

---

## 3. Environment Setup

### Option A: `uv` + Mosaic `envs/faiss` Python 3.12 (Recommended for Mosaic ASPLOS '27 AE)

When running via Mosaic's `ae/main_exp/run_search_r1_4090.sh --system hedrarag`, compile HedraRAG's customized FAISS C++/SWIG bindings directly against the `uv`-managed `${AE_BOX_ROOT}/envs/faiss/bin/python` runtime (no Conda required):

```bash
export AE_BOX_ROOT="${AE_BOX_ROOT:-/opt/mosaic-ae}"
cmake -B faiss/build faiss \
  -DCMAKE_BUILD_TYPE=Release -DFAISS_ENABLE_GPU=OFF -DFAISS_ENABLE_PYTHON=ON \
  -DFAISS_OPT_LEVEL=avx2 -DPython_EXECUTABLE="${AE_BOX_ROOT}/envs/faiss/bin/python"
make -C faiss/build -j"$(nproc)" faiss faiss_avx2 swigfaiss
```

### Option B: Standalone Conda Environment (Upstream Python 3.9)

#### 3.1 Create Conda Environment (Python 3.9)

```bash
conda create -n hedrarag python=3.9 -y
conda activate hedrarag
```

### 3.2 Install System, Conda, and Python Dependencies

```bash
# System build tools (if not already installed)
sudo apt-get update && sudo apt-get install -y python3-dev cmake git

# Conda native dependencies for modified FAISS
conda install -c conda-forge swig=4.3.0 gflags -y
conda install mkl mkl-devel -y

# Python packages (exact tested versions)
pip install -r requirement.txt
pip install fastapi uvicorn transformers==4.57.3
```

Tested package versions in the `hedrarag` environment:
- `python==3.9.23`, `torch==2.5.1`, `vllm==0.6.6`, `datasets==3.6.0`
- `transformers==4.57.3`, `numpy==1.26.4`, `fastapi==0.127.0`, `uvicorn==0.39.0`

### 3.3 Build Modified FAISS & Install HedraRAG

```bash
bash Install.sh
```

This script compiles the customized FAISS 1.9.0 library under `faiss/`, installs the SWIG Python bindings via `cd faiss/build/faiss/python && python setup.py develop` (avoiding PEP 660 import errors), and installs `HedraRAG` in editable mode (`pip install -e ./HedraRAG`).

### 3.4 Verify Installation

```bash
export PYTHONPATH="$(pwd)/HedraRAG${PYTHONPATH:+:${PYTHONPATH}}"
python -c "import faiss, torch, heterag; print('faiss:', getattr(faiss, '__version__', '1.9.0'), 'CUDA:', torch.cuda.is_available())"
```

---

## 4. Data & Model Staging

Download the retrieval assets from Hugging Face (`mosaic-ae-2027/Mosaic-AE-Data`):

- **FAISS Index**: `e5_IVF4096,Flat.index` (reassembled from `wiki-25-corpus/wiki-25_IVF4096,Flat.tar.gz.{0..7}`)
- **Corpus**: `wiki-25-corpus/wiki-25-chunk-256.jsonl`
- **Embedding Model**: `intfloat/multilingual-e5-large`

---

## 5. Launch the Retrieval Server & Smoke Test

Export your local paths and launch the HedraRAG HTTP retrieval server:

```bash
export HEDRARAG_DATA_DIR="/path/to/wiki-25-corpus"
export RETRIEVER_MODEL="/path/to/multilingual-e5-large"
export CUDA_VISIBLE_DEVICES=0
export PORT=8080
export NPROBE=128
export NPROBE_MINIBATCH=32
export SPEC_TOTAL_SIZE=8
export TOPK=3

bash retrieval_launch.sh
```

Once the index and corpus finish loading, verify with a quick search request:

```bash
curl -s http://127.0.0.1:${PORT}/retrieve \
  -H "Content-Type: application/json" \
  -d '{"queries": ["What is the capital of France?"], "topk": 3}' | head -c 400
```

> **Note on Mosaic unified evaluation**: When reproducing Mosaic Fig. 8 / Fig. 10 using the main Mosaic repository's unified FAISS runner (`scripts/1-launch_faiss.sh --strategy heterag --placement largest`), keep `FASTPATH_ENABLED=false` (the default for `--strategy heterag`) so HedraRAG is evaluated cleanly without Mosaic's custom C++ hybrid fast-path extensions.

---

## License & Attribution

Upstream HedraRAG (SOSP '25, https://github.com/Leo9660/HedraRAG_AE) source files remain subject to their original authors' copyright and upstream licensing terms (including bundled third-party licenses such as `faiss/LICENSE`). Only the ASPLOS '27 Artifact Evaluation adaptation scripts and compatibility patches added on the `ASPLOS27-AE` branch are licensed under the Apache License, Version 2.0.
