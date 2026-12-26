#!/bin/bash
# HedraRAG GPU/CPU hybrid retrieval server launcher
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${HEDRARAG_DATA_DIR:-${SCRIPT_DIR}/data/wiki-25-corpus}"
INDEX_FILE="${INDEX_PATH:-${DATA_DIR}/e5_IVF4096,Flat.index}"
CORPUS_FILE="${CORPUS_PATH:-${DATA_DIR}/wiki-25-chunk-256.jsonl}"
RETRIEVER_NAME="${RETRIEVER_NAME:-e5}"
RETRIEVER_PATH="${RETRIEVER_MODEL:-intfloat/multilingual-e5-large}"
GPU_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
PORT="${PORT:-8080}"
NPROBE="${NPROBE:-128}"
NPROBE_MINIBATCH="${NPROBE_MINIBATCH:-32}"
SPEC_TOTAL_SIZE="${SPEC_TOTAL_SIZE:-8}"
TOPK="${TOPK:-3}"

export CUDA_VISIBLE_DEVICES="${GPU_DEVICES}"
export PYTHONPATH="${SCRIPT_DIR}/HedraRAG${PYTHONPATH:+:${PYTHONPATH}}"

python -m heterag.retriever.retrieval_server \
    --index_path "${INDEX_FILE}" \
    --corpus_path "${CORPUS_FILE}" \
    --corpus_source local \
    --topk "${TOPK}" \
    --retriever_name "${RETRIEVER_NAME}" \
    --retriever_model "${RETRIEVER_PATH}" \
    --nprobe "${NPROBE}" \
    --nprobe_minibatch "${NPROBE_MINIBATCH}" \
    --spec_total_size "${SPEC_TOTAL_SIZE}" \
    --gpu_onloading \
    --speculative_retrieval \
    --retrieval_use_fp16 \
    --host 0.0.0.0 \
    --port "${PORT}"
