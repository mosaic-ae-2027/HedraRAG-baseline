"""
Standalone GPU/CPU hybrid retrieval server for HedraRAG.
Exposes an HTTP API via FastAPI with optional GPU onloading and speculative retrieval.
"""
import argparse
import os
import sys
from typing import Dict, List, Optional

# Prefer the customized FAISS build from this repository over external packages.
_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
_faiss_py_path = os.path.join(_repo_root, "faiss", "build", "faiss", "python")
if os.path.isdir(_faiss_py_path) and _faiss_py_path not in sys.path:
    sys.path.insert(0, _faiss_py_path)

import faiss  # Expected to resolve to build/faiss/python/faiss/__init__.py

print(f"faiss file: {faiss.__file__}")
print(f"repo root: {_repo_root}")
print(f"faiss py path: {_faiss_py_path}")

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

from heterag.retriever.hete_engine import DenseHeteEngine
from heterag.retriever.hete_engine_spec import DenseHeteEngineSpec
from heterag.retriever.hete_engine_spec_onloading import DenseHeteEngineSpecOnloading
from heterag.utils import TaskID


class QueryRequest(BaseModel):
    queries: List[str]
    topk: Optional[int] = None
    return_scores: bool = False
    nprobe: Optional[int] = None


class QueryResponse(BaseModel):
    result: List[List[Dict]]
    scores: Optional[List[List[float]]] = None


app = FastAPI()
retriever = None
config = None


def get_retriever(config_dict):
    """Instantiate the HedraRAG retrieval engine from configuration."""
    gpu_onloading = config_dict.get("gpu_onloading", False)
    speculative_retrieval = config_dict.get("speculative_retrieval", True)

    # Fall back to CPU retrieval if the custom CUDA backend source is absent.
    if gpu_onloading:
        cur_dir = os.path.dirname(os.path.abspath(__file__))
        kernel_path = os.path.join(cur_dir, "gpu_retrieval_backend/search_kernel.cu")
        bind_path = os.path.join(cur_dir, "gpu_retrieval_backend/search_bind.cpp")
        if not (os.path.exists(kernel_path) and os.path.exists(bind_path)):
            print(
                "WARNING: gpu_onloading=True requested, but custom CUDA backend "
                "'gpu_retrieval_backend/search_kernel.cu' is missing; "
                "falling back to CPU retrieval (gpu_onloading=False)."
            )
            config_dict["gpu_onloading"] = False
            gpu_onloading = False

    # GPU onloading requires speculative_retrieval to be enabled.
    if gpu_onloading and not speculative_retrieval:
        print(
            "WARNING: gpu_onloading requires speculative_retrieval; "
            "automatically enabling speculative_retrieval=True."
        )
        config_dict["speculative_retrieval"] = True
        speculative_retrieval = True

    if gpu_onloading:
        if speculative_retrieval:
            return DenseHeteEngineSpecOnloading(config_dict)
        return DenseHeteEngine(config_dict)
    if speculative_retrieval:
        return DenseHeteEngineSpec(config_dict)
    return DenseHeteEngine(config_dict)


@app.post("/retrieve", response_model=QueryResponse)
def retrieve_endpoint(request: QueryRequest):
    """
    Execute batch retrieval for incoming queries.

    Input format:
    {
      "queries": ["What is Python?", "Tell me about neural networks."],
      "topk": 3,
      "return_scores": true,
      "nprobe": 128
    }
    """
    global retriever, config

    original_nprobe = None
    original_total_nprobe = None
    if request.nprobe is not None:
        original_nprobe = retriever.index.nprobe
        retriever.index.nprobe = request.nprobe
        if hasattr(retriever, "total_nprobe"):
            original_total_nprobe = retriever.total_nprobe
            retriever.total_nprobe = request.nprobe

    try:
        task_id_list = [TaskID(i, 0, "R", query) for i, query in enumerate(request.queries)]

        nprobe_value = request.nprobe if request.nprobe else retriever.index.nprobe
        nprobe_list = [nprobe_value for _ in request.queries]
        retriever.add_requests(request.queries, task_id_list, nprobe_list)

        results_dict = {}
        finished_count = 0
        total_queries = len(request.queries)

        while finished_count < total_queries:
            taskid_list, batch_results = retriever.step()
            for taskid, docs in zip(taskid_list, batch_results):
                query_idx = taskid.id
                formatted_docs = []
                for doc in docs:
                    if isinstance(doc, dict):
                        formatted_docs.append(doc)
                    elif isinstance(doc, str):
                        formatted_docs.append({"text": doc, "contents": doc})
                    else:
                        formatted_docs.append({"text": str(doc), "contents": str(doc)})
                results_dict[query_idx] = formatted_docs
                finished_count += 1

        all_results = [results_dict.get(i, []) for i in range(total_queries)]

        if original_nprobe is not None:
            retriever.index.nprobe = original_nprobe
            if hasattr(retriever, "total_nprobe") and original_total_nprobe is not None:
                retriever.total_nprobe = original_total_nprobe

        response = {"result": all_results}
        if request.return_scores:
            response["scores"] = [[0.0] * len(docs) for docs in all_results]

        return QueryResponse(**response)

    except Exception as e:
        if original_nprobe is not None:
            retriever.index.nprobe = original_nprobe
            if hasattr(retriever, "total_nprobe") and original_total_nprobe is not None:
                retriever.total_nprobe = original_total_nprobe

        import traceback

        return {"error": str(e), "traceback": traceback.format_exc(), "result": []}


@app.get("/health")
def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "HedraRAG Retrieval Server"}


@app.get("/info")
def get_info():
    """Return active retriever configuration metadata."""
    global retriever, config
    return {
        "index_type": retriever.indextype if retriever else "unknown",
        "nprobe": retriever.index.nprobe if retriever else None,
        "total_nprobe": getattr(retriever, "total_nprobe", None) if retriever else None,
        "nprobe_minibatch": getattr(retriever, "nprobe_minibatch", None) if retriever else None,
        "gpu_onloading": config.get("gpu_onloading", False) if config else False,
        "topk": config.get("retrieval_topk", None) if config else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Launch the HedraRAG GPU/CPU hybrid retrieval server"
    )

    # Required paths
    parser.add_argument("--index_path", type=str, required=True, help="Path to FAISS index file")
    parser.add_argument("--corpus_path", type=str, required=True, help="Path to corpus JSONL file")

    # Retriever model options
    parser.add_argument("--retriever_name", type=str, default="e5", help="Retriever family name")
    parser.add_argument(
        "--retriever_model",
        type=str,
        default="intfloat/e5-large-v2",
        help="Hugging Face model name or local path",
    )

    # Search parameters
    parser.add_argument("--topk", type=int, default=3, help="Default top-k documents per query")
    parser.add_argument("--nprobe", type=int, default=128, help="Total IVF partitions to probe")
    parser.add_argument(
        "--nprobe_minibatch",
        type=int,
        default=32,
        help="Number of IVF partitions probed per minibatch iteration",
    )
    parser.add_argument("--retrieval_batch_size", type=int, default=32, help="Retrieval batch size")

    # Hybrid execution parameters
    parser.add_argument(
        "--gpu_onloading",
        action="store_true",
        help="Enable GPU onloading for hot IVF partitions",
    )
    parser.add_argument(
        "--gpu_memory_utilization",
        type=float,
        default=0.8,
        help="Target GPU memory utilization fraction",
    )
    parser.add_argument(
        "--speculative_retrieval",
        action="store_true",
        default=True,
        help="Enable speculative retrieval (required when gpu_onloading is set)",
    )
    parser.add_argument(
        "--spec_total_size",
        type=int,
        default=8,
        help="Target total batch size for speculative retrieval (default: 8)",
    )

    # Encoder parameters
    parser.add_argument(
        "--use_sentence_transformer",
        action="store_true",
        help="Use SentenceTransformer backend for query encoding",
    )
    parser.add_argument(
        "--retrieval_use_fp16",
        action="store_true",
        default=True,
        help="Run query encoder in FP16 precision",
    )
    parser.add_argument(
        "--retrieval_pooling_method",
        type=str,
        default="mean",
        help="Token pooling strategy for query embeddings",
    )
    parser.add_argument(
        "--retrieval_query_max_length",
        type=int,
        default=512,
        help="Maximum tokenized query length",
    )

    # Server options
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Server bind host")
    parser.add_argument("--port", type=int, default=8080, help="Server bind port")

    # Corpus source
    parser.add_argument(
        "--corpus_source",
        type=str,
        default="hugging face",
        choices=["hugging face", "local"],
        help="Corpus loading mode",
    )

    args = parser.parse_args()

    config_dict = {
        "index_path": args.index_path,
        "corpus_path": args.corpus_path,
        "retrieval_method": args.retriever_name,
        "retrieval_model_path": args.retriever_model,
        "retrieval_topk": args.topk,
        "nprobe": args.nprobe,
        "nprobe_minibatch": args.nprobe_minibatch,
        "retrieval_batch_size": args.retrieval_batch_size,
        "continuous_retrieval": True,
        "speculative_retrieval": args.speculative_retrieval,
        "spec_total_size": args.spec_total_size,
        "gpu_onloading": args.gpu_onloading,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "use_sentence_transformer": args.use_sentence_transformer,
        "retrieval_use_fp16": args.retrieval_use_fp16,
        "retrieval_pooling_method": args.retrieval_pooling_method,
        "retrieval_query_max_length": args.retrieval_query_max_length,
        "corpus_source": args.corpus_source,
        "return_embedding": False,
        "faiss_gpu": False,
        "device": "cuda" if args.gpu_onloading else "cpu",
    }

    config = config_dict

    print("=" * 60)
    print("HedraRAG GPU/CPU Hybrid Retrieval Server")
    print("=" * 60)
    print(f"Index path:       {args.index_path}")
    print(f"Corpus path:      {args.corpus_path}")
    print(f"Retriever model:  {args.retriever_model}")
    print(f"TopK:             {args.topk}")
    print(f"NProbe:           {args.nprobe}")
    print(f"NProbe Minibatch: {args.nprobe_minibatch}")
    print(f"Spec Total Size:  {args.spec_total_size}")
    print(f"GPU Onloading:    {args.gpu_onloading}")
    print("=" * 60)
    print("Initializing retriever...")

    retriever = get_retriever(config_dict)

    print("Retriever initialized.")
    print(f"Index type: {retriever.indextype}")
    print(f"Listening:  http://{args.host}:{args.port}")
    print("=" * 60)

    uvicorn.run(app, host=args.host, port=args.port)
