import importlib.util
from pathlib import Path

import numpy as np
import pytest

_SCRIPT_PATH = Path(__file__).resolve().parents[3] / "scripts" / "benchmark_embeddings.py"


def _load_benchmark_module():
    spec = importlib.util.spec_from_file_location("shinai_benchmark_embeddings", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_benchmark_dataset_models_and_metrics() -> None:
    bench = _load_benchmark_module()

    doc_ids = [item["id"] for item in bench.CORPUS]
    assert len(doc_ids) == len(set(doc_ids))
    for query in bench.POSITIVE_QUERIES:
        assert set(query["expected"]).issubset(doc_ids)

    model_names = {model for model, _dtype in bench.MODELS}
    assert {
        "google/embeddinggemma-2",
        "Qwen/Qwen3-Embedding-0.6B",
        "intfloat/multilingual-e5-large",
    } <= model_names

    assert bench._parse_model_specs(
        ["google/embeddinggemma-2:bfloat16", "intfloat/multilingual-e5-large"]
    ) == [
        ("google/embeddinggemma-2", "bfloat16"),
        ("intfloat/multilingual-e5-large", "float32"),
    ]
    with pytest.raises(ValueError, match="Unsupported dtype"):
        bench._parse_model_specs(["google/embeddinggemma-2:float16"])

    # Synthetic orthogonal basis: every positive query matches its expected doc, negatives sit on an extra axis.
    dim = len(doc_ids) + 1
    doc_vecs = np.eye(dim, dtype=np.float32)[: len(doc_ids)]
    pos_vecs = np.stack(
        [doc_vecs[doc_ids.index(query["expected"][0])] for query in bench.POSITIVE_QUERIES], axis=0
    )
    neg_axis = np.zeros(dim, dtype=np.float32)
    neg_axis[-1] = 1.0
    neg_vecs = np.tile(neg_axis, (len(bench.NEGATIVE_QUERIES), 1))

    metrics = bench._compute_metrics(doc_vecs, pos_vecs, neg_vecs, doc_ids, default_gate=0.34)
    assert metrics["recall_at_1"] == 1.0
    assert metrics["mrr_at_10"] == 1.0
    assert metrics["scores"]["roc_auc"] == 1.0
    assert metrics["default_gate_eval"]["pos_recall"] == 1.0
    assert metrics["default_gate_eval"]["neg_reject_rate"] == 1.0
    assert metrics["misses_at_1"] == []

    # Default CLI does not write any output file inside the repository.
    parsed = bench.build_parser().parse_args([])
    assert parsed.output is None
