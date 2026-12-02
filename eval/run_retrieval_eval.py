"""
eval/run_retrieval_eval.py — score the SEC RAG layer against a ground-truth set.

No LLM calls, no cost: embeddings run locally (ChromaDB default model).

Usage:
    python -m eval.run_retrieval_eval                       # default dataset
    python -m eval.run_retrieval_eval --save-baseline       # record a baseline
    python -m eval.run_retrieval_eval --dataset eval/datasets/<file>.json

Per question it measures, in pipeline order:
  1. survives_cleaning  evidence still present in the text the pipeline indexes
  2. hit_rank           rank (1-5) of the first chunk containing the evidence
                        when the question itself is the search query
  3. in_pipeline_context evidence reaches the thesis agent: it is in the chunks
                        the pipeline's own queries retrieve, after the same
                        selection and truncation the thesis agent applies
                        (retriever.select_context_chunks / context_text)

Results are written to eval/results/latest_<dataset>.json and compared with
eval/results/baseline_<dataset>.json when one exists.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import sys
from datetime import datetime
from pathlib import Path

import chromadb
from chromadb.config import Settings

from eval.filing_text import (
    indexed_text,
    load_filing_html,
    normalise,
    reference_text,
)
from src.rag.chunker import CHUNK_SIZE_CHARS, OVERLAP_CHARS, split_into_chunks
from src.rag.retriever import (
    CHROMA_DB_PATH,
    INDEX_VERSION,
    get_collection,
    index_chunks,
    CONTEXT_CHARS,
    CONTEXT_CHUNKS,
    context_text,
    retrieve_relevant_chunks,
    select_context_chunks,
)
from src.rag.sec_fetcher import _clean_html

EVAL_DIR = Path(__file__).parent
DEFAULT_DATASET = EVAL_DIR / "datasets" / "aapl_10k_fy2026.json"
RESULTS_DIR = EVAL_DIR / "results"
TOP_K = 5


def _quiet(fn, *args, **kwargs):
    """Run a function with its progress prints suppressed."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def _drop_stale_collections(prefix: str, keep: str) -> None:
    """Delete eval collections for this filing built from older indexed text."""
    client = chromadb.PersistentClient(
        path=str(CHROMA_DB_PATH), settings=Settings(anonymized_telemetry=False)
    )
    want = f"sec_{prefix.lower()}"
    for col in client.list_collections():
        name = col if isinstance(col, str) else col.name
        if name.startswith(want) and name != f"sec_{keep.lower()}":
            client.delete_collection(name)


def _contains(chunk_text: str, evidence_norm: str) -> bool:
    return evidence_norm in normalise(chunk_text)


def run(dataset_path: Path) -> dict:
    ds = json.loads(dataset_path.read_text(encoding="utf-8"))
    raw = load_filing_html(ds["cik"], ds["accession_number"])
    ref = normalise(reference_text(raw))
    idx = normalise(indexed_text(raw))

    # Separate collection so the eval never touches the pipeline's own index.
    # Its name includes a fingerprint of the indexed text and chunk settings,
    # so any change to cleaning or chunking rebuilds it instead of scoring a
    # stale index.
    prefix = f"EVAL_{ds['ticker']}_{ds['accession_number'].replace('-', '')}"
    fingerprint = f"{idx}|{CHUNK_SIZE_CHARS}|{OVERLAP_CHARS}|{INDEX_VERSION}"
    key = f"{prefix}_{hashlib.sha1(fingerprint.encode('utf-8')).hexdigest()[:8]}"
    _drop_stale_collections(prefix, keep=key)
    if get_collection(key).count() == 0:
        print(f"Indexing {ds['form_type']} {ds['accession_number']} for eval (one-time)...")
        chunks = _quiet(split_into_chunks, text=_clean_html(raw), ticker=key,
                        form_type=ds["form_type"], filing_date=ds["filing_date"])
        _quiet(index_chunks, key, chunks)

    # What the thesis agent actually sees for this filing
    pipeline_chunks = _quiet(retrieve_relevant_chunks, key)
    pipeline_context = [context_text(c) for c in select_context_chunks(pipeline_chunks)]
    context_chars = sum(len(t) for t in pipeline_context)

    rows = []
    for item in ds["items"]:
        ev = normalise(item["evidence"])
        if ev not in ref:
            raise ValueError(f"{item['id']}: evidence not found in the filing — fix the dataset")

        hits = _quiet(retrieve_relevant_chunks, key, queries=[item["question"]], top_k=TOP_K,
                      mda_opening=0)
        hit_rank = next(
            (i + 1 for i, c in enumerate(hits) if _contains(c["text"], ev)), None
        )
        rows.append({
            "id": item["id"],
            "type": item["type"],
            "question": item["question"],
            "survives_cleaning": ev in idx,
            "hit_rank": hit_rank,
            "in_pipeline_context": any(_contains(t, ev) for t in pipeline_context),
        })

    n = len(rows)

    def rate(pred) -> float:
        return round(sum(1 for r in rows if pred(r)) / n, 3)

    summary = {
        "n_questions": n,
        "survives_cleaning": rate(lambda r: r["survives_cleaning"]),
        "hit@1": rate(lambda r: r["hit_rank"] == 1),
        "hit@3": rate(lambda r: r["hit_rank"] is not None and r["hit_rank"] <= 3),
        "hit@5": rate(lambda r: r["hit_rank"] is not None),
        "in_pipeline_context": rate(lambda r: r["in_pipeline_context"]),
        # Cost side of the trade-off: ~4 characters per token
        "context_tokens_est": context_chars // 4,
    }
    return {
        "dataset": ds["name"],
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "summary": summary,
        "questions": rows,
    }


def print_report(result: dict, baseline: dict | None) -> None:
    print(f"\nRetrieval eval — {result['dataset']}\n")
    print(f"{'id':<5}{'type':<15}{'cleaned ok':<12}{'hit rank':<10}{'reaches LLM':<12}")
    for r in result["questions"]:
        print(f"{r['id']:<5}{r['type']:<15}"
              f"{'yes' if r['survives_cleaning'] else 'LOST':<12}"
              f"{str(r['hit_rank'] or '-'):<10}"
              f"{'yes' if r['in_pipeline_context'] else 'no':<12}")

    print(f"\n{'metric':<22}{'score':>8}" + (f"{'baseline':>10}{'change':>9}" if baseline else ""))
    for k, v in result["summary"].items():
        if k in ("n_questions", "context_tokens_est"):
            continue
        line = f"{k:<22}{v:>8.0%}"
        if baseline:
            b = baseline["summary"].get(k)
            if b is not None:
                line += f"{b:>10.0%}{(v - b) * 100:>+8.0f}pt"
        print(line)
    tokens = result["summary"]["context_tokens_est"]
    base_tokens = (baseline or {}).get("summary", {}).get("context_tokens_est")
    print(f"{'context_tokens_est':<22}{tokens:>8,}" + (f"{base_tokens:>10,}" if base_tokens else ""))
    chars = "whole chunks" if CONTEXT_CHARS is None else f"first {CONTEXT_CHARS} chars"
    print(f"\n({result['summary']['n_questions']} questions; 'reaches LLM' = in the "
          f"{CONTEXT_CHUNKS} chunks ({chars}) the thesis agent gets)")


def main() -> None:
    for s in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            s.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Score SEC retrieval against a ground-truth set")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--save-baseline", action="store_true",
                        help="Also save this run as the baseline to compare future runs against")
    args = parser.parse_args()

    result = run(args.dataset)
    name = result["dataset"]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    baseline_path = RESULTS_DIR / f"baseline_{name}.json"
    baseline = (
        json.loads(baseline_path.read_text(encoding="utf-8"))
        if baseline_path.exists() and not args.save_baseline else None
    )

    print_report(result, baseline)

    (RESULTS_DIR / f"latest_{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if args.save_baseline:
        baseline_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"\nSaved baseline: {baseline_path}")


if __name__ == "__main__":
    main()
