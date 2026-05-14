"""Phase A.2 — Run RAGAS 4 metrics on the test set.

Runs the baseline RAG on every test-set question, captures (question, answer,
contexts, ground_truth), then computes:
  - faithfulness, answer_relevancy, context_precision, context_recall

Outputs:
  - phase-a/ragas_results.csv  (per-question scores + raw answers)
  - phase-a/ragas_summary.json (aggregate scores + meta)
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import JUDGE_MODEL, OPENAI_API_KEY, PHASE_A_DIR  # noqa: E402
from rag_pipeline import RAG  # noqa: E402

os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY


def _load_testset() -> pd.DataFrame:
    df = pd.read_csv(PHASE_A_DIR / "testset_v1.csv")
    df["contexts"] = df["contexts"].apply(json.loads)
    return df


def _run_rag(df: pd.DataFrame) -> pd.DataFrame:
    print(f"Running baseline RAG on {len(df)} questions...")
    rag = RAG("baseline")
    answers: list[str] = []
    retrieved: list[list[str]] = []
    for i, row in enumerate(df.itertuples(index=False), 1):
        try:
            ans, ctx = rag.query(row.question)
        except Exception as e:
            print(f"  [{i}] error: {e}")
            ans, ctx = "", []
        answers.append(ans)
        retrieved.append(ctx)
        print(f"  [{i}/{len(df)}] {row.question[:60]}... -> {ans[:80]}")
    df = df.copy()
    df["answer"] = answers
    df["retrieved_contexts"] = retrieved
    return df


def _ragas_evaluate(df: pd.DataFrame) -> dict:
    """Call RAGAS evaluate() with the 4 core metrics.

    Tries the 0.2.x API first; falls back to 0.1.x style if needed.
    """
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings

    judge_llm = ChatOpenAI(model=JUDGE_MODEL, temperature=0)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    records = [
        {
            "user_input": row.question,
            "response": row.answer or "",
            "retrieved_contexts": row.retrieved_contexts or [""],
            "reference": row.ground_truth,
            # 0.1.x legacy fields:
            "question": row.question,
            "answer": row.answer or "",
            "contexts": row.retrieved_contexts or [""],
            "ground_truth": row.ground_truth,
        }
        for row in df.itertuples(index=False)
    ]

    try:
        # RAGAS 0.2+ path
        from ragas import EvaluationDataset, evaluate
        from ragas.llms import LangchainLLMWrapper
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.metrics import (
            Faithfulness,
            ResponseRelevancy,
            LLMContextPrecisionWithReference,
            LLMContextRecall,
        )

        dataset = EvaluationDataset.from_list(
            [
                {
                    "user_input": r["user_input"],
                    "response": r["response"],
                    "retrieved_contexts": r["retrieved_contexts"],
                    "reference": r["reference"],
                }
                for r in records
            ]
        )
        result = evaluate(
            dataset=dataset,
            metrics=[
                Faithfulness(),
                ResponseRelevancy(),
                LLMContextPrecisionWithReference(),
                LLMContextRecall(),
            ],
            llm=LangchainLLMWrapper(judge_llm),
            embeddings=LangchainEmbeddingsWrapper(embeddings),
            show_progress=True,
        )
        per_q = result.to_pandas()
        # Normalize metric column names to legacy names
        rename = {
            "faithfulness": "faithfulness",
            "response_relevancy": "answer_relevancy",
            "answer_relevancy": "answer_relevancy",
            "llm_context_precision_with_reference": "context_precision",
            "context_precision": "context_precision",
            "context_recall": "context_recall",
        }
        per_q = per_q.rename(columns=rename)
        return {"per_q": per_q, "engine": "ragas-0.2"}
    except Exception as e:
        print(f"[warn] RAGAS 0.2 path failed ({e}); trying 0.1 fallback.")
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )

        ds = Dataset.from_list(
            [
                {
                    "question": r["question"],
                    "answer": r["answer"],
                    "contexts": r["contexts"],
                    "ground_truth": r["ground_truth"],
                }
                for r in records
            ]
        )
        result = evaluate(
            ds,
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
            llm=judge_llm,
            embeddings=embeddings,
        )
        return {"per_q": result.to_pandas(), "engine": "ragas-0.1"}


def main() -> None:
    if not OPENAI_API_KEY:
        raise SystemExit("OPENAI_API_KEY missing.")
    PHASE_A_DIR.mkdir(parents=True, exist_ok=True)

    started = time.time()
    df = _load_testset()
    df = _run_rag(df)

    # Save intermediate so we don't lose work
    intermediate = PHASE_A_DIR / "rag_runs.csv"
    df_save = df.copy()
    df_save["retrieved_contexts"] = df_save["retrieved_contexts"].apply(
        lambda xs: json.dumps(xs, ensure_ascii=False)
    )
    df_save["contexts"] = df_save["contexts"].apply(
        lambda xs: json.dumps(xs, ensure_ascii=False)
    )
    df_save.to_csv(intermediate, index=False, encoding="utf-8")
    print(f"Saved intermediate to {intermediate}")

    print("\nRunning RAGAS evaluation...")
    eval_out = _ragas_evaluate(df)
    per_q = eval_out["per_q"]

    # Merge per-question scores back with our run data
    metric_cols = [
        c
        for c in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
        if c in per_q.columns
    ]
    df_out = df.copy()
    for col in metric_cols:
        df_out[col] = per_q[col].values
    df_out["retrieved_contexts"] = df_out["retrieved_contexts"].apply(
        lambda xs: json.dumps(xs, ensure_ascii=False)
    )
    df_out["contexts"] = df_out["contexts"].apply(
        lambda xs: json.dumps(xs, ensure_ascii=False)
    )
    df_out.to_csv(PHASE_A_DIR / "ragas_results.csv", index=False, encoding="utf-8")
    print(f"Saved per-question scores to {PHASE_A_DIR / 'ragas_results.csv'}")

    summary = {col: float(per_q[col].mean(skipna=True)) for col in metric_cols}
    summary["engine"] = eval_out["engine"]
    summary["n_questions"] = len(df)
    summary["wall_seconds"] = round(time.time() - started, 1)
    (PHASE_A_DIR / "ragas_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nAggregate scores:")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
