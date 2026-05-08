"""Run the evaluation harness and write data/eval/results.json.

Usage:
  python -m scripts.run_eval
"""
from __future__ import annotations

from app.eval.harness import run_eval


def main() -> None:
    summary = run_eval()
    r = summary["retrieval"]
    g = summary["generation"]
    print("=== MedGuide eval ===")
    print(f"  N questions: {summary['n_questions']}")
    print(f"  Recall@5:        {r['recall_at_5']:.2%}")
    print(f"  Recall@10:       {r['recall_at_10']:.2%}")
    print(f"  MRR@10:          {r['mrr_at_10']:.3f}")
    print(f"  Faithfulness:    {g['faithfulness']:.2%}")
    print(f"  Answer relev.:   {g['answer_relevance']:.2%}")


if __name__ == "__main__":
    main()
