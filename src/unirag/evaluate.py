"""Benchmark on eval/test_set.csv.

python -m unirag.evaluate              compare search setups and tune the answer gate
python -m unirag.evaluate --generate   also answer every question with the LLM

In test_set.csv, "gold" is file:page (several are separated by ";"). Web pages have
no page numbers, so "must_contain" holds text the right passage has to include.
The "correct" column in answers.csv is left empty and filled in by hand.
"""
import argparse
import json
import statistics
import time

import pandas as pd

from . import config, gate
from .generate import answer, pages
from .retrieve import MODES, Retriever


def load_test_set() -> list[dict]:
    rows = pd.read_csv(config.EVAL_DIR / "test_set.csv", dtype=str, keep_default_na=False,
                       encoding="utf-8-sig").to_dict("records")
    for row in rows:
        row["gold"] = [(source, int(page)) for source, page in
                       (item.rsplit(":", 1) for item in row["gold"].split(";") if item)]
        row["answerable"] = row["answerable"].strip().lower() == "yes"
    return rows


def is_correct(hit: dict, row: dict) -> bool:
    """Does the passage cover a marked page (and contain the required text, if any)?"""
    return row["must_contain"] in hit["text"] and any(
        hit["source"] == source and hit["page"] <= page <= hit["page_end"]
        for source, page in row["gold"])


def first_correct_rank(hits: list[dict], row: dict) -> int | None:
    return next((rank for rank, hit in enumerate(hits, start=1) if is_correct(hit, row)), None)


def benchmark_retrieval(rows: list[dict]) -> pd.DataFrame:
    answerable = [r for r in rows if r["answerable"]]
    results = []
    for chunk_set in config.CHUNK_SIZES:
        retriever = Retriever(chunk_set)
        for mode in MODES:
            retriever.search(answerable[0]["question"], mode=mode, k=10)   # load the models first
            ranks, seconds = [], []
            for row in answerable:
                start = time.perf_counter()
                hits = retriever.search(row["question"], mode=mode, k=10)
                seconds.append(time.perf_counter() - start)
                ranks.append(first_correct_rank(hits, row))
            results.append({
                "chunks": chunk_set, "mode": mode,
                "recall@5": sum(r is not None and r <= 5 for r in ranks) / len(ranks),
                "mrr@10": sum(1 / r for r in ranks if r) / len(ranks),
                "median_s": statistics.median(seconds),
            })
            print(results[-1], flush=True)
    return pd.DataFrame(results)


def evaluate_gate(rows: list[dict], retriever: Retriever) -> dict:
    """Tune the threshold and check it with leave-one-out validation."""
    scores = [(retriever.search(r["question"], k=1)[0]["score"], r["answerable"]) for r in rows]

    def tune(data):
        return gate.tune_threshold([s for s, a in data if a], [s for s, a in data if not a])

    correct = {True: 0, False: 0}
    for i, (score, answerable) in enumerate(scores):
        threshold, _ = tune(scores[:i] + scores[i + 1:])
        correct[answerable] += (score >= threshold) == answerable
    threshold, _ = tune(scores)
    n_yes = sum(a for _, a in scores)
    result = {"threshold": round(threshold, 4),
              "loo_answerable_kept": f"{correct[True]}/{n_yes}",
              "loo_unanswerable_refused": f"{correct[False]}/{len(scores) - n_yes}"}
    config.GATE_FILE.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def run_generation(rows: list[dict], retriever: Retriever) -> pd.DataFrame:
    results = []
    for n, row in enumerate(rows, start=1):
        start = time.perf_counter()
        out = answer(row["question"], retriever)
        cited = None if out["source"] is None else out["hits"][out["source"]]
        results.append({
            "question": row["question"], "expected": row["answer"], "answer": out["answer"],
            "answerable": row["answerable"], "refused": out["refused"],
            "cited": f'{cited["source"]}, {pages(cited)}' if cited else "",
            "cites_correct_page": cited is not None and is_correct(cited, row),
            "seconds": round(time.perf_counter() - start, 1),
            "correct": "",
        })
        print(f'{n}/{len(rows)} {results[-1]["seconds"]}s', flush=True)
    return pd.DataFrame(results)


def plot(df: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    data = df.pivot(index="mode", columns="chunks", values="recall@5").loc[list(MODES), ["small", "large"]]
    data.index = ["BM25", "Dense", "Hybrid", "Hybrid + re-ranking"]
    ax = data.plot.bar(
        rot=0, figsize=(7, 3.6), ylim=(0, 1.05), color=["#9db7d9", "#2f5f9e"])
    ax.set(xlabel="", ylabel="Recall@5", title="Retrieval quality by search setup and chunk size")
    ax.spines[["top", "right"]].set_visible(False)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.2f", fontsize=8)
    ax.legend(title="Chunks", loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    ax.figure.tight_layout()
    ax.figure.savefig(config.EVAL_DIR / "retrieval.png", dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", action="store_true", help="also run the LLM on every question")
    args = parser.parse_args()
    rows = load_test_set()

    table = benchmark_retrieval(rows)
    table.round(3).to_csv(config.EVAL_DIR / "retrieval_results.csv", index=False)
    plot(table)
    retriever = Retriever()
    print("gate:", evaluate_gate(rows, retriever))

    if args.generate:
        answers = run_generation(rows, retriever)
        answers.to_csv(config.EVAL_DIR / "answers.csv", index=False, encoding="utf-8-sig")
        yes, no = answers[answers.answerable], answers[~answers.answerable]
        print(f"refused correctly: {no.refused.sum()}/{len(no)}")
        print(f"answered: {(~yes.refused).sum()}/{len(yes)}, citing a correct page: "
              f"{yes.cites_correct_page.sum()}/{len(yes)}")
        print(f"median seconds per question: {answers.seconds.median()}")


if __name__ == "__main__":
    main()
