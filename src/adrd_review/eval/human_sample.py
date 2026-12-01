"""The human gold standard's sample: blind sheets for two independent reviewers. Holds no AI answers at all.

A simple random sample of the records with a free full text in PubMed Central, NOT balanced by the AI's decision, so
sensitivity and specificity estimated on it hold for the whole pool. Each reviewer gets the same papers in a different
order. The AI's decisions stay in the runs' own files, joined by PMID only after both sheets are filled in.

    python -m adrd_review.eval.human_sample data/search/fulltext_report.csv <out dir> [--n 300]
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from adrd_review.eval.stability import free_pmc
from adrd_review.final_results import CRITERIA, write_blind_workbook

DECISION = "human decision (include / exclude)"


def draw(report: Path, n: int, seed: int) -> list[str]:
    """n PMIDs at random from the pool. Papers on earlier check sheets stay in: the phase 1 vs phase 2 sheet holds the
    hard papers, and leaving them out would make the AI look more accurate than it is."""
    return random.Random(seed).sample(free_pmc(report), n)


def sheet(pmids: list[str], articles: dict, seed: int) -> list[dict]:
    order = sorted(pmids)
    random.Random(seed).shuffle(order)
    rows = []
    for i, p in enumerate(order, 1):
        a = articles[p]
        rows.append({"#": i, "PMID": p, "PubMed link": f"https://pubmed.ncbi.nlm.nih.gov/{p}/", "title": a.title,
                     "year": a.year, "abstract": a.abstract or "", DECISION: "",
                     "human reason (rule, e.g. I1, I4, E1)": "", "notes": ""})
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m adrd_review.eval.human_sample")
    ap.add_argument("report", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--corpus", default="data/corpus_search")
    args = ap.parse_args(argv)
    from adrd_review.tools.pubmed import fetch_articles

    pmids = draw(args.report, args.n, args.seed)
    arts, _ = fetch_articles(pmids, cache_dir=args.corpus)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "sample_pmids.txt").write_text("\n".join(sorted(pmids)) + "\n")
    for k in (1, 2):
        write_blind_workbook(sheet(pmids, arts, args.seed + k), args.out / f"human_sample_reviewer{k}.xlsx", None, [
            f"{args.n} papers drawn at random from the records with a free full text, in random order.",
            "Decide from the title, the abstract and, where needed, the full paper (PubMed link) whether the paper "
            "belongs in the review: include or exclude, and the main rule. 'unsure' is fine.",
            "Please work alone: do not discuss papers with the other reviewer until both sheets are finished.",
            CRITERIA])
    print(f"{len(pmids)} papers -> {args.out}/human_sample_reviewer1.xlsx and reviewer2.xlsx")
    return 0


if __name__ == "__main__":
    sys.exit(main())
