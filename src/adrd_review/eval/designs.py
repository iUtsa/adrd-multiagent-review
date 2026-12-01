"""Design comparison: the same saved answers combined in different ways, with no new AI calls.

    single A / B / C     one reviewer alone
    any include          included if at least one of the three includes it; excluded only if all three exclude
    majority             phase 2's vote (2 of 3), as run
    unanimous            included only if all three include it; excluded only if all three exclude
    majority + age rule  phase 2's result (final_age65.csv)
    phase 1              specialist panel with extra checks and the age rule

A, B, C, any include, majority and unanimous are compared WITHOUT the 65+ age rule: the age check was run only on
the papers the vote kept, so it cannot be applied fairly to a single reviewer. Phase 1 and majority + age rule both
have it and are comparable with each other.

Papers: the records with a free full text in PubMed Central (checked for every record before screening). This says
how much the designs differ and how much they leave to a person, NOT which is more accurate: that needs human
decisions (eval/human_sample.py prepares the blind sheets).

    python -m adrd_review.eval.designs <phase 2 run> <phase 1 decisions.csv> <fulltext_report.csv> <out dir>
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

from adrd_review.eval.accuracy import wilson
from adrd_review.eval.metrics import cohen_kappa
from adrd_review.eval.stability import free_pmc

NO_AGE = ("single A", "single B", "single C", "any include", "majority", "unanimous")
WITH_AGE = ("majority + age rule", "phase 1")


def _one(verdict: str) -> str:
    return verdict if verdict in ("included", "excluded") else "left to a person"


def combine(a: str, b: str, c: str) -> dict[str, str]:
    """The three reviewers' verdicts under each rule that needs only them (not the majority: that is read as run)."""
    v = [a, b, c]
    inc, exc = v.count("included"), v.count("excluded")
    return {"single A": _one(a), "single B": _one(b), "single C": _one(c),
            "any include": "included" if inc else "excluded" if exc == 3 else "left to a person",
            "unanimous": "included" if inc == 3 else "excluded" if exc == 3 else "left to a person"}


def table(run_dir: Path, phase1: Path, report: Path) -> dict[str, dict[str, str]]:
    def read(p):
        return {r["pmid"]: r for r in csv.DictReader(p.open())}

    rev = {k: read(run_dir / f"reviewer_{k}.csv") for k in "ABC"}
    final, aged, p1 = read(run_dir / "final.csv"), read(run_dir / "final_age65.csv"), read(phase1)
    out = {}
    for p in free_pmc(report):
        if p in final and p in p1:
            out[p] = combine(*(rev[k][p]["verdict"] for k in "ABC")) | {
                "majority": _one(final[p]["outcome"]), "majority + age rule": _one(aged[p]["outcome"]),
                "phase 1": _one(p1[p]["outcome"])}
    return out


def summarize(rows: dict[str, dict[str, str]]) -> dict:
    n = len(rows)
    counts = {}
    for d in NO_AGE + WITH_AGE:
        c = Counter(r[d] for r in rows.values())
        counts[d] = {k: c[k] for k in ("included", "excluded", "left to a person")} | {
            "share_left": round(c["left to a person"] / n, 3) if n else None}
    pairs = []
    for group, names in (("no age rule", NO_AGE), ("age rule", WITH_AGE)):
        for x, y in combinations(names, 2):
            both = [(r[x], r[y]) for r in rows.values() if "left to a person" not in (r[x], r[y])]
            same = sum(a == b for a, b in both)
            pairs.append({"group": group, "designs": f"{x} vs {y}", "decided_by_both": len(both),
                          "opposite": len(both) - same, "agreement": round(same / len(both), 3) if both else None,
                          "ci95": wilson(same, len(both)),
                          "cohen_kappa": round(cohen_kappa([a for a, _ in both], [b for _, b in both]), 3) if both else None})
    return {"papers": n, "counts": counts, "pairs": pairs}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m adrd_review.eval.designs")
    for a in ("run_dir", "phase1", "report", "out"):
        ap.add_argument(a, type=Path)
    args = ap.parse_args(argv)
    rows = table(args.run_dir, args.phase1, args.report)
    s = summarize(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "design_comparison.json").write_text(json.dumps(s, indent=2) + "\n")
    with (args.out / "design_decisions.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["pmid", *NO_AGE, *WITH_AGE])
        w.writeheader()
        w.writerows({"pmid": p, **r} for p, r in rows.items())
    for name, key in (("design_counts.csv", "counts"), ("design_pairs.csv", "pairs")):
        data = [{"design": d, **c} for d, c in s["counts"].items()] if key == "counts" else s["pairs"]
        with (args.out / name).open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    print(json.dumps(s, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
