"""Stability: the same reviewer reviews the same papers again, with fresh answers (a separate response cache).

    python -m adrd_review.eval.stability draw  <fulltext_report.csv> <out pmids file> [--n 150]
    RUNNER=adrd_review.phase2 scripts/run_until_done.sh configs/runs/PHASE2_stability_A.yaml
    python -m adrd_review.eval.stability score <first reviewer csv> <second reviewer csv> <out json>

The sample is a simple random draw from the records with a free full text in PubMed Central (data/search/
fulltext_report.csv, checked for every record before screening, so it does not depend on how a record was judged).
The rerun repeats the reviewer's whole procedure. Titles and abstracts are judged in batches, and the batches hold
other papers this time, so their changes mix the model's randomness with the effect of the neighbours; full texts
are judged one paper per call with the same prompt, so there the change is the model (and its host) alone.
Stability is not accuracy: a reviewer can repeat the same mistake.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

from adrd_review.eval.accuracy import wilson
from adrd_review.eval.metrics import cohen_kappa

UNUSABLE = ("open", "could not review", "not assessed")


def free_pmc(report: Path) -> list[str]:
    """PMIDs with a free full text in PubMed Central, sorted."""
    return sorted(r["pmid"] for r in csv.DictReader(report.open()) if r["source"] == "pmc")


def draw(report: Path, n: int, seed: int) -> list[str]:
    return random.Random(seed).sample(free_pmc(report), n)


def _compare(pairs: list[tuple[str, str]]) -> dict:
    same = sum(a == b for a, b in pairs)
    n = len(pairs)
    return {"papers": n, "same": same, "share_same": round(same / n, 3) if n else None, "ci95": wilson(same, n),
            "cohen_kappa": round(cohen_kappa([a for a, _ in pairs], [b for _, b in pairs]), 3) if n else None,
            "changes": dict(Counter(f"{a} -> {b}" for a, b in pairs if a != b).most_common())}


def score(first: Path, second: Path) -> dict:
    one = {r["pmid"]: r for r in csv.DictReader(first.open())}
    two = {r["pmid"]: r for r in csv.DictReader(second.open())}
    ids = [p for p in two if p in one]
    usable = [p for p in ids if one[p]["verdict"] not in UNUSABLE and two[p]["verdict"] not in UNUSABLE]
    out = {"papers_in_rerun": len(two), "usable": len(usable),
           "left_out": dict(Counter(f"{one[p]['verdict']} -> {two[p]['verdict']}" for p in ids if p not in set(usable))),
           "final verdict": _compare([(one[p]["verdict"], two[p]["verdict"]) for p in usable]),
           "included or not": _compare([tuple("included" if r[p]["verdict"] == "included" else "not included"
                                              for r in (one, two)) for p in usable])}
    for stage in ("title", "abstract", "full text"):
        col = f"{stage} decision"  # papers both runs judged at this stage
        out[stage] = _compare([(one[p][col], two[p][col]) for p in ids if one[p].get(col) and two[p].get(col)])
    out["hosts"] = {"first run": dict(Counter(one[p]["model"] for p in ids if one[p]["model"])),
                    "rerun": dict(Counter(two[p]["model"] for p in ids if two[p]["model"]))}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m adrd_review.eval.stability")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draw")
    d.add_argument("report")
    d.add_argument("out")
    d.add_argument("--n", type=int, default=150)
    d.add_argument("--seed", type=int, default=20261201)
    s = sub.add_parser("score")
    s.add_argument("first")
    s.add_argument("second")
    s.add_argument("out")
    args = ap.parse_args(argv)
    if args.cmd == "draw":
        Path(args.out).write_text("\n".join(draw(Path(args.report), args.n, args.seed)) + "\n")
        print(f"{args.n} PMIDs -> {args.out}")
        return 0
    res = score(Path(args.first), Path(args.second))
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
