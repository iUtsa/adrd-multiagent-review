"""The 2026-12-01 experiments: stability rerun, design comparison, the human sample's blind sheets."""

import csv

from openpyxl import load_workbook

from adrd_review.eval import designs, human_sample, stability
from adrd_review.schemas import Article


def _write(path, rows):
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _report(path, n=20):
    _write(path, [{"pmid": str(i), "source": "pmc" if i < n else ""} for i in range(n + 5)])


def test_stability_counts_flips_and_leaves_out_unusable_papers(tmp_path):
    cols = ("title decision", "abstract decision", "full text decision")
    def row(p, v, *d):
        return {"pmid": p, "verdict": v, "model": "m", **dict(zip(cols, d))}
    _write(tmp_path / "1.csv", [row("1", "included", "include", "include", "include"),
                                row("2", "excluded", "exclude", "", ""),
                                row("3", "unclear", "include", "include", "unclear"),
                                row("4", "could not review", "include", "include", "")])
    _write(tmp_path / "2.csv", [row("1", "included", "include", "include", "include"),
                                row("2", "excluded", "exclude", "", ""),
                                row("3", "included", "include", "include", "include"),
                                row("4", "included", "include", "include", "include")])
    s = stability.score(tmp_path / "1.csv", tmp_path / "2.csv")
    assert s["usable"] == 3 and s["left_out"] == {"could not review -> included": 1}
    assert s["final verdict"]["same"] == 2 and s["final verdict"]["changes"] == {"unclear -> included": 1}
    assert s["title"]["papers"] == 4 and s["full text"]["papers"] == 2  # only papers both runs judged there


def test_designs_combine_the_same_votes_differently():
    d = designs.combine("included", "included", "excluded")
    assert (d["any include"], d["unanimous"], d["single C"]) == ("included", "left to a person", "excluded")
    assert designs.combine("excluded", "excluded", "excluded")["any include"] == "excluded"
    assert designs.combine("excluded", "unclear", "excluded")["any include"] == "left to a person"
    s = designs.summarize({"1": d | {"majority": "included", "majority + age rule": "excluded", "phase 1": "included"},
                           "2": designs.combine("excluded", "excluded", "excluded") |
                           {"majority": "excluded", "majority + age rule": "excluded", "phase 1": "excluded"}})
    pair = next(p for p in s["pairs"] if p["designs"] == "majority + age rule vs phase 1")
    assert (pair["decided_by_both"], pair["opposite"]) == (2, 1)
    # a design with the age rule is never compared with one without it
    assert not any("majority + age rule" in p["designs"] and p["group"] == "no age rule" for p in s["pairs"])


def test_the_human_sheets_hold_the_same_free_papers_in_different_orders_and_no_ai_answers(tmp_path):
    _report(tmp_path / "r.csv")
    pmids = human_sample.draw(tmp_path / "r.csv", 10, seed=1)
    assert len(set(pmids)) == 10 and all(int(p) < 20 for p in pmids)  # free full text only
    arts = {p: Article(pmid=p, title=f"t{p}", abstract="a") for p in pmids}
    one, two = human_sample.sheet(pmids, arts, 1), human_sample.sheet(pmids, arts, 2)
    assert {r["PMID"] for r in one} == {r["PMID"] for r in two}
    assert [r["PMID"] for r in one] != [r["PMID"] for r in two]
    human_sample.write_blind_workbook(one, tmp_path / "s.xlsx", None, ["how"])
    ws = load_workbook(tmp_path / "s.xlsx")["check (blind)"]
    assert not any("AI" in c.value or "phase" in c.value for c in ws[1])
    assert not any(d.hidden for d in ws.column_dimensions.values())
