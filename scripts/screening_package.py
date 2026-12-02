"""Screening prompts and results, phase 1 and phase 2, for human review (the professor asked, 2026-12-02, for the
system prompts and the tabulated results; the study is about screening only, no annotation).

Every prompt is produced by the same functions the runs called (agents/batch.py, agents/eligibility.py,
age_check.py, second_look.py, third_look.py; phase 2 passes its ROLE where phase 1 passed a persona), with the
codebook each phase used, so the text is exactly what the models were sent. The paper parts of the prompts are shown
with one example paper. Every table is computed from the run files.

    python scripts/screening_package.py [--out data/deliverables/<date>_screening_prompts_and_results]

Writes 1_Screening_Prompts_and_Results.pdf (+ .html), 2_Results_Tables.xlsx, 3_Prompts_plain_text/, README.txt.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import subprocess
import sys
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adrd_review import age_check, phase2, second_look, third_look  # noqa: E402
from adrd_review.agents import batch, eligibility  # noqa: E402
from adrd_review.codebook import load_codebook  # noqa: E402
from adrd_review.schemas import Article, ScreeningAnswer, ScreeningBatchAnswer, TitleBatchAnswer  # noqa: E402

P1 = ROOT / "data/runs/PROF_search_free/20261021-141010"
P2 = ROOT / "data/runs/PHASE2_independent/20261102-144028"
EXP = ROOT / "data/experiments/2026-12-01"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
EXAMPLE = ["41613767", "41425917", "41416519"]  # example papers for the paper part of the prompts
FT_SHOWN = 1500  # characters of the example full text shown (the runs sent up to 60,000)


def read(p: Path) -> list[dict]:
    return list(csv.DictReader(p.open()))


# --------------------------------------------------------------------------- prompts


def examples() -> tuple[list[Article], Article]:
    from adrd_review.tools.fulltext import fit_text, get_fulltext
    from adrd_review.tools.pubmed import fetch_articles

    arts, _ = fetch_articles(EXAMPLE, cache_dir=str(ROOT / "data/corpus_search"))
    papers = [arts[p] for p in EXAMPLE if p in arts]
    res = get_fulltext(papers[0], pdf_dir=ROOT / "data/pdfs")
    text = fit_text(res.fulltext, 60000)[0] if res.found else ""
    shown = text[:FT_SHOWN] + f"\n\n[... the rest of the paper: {len(text):,} characters in all were sent ...]"
    return papers, papers[0].model_copy(update={"fulltext": shown})


def prompts() -> dict[str, list[dict]]:
    cb1 = load_codebook(ROOT / json.loads((P1 / "run_meta.json").read_text())["config"]["codebook"])
    cb2 = load_codebook(ROOT / phase2.load_config(ROOT / "configs/runs/PHASE2_independent.yaml").codebook)
    import yaml

    panel = {r["id"]: r["persona"] for r in yaml.safe_load((ROOT / "configs/runs/PROF_search_free.yaml").read_text())["panel"]}
    papers, ft = examples()
    two = papers[:2]
    age_user = f"PAPER (PMID {ft.pmid})\n\n{ft.title}\n\n{ft.fulltext}"
    names1 = {r.id: f"{r.id} ({r.name})" for r in cb1.rules}
    p1_note = (f"Reviewers B and C get the same text with their own 'Your perspective' line "
               f"(B: {panel['B']} C: {panel['C']})")
    form = {"title": TitleBatchAnswer, "abstract": ScreeningBatchAnswer, "full": ScreeningAnswer,
            "age": age_check.AgeAnswer}
    one = lambda step, who, sys_, user, f, note="": {"step": step, "who": who, "system": sys_, "user": user,  # noqa: E731
                                                     "form": f.__name__, "schema": f.model_json_schema(), "note": note}
    return {
        "Phase 1": [
            one("1. Titles (batches of 50 titles)", "Reviewer A (shown), B, C", batch.title_system(cb1, panel["A"]),
                batch.render_titles(two), form["title"], p1_note),
            one("2. Abstracts (batches of 4)", "Reviewer A (shown), B, C", batch.abstract_system(cb1, panel["A"]),
                batch.render_abstracts(two), form["abstract"], p1_note),
            one("2b. Age on the abstract (abstracts that state an age)", "Age check",
                age_check.SYSTEM.replace("research paper", "research paper's title and abstract"),
                f"TITLE AND ABSTRACT (PMID {ft.pmid})\n\n{ft.title}\n\n{papers[0].abstract}", form["age"],
                "Excludes only when the abstract clearly shows participants under 65, with a quoted number."),
            one("3. Full text (one paper per call)", "Reviewer A (shown), B, C", eligibility.system_prompt(cb1, panel["A"]),
                eligibility.user_prompt(ft), form["full"], p1_note),
            one("3b. Second look (papers the panel left open)", "Second-look model",
                eligibility.system_prompt(cb1, second_look.PERSONA.format(rules=names1["I4"])),
                eligibility.user_prompt(ft), form["full"],
                "The rules named in 'Your perspective' are the ones the panel left open for that paper (example: I4)."),
            one("3c. Age check on the full text (65+)", "Age check", age_check.SYSTEM, age_user, form["age"],
                "A fixed rule then decides 65+ from the quoted ages (see 'Decision rules')."),
            one("3d. Third look (papers still left for human review)", "Third-look model",
                eligibility.system_prompt(cb1, third_look.PERSONA.format(open="the paper does not report the participants' age")),
                eligibility.user_prompt(ft), form["full"],
                "The same model first answers the age-check prompt (3c). 'The open points' are that paper's reason."),
        ],
        "Phase 2": [
            one("1. Titles (batches of 50; reviewer B 25)", "Reviewers A, B, C (identical)", batch.title_system(cb2, phase2.ROLE),
                batch.render_titles(two), form["title"]),
            one("2. Abstracts (batches of 4; reviewer B 2)", "Reviewers A, B, C (identical)",
                batch.abstract_system(cb2, phase2.ROLE), batch.render_abstracts(two), form["abstract"]),
            one("3. Full text (one paper per call)", "Reviewers A, B, C (identical)", eligibility.system_prompt(cb2, phase2.ROLE),
                eligibility.user_prompt(ft), form["full"]),
            one("4. Age check on the full text (65+), after the vote", "Age check", age_check.SYSTEM, age_user, form["age"],
                "Same prompt and model as phase 1's age check; a fixed rule then decides 65+."),
        ],
    }


# --------------------------------------------------------------------------- tables


def tables() -> dict[str, tuple[list[str], list[list]]]:
    s1 = json.loads((P1 / "final/summary.json").read_text())
    rel1 = json.loads((P1 / "final/accuracy.json").read_text())["reliability"]
    a2 = json.loads((P2 / "summary_age65.json").read_text())
    s2 = json.loads((P2 / "summary.json").read_text())
    d1, d2 = read(P1 / "final/decisions.csv"), read(P2 / "final_age65.csv")
    st2 = a2["stage_table"]
    ft2 = st2["full text"]
    t = {}

    t["Table 1. Screening results by stage (free full text only)"] = (
        ["Stage", "Phase 1: in", "excluded", "passed / included", "for human review",
         "Phase 2: in", "excluded", "passed / included", "for human review"],
        [["1. Titles", 1855, s1["title"]["excluded"], s1["title"]["passed"], "-",
          1855, st2["titles"]["excluded"], st2["titles"]["passed"], "-"],
         ["2. Abstracts", s1["abstract"]["screened"], s1["abstract"]["excluded"], s1["abstract"]["passed"], "-",
          st2["abstracts"]["screened"], st2["abstracts"]["excluded"], st2["abstracts"]["passed"], "-"],
         ["3. Full text (free)", s1["fulltext_free"]["assessed"], s1["fulltext_free"]["excluded"],
          s1["fulltext_free"]["included"], f"{s1['fulltext_free']['for human review']} (+{s1['fulltext_free']['not finished']} not finished)",
          ft2["included"] + ft2["excluded"] + ft2["human review"], ft2["excluded"], ft2["included"], ft2["human review"]]])

    # by rule ID: phase 2's vote shortened names that contain commas ("I3 Detection"), fixed in phase2.py 2026-12-02
    cb = load_codebook(ROOT / "configs/codebook_aiml_v0.4.yaml")
    names = {r.id: f"{r.id} {r.name}" for r in cb.rules}
    reasons = {}
    for ph, rows in (("Phase 1", d1), ("Phase 2", d2)):
        for r in rows:
            if r["outcome"] == "excluded":
                reasons.setdefault(names.get(r["reason"].split(" ")[0], r["reason"]), Counter())[(ph, r["stage"])] += 1
    st = ("title", "abstract", "full text")
    t["Table 2. Exclusion reasons by stage (the main rule)"] = (
        ["Rule", *(f"Phase 1 {s}" for s in st), *(f"Phase 2 {s}" for s in st)],
        [[k, *(c[("Phase 1", s)] for s in st), *(c[("Phase 2", s)] for s in st)]
         for k, c in sorted(reasons.items(), key=lambda kv: -sum(kv[1].values()))]
        + [["Total", *(sum(c[("Phase 1", s)] for c in reasons.values()) for s in st),
            *(sum(c[("Phase 2", s)] for c in reasons.values()) for s in st)]])

    hr1 = Counter(r["reason"] for r in d1 if r["outcome"] == "for human review")
    hr2 = Counter("included by the vote, but age 65+ not confirmable from the paper" if r["reason"] == "age unclear at 65"
                  else "no 2 reviewers agreed, and age 65+ not confirmable" if r["reason"].endswith("age unclear at 65")
                  else "no 2 reviewers agreed" for r in d2 if r["outcome"] == "human review")
    t["Table 3. Why papers were left for human review"] = (
        ["Phase", "Reason", "Papers"],
        [["Phase 1", k, v] for k, v in hr1.most_common()] + [["Phase 2", k, v] for k, v in hr2.most_common()])

    def how1(r):
        d = r["decided by"]
        return ("all 3 reviewers excluded the title" if d.startswith("panel: all 3") else
                "2 of 3 reviewers (split vote, flagged)" if "(2-1" in d else
                "all 3 reviewers agreed" if d.startswith("panel: unanimous") else
                "2 of 3 reviewers" if d.startswith("panel: majority") else
                "age check on the abstract" if d.startswith("age check on the abstract") else
                "age check on the full text" if d.startswith("age check on the full text") else
                "second look" if d.startswith("second look") else "third look" if d.startswith("third look") else d)

    def how2(r):
        votes = [r[f"reviewer {k}"] for k in "ABC"]
        if r["outcome"] != r["before age rule"]:
            return "age check (changed the vote's result)"
        word = "excluded" if r["outcome"] == "excluded" else "included"
        n = sum(v.startswith(word) for v in votes)
        return f"{n} of 3 reviewers {word}"

    rows = []
    for ph, data, f in (("Phase 1", d1, how1), ("Phase 2", d2, how2)):
        c = Counter((r["stage"], r["outcome"], f(r)) for r in data if r["outcome"] in ("included", "excluded"))
        rows += [[ph, s, o, h, n] for (s, o, h), n in sorted(c.items(), key=lambda kv: (st.index(kv[0][0]), kv[0][1], -kv[1]))]
    t["Table 4. How each decision was reached"] = (["Phase", "Stage", "Outcome", "Decided by", "Papers"], rows)

    rows = []
    for name, k in (("titles", "titles"), ("abstracts", "abstracts"), ("full text", "full text")):
        r = rel1[k]
        rows.append(["Phase 1", name, r["papers"], r["fleiss_kappa"], r["gwet_ac1"], r["all_three_agree"],
                     *(r["pairs"][p]["cohen_kappa"] for p in ("A-B", "A-C", "B-C"))])
    for name, k in (("titles", "title"), ("abstracts", "abstract"), ("full text", "full text"),
                    ("final verdict", "final verdict")):
        r = s2["agreement"][k]
        rows.append(["Phase 2", name, r["papers"], r["fleiss_kappa"], r["gwet_ac1"], r["all_agree"],
                     *(r["pairwise_cohen_kappa"][p] for p in ("A-B", "A-C", "B-C"))])
    t["Table 5. Agreement among the three AI reviewers (before any later checks)"] = (
        ["Phase", "Stage", "Papers", "Fleiss kappa", "Gwet AC1", "All 3 agree", "kappa A-B", "kappa A-C", "kappa B-C"], rows)

    per = s2["per_reviewer"]
    order = ["excluded at title", "excluded at abstract", "excluded at full text", "included", "unclear",
             "not assessed", "could not review"]
    keys = [k for k in order if any(k in v for v in per.values())]
    t["Table 6. Phase 2: each reviewer's own verdicts (before the vote and the age check)"] = (
        ["Verdict", "Reviewer A", "Reviewer B", "Reviewer C"], [[k, *(per[r].get(k, 0) for r in "ABC")] for k in keys])

    cmp_ = a2["compared_with_phase_1"]
    tb = cmp_["table"]
    t["Table 7. Phase 1 vs phase 2 on the papers both decided"] = (
        ["", "Phase 2 included", "Phase 2 excluded"],
        [["Phase 1 included", tb.get("phase 1 included / phase 2 included", 0), tb.get("phase 1 included / phase 2 excluded", 0)],
         ["Phase 1 excluded", tb.get("phase 1 excluded / phase 2 included", 0), tb.get("phase 1 excluded / phase 2 excluded", 0)],
         [f"{cmp_['papers_decided_by_both']} papers: agreement {cmp_['agreement']:.1%}, Cohen's kappa {cmp_['cohen_kappa']}", "", ""]])

    if (EXP / "designs/design_comparison.json").exists():
        dc = json.loads((EXP / "designs/design_comparison.json").read_text())
        t["Table 8. Ways of combining the reviewers (1,112 papers with a free PubMed Central full text)"] = (
            ["Design", "Included", "Excluded", "Left to a person", "Share left"],
            [[k, v["included"], v["excluded"], v["left to a person"], f"{v['share_left']:.1%}"] for k, v in dc["counts"].items()])
    if (EXP / "stability_A.json").exists():
        sa = json.loads((EXP / "stability_A.json").read_text())
        t["Table 9. Stability: reviewer A reviewed 150 random papers a second time"] = (
            ["Measure", "Papers", "Same answer", "Share", "95% CI", "Cohen's kappa"],
            [[k, sa[k]["papers"], sa[k]["same"], f"{sa[k]['share_same']:.1%}", f"{sa[k]['ci95'][0]:.1%}-{sa[k]['ci95'][1]:.1%}",
              sa[k]["cohen_kappa"]] for k in ("final verdict", "included or not", "title", "abstract", "full text")])
    return t


MODELS = (["Step", "Phase 1", "Phase 2"], [
    ["Titles", "A gpt-oss-120b, B Qwen 3.8 27B, C gpt-oss-20b (Groq free; OpenRouter as overflow)",
     "A Nemotron 3 Ultra, B MiniMax M3.1 Flash, C dots.3 (each reviewer one model for all stages)"],
    ["Abstracts", "same three models as titles", "same as titles"],
    ["Abstract age check", "Nemotron 3 Ultra", "-"],
    ["Full text", "A Nemotron 3 Super, then Ultra (NVIDIA), B Gemma 4 31B, C dots.3", "same as titles"],
    ["Second look", "GLM-5.3 (OpenRouter)", "-"],
    ["Age check (full text)", "Nemotron 3 Ultra", "Nemotron 3 Ultra"],
    ["Third look", "DeepSeek V4.1 Flash (OpenRouter)", "-"],
    ["Codebook in the prompts", "v0.3.0: the rule text says 60 or over; 65+ applied by the age checks",
     "v0.4.0: the rule text says 65 or over"],
    ["Personas", "A neurologist, B machine-learning researcher, C research methodologist",
     "none: every reviewer is 'an independent reviewer'"],
    ["Settings", "temperature 0; full text up to 60,000 characters (Methods, participants, results first)", "same"],
])

RULES = [
    ("The model does not decide", "Every reviewer marks each rule (met / not met / unclear; applies / does not apply / "
     "unclear) with an exact quote. The code turns the marks into a decision. A quote that is not found word for word "
     "in the paper is discarded and that rule counts as unclear."),
    ("Titles and abstracts", "Exclude only when a rule clearly fails, with a quote. Unclear never excludes at these stages."),
    ("Full text", "Include only when every inclusion rule is met and no exclusion applies; exclude when a rule clearly "
     "fails, with a quote; otherwise unclear."),
    ("Phase 1: combining", "Titles: excluded only if all 3 reviewers exclude. Abstracts: majority (2 of 3; 2-1 splits "
     "flagged). Full text: majority; no majority goes on to the second look, the age check and the third look; "
     "what they cannot settle is left for human review."),
    ("Phase 2: combining", "Each reviewer goes through all three stages alone. Excluded when 2 reviewers exclude (at "
     "the stage of the second exclusion); included when 2 include; otherwise human review. Then the age check."),
    ("Age (65+)", "The age model only copies ages with quotes; the quotes are checked. Met: youngest participant or "
     "age criterion 65+, or mean/median 65+. Not met: mean/median under 65, or oldest under 65. Unclear: no quoted "
     "age. Not met excludes; an included paper whose age is unclear goes to human review."),
    ("Free full text only", "Papers without a free full text are not assessed and are not counted in any table."),
]


# --------------------------------------------------------------------------- output


def html_table(head: list[str], rows: list[list]) -> str:
    th = "".join(f"<th>{html.escape(str(h))}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>"


def page(pr: dict, tb: dict) -> str:
    sec = []
    sec.append("<h2>Part A. Results tables</h2>")
    for name, (head, rows) in tb.items():
        sec.append(f"<h3>{html.escape(name)}</h3>{html_table(head, rows)}")
    sec.append('<p class="note">Not assessed (no free full text, not counted above): phase 1 473 (310 paid access, '
               '163 free copies that could not be downloaded automatically); phase 2 461.</p>')
    sec.append("<h2>Part B. How the system works</h2><h3>Models</h3>" + html_table(*MODELS))
    sec.append("<h3>Decision rules (applied by the code, not by the models)</h3>"
               + html_table(["", ""], [[a, b] for a, b in RULES]))
    sec.append("<h2>Part C. The prompts, word for word</h2><p>Each step sends a <b>system prompt</b> (the "
               "instructions) and a <b>user prompt</b> (the paper or papers). The paper parts are shown with an "
               f"example paper (PMID {EXAMPLE[0]}); the full text is cut after {FT_SHOWN:,} characters here only. "
               "The model answers in a fixed form (named under each prompt; the full forms are in "
               "3_Prompts_plain_text/answer_forms.json).</p>")
    for ph, items in pr.items():
        sec.append(f"<h2 class='phase'>{ph}</h2>")
        for p in items:
            sec.append(f"<h3>{html.escape(ph)} · {html.escape(p['step'])}</h3><p class='who'>{html.escape(p['who'])}"
                       + (f" — {html.escape(p['note'])}" if p["note"] else "") + "</p>"
                       f"<h4>System prompt</h4><pre>{html.escape(p['system'])}</pre>"
                       f"<h4>User prompt (example)</h4><pre class='user'>{html.escape(p['user'])}</pre>"
                       f"<p class='who'>Answer form: {p['form']}</p>")
    css = """body{font:11pt/1.45 -apple-system,Helvetica,Arial,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem;color:#222}
h1{font-size:1.6rem}h2{margin-top:2rem;border-bottom:2px solid #2a6f6b;padding-bottom:.2rem}h2.phase{page-break-before:always}
h3{margin-top:1.4rem;color:#2a6f6b}h4{margin:.6rem 0 .2rem}table{border-collapse:collapse;width:100%;font-size:9.5pt;margin:.4rem 0}
th,td{border:1px solid #ccc;padding:.25rem .4rem;text-align:left;vertical-align:top}th{background:#e6f2f1}
pre{white-space:pre-wrap;font:8.5pt/1.35 Menlo,monospace;background:#f6f6f4;border:1px solid #ddd;padding:.6rem}
pre.user{background:#fbf7ee}.who,.note{color:#555;font-size:9.5pt}h3,h4{page-break-after:avoid}tr,pre{page-break-inside:auto}"""
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Screening prompts and results</title>"
            f"<style>{css}</style></head><body><h1>AI screening of the ADRD search: prompts and results</h1>"
            f"<p>Phase 1 (specialist panel with checks) and phase 2 (three independent reviewers, majority vote), "
            f"1,855 PubMed records, screening only. Prepared {date.today():%Y-%m-%d}.</p>{''.join(sec)}</body></html>")


def workbook(tb: dict, out: Path) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill

    wb = Workbook()
    ws = wb.active
    ws.title = "Tables"
    for name, (head, rows) in [*tb.items(), ("Models", MODELS), ("Decision rules", (["", ""], [list(x) for x in RULES]))]:
        ws.append([name])
        ws.cell(ws.max_row, 1).font = Font(bold=True, size=12)
        ws.append(head)
        for c in ws[ws.max_row]:
            c.font, c.fill = Font(bold=True), PatternFill("solid", fgColor="E6F2F1")
        for r in rows:
            ws.append(r)
        ws.append([])
    ws.column_dimensions["A"].width = 45
    for col in "BCDEFGHI":
        ws.column_dimensions[col].width = 18
    for name, path, cols in (("Phase 1 decisions", P1 / "final/decisions.csv",
                              ["pmid", "title", "year", "link", "stage", "outcome", "reason", "decided by", "evidence"]),
                             ("Phase 2 decisions", P2 / "final_age65.csv",
                              ["pmid", "title", "stage", "outcome", "reason", "reviewer A", "reviewer B", "reviewer C",
                               "before age rule"])):
        s = wb.create_sheet(name)
        s.append(cols)
        for c in s[1]:
            c.font, c.fill = Font(bold=True), PatternFill("solid", fgColor="E6F2F1")
        for r in read(path):
            s.append([r.get(c, "") for c in cols])
        s.freeze_panes = "B2"
        s.auto_filter.ref = s.dimensions
        s.column_dimensions["B"].width = 60
        for c in s["B"]:
            c.alignment = Alignment(wrap_text=False)
    wb.save(out)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"data/deliverables/{date.today():%Y-%m-%d}_screening_prompts_and_results")
    out = ROOT / ap.parse_args(argv).out
    (out / "3_Prompts_plain_text").mkdir(parents=True, exist_ok=True)
    pr, tb = prompts(), tables()
    doc = page(pr, tb)
    (out / "1_Screening_Prompts_and_Results.html").write_text(doc)
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={(out / '1_Screening_Prompts_and_Results.pdf').resolve()}",
                    (out / "1_Screening_Prompts_and_Results.html").resolve().as_uri()], check=True, capture_output=True)
    workbook(tb, out / "2_Results_Tables.xlsx")
    forms = {}
    for ph, items in pr.items():
        for i, p in enumerate(items, 1):
            name = f"{ph.replace(' ', '').lower()}_{i}_{p['step'].split('(')[0].strip('0123456789abcd. ').replace(' ', '_').lower()}.txt"
            (out / "3_Prompts_plain_text" / name).write_text(
                f"{ph} - {p['step']}\n{p['who']}\n{p['note']}\n\n===== SYSTEM PROMPT =====\n{p['system']}\n\n"
                f"===== USER PROMPT (example paper) =====\n{p['user']}\n\n===== ANSWER FORM =====\n{p['form']}\n")
            forms[p["form"]] = p["schema"]
    (out / "3_Prompts_plain_text/answer_forms.json").write_text(json.dumps(forms, indent=2) + "\n")
    (out / "README.txt").write_text(
        "AI screening of the ADRD search: prompts and results (phase 1 and phase 2)\n\n"
        "1_Screening_Prompts_and_Results.pdf   the results tables, how the system works, and every prompt word for word\n"
        "2_Results_Tables.xlsx                 the same tables, plus every paper's decision in each phase (filterable)\n"
        "3_Prompts_plain_text/                 each prompt as a text file; answer_forms.json = the answer forms\n")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
