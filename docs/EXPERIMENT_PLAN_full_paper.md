# Plan: architecture x model experiments for the full paper (drafted 2026-12-23)

## Why
The research question (professor, 2026-12-23): does the **architecture** of a multi-agent review system change
the results of a systematic review? Experiments 1 and 2 cannot answer this cleanly, because they differ in
more than architecture:

| | Experiment 1 | Experiment 2 |
|---|---|---|
| Architecture | Panel with expert roles, vote at every stage, extra checks | 3 independent reviewers, majority vote at the end |
| Models | gpt-oss-120b/20b, Qwen 3.8, Gemma 4, Nemotron 3, dots.3 | Nemotron 3 Ultra, MiniMax M3.1 Flash, dots.3 |
| Codebook | v0.3 (65+ applied afterwards) | v0.4 (65+) |

Professor's suggestion: also compare **different models**, and merge this with the current work.

The one clean architecture effect we already have holds the models fixed (Experiment 2 reviewers, voting rule only):
unanimous 346, majority 459, any-include 601 included out of 1,112 papers.

## Design: 2 x 2, everything else fixed
- **Factor 1, architecture:** Panel (Experiment 1 design) vs Independent (Experiment 2 design).
- **Factor 2, models:** model set M1 vs model set M2, three different model families in each, all available now.
- **Held fixed:** codebook v0.4 (65+), prompts, age rule, pool.
- **Pool:** the 300-paper human sample (`data/deliverables/2026-12-01_human_sample_DRAFT/sample_pmids.txt`,
  PMC free full text, seed 20261201). Once two people screen it, every arm gets accuracy on the same papers.
- **Optional arm:** one model playing all three roles (same-model team vs mixed-model team) in each architecture.

| Run | Architecture | Models |
|---|---|---|
| E3 | Panel | M1 |
| E4 | Independent | M1 |
| E5 | Panel | M2 |
| E6 | Independent | M2 |

Experiments 1 and 2 stay in the paper as the full-scale runs on all 1,855 records.

## Outcomes
- Included, excluded and sent to human review per arm.
- Paired comparison: architecture effect within each model set; model effect within each architecture
  (agreement, Cohen kappa, McNemar test on the paired decisions).
- Agreement within each team (Fleiss kappa, Gwet AC1) at each stage.
- Accuracy against the human sample (sensitivity, specificity, work saved), once it is screened.
- Cost and run time.

## Before running
1. Check which models answer today. dots.3 (OpenRouter, 404) and GLM-5.3 (NVIDIA, 410) are gone; Groq's free tier
   cannot take full texts (8,000 tokens per minute).
2. Pick M1 and M2, then pilot each arm on 20 papers.
3. Confirm the panel pipeline runs with codebook v0.4 and the phase 2 models (both pipelines are config driven).
4. Disk: 2.3 GB free on 2026-12-23. The LLM cache is 54 MB, so this is enough, but keep an eye on it.
