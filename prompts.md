# Kaggle Competition Research & Analysis Prompts

Reusable copy-paste prompts for documenting and analyzing Kaggle competitions in this repository **without downloading large competition data files**.

All CLI and Python SDK commands referenced below live in [`./commands.md`](./commands.md).

---

## Folder Layout Convention

Every competition gets its own directory at the repo root with the following layout:

```text
./<competition_dir>/
├── analysis/
│   └── <competition>_competition_and_1st_place_report.md
└── competition_details/
    ├── README.md
    ├── competition_metadata.csv
    ├── files.csv
    ├── leaderboard.csv
    ├── discussion_topics.csv          # plus _p2.csv, _p3.csv if paginated
    ├── top_kernels.csv
    ├── pages.csv
    ├── pages/                         # one .md file per overview page
    ├── 1st_place_solution.md          # added in Step 2
    ├── 1st_place_solution_topic.json  # added in Step 2
    ├── host_and_key_discussions.json  # added in Step 2
    ├── community_solutions_and_findings.json  # added in Step 2
    ├── 1st_place_kernel/              # added in Step 2
    └── reference_kernels/             # added in Step 2
```

---

## Prompt 1 — Pull Actual Competition Details Only

Use this first to gather metadata, overview pages, file sizes, leaderboard, discussion index, and top kernels list—without downloading data files or solution writeups.

```markdown
Following the layout of `./neurips_2024_belka` (and `./cafa_5_protein_function_prediction`), pull the competition details for:
<KAGGLE_COMPETITION_URL>

Use the commands from `./commands.md` (Section 2).

Constraints:
- Do NOT download any competition data files (metadata/file sizes only).
- Do NOT pull solution writeups or notebooks yet—focus strictly on actual competition details.
- Save outputs under `./<competition_dir>/competition_details/` (with `pages/*.md` and an index `README.md`) and create an empty `./<competition_dir>/analysis/` directory.
- Verify disk usage at the end to confirm no data files were downloaded.
- Return a concise summary of the competition (URL, task, metric, timeline, prizes, team count, top LB score, file inventory/sizes, and created file links).
```

---

## Prompt 2 — Pull Winning Writeups, Host Discussions & Reference Notebooks

Run this after reviewing the initial competition details.

```markdown
Move on to pulling winning writeups, host discussions, and reference notebooks for `./<competition_dir>` (`<COMP_SLUG>`), using `./commands.md` (Sections 3–4).

Instructions:
1. Check `discussion_topics.csv` and paginate further (`--page-token 2`, `3`, etc.) as needed to find the top winning solution writeups (1st through at least 5th–6th place, plus notable shakeup/insight threads).
2. Fetch full post bodies and top comments via the Kaggle Python SDK (`api.forums_topic_show(tid)`):
   - Save the 1st-place writeup to `competition_details/1st_place_solution.md` (and raw topic JSON to `1st_place_solution_topic.json`).
   - Save host announcements, metric/split/rescore threads, and key domain discussions to `competition_details/host_and_key_discussions.json`.
   - Save top winning solutions (2nd–6th+, notable shakeup analyses, and diverse community methods) to `competition_details/community_solutions_and_findings.json`.
3. Search for notebooks published by the winning authors (`kaggle kernels list --user <author> --competition <COMP_SLUG> --csv`) and pull them with `-m` into `competition_details/1st_place_kernel/`. If `kernel-metadata.json` lists linked datasets, inspect file sizes first with `kaggle datasets files` and only download tiny code/config files—NEVER download large data files.
4. Pull the most informative reference notebooks from `top_kernels.csv` (official metric/submission guide, key EDA, validation strategy, homology/domain baselines, and diverse model families) into `competition_details/reference_kernels/`.
   - **Important:** Download each notebook into its own temporary subfolder when running in parallel to avoid Kaggle CLI temp-file collisions, then flatten `reference_kernels/` afterward.
5. Verify disk usage (should stay ~a few hundred KB to a few MB) and summarize all pulled writeups, discussions, and notebooks.
```

---

## Prompt 3 — Generate the Thorough, Domain-Friendly Analysis Report

Use this once Steps 1 and 2 are complete. It explicitly requires deep technical rigor **and** clear, first-principles explanations for readers with no background in the competition's domain (whether that's biology, chemistry, medicine, FMCG/retail, finance, physics/gravitational waves, LLM fine-tuning, mathematical reasoning, or anything else).

```markdown
Write a thorough, detailed analysis report for `<COMP_NAME>` at:
`./<competition_dir>/analysis/<competition_slug>_competition_and_1st_place_report.md`

Use ONLY the pulled local artifacts in `./<competition_dir>/competition_details/` as your primary evidence (pages, CSVs, `1st_place_solution.md`, `host_and_key_discussions.json`, `community_solutions_and_findings.json`, `1st_place_kernel/`, and `reference_kernels/`). Inspect notebooks without executing them (see `./commands.md` Section 5.1).

### Audience & Explanation Standard (Critical)
- Assume the reader is strong in general software engineering / machine learning, **but has NO background in the competition's specific domain** (it could be biology, medicine, FMCG/retail, finance, physics/gravitational waves, LLM fine-tuning, math reasoning, remote sensing, sports analytics, etc.).
- **Never drop domain jargon unexplained.** Whenever a domain-specific concept, measurement process, data-generating mechanism, identifier, specialized file format, taxonomy/hierarchy, metric weighting scheme, or target appears, explain it thoroughly from first principles:
  - What it is in plain English (with a concrete analogy where helpful).
  - Why practitioners/researchers care about it in the real world.
  - How it actually turns into rows, columns, labels, sequences, signals, graphs, or numbers inside the ML dataset.
- Include a **Glossary / Domain Concepts Cheat Sheet** near the beginning or inline callout boxes for dense sections.
- Use simple Markdown tables and Mermaid diagrams (`flowchart`, `sequenceDiagram`, etc.) where they clarify real-world pipelines, data hierarchies, validation splits, or model architectures.

### Required Report Structure
1. **Executive Summary** — Concise overview of the problem, winning score vs. field, what actually drove the win, and top 3–5 lessons.
2. **What the Competition Was About (Domain Deep-Dive)**
   - Real-world motivation and context (scientific, industrial, or algorithmic).
   - Detailed step-by-step explanation of the process, assay, simulation, sensor, business workflow, or curation pipeline that produced the data (no assumed domain knowledge).
   - Detailed breakdown of the targets/labels (what each class, metric target, or output means in plain English) and any important quirks (e.g., partial labels, prospective/future ground truth, control baselines, censoring).
   - Logistics: hosts, timeline, deadlines, prizes, team count, submission format, compute/code constraints.
3. **What the Data Was Like**
   - File inventory, sizes, and storage footprint (noting metadata-only inspection if raw data wasn't downloaded).
   - Exact schema and input representations (e.g., tabular features, time series, waveforms, text/prompts, specialized domain strings or graphs) — explain each format with a concrete decoded example.
   - Training set anatomy: scale, duplicates, combinatorial/hierarchical/temporal structure, missingness, and class imbalance.
   - Test set anatomy: public vs. private split, distribution shifts, OOD/unseen regimes, and any leak/grouping structures (e.g., entities, time windows, stores/SKUs, species, molecules, instruments).
4. **Evaluation Metric & Core Challenges**
   - Mathematical definition of the metric **and** an intuitive plain-English walkthrough with a tiny worked example showing how different mistakes are penalized.
   - Any mid-competition metric changes, rescores, or calibration traps.
   - Core ML/engineering challenges: scale/I/O, extreme imbalance, memorization/leakage traps, OOD generalization, and public-to-private leaderboard shakeup (citing specific shakeup posts if available).
5. **How the 1st Place Solution Tackled It**
   - High-level philosophy and team background.
   - Data consolidation, cleaning, filtering, and external/public datasets or pre-trained models used.
   - Exact validation split design (and why it matched—or didn't match—the private test).
   - Feature engineering, tokenization, embeddings, or domain-specific transformations.
   - Detailed model architecture(s), multi-stage pipelines, pre-training/fine-tuning stages, loss functions, regularization, and ensembling/post-processing (including exact dimensions, hyperparameters, and CV/LB progression where reported).
   - Compute/runtime notes and caveats in the published code.
6. **Other Top Solutions, What Did Not Work & Comparative Perspective**
   - Summary table comparing 1st through 5th–10th place (scores, model families, key tricks, validation strategy, ensembling).
   - Negative experiments / failed ideas reported by winners and top teams (and *why* they failed).
   - Key findings from community EDA, non-ML/domain baselines, or shakeup analyses.
7. **Key Takeaways & Local Source Artifacts**
   - Actionable ML/domain takeaways transferable to future competitions.
   - Clickable `file://` links to every local file referenced in the report.

### Quality Rules
- Be thorough, concrete, and quantitative—quote exact scores, dates, dimensions, and formulas from the source files.
- Never fabricate missing numbers; if something is not in the pulled artifacts (e.g., raw dataset row counts because data files were not downloaded), explicitly note it as unavailable or attribute it to the specific EDA notebook/discussion that reported it.
- Clearly distinguish facts from the artifacts vs. explanatory analogies.
```

---

## Prompt 4 — Generate a Cross-Competition Synthesis Report

Use this after you have individual analysis reports for two or more competitions and want to extract transferable learnings across all of them.

```markdown
Analyze the following individual competition analysis reports and generate a comprehensive cross-competition synthesis report at:
`./cross_competition_analysis_report.md` (or `./analysis/<topic>_synthesis_report.md` if grouping a subset)

### Input Analysis Files
- `<PATH_TO_REPORT_1>`
- `<PATH_TO_REPORT_2>`
- `<PATH_TO_REPORT_3>`
- *(add more paths as needed, or scan `./*/analysis/*_report.md`)*

Base your synthesis strictly on the content of the listed report files (do NOT fabricate numbers or assume techniques not mentioned in them).

### Audience & Explanation Standard
- Assume the reader is strong in general software engineering / machine learning, **but has NO background in any of the competitions' specific domains** (biology, chemistry, medicine, FMCG/retail, physics/gravitational waves, LLM fine-tuning, math reasoning, etc.).
- Whenever you compare domain-specific concepts across competitions, briefly re-anchor what each means in plain English so the comparison stands on its own without forcing the reader to jump back to every source report.

### Required Report Structure
1. **Executive Summary** — High-level verdict on the biggest recurring winning patterns, biggest divergences, and top transferable lessons across the analyzed competitions.
2. **Competition Similarity & Difference Matrix**
   - Side-by-side comparison table across all competitions covering: domain & real-world task, problem type (classification/regression/ranking/generation), input modalities & scale, label/target structure (imbalance, hierarchy, partial/prospective labels), evaluation metric & calibration quirks, train/test split & OOD shift, grouping/leakage traps, public-to-private shakeup, winning score vs. runner-up margin, and dominant model families.
   - Prose analysis of **what makes these competitions fundamentally similar** (shared structural/ML bottlenecks) vs. **fundamentally different** (where naive analogies break down).
   - Optional Mermaid diagram mapping competitions along key axes (e.g., data modality, OOD hardness, or pipeline stage).
3. **What Worked Consistently Across Competitions**
   - Recurring winning strategies across validation design, feature/representation engineering, pre-training/self-supervision, loss/regularization choices, model architectures, ensembling, post-processing, and compute/iteration speed.
   - For each pattern, cite concrete evidence (scores, deltas, teams/models) from **every** competition where it appeared.
4. **What Worked for Some, Failed for Others, or Hurt Performance**
   - Structured comparison table + detailed breakdown of **context-dependent techniques** (e.g., validation schemes, label smoothing, pseudo-labeling, external data, heavy ensembles, GBDT vs. DL vs. CNN/Transformer/GNN, tabular→image transforms, post-processing).
   - For each technique, explain:
     - Where it **helped** (and by how much, citing the report).
     - Where it **failed or impacted negatively** (and by how much, citing the report).
     - **Why** the outcome flipped (data regime, label noise, metric sensitivity, sample size, OOD shift, compute budget, leakage, etc.).
5. **Cross-Pollination: Transferring Approaches Between Competitions**
   - For every meaningful pair (or direction `Competition A → Competition B`), evaluate: **Could a winning idea, representation, pre-training stage, validation trick, loss, or ensembling method from A be applied to B?**
   - Classify each idea clearly as **High Potential**, **Conditional / Needs Adaptation**, or **Unlikely / Poor Fit**.
   - Explain *how* you would adapt it concretely, what bottleneck in B it would address, and what risks/failure modes to watch for (e.g., leakage, compute, metric mismatch).
6. **Practical Playbook & Decision Checklist for Future Competitions**
   - A concise, actionable checklist organized by competition phase (Problem framing → CV/split → Baseline → Representation/Pre-training → Modeling → Ensembling & Post-processing) summarizing when to reach for each technique based on the signals observed across these competitions.
7. **Source Reports Referenced**
   - Clickable `file://` links to every individual analysis report analyzed.

### Quality Rules
- Be thorough, analytical, and concrete—always tie claims to exact scores, deltas, model names, and sections from the input reports.
- Distinguish clearly between **observed facts** in the reports vs. **speculative transfer hypotheses** in the Cross-Pollination section.
- If a technique was tried in one competition and simply *not reported* in another, mark it as "Not reported" rather than assuming it failed or wasn't used.
```

---

## All-in-One Prompt (Optional)

If you want to run all three steps for a new competition in a single request:

```markdown
Following `./commands.md` and the conventions in `./neurips_2024_belka`, do a complete no-data-download research pass and deep-dive report for:
<KAGGLE_COMPETITION_URL>

Execute all 3 stages in order:
1. Pull competition details only (metadata, `pages/*.md`, file sizes, leaderboard, discussion index, `top_kernels.csv`, index `README.md`) into `./<competition_dir>/competition_details/`. Never download large data files.
2. Paginate discussions as needed, pull 1st-place writeup + host discussions + top winning/shakeup solution threads via Python SDK (`api.forums_topic_show`), and pull winner + key reference notebooks (into separate subfolders during parallel pulls to avoid temp-file collisions, then flatten `reference_kernels/`).
3. Write a thorough, detailed analysis report at `./<competition_dir>/analysis/<competition_slug>_competition_and_1st_place_report.md` following **Prompt 3** in `./prompts.md`—assuming the reader has NO background in the competition's domain (whatever it is: biology, FMCG, physics, LLM fine-tuning, math, etc.), so every domain concept, data-generating process, identifier, and metric must be explained deeply from first principles.

Report disk usage at the end and link all created files.
```
