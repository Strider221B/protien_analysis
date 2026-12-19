# Mechanisms of Action (MoA) Prediction (`lish-moa`) — Competition & 1st Place Solution Report

> **Evidence Scope:** Every competition fact, number, score, architecture detail, hyperparameter, and discussion quote in this report comes exclusively from locally pulled artifacts under [`./lish_moa/competition_details/`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/). Raw competition CSV files were **not** downloaded (metadata inspection only via `files.csv`), so any exact dataset statistics (e.g., training row counts, drug frequencies, target sparsity) are explicitly attributed to the specific local EDA notebook or discussion post that reported them. Plain-English analogies used to explain biology concepts are clearly marked as explanatory analogies rather than dataset facts.

---

## Glossary / Domain Concepts Cheat Sheet

Before diving into the competition, here is a plain-English translation of every biology, pharmacology, and data-science concept that appears in this report.

| Term | Plain-English Meaning | Analogy | Why Practitioners Care | How It Appears in the Dataset |
| --- | --- | --- | --- | --- |
| **Mechanism of Action (MoA)** | The specific biochemical interaction through which a drug produces its biological effect (typically which target protein it binds to and whether it turns that protein up or down). | The "wiring action" of a key—does it open a lock, jam it shut, or trip an alarm? | Historically, drugs like paracetamol (acetaminophen) were used for decades before scientists knew *how* they worked. Modern drug discovery starts from disease-linked proteins and designs molecules to modulate them. | Binary target columns in `train_targets_scored.csv` (206 scored MoAs) and `train_targets_nonscored.csv` (402 optional MoAs), e.g., `nfkb_inhibitor`, `cyclooxygenase_inhibitor`, `dopamine_receptor_antagonist`. |
| **Assay** | A controlled lab experiment designed to detect or measure the presence or functional activity of a biological molecule or cellular response. | A standardized "diagnostic benchmark suite" run on living cells instead of software. | Assays turn invisible molecular interactions inside living cells into repeatable numerical measurements. | Each row (`sig_id`) represents one experimental run of a combined gene-expression + cell-viability assay on a pooled cell sample. |
| **Gene Expression (`g-` features) & L1000 Assay** | How actively a specific gene is being read/transcribed into RNA instructions inside cells when exposed to a drug, measured using the Broad Institute's **L1000** assay. | Checking which "dashboard warning lights" brighten (upregulated) or dim (downregulated) after pressing a button. | Signaling pathways turn specific sets of genes up or down. Observing the expression signature hints at which upstream protein the drug hit. | 772 continuous numeric columns (`g-0` to `g-771`), roughly zero-centered, quantile-normalized, and clipped to `[-10, +10]`. Actual gene names were anonymized during the competition (and mapped post-competition via GitHub repo `LISHarvard/moa_challenge`). |
| **Cell Viability (`c-` features) & PRISM Assay** | Whether—and how strongly—a particular type of human cell survives or dies after drug treatment, measured simultaneously across a pool of 100 cell lines using **PRISM** (a bead-based biological barcode assay). | Testing one chemical on 100 different "canary species" in the same chamber to see which survive and which collapse. | Some drugs (like antibiotics or targeted cancer therapies) selectively kill certain cell types while sparing others; survival patterns fingerprint the drug's action. | 100 continuous numeric columns (`c-0` to `c-99`), strongly correlated with each other (often `r = 0.75–0.90` among the first 10 columns), negatively skewed with heavy spikes near `-10` (severe toxicity/cell death). |
| **Cell Line** | A standardized population of human cells grown continuously in the lab (often originating from a specific tissue or tumor type) so scientists can repeat experiments reliably. | Standardized "test rigs" or VM images representing 100 distinct tissue profiles. | Pooling 100 cell lines in one sample avoids having to guess in advance which cell type will respond to a new drug. | Each `c-` column corresponds to one anonymized cell line (100 total). |
| **Treatment Compound vs. Control Vehicle (`cp_type`)** | Whether a sample actually received an experimental drug (`trt_cp`) or a harmless carrier liquid with no drug—commonly **DMSO** (dimethyl sulfoxide)—called a **control perturbation** (`ctrl_vehicle` in docs / `ctl_vehicle` in actual CSVs). | The "A/B test placebo arm" that measures baseline background noise when nothing active is added. | Controls have **no MoA** (all targets are 0), but they capture lab/instrument variance and serve as a baseline to tell whether a drug did anything at all. | Categorical column `cp_type` (`trt_cp` vs. `ctl_vehicle`, ~8% controls in train). Note the typo mismatch between `data-description.md` (`cp_vehicle`/`ctrl_vehicle`) and the actual CSV values (`trt_cp`/`ctl_vehicle`). |
| **Dose (`cp_dose`) & Duration (`cp_time`)** | How much drug was added (`D1` or `D2`, encoding high vs. low concentration) and how long the cells incubated before measurement (`24`, `48`, or `72` hours). | "Signal amplitude" and "observation timestamp" in a step-response experiment. | Higher doses generally trigger stronger responses. Some drugs act irreversibly (still visible at 72h), while others wear off and look like controls by 72h. | Categorical/discrete columns `cp_dose` (`D1`, `D2`) and `cp_time` (`24`, `48`, `72`). Most drugs appear at least 6 times (`2 doses × 3 durations`). |
| **Inhibitor / Antagonist / Agonist / Activator** | Suffixes describing *how* a drug modulates its protein target: **inhibitors** block enzyme activity; **antagonists** block receptors from firing (turning off signals); **agonists** mimic natural ligands to turn receptors *on*; **activators** boost enzyme/pathway activity. | "Mute/stop button" (inhibitor/antagonist) vs. "play/accelerate button" (agonist/activator). | Opposite actions on the same receptor (e.g., `adrenergic_receptor_agonist` vs. `adrenergic_receptor_antagonist`) produce opposite downstream cellular signatures. | Over 50% of scored MoA column names end in `inhibitor`; `antagonist` and `agonist` each represent roughly 15% (same pattern in non-scored targets). |
| **Signaling Pathway (e.g., cAMP)** | A chain of protein-to-protein biochemical switches inside a cell that translates an external molecule binding at the surface into changes in gene expression inside the nucleus. | An event-driven microservice pipeline ending in a config/database write (`gene expression`). | Explains *why* two different molecules cause opposite `g-` shifts (e.g., forum example from Matt: `PGE_2` activating vs. `LTB_4` inhibiting a cAMP cascade). | Indirectly observed as correlated clusters of `g-` features turning up or down together. |
| **Quantile Normalization** | A preprocessing step applied by the organizers to make statistical distributions across assay measurements comparable (paired with other upstream preprocessing and clipping at `±10`). | Histogram matching across photos taken with slightly different camera exposures. | Biological lab runs suffer from systematic shifts (batch effects); normalization aligns measurements onto a common scale. | Upstream of the provided CSVs; competitors then applied per-column `QuantileTransformer` ("RankGauss") on top of the already-normalized CSVs to pull heavy tails toward Gaussians. |
| **Batch Effect** | Systematic non-biological variation caused by different machines, reagents, plates, operators, or lab days rather than by the drug itself. | Sensor drift or lighting changes across data-collection centers. | Models trained on random splits can accidentally memorize batch artifacts or drug identity instead of generalizable biology. | Motivates both sample-level normalization (2nd place) / `LayerNorm` (36th place) and drug-grouped validation (`train_drug.csv`). |
| **`sig_id` & `drug_id`** | `sig_id` is the unique identifier for a single experimental profile (signature). `drug_id` is an anonymized hash identifying the chemical compound tested (provided mid-competition in `train_drug.csv` for train only). | `sig_id` = event log row ID; `drug_id` = user/entity ID whose repeated measurements share the exact same label vector. | Because the same drug was tested at least 6 times (`2 doses × 3 durations`) and 9 drugs appear >18 times (control `cacb2b860` = 1,866 rows; top treated drug `87d714366` = 718 rows), random K-fold splits leak drug identity between train and validation! | `sig_id` joins all tables (`train_features`, `train_drug`, `train_targets_scored`, `train_targets_nonscored`). `drug_id` exists **only** in `train_drug.csv`, not in `test_features.csv`. |

---

## 1. Executive Summary

The **Mechanisms of Action (MoA) Prediction** competition (`lish-moa`), hosted by the **Connectivity Map** team at the Broad Institute of MIT and Harvard, the **Laboratory for Innovation Science at Harvard (LISH)**, and the **NIH LINCS** program from **September 3 to November 30, 2020**, challenged **4,373 teams** competing for **\$30,000** in prizes to predict a drug's biological mechanism(s) from high-dimensional cellular response profiles. Given **772 gene expression measurements** (`g-0`–`g-771`), **100 cell viability measurements** (`c-0`–`c-99`), and **3 experimental metadata fields** (`cp_type`, `cp_time`, `cp_dose`), participants predicted calibrated probabilities across **206 binary scored MoA targets** under **mean column-wise binary log loss** (lower is better), with an optional **402 non-scored MoA targets** provided for training only.

### Winning Score vs. the Field

| Rank | Team | Private LB Log Loss | Margin vs. 1st | Note |
| ---: | --- | ---: | ---: | --- |
| **1st** | **Hungry for gold🥇🥇** (Mark Peng, Nischay Dhankhar, Kibuna, Poteman) | **0.01599** | — | 7-model weighted blend (MLPs + 2-stage NN/TabNet + 2-heads ResNet + **2 DeepInsight 2D CNNs**). Best CV 5-model blend also scored **0.01601** (5th-place tie). |
| **2nd** | **tmp** (baosenguo) | **0.01599** | +0.00000 (tie to 5 decimals) | Anchored by a breakout **1D-CNN** (`0.01601` single model private!) + TabNet + DNN. |
| **3rd** | **Jixian Zhang & Shiji Qiao** (Duck Quake / Correlation) | **0.01600** | +0.00001 | Control-difference data augmentation (`x + ctl1 - ctl2`), KS-test/std feature pruning; unchosen submission scored `0.01598`. |
| **4th** | **Kanna Hashimoto with Friends** | **0.01600** | +0.00001 | Multi-family ensemble (NN, TabNet, SVM, XGBoost) + 2D-CNN stacking; drug-ID post-processing hurt (`0.01600 → 0.01618`). |
| **5th** | **YuyaAnna** | **0.01602** | +0.00003 | Reported in leaderboard CSV (topic `200533` not pulled locally). |
| **6th** | **MoooooooA** | **0.01602** | +0.00003 | Top-20 leaderboard CSV. |
| **20th** | **submission.csv** | **0.01607** | +0.00008 | Gold/top-20 cutoff was compressed to just **0.00008** log loss across the top 20 teams! |

*(Source: [`leaderboard.csv`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/leaderboard.csv), [`1st_place_solution.md`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/1st_place_solution.md), and [`community_solutions_and_findings.json`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/community_solutions_and_findings.json). Note: On the Public LB, top scores were around `0.01805–0.01823`, roughly `0.002–0.003` higher than Private LB due to rare-target sampling shift explained in Section 4.)*

### What Actually Drove the Win

1. **Extreme architectural diversity on tabular data:** Hungry for gold won not by squeezing another `0.00002` out of a single MLP, but by fusing **shallow MLPs, multi-stage non-scored-to-scored stacking, TabNet, a 2-headed ResNet, and two DeepInsight 2D CNNs** (EfficientNet-B3 NoisyStudent and ResNeSt-50 `fast_2s2x40d`). Because the CNNs projected tabular features into spatial 2D feature maps and kept control rows, their prediction correlation with standard NNs dropped to **0.63–0.73 on LB submissions** (and **0.52–0.70 on OOFs**), adding **~0.00008 Private LB improvement** by themselves—the entire gap between **1st place (`0.01599`) and ~20th place (`0.01607`)**.
2. **Exploiting the 402 non-scored MoA targets:** Both via **transfer learning** (2-heads ResNet pre-trained on non-scored targets, then fine-tuned with freeze/unfreeze loops) and **multi-stage meta-feature stacking** (Stage-1 NN predicts 332 active non-scored targets → RankGauss-transformed into Stage-2 inputs).
3. **Aggressive anti-overfitting regularization:** Label smoothing (preventing extreme log-loss penalties on rare classes), weight decay, multi-seed / 5-to-10-fold averaging, Swap Noise augmentation (for DeepInsight CNNs), and dropping/zeroing control perturbations at inference.
4. **Avoiding fatal Public-LB overfitting traps:** While the 3rd-place Public team (Chris Deotte's team, `0.01805` public) plunged to **118th Private** after post-processing predictions to match the shifted Public LB distribution (their un-post-processed simple average would have scored **0.01603 / 11th place Gold**), and Yirun Zhang (`gogo827jz`, 2nd Public) fell to **560th Private**, Hungry for gold kept their blend simple, relied on un-hacked weighted averages, and delivered **both** 1st place (`0.01599`) and a CV-optimized 5-model backup (`0.01601`, tied 5th Private).

### Top 5 Transferable Lessons

- **Never dismiss CNNs on tabular data:** Both 1st place (2D DeepInsight CNNs) and 2nd place (1D-CNN with learned feature ordering) proved convolutional inductive biases yield massive accuracy and diversity gains over MLPs/GBDTs on high-dimensional continuous biological tables.
- **Always diagnose large CV–LB gaps before post-processing:** Here, the **~0.003 CV–LB gap** came from Public Test having rare targets inserted in multiples of 6 (making rare target base rates ~6× higher than train), while Private Test mirrored Train. Post-processing toward Public LB poisoned Private LB.
- **Entity/group leakage invalidates naive CV:** Releasing `train_drug.csv` mid-competition exposed that naive `MultilabelStratifiedKFold` leaked repeated profiles of the same drug across folds, creating an optimistic `~0.015` CV vs. realistic `~0.017` drug-stratified CV.
- **Multi-label auxiliary targets act as powerful inductive bias:** Even though the 402 non-scored targets are *absent at test time*, predicting them as pre-training targets or stacked meta-features consistently improved scored-target generalization.
- **In ultra-flat log-loss competitions, calibration and probability diversity beat single-model tuning:** The top 20 teams sat within `0.00008` log loss. A `0.00008` boost from genuinely uncorrelated models (0.63–0.73 Pearson `r`) was decisive.

---

## 2. What the Competition Was About (Domain Deep-Dive)

### 2.1 Real-World Motivation: From Serendipity to Targeted Drug Discovery

In the 20th century, many blockbuster medicines—such as **paracetamol** (known in the US as acetaminophen)—were discovered from natural products or traditional remedies and prescribed to millions of patients decades before anyone understood how they worked inside the human body.

Modern pharmaceutical discovery flips that workflow around:
1. Scientists identify a specific **protein** implicated in a disease (for example, an enzyme driving inflammation or a receptor driving tumor growth).
2. Chemists screen libraries of small molecules to find compounds that **modulate** (turn up, turn down, or block) that protein.
3. The shorthand label describing *which protein a drug hits and how it modulates it* is its **Mechanism of Action (MoA)**.

Understanding a candidate drug's MoA matters for three practical reasons: validating whether a molecule actually engages the intended disease pathway, anticipating side effects/toxicity (caused by unintended "off-target" MoAs), and **drug repurposing** (finding new uses for existing approved drugs—the focus of the companion paper Corsello et al., *Nature Cancer*, 2020, cited in [`useful-links.md`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/pages/useful-links.md)).

### 2.2 Step-by-Step: How the Assay Pipeline Produced This Dataset

Instead of guessing which single human tissue type a drug might affect, the **Connectivity Map** team at the Broad Institute combined two high-throughput biological assays into a **single simultaneous experiment** per drug-dose-time condition (Subramanian et al., *Cell*, 2017; Corsello et al., *Nature Cancer*, 2020; Matt's domain primer, Topic `184005`):

```mermaid
flowchart LR
    A["Candidate Drug<br/>or Control (DMSO)"] --> B["Pool of 100<br/>Human Cell Lines<br/>(Barcoded)"]
    B --> C["Wait cp_time<br/>(24h / 48h / 72h)<br/>at Dose cp_dose (D1 / D2)"]
    C --> D["L1000 Assay<br/>(Gene Expression)"]
    C --> E["PRISM Assay<br/>(Cell Viability)"]
    D --> F["772 Gene Features<br/>(g-0 ... g-771)"]
    E --> G["100 Cell Features<br/>(c-0 ... c-99)"]
    F --> H["Quantile Normalization<br/>& Clipping [-10, +10]"]
    G --> H
    H --> I["One Row (sig_id)<br/>875 Input Features"]
```

1. **Cell pooling:** Scientists prepare a mixture ("pool") containing **100 different human cell lines**, each tagged with a unique genetic barcode so measurements can later be deconvolved. (Think of 100 different Docker containers running in parallel, each tagged with a unique ID.)
2. **Perturbation (`cp_type`, `cp_dose`, `cp_time`):**
   - A small molecule (`trt_cp`)—or a harmless solvent control such as **DMSO** (`ctl_vehicle`)—is added to the cell pool.
   - Experiments run at **two concentrations** (`cp_dose`: `D1` or `D2`, encoding high vs. low dose; exact mapping was asked on the forum and not confirmed in the pulled host snippets) and are measured after **three incubation durations** (`cp_time`: `24`, `48`, or `72` hours).
   - Each drug is typically profiled across all `2 × 3 = 6` combinations (and some reference drugs many more times).
3. **Dual readout inside the same sample:**
   - **Gene Expression (`L1000` assay → `g-0` to `g-771`):** Measures how much each of **772 genes** is turned up or down relative to baseline. Why does this reveal MoA? Consider Matt's forum example (Topic `184005`): in the **cAMP signaling pathway**, molecule `PGE_2` binds a receptor and *activates* the cascade, driving target gene expression **up**; molecule `LTB_4` binds a receptor and *inhibits* the cascade, driving expression **down**. Even without knowing the gene names (anonymized during the contest), the ML model sees a 772-dimensional "fingerprint" of which switches flipped.
   - **Cell Viability (`PRISM` assay → `c-0` to `c-99`):** A bead-based barcode readout measuring whether each of the **100 cell lines** grew, stalled, or died. For example, a drug toxic to one class of cells creates deep negative viability spikes in those `c-` features while leaving unrelated cells near 0.
4. **Normalization & anonymization:** The Broad/LISH team quantile-normalized the raw biological readouts (plus additional preprocessing referenced in the forum) and clipped values to `[-10, +10]`. They anonymized:
   - Row IDs → `sig_id`
   - Chemical compounds → `drug_id` (released **only** for training, mid-competition on November 3, 2020)
   - Gene names → `g-0` … `g-771` (released post-competition on Dec 28, 2020 at `github.com/LISHarvard/moa_challenge`)
   - Cell line names → `c-0` … `c-99`

> **Important conceptual subtlety (from forum Q&A in Topic `184005`):** A reader naturally asks, *"If there are 100 cell lines and 772 genes, why aren't there `772 × 100 = 77,200` gene columns?"* Because the L1000 gene expression readout measures a **pooled/aggregate** signature across the sample, whereas PRISM reads out barcoded survival individually for each of the 100 cell lines.

### 2.3 Targets & Labels: What You Are Actually Predicting

- **Formulation:** **Multi-label binary classification** (NOT mutually exclusive multi-class). A single drug can interact with **0, 1, 2, or up to 7** biological mechanisms simultaneously.
- **Scored targets (`train_targets_scored.csv`):** **206 binary columns** (`0` or `1`). These are the targets evaluated on the leaderboard.
  - Column names follow `<biological_target>_<action>`, e.g.:
    - `nfkb_inhibitor` — blocks the NF-κB protein complex (largest class: **832 positive rows**).
    - `cyclooxygenase_inhibitor` — blocks COX enzymes (same enzyme family targeted by common painkillers like ibuprofen/aspirin).
    - `dopamine_receptor_antagonist` — blocks dopamine receptors from receiving signals.
    - `atp-sensitive_potassium_channel_antagonist` and `erbb2_inhibitor` — rarest classes (**only 1 positive row each** in train!).
  - Based on Heads or Tails's EDA ([`explorations-of-action-moa-eda.Rmd`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/reference_kernels/explorations-of-action-moa-eda.Rmd)), more than **50%** of class names end in `inhibitor`, roughly **15%** end in `antagonist`, and roughly **15%** end in `agonist`.
- **Non-scored targets (`train_targets_nonscored.csv`):** **402 additional binary MoA columns** for the exact same training `sig_id` rows. They are **not** in the test set and **not** scored—provided purely as optional auxiliary labels (e.g., for multi-task learning, transfer learning, or Stage-1 meta-features). Some columns in this file contain **all zeros** (1st-place team retained **332 active non-scored columns** after dropping all-zero columns).
- **Important Label Quirks:**
  1. **Control rows always have zero MoAs:** Every row where `cp_type == 'ctl_vehicle'` has `0` across all 206 scored targets (and non-scored targets). Still, *removing* them wasn't universally best—1st-place DeepInsight CNNs **kept** control rows during training because the host hinted (discussion `180304`, quoted in `1st_place_solution.md`) that null controls help assess drug efficacy.
  2. **Many *treated* drugs also have zero MoAs:** Even after dropping controls, ~39% of all train rows have zero scored MoAs (about one-third of `trt_cp` rows; ~23% still have zero when combining scored + non-scored targets, per Topic `184005`). A `0` label does *not* necessarily mean the drug is biologically inactive—it may simply have an unknown or unlisted MoA outside the 206/608 tracked annotations!
  3. **Duplicate target vectors per drug:** All replicates (`sig_id` rows) belonging to the same `drug_id` share the compound's MoA annotation(s), even if the drug's signal fades at `72h` or at the lower dose.
  4. **Mutually exclusive pairs exist biologically:** e.g., `adrenergic_receptor_agonist` vs. `adrenergic_receptor_antagonist` rarely co-occur on the same row.

### 2.4 Competition Logistics & Constraints

| Item | Detail | Source |
| --- | --- | --- |
| **Hosts / Sponsors** | Connectivity Map (Broad Institute of MIT & Harvard), Laboratory for Innovation Science at Harvard (LISH), NIH Common Fund LINCS | [`description.md`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/pages/description.md) |
| **URL & Category** | `https://www.kaggle.com/competitions/lish-moa` · Research | [`competition_metadata.csv`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/competition_metadata.csv) |
| **Timeline** | Start: **Sept 3, 2020** · Entry & Team Merger Deadline: **Nov 23, 2020** · Final Submission: **Nov 30, 2020 23:59 UTC** *(Note: `train_drug.csv` added mid-competition on **Nov 3, 2020**)* | [`rules.md`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/pages/rules.md), [`timeline.md`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/pages/timeline.md) |
| **Prize Pool** | **\$30,000 total** — 1st: \$12,000 · 2nd: \$8,000 · 3rd: \$5,000 · 4th: \$5,000 (Open Source license required for winners) | [`prizes.md`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/pages/prizes.md), [`rules.md`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/pages/rules.md) |
| **Participation Limits** | **4,373 teams** · Max team size: **5** · Max **3 submissions/day** · **2 final selections** | [`competition_metadata.csv`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/competition_metadata.csv), [`rules.md`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/pages/rules.md) |
| **Code Competition Constraints** | Notebook-only submission (`submission.csv`) · **CPU ≤ 9 hours** · **GPU ≤ 2 hours** (Kaggle 2-core CPU, 13 GB host RAM, 16 GB GPU RAM per winner's writeup) · **Internet disabled** · Public external data & pretrained weights allowed | [`code-requirements.md`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/pages/code-requirements.md), [`1st_place_solution.md`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/1st_place_solution.md) |
| **Submission Format** | Header: `sig_id,11-beta-hsd1_inhibitor,ace_inhibitor,...,wnt_inhibitor` (1 ID column + 206 probability columns in `[0, 1]`) | [`evaluation.md`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/pages/evaluation.md) |
| **Re-run Mechanics** | Entire **Public test** CSV is visible for local exploration/upload, but final grading **re-runs your notebook** against a hidden test set approximately **4× larger** than Public test | [`data-description.md`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/pages/data-description.md), Topic `184005` |

---

## 3. What the Data Was Like

### 3.1 File Inventory & Storage Footprint

Raw CSV files were **not downloaded** in this workspace; the table below reflects exact byte metadata from [`files.csv`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/files.csv).

| File | Exact Size (Bytes) | Human Size | Creation Timestamp (UTC) | Role |
| --- | ---: | ---: | --- | --- |
| `train_features.csv` | 156,340,282 | **149.10 MB** | 2020-11-03 20:33:44 | Training inputs (`sig_id` + 3 metadata + 772 `g-` + 100 `c-`) |
| `test_features.csv` | 26,140,860 | **24.93 MB** | 2020-11-03 20:33:40 | Public test inputs (same 876 columns; replaced by ~4× larger hidden test during Private re-run) |
| `train_targets_nonscored.csv` | 19,466,300 | **18.56 MB** | 2020-11-03 20:33:41 | 402 optional binary auxiliary MoA labels (train only) |
| `train_targets_scored.csv` | 10,125,786 | **9.66 MB** | 2020-11-03 20:33:41 | 206 scored binary MoA targets (train only) |
| `sample_submission.csv` | 3,337,770 | **3.18 MB** | 2020-11-03 20:33:39 | Template submission schema for Public test |
| `train_drug.csv` | 547,737 | **534.90 KB** | 2020-11-03 20:33:39 | Anonymized `drug_id` mapping for train rows (added Nov 3, 2020) |
| **Total (Public bundle)** | **215,958,735** | **205.96 MB** | — | Tiny footprint—easy to fit entirely in RAM on CPU/GPU! |

Notice that unlike multi-gigabyte image/genomic competitions, `lish-moa` is a **small, wide, purely tabular dataset** (~206 MB total). The main engineering bottleneck wasn't disk I/O—it was **overfitting** and squeezing dozens/hundreds of neural network folds (plus pretrained CNNs) inside the **2-hour GPU inference limit**.

### 3.2 Exact Schema & Decoded Row Representation

*(Schema confirmed across [`data-description.md`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/pages/data-description.md), [`explorations-of-action-moa-eda.Rmd`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/reference_kernels/explorations-of-action-moa-eda.Rmd), and [`final-best-lb-cleaned.ipynb`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/1st_place_kernel/final-best-lb-cleaned/final-best-lb-cleaned.ipynb).)*

| Column Group | Count | Type / Range | Concrete Interpretation |
| --- | ---: | --- | --- |
| `sig_id` | 1 | String ID (unique primary key) | e.g., `id_000644bb2` (example from `evaluation.md`). Joins features, targets, and `train_drug.csv`. |
| `cp_type` | 1 | Categorical (`trt_cp`, `ctl_vehicle`) | Compound treatment vs. inert control vehicle (~8% controls). |
| `cp_time` | 1 | Discrete numeric (`24`, `48`, `72`) | Hours elapsed between dosing and assay readout. Roughly evenly balanced. |
| `cp_dose` | 1 | Categorical (`D1`, `D2`) | Two dose levels (high vs. low). Roughly evenly balanced. |
| `g-0` … `g-771` | 772 | Float (`[-10, +10]`) | Normalized gene expression changes (L1000). Means centered near `0`, std mostly `0.5–1.5`, bumps at `±9–10` from clipping. |
| `c-0` … `c-99` | 100 | Float (`[-10, +10]`) | Normalized cell viability changes (PRISM). Heavily left-skewed! Almost all minima near `-10` (cell death), maxima mostly `+3` to `+5`, means **all below 0** (centered around `-0.5`), std shifted up to `~2.0`. |
| `drug_id` *(train only)* | 1 | String hash (`train_drug.csv`) | Identifies repeated experiments using the same compound (e.g., `cacb2b860` = control vehicle, `87d714366` = most frequent treated drug with 718 rows). |
| **Scored Targets** | 206 | Binary (`{0, 1}`) | Ground-truth MoA indicators in `train_targets_scored.csv`. |
| **Non-Scored Targets** | 402 | Binary (`{0, 1}`) | Optional auxiliary MoA indicators in `train_targets_nonscored.csv` (some all-zero). |

**Conceptual Decoded Example (Illustrative — actual cell values were not downloaded):**

> Row `id_000644bb2`: `cp_type = trt_cp`, `cp_time = 48`, `cp_dose = D1`, `g-0 = +0.84` (gene 0 moderately upregulated), `g-8 = -1.92` (gene 8 strongly downregulated), …, `c-0 = -6.4` (cell line 0 experiencing severe viability loss / dying), …, `c-99 = -0.3` (cell line 99 mostly unaffected) → Targets: `proteasome_inhibitor = 1`, all other 205 columns `= 0`.

### 3.3 Training Set Anatomy: Scale, Sparsity, Correlations & Drug Grouping

All exact counts below come from Chris Deotte's Topic `195195`, Matt's Topic `184005`, Caio Camilli's Topic `200992`, and Heads or Tails's EDA (`explorations-of-action-moa-eda.Rmd`):

- **Total training rows:** **23,814** unique `sig_id` rows (zero duplicates, zero missing values confirmed by EDA; perfect `sig_id` join with targets).
- **Unique `drug_id`s in train:** **3,289** total (exact sum of frequency table in Topic `195195`—note that `description.md` mentions "more than 5,000 drugs" referring to the broader train+test dataset).
  - **1 control drug (`cacb2b860`):** **1,866 rows** (`7.84%` of train).
  - **9 frequent treated drugs (`>18` rows each):** **2,142 rows** (`8.99%` of train; individual counts: `19, 178, 186, 194, 196, 202, 203, 246, 718`). Just **7 drugs** with `>100` rows contribute over **50%** of all positive `sig_id`s for **10 target columns** (Daniel Dewey comment in Topic `195170`).
  - **3,279 regular/rare drugs (`≤18` rows each):** **19,806 rows** (`83.17%` of train), of which **2,774 drugs appear *exactly* 6 times** (`16,644` rows — i.e., `2 doses × 3 durations`!).
- **Exact `drug_id` multiplicity distribution (Train, from Topic `195195`):**

| Rows per `drug_id` | 1 | 2 | 3 | 4 | 5 | **6** | 7 | 8 | 11 | 12 | 13 | 14 | 18 | 19 | 178 | 186 | 194 | 196 | 202 | 203 | 246 | 718 | 1866 (ctrl) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **# of unique drugs** | 129 | 3 | 2 | 3 | 66 | **2,774** | 196 | 4 | 4 | 64 | 25 | 6 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |

- **Extreme class imbalance & label sparsity:**
  - **Scored targets:** **<0.5%** non-zero entries across the `23,814 × 206` matrix (`4,905,684` cells).
  - **Non-scored targets:** Nearly **an order of magnitude sparser**—**~80%** of rows have zero non-scored MoAs, and some columns are completely zero!
  - **Active MoAs per row (scored):** ~**39%** of rows have `0` MoAs; slightly over **50%** have exactly `1`; just over **5%** have `2`; slightly over **1%** have `3`; max is **7** (~0.03%), and **no row has exactly 6**.
  - **Class frequency range (scored):** Max = **832** (`nfkb_inhibitor`), peak of log-density around **40**, min = **1** (`atp-sensitive_potassium_channel_antagonist`, `erbb2_inhibitor`).
  - **Tiny unique label-combination space:** Even though `2^206` combinations exist theoretically, only **328 distinct binary label vectors** appear in the entire training set (exploited by 8th place, Topic `200992`!).
  - **Single-drug targets:** **19 MoA labels** appear in **only 1 unique drug** (Buffalo Spdwy comment in Topic `195195`), making drug-grouped stratification noisy on those columns!
- **Feature correlation & PCA geometry:**
  - **Genes (`g-`):** Moderate block correlations; PCA shows **PC1 captures ~25% of variance**, with subsequent PCs dropping below 5% each. Control rows cluster much more tightly than treated rows.
  - **Cells (`c-`):** Very strong global correlations (`r = 0.75–0.90` across `c-0` to `c-9`), driven both by shared cell-death responses near `-10` and genuine correlation inside the main bulk. **PC1 strongly dominates** cell variance—explaining why almost every top team compressed `c-` features heavily with PCA/FactorAnalysis.
  - **Interesting EDA finding:** Rows with **exactly 2 active MoAs** stand out dramatically in the negative cell-viability tail compared to `0`, `1`, or `3+` MoAs, while `cp_dose` (`D1` vs. `D2`) shows almost total distribution overlap on bulk plots (divergence appears mainly in extreme negative viability tails).

### 3.4 Test Set Anatomy: Public vs. Private Split & Distribution Shift

Because raw `test_features.csv` was not downloaded, exact row counts are **unavailable directly from disk**, but pulled artifacts establish the exact split geometry:

- **Public Test (`test_features.csv`):** ~**4,000 rows** (reported as "about 4k rows" in `explorations-of-action-moa-eda.Rmd`, and "6× smaller" than the 23,814-row train set in Chris Deotte's Topic `200832` → ~3,969 rows, consistent with 24.93 MB vs. 149.10 MB ≈ `1:6`!).
- **Private Test (hidden re-run):** Approximately **4×** the Public Test size (`data-description.md`), i.e., roughly **~16,000 rows** (exact count unavailable in local artifacts).
- **The Shocking Public vs. Private Shift (Post-Competition Probe, Topic `200832`):**
  - After the deadline, Chris Deotte ran **206 probing submissions** (all zeros except one column of all ones) to recover the **exact positive rate (mean)** of every single target in both Public and Private Test.
  - **Discovery:** The host inserted drugs in **multiples of 6 rows** (`2 doses × 3 durations`). For rare targets that occur ~6 times in train (mean `≈ 0.00025`), you expect **~1 occurrence** in a 6× smaller Public Test. Instead, the Public Test frequently contained **6 occurrences** (mean **`≈ 0.0015` — 6× higher than train!**). This pattern persisted across the rarest ~60 targets!
  - **Private Test was *not* skewed this way:** Smoothed target-mean curves across all 206 targets showed **Private Test matched Train's distribution**, explaining why un-hacked models ("Trust CV") jumped upward dramatically from Public (`~0.0181–0.0182`) to Private (`~0.01599–0.01603`).
- **Overlap of Frequent Drugs:** Host comments and drug-ID classifiers (Topics `195170`, `200609`, `200808`) confirmed that the **8 frequent treated drugs + 1 control** also appear in test and can be identified with **98.5%–99%+ accuracy** using LightGBM or fastai classifiers. However, **most** test drugs are *unseen* drugs—creating the core tension between memorizing frequent drugs and generalizing to new drugs!

---

## 4. Evaluation Metric & Core Challenges

### 4.1 Mathematical Definition

Submissions are scored by **mean column-wise binary log loss** (equivalently, average binary cross-entropy across all $N \times M$ sample–target pairs, with $M = 206$):

$$\text{score} = -\frac{1}{M}\sum_{m=1}^{M}\frac{1}{N}\sum_{i=1}^{N}\left[ y_{i,m}\log(\hat{y}_{i,m}) + (1 - y_{i,m})\log(1 - \hat{y}_{i,m}) \right]$$

where:
- $N$ = number of `sig_id` test observations
- $M = 206$ = number of scored MoA targets
- $y_{i,m} \in \{0, 1\}$ = ground truth label
- $\hat{y}_{i,m}$ = submitted probability, **clipped** to $[\,10^{-15},\; 1 - 10^{-15}\,]$ before scoring
- $\log(\cdot)$ = natural logarithm (base $e$). **Lower is better.**

**Good news for optimization:** The competition metric is identical to standard `BCEWithLogitsLoss`, so neural networks optimize it directly without surrogate loss mismatch.

### 4.2 Plain-English Intuition & Worked Example

Binary log loss rewards **honest, calibrated probabilities** and **brutally punishes confident mistakes**:

| True Label ($y$) | Predicted Prob ($\hat{y}$) | Penalty ($-\ln(\text{prob of truth})$) | Plain-English Meaning |
| :---: | ---: | ---: | --- |
| `1` | `0.99` | `0.01005` | Confident and right — tiny penalty. |
| `1` | `0.50` | `0.69315` | Guessing coin-flip — moderate penalty. |
| `1` | `0.05` | `2.99573` | Pretty sure it's negative, actually positive — **~300× worse** than predicting `0.99`. |
| `1` | `0.001` | `6.90776` | Very confident negative mistake — **~690× worse**. |
| `1` | `0.00025` | `8.29405` | Predicting rare train base rate on a positive example! |
| `1` | `1e-15` (clipped `0`) | `34.53878` | Hard zero on a true positive — catastrophic! |
| `0` | `0.001` | `0.00100` | Confident negative and right — almost free. |
| `0` | `0.05` | `0.05129` | Slight false alarm — modest cost, *but* multiplied across 99.5% negatives! |

**Why this explains the `0.003` CV–LB gap (Chris Deotte's Topic `200832` + Exact Math):**

Suppose a rare target has base rate `q_train = 0.00025` (6 positives out of 23,814 rows). Because signal is tiny, your model wisely outputs a near-constant `p = 0.00025` for every row:
- **On Train/CV (`true mean = 0.00025`):**
  $$\text{LL} = -\big[0.00025 \ln(0.00025) + 0.99975 \ln(0.99975)\big] = \mathbf{0.002323}$$
- **On Public Test (`true mean = 0.0015`, i.e., 6× higher because 6 replicates of 1 drug were placed in a ~6× smaller set):**
  $$\text{LL} = -\big[0.0015 \ln(0.00025) + 0.9985 \ln(0.99975)\big] = \mathbf{0.012691}$$
- **Per-target inflation:** `0.012691 - 0.002323 = +0.010367`.
- **Averaged over ~60 affected rare targets out of 206:**
  $$0.010367 \times \frac{60}{206} = \mathbf{+0.003020}$$

*(Note: In Topic `200832`, Chris informally summarized the per-target jump as `"(0.002 - 0.001) * 60 / 206 = 0.003"`—off by a decimal place in the parenthetical rounding, while the **exact** cross-entropy difference `0.01037 * 60 / 206 = 0.00302` confirms his headline `0.003` explanation to two significant figures!)*

### 4.3 Mid-Competition Changes, Calibration Traps & Label Smoothing Debate

- **No metric change**, **but one major data addition:** On **November 3, 2020** (27 days before the deadline!), the hosts added **`train_drug.csv`** (Topic `195170`), upending everyone's validation schemes in the final month.
- **The Calibration / Label Smoothing Trap:**
  - Almost every popular public notebook trained with **label smoothing** (`SmoothBCEwLogits`, e.g., `ε = 0.0005` or `0.001`, replacing hard `0` with `ε/2` and hard `1` with `1 - ε/2`).
  - On the **skewed Public LB** (where rare targets appeared 6× more often), raising tiny predicted probabilities from `0.00025` up toward `0.0005` acted as an accidental **prior shift** toward the inflated Public Test mean! That made label smoothing look *dramatically* better on Public LB.
  - **The twist:** On the **Private LB** (matching Train's true rarity), heavy smoothing could actually *hurt* calibration! F.J. Martinez-de-Pison (Topic `201729`) showed that removing `smoothing = 1e-3` from his 3-model blend would have improved his Private LB from **0.01612 → 0.01607** (gold zone / 20th place!). Meanwhile, 1st place used *light* smoothing (`0.0005` / `0.001`) paired with clipping (`0.0005–0.9995`), and 3rd place (*Correlation*, Topic `200540`) noted their unchosen best-LB submission beat their smoothed CV choice (`0.01598` vs. `0.01600`).

### 4.4 Core ML Challenges & the Great Public-to-Private Shakeup

1. **Small `N`, wide `d`, extreme imbalance:** ~23.8K rows (only ~21.9K treated), 875 features, 206 sparse targets (<0.5% positive). Neural nets memorized training rows within 10–15 epochs.
2. **Memorizing drugs vs. learning MoAs:** Without `train_drug.csv`, naive `MultilabelStratifiedKFold` put 4–5 replicates of the same drug in train and 1–2 in validation. Models got rewarded for "drug fingerprinting" (`~0.015` CV) while generalizing worse to unseen test drugs (`~0.017` drug-CV).
3. **Massive shakeup driven by Public-LB overfitting:**
   - **Chris Deotte's team (*3rd Public → 118th Private*, Topic `200614`):** Built 12 brilliant diverse models (~360 fold models total: TabNet, DAE, DeepInsight EffNet w/ RAPIDS UMAP, MX10, PyTorch NN, etc.). A plain **unweighted average** scored **0.01603 Private (11th Place Gold!)**. Convinced that the test distribution differed from train, they multiplied "unrecognized frequent" target predictions by **0.75** and "unrecognized rare" predictions by **4×**. That gained **-0.00011 on Public LB** (`0.01816 → 0.01805`) and lost **+0.00008 on Private LB** (dropping **107 places!**).
   - **Yirun Zhang (`gogo827jz`, *2nd Public → 560th Private*, Topic `200525`):** Public LB legend who shared dozens of novel architectures (NODE, LSTM/Transformer, SplitNN, RAPIDS SVC, Lagrange blending); overfitted selection/PP on Public LB, though an unselected silver submission scored `0.01609`.
   - **4th Place (*Kanna Hashimoto with Friends*, Topic `200808`):** Their clean ensemble scored **0.01600 Private (4th)**; their second final selection *with* LightGBM drug-ID hard-replacement post-processing looked better on Public (`0.01811` vs `0.01816`) and CV (`0.01644` vs `0.01647`), yet dropped to **0.01618 Private**!

---

## 5. How the 1st Place Solution Tackled It

### 5.1 Team & High-Level Philosophy

Team **Hungry for gold🥇🥇** (`0.01599` Private LB, **1st of 4,373 teams**) comprised **Mark Peng** (`@markpeng`), **Nischay Dhankhar** (`@nischaydnk`), **Kibuna** (`@kibuna`), and **Poteman** (`@poteman`). Notably, Mark Peng explicitly notes they had **"no prior knowledge about MoA or the medical domain"**—their victory came from pure ML engineering discipline:
- **Division of labor:** Nischay and Kibuna engineered the tabular feature pipelines, multi-stage non-scored→scored stacking (`3-stage NN`, `2-stage NN+TabNet`), and `SimpleNN` baselines; Mark Peng engineered the **2D DeepInsight CNNs** (EfficientNet-B3 NoisyStudent + ResNeSt-50) and replicated/ported the **2-heads ResNet** from R to TensorFlow/Keras.
- **Core thesis:** Pair strong, heavily regularized tabular neural nets (exploiting the 402 non-scored targets!) with **radically different model families** (2D pretrained vision CNNs trained on feature-map images!) so that ensembling cancels uncorrelated errors.

### 5.2 Complete 7-Model Winning Architecture & Exact Blend Weights

While Tables 1–4 in [`1st_place_solution.md`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/1st_place_solution.md) were embedded as images (missing from the Markdown text), **Cell 78** of their published winning inference notebook [`final-best-lb-cleaned.ipynb`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/1st_place_kernel/final-best-lb-cleaned/final-best-lb-cleaned.ipynb) preserves the **exact blending formula**:

```python
submission.iloc[:, 1:] = (
    sub1 * 0.37 + sub3 * 0.10 + sub4 * 0.18 + sub5 * 0.15
) * 0.9 + sub6 * 0.10 + sub7 * 0.09 + sub2 * 0.09
```

```mermaid
flowchart TB
    RAW["Raw Data<br/>g-0..771, c-0..99, cp_time, cp_dose, cp_type"]

    RAW --> M1["sub1: 3-Stage NN Stacking (w = 0.333)<br/>UMAP+FA+RG → NS(332) → Scored → MetaNN<br/>No ctl · Old CV · CV 0.01561 / Pri 0.01618"]
    RAW --> M4["sub4: DeepInsight EffNet-B3 NS (w = 0.162)<br/>LogScaler + t-SNE 300×300 (mean/min/max)<br/>WITH ctl · 10-fold · Swap Noise"]
    RAW --> M5["sub5: DeepInsight ResNeSt-50 v2 (w = 0.135)<br/>resnest50_fast_2s2x40d · 224×224<br/>WITH ctl · 10-fold · Swap Noise"]
    RAW --> M6["sub6: 2-Stage NN+TabNet (w = 0.100)<br/>PCA+UMAP+Var0.5 → NN(NS) → TabNet<br/>No ctl · 10f×3s · Old CV · CV 0.01615"]
    RAW --> M3["sub3: Simple NN (w = 0.090)<br/>FA + RG + Stats · Single Stage<br/>No ctl · New Drug-Stratified CV"]
    RAW --> M7["sub7: Simple NN (w = 0.090)<br/>FA + RG + KMeans + Stats · Single Stage<br/>No ctl · Old CV · Pub 0.01836"]
    RAW --> M2["sub2: 2-Heads ResNet (w = 0.090)<br/>PCA/mean + 447 t-test feats · TF/Keras<br/>NS Pretrain → Freeze/Unfreeze · Pri 0.01624"]

    M1 --> BLEND["Weighted Average Blend<br/>(ctl_vehicle forced to 0)"]
    M4 --> BLEND
    M5 --> BLEND
    M6 --> BLEND
    M3 --> BLEND
    M7 --> BLEND
    M2 --> BLEND

    BLEND --> OUT["Final Private LB: 0.01599 (1st Place!)<br/>(Public Runtime: 1,923 s; &lt;2h Private)"]
```

| Var | Model | Effective Weight | Control Rows in Train | CV Split | Reported CV | Public LB | Private LB |
| --- | --- | ---: | :---: | --- | ---: | ---: | ---: |
| `sub1` | **3-Stage NN** (`3stage-nn-inference.py`) | **0.333** (`0.37×0.9`) | Excluded | Old (`MultilabelStratifiedKFold`) | **0.01561** | **0.01823** *(file: `0.01822`)* | **0.01618** |
| `sub4` | **DeepInsight EfficientNet-B3 NS** (`v7_b3`) | **0.162** (`0.18×0.9`) | **Included** | Old (10-fold) | *(v4 public: `0.014932`)* | n/a *(in image Table)* | n/a *(in image Table)* |
| `sub5` | **DeepInsight ResNeSt-50 v2** (`resnest50_fast_2s2x40d`) | **0.135** (`0.15×0.9`) | **Included** | Old (10-fold) | n/a | n/a | n/a |
| `sub6` | **2-Stage NN + TabNet** (inline Cells 1–68) | **0.100** | Excluded | Old (10-fold × 3 seeds) | **0.01615** | n/a | n/a |
| `sub3` | **Simple NN (New CV)** | **0.090** (`0.10×0.9`) | Excluded | **New (drug_id-stratified)** | n/a | n/a | n/a |
| `sub7` | **Simple NN (Old CV)** | **0.090** | Excluded | Old | n/a | `0.01836` *(from filename)* | n/a |
| `sub2` | **2-Heads ResNet** (TF/Keras port of `@demetrypascal`) | **0.090** | Excluded | Old (R orig had v1/v2) | n/a | **0.01836** *(R orig: `0.01833`)* | **0.01624** |
| **Sum** | **Winning Blend (7 models)** | **1.000** | Zeroed at inference | Mixed Old + New | — | *(best LB)* | **0.01599 (1st)** |

*Backup submission (**Best CV Blend**, 5 models, Old CV only):* Optimized via **Optuna TPE** (3,000–5,000 trials) and **SciPy SLSQP** (which converged to nearly identical weights). Eliminated `2-stage NN+TabNet` and `Simple NN` models. Scored **CV `0.015107`** *(note typo `"0.15107"` in writeup prose, corrected in Table 3 caption)* → **Private LB `0.01601`** (tied 5th place!).

### 5.3 Validation Strategy

- **6 of 7 models** used **`MultilabelStratifiedKFold`** (`iterative-stratification`, referred to as **"old CV"**), **5 or 10 folds**, with multiple random seeds (`n_repeats=1`, `n_seeds=3` or `5` depending on the model) to reduce variance.
- **1 model (`sub3`, Simple NN)** used Chris Deotte's **new double-stratified CV** (stratifying by both `drug_id` for drugs with ≤18 rows and MoA labels, Topic `195195`) purely for diversity.
- **Why they mixed CVs only manually:** They explicitly noted that old-CV and new-CV OOF predictions have incompatible loss scales (`~0.015` vs. `~0.017`), making automated OOF weight optimization infeasible across both—so their automated CV-optimized backup blend used **only Old-CV models**.

### 5.4 Deep Dive Into Every Model Family

#### A. 3-Stage NN Stacking (`sub1`, weight `0.333` — Best Single Model)
- **Control rows:** Removed from training.
- **Stage 1 (Non-scored meta-feature generator):**
  - Extra features from **UMAP** + **FactorAnalysis** on `g-` and `c-`.
  - **QuantileTransformer** ("RankGauss", `output_distribution='normal'`) applied to all continuous features (excluding one-hot `cp_time`/`cp_dose`).
  - 3-FC Base NN (`hidden_size = 2048`), trained **15 epochs** on the **332 non-zero non-scored targets**. OOF predictions become meta-features.
- **Stage 2 (Scored target predictor):**
  - Apply `QuantileTransformer` **again** to the 332 non-scored meta-features, concatenate with Stage 1 features.
  - 3-FC Base NN (`hidden_size = 2048`), trained **25 epochs** on the 206 scored targets. OOF predictions become Stage-2 meta-features.
- **Stage 3 (Meta-stacking / calibration NN):**
  - Apply `QuantileTransformer` to the 206 scored meta-features; train a smaller NN (**`hidden_size = 1024`**) **solely on those meta-features** for **25 epochs**.
  - Targets label-smoothed and **clipped to `[0.0005, 0.9995]`**.
- **Optimization:** Adam (`lr = 5e-3`, `weight_decay = 1e-5`), `batch_size = 256`, `OneCycleLR(max_lr = 1e-2)`.
- **Performance:** **CV `0.01561`**, Public LB `0.01823`, **Private LB `0.01618`**. (Note: clipping slightly raised CV above Stage 2, yet improved LB substantially.)

#### B. 2-Stage NN + TabNet (`sub6`, weight `0.100` — Exact Code Verified!)
Verified line-by-line in [`final-best-lb-cleaned.ipynb`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/1st_place_kernel/final-best-lb-cleaned/final-best-lb-cleaned.ipynb) (Cells 1–68):
- **Stage 1 (`NB='101'` + `NB='203'`):**
  - `QuantileTransformer(n_quantiles=100, output_distribution='normal')` fit **transductively** on `concat(train, test)` for all `g-` and `c-`.
  - **PCA + UMAP:** Genes → `50` PCA + `15` UMAP; Cells → `15` PCA + `5` UMAP (fit on `train`, transforming `train+test`).
  - `VarianceThreshold(threshold=0.5)` applied to filter low-variance columns.
  - Control rows (`ctl_vehicle`) dropped.
  - 2-layer MLP (`BatchNorm1d → Dropout(0.2) → WeightNorm Linear(in, 2048) → ReLU → BatchNorm1d → Dropout(0.25) → WeightNorm Linear(2048, num_nonscored)`).
  - **Hyperparameters:** `EPOCHS=15`, `BATCH_SIZE=2048`, `NFOLDS=10`, `NSEEDS=5` (`RepeatedMultilabelStratifiedKFold`, note `random_state=None`!), Adam (`lr=5e-4`, `wd=1e-5`), `OneCycleLR(pct_start=0.2, div_factor=1e3, max_lr=1e-2)`, `BCEWithLogitsLoss()`.
- **Stage 2 (`NB='503'` — TabNetRegressor):**
  - Separate preprocessing: `QuantileTransformer(n_quantiles=100, output_distribution='normal')` fit on **`train` only** (`use_test_for_preprocessing=False`).
  - **FactorAnalysis** fit on `concat(train, test)`: `90` components on genes, `50` components on cells.
  - **K-Means clustering** fit on `concat(train, test)`: `35` clusters on genes + `5` clusters on cells, one-hot encoded!
  - **Row-wise stats:** `mean`, `std`, `kurtosis`, `skew` computed separately for `g-`, `c-`, and `g+c` (`12` stats total).
  - Merge Stage-1 non-scored OOF predictions (with all-zero columns dropped) and apply `QuantileTransformer` fit on `train` only.
  - Categorical encodings: `cp_time → {0, 1, 2}`, `cp_dose → {0, 1}` with `cat_dims=[3, 2], cat_emb_dim=[1, 1], cat_idxs=[0, 1]`.
  - **PyTorch TabNet v2.0.0:** `n_d=32, n_a=32, n_steps=1, lambda_sparse=0, mask_type='entmax'`, Adam (`lr=2e-2, wd=1e-5`), `MultiStepLR(milestones=[100, 150], gamma=0.9)`, `batch_size=1024, virtual_batch_size=128`, `max_epochs=200, patience=50`, `NFOLDS=10, NSEEDS=3`.
  - **CV:** **`0.01615`**.
  - **⚠️ Code vs. Writeup Discrepancy:** The writeup states TabNet used *"label smoothing (0.0001)"*, whereas Cell 62 in `final-best-lb-cleaned.ipynb` actually instantiates `loss_fn = LabelSmoothing(0.001)` (which sets `smoothing = 0.001 / 2 = 0.0005` and `confidence = 0.9995`). Also, `203` used `batch_size=2048` in the notebook vs. `256` described in the writeup text.

#### C. Simple NN (`sub7` Old CV `0.090` + `sub3` New CV `0.090`)
- Same 3-FC Base NN block (`hidden_size = 2048`) trained in a **single stage** directly on scored targets (controls removed).
- Features: `FactorAnalysis`, `QuantileTransformer` (except one-hot), row stats (`mean, skew, kurtosis, std`), plus `KMeans` clusters for the old-CV variant.
- Optimization: Adam (`lr = 5e-4`, `wd = 1e-5`), `batch_size = 256`, early stopping `patience = 10`, `OneCycleLR(max_lr = 1e-2)`.

#### D. 2-Heads ResNet (`sub2`, weight `0.090`)
- TensorFlow/Keras port of `@demetrypascal`'s public R notebook (*Fork of 2heads looper super puper plate*, Public `0.01833` / Private `0.01624`; Python port: Public `0.01836` / **Private `0.01624`**).
- **Two parallel inputs** (StandardScaler normalized):
  1. Mean + PCA components of `g-` and `c-`.
  2. **447 features selected by Student's t-test** (25% p-value quantile comparing rows with vs. without MoA).
- **Residual skip connections** across FC blocks mitigate early degradation.
- **Two-phase transfer learning:**
  - Phase 1: Train on **non-scored targets** (`50` epochs, `Adam 1e-3`, `bs=128`, `ReduceLROnPlateau(factor=0.5, patience=4)`, `EarlyStopping(patience=10, min_delta=1e-5)`, label smoothing `α=0.0005`).
  - Phase 2: Reuse weights for **scored targets** via **freeze/unfreeze loops** — first freeze backbone and train final FC2 head (`lr = 1e-3 / 3`, `min_delta=1e-6`), then unfreeze all weights and fine-tune (`lr = 1e-3 / 5`).
- A **V2 variant** (adding one-hot encodings + `bs=64`) scored worse on Public LB but better on CV and Private LB, entering the Best CV backup blend.

#### E. DeepInsight 2D CNNs (`sub4` EffNet-B3 NS `0.162` + `sub5` ResNeSt-50 v2 `0.135` — The Secret Weapon!)

```mermaid
flowchart LR
    A["Raw 875 Features<br/>(g-, c-, cp_time, cp_dose, cp_type)<br/>NO PCA · NO controls dropped!"] --> B["Norm-2 LogScaler<br/>log(X + |min0| + 1) / max<br/>→ [0, 1]"]
    B --> C["Transpose to (d × N)<br/>t-SNE (cosine, perp=5)<br/>→ 2D feature coordinates"]
    C --> D["Convex Hull +<br/>Min Bounding Rectangle<br/>Rotation Alignment"]
    D --> E["Swap Noise Aug<br/>Swap ~10–15% of g-/c-<br/>with random train row"]
    E --> F["3-Channel Feature Map<br/>Ch0: Mean · Ch1: Min · Ch2: Max<br/>(handles pixel collisions!)"]
    F --> G["EffNet-B3 NS (300×300)<br/>or ResNeSt-50 (224×224)<br/>+ FC(512) + ELU + FC(206)"]
```

- **Core idea (Sharma et al., *Scientific Reports*, 2019):** Instead of applying PCA/UMAP to *samples*, transpose the matrix to `(d features × N samples)` and project **features** onto a 2D plane using **t-SNE** (`metric='cosine'`, `perplexity=5`, `n_iter=1000`). Strongly correlated genes and cell lines land **next to each other as neighboring pixels**, turning every row into a spatial "heatmap image" that pretrained 2D CNN kernels can exploit!
- **Mark Peng's crucial 3-channel upgrade:** In the original DeepInsight paper (and public v4 kernel [`deepinsight-efficientnet-b3-noisystudent.ipynb`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/1st_place_kernel/deepinsight-effnet/deepinsight-efficientnet-b3-noisystudent.ipynb)), colliding features mapped to the same pixel were aggregated by **mean** and duplicated across 3 identical grayscale channels. In his final **v7** model, Mark mapped **mean, min, and max** into the 3 RGB channels—preventing lossy collision smoothing and improving **CV by `-0.00013` and Public LB by `-0.00011`!**
- **Kept control rows (`ctl_vehicle`):** Directly guided by the host's remark that null controls help calibrate drug efficacy; removing controls **hurt** both CV and LB for the CNNs! (Zeroed out only at submission time.)
- **Swap Noise augmentation:** Inspired by Porto Seguro 1st place—during training, randomly swap a subset of `g-`/`c-` columns with another random sample. *(Minor code-vs-prose note: public v4 sets `swap_prob=0.15, swap_portion=0.10`, while the writeup describes "10% chance of swapping 15%".)*
- **Architectures & training (PyTorch Lightning, FP16, 10-fold, local dual RTX 2080-Ti, 12–25 hrs each!):**
  - **EfficientNet-B3 NoisyStudent (`tf_efficientnet_b3_ns`):** `300×300`, `batch_size=48`, `drop_rate=0.3`, `drop_connect_rate=0.2`, head `Linear(in, 512) → ELU → Linear(512, 206)` with Google weight init.
  - **ResNeSt-50 (`resnest50_fast_2s2x40d`):** `224×224`, `batch_size=128`, V2 adds `dropout=0.2` and different seed.
  - **Optimizer/Schedule (final v7):** `RAdam`, `lr = 0.000352` (from Lightning LR Finder), ~35 epochs (`patience=12`), `CosineAnnealingLR(T_max=5)`, label smoothing **`0.001`**. *(Public v4 kernel used `Adam` and plain `BCEWithLogitsLoss`.)*
- **Note on `LogScaler` quirk:** In [`deepinsight-efficientnet-b3-noisystudent.ipynb`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/1st_place_kernel/deepinsight-effnet/deepinsight-efficientnet-b3-noisystudent.ipynb) Cell 19, `LogScaler` computes `np.log(X + np.abs(self._min0) + 1) / self._max`. Because all `g-` and `c-` features have negative minimums and metadata features sit in `[0, 1]` (`abs(0) = 0`), this cleanly shifts negatives to `≥ 0` before `log(x+1)`, though it would break if any column had a strictly positive minimum.

### 5.5 Diversity Measurements, Runtime & Engineering Notes

- **Unusually low model correlations (Pearson `r`, target-wise mean excluding controls):**
  - DeepInsight CNNs vs. shallow NNs on LB submissions: **`r = 0.63 – 0.73`** (Mark noted typical ensembles succeed at `0.85–0.95`, so this was extraordinary!).
  - Best CV OOF predictions: even lower at **`r = 0.52 – 0.70`**!
- **Measured ablation of DeepInsight CNNs:** Adding the two CNNs improved the winning blend's Private LB by **nearly `0.00008`**.
- **Inference optimization:** All scalers, `PCA`/`UMAP`/`FactorAnalysis`/`KMeans`, and DeepInsight coordinate maps were **pre-fit and pickled**; inference batch sizes tuned to **`2048` for tabular NNs** and **`512` for CNNs** on Kaggle's 2-CPU / 13 GB RAM / 16 GB GPU container.
- **Total runtimes on Public Test:** **1,923 s (~32 min)** for Best LB, **1,829 s (~30.5 min)** for Best CV — comfortably finishing under the **2-hour Private re-run cap** (~4× data).
- **Published code caveat:** `final-best-lb-cleaned.ipynb` is an **inference-only** notebook referencing private/external pre-trained model weights in Kaggle Datasets (`nischaydnk/inference-best-lb`, `markpeng/deepinsight-efficientnet-v7-b3`, etc.); full training scripts are cited externally at `github.com/guitarmind/kaggle_moa_winner_hungry_for_gold`. Note also a harmless filename typo: `2heads-ResNest-inference.py` actually runs the **ResNet** model (`sub2`).

---

## 6. Other Top Solutions, What Did Not Work & Comparative Perspective

### 6.1 Comparative Summary Table (1st Place Through Notable Top Finishers)

| Rank | Team / Author | Private LB | Public LB | CV Strategy | Key Model Families | Standout Trick / Insight | Post-Processing? |
| --- | --- | ---: | ---: | --- | --- | --- | --- |
| **1st** | **Hungry for gold** (Mark Peng et al.) | **0.01599** | *(best LB)* | 6× Old MSKF + 1× New Drug-Strat | 3-stage NN, 2-stage NN+TabNet, 2× SimpleNN, 2-heads ResNet, **DeepInsight EffNet-B3 + ResNeSt-50** | **3-channel (mean/min/max) DeepInsight 2D CNNs** (`-0.00008` Private LB!) + Swap Noise + non-scored stacking | Only zero controls |
| **2nd** | **tmp** (baosenguo) | **0.01599** | *(4th Pub)* | **New Drug-Strat** (`195195`) | **1D-CNN (`0.01601` single!)**, TabNet, DNN | **Sample-wise quantile normalization** + **FC layer → reshape `(256, 16)` → 1D-CNN with shortcut** + **1-epoch pretrain on top 33 correlated non-scored targets** + `log(Fmin+100)/log(Fi+100)` pos-weights | None reported |
| **3rd** | **Duck Quake / Correlation** (Jixian Zhang & Shiji Qiao) | **0.01600** *(best unchosen: `0.01598`)* | — | Group/Drug CV | DNN, custom TabNet, ResNet, Attention | **Control-difference augmentation (`x + ctl1 - ctl2`, 3×)** before FE + **drop top-50 std in `ctl` & KS-test `p>0.1` genes** (74 unique cols dropped!) + PCA (`80g/10c`) | None |
| **4th** | **Kanna Hashimoto with Friends** | **0.01600** | `0.01816` *(w/ PP: `0.01811`)* | **New Drug-Strat** (no `ctl`) | NN (`0.598`), TabNet (`0.228`), **SVM (`0.160`)**, XGBoost (`0.0123`), **2D-CNN stacker** | Pairwise feature diffs (`var > 15`) + **model-wise 2D-CNN stacker** + Nelder-Mead blend (`0.01647` CV) | **Hurt!** LGBM 9-class drug-ID PP dropped `0.01600 → 0.01618` |
| **8th** | **Caio Camilli** | **0.01603** | `0.01811` | 7-fold MSKF | Multiclass NN + Multiclass TabNet + Multilabel NN + Multilabel TabNet (equal avg!) | **Reframed 206-label multi-label → 328-class multi-class softmax** mapped back via `328×206` matrix! Drastically lowered correlation | None |
| **11th** *(potential)* | **Chris Deotte's Team** *(submitted: 118th)* | **0.01603** *(submitted: `0.01611`)* | `0.01816` *(submitted: `0.01805`, 3rd)* | Mixed | 12 families (~360 models): TabNet, DAE, DeepInsight EffNet (t-SNE & **RAPIDS UMAP**), MX10, PyTorch NN | **Unweighted average** of 12 diverse models = Gold; **RAPIDS UMAP DeepInsight** was their best single model (`0.01618` Pri) | **Disaster!** `0.75×`/`4×` prior PP: `-0.00011` Pub / **`+0.00008` Pri** |
| **15th** | **Dmitry Yudin** | `0.01606` | `0.01831` *(pre-PP: `0.01835`)* | MSKF / Transfer | PyTorch Transfer NN + fastai drug classifier | **Confidence-squared drug-ID clipping** (clip `0`s at `(1-p)²` when classifier >99% sure of top 8 drugs: `-0.00005` CV, `-0.00004` Pub) | Yes (soft clip) |
| **20th** *(potential)* | **F.J. Martinez-de-Pison** *(submitted: 135th)* | **0.01607** *(submitted: `0.01612`)* | — | 4×4 10-fold Drug-Strat (`vc==6,12,18`) | ANN, ResNet, TabNet | Proved **label smoothing `1e-3` HURT** his blend by `+0.00005` on Private LB (`0.01607` vs `0.01612`) | None |
| **34th → Late Sub 3rd** | **Tawara (`ttahara`)** | `0.01608` → **`0.01599` (late)** | `0.01829–0.01831` | Drug CV | Same 5 Stage-1 models stacked by **MLP (`0.01617`), 1D-CNN (`0.01610`), 2D-CNN (`0.01609`), GCN (`0.01607`)** | Averaging *heterogeneous neural stackers* (especially **GCN over targets** + CNN stackers) beat weight optimization (`0.01618`) by **`-0.00019`!** | None |
| **36th** | **Tomonori Masui** | — | `0.01824` *(+`0.00010`)* | Drug/MSKF | MLP, TabNet | **Row-wise `LayerNorm` directly on `g-` and `c-` inputs** dropped MLP Private LB **`0.01625 → 0.01616` (`-0.00009`)** and TabNet Pub **`0.01848 → 0.01843`**! | None |

*(Note on 2nd place `tmp`'s **1D-CNN**: That architecture became famous across Kaggle tabular competitions afterward—see `mavillan`'s tribute, Topic `235514`—because using a wide FC layer to project tabular features into a learnable channel ordering `(16 × 256)` followed by strided/residual 1D-Conv layers beat both 2D and 3D variants and scored **`0.01601` alone!**)*

### 6.2 What Did *Not* Work (Negative Experiments Reported by Winners & Top Teams)

| Idea Tried | Who Reported It | Outcome & Why It Likely Failed |
| --- | --- | --- |
| **EfficientNet-B0, B5, B7 NoisyStudent** | 1st place (Mark Peng) | **B0** underfit; **B5/B7** overfit quickly on only ~23.8K rows (B3 hit the capacity sweet spot). |
| **PCA / Kernel-PCA before DeepInsight CNN** | 1st place (Mark Peng) | Worse than raw Norm-2 `LogScaler` features; linear projection stripped local gene-gene patterns t-SNE needed to group. |
| **Higher dropout / ImageNet RGB normalization / ReLU, SELU, GELU heads / Cosine Warm Restarts** | 1st place (Mark Peng) | Underperformed `ELU`, simple `CosineAnnealingLR(T_max=5)`, and un-normalized `[0, 1]` feature-map channels. |
| **Removing `ctl_vehicle` rows when training DeepInsight CNNs** | 1st place (Mark Peng) | Hurt both CV and LB—unlike MLPs, CNNs benefitted from seeing null controls as baseline references. |
| **TabNet on Stage-1 non-scored targets** | 1st place (Kibuna/Nischay) | Did not produce good results on ultra-sparse 332–402 non-scored targets; only used in Stage 2. |
| **Pretraining 1D-CNN on *all* non-scored targets for many epochs** | 2nd place (`tmp`) | Irrelevant/noisy targets and extra epochs degraded downstream transfer; only **1 epoch on the top 33 most-correlated non-scored targets** helped! |
| **2D / 3D reshaping directly on tabular vector (without t-SNE layout)** | 2nd place (`tmp`) | Worse than learned FC-projection **1D-CNN**. |
| **Heavy label smoothing (`ε = 1e-3`)** | 20th-potential (`jpison`) & 3rd place (*Correlation*) | Hurt Private LB calibration (`+0.00005` for `jpison`) because true Private base rates were tiny, matching Train rather than inflated Public LB. |
| **Hard drug-ID post-processing / Public-LB prior scaling** | 4th place (Kanna Hashimoto) & 3rd-Public (Chris Deotte) | **4th place:** `0.01600 → 0.01618` Private (`+0.00018`). **Deotte:** `0.01603 → 0.01611` Private (`+0.00008`, dropping 107 ranks!). |
| **`sparsemax` instead of `entmax` / `n_d=n_a ≠ 32` / `batch_size ≠ 1024` in TabNet** | Hiram Coria (`moa-tabnet-with-pca-rank-gauss.ipynb`) | Consistent CV/LB degradation (`sparsemax`: `0.01848 → 0.01854`; `n_d=n_a=12, bs=2048`: `0.01876`). |
| **Mixing Old-CV and New-CV OOFs for automated weight optimization** | 1st place (Hungry for gold) | Loss scales diverged too sharply (`~0.015` vs `~0.017`); optimizer couldn't fairly weight them. |

### 6.3 Notable Community Baselines & Tools

- **Non-NN Tabular Diversity:** Chris Deotte's **RAPIDS Genetic Algorithm KNN** ([`rapids-genetic-algorithm-knn-cv-0-01840.ipynb`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/reference_kernels/rapids-genetic-algorithm-knn-cv-0-01840.ipynb)) evolved 875 feature weights using GPU `cuml.neighbors.KNeighborsClassifier(n_neighbors=1000)`—clipping predictions (`[0.0005, 0.999]`) alone jumped CV/LB by **`0.00050`**! Yirun Zhang also scaled **RAPIDS SVC (6,000+ models in 1 hour)** and **Kernel Ridge + Platt Scaling**, while 4th place gave **SVM** a surprising **0.160** blend weight!
- **Fast Blending Optimization:** Yirun Zhang's [`optimise-blending-weights-with-bonus-0.ipynb`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/reference_kernels/optimise-blending-weights-with-bonus-0.ipynb) shared a Numba-accelerated log-loss + analytical gradient solver (`4.5×` faster than `sklearn`) using `SLSQP` and Lagrange multipliers.
- **Anti-Overfitting Doctrine:** CPMP's classic post (Topic `196913`, 285 votes) warned competitors not to accept tiny `0.00005` improvements on fixed folds—measure seed-to-seed standard deviation first and treat Public LB as just *one more noisy fold*.

---

## 7. Key Takeaways & Local Source Artifacts

### 7.1 Actionable Takeaways for Future Competitions

1. **Always test domain-agnostic spatial/sequential projections on wide continuous tables:** DeepInsight 2D CNNs (`t-SNE → 3-channel mean/min/max → EffNet/ResNeSt`) and `tmp`'s learned-order 1D-CNN both delivered gold-medal breakthroughs and `0.52–0.73` prediction correlations against MLPs.
2. **Never trust a Public-LB prior shift without verifying the data-generating mechanism:** If a CV–LB gap looks huge (`0.003`!), simulate leaderboard variance first. Here, replicate clustering in multiples of 6 broke Public LB for rare classes—NOT Private LB.
3. **Check for hidden entity/replicate groups before trusting CV:** Whenever rows are repeated measurements of the same entity (drugs, patients, devices, SKUs), build **grouped** stratification immediately, and measure fold-to-fold variance for single-entity rare classes.
4. **Use auxiliary train-only labels aggressively:** Transfer learning (freeze/unfreeze), multi-task heads, and Stage-1→Stage-2 RankGauss-transformed meta-features squeeze real biological structure out of sparse datasets even when those columns don't exist at test time.
5. **Apply row-wise normalization for assay/sensor batch effects:** `tmp`'s sample-wise quantile normalization (2nd place) and Tomonori Masui's input `LayerNorm` (`-0.00009` Private LB, 36th place) directly counter systematic row-level shifts.
6. **In log-loss competitions, be surgical with label smoothing and hard clipping:** Light smoothing regularizes NNs during *training*, yet can miscalibrate rare-class priors at *inference*—always verify unsmoothed vs. smoothed blends on **entity-grouped CV**.
7. **Average diverse *stackers*, not just base models:** Tawara's post-competition leap from **34th (`0.01608`) → 3rd (`0.01599`)** using MLP + 1D-CNN + 2D-CNN + GCN stackers on the *exact same 5 base models* highlights how much multi-label target structure remains unexploited after Stage 1.

### 7.2 Local Source Artifacts Referenced

**Metadata & Overview Pages**
- [`README.md`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/README.md) · [`competition_metadata.csv`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/competition_metadata.csv) · [`files.csv`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/files.csv) · [`leaderboard.csv`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/leaderboard.csv) · [`top_kernels.csv`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/top_kernels.csv)
- [`pages/description.md`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/pages/description.md) · [`pages/data-description.md`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/pages/data-description.md) · [`pages/evaluation.md`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/pages/evaluation.md) · [`pages/timeline.md`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/pages/timeline.md) · [`pages/prizes.md`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/pages/prizes.md) · [`pages/code-requirements.md`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/pages/code-requirements.md) · [`pages/rules.md`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/pages/rules.md) · [`pages/useful-links.md`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/pages/useful-links.md)

**1st Place Writeup & Winning Code**
- [`1st_place_solution.md`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/1st_place_solution.md) · [`1st_place_solution_topic.json`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/1st_place_solution_topic.json)
- [`final-best-lb-cleaned.ipynb`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/1st_place_kernel/final-best-lb-cleaned/final-best-lb-cleaned.ipynb) ([`kernel-metadata.json`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/1st_place_kernel/final-best-lb-cleaned/kernel-metadata.json))
- [`deepinsight-efficientnet-b3-noisystudent.ipynb`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/1st_place_kernel/deepinsight-effnet/deepinsight-efficientnet-b3-noisystudent.ipynb) ([`kernel-metadata.json`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/1st_place_kernel/deepinsight-effnet/kernel-metadata.json))
- [`deepinsight-transforming-non-image-data-to-images.ipynb`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/1st_place_kernel/deepinsight-transform/deepinsight-transforming-non-image-data-to-images.ipynb) ([`kernel-metadata.json`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/1st_place_kernel/deepinsight-transform/kernel-metadata.json))

**Discussions & Community Solutions**
- [`host_and_key_discussions.json`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/host_and_key_discussions.json) (Topics `181436`, `183377`, `184005`, `195170`, `195195`, `195378`, `196913`, `198602`, `200525`, `200832`, `201465`, `207259`)
- [`community_solutions_and_findings.json`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/community_solutions_and_findings.json) (Topics `200540`, `200609`, `200614`, `200808`, `200992`, `201051`, `201729`, `202078`, `202256`, `204685`, `235514`)
- [`discussion_topics.csv`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/discussion_topics.csv) · [`discussion_topics_p2.csv`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/discussion_topics_p2.csv) · [`discussion_topics_p3.csv`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/discussion_topics_p3.csv)

**Reference Kernels (Inspected Without Execution)**
- [`explorations-of-action-moa-eda.Rmd`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/reference_kernels/explorations-of-action-moa-eda.Rmd)
- [`moa-label-smoothing.ipynb`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/reference_kernels/moa-label-smoothing.ipynb)
- [`moa-multi-input-resnet-model.ipynb`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/reference_kernels/moa-multi-input-resnet-model.ipynb)
- [`moa-pretrained-non-scored-targets-as-meta-features.ipynb`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/reference_kernels/moa-pretrained-non-scored-targets-as-meta-features.ipynb)
- [`moa-tabnet-with-pca-rank-gauss.ipynb`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/reference_kernels/moa-tabnet-with-pca-rank-gauss.ipynb)
- [`optimise-blending-weights-with-bonus-0.ipynb`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/reference_kernels/optimise-blending-weights-with-bonus-0.ipynb)
- [`pytorch-transfer-learning-with-k-folds-by-drug-ids.ipynb`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/reference_kernels/pytorch-transfer-learning-with-k-folds-by-drug-ids.ipynb)
- [`rapids-genetic-algorithm-knn-cv-0-01840.ipynb`](file:///home/somesh/git_repos/protien_analysis/lish_moa/competition_details/reference_kernels/rapids-genetic-algorithm-knn-cv-0-01840.ipynb)
