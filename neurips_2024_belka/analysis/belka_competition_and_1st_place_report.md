# NeurIPS 2024 — Predict New Medicines with BELKA (`leash-BELKA`): Competition Deep-Dive & 1st Place Solution Analysis

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [What the Competition Was About](#2-what-the-competition-was-about)
   - [2.1 Scientific Motivation & Drug Discovery Context](#21-scientific-motivation--drug-discovery-context)
   - [2.2 DNA-Encoded Chemical Library (DEL) Experimental Assay](#22-dna-encoded-chemical-library-del-experimental-assay)
   - [2.3 The Three Protein Targets](#23-the-three-protein-targets)
   - [2.4 Competition Logistics, Participation & Prizes](#24-competition-logistics-participation--prizes)
3. [What the Data Was Like](#3-what-the-data-was-like)
   - [3.1 File Inventory & Storage Footprint](#31-file-inventory--storage-footprint)
   - [3.2 Schema & Chemical Representations](#32-schema--chemical-representations)
   - [3.3 Training Set Anatomy, Combinatorics & Class Imbalance](#33-training-set-anatomy-combinatorics--class-imbalance)
   - [3.4 Test Set Anatomy & The Three Evaluation Regimes](#34-test-set-anatomy--the-three-evaluation-regimes)
4. [The Core Challenges & Why Most Approaches Struggled](#4-the-core-challenges--why-most-approaches-struggled)
   - [4.1 Scale & I/O Engineering Bottlenecks](#41-scale--io-engineering-bottlenecks)
   - [4.2 Extreme Class Imbalance & Building-Block Memorization Traps](#42-extreme-class-imbalance--building-block-memorization-traps)
   - [4.3 Base-Rate Calibration & The Mid-Competition Metric Overhaul](#43-base-rate-calibration--the-mid-competition-metric-overhaul)
   - [4.4 Out-of-Distribution Generalization & Scaffold Hopping (`kin0`)](#44-out-of-distribution-generalization--scaffold-hopping-kin0)
   - [4.5 Public-to-Private Shakeup & Validation Breakdown](#45-public-to-private-shakeup--validation-breakdown)
5. [How the 1st Place Solution Tackled It (Victor Shlepov — Private LB `0.30619`)](#5-how-the-1st-place-solution-tackled-it-victor-shlepov--private-lb-030619)
   - [5.1 High-Level Philosophy](#51-high-level-philosophy)
   - [5.2 Data Consolidation, Linker Handling & External Data Integration](#52-data-consolidation-linker-handling--external-data-integration)
   - [5.3 Validation Split Design](#53-validation-split-design)
   - [5.4 SMILES Tokenization & The 43-Token Vocabulary](#54-smiles-tokenization--the-43-token-vocabulary)
   - [5.5 Model Architecture: A Compact Pre-LN Transformer Encoder (`Belka`)](#55-model-architecture-a-compact-pre-ln-transformer-encoder-belka)
   - [5.6 Two-Stage Self-Supervised & Structural Pre-Training](#56-two-stage-self-supervised--structural-pre-training)
   - [5.7 Supervised Multi-Label Fine-Tuning with Masked Dynamic Focal Loss](#57-supervised-multi-label-fine-tuning-with-masked-dynamic-focal-loss)
   - [5.8 Infrastructure, Hyperparameters & Published Code Caveats](#58-infrastructure-hyperparameters--published-code-caveats)
6. [What Did Not Work & Comparative Field Perspective](#6-what-did-not-work--comparative-field-perspective)
   - [6.1 Victor Shlepov's Negative Experiments](#61-victor-shlepovs-negative-experiments)
   - [6.2 Comparison Across Model Families in Post-Competition Evaluations](#62-comparison-across-model-families-in-post-competition-evaluations)
7. [Key Takeaways & References](#7-key-takeaways--references)

---

## 1. Executive Summary

**Predict New Medicines with BELKA** (`leash-BELKA`) was an official **NeurIPS 2024** competition hosted on Kaggle by **Leash Biosciences**. Rather than releasing a small benchmark dataset, Leash Biosciences physically screened **133 million small molecules** against **three protein targets** (`EPHX2/sEH`, `BRD4`, `ALB/HSA`) using **DNA-encoded chemical library (DEL)** technology, yielding **~295.25 million** labeled training pairs (~50.19 GB CSV / 3.50 GB Parquet) and **1.67 million** test pairs.

The central scientific goal was **out-of-distribution (OOD) generalization across chemical space**:
- The entire training set was built from combinatorial combinations of **1,145 building blocks** attached to a single **triazine core**.
- The final **Private Leaderboard** weighted three regimes equally (**1/3 each** per protein): (1) held-out combinations of **shared building blocks**, (2) triazine molecules made exclusively from **unseen building blocks**, and (3) a completely different proprietary **non-triazine chemical library** (`kin0`) synthesized via amide coupling + Suzuki reactions.

This setup produced one of the largest public-to-private leaderboard shakeups of the year: public notebooks and ensembles that scored **0.589–0.602+** on the Public LB dropped sharply on the Private LB because **1/3 of the private metric (non-triazine `kin0`) was invisible on the Public LB** and the Public vs. Private unseen-building-block splits used disjoint chemical building blocks.

**Victor Shlepov** won **1st Place** with a Private LB score of **0.30619** using a counter-intuitively **tiny, shallow Pre-LN Transformer encoder** (4 layers, 8 heads, `depth=32`, 43-token vocabulary, ~153K parameters calculated from layer dimensions) trained in **three stages** on a Google Colab A100:
1. **Stage 1 — Masked Language Modeling (MLM)** across **all available SMILES** (train + test + external ChemRxiv sEH DEL data) using BERT-style 15% masking and dynamic inverse-square-root weighted focal loss.
2. **Stage 2 — SMILES-to-ECFP4 Prediction** (2048-bit chiral extended-connectivity fingerprints) with **locked embeddings** on train + test + external data (excluding validation blocks), forcing the string Transformer to internalize 2D topological chemistry without overfitting to assay noise or building-block IDs.
3. **Stage 3 — Multi-Label Supervised Fine-Tuning** on `[BRD4, HSA, sEH]` using a custom macro-averaged masked binary focal loss (`MultiLabelLoss`) with dynamic mini-batch class balancing (`1 / sqrt(freq)`) and sentinel masking (`nan_mask=2`) to seamlessly incorporate single-target external sEH data.

---

## 2. What the Competition Was About

### 2.1 Scientific Motivation & Drug Discovery Context

If you are coming from software engineering or machine learning without a biology background, the core problem behind BELKA can be understood through a **lock-and-key** analogy:

- **What are proteins and "protein targets"?**
  Proteins are the microscopic molecular machines inside every cell of your body. Different proteins do different jobs—some digest nutrients, some copy DNA, and some send chemical signals telling cells when to grow or rest. When a disease develops, it is often because a specific protein is working overtime, stuck in the "on" position, or behaving abnormally. That specific protein becomes a **drug target**.
- **What are "small-molecule drugs" and what does "binding" mean?**
  Most everyday pills (like aspirin, ibuprofen, or blood-pressure medications) are **small molecules**—compact chemicals built from a few dozen atoms. A drug works by physically fitting into a pocket on the surface of a target protein, much like a **key fitting into a lock**. When the molecule sticks to the protein (called **binding**), it jams or alters that protein machine's activity, helping treat the disease.
- **Why finding new medicines is painfully slow (The $10^{60}$ Haystack):**
  Traditionally, chemists have to physically synthesize (cook up) candidate molecules one by one in a lab and test each one against the purified protein target to see if they stick together. Because this manual lab work is so slow and expensive, the US Food and Drug Administration (FDA) has approved only roughly **2,000 novel small-molecule drugs** in its entire history. Yet the total number of possible drug-like small molecules—known as **chemical space**—is estimated at **$10^{60}$** (a 1 followed by 60 zeros, vastly larger than the number of atoms on Earth). Searching $10^{60}$ possibilities one test tube at a time is impossible.
- **Why BELKA was a landmark dataset:**
  If a machine learning model can accurately predict *on a computer* whether a molecule will bind to a protein, scientists can virtually screen billions of candidates in hours instead of years. However, large-scale experimental binding datasets have historically been locked inside big pharmaceutical companies. Prior to BELKA, the best public dataset of this kind was **BindingDB**, containing about **2.8 million** measurements. **Leash Biosciences** (a discovery-stage biotech company in Salt Lake City, Utah, staffed roughly 50/50 by wet-lab biologists/chemists and dry-lab ML scientists) physically tested **133 million small molecules** against **three protein targets** in-house, generating **~295 million** training examples (from **3.6 billion** raw experimental measurements across 3 selection rounds $\times$ 3 replicates $\times$ 3 proteins) and releasing them publicly as the **Big Encoded Library for Chemical Assessment (BELKA)**.
- **The central scientific question:**
  > *Can machine learning models trained on massive experimental binding data learn the real physical rules of how molecules interact with proteins (shape, electrical charges, hydrogen bonds, etc.)—rather than just memorizing chemical ingredients from the training set—so they can predict binding for completely new molecules never seen in the lab?*

### 2.2 DNA-Encoded Chemical Library (DEL) Experimental Assay

How did one biotech company physically test **133 million** molecules against 3 proteins when standard lab robotics usually top out at 50,000 to 5 million molecules? They used a clever technique called a **DNA-encoded chemical library (DEL)**, which turns DNA into microscopic **shipping barcodes**:

1. **Why standard testing doesn't scale:**
   In traditional "high-throughput screening," every single candidate chemical has to be kept in its own separate miniature well on a plastic plate so scientists know which chemical produced a hit. Managing 133 million separate wells and pipetting them one by one is logistically impossible.
2. **The DEL breakthrough — DNA as a molecular barcode:**
   Instead of separating molecules into millions of individual tubes, DEL technology attaches a unique short strand of **DNA** directly to each small molecule. Here, DNA is not acting as genetic information—it is simply a tiny, chemical **barcode** (written in the 4 DNA letters A, C, G, T). Because modern DNA sequencing machines can read hundreds of millions of DNA strands cheaply and all at once, all 133 million barcoded molecules can be mixed together into **one single tube**.
3. **Combinatorial Synthesis (The "Mickey Mouse" / Lego Analogy):**
   Chemists don't build 133 million molecules individually from scratch; they assemble them like snap-together Lego kits. In the competition description, the host illustrates this with a **Mickey Mouse head** analogy:
   - **Central Core** = Mickey's face/head. In the main competition library (`AMA014`, provided by AlphaMa), this central scaffold is a ring-shaped chemical called **triazine**.
   - **DNA Linker (`[Dy]`)** = the DNA barcode attached to Mickey's chin. In the dataset's text chemical formulas (SMILES), this DNA attachment point is marked by the placeholder symbol **`[Dy]`** (literally the chemical symbol for dysprosium, used here purely as a dummy tag showing where the DNA string is tethered).
   - **Three Building Blocks (`buildingblock1`, `buildingblock2`, `buildingblock3`)** = interchangeable parts snapped onto the head—like Mickey's left ear attached with a "zipper" chemical reaction, and his right ear attached with a "velcro" chemical reaction.
   - **Why this creates huge libraries cheaply:** If you have 10 faces, 10 left ears, and 10 right ears, you only need 30 parts to build $10 \times 10 \times 10 = 1,000$ distinct Mickey Mouse heads. By combining just **1,145 chemical building blocks** onto the triazine core across three attachment slots, Leash's library produced nearly **100 million** distinct molecules (and 133M in the broader library).
4. **Pooled Affinity Selection ("Fishing for Binders"):**
   The entire pool of 133 million DNA-barcoded molecules is poured into a single solution containing the purified target protein (anchored in place). Think of it like dipping a magnet into a soup of 133 million particles: molecules that bind to the protein latch onto it, while non-binders float freely.
5. **Washing & DNA Sequencing ("Reading the Receipts"):**
   The protein is rinsed to wash away all the molecules that didn't stick. Then the remaining "sticky" binders are collected, and their attached DNA barcodes are fed into a DNA sequencer. By counting which DNA barcodes survived the wash, scientists immediately know *which specific building-block combinations* stuck to the protein.
6. **Three Rounds in Triplicate & Binary Hit Calling (`binds` $\in \{0, 1\}$):**
   Lab experiments at this scale have natural noise—a molecule might occasionally get trapped without truly binding, or wash away by chance. To make the labels reliable, Leash ran **3 consecutive rounds of selection** and repeated the whole process **3 independent times (in triplicate)** for each of the 3 protein targets ($3 \text{ targets} \times 3 \text{ rounds} \times 3 \text{ replicates} \times 133\text{M molecules} \approx \mathbf{3.6\text{ billion}}$ physical measurements). For the Kaggle competition, these raw DNA read counts were thresholded into a clean binary classification label: `binds = 1` (confirmed binder) or `binds = 0` (non-binder), with the full raw replicate read counts planned for later open release on [Polaris Hub](https://polarishub.io/).

### 2.3 The Three Protein Targets

Contestants had to predict whether each molecule binds to **three real human proteins**, chosen because they represent very different roles in medicine and drug development.

For teams wanting to build physics-based or 3D protein-aware models (such as molecular docking tools like DiffDock), Leash also published exact references for each protein's structure:
- **UniProt Sequence**: Proteins are long chains of amino acids (think of beads on a string); UniProt gives the exact amino-acid "spelling" of the protein fragment tested in the lab.
- **PDB Crystal Structure**: An experimentally measured 3D atomic blueprint of how the protein folds in space, from the Protein Data Bank (PDB).
- **AlphaFold2 Structure**: An AI-predicted 3D atomic blueprint of the protein.

*(Note: While protein structures were provided for optional use, most top Kaggle solutions—including the 1st-place solution—treated the three proteins as a 3-output multi-label classification problem `[BRD4, HSA, sEH]` using only the small molecules' chemical structures.)*

| Target Abbreviation | Full Name & Gene | Plain-English Biological Role & Why Medicine Cares | Why Included in BELKA & Lab Specs |
| :--- | :--- | :--- | :--- |
| **`sEH` (`EPHX2`)** | **Soluble Epoxide Hydrolase** (encoded by the `EPHX2` gene) | **An enzyme (chemical-reaction worker):** `sEH` breaks down natural signaling fats (epoxides) in your body that normally keep blood vessels relaxed and calm inflammation. Blocking `sEH` with a drug helps preserve those protective molecules—making it a promising target for **high blood pressure** and **diabetes complications**. Earlier `sEH` inhibitors discovered via DELs even reached human clinical trials. | Previously screened with DEL + ML in a landmark Google Research / X-Chem study (whose raw data was never published), giving contestants a famous **real-world benchmark target**.<br>*Specs:* Purchased from Cayman Chemical; UniProt `P34913` (amino acids 2–555); PDB `3i28`; AlphaFold2 `P34913`. |
| **`BRD4`** | **Bromodomain-containing Protein 4** (encoded by the `BRD4` gene) | **A gene-switch "reader" (cancer target):** Inside the cell's nucleus, DNA is wound tightly around protein spools called *histones*. Chemical tags on these spools signal which genes should be turned "on." `BRD4` reads those tags and activates nearby genes—including genes that drive rapid cell growth. In several **cancers**, `BRD4` gets hijacked to keep tumor-growth genes switched on, so drugs that block `BRD4` are heavily studied as **oncology (cancer) therapies**. | Represents a classic **cancer drug discovery target** with prior unpublished DEL screening history.<br>*Specs:* Purchased from Active Motif; UniProt `O60885-1` (amino acids 44–460); PDB `7USK` (single domain); AlphaFold2 `O60885`. |
| **`HSA` (`ALB`)** | **Human Serum Albumin** (encoded by the `ALB` gene) | **The bloodstream's "cargo sponge" (avoid unwanted binding!):** `HSA` is the most abundant protein in human blood. It maintains fluid balance in blood vessels and shuttles hormones, fatty acids, and nutrients around the body. Unlike `sEH` and `BRD4` (where you usually *want* a drug to bind), **binding to `HSA` is often a problem in medicine**: if a drug sticks too tightly to albumin in the blood, it gets trapped ("sequestered") in the bloodstream instead of reaching the diseased tissue. | Predicting `HSA` binding helps chemists **screen out bad drug candidates early** and tune molecules so they stay free in the blood to reach their real target—impacting drug effectiveness across *all* diseases.<br>*Specs:* Purchased from Abcam / Active Motif; UniProt `P02768` (amino acids 25–609); PDB `1AO6`; AlphaFold2 `P02768`. |

### 2.4 Competition Logistics, Participation & Prizes

- **NeurIPS 2024 Official Competition Track**: BELKA was an official [NeurIPS 2024 competition](https://neurips.cc/Conferences/2024/CompetitionTrack), with winning approaches highlighted at the 38th NeurIPS conference (Dec 9–15, 2024 in Vancouver, Canada).
- **Timeline**:
  - **April 4, 2024** — Competition launch.
  - **July 1, 2024** — Entry and team merger deadline.
  - **July 8, 2024 (23:59 UTC)** — Final submission deadline.
- **Global Participation Scale**: **9,143** registrations and **2,357** active participants competing on **1,946** final ranked teams (1,950 pre-cleanup), submitting **37,022** entries from **91** countries. Notably, for **500** participants (including **21** in the top 100), this was their very first Kaggle competition.
- **Prize Pool (\$50,000 USD total)**:
  - **1st Prize**: \$12,000
  - **2nd Prize**: \$10,000
  - **3rd Prize**: \$10,000
  - **4th Prize**: \$8,000
  - **5th Prize**: \$5,000
  - **Top Student Group**: \$5,000 awarded to the highest-ranking team whose majority of members (e.g., at least 3 of 5, or at least half for even-sized teams) were enrolled high school or university students.

---

## 3. What the Data Was Like

### 3.1 File Inventory & Storage Footprint

Metadata queried directly from Kaggle (`files.csv`) shows the dataset was distributed in two file formats: **CSV** (plain text spreadsheets—universal, but huge and slow to read) and **Apache Parquet** (a compressed, column-oriented binary format used in big data that shrinks file size by ~14x and lets tools read only the columns they need):

| File Name | Exact Size (Bytes) | Human Size | Creation Timestamp (UTC) | Notes |
| :--- | ---: | ---: | :--- | :--- |
| `train.csv` | 53,885,931,568 | 50.19 GB | 2024-03-20 23:35:19 | 295,246,830 data rows + header |
| `train.parquet` | 3,757,779,095 | 3.50 GB | 2024-03-20 23:27:09 | Columnar compressed training table |
| `test.csv` | 311,601,330 | 297.17 MB | 2024-03-20 23:16:55 | 1,674,896 test rows |
| `test.parquet` | 30,197,000 | 28.80 MB | 2024-03-20 23:16:52 | Columnar compressed test table |
| `sample_submission.csv` | 23,448,553 | 22.36 MB | 2024-03-20 23:16:49 | `id,binds` format starting at `id=295246830` |

### 3.2 Schema & Chemical Representations

Each row in the table represents **one test of one molecule against one protein**, containing 7 columns in `train` (6 in `test`, which omits the answer column `binds`):
- `id`: Unique row ID (`0` to `295,246,829` in `train`; `295,246,830` onward in `test`).
- `buildingblock1_smiles`: The chemical structure (in SMILES text) of ingredient #1.
- `buildingblock2_smiles`: The chemical structure (in SMILES text) of ingredient #2.
- `buildingblock3_smiles`: The chemical structure (in SMILES text) of ingredient #3.
- `molecule_smiles`: The complete chemical structure of the final assembled molecule—combining the central core, all three building blocks after they reacted together, and the `[Dy]` placeholder showing where the DNA barcode was attached.
- `protein_name`: Which protein target was tested (`BRD4`, `HSA`, or `sEH`).
- `binds`: The binary answer (`1` = the molecule stuck to the protein; `0` = it did not; only present in `train`).

#### What is a SMILES string, and how do ML models read molecules?
In chemistry, molecules are 3D networks of atoms connected by chemical bonds. **SMILES** (*Simplified Molecular-Input Line-Entry System*) is a clever way to flatten a 2D molecular drawing into a single line of plain text so computers can store it easily:
- Letters stand for atoms (`C` = carbon, `N` = nitrogen, `O` = oxygen; lowercase `c`, `n` mean atoms inside flat aromatic rings like benzene).
- Punctuation shows how atoms connect (`=` is a double bond, `#` is a triple bond, parentheses `(...)` mark side branches, and matching digits like `1...1` show where a chain loops back to form a ring).
- Square brackets like `[C@@H]` or `[N+]` specify 3D left/right handedness (chirality) or electrical charges, and `[Dy]` marks the DNA barcode attachment site.

Using open-source chemistry software called **RDKit**, participants could translate any SMILES string into several different ML-friendly formats:
- **Sequence tokens**: Chopping the SMILES text into characters or subwords (just like feeding English sentences into a Transformer or 1D-CNN).
- **Molecular graphs**: Treating atoms as graph *nodes* and chemical bonds as *edges* (for Graph Neural Networks / GNNs).
- **2D topological fingerprints (`ECFP`, `FCFP`, `SECFP`, `MACCS`)**: Algorithms that scan every atom's immediate neighborhood (e.g., within 2–3 bond hops) and hash those local patterns into a fixed-length checklist of bits (such as a 2,048-bit vector of `0`s and `1`s) for tree models (XGBoost/LightGBM) or MLPs.
- **3D conformers**: Using physics/geometry heuristics to estimate the 3D coordinates of every atom in space.

### 3.3 Training Set Anatomy, Combinatorics & Class Imbalance

Community exploratory data analysis (`belka-reading-and-quick-stats.irnb`, `unknowns-in-public-test-set.ipynb`, and Robert Hatch's combinatorial audit in discussion `496576`) uncovered the exact mathematical blueprint behind `train`:

- **Row & Molecule Counts**:
  - **295,246,830** rows total = **98,415,610** unique molecules, each tested against all **3** proteins ($98,415,610 \times 3 = 295,246,830$).
- **Exact Combinatorial Structure of Building Blocks (`1,145` unique ingredients)**:
  Every training molecule was assembled onto the **triazine core** from three ingredient pools:
  - **271** unique `BB1` ingredients (used *only* in slot 1—never in slots 2 or 3).
  - **691** shared `BB2/BB3` ingredients (used in *either* slot 2 or slot 3). Because slots 2 and 3 sit symmetrically on the triazine ring, putting ingredient A in slot 2 and ingredient B in slot 3 creates the *exact same molecule* as putting B in slot 2 and A in slot 3. To avoid duplicates, only one canonical ordering was listed, giving $\frac{691 \times 692}{2} = 239,086$ unique pairs (including `691` "homodimers" where the exact same ingredient is attached to both slots 2 and 3).
  - **2** `BB2`-only ingredients (paired only with the 181 `BB3`-only blocks).
  - **181** `BB3`-only ingredients (paired with all $691 + 2 = 693$ `BB2` options, never with each other: $181 \times 693 = 125,433$ pairs).
  - Multiplying slot 1 by all `(slot 2, slot 3)` combinations gives the full library size:
    $$271 \times \left((181 \times 693) + \frac{691 \times 692}{2}\right) = 271 \times 364,519 = 98,784,649 \text{ molecules}$$
  - Subtracting the **369,039** shared-ingredient molecules held out for the test set leaves **exactly 98,415,610** training molecules!
- **Severe Class Imbalance (Finding Needles in a Haystack)**:
  In real biology, almost all random chemicals fail to bind to a given protein. In BELKA's training set, only **~0.415% to ~0.736%** of rows are binders (`binds = 1`), meaning roughly **995 out of every 1,000** rows are non-binders (`binds = 0`):
  - **`HSA`**: ~**408,410** binders out of 98,415,610 (**~0.415%**, inferred from the 50/50 balanced subset of 816,820 rows).
  - **`BRD4`**: ~**456,964** binders out of 98,415,610 (**~0.464%**, inferred from the 50/50 balanced subset of 913,928 rows).
  - **`sEH`**: ~**724,532** binders out of 98,415,610 (**~0.736%**, inferred from the 50/50 balanced subset of 1,449,064 rows).

### 3.4 Test Set Anatomy & The Three Evaluation Regimes

`test.csv` contains **1,674,896** rows spanning **878,022** unique molecules and **2,110** unique building-block SMILES (**1,145** seen in `train` + **965** completely brand-new building blocks never seen in `train`).

On Kaggle, the test set is quietly split into two halves:
- **Public Leaderboard (Public LB)**: Scored immediately while the competition is running so participants can track progress.
- **Private Leaderboard (Private LB)**: Hidden until the competition ends; determines final rankings and prize winners.

Two crucial structural quirks defined `test`:
1. **All-known or all-unknown ingredients**: Every test molecule either has **all 3** of its building blocks present in `train`, or **all 3** completely unseen in `train` (no partial 1-known / 2-unknown mixes).
2. **Uneven protein coverage**: Unlike `train` (where every molecule is tested on all 3 proteins), in `test`:
   - **472,910** molecules are queried against **1** protein only.
   - **13,350** molecules are queried against **2** proteins.
   - **391,762** molecules are queried against **all 3** proteins.

Detailed combinatorial reverse-engineering (`496576`, `493294`, `503232`) revealed **three sharply different difficulty tiers** hidden inside `test`:

| Regime (`split_group`) | Central Core Chemistry | Building Blocks (Ingredients) | Unique Molecules | Test Rows (% of Test) | Public vs. Private Split | Plain-English Meaning |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| **`Shared-bb`** | Triazine (`AMA014`) | All 3 come from `train`'s 1,145 blocks (new combinations or held-out **Murcko scaffolds**—i.e., core ring skeletons) | 369,039 | 1,107,117 (~66.1%) | ~50% Public (~184,519/protein) / ~50% Private (~184,520/protein) | **"Familiar ingredients, new recipes":** Tests whether models can predict new combinations of known parts. |
| **`Nonshared-bb`** | Triazine (`AMA014`) | Brand-new BBs in two separate mini-pools: Pool 1 (`17` BB1, `34` BB2/3, `2` BB3-only) & Pool 2 (`17` BB1, `36` BB2/3) | 22,593 (11,271 + 11,322) | 67,779 (~4.0%) | Disjoint pools: ~11,271/protein Public vs. ~11,322/protein Private | **"New ingredients, same frame":** Tests whether models understand chemistry well enough to handle unseen parts on the same triazine frame. |
| **`New library` (`kin0`)** | **Proprietary Non-Triazine** (a completely different 3-way core joined via Fmoc/Boc amide & Suzuki reactions) | Completely unseen (`36` BB1 $\times$ `377` BB2 $\times$ `446` BB3, disjoint from `train` and from each other) | 486,390 | 500,000 (~29.9%) | **100% Private LB** (~166,667 rows/protein on average) | **"New ingredients AND new frame":** Completely hidden from Public LB; tests true cross-scaffold generalization. |

---

## 4. The Core Challenges & Why Most Approaches Struggled

### 4.1 Scale & I/O Engineering Bottlenecks

- **Too big for normal RAM**: At **50.19 GB** uncompressed CSV (295.25M rows), calling `pandas.read_csv()` immediately crashes laptops and Kaggle's 16–30 GB notebooks. Competitors had to use out-of-core streaming engines (**DuckDB / Apache Arrow**, **Dask**, **TFRecords**, `numpy.memmap`, or LMDB) or downsample non-binders.
- **3x wasted compute in row-by-row format**: Because the same 98.4M molecules repeat three times (once per protein), keeping the data in long format forces a neural network to tokenize and encode the exact same SMILES string three times. Pivoting into **wide multi-label format** (one row per molecule with 3 targets `[BRD4, HSA, sEH]`) cuts storage, tokenization, and neural backbone compute by **$3\times$**.
- **Prohibitive 3D & rich-graph costs**: As competitor `yamu_duck` noted (`519135`), precomputing detailed atom/bond chemistry features via RDKit for 98M+ molecules took **~12 hours per data split and ~1 TB of SSD disk**, while generating 3D molecular shapes (`RDKit` conformers / `EGNN`) was both slow and unreliable at 100M+ scale.

### 4.2 Extreme Class Imbalance & Building-Block Memorization Traps

- **Gradient starvation (~0.5% positives)**: With ~99.5% negatives, standard unweighted classification losses can get lazy—predicting near-zero everywhere still gives 99.5% accuracy—requiring careful focal loss, class weighting, or negative sampling to learn rare positives cleanly.
- **The "Building-Block Shortcut" Trap**: In DEL libraries, a single sticky building block often drives binding regardless of what else is attached. EDA on `BRD4` (`belka-reading-and-quick-stats.irnb`) showed that roughly **one-third of building blocks in every slot** (`90/271` BB1, `238/693` BB2, `253/871` BB3) had a **3x or larger** frequency gap between binders and non-binders.
- **Why this fooled models**: If you feed `buildingblock1_smiles`, `buildingblock2_smiles`, and `buildingblock3_smiles` directly—or train a high-capacity CNN/Transformer on triazine SMILES—the model quickly acts like a **giant lookup table**: *"If I see building block #42, output high binding probability!"* That memorization works brilliantly on `Shared-bb` (which uses the same 1,145 blocks), but completely collapses on `Nonshared-bb` and `kin0` (which contain zero familiar blocks).

### 4.3 Base-Rate Calibration & The Mid-Competition Metric Overhaul

How do you score predictions when only 0.5% of molecules bind? Kaggle used **Average Precision (AP / mAP / PR-AUC)**. Intuitively, AP doesn't care if your predicted probability is `0.1` or `0.9` in isolation; it sorts all test molecules from highest predicted score to lowest and measures **how cleanly the true binders float to the very top of your ranked list**.

Early in the competition, Kaggle calculated **one single global AP** across all test rows mixed together. In May 2024, competitors (`junkoda`, `Ruby`, `hengck23`, `Robert Hatch`) discovered a huge unintended loophole:
1. By submitting carefully crafted random numbers split by known vs. unknown building blocks (`unknowns-in-public-test-set.ipynb`), Jun Koda proved mathematically that the Public LB contained only **$f_1 \approx 5.5\% \pm 1.0\%$** unknown-BB rows (far below the `33.9%` in all of `test.csv`), and that those unknown-BB rows had a **~6x higher positive rate** ($p_1 \approx 0.04$ vs. $p_2 \approx 0.0065$ for known BBs)—an artifact of the host sampling harder to ensure enough positive hits inside the small held-out splits.
2. Simply giving random numbers `[0.5, 1.0]` to unknown-BB rows and `[0.0, 0.5]` to known-BB rows more than doubled a **purely random guess's** Public LB score from **0.008 to 0.020**!
3. Real ML models got artificial score jumps just by rescaling probabilities between groups: `Ruby` jumped from **0.639 $\rightarrow$ 0.668** by down-weighting negatives on non-shared BBs, and `hengck23` jumped from **0.620 $\rightarrow$ 0.643** by power-scaling non-shared predictions (`501901`).

On **May 16, 2024** (`503232`), Leash Biosciences fixed the metric (`metric/leash-average-map`) to compute AP **separately inside each `(protein, group)` bucket** and take their **equal-weighted average**:
- **Public LB (6 buckets)**: Average of AP over `3 proteins × {Shared-bb, Nonshared-bb}`.
- **Private LB (9 buckets)**: Average of AP over `3 proteins × {Shared-bb, Nonshared-bb, New library}`.

This killed probability-scaling "hacks," but raised the stakes dramatically: **2/3 of the final Private LB score now came from out-of-distribution molecules**, and **1/3 (`New library`) received zero feedback from the Public LB**.

### 4.4 Out-of-Distribution Generalization & Scaffold Hopping (`kin0`)

The `New library` (`kin0`) hidden in Private LB tested what chemists call **scaffold hopping** (`493294`)—transferring knowledge about what binds a protein from one molecular backbone (triazine) to a completely different molecular backbone (important in real pharma when a drug's original core turns out to be toxic or patented):
- All 98.4M training molecules shared the **triazine** central ring.
- `kin0` swapped in a **trifunctional non-triazine core** assembled using two different chemical reactions (**Fmoc/Boc-protected amide bond formation** and a **Suzuki cross-coupling reaction**, `503232`).
- **Why reaction chemistry broke naive features**: As Robert Hatch documented (`493294`), when building blocks undergo chemical reactions to snap onto a core, "leaving groups" and protective caps (such as Boc caps `CC(C)(C)OC(=O)` and Suzuki boronic esters `B1OC(C)(C)C(C)(C)O1` or bromine `Br`) **break off and disappear**! Roughly **1/3 of the atoms** listed in the raw `buildingblock*_smiles` columns were absent from the final assembled `molecule_smiles`. Models relying on raw building-block columns were literally reading atoms that didn't exist in the finished drug.
- **Post-competition reality check**: After Leash released the full test answer key (`523779`, `518967`, `belka-score-submissions.ipynb`), community audits showed **nearly all models performed close to random guessing (~0.015 AP) on `kin0`**, and **no single model family won across all three regimes**:
  - **1D-CNNs** (convolutional networks over SMILES) were strongest on **`Shared-bb`** across all 3 proteins.
  - **ChemBERTa / Transformers & regularized XGBoost** led on **`Nonshared-bb`**.
  - **Chemprop** (a message-passing GNN) held up slightly better than others on **`kin0`**, though scores were still very low everywhere.

### 4.5 Public-to-Private Shakeup & Validation Breakdown

Because Public LB averaged 6 buckets (`50% Shared-bb`, `50% Nonshared-bb`) while Private LB averaged 9 buckets (`33.3% Shared-bb`, `33.3% Nonshared-bb` from a *different* pool of unseen blocks, `33.3% kin0`), scores that reached **0.589–0.602+** on Public LB were roughly cut in half on Private LB (1st place finished at **0.30619**), triggering massive rank swings:
- **4th Public $\rightarrow$ 988th Private** (`519135`, a GNN with domain adaptation that overfit Public `Nonshared-bb`).
- **2nd Public $\rightarrow$ 13th Private** (`519133`, dropping from **0.529** Public to **0.277** Private).
- **26th Public $\rightarrow$ 128th Private** (`518936`, an ensemble tuned too closely to Public LB).
- **Why Public LB couldn't be trusted**: Antonina Dolgorukova's analysis of >90 submissions (`belka-score-submissions.ipynb`) showed that while `Shared-bb` Public vs. Private scores correlated strongly, **`Nonshared-bb` Public vs. Private correlations were weak** (`BRD4`: **0.65**, `HSA`: **0.36**, `sEH`: **0.35**). Because each `Nonshared-bb` split only contained ~11.3K molecules built from ~50 unseen blocks, optimizing hyperparameters or ensemble weights for the Public LB easily overfit to those specific ~50 blocks!

---

## 5. How the 1st Place Solution Tackled It (Victor Shlepov — Private LB `0.30619`)

### 5.1 High-Level Philosophy

While most top teams built huge multi-model ensembles (15-fold 1D-CNNs, large 77M-parameter ChemBERTa models, or heavy RDKit graph networks) and tuned them against the Public LB, **Victor Shlepov** won 1st place by doing almost the exact opposite:
1. **Shrink the model to block memorization**: Instead of a giant neural network that can memorize 1,145 building blocks, use a deliberately **tiny, shallow Transformer** (`depth=32`, 4 layers, 8 heads).
2. **Teach the model chemistry before showing it binding labels**: Pre-train the Transformer in **two stages**—first on **Masked Language Modeling** (fill-in-the-blank over *all* SMILES, including unlabeled `test` molecules), and second on **predicting 2D chemical fingerprints (ECFP4)** from SMILES text with **frozen token embeddings**.
3. **Avoid Public-LB overfitting**: Use a strict unseen-building-block local validation split (~9M molecules) and discard shortcuts (like feeding fingerprints directly or fusing building-block columns) that only boosted familiar molecules.

### 5.2 Data Consolidation, Linker Handling & External Data Integration

In `make_parquet()` (`belka.py` lines 739–831), Victor merged three datasets into one unified multi-label table (`belka.parquet`, split across 20 Dask partitions for fast out-of-core processing):

1. **Multi-Label Pivoting (`read_parquet`)**:
   - Reads `train.parquet` and `test.parquet` and pivots rows by molecule so each unique molecule appears **once** with a 3-element target vector `[BRD4, HSA, sEH]`.
   - Shrinks `train` from 295.25M single-protein rows to **98.42M** multi-label rows—cutting training time and memory by $3\times$.
2. **Adding External Public DEL Data (`DNA_Labeled_Data.csv`)**:
   - Incorporated an external public DEL dataset from the ChemRxiv paper *"Building Block-Based Binding Predictions for DNA-Encoded Libraries"* (shared by `@hengck23` and preprocessed by `@chemdatafarmer`).
   - That dataset only tested **`sEH`** (it had no `BRD4` or `HSA` measurements). Rather than discarding it, Victor encoded each external row's label vector as `[2, 2, np.clip(read_count, 0, 1)]`, using **`2` as a "missing/ignore" flag (`nan_mask=2`)** for `BRD4` and `HSA` while binarizing `sEH` read counts to `0` or `1`.
3. **Including Unlabeled Test Molecules for Pre-Training**:
   - Pivoted `test.parquet` with dummy labels `[2, 2, 2]` and `subset = 2` so its SMILES strings could be used during unsupervised/structural pre-training (Stages 1 & 2) without leaking any binding labels.
4. **Smart Handling of the `[Dy]` DNA Linker (`[Dy]` vs. `[H]`)**:
   - For the Transformer's text input (`smiles`), Victor kept `[Dy]` (treating the DNA attachment point as an explicit token).
   - For computing target chemical fingerprints in Stage 2 (`smiles_no_linker`), he replaced the artificial `[Dy]` tag with a normal hydrogen atom `[H]` and standardized the string via `rdkit.Chem.CanonSmiles(smiles)`—so RDKit computed realistic drug-like substructures rather than weird dysprosium-atom artifacts!

### 5.3 Validation Split Design

In `validation_split()` (`belka.py` lines 755–803), Victor built an out-of-distribution validation set that mirrored the competition's unseen-block challenge:
- Gathered all **1,145** unique building blocks across `block1`, `block2`, and `block3` in `train`.
- Randomly held out **3% of those building blocks** (~34–35 blocks, `random_state=42`).
- Any training molecule containing **at least one** held-out building block in any of its 3 slots was placed in validation (`subset = 1`); only molecules made exclusively from the remaining 97% of blocks stayed in `train` (`subset = 0`).
- Because each molecule uses 3 slots, holding out 3% of blocks puts roughly $1 - 0.97^3 \approx 8.73\%$ of molecules—**~9 million molecules**—into validation.
- Crucially, `subset = 1` validation molecules were **strictly excluded from both Stage 2 (ECFP pre-training) and Stage 3 (binding fine-tuning)** (`tf.not_equal(x['subset'], 1)` in `fps`; `tf.equal(x['subset'], 0)` in `clf`).

### 5.4 SMILES Tokenization & The 43-Token Vocabulary

Before training, `make_dataset()` tokenized every SMILES string and saved the data as compressed **TFRecord files** (`belka.tfr` and `belka_val.tfr`, `compression='GZIP'`) for high-speed GPU streaming:
- **A "Happy Accident" with `atomInSmiles`**: Victor called `atomInSmiles.smiles_tokenizer(x)`. Normally, `atomInSmiles` can encode rich multi-atom environment tokens; used in its simple default form, it split SMILES into individual atoms, bond symbols, ring digits, and bracketed stereo/charge atoms (essentially a clean character/atom-level tokenizer).
- **The Ultra-Compact 41-Token Chemistry Alphabet (`vocab.txt`)**:
  - **Bonds, Ring Digits & Branching Syntax (16)**: `#` (triple bond), `(`, `)`, `-`, `/`, `\`, `=`, `1`–`9`
  - **Organic & Halide Atoms (13)**: `B`, `Br`, `C`, `Cl`, `F`, `I`, `N`, `O`, `S`, `c`, `n`, `o`, `s` (uppercase = non-aromatic, lowercase = aromatic rings)
  - **Bracketed Atoms, 3D Chirality & DNA Tag (12)**: `[C@@H]`, `[C@@]`, `[C@H]`, `[C@]` (left/right 3D carbon centers), `[Dy]` (DNA linker), `[N+]`, `[N-]`, `[O-]`, `[S+]`, `[Si]`, `[n+]`, `[nH]`
  - Adding `0 = [PAD]` (blank padding) and `1 = [MASK]`/`[UNK]` (masked/unknown token) yielded **`vocab_size = 43`**, padded/truncated to **`max_length = 128`** tokens.
- **Why this simple vocabulary worked**: Rich multi-atom n-grams create thousands of rare tokens tied to specific training building blocks. A 43-token atomic alphabet forces the model to read *any* chemical structure—including completely unfamiliar `kin0` scaffolds—from universal atomic building principles.

### 5.5 Model Architecture: A Compact Pre-LN Transformer Encoder (`Belka`)

Implemented in TensorFlow/Keras (`belka.py` lines 257–513), the `Belka` architecture is a textbook, lightweight **Pre-LayerNorm Transformer encoder** (where layer normalization happens *before* each attention/feed-forward block for stable training):

| Component | Exact Configuration in `belka.py` | Plain-English Role |
| :--- | :--- | :--- |
| **Token Embedding** | `Embedding(input_dim=43, output_dim=32, mask_zero=True)` | Converts each of the 43 SMILES symbols into a 32-number vector, while automatically flagging `[PAD]` zeros so later layers ignore empty padding. |
| **Positional Encoding (`Encodings`)** | Fixed sinusoidal waves (`depth=32`, `max_length=128`) | Scales embeddings by $\sqrt{32}$ and adds sine/cosine position signals so the Transformer knows atom order and bond distance along the SMILES string. |
| **Encoder Stack** | `num_layers = 4` × `EncoderLayer` | Four stacked reasoning layers; each layer runs self-attention (atoms exchanging context) followed by a feed-forward network (processing each atom's updated state), with residual skip connections. |
| **Self-Attention (`SelfAttention`)** | `MultiHeadAttention(num_heads=8, key_dim=32, dropout=0.1)`, `causal=False` | Bidirectional attention (every atom can look at every other atom both left and right, blocked only from attending to `[PAD]` positions via an explicit 2D mask). Uses 8 parallel attention heads of `key_dim=32`. |
| **Feed-Forward (`FeedForward`)** | `Dense(64, activation='gelu') -> Dense(32) -> Dropout(0.1)` | A small 2-layer MLP (`32 -> 64 -> 32`) applied per token position with smooth `gelu` activation. |
| **Task Heads (`mode`)** | **`mlm`**: `Dense(43, activation='softmax')`<br>**`fps`**: `GlobalAvgPool1D -> Dropout(0.1) -> Dense(2048, activation='sigmoid')`<br>**`clf`**: `GlobalAvgPool1D -> Dropout(0.1) -> Dense(3, activation='sigmoid')` | In `fps` and `clf`, `GlobalAvgPool1D` averages the 32-dim vectors across all real (non-padded) atoms into one 32-number summary of the entire molecule, then passes it to the output layer. |

Summing the layer weights from these exact dimensions gives only **~153K trainable parameters** (inferred from the layer shapes: ~1,376 embedding + 4 × 37,888 encoder + 99 classifier head)—hundreds of times smaller than ChemBERTa or large CNN/GNN blends. Victor explicitly tested `depth=64`, `depth=16`, and `>6` encoder layers and found they underperformed; keeping the bottleneck at **`depth=32` and 4 layers** acted as strong structural regularization against memorizing triazine ingredients.

### 5.6 Two-Stage Self-Supervised & Structural Pre-Training

Victor trained the model **completely from scratch** (no external ChemBERTa weights) in two pre-training stages before ever touching binding labels:

#### Stage 1: Masked Language Modeling (`mode='mlm'`) — Learning Chemical Grammar
- **Data Scope**: Combined **all SMILES** (`train` + `val` + `test` + external `sEH` data) with zero binding labels used.
- **Fill-in-the-Blank Task (`get_model_inputs`)**: Randomly hides **15%** of real (non-pad) tokens in each molecule (the classic BERT recipe):
  - **80%** of hidden tokens are replaced by `[MASK]` (token `1`).
  - **10%** are replaced by a random token from `[2, 43)` (forcing the model not to trust every neighbor blindly).
  - **10%** are kept unchanged (forcing it to preserve real tokens).
  - All other 85% of positions are set to `-1` and ignored by the loss.
- **Balanced Focal Loss (`CategoricalLoss`)**: Rare tokens like `I` (iodine) or `[Si]` appear far less often than `C` (carbon). Victor computed each token's inverse square-root frequency ($1/\sqrt{\text{freq}_c}$) on the fly inside each mini-batch (zeroing `[PAD]` and `[MASK]`) and combined it with **Categorical Focal Loss** ($\gamma=2.0$) so rare chemical motifs weren't ignored.
- **Training Scale**: ~**100 epochs** $\times$ **10,000 steps/epoch** $\times$ **`batch_size=2048`** (~20 full passes over the combined dataset).
- **Why it helped**: Even without labels, reading `test` SMILES during MLM exposed the encoder to the syntax of **unseen building blocks and the non-triazine `kin0` scaffold** (a legitimate transductive learning advantage).

#### Stage 2: SMILES-to-ECFP4 Prediction (`mode='fps'`) — "Chemistry Boot Camp"
- **Data Scope**: `train.filter(subset != 1)` — **BELKA train + test + external sEH**, strictly excluding the 3% held-out validation blocks (`subset == 1`).
- **Target**: **2048-bit `ECFPFingerprint(include_chirality=True)`** computed from `[H]`-capped canonical SMILES (`smiles_no_linker`) via `scikit-fingerprints`.
  - *What is ECFP4 in plain English?* Imagine standing on every atom in a molecule and drawing a circle 1–2 chemical bonds wide around it—recording what neighbors are connected and their 3D left/right handedness—then hashing every local neighborhood into a 2,048-bit checklist of `0`s and `1`s.
- **Training Setup**:
  - Swapped the MLM head for `GlobalAvgPool1D -> Dropout(0.1) -> Dense(2048, activation='sigmoid')`.
  - **Locked the token embeddings** and trained the 4-layer encoder + fingerprint head for ~**20–50 epochs** using `BinaryLoss` (`BinaryFocalCrossentropy`).
- **Why This Was the Breakthrough**:
  - Predicting hashed 2,048-bit topological fingerprints from a flat 1D SMILES text string is genuinely hard (the model only achieved **~0.4 MAP** on ECFP reconstruction).
  - Victor intentionally chose ECFP over human-named substructure keys (like MACCS or PubChem) for two reasons: (1) `scikit-fingerprints` computed them fast enough at 100M scale, and (2) because hashed ECFP bits have no simple surface shortcuts, the Transformer was **forced to deduce 2D ring connectivity, branching, and chirality from SMILES syntax**—without any risk of overfitting to noisy binding assay labels ("no pain, no gain").

### 5.7 Supervised Multi-Label Fine-Tuning with Masked Dynamic Focal Loss

#### Stage 3: Predicting Protein Binding (`mode='clf'`)
- **Data Scope**: `train.filter(subset == 0)` — the 97%-block BELKA training molecules (`~89.4M` molecules with all 3 protein labels) plus the external ChemRxiv `sEH` dataset (`[2, 2, 0/1]`).
- **Output**: Swapped the head to `GlobalAvgPool1D -> Dropout(0.1) -> Dense(3, activation='sigmoid')` to output binding probabilities for `[BRD4, HSA, sEH]` simultaneously.
- **Custom Loss (`MultiLabelLoss`, `macro=True, gamma=2.0, nan_mask=2`)**:
  1. **Dynamic Mini-Batch Class Balancing**: Inside each 2,048-molecule batch, counts positives (`1`) and negatives (`0`) per protein via `tf.math.bincount(..., minlength=2, maxlength=2)` (automatically skipping `2`s) and assigns weight $\alpha \propto 1 / \sqrt{\text{freq}}$, normalized separately per protein (`macro=True`). This automatically neutralizes the ~0.4%–0.7% binder imbalance without throwing away 99% of negative training examples.
  2. **Focal Modulation**: Multiplies by $(1 - p_t)^{\gamma}$ ($\gamma=2.0$), down-weighting easy `0`s so gradient updates focus on borderline/hard molecules.
  3. **Missing-Label Masking**: Multiplies element-wise by `mask = (y_true != 2)` so external `sEH` rows train the `sEH` output and shared backbone while leaving `BRD4` and `HSA` untouched.
  4. **Macro-Averaging**: Averages loss equally across all 3 protein targets, matching the competition's per-protein equal weighting.
- **Validation Metric & Optimization**: Evaluated with `MaskedAUC` (`keras.metrics.AUC(curve='PR', multi_label=True, num_labels=3)` ignoring `mask == 2`) across `validation_steps = 2000` ($\approx 4.1\text{M}$ OOD validation molecules per pass), trained with `Adam`, `ReduceLROnPlateau(factor=0.5, patience=5)`, and `EarlyStopping(patience=20)`.

### 5.8 Infrastructure, Hyperparameters & Published Code Caveats

- **Compute**: Entire 3-stage pipeline trained on a **single A100 GPU on Google Colab**—made possible by 3x multi-label pivoting, the lightweight `depth=32` / 4-layer model, `batch_size=2048`, and pre-tokenized GZIP-compressed TFRecords.
- **Key Parameters (`set_parameters` in `belka.py`)**:
  - `batch_size = 2048`, `buffer_size = 10,000,000` (shuffle buffer)
  - `max_length = 128`, `vocab_size = 43`
  - `depth = 32`, `num_heads = 8`, `num_layers = 4`, `activation = 'gelu'`, `dropout_rate = 0.1`
  - `masking_rate = 0.15`, `epsilon = 1e-7`, `seed = 42`
  - `steps_per_epoch = 10,000`, `validation_steps = 2,000`, `patience = 20`
- **Notes on the Published Code (`belka.py` / `belka2024-1stplacesolution.ipynb`)**:
  - Victor uploaded the full code and vocabulary (`victorshlepov/belka2024-finalsolution`), noting he no longer had the full original trained weights and planned to retrain from scratch.
  - Because `belka.py` is a recovered utility script, `make_submission()` still contains a `.iloc[:1000]` slice on `read_parquet(subset='test')` (line 685), and line 997 ends with an unfinished snippet `df = tf.data.Dataset.load('working/belka_val.tfr', c)` (omitted in the Kaggle notebook version).

---

## 6. What Did Not Work & Comparative Field Perspective

### 6.1 Victor Shlepov's Negative Experiments

In his solution writeup (`519020`), Victor listed six popular ideas that **failed** or hurt OOD generalization in his testing:
1. **Complex tokenization schemes (bi-grams, tri-grams, full `atomInSmiles` subwords)**: Larger subword tokens overfit to recurring triazine building-block fragments instead of generalizing atom-by-atom.
2. **Deeper or wider Transformers (`depth > 32` or `num_layers > 6`)**: Extra model capacity made it easier to memorize training building blocks, hurting validation/Private LB.
3. **Multi-input models (feeding SMILES + ECFP fingerprints together)**: Giving the model precomputed ECFP bits as an *input* let it lean on brittle hash-bit correlations; forcing it to *predict* ECFP from SMILES during pre-training worked much better.
4. **Pre-training on ZINC (general external chemistry)**: After ~1 month experimenting with ZINC pre-training, Victor found it transferred poorly compared to in-domain MLM + ECFP pre-training on BELKA + test SMILES.
5. **Exotic custom loss functions**: Standard `BinaryFocalCrossentropy` (plus dynamic `rsqrt` class weighting in `clf`) beat custom loss designs.
6. **Gated fusion of building blocks**: Explicitly wiring `buildingblock1/2/3` as separate branches reinforced building-block memorization and failed whenever test molecules had unseen blocks or a non-triazine core.

### 6.2 Comparison Across Model Families in Post-Competition Evaluations

| Approach | Typical Public LB | Typical Private LB | Strengths & Failure Modes Observed |
| :--- | :--- | :--- | :--- |
| **1D-CNN on tokenized SMILES** (e.g., `belka-1dcnn-starter-with-all-data`, 15-fold blends) | ~0.38–0.44 | ~0.25–0.31 (several unselected checkpoints hit ~0.26–0.31) | Best family on **`Shared-bb`** (recognizes familiar local SMILES patterns well); high random variance across seeds/epochs on unseen splits. |
| **Pre-trained ChemBERTa / MolFormer + GBDTs/GNN ensembles** (e.g., 2nd Public / 13th Private) | **0.529–0.602** | ~0.275–0.294 (sharp shakeup) | Strong on `Shared-bb` and Public `Nonshared-bb`; tuning ensemble weights on Public LB overfit to the Public `Nonshared-bb` pool. |
| **Rich RDKit Graph Neural Networks (GAT/EGAT) + Domain Adaptation** (e.g., 4th Public / 988th Private) | **0.517** | Collapsed to **988th** | High Public LB via rich atom/bond engineering and cosine domain adaptation; severe overfitting to Public distribution. |
| **Victor Shlepov's Pre-trained Tiny Transformer (MLM $\rightarrow$ ECFP $\rightarrow$ Clf)** | — | **0.30619 (1st Place)** | Shallow `depth=32` capacity + transductive MLM on all SMILES + SMILES-to-ECFP structural pre-training avoided Public-LB overfitting and held up best on Private LB. |

*(Note: In post-competition discussions `518943` and `523779`, a few participants reported unselected single checkpoints—such as Maciej Sypetkowski's MLP on Morgan+MACCS+ChemBERT_chEMBL at `0.347` Private / `0.352` Public, and AC's epoch-28 1D-CNN fold at `0.310` Private / `0.386` Public—that were left unchosen because they looked weaker on the noisy Public LB, underscoring how misleading the Public LB was.)*

---

## 7. Key Takeaways & References

1. **Predict chemical structure as a pre-training task rather than feeding it as a shortcut**: Giving models fingerprints as inputs encourages memorization; forcing a compact SMILES Transformer to *predict* 2,048-bit chiral ECFPs from text acts as a powerful structural regularizer.
2. **Small capacity is a feature, not a bug, under combinatorial redundancy**: With 98.4M molecules generated from just 1,145 building blocks, oversized models memorize ingredients. Capping capacity (`depth=32`, 4 layers) prevented shortcut learning.
3. **Out-of-distribution drug discovery remains wide open**: With ~11.3K molecules per protein in `Nonshared-bb` and all `kin0` molecules hidden in Private LB, post-competition evaluations confirmed that generalizing across entirely new chemical scaffolds (`kin0`) is still an unsolved frontier in ML-driven drug discovery.

### Local Source Artifacts Referenced
- Competition overview & pages: [documentation/competition_details/README.md](../competition_details/README.md), [data-description.md](../competition_details/pages/data-description.md), [description.md](../competition_details/pages/description.md), [evaluation.md](../competition_details/pages/evaluation.md), [additional-details.md](../competition_details/pages/additional-details.md)
- Leaderboard & metadata: [leaderboard.csv](../competition_details/leaderboard.csv), [files.csv](../competition_details/files.csv), [competition_metadata.csv](../competition_details/competition_metadata.csv)
- 1st place writeup & code: [1st_place_solution.md](../competition_details/1st_place_solution.md), [belka.py](../competition_details/1st_place_kernel/belka.py), [vocab.txt](../competition_details/1st_place_kernel/vocab.txt), [belka2024-1stplacesolution.ipynb](../competition_details/1st_place_kernel/belka2024-1stplacesolution.ipynb)
- Host announcements & community analyses: [host_and_key_discussions.json](../competition_details/host_and_key_discussions.json), [community_solutions_and_findings.json](../competition_details/community_solutions_and_findings.json), [leash-average-map.ipynb](../competition_details/reference_kernels/leash-average-map.ipynb), [belka-reading-and-quick-stats.irnb](../competition_details/reference_kernels/belka-reading-and-quick-stats.irnb), [unknowns-in-public-test-set.ipynb](../competition_details/reference_kernels/unknowns-in-public-test-set.ipynb), [belka-score-submissions.ipynb](../competition_details/reference_kernels/belka-score-submissions.ipynb)
