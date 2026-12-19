# NeurIPS 2025 – Open Polymer Prediction: Competition & 1st Place Solution Analysis Report

> **Evidence Basis & Scope:** This report is synthesized **exclusively** from the local artifacts pulled into [`competition_details/`](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/)—official competition pages, metadata CSVs, host and community discussion threads, the 1st-place writeup and inference notebook, and pulled reference notebooks. Raw competition CSV datasets (`train.csv`, `test.csv`, `train_supplement/*.csv`) were **not downloaded** (metadata-only inspection totaling **1.21 MB**). Any dataset row counts, summary statistics, or public/private split percentages quoted below are explicitly attributed to the specific local page, discussion post, or writeup that reported them. Notebooks were inspected statically without execution.

---

## Glossary & Domain Concepts Cheat Sheet

No chemistry or materials science background is assumed in this report. Refer back to this table whenever domain terminology appears:

| Term | Plain-English Meaning | Everyday Analogy | How It Appears in the ML Dataset |
| :--- | :--- | :--- | :--- |
| **Polymer** | A giant chain-like molecule built by linking thousands of identical small building blocks end-to-end (e.g., plastic bottles, rubber, nylon, DNA). | A long beaded necklace made from one repeating bead shape. | Represented implicitly by a **single repeating unit** (not the whole chain) in the `SMILES` column. |
| **Monomer / Repeat Unit** | The single repeating chemical building block inside a polymer chain. | One individual bead (with two hooks to connect left and right). | One row in `train.csv` / `test.csv`, with `*` marking the two connection hooks. |
| **SMILES** | *Simplified Molecular Input Line Entry System* — a compact ASCII text language for encoding a 2D chemical graph (atoms and bonds) as a string. | Writing out a family tree or circuit diagram as a one-line text formula using brackets for branches. | The sole input feature column (`SMILES`), e.g., `*C=C(*)C` or `*C(=C*)C`. |
| **Polymerization Point (`*`)** | Wildcard marker showing the two ends where a repeat unit bonds to neighboring copies of itself to form a long chain. | The clasp/hook positions on a single necklace bead. | Literally the `*` character in SMILES (`atomic_num == 0` in RDKit). |
| **Canonical SMILES** | The single standardized text string chosen by cheminformatics software (e.g., RDKit) so identical molecules always share the same string. | Alphabetizing the ingredients of a recipe so "salt + pepper" and "pepper + salt" match. | Computed via `Chem.MolToSmiles(mol, canonical=True)` for deduplication and train/test matching. |
| **Molecular Dynamics (MD) Simulation** | A physics simulation that puts virtual atoms in a box, assigns forces between them, and steps Newton's laws forward millions of times to measure material properties. | Running a supercomputer video game of bouncing Lego blocks to estimate how stiff or dense the real plastic will be. | The **ground-truth generator** for all five targets (averaged over multiple simulation runs). |
| **Glass Transition Temperature (`Tg`)** | Temperature (°C) where a rigid, brittle polymer softens into a flexible, rubbery state. | Why a rubber hose turns brittle like glass in liquid nitrogen, or why a plastic fork softens in boiling water. | Target column `Tg` in °C (most controversial target due to unit/distribution shifts). |
| **Fractional Free Volume (`FFV`)** | Fraction of total material volume that is empty microscopic space between tangled polymer chains (dimensionless ratio, 0–1). | Air gaps left between dry spaghetti packed inside a jar. | Target column `FFV` (most abundant label in training data; easiest to predict). |
| **Thermal Conductivity (`Tc`)** | How efficiently heat passes through the polymer (W/(m·K)). | Why a metal spoon feels hot quickly in soup while a plastic handle stays cool. | Target column `Tc` (scarce label; heavily weighted by the metric). |
| **Density (`Density`)** | Mass per unit volume of the bulk polymer (g/cm³). | How heavy a solid block of plastic feels compared to the same-sized cup of water (1.0 g/cm³). | Target column `Density` (scarce label; strongly tied to atomic mass like fluorine). |
| **Radius of Gyration (`Rg`)** | Average spatial spread of a polymer chain's mass around its center of mass, in Ångströms (Å = 10⁻¹⁰ m). | Whether a piece of yarn is balled up tightly (small `Rg`) or stretched out loosely (large `Rg`). | Target column `Rg` (scarce label; sensitive to chain simulation setup). |
| **RDKit / Mordred Descriptors** | Hand-crafted numerical properties computed deterministically from a 2D/3D molecular graph (molecular weight, ring counts, surface area, partial charges, etc.). | Extracting summary statistics (word count, punctuation ratio, depth) from source code. | Hundreds to thousands of tabular columns fed into GBDTs, AutoGluon, and TabM. |
| **Molecular Fingerprints** | Fixed-length binary/count vectors (Morgan/ECFP, Atom Pair, Topological Torsion, MACCS keys) encoding which local atom neighborhoods or chemical substructures appear. | A bag-of-n-grams / hashed feature vector for chemical subgraphs. | Bit/count arrays (e.g., 512–2,048 bits) concatenated into tabular or hybrid GNN models. |
| **Tanimoto Similarity** | Jaccard overlap between two molecules' binary fingerprint vectors (`|A ∩ B| / |A ∪ B|`, 0 to 1). | Overlap score measuring how structurally similar two molecules are. | Used for leakage checks (e.g., dropping train molecules with Tanimoto > 0.99 to val) and Butina clustering. |
| **3D Conformer** | A plausible 3D coordinate layout (x, y, z positions of atoms) generated for a 2D molecule (e.g., RDKit ETKDGv3 + MMFF optimization). | Turning a flat paper origami diagram into a 3D folded shape. | Required input for 3D models like **Uni-Mol 2** and 3D shape descriptors (`NPR1`, `NPR2`, `Eccentricity`). |
| **PI1M** | A public benchmark dataset of ~1 million hypothetical polymers (generated by an ML model trained on ~12,000 real polymers from PolyInfo). | A giant pool of unlabeled synthetic sentences used for semi-supervised pretraining. | External unlabeled source for 1st place's 2-stage BERT ranking pretraining and local MD simulations. |
| **Backbone vs. Sidechain** | The **backbone** is the main continuous path connecting the two `*` polymerization hooks; **sidechains** are branches hanging off that main path. | A tree trunk (backbone) vs. its twigs and leaves (sidechains). | Custom graph features separating rigidity/bulk on the trunk vs. packing-disrupting branches. |
| **wMAE** | *Weighted Mean Absolute Error* — the official competition metric that normalizes each property by its value range and upweights sparser targets via √(1/nᵢ). | Grading a 5-subject exam where a rare, narrow-scale subject gets multiplied up so every subject matters. | Official evaluation metric (`lower is better`). |

---

## 1. Executive Summary

The **NeurIPS 2025 – Open Polymer Prediction** competition ([`neurips-open-polymer-prediction-2025`](https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025)) challenged 2,240 teams (after leaderboard cleaning; 2,285 teams / 2,704 participants at close) to predict **five physical properties** of polymers—`Tg`, `FFV`, `Tc`, `Density`, and `Rg`—solely from each polymer's repeating-unit **SMILES** text string. Sponsored by the **University of Notre Dame** (with collaborators at the University of Wisconsin–Madison) and offering **\$50,000** in prizes, the competition ran from **June 16 to September 15, 2025** as a code competition with a hidden ~1,500-polymer test set.

### Winning Score vs. the Field

| Rank / Benchmark | Team | Private LB (wMAE ↓) | Notable Context |
| :--- | :--- | :---: | :--- |
| **1st Place** | **James Day (`jsday96`)** | **0.07536** | Solo win; raw ensemble `0.089` Private / `0.058` Public → `0.075` Private / `0.054` Public with `Tg` shift |
| **2nd Place** | Ezra | **0.07722** | `+40°C` shift on public notebook ensemble; abandoned C→F (`1.8x + 32`) which scored **0.068** Private! |
| **3rd Place** | Ghy HUST CS (`hongyu Guo`) | **0.07820** | First Kaggle competition; GNN + Morgan FP + post-hoc linear calibration (`0.080` → `0.078`) |
| **4th Place** | Felipe Ferreira | **0.07934** | LightGBM + `quantile` loss (`α = 0.85` for `Tg`/`Rg`, `0.5` for others) |
| **5th Place** | Suleyman Bilgin | **0.07996** | Top 5 cutoff (`\$5,000` prize) |
| **8th Place** | Dmitry Uarov | **0.08271** | TabM-only (`No Tg Post Processing`), Butina-clustered CV, `POINT2` external data (`+20°C` alignment) |
| **10th Place** | Giorgos F | **0.08340** | Feature-centric LightGBM (5,400 → ~1,900–2,800 via statistical gating + physics bundles) |
| **20th Place** | ISAKA Tsuyoshi | **0.08586** | Public 407th → Private 20th; tabular multi-model blend (`CV 0.0436`, `Public 0.065`) |
| **Post-hoc Replication** | `Wu Kerui1006` (late sub) | *0.09612 → 0.07262* | Unchanged `v5.1` pipeline; single line `Tg = Tg * 9/5 + 45` gained **0.0235 wMAE** (4× all modeling) |

### What Actually Drove the Win

Two distinct factors separated 1st place from the pack:

1. **Detecting and correcting a massive `Tg` distribution shift between train and test (`0.089 → 0.075` Private LB, `-0.014 wMAE`).** After an early leak forced an emergency test-set swap—followed by a Kelvin-vs-Celsius fix and an `FFV` anomaly—the final hidden test set still had a dramatically higher `Tg` distribution (community-reported private mean ~`179°C` / median ~`169°C` vs. train mean ~`96.45°C` / median ~`74.04°C`). Using statistical LB probing, James Day added an offset calibrated to `std(Tg) × 0.5644` (and hedged with one unshifted final submission).
2. **A genuinely strong, diverse modeling stack (`0.058` Public / `0.089` Private raw — beating every single unshifted model in the top-10 writeups except Dmitry Uarov's `POINT2`-powered TabM).** Key technical pillars included:
   - **2-stage BERT pretraining inspired by RankUp**: Pretraining general/code transformers (`ModernBERT-base`, `CodeBERT`, `polyBERT`) on pairwise property ranking across **50,000 pseudolabeled PI1M polymers**, which boosted BERT models by **~0.004 LB / ~0.01 CV**—surpassing their own teacher ensembles.
   - **Multi-dataset cleaning**: Consolidating 7 external datasets (including **1,116 MD simulations run locally** by the winner) with isotonic-regression label rescaling, error-ratio filtering, and Optuna-tuned per-dataset sample weights.
   - **Model diversity**: Blending `CodeBERT` + `ModernBERT-base` (with 50× test-time SMILES augmentation and median aggregation) + `AutoGluon 1.4.0` (`best` preset, which beat a manually tuned `XGB + LGBM + TabM` stack by ~2%) + `Uni-Mol 2 84M` (3D conformer transformer, for 4 of 5 targets).

### Top 5 Lessons

1. **Audit train/test alignment before grinding modeling rounds.** In MAE-based competitions with a shifted single target, a systematic offset can easily dwarf months of feature engineering—by **4×** in `Wu Kerui1006`'s controlled replication (`0.0059` modeling gain vs. `0.0235` shift gain).
2. **Code-pretrained transformers beat chemistry-specific models on SMILES.** Counterintuitively, `ModernBERT-base` (`0.0584` CV) and `CodeBERT` (~tied best) crushed `ChemBERTa` (`0.0634` CV), `polyBERT` (reported as `0.592`, likely `0.0592` CV), and `DeBERTa-v3-large`—and smaller `-base` beat `-large`.
3. **Pairwise-ranking pretraining on unlabeled data beats vanilla distillation.** Turning noisy ensemble pseudolabels into a margin-masked pairwise classification task (`A > B`?) filters out teacher regression noise while teaching rich chemical representations.
4. **External datasets have systematic simulation biases that must be harmonized—not blindly concatenated.** Overlap checks revealed large offsets (e.g., `Density -0.118`, `POINT2 Tg +20°C`, `TgSS * 0.71 + 22`) caused by different MD protocols/simulation lengths.
5. **When raw labels are scarce and noisy, modern tabular AutoML (`AutoGluon` + `TabM`) and strong regularization punch far above their weight.** AutoGluon `best` outperformed hand-tuned GBDT+TabM ensembles with ~20× less compute.

---

## 2. What the Competition Was About (Domain Deep-Dive)

### 2.1 Real-World Motivation & Context

Polymers underpin modern civilization—from packaging plastics and synthetic fibers to lithium-ion battery membranes, aerospace composites, flexible electronics, and biodegradable medical implants. Designing a new polymer with a specific combination of properties (e.g., heat-resistant yet lightweight, thermally conductive yet electrically insulating, or breathable for gas-separation membranes) traditionally requires synthesizing candidates in a wet lab or running expensive **Molecular Dynamics (MD) simulations**.

As the organizers from the **University of Notre Dame** and **University of Wisconsin–Madison** explained in the [Welcome post](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/host_and_key_discussions.json) (Topic `584948`), progress in ML-guided polymer discovery has been bottlenecked by a **severe lack of open-source, consistently labeled datasets**. While small-molecule drug discovery has large benchmarks with hundreds of thousands of labels, polymers are much harder to simulate and curate: each single data point can take **hours of GPU/CPU simulation time**. (In 1st place's own local pipeline, simulating a single polymer took ~1–5 hours!)

The goal of Open Polymer Prediction 2025 was therefore **virtual screening**: train a model that takes only a cheap text representation of a polymer's chemical repeat unit and predicts all five macroscopic/microscopic properties in **milliseconds**, enabling scientists to filter millions of hypothetical polymers before spending lab or supercomputer budgets.

### 2.2 How the Ground Truth Was Generated (Step-by-Step MD Pipeline)

Unlike real-world wet-lab measurements, **all ground truth in this competition came from averaging multiple runs of Molecular Dynamics (MD) simulations** ([`description.md`](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/pages/description.md)), following the protocols referenced by the hosts in Topic `608289` (`ACS JCIM 2021` for `Tg`, `ScienceDirect 2022` for `Tc`/`Density`/`Rg`, using LAMMPS) and illustrated independently by James Day's open-source RadonPy/LAMMPS pipeline:

```mermaid
flowchart LR
    A["1. Monomer SMILES\n(Repeat unit with * hooks)"] --> B["2. 3D Conformation &\nCharge Assignment\n(e.g., Psi4 / b97-3c / ETKDG)"]
    B --> C["3. Virtual Polymerization\n(Stitch repeat units into\n~600-atom chains)"]
    C --> D["4. Amorphous Cell Packing\n(Pack e.g. 10 chains into\na low-density periodic box)"]
    D --> E["5. LAMMPS MD Equilibration\n(Heat/cool & relax atoms\nunder physics force fields)"]
    E --> F["6. Property Extraction\n(Average multiple runs:\nTg, FFV, Tc, Density, Rg)"]
    F --> G["7. Sparse ML Table\n(id, SMILES, 5 targets\nwith heavy NaNs)"]
```

In plain English, here is what each step does:

1. **Start with a repeat unit (`SMILES`)**: Instead of specifying a giant chain of 10,000 atoms, chemists specify the smallest repeating motif plus two `*` attachment hooks.
2. **Generate 3D geometry & partial electrical charges**: Quantum-chemistry or fast force-field approximations compute where each atom sits in 3D space and how strongly it pulls electrons (since atoms attract/repel electrostatically). *Quirk:* Fast methods sometimes crash or hang on tricky molecules—James Day reported ~50% crash rate with Psi4 Hartree-Fock vs. 5× slower `b97-3c`.
3. **Polymerize into chains**: The software connects copies of the monomer head-to-tail at the `*` markers until a target chain length is reached (e.g., ~600 atoms per chain in 1st place's RadonPy pipeline).
4. **Build an "amorphous cell"**: Multiple tangled chains (e.g., 10 chains) are dropped into a periodic 3D simulation box at low density (so chains don't overlap/explode initially), then compressed.
5. **Run LAMMPS MD simulation**: Newton's equations of motion are integrated over tiny femtosecond timesteps at controlled temperatures and pressures (cooling ramps for `Tg`, equilibrium runs for `Density`/`Rg`/`FFV`, heat-flux runs for `Tc`).
6. **Extract & average properties**: Because random initial chain packing introduces thermal noise, multiple simulation runs are averaged. **Crucial consequence:** different MD software settings (chain length, force field, cooling rate, pre-production time, `Tg` knee-fitting algorithm) produce **systematic offsets** across datasets—which is why external datasets (and, according to the hosts, even the private test set!) disagree with `train.csv` by tens of °C in `Tg` or `~0.118 g/cm³` in `Density`.

> **Important Note on Missing Ground-Truth Details:** Participants repeatedly asked the hosts (e.g., Aleksey Trepetsky in Topic `584948`) for the exact force field, timestep, cooling rate, chain length, and simulation code. The hosts did not release raw numerical MD logs during the competition, instead pointing post-competition to two reference papers (`doi:10.1021/acs.jcim.1c01031` and `pii/S2542529322002486`) and promising a future post-competition report (Topic `609070`).

### 2.3 Detailed Breakdown of the Five Target Properties

| Target | Full Name | Units | Plain-English Meaning & Analogy | Real-World Importance | Train Bounds (`MINMAX_DICT`)* | Label Availability & Quirks |
| :--- | :--- | :---: | :--- | :--- | :---: | :--- |
| **`Tg`** | Glass Transition Temperature | °C | Temperature where a hard, glassy plastic softens into a rubbery material (like warming a cold stick of chewing gum). | Dictates safe operating temperatures for electronics, car parts, packaging, and aerospace resins. | `[-148.03, 472.25]` (range `620.28`) | Sparse (~8.2k after merging external data per 4th place). **Major unit/shift controversy** (K→°C mid-comp, severe train vs. private shift). |
| **`FFV`** | Fractional Free Volume | unitless (ratio) | Share of total volume that is empty microscopic gaps between chains (like air spaces in a jar of dry pasta). | Controls gas permeability (membranes/packaging) and small-molecule diffusion. | `[0.2270, 0.7771]` (range `0.5501`) | **Most abundant** (~7,030 per 4th place). Lowest prediction error (MAE ~`0.0045` per ImperfectKitto). No overlap with other targets in raw train per `608226`. Community flagged values >0.30 vs. textbook 0.10–0.25 (`584948`) and an `FFV` error notebook (`i-found-tg-ffv-error.ipynb`). |
| **`Tc`** | Thermal Conductivity | W/(m·K) | Rate at which heat flows through the polymer (plastic insulators ≈ 0.1–0.3 vs. copper ≈ 400). | Crucial for heat dissipation in LEDs, batteries, and flexible electronics. | `[0.0465, 0.5240]` (range `0.4775`) | Very scarce (~866 merged per 4th place). **Highest effective weight per unit error** in `wMAE`. External `RadonPy` had suspicious outliers `> 0.402` (1st place); 4th place capped `Tc > 1` → `0.8`. |
| **`Density`** | Polymer Density | g/cm³ | Mass packed into a fixed volume (water = 1.0; floating plastics < 1.0; heavy fluorinated plastics > 1.8). | Governs weight/strength trade-offs, buoyancy, and transport costs. | `[0.7487, 1.8410]` (range `1.0923`) | Scarce (~1,247 merged per 4th place). Heavily driven by atomic mass per atom (e.g., fluorine weighs ~19× hydrogen). External `ChemProps` required `-0.118` bias correction (`neurips-baseline-external-data.ipynb`). |
| **`Rg`** | Radius of Gyration | Å (10⁻¹⁰ m) | Root-mean-square distance of chain atoms from the chain's center of mass (coiled yarn vs. stretched yarn). | Measures chain stiffness, conformation, viscosity, and mechanical entanglement. | `[9.7284, 34.6729]` (range `24.9446`) | **Scarcest** (~614 merged per 4th place). Very sensitive to MD pre-production equilibration settings (flagged by Oleg Gromov `608182`). 4th place dropped `Rg > 31` as outliers. |

*\*Exact bounds hardcoded in the official metric implementation [`open-polymer-2025.ipynb`](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/reference_kernels/open-polymer-2025.ipynb) (rounded here for display; exact floats in Section 4.1).*

**Key Label Quirks:**
- **Extreme partial labeling (sparse multi-task matrix):** Almost no polymer has all 5 properties measured. In fact, ImperfectKitto (`608226`) plotted the official `train.csv` correlation matrix and reported that **no rows with `Tg`, `Tc`, `Rg`, or `Density` had `FFV` annotated**! That breaks naive multi-task neural networks and explains why top teams mostly built **property-specific models** (one model per target) rather than a single shared multi-task head.
- **Noisy external-to-host alignment:** Because MD simulation parameters differ across labs and papers, concatenating raw external data introduces **concept drift / label offset** between datasets (e.g., `POINT2` `Tg` vs. host `Tg` differed by `>20°C` on 91 overlapping SMILES).

### 2.4 Competition Logistics

| Attribute | Details (from Local Artifacts) |
| :--- | :--- |
| **Title / Slug** | NeurIPS – Open Polymer Prediction 2025 (`neurips-open-polymer-prediction-2025`; listed as `open-polymer-challenge` in [`rules.md`](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/pages/rules.md)) |
| **Sponsor / Hosts** | **University of Notre Dame** (Holy Cross Dr, Notre Dame, IN) with ML & polymer researchers from **University of Wisconsin–Madison** (`alexliu99`, NeurIPS 2025 workshop track) |
| **Timeline** | Start: **June 16, 2025** · Entry & Team Merger Deadline: **September 8, 2025** · Final Submission Deadline: **September 15, 2025 (23:59 UTC)** ([`timeline.md`](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/pages/timeline.md)) |
| **Total Prizes** | **\$50,000** — 1st: \$12,000 · 2nd: \$10,000 · 3rd: \$10,000 · 4th: \$8,000 · 5th: \$5,000 · Top Student Group: \$5,000 ([`prizes.md`](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/pages/prizes.md)) |
| **Scale & Participation** | **2,240 teams** in final cleaned [`competition_metadata.csv`](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/competition_metadata.csv); Elizabeth Park's recap (`608105`, Sept 17, 2025) reported **10,400 registrations, 2,704 participants, 2,285 teams, 53,464 submissions, 101 countries** (637 first-time competitors, 33 in the top 100) — gap of 45 teams reflects post-close disqualifications/cleaning. |
| **Submission Format** | Code competition (Notebooks only), output file `submission.csv` with columns: `id,Tg,FFV,Tc,Density,Rg`. Max 5 submissions/day, max 2 final selected, max team size 5. |
| **Compute & Rules** | CPU Notebook **≤ 9 hours** · GPU Notebook **≤ 9 hours** · **Internet disabled** · Freely & publicly available external data/pretrained models allowed (subject to "Reasonableness Standard" — no excessive cost/geo restrictions). |
| **Licensing** | Competition data: **CC-BY-NC-SA 4.0** · Winner obligations: **MIT open-source license** (with carve-outs for incompatible pretrained models/input data, per `rules.md` Section 2.5.a.3). |

---

## 3. What the Data Was Like

### 3.1 File Inventory & Storage Footprint (Metadata Only)

From [`files.csv`](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/files.csv), the entire competition dataset is **remarkably tiny**—just **7 CSV files totaling 1,263,983 bytes (~1.21 MB)**! Every file carries a `creationDate` of **`2025-07-07`** (reflecting the mid-competition data refresh after the initial June 16 launch and test leak):

| File Path | Exact Size (bytes) | Human Size | Creation Date (UTC) | Role & Description ([`data-description.md`](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/pages/data-description.md) / Reference Notebooks) |
| :--- | ---: | ---: | :--- | :--- |
| `train.csv` | 691,254 | 675.05 KB | `2025-07-07 16:35:23` | Main labeled training set: `id`, `SMILES`, `Tg`, `FFV`, `Tc`, `Density`, `Rg`. |
| `test.csv` | 263 | 263 B | `2025-07-07 16:35:23` | Public placeholder stub (`id`, `SMILES`); replaced during hidden scoring by ~1,500 polymers. |
| `sample_submission.csv` | 87 | 87 B | `2025-07-07 16:35:23` | Format template with 3 dummy rows (`id,Tg,FFV,Tc,Density,Rg`). |
| `train_supplement/dataset1.csv` | 37,682 | 36.80 KB | `2025-07-07 16:35:23` | `Tc` data (`TC_mean` column) from host's older simulation results. |
| `train_supplement/dataset2.csv` | 463,888 | 453.02 KB | `2025-07-07 16:35:23` | **Unlabeled SMILES only** from a leaked/referenced `Tg` table (Discussion `585178`); labels withheld. |
| `train_supplement/dataset3.csv` | 3,621 | 3.54 KB | `2025-07-07 16:35:23` | Host's older `Tg` simulation results (per `i-found-tg-ffv-error.ipynb` & `10th` place notebook). |
| `train_supplement/dataset4.csv` | 67,188 | 65.61 KB | `2025-07-07 16:35:23` | Host's older `FFV` simulation results (per `i-found-tg-ffv-error.ipynb` & `10th` place notebook). |
| **Total** | **1,263,983** | **1.21 MB** | — | Raw CSVs were **not downloaded**; inspection is metadata-only. |

> **Why is `test.csv` only 263 bytes?** Like many Kaggle code competitions, the visible `test.csv` contains just a few example rows so notebooks can debug quickly. At grading time, Kaggle swaps in the hidden test set (**~1,500 polymers**, per `data-description.md`) and re-runs the notebook offline.

### 3.2 Schema & Input Representations (How a `SMILES` String Becomes ML Inputs)

The dataset has **no numerical input columns**—just `(id, SMILES)`. Everything a model learns must be extracted from `SMILES`!

#### Concrete Decoded Example: `*C=C(*)C` vs. `*C(=C*)C`

Taken directly from Dmitry Uarov's baseline ([`neurips-baseline-external-data.ipynb`](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/reference_kernels/neurips-baseline-external-data.ipynb), Cell 2), consider the repeating unit of **polyisoprene** (synthetic natural rubber):
- String A: `*C=C(*)C`
- String B: `*C(=C*)C`

Here is how to read every character:
- `C` = Carbon atom (hydrogens are **implicit**—RDKit infers them so each carbon has 4 bonds).
- `=` = Double bond between the two carbons.
- `(...)` = A **branch** attached to the preceding atom.
- `*` = **Polymerization attachment point** (where this repeat unit connects to the previous and next units in the chain).

Notice both strings describe the **exact same 2D graph**: a central `C=C` double bond where the left carbon connects to `*`, and the right carbon connects to both a second `*` and a methyl branch (`-C`). A naive string parser treats them as different molecules—until **RDKit canonicalization** maps both to the exact same canonical string!

#### How Competitors Turned One `SMILES` Into Four ML Modalities

```mermaid
flowchart TD
    S["Input String:\n*C=C(*)C"] --> T["1. Sequence / Tokens\n(ModernBERT, CodeBERT,\npolyBERT, ChemBERTa, 1D CNN)"]
    S --> V["2. Fixed Vectors / Tabular\n(RDKit/Mordred Descriptors,\nMorgan/AtomPair/MACCS FPs,\nBackbone-Sidechain, Gasteiger)"]
    S --> G["3. 2D Molecular Graph\n(Atoms=Nodes, Bonds=Edges;\nGATv2, GINEConv, GREA;\noptional *↔* periodic edge!)"]
    S --> D3["4. 3D Conformer Point Cloud\n(RDKit ETKDGv3 → xyz coords;\nUni-Mol 2 84M/164M,\n3D Shape: NPR1, NPR2, Ecc.)"]
```

- **Sequence / Text augmentation trick:** Because one graph has *many* valid non-canonical SMILES strings (different starting atoms and traversal orders), sequence transformers (`ModernBERT-base`, `CodeBERT`, 1D CNN) can multiply training data 10× and run **50× test-time augmentation (TTA)** by asking RDKit to emit randomized atom orderings.
- **Periodic graph trick (3rd place kernel):** In [`lgbm-xgb-feature-with-bert.ipynb`](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/reference_kernels/lgbm-xgb-feature-with-bert.ipynb), `smiles_to_periodic_graph()` detects the two `*` wildcard atoms and adds a **synthetic wrap-around edge** connecting them (`periodic_bond_feats = [-1.0, 0]`). That turns a cut-open monomer into a closed loop mimicking an infinite repeating polymer chain!
- **3D conformer failure quirk:** Some polymer SMILES fail 3D embedding in RDKit (`AllChem.EmbedMolecule` returns non-zero or exceeds atom memory limits). ZIP Yang (`608390`) noted **~8% of training molecules** failed 3D conformer generation and had to be routed to an XGBoost fallback model; James Day (`1st`) similarly restricted Uni-Mol 2 inference to molecules with `≤ 110` total atoms (`onlyExplicit=False`) that embedded within `maxAttempts=50`.

### 3.3 Training Set Anatomy

Because raw CSV files were not downloaded, exact raw row counts and null percentages of `train.csv` itself are **not directly verifiable** from the local artifacts. However, the following quantitative facts are directly documented across pulled local writeups and notebooks:

- **Relative target scale (merged training counts reported by 4th place, Felipe Ferreira, Topic `608303`):** After combining official data with `smiles-extra-data`, `tc-smiles`, and `tg-of-polymer-dataset`:
  - `Tg`: **8,244** labeled rows
  - `FFV`: **7,030** labeled rows
  - `Density`: **1,247** labeled rows
  - `Tc`: **866** labeled rows
  - `Rg`: **614** labeled rows
  - *(Note: The raw host `train.csv` alone had far fewer `Tg` rows before external data—for context, `train.csv` is 675 KB total, whereas `dataset2.csv` of unlabeled SMILES alone is 453 KB!)*
- **Target missingness structure:** ImperfectKitto (`608226`) explicitly noted that in `train.csv`, **`FFV` had zero row overlap with `Tg`, `Tc`, `Rg`, and `Density`**, creating a block-sparse multi-task target matrix.
- **Duplicates & non-canonical notation:** Both canonicalization and exact duplicate conflicts occurred inside `train.csv` and across external datasets (e.g., Dmitry Uarov `608069` found **91 overlapping SMILES** between host data and `POINT2`, with `POINT2` systematically `>20°C` lower; James Day `1st` deduplicated on canonical SMILES and dropped near-duplicates with Tanimoto similarity `> 0.99` across folds).
- **Chemical outliers / dirty values:**
  - `data_dnst1.xlsx` (ChemProps external data) literally contained the string `'nylon'` in the numeric `Density` column (filtered out in `neurips-baseline-external-data.ipynb`).
  - `RadonPy` had suspiciously high `Tc` values (`> 0.402`), dropped by James Day.
  - 4th place (`4th-solution-refactor.ipynb` Cell 24) capped `Tc > 1` → `0.8` and set `Rg > 31` → `NaN`.
- **Train `Tg` summary statistics** (reported by `senkin13` Topic `607784` & Andrey Chankin Topic `608289`):
  - **Mean: `96.45°C`** · **Median: `74.04°C`**
  - Compare external `tgss` (`TgSS_enriched_cleaned.csv`, reported by `senkin13`): Mean `140.19°C` · Median `132.0°C`!

### 3.4 Test Set Anatomy, Split & Distribution Shift

- **Size & Public/Private split:** ~**1,500 polymers** total (`data-description.md`), split **~8% Public / ~92% Private** (reported consistently by Gaurav Kushwaha `608561`, ISAKA Tsuyoshi `607803`, and Andrey Chankin `608123`). That means the **Public LB contained only ~120 polymers**—and with sparse target labels per polymer, each individual property on the Public LB likely had only dozens of scored points!
- **Severe `Tg` distribution shift (train vs. public vs. private):**
  - Train `Tg`: mean **`96.45°C`**, median **`74.04°C`** (`607784`, `608289`).
  - Private `Tg` (read by Andrey Chankin `608289` from the host's post-close histogram plots): mean **`179°C`**, median **`169°C`**.
  - Notice that applying the Fahrenheit→Celsius inverse `(x − 32) / 1.8` to the private mean/median gives **`81.7°C` / `76.1°C`**—eerily close to the training set's `96.45°C` / `74.04°C`! (We analyze both hypotheses fairly in Section 4.2.)
  - Crucially, the shift was **stronger in Private than Public**: `Ezra` (`607814`) saw `Tg * 9/5 + 32` *hurt* Public LB (`0.071`) while catapulting Private LB to **`0.068`**; `Wu Kerui1006` (`734755`) saw `Tg * 9/5 + 45` leave Public nearly flat (`0.07265 → 0.07297`) while slashing Private from **`0.09612 → 0.07262`**.
- **Train/test SMILES overlap quirk:** Dmitry Uarov's baseline (`neurips-baseline-external-data.ipynb` Cell 8) explicitly warns: *"If you don't use a direct check for the presence of SMILES in the test data from external data, the LB result will be `0.47`"* *(quoted verbatim—likely a decimal typo for `0.047` or an early pre-swap test artifact, though note the code still overwrites test predictions with exact-match training labels)*. 4th place (`4th-solution-refactor.ipynb` Cell 40–41) retained this exact SMILES lookup loop from `train_default`.
- **Other shifts (`Rg` & `FFV`):** Community members also noted unexpected `Rg` histogram differences across Train/Public/Private in the host's post-close plots (`608182`, `609070`).

---

## 4. Evaluation Metric & Core Challenges

### 4.1 Mathematical Definition & Code Implementation (`wMAE`)

The competition evaluates **Weighted Mean Absolute Error (`wMAE`)** across the $K = 5$ polymer properties (`lower is better`):

$$\text{wMAE} = \frac{1}{|\mathcal{X}|} \sum_{X \in \mathcal{X}} \sum_{i \in \mathcal{I}(X)} w_i \cdot \left|\hat{y}_i(X) - y_i(X)\right|$$

with property weight:

$$w_i = \left(\frac{1}{r_i}\right) \cdot \left(\frac{K \cdot \sqrt{1/n_i}}{\sum_{j=1}^{K} \sqrt{1/n_j}}\right)$$

where:
- $n_i$ = number of labeled (non-missing) rows for property $i$ in the evaluated set.
- $r_i = \max(\mathcal{Y}_i) - \min(\mathcal{Y}_i)$ = value range of property $i$.
- $K = 5$ = total number of properties.

> **Important Subtlety Caught in the Official Metric Notebook!** [`evaluation.md`](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/pages/evaluation.md) states that $r_i$ is *"based on the test data"*. In reality, the official Kaggle metric code [`open-polymer-2025.ipynb`](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/reference_kernels/open-polymer-2025.ipynb) **hardcodes `MINMAX_DICT` from the training data** and computes `np.average(property_maes, weights=property_weights)` using `NULL_FOR_SUBMISSION = -9999` as the missing-label sentinel!

Exact hardcoded `MINMAX_DICT` ranges from `open-polymer-2025.ipynb`:

| Property | Min (`train`) | Max (`train`) | Range $r_i = \max - \min$ |
| :--- | ---: | ---: | ---: |
| `Tg` | `-148.0297376` | `472.25` | `620.2797376` |
| `FFV` | `0.2269924` | `0.77709707` | `0.55010467` |
| `Tc` | `0.0465` | `0.524` | `0.4775` |
| `Density` | `0.748691234` | `1.840998909` | `1.092307675` |
| `Rg` | `9.7283551` | `34.672905605` | `24.944550505` |

#### Plain-English Intuition & Tiny Worked Example

`wMAE` does two things in sequence:
1. **Unit-free normalization ($\div r_i$):** Being off by `62°C` on `Tg` (10% of `620°C`) counts the same as being off by `0.055` on `FFV` (10% of `0.55`) or `2.49 Å` on `Rg` (10% of `24.94 Å`).
2. **Sparsity boost ($\times \sqrt{1/n_i}$):** A rare target gets **higher** weight so models cannot ignore it in favor of abundant `FFV`. Notice the square root softens the boost: if `FFV` has **9× more labels** than `Tc`, `Tc` gets **3×** higher normalized weight ($\sqrt{9} = 3$), not 9×!

**Worked Example** *(illustrative counts simulating 9× denser `FFV`: $n_{\text{Tg}} = 100,\; n_{\text{FFV}} = 900,\; n_{\text{Tc}} = 100,\; n_{\text{Density}} = 100,\; n_{\text{Rg}} = 100$)*:

- Inverse-square-root values: `0.10, 0.0333, 0.10, 0.10, 0.10` → sum = `0.4333`.
- Normalized weights (sum to $K = 5$): `FFV` = **`0.3846`**, each other property = **`1.1538`** (exactly 3× `FFV`!).

| Property | $n_i$ | Normalized $w_i$ | Range $r_i$ | Illustrative Avg Error $\|e_i\|$ | Scaled Error $\|e_i\| / r_i$ | Contribution to Final `wMAE` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Tg` | 100 | `1.1538` | `620.28` | **`50.0 °C`** | `0.0806` | **`0.0186`** |
| `FFV` | 900 | `0.3846` | `0.5501` | `0.05` | `0.0909` | `0.0070` |
| `Tc` | 100 | `1.1538` | `0.4775` | `0.05 W/mK` | `0.1047` | **`0.0242`** |
| `Density` | 100 | `1.1538` | `1.0923` | `0.05 g/cm³` | `0.0458` | `0.0106` |
| `Rg` | 100 | `1.1538` | `24.945` | `1.0 Å` | `0.0401` | `0.0093` |
| **Total `wMAE`** | — | **Sum = 5.0** | — | — | — | **`0.0696`** |

**Look at what this teaches immediately:**
1. Being off by **`0.05` on `FFV`** only costs **`0.0070`** wMAE, whereas being off by **`0.05` on `Tc`** costs **`0.0242`** wMAE (**3.5× more punishing**)!
2. A single systematic **`+83°C` bias on `Tg`** (the gap between train mean `96°C` and private mean `179°C`) adds **`+0.0309`** wMAE **by itself**—completely obliterating differences between a strong GBDT, a tuned GNN, and a foundation model!

*(Note: Official metric sanity check from `open-polymer-2025.ipynb` docstring: constant error `0.3` on all 5 equal-$n$ properties produces `0.292156 ≈ 0.2922`.)*

**How External Data Shifts `wMAE` Weights in Local CV:** Hongyu Guo (`607607`, 3rd place) highlighted that adding external `Tg` (`TgSS`) drastically reshapes local CV weights (note his pasted `combined_w` dictionary verbatim):
- *Official data only:* `{'Tg': 0.0019, 'FFV': 0.6207, 'Tc': 0.6677, 'Density': 1.1215, 'Rg': 0.0491}`
- *With external `TgSS`:* `{'Tg': 0.0006, 'FFV': 0.7450, 'Tc': 0.8014, 'Density': 1.3461, 'Rg': 0.0589}`

When you inject thousands of external `Tg` labels, `Tg`'s share of your *local* CV drops by ~3×—meaning a local CV trained on merged data becomes **dangerously blind** to `Tg` errors on the test set! (This is why 1st place evaluated CV **exclusively on original host validation folds**.)

### 4.2 Mid-Competition Data Incidents, Rescores & the `Tg` Shift Saga

No analysis of this competition is honest without documenting its tumultuous data-quality timeline, pieced together from `host_and_key_discussions.json` (`584948`, `585178`, `607769`, `607784`, `607811`, `607921`, `608103`, `608182`, `608289`, `609070`) and `community_solutions_and_findings.json`:

| Phase / Date | Event | Evidence in Local Artifacts |
| :--- | :--- | :--- |
| **June 16–20, 2025** | Launch (`open-polymer-challenge`), followed by **external-data / leak discovery**: `Tg` table tied to `POINT2` / `PI1M` (derived from `PolyInfo`, whose Terms of Use forbid bulk collection) was deleted from GitHub mid-competition (`585178`, `608182`). | `dataset2.csv` in `train_supplement` withheld labels; `files.csv` shows **all 7 files regenerated on `2025-07-07`**. |
| **Early July 2025** | **Emergency test-set replacement** + **inconsistent test `SMILES` format** (quickly addressed by host) + **Issue #1: `Tg` in Kelvin instead of Celsius!** | Community detected `~+273.15` shift (`Ezra` `608984` noted `+300` beat `+273.15`!); took ~1 week for host confirmation (`608182`). |
| **Late July / Aug 2025** | **Issue #2: `FFV` anomaly** flagged publicly by `seowoohyeon`'s notebook [`i-found-tg-ffv-error.ipynb`](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/reference_kernels/i-found-tg-ffv-error.ipynb) (Aug 3, 2025). Silently resolved with no formal host announcement per `608182`. | `The Swimmer` (`584948`, Sept 11) also questioned why train `FFV` was mostly >0.30 vs. textbook 0.10–0.25. |
| **Sept 15–16, 2025** | **Private LB Shakeup & Issue #3 (`Tg` shift):** Models tuned on Celsius `Tg` jumped wildly from ~`0.058–0.065` Public to ~`0.085–0.097` Private. Multiplying `Tg` by `1.5×`, `2.3×`, or `1.8× + 32` (`C → F`) turned ~1,270th-place models into top-5 contenders (`607769`, `607784`, `607814`, `608182`). | `senkin13`'s plea to remove `Tg` (`607784`) got **+71 votes**; `Ezra`'s `C → F` post (`607814`) revealed **`0.068` Private** vs. `0.071` Public. |
| **Sept 17–23, 2025** | **Host Investigation & Community Backlash:** Hosts confirmed *no unit error* (`all Tg in Celsius`), attributing the shift to *(1) newly generated polymer structures* and *(2) different MD `Tg` extraction methods* (`608103`, `608289`). Promised a future full report + NeurIPS workshop (`609070`). | Historic downvote wave: `608103` (**−87 votes**, 70 comments), `608105` (**−65**), `608108` (**−51**), `608289` (**−49**), `609070` (**−36**). |

**Presenting Both Sides Fairly:**
- **The Hosts' Position (`608103`, `608289`):** None of the researchers use Fahrenheit. Applying `(x − 32)/1.8` to their private histogram produced a "more concentrated" distribution than train, which they argued ruled out a Fahrenheit bug. They attributed the shift to newly generated polymer structures plus modified `Tg` extraction methods handling higher simulation noise, noting 7 of the top 10 private finishers were in the top 21 on Public LB.
- **The Community's Counter-Argument (`608182`, `607814`, `608289` comments, `734755`):** Applying `1.8x + 32` (exact `°C → °F`) uniformly improved virtually every model family—from `ExtraTrees` to `GNN` to `AutoGluon`—turning `ExtraTrees` from ~1300th to `0.077` (`Ezra`, `608984`), `linadxng` from `0.097` (1270th) to `0.078` (2nd-equivalent), `Alhasan Abdellatif` from `0.090` to `0.067`, and `Wu Kerui1006` from `0.09612` to `0.07262` (with `1.8x + 45`). Critics argued that: *(a)* if the MD pipeline had genuinely been altered enough to shift `Tg` by `~80°C`, the training and test labels would no longer represent the same physical quantity (**concept drift**); and *(b)* the "more concentrated" shape in the host's `F → C` histogram could result from clipping/truncating high-end values before plotting (`608182`). Note that **even Ezra noted** `1.8x + 45` (`0.066`) beat `1.8x + 32` (`0.068`), meaning the empirical shift was *even slightly larger* than pure `C → F`—consistent with either a combination of factors or `F` conversion + shifted polymer sampling.

### 4.3 Core ML & Engineering Challenges (Beyond the `Tg` Controversy)

1. **Tiny, noisy Public LB (~8% ≈ ~120 polymers):** Caused massive sampling noise and scared several strong teams away from their best models (e.g., Gaurav Kushwaha `608561` achieved `0.065` Public / **`0.083` Private** with GNNs but swapped to a weaker model on the final day after reading forum warnings about Public LB overfitting!).
2. **External-data licensing ambiguity:** Competitors repeatedly asked whether `POINT2`, `PI1M`, `TgSS`, and other academic datasets satisfied the MIT winner license. Hosts answered only once (`588643`, cited by James Day in `608069`), reportedly allowing a dataset under `CC BY-NC-ND 4.0`—leaving risk-averse teams (e.g., `MT`, `608175`) at a huge data disadvantage.
3. **Random K-Fold leakage & chemical scaffold similarity:** Polymers often share near-identical backbones or repeat motifs. `Wu Kerui1006` (`734755`) quantified that **random 5-fold CV inflated scores by ~30%** compared to scaffold-grouped 5-fold CV (e.g., `Density` MAE `0.034` random vs. `0.051` scaffold-grouped).
4. **Extreme cross-dataset label shift:** External databases could *hurt* models if concatenated raw without overlap-based calibration (`Density -0.118`, `POINT2 Tg +20°C`, `TgSS *0.71 + 22`).
5. **Compute & memory constraints on 3D/Transformer models:** `Uni-Mol 2` OOMs on 24 GB GPUs for monomers with `> ~130` atoms and crashes on SMILES that fail RDKit 3D embedding (~8% of molecules). Offline Kaggle submission with no internet also required packaging wheels (`rdkit-2025.3.3`, `autogluon.tabular-1.4.0`, `mordred`, `torch-cluster`) as datasets.

---

## 5. How the 1st Place Solution Tackled It

### 5.1 High-Level Philosophy & Author Background

**James Day (`jsday96`)** competed **solo**—marking his **second solo Kaggle gold/1st-place win** (following the *UM MCTS* competition). Remarkably, he described himself as *"a complete chemistry/molecular dynamics novice"* who leaned heavily on systematic **Optuna automation**, **careful data cleaning**, **LLM-assisted feature brainstorming**, and **disciplined statistical probing** rather than deep chemistry intuition.

His solution architecture combines **4 distinct model families** across 5 property-specific tasks, followed by a calibrated `Tg` post-processing step:

```mermaid
flowchart TD
    subgraph DATA["Data & Simulation Foundation"]
        H["Official Train + Supplements"]
        E["6 Public External Datasets\n(LAMALAB, RadonPy, Seok,\nBorredon, ChemProps, PI1M)"]
        MD["1,116 Local MD Simulations\n(Psi4 / b97-3c → RadonPy → LAMMPS)"]
        CL["5-Strategy Dirty Label Cleaning\n(Isotonic rescale, MAE-ratio filter,\nOptuna sample weights, Tc<=0.402, dedup)"]
        H & E --> CL
    end

    subgraph P1["Pillar 1: 2-Stage BERTs (50× TTA Median)"]
        PI["50,000 PI1M Unlabeled Polymers\nTeacher Ensemble Pseudolabels"] --> RK["Stage 1: Pairwise Ranking Pretraining\n(RankUp-inspired, multi-task, margin-masked)"]
        RK --> MB["ModernBERT-base\n(w = 1.0 within BERT)"]
        RK --> CB["CodeBERT\n(w = 1.5 within BERT)"]
        RK --> PBE["polyBERT Embeddings\n(frozen Stage-1 backbone)"]
    end

    subgraph P2["Pillar 2: AutoGluon 1.4.0 ('best', 2h/target)"]
        FE["RDKit 2D/Graph + Morgan/AtomPair/MACCS\n+ 107 Backbone/Sidechain + 17 Gemini\n+ 41 XGBoost MD-Sim Features + polyBERT Emb."]
        MD --> XGB41["41 XGBoost Models"] --> FE
        PBE --> FE
        CL --> FE --> AG["AutoGluon TabularPredictor\n(5 targets, 1 active dir in kernel)"]
    end

    subgraph P3["Pillar 3: 3D Transformer"]
        CL --> UM["Uni-Mol 2 84M\n(4 targets: Tg, Tc, Density, Rg;\nNO FFV; <=110 atoms embeddable;\n2-seed avg: 0, 42)"]
    end

    MB & CB --> BL1["BERT Blend\n(0.40 ModernBERT + 0.60 CodeBERT)"]
    AG & BL1 --> BL2["Core Blend\n(1/3 Tabular + 2/3 BERT)"]
    BL2 & UM --> BL3["Final Raw Blend\n(Non-FFV & embeddable:\n0.75 Core + 0.25 Uni-Mol 2;\nelse 1.0 Core)"]
    BL3 --> PP["Tg Post-Processing\n(Writeup: +std×0.5644 constant;\nNotebook Cell 31: rank-decay 1.5→0.5\nwith same mean std×0.5644)"]
    PP --> SUB["submission.csv\nPublic: 0.054 | Private: 0.07536"]
```

### 5.2 Data Consolidation, Cleaning & External Datasets

James Day combined the official competition data with **7 external resources** (from [`1st_place_solution.md`](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/1st_place_solution.md)):

1. **1,116 local MD simulations** (`jsday96/md-simulation-results`) — run on hypothetical polymers from PI1M.
2. **PI1M** (`RUIMINMA1996/PI1M`) — specifically a **50,000-polymer pseudolabeled subset** (`jsday96/pi1m-pseudolabels`).
3. **LAMALAB curated `Tg`** (`zenodo.org/records/15210035`).
4. **RadonPy sample data** (`PI1070.csv` & `data.csv` from `github.com/RadonPy/RadonPy`).
5. **Seok et al.** `Tg` dataset (Springer Nature Figshare `24219958`).
6. **Borredon et al.** `Tg` dataset (ScienceDirect `S2590159123000377`).
7. **Duke ChemProps** `Density` dataset (`github.com/Duke-MatSci/ChemProps`).

#### Five-Strategy Dirty-Label Cleaning Pipeline

1. **Isotonic-regression label rescaling:** Train a strong host-only ensemble whose CV predictions correlate linearly with ground truth → fit an **isotonic regression** model mapping each external dataset's raw labels to the host-ensemble scale → train downstream models on an **Optuna-tuned weighted average** of raw and rescaled labels.
2. **Error-based outlier filtering:** Compute `|label − host_ensemble_pred| / host_CV_MAE` for every external sample and drop rows exceeding an Optuna-tuned ratio threshold. Putting all 5 targets on a unitless MAE-ratio scale unified the Optuna search space.
3. **Per-dataset sample weighting:** Let Optuna learn a scalar sample weight per `(external_dataset, target)` so lower-quality sources contribute gently without drowning host data.
4. **Semi-manual rule (`RadonPy Tc > 0.402`):** Scatter plots revealed suspiciously high `Tc` outliers in RadonPy's `data.csv`; dropping `Tc > 0.402` was repeatedly selected by Optuna.
5. **Model stacking for self-generated MD data:** Rather than cleaning his 1,116 potentially noisy simulations directly, he trained **41 XGBoost models** to predict simulation outputs/descriptors and fed those 41 predictions as **supplemental tabular features** into AutoGluon (~`0.0005` wMAE CV gain).

#### Deduplication & Leakage Prevention

- **Within-train deduplication:** Canonicalize all SMILES. When two rows share identical canonical SMILES, **drop the one with the lower Optuna sample weight** (preferring higher-quality datasets when labels conflict).
- **Train-vs-val leakage filter:** For each fold, compute pairwise **Tanimoto similarity** between train and validation monomers and **drop any train example with similarity `> 0.99`** to any validation monomer. (In hindsight, he noted exact canonical deduplication would have sufficed; the strict `0.99` filter originated from paranoia after catching an earlier CV bug.)

### 5.3 Validation Strategy

- **5-fold cross-validation where validation folds contain ONLY original host data:** Each fold trains on **100% of selected external data + 80% of host data**, and evaluates **strictly on the held-out 20% of host data**.
- **Why this was smart:** As discussed in Section 4.1, evaluating on merged external+host data distorts `wMAE` weights and rewards models that memorize noisy external labels. Testing solely on host data kept Optuna external-data comparisons apples-to-apples—yet of course no local CV could detect the unseen **private-test `Tg` distribution shift**.

### 5.4 Feature Engineering & Local MD Simulation Pipeline

Inspecting [`polymers-tabular-bert-unimol.ipynb`](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/1st_place_kernel/polymers-tabular-bert-unimol.ipynb) (Cells 9–11) reveals **10 distinct feature groups**, controlled per-target by Optuna (`morgan_fingerprint_dim`, `atom_pair_fingerprint_dim`, `torsion_dim`, `use_maccs_keys`, `use_graph_features`, `backbone_sidechain_detail_level`, `use_extra_backbone_sidechain_features`, `predicted_features_detail_level`, `gemini_features_detail_level`, `polybert_embedding_dim_count`):

1. **RDKit 2D molecular descriptors** (`Descriptors._descList`).
2. **Morgan fingerprints** (radius 2, Optuna-tuned bit size).
3. **Atom Pair fingerprints** (Optuna-tuned bit size).
4. **Topological Torsion fingerprints** — ***Code Bug Caught!*** In `get_feature_vector()` (Cell 11, also confirmed by commenter `EasonDD`), the `# GET TORSION FINGERPRINT.` block mistakenly instantiates **`rdFingerprintGenerator.GetAtomPairGenerator(fpSize=torsion_dim)`** instead of `GetTopologicalTorsionGenerator`! Thus the `tt_*` columns are actually a second Atom Pair fingerprint at a different hash dimension.
5. **MACCS keys** (167 structural key bits).
6. **NetworkX 2D graph descriptors** (3 features: `graph_diameter`, `avg_shortest_path`, `num_cycles` from `cycle_basis`).
7. **Extended Backbone vs. Sidechain features** (adapted from `mtinti/backbone-sidechain-features` + 107 LLM-brainstormed features): Strips the two `*` atoms, runs `nx.shortest_path` between their neighbors to isolate the **backbone**, collects connected components hanging off it as **sidechains**, and computes `rdMolDescriptors.Properties` + custom ratios (`grafting_density`, `relative_rigidity`, `sidechain_rotatable_density`, `backbone_aromatic_fraction`, `longest_sidechain_length`, `vdw_surface`, `polarizability`, plus 5 extra mass/heavy-atom/TPSA ratios).
8. **17 Gemini-suggested inexpensive features** (`compute_inexpensive_features`): element fractions (`C`, `N`, `O`, halogens `F/Cl/Br/I`), aromatic/double/triple bond fractions, Wiener index, ring atom fraction, Gasteiger partial charge stats (mean/std/max+/max−), and 3 SMARTS counts (ester/carbonate, sulfone/sulfonamide, non-aromatic ether).
9. **41 XGBoost MD-simulation features** (`_get_predicted_features_dataframe`): trained on 1,116 local RadonPy/LAMMPS runs. Top-5 by importance: `xgb_ffv`, `xgb_density_g_cm3`, `xgb_homopoly_NPR1`, `xgb_homopoly_NPR2`, `xgb_homopoly_Eccentricity` (also includes `Asphericity`, `SpherocityIndex`, `diffusivity_A2_per_ps`, `p10_persistence_length`, `voxel_count_occupied`, `occupied_volume_A3`, `box_volume_A3`). *Quirk:* Optuna behaved all-or-nothing—keeping all 41 for 3/5 targets and dropping all 41 for `Density` and `Rg`.
10. **RankUp-pretrained `polyBERT` embeddings** (`20250912_233656_poly_6epochs_2thresh_v2.1_rankup`), sliced to the top-N pre-ranked embedding dimensions (bolted on late in the competition).

Inf/extreme values exceeding `float32.max` were coerced to `NaN` (handled natively by AutoGluon/GBDTs).

#### Local MD Data Generation Pipeline (1,116 PI1M Polymers)
- **Crash-aware config routing:** Trained a LightGBM classifier (using RDKit descriptors + backbone/sidechain + ETKDGv3/MMFF error/energy stats) to separate "easy" polymers (fast unstable **Psi4 Hartree-Fock**, ~1 hr/polymer, ~50% crash rate) from "hard" polymers (slow stable **`b97-3c`**, ~5 hrs/polymer).
- **RadonPy + GPU LAMMPS:** Polymerized to **~600 atoms/chain** → charge assignment → amorphous cell of **10 chains** at starting density **0.15** → equilibrium MD via GPU-compiled **LAMMPS** (building on `hengck23`'s starter, Topic `591661`) → **MDAnalysis + RDKit** 3D descriptor extraction.

### 5.5 Model Architectures, Training Stages & Ensembling

#### Pillar 1: 2-Stage BERTs (`ModernBERT-base` & `CodeBERT`)

- **Stage 1 — Multi-Task Pairwise-Ranking Pretraining (RankUp-Inspired):**
  - Teacher ensemble (BERT + Uni-Mol + AutoGluon + D-MPNN) pseudolabeled **50,000 unlabeled PI1M polymers**.
  - Pretrained BERT backbones on a **multi-task pairwise classification objective**: given two polymers `(A, B)`, predict whether property $i$ is higher for $A$ than $B$ across all 5 properties simultaneously!
  - **Noise-immunity trick:** Loss is **masked/ignored for pairs with similar property values** (eliminating noisy inversions caused by imperfect teacher predictions).
  - **Impact:** Improved **all 5 tested foundation models** by **~0.004 LB / ~0.01 CV**—and fine-tuned students actually *beat* the original teacher ensemble!
- **Stage 2 — Property-Specific Fine-Tuning:**
  - Architecture (`BertRegressor` in notebook Cell 17): `AutoModel` backbone (`hidden_size = 768`) → `ContextPooler` (CLS token `hidden_states[:, 0]` → `Dropout(0.144)` → `Linear(768, 768)` → `GELU`) → `Linear(768, 1)`.
  - Optimizer & schedule: `AdamW`, **no frozen layers**, `OneCycleLR` with linear annealing, AMP mixed precision, gradient norm clip `1.0`, Optuna-tuned LR/batch/epochs.
  - **Dual `max_lr` trick:** Regression head LR set **10× higher** than backbone LR (helpful on small datasets).
  - **Training-time SMILES augmentation:** **10×** randomized non-canonical isomeric SMILES (`canonical=False, doRandom=True, isomericSmiles=True`). Kekulized SMILES, stereochemistry removal, and explicit Hs/bonds all *hurt*.
  - **Test-time augmentation (TTA):** Generate up to **50 unique randomized SMILES** per test polymer (`max_length = 512`), inverse-transform each prediction via `scaler_{target}.pkl`, and take the **median** (alone worth **~0.01 LB** in an early experiment!).

**Foundation Model Selection Ablation (No Pseudolabel Pretraining, exact CV `wMAE` from `1st_place_solution.md`):**

| Foundation Model | Domain Pretraining | Best Raw CV `wMAE` ↓ | Outcome |
| :--- | :--- | :---: | :--- |
| **`ModernBERT-base`** | General text + heavy code | **`0.0584`** | **Winner / Kept** (Public `0.059`, Private `0.089` after Stage 1) |
| **`CodeBERT`** | Programming code + NL | *~tied best (slightly better CV/Pub, slightly worse Priv)* | **Winner / Kept** (Public `0.058`, Private `0.090` after Stage 1) |
| `ModernBERT-large` | General text + heavy code (bigger) | `0.0587` | Worse than `-base` ("bigger ≠ better") |
| `polyBERT` | Polymer SMILES | `0.592` *(reported verbatim; likely typo for `0.0592`)* | Used only as frozen Stage-1 tabular embeddings |
| `ChemBERTa` | Chemistry SMILES | `0.0634` | Dropped (weakest reported exact score) |
| `DeBERTa-v3-large` | Natural language (bigger) | *"roughly as bad as ChemBERTa"* (unrecorded) | Dropped |

> **Why did Code models dominate Chemistry models?** James Day hypothesized that SMILES syntax (nested parentheses for branches, ring-closure digits, structural grammar) resembles **programming code syntax** far more than English prose—and `ModernBERT`/`CodeBERT` possess stronger general syntactic reasoning than small chemistry-pretrained models.

#### Pillar 2: Tabular (`AutoGluon 1.4.0`)
- **`best` quality preset, 2-hour limit per property** (used `good` quality with 5-min limit during Optuna feature tuning).
- **Beat a manually Optuna-tuned `XGBoost + LightGBM + TabM` ensemble by ~2% wMAE using ~20× less compute**—so overwhelmingly better that blending with the manual ensemble didn't help.
- Note: AutoGluon 1.4.0's new **`extreme`** preset showed *no gain* (likely choked on high feature counts with internal errors).

#### Pillar 3: 3D Molecular Transformer (`Uni-Mol 2 84M`)
- Used `unimol_tools.MolTrain` / `MolPredict` out of the box with Optuna-tuned LR, epochs, and batch size—zero feature engineering.
- **Included for only 4 of 5 targets** (`Tg`, `Tc`, `Density`, `Rg`)—even after upgrading to an **RTX 5090**, `FFV` failed to beat tabular/BERT models (and had the largest monomers triggering 24 GB VRAM OOMs above ~130 atoms).
- Inference notebook (`Cell 22 & 25`) gates molecules via `can_embed()` (`GetNumAtoms(onlyExplicit=False) <= 110` and `AllChem.EmbedMolecule(..., maxAttempts=50) == 0`) and averages **2 seeds (`0` and `42`)**.

#### Final Ensemble Weights (Verified from [`polymers-tabular-bert-unimol.ipynb`](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/1st_place_kernel/polymers-tabular-bert-unimol.ipynb))

| Model Family | Effective Weight: Non-`FFV` & 3D-Embeddable | Effective Weight: `FFV` or Non-Embeddable | Raw Public LB | Raw Private LB |
| :--- | :---: | :---: | :---: | :---: |
| **`CodeBERT`** (2-stage, 50× TTA) | **30.0%** (`0.75 × 2/3 × 1.5/2.5`) | **40.0%** (`2/3 × 1.5/2.5`) | `0.058` | `0.090` |
| **`ModernBERT-base`** (2-stage, 50× TTA) | **20.0%** (`0.75 × 2/3 × 1.0/2.5`) | **26.7%** (`2/3 × 1.0/2.5`) | `0.059` | `0.089` |
| **`AutoGluon 1.4.0`** (`best` preset) | **25.0%** (`0.75 × 1/3`) | **33.3%** (`1/3`) | `0.062` | `0.091` |
| **`Uni-Mol 2 84M`** (2-seed avg) | **25.0%** (`0.25`) | **0.0%** (fallback) | `0.062` | `0.091` |
| **Ensemble (NO `Tg` post-processing)** | **100%** | **100%** | **`0.058`** | **`0.089`** |
| **Ensemble (WITH `Tg` post-processing)** | **100%** | **100%** | **`0.054`** | **`0.07536`** |

#### `Tg` Post-Processing — Writeup vs. Published Code Discrepancy!

- **In the Writeup (`1st_place_solution.md`):** James Day probed `±0.1 × std(Tg)` across all 5 targets, noticed a statistically significant anomaly *only* in `Tg` (rough `p < 0.01`), fit a V-shaped piecewise-linear curve to Public LB scores for bias coefficients `≤ 0.5` and `1.0`, and found an optimal constant coefficient of **`0.5644`**:
  ```python
  submission_df["Tg"] += (submission_df["Tg"].std() * 0.5644)
  ```
  He explicitly wrote that stepwise/slope-based variants did not quickly beat the constant bias, so he selected **one shifted + one raw** submission as his two finals.
- **In the Published Notebook ([`polymers-tabular-bert-unimol.ipynb`](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/1st_place_kernel/polymers-tabular-bert-unimol.ipynb), Cell 31):** Notice the constant line is **commented out**, and the *active* code applies a **rank-based linearly decaying offset** (`scale_factor = 1.5 → 0.5` from smallest to largest predicted `Tg`, rescaled so the mean offset still equals `std * 0.5644`):
  ```python
  baseline_increment_per_row = submission_df["Tg"].std() * 0.5644
  tg_rank = submission_df["Tg"].rank(method="average", ascending=True)
  normalized_rank = (tg_rank - 1) / (row_count - 1)      # 0 (lowest) → 1 (highest)
  scale_factor_per_row = 1.5 - normalized_rank           # 1.5 → 0.5 linearly
  offset_per_row = baseline_increment_per_row * scale_factor_per_row
  offset_per_row *= (row_count * baseline_increment_per_row) / offset_per_row.sum()
  submission_df["Tg"] += offset_per_row
  ```
  *(Good reminder: when replicating winning Kaggle solutions, always diff the published inference notebook against the prose writeup!)*

### 5.6 Compute, Runtime & Code Caveats

- **Training hardware:** Upgraded mid-competition to an **RTX 5090** (needed to lift Uni-Mol 2 memory limits); local CPU/GPU time also ran **1,116 MD simulations** (~1–5 hrs/polymer).
- **Inference environment (`kernel-metadata.json`):** `NvidiaTeslaT4`, offline internet disabled, `numpy == 2.2.6` enforced via kernel restart, `autogluon.tabular-1.4.0`, `rdkit-2025.3.3`.
- **Published notebook caveats:**
  1. Only **1** `MODEL_DIRECTORIES` entry is active (`TabularPredictor_20250914_094813`), with 2 earlier runs commented out.
  2. Both BERT models run with **`fold_count = 1`** (single split weights, not 5-fold!).
  3. `get_feature_vector()` calls **`GetAtomPairGenerator`** inside the `# GET TORSION FINGERPRINT.` block (`EasonDD` confirmed the same typo exists in `tabular/train.py` and `relabeling.py` of the GitHub repo).
  4. `polyBERT` raw CV is written as `0.592` in the writeup—clearly a missing zero for **`0.0592`** given the neighboring values (`0.0584`, `0.0587`, `0.0634`).

---

## 6. Other Top Solutions, What Did Not Work & Comparative Perspective

### 6.1 Top Leaderboard & Community Solutions Comparison

*(Ranks 1–20 scores from [`leaderboard.csv`](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/leaderboard.csv); solution details from `community_solutions_and_findings.json` and `reference_kernels/`.)*

| Rank | Team / Author | Private LB | Public LB | Model Family | Key Features / External Data | Validation Strategy | `Tg` Shift / Post-Processing |
| :---: | :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| **1st** | **James Day (`jsday96`)** | **0.07536** | `0.054` (raw `0.058`) | `CodeBERT` + `ModernBERT-base` + `AutoGluon 1.4.0` + `Uni-Mol 2 84M` | 50k PI1M RankUp pretraining; 1,116 local MD sims; 6 external datasets; isotonic cleaning; backbone/sidechain + Gemini | 5-fold CV (host-only val) + Tanimoto `> 0.99` filter | **`+std × 0.5644`** (notebook: rank-decay `1.5→0.5`) |
| **2nd** | **Ezra** | **0.07722** | — *(C→F: `0.071`)* | Ensemble of public notebooks (`submission1/2/3`, incl. transformer + tabular/BERT) | `smiles-extra-data`, `tc-smiles`, `external-polymer-data`, `modred-dataset`, `defdet` BERTs (black-box) | Public LB driven | **`Tg += 40.00`** *(tested `1.8x+32` = **0.068** Priv, `1.8x+45` = **0.066** Priv!)* |
| **3rd** | **Ghy HUST CS (`hongyu Guo`)** | **0.07820** | — | Writeup: 6-layer `GATv2Conv` (8 heads, 384d) + Top-50 F-reg Morgan FP + MLP heads; Kernel: 1,586-col `LGBM+XGB` + `GATv2` periodic-graph (`*↔*`) + BERT PCA | Polymer chain extension (`A → A-A-A`), custom `wMAE` PyTorch loss, Stage-1 ES + Stage-2 full refit | 5-fold CV (80/20) + simple avg | Post-hoc per-target **`LinearRegression`** calibration (`0.080 → 0.078`, 5.47% gain) |
| **4th** | **Felipe Ferreira** | **0.07934** | — | Single-family **LightGBM** (`quantile` objective) | Radical `*` positional features, 3D RDKit, ring descriptors, functional-group substitution aug (`F/Cl/CN/CF₃` vs `CH₃/OCH₃/O`), exact train→test lookup | 5-fold `KFold` | **`quantile α = 0.85`** on `Tg` & `Rg` (baked-in upward bias!), `0.5` on rest |
| **5th** | Suleyman Bilgin | **0.07996** | — | *(No writeup pulled)* | — | — | — |
| **8th** | **Dmitry Uarov** | **0.08271** | — | **TabM** only (per-target `k=32/64`, `2–3` blocks, `128–512` dim) | **Mordred** + Morgan-512 (`Tg/FFV/Rg`) + MACCS (`Tc/Density`); `POINT2` external data (`+20°C`), `ChemProps` (`-0.118`) | 5-fold **Butina cluster** GroupKFold + Tanimoto `> 0.9` filter | **None** *(only pre-training external-data alignment!)* |
| **10th** | **Giorgos F** | **0.08340** | — | Per-target Optuna-tuned **LightGBM** *(CatBoost blend missed cutoff by 30 min → ~6th!)* | `5,400` RDKit/FP/custom features → **statistical gating** (k-of-corr + top-10% MI) + Pearson `> 0.80` pruning + physics bundles (`Packing_Mobility`, `Scale_Stability`) | 5-fold CV with **in-fold** feature selection | **None** *(linear overlap calibration for external data)* |
| **~12th** | **Quang Dũng (`_dungquang_`)** | `0.08373` | `0.069` | **GINEConv** (40 node / 23 edge + 1 global node, Huber loss) → **XGB/LGB/Cat embeddings** + RF meta-model | 220 desc + 162 SVD FP + 107 LeakyReLU GNN emb + 10 graph + 5 GNN pred (~500 cols); GNN emb took **82–94% of CatBoost importance!** | 5-fold CV | None |
| **20th** | **ISAKA Tsuyoshi** | **0.08586** | `0.065` *(407th)* | Weighted blend: `XGB` + `LGBM` + `CatBoost` + `HistGB` + `ExtraTrees` + `KNN` | 1,072 POINT2-inspired cols (`AUTOCORR2D`, FPs, graph) | 5-fold binned **StratifiedKFold** (`CV 0.0436`) | Mean-matching `Tg`; mean+std matching `FFV` |
| **24th** | **tennogh** | `0.086` | `0.066` | 2-stage **AutoGluon** (`~77% TabM`) + `XGB` | ~1,500 features (RDKit, Mordred, FP, ChemBERTa emb) → top 500; Stage-2 pseudo-labels | — | None *(raw external data beat rescaled!)* |
| **27th** | **Andrey Chankin** | *(11th Pub)* | — | Blend: `XGB` + **`TabPFN`** + `GREA` + `GNN` + `MLP` | **SKFP** library (`~27,000` features → `50–90`/target, `300–600` for `FFV`), `RadonPy`, `POINT2` | 5-fold CV | None |
| **46th** | **ZIP Yang** | *(38th Pub)* | `0.063` | **Uni-Mol v2** (`164M` Density_Rg, `84M` Tc/Tg) + **v1** (`FFV`) + `XGB` fallback for ~8% unembeddable | 5 external Kaggle datasets | 5-fold CV | None *(reported post-close C→F boost)* |
| *Late* | **Wu Kerui1006** (`734755`) | `0.09612` *(→ `0.07262`)* | `0.07265` | `HGBR + LGBM + XGB` + `dataset2` PL + `polyBERT` (`Tg/Tc`) | Preregistered 6-round ablation | **Scaffold-grouped 5-fold CV** | Post-hoc `Tg * 9/5 + 45` (**−0.0235 wMAE**) |

### 6.2 Negative Experiments & What Did NOT Work

Aggregating failed hypotheses from winners and top-30 writeups reveals clear, recurring patterns:

| Failed Idea | Who Reported It | Why It Failed / What Happened |
| :--- | :--- | :--- |
| **D-MPNN GNNs** | 1st (`jsday96`), Bill Fan (`607991`) | Underperformed transformers, AutoGluon, and `Uni-Mol 2` (and `GATv2` / `GINEConv` + Tabular). |
| **GMM-based data augmentation** | 1st (`jsday96`) | No improvement over real + external + SMILES augmentation. |
| **Chemistry-specific BERTs (`ChemBERTa`, `polyBERT`) & large NLP models (`DeBERTa-v3-large`, `ModernBERT-large`)** | 1st (`jsday96`), Andrey Chankin (`608123`), `Wu Kerui1006` (`734755`) | Smaller code-rich models (`ModernBERT-base` `0.0584`, `CodeBERT`) beat `ChemBERTa` (`0.0634`), `ModernBERT-large` (`0.0587`), and `DeBERTa-v3-large`. `ChemBERTa` ranked worst in `608123`. |
| **`AutoGluon 1.4.0` `extreme` quality preset** | 1st (`jsday96`), `tennogh` (`608114`) | Errors on >500 features & Kaggle memory limits; `best` preset beat it cleanly. |
| **`Uni-Mol 2` on `FFV`** | 1st (`jsday96`), ZIP Yang (`608390` switched to v1) | Larger monomers in `FFV` caused OOMs (>110–130 atoms on 24 GB) and failed to beat tabular/BERT even on an RTX 5090. |
| **Kekulized SMILES, dropping stereochemistry, explicit H/bonds** | 1st (`jsday96`) | Hurt BERT accuracy compared to randomized canonical=False isomeric SMILES. |
| **RDKit descriptors fed into `GATv2`** | 3rd (`hongyu Guo`) | Hurt `GATv2` badly (conflicting high-level signals), whereas simple binary Morgan FP bits *helped* `GATv2` (and RDKit helped simpler `NNConv`). |
| **Randomized SMILES augmentation on GNNs / frozen `PolyBERT`** | 3rd (`hongyu Guo`), Alhasan (`608519`) | Graphs are already permutation-invariant; chain extension (`A → A-A-A`) beat isomer generation for GNNs. |
| **Multiple global nodes / descriptor injection / contrastive subgraph pretraining in GNN** | Quang Dũng (`607796`) | Overfit; a single global node with `LeakyReLU` embeddings was optimal. |
| **`GradNorm`, weighted loss, oversampling rare targets, `wMAE` loss in multi-task BERT** | ImperfectKitto (`608226`) | Slower convergence and earlier plateauing than simple NaN-masked unweighted MSE loss. |
| **Sparse Multi-Task NN / `MultiTaskLasso`** | Giorgos F (`608415`) | Failed due to extreme block-sparsity of complete 5-target rows. |
| **Cross-target transfer (`FFV` preds as features for `Rg`)** | Giorgos F (`608415`), ImperfectKitto (`608226`) | No measurable CV gain despite accurate `FFV` (`MAE ~0.0045`). |
| **External-data rescaling/filtering (mixed result!)** | `tennogh` (`608114`), Andrey Chankin (`608123`) | Both saw raw external data occasionally beat rescaled/MAE-filtered versions on LB—likely because external `Tg` datasets (`TgSS` mean `140°C`) happened to be **closer to the shifted test set (`179°C`)** than `train.csv` (`96°C`)! |
| **Clustered CV instability** | Giorgos F (`608415`) | Overly granular Tanimoto clusters caused high-variance fold scores (contrast Dmitry Uarov `608069`, who succeeded using `distThresh = 0.7` Butina clusters). |
| **Swapping out strong CV/LB model on deadline day** | Gaurav Kushwaha (`608561`) | Let forum fear of 8% Public LB talk him out of submitting a `0.065` Pub / `0.083` Priv GNN ensemble. |

### 6.3 Key Community Findings & Non-ML Baselines

- **AutoGluon SMILES-as-Text Trick (`MT`, Topic `608175`):** Telling AutoGluon via `FeatureMetadata` to treat `SMILES` strings as **`text`** rather than generic categoricals lets its NLP pipeline extract n-gram/character features directly from SMILES/PSMILES/SELFIES—producing substantial CV gains (an AutoGluon zoo + shift adjustment hit **`0.068` Private LB**!).
- **TabM Dominance & TabPFN Surprise:** Across multiple writeups (`8th` Dmitry Uarov, `24th` tennogh, `27th` Andrey Chankin, ImperfectKitto `608226`, `pb-0-091-lb-0-069-tabpfnregressor.ipynb`), **`TabM`** (powering AutoGluon's top weights—e.g., **77% TabM** in tennogh's `Tg` predictor!) and **`TabPFN`** consistently crushed classic GBDTs (`LGBM`/`XGB`/`CatBoost`) on this small-to-medium tabular molecular regime.
- **Chemistry First-Principles Baseline (`Austin Nicholas`, Topic `607919`):** A chemist with no CS background built 15 intuitive features (`MassPerAtom`, `HydrogenAcceptorsWithF`, `BackboneLength`, `MaxSideChainMW`, `RotatableBonds`, `AromaticRingCount`) and found **simple Random Forest / Linear Regression outperformed complex neural nets** on pure host data—demonstrating why fluorine (19× heavier than hydrogen) dominates `Density` and hydrogen bonding tightens packing (`FFV` ↓, `Density` ↑).
- **Post-Competition `RemoveHs` Finding (`3rd` place, `607991`):** Stripping explicit hydrogens before graph conversion (`Chem.RemoveHs`) boosted a single GNN model to ~`0.083` Public LB, suggesting heavy-atom-only backbones generalize better.
- **Independent Replication of the `Tg` Shift (`Wu Kerui1006`, `734755`):** Using strict preregistration and scaffold-grouped 5-fold CV, six careful rounds of modeling (RDKit + supplements + Morgan/MACCS + `dataset2` PL + `polyBERT`) moved Private LB by **`0.0059`** (`0.10199 → 0.09612`). Adding one post-hoc line (`Tg = Tg * 9/5 + 45`) moved Private LB by **`0.0235`** (`0.09612 → 0.07262`)—**4× the entire modeling effort**.

---

## 7. Key Takeaways & Local Source Artifacts

### 7.1 Transferable Takeaways for Future Competitions

1. **Always run a distribution-alignment & unit sanity check ("audit the referee").** In scientific/physical regression tasks (especially MAE/RMSE metrics), test target mean/median shifts via minimal `±0.1σ` sensitivity probes, and verify units (`K` vs. `°C` vs. `°F`, `m` vs. `cm`, `log` vs. linear) before spending weeks tuning hyperparameters.
2. **When external data comes from heterogeneous simulators/labs, harmonize *before* training—and validate *strictly* on target-domain rows.** Isotonic rescaling, overlap-based linear shifts (`Density -0.118`, `Tg +20°C`), and Optuna sample weights protect models from label drift while preserving host-domain CV comparability.
3. **For scarce regression targets with unlabeled corpora, try RankUp-style pairwise-ranking pretraining.** Converting noisy ensemble pseudolabels into margin-masked pairwise comparisons (`A > B`?) unlocks massive gains (`~0.004 LB / ~0.01 CV`) without amplifying regression bias.
4. **Don't assume domain-pretrained transformers beat code-pretrained models.** Structured scientific strings (SMILES, SELFIES, biological grammars, formulas) often respond better to **code-heavy general backbones** (`CodeBERT`, `ModernBERT-base`) with heavy randomized serialization augmentation (`10×` train / `50×` median TTA) than to smaller chemistry-only BERTs.
5. **Invest early in `AutoGluon` / `TabM` / `TabPFN` baselines.** On 1k–10k row tabular/molecular datasets, `TabM` and `TabPFN` regularly beat hand-tuned GBDTs—and treating domain strings as `text` metadata in AutoGluon is a nearly free win.
6. **Prevent chemical/entity leakage with scaffold or Butina-cluster CV.** Random K-Fold can inflate scores by ~30% on molecular benchmarks.
7. **Always inspect the actual inference code alongside prose writeups.** Even gold-winning writeups contain small drifts from the final notebook (`Constant +0.5644·std` vs. `Rank-decay 1.5→0.5`; `GetAtomPairGenerator` in the torsion block; `fold_count=1` in published BERT inference).

### 7.2 Complete Index of Referenced Local Artifacts

**Competition Metadata & Official Pages**
- [README.md](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/README.md)
- [competition_metadata.csv](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/competition_metadata.csv)
- [files.csv](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/files.csv)
- [leaderboard.csv](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/leaderboard.csv)
- [discussion_topics.csv](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/discussion_topics.csv)
- [top_kernels.csv](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/top_kernels.csv)
- [pages/abstract.md](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/pages/abstract.md)
- [pages/description.md](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/pages/description.md)
- [pages/data-description.md](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/pages/data-description.md)
- [pages/evaluation.md](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/pages/evaluation.md)
- [pages/timeline.md](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/pages/timeline.md)
- [pages/prizes.md](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/pages/prizes.md)
- [pages/code-requirements.md](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/pages/code-requirements.md)
- [pages/rules.md](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/pages/rules.md)

**Discussions & Winning Writeups**
- [1st_place_solution.md](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/1st_place_solution.md)
- [host_and_key_discussions.json](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/host_and_key_discussions.json)
- [community_solutions_and_findings.json](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/community_solutions_and_findings.json)

**1st Place & Reference Kernels (Statically Inspected)**
- [polymers-tabular-bert-unimol.ipynb](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/1st_place_kernel/polymers-tabular-bert-unimol.ipynb) & [kernel-metadata.json](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/1st_place_kernel/kernel-metadata.json)
- [open-polymer-2025.ipynb](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/reference_kernels/open-polymer-2025.ipynb) *(official `wMAE` metric)*
- [neurips-2025-open-polymer-challenge-tutorial.ipynb](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/reference_kernels/neurips-2025-open-polymer-challenge-tutorial.ipynb)
- [neurips-eda-that-you-need.ipynb](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/reference_kernels/neurips-eda-that-you-need.ipynb)
- [i-found-tg-ffv-error.ipynb](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/reference_kernels/i-found-tg-ffv-error.ipynb)
- [neurips-baseline-external-data.ipynb](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/reference_kernels/neurips-baseline-external-data.ipynb) *(8th place baseline)* & [8th-metadata.json](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/reference_kernels/8th-metadata.json)
- [open-polymer-prediction-2025-2nd-place.ipynb](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/reference_kernels/open-polymer-prediction-2025-2nd-place.ipynb) & [2nd-metadata.json](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/reference_kernels/2nd-metadata.json)
- [lgbm-xgb-feature-with-bert.ipynb](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/reference_kernels/lgbm-xgb-feature-with-bert.ipynb) *(3rd place kernel)* & [3rd-metadata.json](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/reference_kernels/3rd-metadata.json)
- [4th-solution-refactor.ipynb](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/reference_kernels/4th-solution-refactor.ipynb) & [4th-metadata.json](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/reference_kernels/4th-metadata.json)
- [neurips-feature-engineering-lightgbm.ipynb](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/reference_kernels/neurips-feature-engineering-lightgbm.ipynb) *(10th place)* & [10th-metadata.json](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/reference_kernels/10th-metadata.json)
- [pb-0-088-lb-0-067-2gpu-chemberta-train.ipynb](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/reference_kernels/pb-0-088-lb-0-067-2gpu-chemberta-train.ipynb)
- [pb-0-091-lb-0-069-tabpfnregressor.ipynb](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/reference_kernels/pb-0-091-lb-0-069-tabpfnregressor.ipynb)
- [neurips-autogluon-predict2.ipynb](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/reference_kernels/neurips-autogluon-predict2.ipynb)
- [smiles-rdkit-lgbm-ftw.ipynb](file:///home/somesh/git_repos/protien_analysis/neurips_open_polymer_prediction_2025/competition_details/reference_kernels/smiles-rdkit-lgbm-ftw.ipynb)
