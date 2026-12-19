# CAFA 5 Protein Function Prediction — Competition & 1st Place Solution Report

> **Evidence Scope:** This report is synthesized strictly from the local artifacts pulled into [`cafa_5_protein_function_prediction/competition_details/`](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/README.md) (competition documentation pages, metadata CSVs, leaderboard, discussion writeups, 1st-place kernel, and pulled reference notebooks inspected statically without execution). Because raw competition data files were **not** downloaded (metadata-only inventory), dataset row counts and distributional statistics are explicitly attributed to the official pages, discussion posts, and EDA notebooks that reported them.

---

## 1. Executive Summary

**CAFA 5 (Critical Assessment of Functional Annotation, 5th edition)** ran on Kaggle from **April 18, 2023** to **August 21, 2023** (submission deadline), followed by a four-month **prospective curation window** ending **December 20, 2023**, during which newly published experimental biology discoveries formed the hidden private test set. It was the first time this triennial flagship bioinformatics benchmark (started in 2010) was hosted on Kaggle, drawing **11,197 registrations**, **1,987 participants**, **1,625 teams**, and **2,850 submissions** from **96 countries** for a **\$50,000** prize pool (1st place: **\$15,000**).

**The ML problem in one sentence:** Given the amino-acid sequence of ~141,864 proteins (and their species IDs), predict calibrated probabilities for which nodes in a massive, hierarchical biological concept graph (the **Gene Ontology**, with tens of thousands of labels across three sub-graphs) will be **experimentally validated in the future** — evaluated by the arithmetic mean of **information-accretion-weighted maximum F1 (`wFmax`)** across the three subontologies.

### Winning Score vs. Field

| Rank | Team | Final Private LB (`wFmax`) | Gap to 1st | Who / Core Paradigm |
| :---: | :--- | ---: | ---: | :--- |
| **1st** | **GOCurator** | **0.61623** | — | ZhuLab, Fudan University (5 PhDs): `NetGO 3.0` + 3D structure (`FoldSeek-KNN`) + biomedical literature/text (`GOXML`, `GORetrieval`, `LR-MEM`) + species-aware LTR stacker |
| **2nd** | **U900** (`Btbpanda`) | **0.58240** | −0.03383 | Public 5th → Private 2nd: `Py-Boost` GBDTs + LogReg + NNs + conditional DAG probabilities + GCN stacker + electronic GOA features |
| **3rd** | **tito** | **0.57276** | −0.04347 | NNs on T5/ESM2 + 90-species one-hot + 11 non-experimental GOA evidence codes via 1D-CNN + **temporal validation split** |
| **4th** | **Synthetic Goose** (`ZMC`) | **0.56245** | −0.05378 | Two molecular biologists (1st Kaggle!): Keras MLP on T5/ESM2/Ankh + taxonomy + **TF-IDF of paper abstracts** + `IA`-weighted BCE |
| **5th** | **hfm7zc** | **0.56171** | −0.05452 | Zhang-Freddolino Lab, U. of Michigan (`StarFunc`): BLASTp + Foldseek/TM-align + STRING PPI + Pfam LR + SPROF-GO + 3×4,000-tree Random Forests |
| **6th** | **Evans** | **0.56076** | −0.05547 | Quancheng Liu, Freddolino Lab, U. of Michigan (`InterLabelGO`): ESM last-3-layers MLP + BLASTp/DIAMOND + **`IA`-weighted Soft F1 × ZLPR rank loss** |
| *20th* | *Kara* | *0.54485* | *−0.07138* | — |

### What Actually Drove the Win (+0.03383 Over 2nd Place)

1. **Multi-modal domain evidence beyond raw sequence embeddings:** While most Kaggle competitors treated CAFA 5 as a tabular problem over frozen protein language model (PLM) vectors (`T5`, `ESM2`, `Ankh`), 1st place (`GOCurator`) fused **six distinct evidence modalities**: sequence homology (`PSI-BLAST`), domains/motifs (`InterProScan`), protein language models (`ESM-1b`), 3D predicted protein structures (`FoldSeek-KNN`), protein–protein interaction networks (`Net-KNN`), and **biomedical literature/text descriptions** (`PubMedBERT`, `D2V`, `TF-IDF`). Note that the 2nd–6th spread was only **0.02164**, whereas 1st place led 2nd place by **0.03383** — a gap larger than the entire rest of the top 6 combined.
2. **External text mining & retrieval-reranking (`GOXML` & `GORetrieval`):** Mining curated protein descriptions and linked scientific papers with `PubMedBERT` turned "predict an unknown function from letters alone" into a **semantic retrieval + reranking** problem. Even 4th place (`ZMC`, first-time Kagglers) jumped from **~0.55 to ~0.58** on the Public LB just by adding TF-IDF over linked paper abstracts.
3. **Species-distribution-aware validation & species-gated ensembling:** Because the test superset covered only **90 species** (versus **3,156** in train) and network/PPI data is sparse for poorly studied organisms, `GOCurator` (a) built a **1,000-protein species-matched validation set**, (b) **gated `Net-KNN` predictions to only the top 15 well-annotated species** (fixing a bug where PPI networks actively hurt rare-species proteins), and (c) fed a **20-dimensional species one-hot vector** directly into the Learning-to-Rank (LTR) ensemble so the meta-model learned species-specific component trust.
4. **Domain-specific external databases (with strict evidence-code hygiene):** `GOCurator` pulled annotations from Swiss-Prot, GOA, and GO under CAFA 5's exact experimental evidence code rules; 2nd, 3rd, and 5th place also heavily leveraged non-experimental UniProt-GOA annotations (electronic predictions) **as input features or reliability-weighted priors**, rather than blindly treating them as ground-truth labels.
5. **Respecting the prospective open-world nature of the task:** Teams that relied solely on frozen sequence embeddings + standard Kaggle tabular tricks suffered dramatic shakeups (e.g., Public 9th → Private 331st for `ISAKA Tsuyoshi`), because the private ground truth consisted of **real newly published biological annotations**, not an i.i.d. random holdout.

---

## Glossary / Domain Concepts Cheat Sheet

No biology background is assumed. Refer back to this table whenever domain terms appear in the report.

| Domain Term | Plain-English Meaning & Analogy | Why Biologists Care | How It Appears in the ML Dataset |
| :--- | :--- | :--- | :--- |
| **Protein** | A large molecular "machine" inside a cell (e.g., hemoglobin, insulin, enzymes) built as a linear chain of building blocks. | Proteins perform almost all work in living cells: catalyzing reactions, moving cargo, sending signals, and defending against pathogens. | One row/entity keyed by a **UniProt accession ID** (e.g., `P9WHI7`, `P04637`), represented as a variable-length string of characters. |
| **Amino Acid (aa) Sequence** | A string over a 20-letter alphabet (`A, C, D, E, ...`) listing the chain of building blocks from start to end (like source code that folds into a 3D machine). | Sequencing DNA is cheap and fast, so we know millions of sequences — but figuring out what each protein *does* in a lab is slow and expensive. | Stored in `.fasta` files as uppercase character strings (length varies from tens to thousands of letters). |
| **UniProtKB (Swiss-Prot vs. TrEMBL)** | The world's flagship protein encyclopedia. **Swiss-Prot (`sp`)** is manually curated by human experts (high quality, smaller); **TrEMBL (`tr`)** is automatically translated/annotated from raw genomes (huge, noisier). | Primary ground-truth and sequence repository maintained by the European Bioinformatics Institute (EBI). | FASTA headers mark source: `sp\|P9WHI7\|RECN_MYCT` (Swiss-Prot) vs. `tr\|...` (TrEMBL). |
| **Gene Ontology (GO) & Subontologies (MF/BP/CC)** | A standardized vocabulary organized as a **Directed Acyclic Graph (DAG)** — a taxonomy where children can have *multiple* parents. Split into 3 separate DAGs:<br>• **MF (Molecular Function / `MFO`)**: *What tool is it?* (e.g., "kinase enzyme / ATP binding")<br>• **BP (Biological Process / `BPO`)**: *What project does it join?* (e.g., "cell division")<br>• **CC (Cellular Component / `CCO`)**: *Where in the cell does it work?* (e.g., "mitochondrial membrane") | Lets scientists compare functions across humans, mice, yeast, and bacteria using one universal ID system (`GO:0005515`). | Stored in `go-basic.obo` (graph structure) and `train_terms.tsv` (multi-label targets per protein). Each subontology has a root node (`GO:0003674` MFO, `GO:0008150` BPO, `GO:0005575` CCO). |
| **GO Evidence Codes (Experimental vs. Electronic)** | A tag recording *how* we know a protein has a GO term:<br>• **Experimental / curated** (e.g., `EXP`, `IDA`, `IPI`, `IMP`, `IGI`, `IEP`, `HTP`, `HDA`, `HMP`, `HGI`, `HEP`, `TAS`, `IC`) — lab proof or curated paper statement.<br>• **Non-experimental / electronic** (e.g., `IEA`) — inferred automatically by software. | Prevents circularity: you must **not** evaluate an ML predictor against another algorithm's guess (`IEA`). | Only experimental/TAS/IC codes appear as ground-truth labels in `train_terms.tsv`. External **electronic** codes from UniProt-GOA/QuickGO are a powerful **feature/prior** (2nd place noted ~30% become experimental). |
| **Information Accretion (`IA`)** | An information-theoretic weight for each GO term: how many *bits of surprise* you gain by learning a protein has term `v`, **given you already know it has all of `v`'s parent terms**. | Predicting "binding" (very common) is trivial; predicting a rare, specific enzymatic reaction is hard and scientifically valuable. | Stored in `IA.txt` (one float per GO term). Used to weight both precision and recall in `wFmax`. Root terms have `IA = 0`. |
| **Taxonomy / Taxon ID** | A numeric species identifier (e.g., human = `9606`, yeast, mouse, *E. coli*, *Arabidopsis*). | Different species have different biology (e.g., plants do photosynthesis; humans don't) and vastly different amounts of published lab research. | `train_taxonomy.tsv` (3,156 species) and `testsuperset-taxon-list.tsv` (90 species). Used for one-hot features, taxon constraints, and species-matched validation. |
| **Open-World Assumption (Incomplete Labels)** | **Absence of a label does NOT mean the label is false** — it only means no lab has tested/published that function *yet*. | A protein may genuinely have 5 functions, with only 2 published today; this is positive-unlabeled (PU) data, not clean binary classification. | Zeroes in the `train_terms.tsv` matrix are noisy negatives, causing both evaluation distortion and calibration traps. |
| **Homology / BLASTp / PSI-BLAST / DIAMOND** | Sequence-similarity search ("nearest neighbors in edit/evolution space"). If protein B has a nearly identical amino-acid sequence to known protein A, they likely share an ancestor and function. | The classic bioinformatics baseline — fast, interpretable, and still shockingly strong for well-studied protein families. | Used as kNN predictors (`Blast-KNN`, `ProFun`, `StarFunc`). `PSI-BLAST` iteratively builds sequence profiles to catch more distant cousins; `DIAMOND` is a fast accelerator. |
| **Protein Language Models (PLMs: ESM-1b, ESM2, ProtT5, Ankh, ProtBERT)** | BERT/T5-style transformers pre-trained via masked-language modeling on **hundreds of millions of unlabeled amino-acid sequences** (e.g., ESM-1b on 250M sequences). | Sequence embeddings automatically capture evolutionary motifs, secondary structure, and biochemical properties without needing lab labels. | Mean-pooled last-layer residue vectors (e.g., `1024`-d for `T5`/`ProtBERT`, `1280`-d for `ESM2-650M`, up to `5120`-d for `ESM2-15B`) used as dense feature matrices. |
| **AlphaFold2 & FoldSeek** | **AlphaFold2** predicts a protein's 3D atomic shape from its sequence. **FoldSeek** encodes 3D local geometry into a "structural alphabet" so 3D shapes can be searched as fast as text strings. | **3D shape is conserved much longer in evolution than 1D sequence** — two proteins can share <20% sequence identity yet fold into the same shape and do the same job. | `FoldSeek-KNN` compares AlphaFold2-predicted query structures against labeled template structures (BioLiP2 / AlphaFold DB) and transfers GO labels via weighted voting. |
| **InterProScan / Pfam / CATH** | Databases/tools that scan a sequence for known conserved **domains, families, and motifs** (think recognizable Lego bricks/subroutines shared across many proteins). | Modular domains often carry specific catalytic or binding functions even inside otherwise unrelated proteins. | Turned into high-dimensional sparse binary feature vectors (`1` if domain present, `0` otherwise) for logistic regression (`LR-Interpro`). |
| **PPI Network / STRING** | **Protein–Protein Interaction (PPI)** graphs where an edge means two proteins physically bind, cooperate, or appear together in pathways (STRING is the largest database). | "Guilt by association": if a protein's neighbors all participate in cell division (`BPO`) or live in the ribosome (`CCO`), it probably does too. | Used by `Net-KNN` (1st place) and `StarFunc` (5th place) via label propagation — works well in heavily studied species, fails in sparse species. |
| **QuickGO / GOA** | EBI's live web service (`QuickGO`) and bulk download (`goa_uniprot_all.gaf.gz`) containing **all** GO annotations — including computational/electronic ones excluded from Kaggle's `train_terms.tsv`. | Reflects the latest biological knowledge and computational annotations outside the frozen Nov 2022 training snapshot. | Huge competition differentiator (and source of heated debate/overfitting risk on the small Public LB). |
| **No-Knowledge vs. Limited-Knowledge Targets** | **No-knowledge**: protein had **0** experimental GO terms in *all* subontologies before the deadline. **Limited-knowledge**: protein already had experimental terms in ≥1 subontology, and gained its *first* term in a **new** subontology. | Tests both "brand-new unknown protein" and "partially characterized protein gaining a new aspect." | CAFA 5 evaluates **both combined** in *full evaluation mode* (defined per subontology separately). |

---

## 2. What the Competition Was About (Domain Deep-Dive)

### 2.1 Real-World Motivation & Context

Modern genome sequencing is a firehose: research consortia routinely read the DNA of thousands of organisms, translating genes into **millions of amino-acid sequences**. Knowing a protein's sequence is like having the compiled bytecode of a function without documentation or unit tests. Determining what a protein actually does in the wet lab (knockout experiments, crystallography, enzyme assays, mass spectrometry) takes months or years per protein.

As explained by co-chair **Iddo Friedberg** (Iowa State University) and **Predrag Radivojac** (Northeastern University) in the competition overview ([`description.md`](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/pages/description.md)) and welcome thread (`401532`), computational protein function prediction bridges this gap — unlocking basic molecular biology, drug target discovery, industrial enzyme design, and disease therapy.

**CAFA** (Critical Assessment of Functional Annotation) was launched in 2010 and runs every ~3 years as a community-wide blind benchmark. CAFA 5 marked its **first collaboration with Kaggle**, bringing general ML practitioners alongside specialist bioinformatics labs.

### 2.2 Step-by-Step: How the Data & Ground Truth Were Produced

Unlike static benchmarks where test labels already exist inside a locked CSV at launch, **CAFA 5 is a prospective ("future data") competition**. The organizers froze a huge pool of candidate sequences (*test superset*) up front, collected competitors' predictions on all of them by August 21, 2023, and then **waited ~4 months for scientists around the world to publish new experiments** adding confirmed labels into UniProtKB.

```mermaid
flowchart LR
    A["Genomic Sequencing\n(Thousands of Species)"] --> B["UniProtKB Sequence Release\n2022_05 (14 Dec 2022)\nSwiss-Prot + TrEMBL"]
    B --> C["Experimental Annotation Freeze\nUniProtKB 2022-11-17\n(Codes: EXP/IDA/IPI/IMP/IGI/IEP/\nHTP/HDA/HMP/HGI/HEP/TAS/IC)"]
    C --> D["train_sequences.fasta +\ntrain_terms.tsv (142,246 proteins,\n3,156 species)"]
    B --> E["Test Superset\n(141,864 proteins, 90 species)\nSent to Competitors"]
    E --> F["Submission Freeze\n21 Aug 2023\n(All Teams Locked)"]
    F --> G["Prospective Curation Phase\n(Aug – Dec 2023)\nNew Wet-Lab Papers Published"]
    G --> H["Final Private Test Set\n(Proteins that gained 1st exp. term\nin MF, BP, or CC after freeze)"]
```

**Important subtle timeline of snapshots used to construct the files:**
1. **GO Ontology Graph (`go-basic.obo`):** Release **2023-01-01**.
2. **Protein Sequences (`train_sequences.fasta`):** UniProtKB release **`2022_05` (December 14, 2022)**, primarily from **Swiss-Prot (`sp`)** with some proteins only available in **TrEMBL (`tr`)**.
3. **Training Labels (`train_terms.tsv`):** UniProtKB experimental annotations frozen as of **November 17, 2022** — keeping only experimental/high-throughput codes, Traceable Author Statement (`TAS`), or Inferred by Curator (`IC`).
4. **Public Leaderboard:** Evaluated on a **relatively small selection of proteins** from the test superset provided privately by the UniProtKB team (**not yet released publicly** in UniProtKB at launch). Community estimates (e.g., `ISAKA Tsuyoshi`, topic `433603`) put the Public LB at roughly **~60 proteins** — making it extraordinarily noisy! These Public LB proteins were **excluded** from the final Private test set for the subontologies used on the Public LB.
5. **Private Leaderboard (Final Test Set):** Updated iteratively (**November 1, 2023** interim update; **December 19–20, 2023** final update) using proteins in the test superset that **originally had 0 experimental terms** in a given subontology before the submission deadline and **accumulated ≥1 experimental term** after it.

### 2.3 Target Breakdown & Critical Domain Quirks

Each protein is annotated across three independent sub-graphs (namespaces) of the Gene Ontology:

1. **Molecular Function (`MFO`, root `GO:0003674`):** Biochemical activity at the molecular level (e.g., *tyrosine kinase activity*, *DNA binding*, *ATP hydrolysis*).
2. **Biological Process (`BPO`, root `GO:0008150`):** Larger cellular or physiological program (e.g., *mitotic cell cycle*, *glycolysis*, *immune response*). Hardest subontology — deepest graph and highest branching factor.
3. **Cellular Component (`CCO`, root `GO:0005575`):** Physical location or complex inside the cell (e.g., *inner mitochondrial membrane*, *nucleus*, *ribosome*).

#### Four Subtle Target Quirks That Trip Up Non-Biologists

```mermaid
flowchart TD
    subgraph DAG["Gene Ontology Subgraph (Example — Edges Point Toward Parents)"]
        C2["tyrosine kinase activity\n(Leaf predicted by model: p = 0.85)"]
        C1["kinase activity\n(Propagated: max >= 0.85)"]
        R["GO:0003674\nMolecular Function (Root, IA = 0)"]
        C3["ATP hydrolysis activity"]
        C2 -->|"is_a (SAFE to propagate!)"| C1
        C1 -->|"is_a (SAFE to propagate!)"| R
        C2 -.->|"has_part (DO NOT propagate!)"| C3
    end
```

- **Edges point UPWARD (reversed intuition):** As Clara De Paolis warned in topic `405237`, GO edges (`is_a`, `part_of`) point from **more specific child terms toward more general parent terms** (e.g., `tyrosine kinase activity --is_a--> kinase activity --is_a--> catalytic activity --is_a--> MFO root`). Programmatically, the conceptual "roots" are therefore the **sinks/leaves** of the raw directed edge list.
- **Only `is_a` and `part_of` are valid for label propagation:** As summarized in topic `402804` (`serangu`), `is_a` (subtype) and `part_of` (necessarily contained in) safely imply the parent annotation. By contrast, `has_part` (reverse part-whole) and `regulates` (affects another process without *being* that process) must **NOT** be propagated as ground truth. The official evaluator parses `valid_rel=("is_a", "part_of")` only (verified in [`validate-ridge.ipynb`](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/reference_kernels/validate-ridge.ipynb)).
- **Independent per-subontology evaluation (Zero cross-ontology penalty!):** A protein only enters the `MFO` test set if it had 0 experimental `MFO` terms at freeze and gained ≥1 afterward. **If you predict `BPO` terms for a protein that only gets evaluated in `MFO`, you receive zero penalty** (pointed out sharply by 2nd-place `Btbpanda`, topic `434064`). Mathematically, your model should therefore estimate the **conditional probability** $P(\text{term } t \mid \text{protein has subontology } O)$ — meaning when training a specialist model for subontology $O$, you should restrict training rows to proteins that have at least one annotation in $O$!
- **The `GO:0005515` ("protein binding") policy ambiguity:** In CAFA 1–3, proteins whose *only* `MFO` leaf annotation was `GO:0005515` ("protein binding") were **excluded** from `MFO` evaluation because it is vague/often non-specific. **CAFA 5 on Kaggle did NOT exclude it.** The 5th-place team (`hfm7zc`, Zhang-Freddolino Lab) actually submitted *two* identical pipelines differing only on this filter — **keeping** `protein binding`-only proteins scored **0.56171 (5th)**, while **dropping** them (`zcx`) scored **0.55539 (8th)** — a **+0.00632** difference purely from one single generic GO term!

### 2.4 Logistics, Deadlines, Prizes & Submission Mechanics

| Attribute | Detail |
| :--- | :--- |
| **Competition Host / Sponsor** | Function-COSI / CAFA (co-chaired by Iddo Friedberg, Iowa State University & Predrag Radivojac, Northeastern University), with M. Clara De Paolis Kaluza, Parnal Joshi, UniProt (EBI), Damiano Piovesan (Univ. of Padova) |
| **Category / License** | Research · Winner License: **Open Source** (OSI-approved, no commercial-use restriction) · Data: `CC-BY 4.0` |
| **Prize Pool** | **\$50,000** — 1st: **\$15,000** · 2nd: **\$10,000** · 3rd: **\$8,000** · 4th: **\$7,000** · 5th: **\$5,000** · 6th: **\$5,000** |
| **Participation** | 11,197 registrations · **1,987 participants** · **1,625 teams** · 2,850 submissions · 96 countries · 383 first-timers (18 in top 100!) |
| **Team & Submission Limits** | Max **5 members/team** · Max **5 submissions/day** · **2 final selected submissions** |
| **Start Date** | April 18, 2023 |
| **Entry & Team Merger Deadline** | August 14, 2023 (11:59 PM UTC) |
| **Final Submission Deadline** | August 21, 2023 (11:59 PM UTC) |
| **Interim LB Update** | November 1, 2023 (`452325`; fixed Nov 2, 2023 in `452639` after non-selected subs weren't cleared) |
| **Final LB Update & End Date** | December 19–20, 2023 (`462410`, `462576`; recap Dec 21, 2023 in `462836`) |
| **Post-Competition Manuscript** | Call for consortium co-authors Aug 2025 (`594108`); **bioRxiv preprint** posted Apr 30, 2026 (`695964`) |
| **Code Constraints** | Listed as a Code Competition (`submission.tsv`, CPU ≤9h, GPU ≤2h, no internet, free/public external data & pretrained models allowed) — **however**, as Kaggle host `inversion` clarified in [`submitting-to-the-cafa-competition.ipynb`](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/reference_kernels/submitting-to-the-cafa-competition.ipynb), there was **no hidden test rerun**. Teams computed predictions offline, attached them as a dataset, and committed a thin wrapper notebook outputting `submission.tsv`. |

---

## 3. What the Data Was Like

### 3.1 File Inventory & Storage Footprint (Metadata-Only Inspection)

Total competition data footprint is remarkably tiny by modern ML standards — **313.99 MB** uncompressed (exact byte counts from [`files.csv`](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/files.csv)):

| File Path | Bytes | Human Size | Creation Date (UTC) | Role |
| :--- | ---: | ---: | :--- | :--- |
| `Train/train_terms.tsv` | 119,091,574 | **113.57 MB** | 2023-04-18 15:19:29 | Ground-truth `(EntryID, term, aspect)` pairs |
| `Train/train_sequences.fasta` | 97,263,064 | **92.76 MB** | 2023-04-18 15:19:27 | Training amino-acid sequences |
| `Test (Targets)/testsuperset.fasta` | 72,174,335 | **68.83 MB** | 2023-04-18 15:19:27 | Test-superset amino-acid sequences + taxon ID |
| `Train/go-basic.obo` | 30,992,530 | **29.56 MB** | 2023-04-18 15:19:26 | Gene Ontology DAG (2023-01-01 release) |
| `sample_submission.tsv` | 6,817,416 | **6.50 MB** | 2023-04-18 15:19:26 | Submission template (no header) |
| `Train/train_taxonomy.tsv` | 1,835,615 | **1.75 MB** | 2023-04-18 15:19:26 | Training `(EntryID, taxonomyID)` map |
| `IA.txt` | 1,068,575 | **1.02 MB** | 2023-04-18 15:19:25 | Precomputed Information Accretion weights |
| `Test (Targets)/testsuperset-taxon-list.tsv` | 3,853 | **3.76 KB** | 2023-04-18 15:19:25 | 90 taxon IDs present in test superset (`ISO-8859-1`) |
| **Total** | **329,246,962** | **313.99 MB** | — | Raw data **not** downloaded locally |

> [!NOTE]
> Even though the official files total only **314 MB**, the *real* storage/compute bottleneck for competitive entries came from **external data and embeddings**: UniProt-GOA bulk annotations (`goa_uniprot_all.gaf.gz`), AlphaFold2 3D structures, InterProScan feature extraction, PubMed literature corpora, and dense PLM embeddings (`float32` tensors of shape `142k × 1280` up to `142k × 5120`).

### 3.2 Exact Schema & Decoded Examples of Every Input Format

1. **Protein Sequences — FASTA format (`.fasta`)**
   Standard bioinformatics plain-text format where a `>` header line identifies a protein and the following lines hold its amino-acid sequence (20 standard uppercase letters). Notice the subtle header difference between train and test documented in [`data-description.md`](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/pages/data-description.md) and parsed in [`cafa5-train-test-supp-eda.irnb`](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/reference_kernels/cafa5-train-test-supp-eda.irnb):
   ```text
   # Train header pattern (source DB | UniProt Accession | Entry Name):
   >sp|P9WHI7|RECN_MYCT ...
   M... (amino acid chain, one letter per residue)

   # Test superset header pattern (UniProt Accession <tab> Taxon ID):
   >A0A1D6E0S8	4577
   MPSRSPACRPRGRNRRSAADAVARPLALALILVSTLPRAAHSQDLALPPVQPRG...SFC
   ```
   *(The `A0A1D6E0S8` prefix/suffix fragment is quoted verbatim from topic `401532`.)*

2. **Gene Ontology Graph — OBO format (`go-basic.obo`)**
   Human-readable stanza format parsed into a DAG (e.g., via `obonet` or the custom `obo_parser()` in [`validate-ridge.ipynb`](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/reference_kernels/validate-ridge.ipynb)):
   ```text
   [Term]
   id: GO:0004713
   name: protein tyrosine kinase activity
   namespace: molecular_function
   def: "Catalysis of the transfer of a phosphate group..."
   is_a: GO:0004672 ! protein kinase activity
   relationship: part_of GO:...
   ```
   *(Illustrative stanza showing the exact keys parsed by `obo_parser()`: `id`, `alt_id`, `name`, `namespace`, `def`, `is_obsolete`, `is_a`, and `relationship: part_of`.)*

3. **Tabular Metadata & Labels (`.tsv`, `.txt`)**
   - `train_terms.tsv`: Headered TSV with 3 columns — `EntryID`, `term` (`GO:xxxxxxx`), `aspect` (`BPO`, `CCO`, or `MFO`).
   - `train_taxonomy.tsv`: TSV with `EntryID` and integer `taxonomyID`.
   - `testsuperset-taxon-list.tsv`: Requires `encoding="ISO-8859-1"` in `pandas` (explicit quirk flagged in `data-description.md`).
   - `IA.txt`: Headerless whitespace-separated `<GO_term> <float_weight>`.
   - `submission.tsv`: **Headerless** tab- or space-separated 3-column file (`<protein_id>\t<GO_term>\t<score>`):
     - Score must be strictly in `(0, 1.000]`, up to **3 significant figures** — **zeros are forbidden** (omit the row instead).
     - Max **1,500 terms per protein** across all three subontologies combined (hard size cap!).
     - Missing proteins are treated as all-zero predictions.
     - Example from [`evaluation.md`](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/pages/evaluation.md):
       ```text
       P9WHI7   GO:0009274   0.931
       P9WHI7   GO:0071944   0.540
       P9WHI7   GO:0005575   0.324
       P04637   GO:1990837   0.23
       P04637   GO:0031625   0.989
       ```

### 3.3 Training Set Anatomy (Attributed to Community EDA Notebooks)

All counts below are explicitly attributed to Antonina Dolgorukova's two R EDA notebooks ([`cafa5-train-test-supp-eda.irnb`](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/reference_kernels/cafa5-train-test-supp-eda.irnb) and [`cafa5-train-set-go-terms-eda.irnb`](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/reference_kernels/cafa5-train-set-go-terms-eda.irnb)) because raw data files were not downloaded locally:

| Property | Reported Value | Source / Significance |
| :--- | :--- | :--- |
| **Unique Training Proteins** | **142,246** | `cafa5-train-test-supp-eda.irnb` (Cell 2), `cafa5-train-set-go-terms-eda.irnb` (Cell 2) |
| **Unique Training Amino-Acid Sequences** | **138,924** | `cafa5-train-test-supp-eda.irnb` (Cell 41 column label `Train (n = 138924)`). Exact math: **2,731** sequences map to >1 protein ID, covering **6,053** proteins (`6,053 - 2,731 = 3,322 = 142,246 - 138,924`). Up to **17** protein IDs share one identical sequence across datasets (Cell 26)! |
| **Total Unique GO Terms in Train** | **31,466** | `cafa5-train-test-supp-eda.irnb` (Cell 2) |
| **Unique Taxons (Species) in Train** | **3,156** | `cafa5-train-test-supp-eda.irnb` (Cell 46 column label `Train (n = 3156)`) |
| **GO Terms per Protein** | Min: **2**, Median: **24**, Mean: **38**, 90th pct: **85**, Max: **815** | `cafa5-train-set-go-terms-eda.irnb` (Cell 14) — strongly right-skewed. |
| **Median Terms & DAG Levels by Subontology** | • **BPO**: median **27** terms across **10** DAG levels<br>• **CCO**: median **11** terms across **6** DAG levels<br>• **MFO**: median **7** terms across **6** DAG levels | `cafa5-train-set-go-terms-eda.irnb` (Cell 55) — BPO is vastly deeper and broader than MFO/CCO. |
| **Branch Leaf Terms per Protein** | Min: **1**, Median: **3**, Mean: **4.4**, Max: **59** (~14–16% of total terms) | `cafa5-train-set-go-terms-eda.irnb` (Cells 97, 99) — *most* terms in a protein's ground-truth set are ancestor/parent terms implied by just 3–4 specific leaves! |
| **Proteins per GO Term (Extreme Imbalance)** | Min: **1**, Median: **8**, Mean: **170**, 90th pct: **148**, Max: **92,912** | `cafa5-train-set-go-terms-eda.irnb` (Cell 14). Over **half of all 31,466 GO terms appear in ≤8 proteins**! Most ML models cannot directly train on ~28,000 ultra-rare labels. |
| **Subontology Coverage per Protein** | ~**45%** have annotations in only **1** subontology; ~**30%** have all **3** subontologies | `cafa5-train-set-go-terms-eda.irnb` (Cell 37). Directly drives the "limited-knowledge" target regime and explains why 100%-complete multi-aspect filtering shrinks training data dramatically. |
| **Depth Distribution** | <10% of proteins carry terms in the deepest 4–7 DAG levels; 0% hit CC level 14 | `cafa5-train-set-go-terms-eda.irnb` (Cell 58). Note: the notebook used R's older `GO.db` (2020-09-10), so a few newer competition terms were excluded from its depth calculation. |

**Why raw-label sparsity matters:** Remember `submission.tsv` caps you at **1,500 terms per protein**, yet `BPO` alone has thousands of rare terms and the median protein only has **3 leaf terms** (24 propagated terms total). Plus, **missing parent terms in `train_terms.tsv`** occur slightly when relations/codes differ from `is_a`/`part_of`, which is why the evaluator always runs upward `propagate(..., mode='max')` on both ground truth and predictions.

### 3.4 Test Set Anatomy, Shift & Overlap/Leakage Structures

| Property | Reported Value | Significance & Trap |
| :--- | :--- | :--- |
| **Test Superset Size** | **141,864** unique proteins (`cafa5-train-test-supp-eda.irnb`, Cell 2) | **1 duplicated EntryID** exists in `testsuperset.fasta`: **`A0A1D6E0S8`** (flagged in topic `401532`; explicitly deduplicated by 4th place, Public 9th, and EDA notebooks). |
| **Test Superset Species Count** | **90** taxons (vs. **3,156** in train!) | Massive **species concentration shift**. `cafa5-train-test-supp-eda.irnb` (Cell 47) notes the 90th percentile is **4,214 proteins per taxon** while some test taxons have only **1** protein. |
| **Train–Test Protein ID Overlap** | **Substantial overlap** (explicitly warned in `evaluation.md` and checked in [`duplicates-train-test.ipynb`](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/reference_kernels/duplicates-train-test.ipynb)) | **CRITICAL NUANCE:** A protein that appears in both train and test is **only** evaluated in a subontology where it had **0 experimental terms before the deadline** (`limited-knowledge`). So you *cannot* copy known `MFO` labels from train to score on `MFO` — though knowing a protein's `BPO`/`CCO` labels might indirectly correlate with `MFO`! (9th place tried replacing overlapping rows with OOF values.) |
| **Duplicate Identical Sequences Across IDs** | Up to **17** protein IDs share an identical amino-acid sequence (`cafa5-train-test-supp-eda.irnb`, Cell 26) | Identical sequences across species (paralogs/orthologs) or isoforms create leakage if split randomly in CV without grouping by sequence. |
| **Public vs. Private Distribution Shift** | Public LB ≈ small pre-release UniProtKB sample (~60 proteins est.); Private LB = prospective papers published Aug–Dec 2023 | Huge **publication bias & temporal shift**! Papers published in a 4-month window skew heavily toward well-studied model organisms and popular pathways — not a uniform random draw from the 141,864 test superset. |

---

## 4. Evaluation Metric & Core Challenges

### 4.1 Mathematical Definition: Mean Information-Accretion-Weighted `Fmax` (`wFmax`)

The official evaluation code is [`BioComputingUP/CAFA-evaluator`](https://github.com/BioComputingUP/CAFA-evaluator) (also embedded verbatim inside [`validate-ridge.ipynb`](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/reference_kernels/validate-ridge.ipynb)).

#### Step 1 — Information Accretion Weights (`IA.txt`)
Introduced by Clark & Radivojac (2013) and explained by co-organizer **Clara De Paolis** in topic `405237`, the weight `ia(v)` measures how much *new* information term `v` adds given its parent set `Pa(v)` is already known:

$$ia(v) = \log_2 \frac{1}{\Pr(v \mid \mathcal{Pa}(v))} = \log_2 \frac{\Pr(\mathcal{Pa}(v))}{\Pr(v)}$$

With Laplace (+1) regularization to avoid dividing by zero on unseen terms, computed empirically from `train_terms.tsv` + `go-basic.obo`:

$$\overline{ia}(v) = \log_2 \left(\frac{1 + \text{count of proteins with all parents } \mathcal{Pa}(v)}{1 + \text{count of proteins with term } v}\right)$$

**Two surprising edge cases highlighted by Clara De Paolis (`405237`):**
1. **Why can an *unseen* GO term (0 training examples) have a HUGE `IA`?** Example: `GO:2001081` does not appear in `train_terms.tsv` (`count = 0`), but its parent `GO:0030247` appears in **142** proteins. Therefore $ia(\text{GO:2001081}) = \log_2((142+1)/(0+1)) = \mathbf{7.15987}$!
2. **Why can a *deep* term have `IA = 0`?** If *every* protein annotated with `Pa(v)` also has `v`, then `count(v) == count(Pa(v))` and $\log_2(1) = 0$ — the child comes "for free" with its parents and accrues zero extra information. Root terms always have `IA = 0` (and are excluded from `toi`, the "terms of interest", via `self.toi = np.nonzero(self.ia > 0)[0]`).

#### Step 2 — DAG Propagation (Enforced by the Evaluator)
Before scoring, for every protein $i$ and every non-leaf node $j$, the evaluator recursively replaces score $s_{i,j}$ with the maximum over itself and all its children (using `mode='max'` for ground truth and propagation across `is_a` / `part_of` edges):

$$s_{i,j} \leftarrow \max\left(s_{i,j},\; \max_{k \in \text{Children}(j)} s_{i,k}\right)$$

*(Note: In `validate-ridge.ipynb`, `pred_parser` accepts `prop_mode='fill'` or `'max'`, while `evaluation.md` states: "the predictions will be recursively propagated by assigning each parent term a score that is the maximum score among its children's scores.")*

#### Step 3 — Threshold Sweep & Weighted Precision / Recall (`CAFA` Normalization)
For each subontology $O \in \{\text{MFO}, \text{BPO}, \text{CCO}\}$ separately, sweep a single global confidence threshold $\tau \in \{0.01, 0.02, \dots, 0.99\}$. Turn probabilities into binary predictions $P_i(\tau) = \{v \in \text{TOI}_O : s_{i,v} \ge \tau\}$, and let $T_i$ be the propagated ground-truth terms (with `IA > 0`) for protein $i$:

$$\text{wPr}_i(\tau) = \frac{\sum_{v \in P_i(\tau) \cap T_i} ia(v)}{\sum_{v \in P_i(\tau)} ia(v)}, \qquad \text{wRc}_i(\tau) = \frac{\sum_{v \in P_i(\tau) \cap T_i} ia(v)}{\sum_{v \in T_i} ia(v)}$$

Average across the test set of $n_e$ proteins — **note the crucial asymmetric denominator in CAFA normalization** (`normalization='cafa'` in `validate-ridge.ipynb`):

$$\overline{\text{wPr}}(\tau) = \frac{1}{m(\tau)} \sum_{i : |P_i(\tau)| > 0} \text{wPr}_i(\tau), \qquad \overline{\text{wRc}}(\tau) = \frac{1}{n_e} \sum_{i=1}^{n_e} \text{wRc}_i(\tau)$$

where $m(\tau)$ (`cov`) is the number of proteins for which your model made **at least one** prediction $\ge \tau$, while $n_e$ is **all** ground-truth proteins in subontology $O$.

#### Step 4 — Maximum Weighted F1 & Final Score
$$\text{wF}_{\max}(O) = \max_{\tau} \frac{2 \cdot \overline{\text{wPr}}(\tau) \cdot \overline{\text{wRc}}(\tau)}{\overline{\text{wPr}}(\tau) + \overline{\text{wRc}}(\tau)}, \qquad \text{Score} = \frac{\text{wF}_{\max}(\text{MFO}) + \text{wF}_{\max}(\text{BPO}) + \text{wF}_{\max}(\text{CCO})}{3}$$

### 4.2 Tiny Worked Numerical Example (Plain-English Intuition)

Suppose a single protein has ground-truth GO terms **`{A, B, C}`** (excluding the root, whose `IA = 0`), with weights:
- **`A`** (generic, e.g., *catalytic activity*): `IA = 1.0`
- **`B`** (intermediate, e.g., *kinase activity*): `IA = 2.0`
- **`C`** (rare specific leaf, e.g., *tyrosine kinase*): `IA = 4.0`
- **`D`** (wrong rare term, e.g., *protease*): `IA = 3.0`

Total ground-truth weight: $\text{wGT} = 1.0 + 2.0 + 4.0 = \mathbf{7.0}$. Look at how `wF1` rewards/penalizes 4 candidate predictions at a threshold $\tau$:

| Prediction Set $P_i(\tau)$ | `wTP` | `wPred` | `wPr` | `wRc` | `wF1` | Plain-English Lesson |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`{A}`** *(safe shallow guess)* | 1.0 | 1.0 | 1.0000 | 0.1429 | **0.2500** | Perfect precision, terrible recall — you only get 1/7 of the information bits! |
| **`{A, B, D}`** *(hallucinates wrong rare `D`)* | 3.0 | 6.0 | 0.5000 | 0.4286 | **0.4615** | Guessing a wrong high-`IA` term (`3.0`) crushes weighted precision! |
| **`{A, C}`** *(misses `B`, nails rare `C`)* | 5.0 | 5.0 | 1.0000 | 0.7143 | **0.8333** | Nailing high-`IA` leaf `C` is worth **4×** as much as generic `A` (and in reality DAG propagation fills `B` automatically!). |
| **`{A, B, C}`** *(perfect)* | 7.0 | 7.0 | 1.0000 | 1.0000 | **1.0000** | Upper bound. |

**The Abstention / Calibration Trap (Why `normalization='cafa'` is weird!):**
Suppose a subontology has **2 proteins** (`P1`, `P2`). If you predict `P1` perfectly (`wPr=1, wRc=1`) and emit **zero** terms ≥ $\tau$ for `P2` (abstaining on hard/unknown proteins):
- Under **CAFA normalization**: $\overline{\text{wPr}} = 1.0 / 1 = \mathbf{1.0000}$ (because `P2` isn't in `cov`!), $\overline{\text{wRc}} = 1.0 / 2 = \mathbf{0.5000}$ → **`wF1 = 0.6667`**.
- Under **standard GT normalization** (dividing both by 2): $\overline{\text{wPr}} = 0.5$, $\overline{\text{wRc}} = 0.5$ → **`wF1 = 0.5000`**.

That gives **high-precision confident predictions a structural advantage** over noisy guesses on uncertain proteins, and makes **probability calibration across all 30,000+ terms and all 141,864 proteins** critical because **one single global threshold $\tau$** is applied per subontology!

### 4.3 Mid-Competition Metric Fix, Interim Rescores & Core Challenges

- **Mid-competition metric bug fix (July 10, 2023, topic `422615`):** Host `inversion` announced an error in the competition scoring metric code (referenced in discussion `420241`), fixed the code, and triggered a full leaderboard rescore (>24 hours).
- **Interim future-data update glitch (November 1–2, 2023, topics `452325` & `452639`):** The first interim prospective update ran on Nov 1, but Kaggle failed to clear out non-selected submissions from the leaderboard; `inversion` reran and fixed it on Nov 2. Note that Kaggle **could not preserve original Public LB scores** once prospective rescores overwrote the leaderboard.
- **Final prospective update (December 19–20, 2023, topics `462410` & `462576`):** Leaderboard went blank for ~24 hours while final prospective annotations were scored; competition finalized Dec 20, 2023.

**Five Core ML & Engineering Challenges:**
1. **Extreme Multi-Label Scale & Long Tail:** 31,466 GO terms with median 8 positives per term. Standard sigmoid+BCE over 31k labels ignores `IA` weighting, struggles with extreme imbalance, and hits RAM/GPU limits.
2. **Global Calibration vs. Single Threshold $\tau$:** Per-class F1 thresholding (common in multilabel Kaggle tasks) breaks when the evaluator applies **one global threshold $\tau$** per subontology — unless you transform/re-calibrate scores first.
3. **Open-World Noise & Partial Labels:** Unannotated `(protein, term)` pairs are *unknowns*, not guaranteed negatives — especially problematic when evaluating locally on `train_terms.tsv`.
4. **Prospective / Species / Publication-Bias Shift:** Only 90 test species vs. 3,156 train species; Public LB (~60 proteins est.) was tiny, causing massive overfitting for teams chasing Public LB decimals or blending uncalibrated public TSVs (`merge-datasets.ipynb`, `best-stack-and-leak.ipynb`).
5. **Public-to-Private Shakeup:** Several dramatic movements are documented in the pulled artifacts (note: statistical shakeup threads `452418`, `462670`, `462628`, `476222` appear in the topic index CSVs, but their bodies were not downloaded):
   - **`U900` (`Btbpanda`)**: Public 5th → **Private 2nd** (`0.58240`).
   - **`Synthetic Goose` (`ZMC`)**: Public 10th (~0.62 PL cited pre-finalization) → **Private 4th** (`0.56245`).
   - **`GOCurator`**: Commented Public LB scores `0.64043` / `0.64860` (with annotation, inside `esm1b.ipynb`) → **Private 1st** (`0.61623`).
   - **`ISAKA Tsuyoshi`**: **Public 9th → Private 331st** (classic shakeup for pure tabular PLM-only ML without homology, structure, or QuickGO/text evidence).

---

## 5. How the 1st Place Solution (`GOCurator`) Tackled It

### 5.1 Team Background & High-Level Philosophy

Team **`GOCurator`** (Private LB **`0.61623`**, **+0.03383** ahead of 2nd place) consisted of **five PhD students** — **Shaojun Wang**, **Weiqi Zhai**, **Wei Liu**, **Tianyang Huang**, and **Huiying Yan** — from **ZhuLab** (led by Prof. Shanfeng Zhu) at the Institute of Science and Technology for Brain-Inspired Intelligence, **Fudan University** (Shanghai, China). The team literally authored the state-of-the-art academic literature for this exact problem: **GOLabeler (2018)**, **DeepText2GO (2018)**, **NetGO (2019)**, **NetGO 2.0 (2021)**, **DeepGraphGO (2021)**, and **NetGO 3.0 (2023)**, and previously placed at the top of **CAFA3 and CAFA4**.

Their philosophy was completely different from most Kaggle competitors: **do not squeeze an extra 0.002 out of a single frozen embedding MLP — build an orthogonal multi-modal evidence stack combining sequence, homology, domains, 3D structure, PPI networks, and scientific literature, then fuse them with a species-aware Learning-to-Rank (LTR) ensemble.**

- **Division of labor:** Shaojun Wang (data collection, framework, training), Wei Liu (`FoldSeek-KNN` structure component), Tianyang Huang & Huiying Yan (biomedical text mining), Weiqi Zhai (submissions & result analysis).

### 5.2 Data Consolidation & External Databases

- Collected functional annotations from **three external databases** — **Swiss-Prot**, **GOA**, and **GO** — strictly adhering to CAFA 5's **experimental evidence codes**.
- **External pre-trained models & tools used:**
  - **InterProScan** (protein family/domain/motif scanner — note in Q&A reply `466917` why they ran InterProScan directly instead of reading UniProt records: *"InterProScan is updated irregularly and collects more functional information."*).
  - **ESM-1b** (protein language model pre-trained on 250M sequences; Rives et al., *PNAS* 2021).
  - **PubMedBERT** (biomedical domain BERT pre-trained on PubMed abstracts/full text; Gu et al., 2021).
  - **FoldSeek** (fast 3D protein structure search; van Kempen et al., 2023).
  - **PSI-BLAST** (iterative profile-based sequence homology search — confirmed in Shaojun Wang's comment reply to Dan Ofer).

### 5.3 Exact Validation Split Design (And Why It Beat Temporal Split)

Unlike their own prior **NetGO** papers (which used a chronological temporal split), `GOCurator` designed a **species-matched validation set**:
1. Measure the **exact proportion of proteins per species** in the CAFA 5 test superset (remember: 90 species in test vs. 3,156 in train!).
2. Sample **1,000 proteins** from the dataset matching the test set's species distribution to form the validation set.
3. Split into `train` and `val`: train every component model on `train`, generate predictions on `val`, and **train the Learning-to-Rank (LTR) ensemble on the `val` predictions** (confirmed in comment reply `2601162` in [`1st_place_solution_topic.json`](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/1st_place_solution_topic.json)).

> [!IMPORTANT]
> **Tradeoff check:** Matching the **90-species test distribution** was critical for tuning species-dependent components like `Net-KNN` (PPI networks). However, a **1,000-protein static random draw per species** does *not* reproduce the *temporal* shift of future wet-lab papers (which **3rd-place `tito`** explicitly modeled) and is relatively small for training a meta-model over ultra-rare GO terms. Still, `GOCurator` combined this with Public LB monitoring (their notebook comments show dozens of iterations tracking species-filtering and reranking ablations).

### 5.4 Complete Multi-Modal Architecture (`GOCurator`)

```mermaid
flowchart TB
    subgraph INPUTS["Multi-Modal Protein Evidence Sources"]
        S1["1D Sequence\n(FASTA)"]
        S2["3D Structure\n(AlphaFold / Templates)"]
        S3["PPI Networks\n(Protein Interactions)"]
        S4["Text Descriptions &\nScientific Literature"]
    end

    subgraph COMP["Level-1 Component Models (One Binary Classifier per GO Term or kNN/XML)"]
        C1["NetGO 3.0 Base\n• Blast-KNN (PSI-BLAST)\n• LR-Interpro (binary motifs/domains)\n• LR-ESM (ESM-1b mean-pool + LR)\n• LR-Text (D2V + TF-IDF + LR)\n• Naive / Seq-kmer (per NetGO 3.0)"]
        C2["Net-KNN (PPI Network)\nSPECIES-GATED:\nTop 15 annotated species ONLY"]
        C3["LR-MEM (New)\nConcat: Description + Literature\n+ Sequence -> Logistic Regression"]
        C4["FoldSeek-KNN (New)\n3D structural similarity\nweighted voting"]
        C5["GOXML (New)\nAttentionXML on PubMedBERT\n(fast extreme multi-label text)"]
        C6["GORetrieval (New, 2-Stage)\nStage 1: Retrieve GO from similar\nprotein descriptions\nStage 2: Semantic Reranker\n(GO desc <-> literature via PubMedBERT)"]
    end

    S1 --> C1
    S1 --> C3
    S2 --> C4
    S3 --> C2
    S4 --> C3
    S4 --> C5
    S4 --> C6
    C1 -->|"Candidate GO terms\n(optional Stage-2 rerank)"| C6

    SP["20-dim Species\nOne-Hot Vector"]
    C1 & C2 & C3 & C4 & C5 & C6 & SP --> LTR["Level-2 Ensemble:\nLearning-to-Rank (LTR)\n(Trained on 1,000-protein species-matched val)"]
    LTR --> OUT["Final Calibrated GO Scores\n(submission.tsv, ≤1,500 terms/protein)"]
```

#### Component-by-Component Breakdown (Grounded Strictly in `1st_place_solution.md` & `topic.json`)

| Component | Modality | Method Details | Origin |
| :--- | :--- | :--- | :--- |
| **`Blast-KNN`** | 1D Sequence | **PSI-BLAST** similarity search transferring GO annotations from closest annotated homologs (weighted voting). | Inherited (`GOLabeler` / `NetGO 3.0`) |
| **`LR-Interpro`** | Domains / Motifs | **InterProScan** extracts protein families, domains, and motifs → sparse **binary indicator vector** (`1` if feature present) → per-GO-term **Logistic Regression** (one-vs-rest). | Inherited (`GOLabeler` / `NetGO 3.0`) |
| **`LR-ESM`** | Protein LM | **ESM-1b** multi-layer transformer; **mean-pooling over the last layer's per-amino-acid representations** → per-GO-term Logistic Regression (positive = proteins with GO term, negative = all others). | Inherited (`NetGO 3.0`) |
| **`Net-KNN`** *(gated!)* | PPI Network | Nearest-neighbor label transfer over protein–protein interaction networks — **gated strictly to the top 15 species** with the largest count of annotated proteins! | Inherited (`NetGO`), **novel species filter** |
| **`LR-MEM`** | Text + Seq (Joint) | Concatenates protein textual description, scientific literature, and protein sequence representations (built from GO + GOA annotations) → Logistic Regression. *First model to take #1 on Public LB when added to NetGO 3.0!* | **New for CAFA 5** |
| **`FoldSeek-KNN`** | 3D Structure | **FoldSeek** structural similarity comparison between test proteins and annotated training proteins → weighted voting. | **New for CAFA 5** |
| **`GOXML`** | Literature | Extreme multi-label **AttentionXML** classifier (inspired by `DeepText2GO`) using **`PubMedBERT`** embeddings — avoids training 30k+ separate LR classifiers for text. | **New for CAFA 5** |
| **`GORetrieval`** | Description + Literature | **Two-stage deep learning retrieval + reranking:**<br>• **Stage 1:** Retrieve candidate GO terms from annotated proteins with similar text descriptions.<br>• **Stage 2:** Semantically rerank candidate GO terms by matching **GO term text descriptions** against the target protein's **literature** (`PubMedBERT`). *Crucially, Stage 2 also reranks predictions from other component models!* | **New for CAFA 5** |
| **Literature Features** | Text Representation | **Doc2Vec (D2V) + TF-IDF** (following `DeepText2GO`) for classic LR methods; **`PubMedBERT`** embeddings for `GORetrieval` and `GOXML`. | Combined classic + biomedical LM |
| **Level-2 Meta-Model** | Ranking Ensemble | **Learning-to-Rank (LTR)** model (following `GOLabeler`/`NetGO` lineage) taking component prediction scores **plus a 20-dimensional species one-hot vector**. | Inherited + **20-dim species vector** |

### 5.5 Key Engineering & Ablation Findings from `GOCurator`

- **Why `ESM-1b` beat `ESM2` and `ProtT5` (and their concat!):** They tested `ESM2`, `ProtT5`, and concatenating all three (`ESM-1b + ESM2 + ProtT5`) inside the `LR-ESM` component. Standalone differences were tiny, **but `ESM-1b` produced the strongest final *ensemble* score** when fused into `GOCurator` — a textbook reminder that ensemble diversity matters more than standalone CV!
- **The `Net-KNN` Species-Gating Discovery (Biggest Architectural Fix):** Intuitively, adding PPI networks (`Net-KNN`) to `GOCurator` **actually hurt** overall score! Knowing from their prior `NetGO` research that `Net-KNN` is a powerhouse on `BPO` and `CCO`, they hypothesized it was poisoning predictions for **under-studied species** with sparse PPI graphs. By keeping `Net-KNN` predictions *only* for the **top 15 best-annotated species**, it flipped from a net negative to a net positive.
- **80/20 takeaway ("90% of final score"):** In Section A7, the winners explicitly state that **simply adding ONE textual *or* structural component into `NetGO 3.0` achieves ~90% of the final performance.**

### 5.6 Compute, Runtime & Published Code Caveats

Reported execution times on ZhuLab's multi-server cluster (`1st_place_solution.md`, Section A8):
- **Feature extraction (`InterProScan` + `ESM-1b`):** **1–2 days** (dominated by `InterProScan`).
- **Component training (parallelized across servers):** **~10–15 hours per component method**.
- **LTR ensemble training:** **<50 minutes**.
- **Inference on CAFA 5 test superset (~141,864 proteins):** **~2 hours** (component predictions) + **~1.5 hours** (LTR ensemble) = **~3.5 hours total**.

> [!WARNING]
> **Caveat on published 1st-place Kaggle code:** Inspecting [`1st_place_kernel/esm1b.ipynb`](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/1st_place_kernel/esm1b.ipynb) statically reveals that it is **NOT** the reproducible training code — it is a 2-cell submission wrapper loading a precomputed private file (`/kaggle/input/real-pugo-mf/mf_pugo2.txt`) and saving `submission.tsv` (and `kernel-metadata.json` lists 92 empty `""` entries for stripped private datasets). The comments in Cell 1 reveal their internal experiment progression tags:
> - `#f-ng3-20sp-mem-xml-rer-esmrank-fold-text-miss-anno 0.64043 with annotationfinal-ng3-20sp-net-tran15sp`
> - `#f-ng3-20sp-mem-xml-rer2-fold-mf-esmrer-bpcc-anno 0.64860 with annotation`
>
> Notice how those internal tag names corroborate every piece of their writeup: `ng3` (NetGO 3.0), `20sp` (20-dim species vector), `mem` (`LR-MEM`), `xml` (`GOXML`), `rer`/`rer2` (`GORetrieval` v1/v2 reranker), `fold` (`FoldSeek-KNN`), `esmrank`/`esmrer` (ESM reranking), `net-tran15sp` (top-15 species `Net-KNN` filter!), and `anno` (external annotations). Exact hyperparameters for the LTR model, `GOXML`, `GORetrieval`, and exact component CV scores (referenced as "Figure 1", not included in the scraped text) are **not** present in the pulled local files.

---

## 6. Other Top Solutions, What Did Not Work & Comparative Perspective

### 6.1 Comparative Table: Top Solutions & Key Community Approaches

*(Private LB scores from [`leaderboard.csv`](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/leaderboard.csv); writeups from [`community_solutions_and_findings.json`](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/community_solutions_and_findings.json). Note carefully where teams reported pre-finalization **Public** LB scores.)*

| Rank / Team | Final Private LB | Model Families & Modalities | Validation Strategy | Signature Trick / Insight |
| :--- | :---: | :--- | :--- | :--- |
| **1st — `GOCurator`** (ZhuLab, Fudan U.) | **0.61623** | `NetGO 3.0` (`PSI-BLAST`, `LR-Interpro`, `LR-ESM1b`, gated `Net-KNN`) + `LR-MEM` + `FoldSeek-KNN` + `GOXML` (`AttentionXML`+`PubMedBERT`) + `GORetrieval` | **1,000-protein species-matched val** (matching 90 test species) | Multi-modal fusion (esp. **literature + 3D structure**) + **top-15 species gating on `Net-KNN`** + **20-dim species LTR stacker** |
| **2nd — `U900`** (`Btbpanda`, Public 5th) | **0.58240** *(preprint: `2412.04529`)* | **`Py-Boost` GPU GBDT** (4.5k outputs: 3000/1000/500, ~1.5h/fold on V100) + **13k-output LogReg** + **Keras/Torch NNs** on T5 & T5+ESM2 + 30-taxon one-hot | **5-fold random CV** (other CVs gave worse LB) | **Conditional DAG target masking** (`NaN` if no parent=1, reconstruct via independent-parent rule!) + **GCN stacker** (shuffled-model TTA!) + electronic GOA codes as features (~30% become experimental) + min/max DAG post-proc |
| **3rd — `tito`** | **0.57276** | **Neural Networks** on `T5`, `ESM2-t36`, `ESM2-t48` + 90-taxon one-hot | **Temporal split** (latest UniProtKB exp. annotations *not* in Nov 2022 train!) | Encoded **11 non-experimental GOA evidence codes** as `(batch, 11, num_GT_labels)` tensor processed by **`1D-CNN (kernel_size=1)`**! |
| **4th — `Synthetic Goose`** (`ZMC`, Public 10th) | **0.56245** *(~0.62 PL w/ public blend; preprint: `PROTGOAT`)* | **Keras Dense MLP** (BatchNorm + Dropout, Adam `lr=3e-4`) on `Prot-T5` + `ESM2` + `Ankh` + binary taxon matrix + **TF-IDF of paper abstracts** | **5-fold random KFold** | Top **1500 BPO / 800 CCO / 800 MFO** sorted by **`IA × frequency`**; **`IA` passed as `class_weight` in BCE loss**. First Kaggle ever for two molecular biologists! Adding text abstracts jumped PL `0.55 → 0.58`. |
| **5th — `hfm7zc`** (Zhang-Freddolino Lab, U. Mich.) | **0.56171** *(vs. `zcx` 8th: `0.55539`)* | **`StarFunc`**: `BLASTp` (bit-score×identity) + `Foldseek` & `TM-align` (AlphaFold2/BioLiP2) + `STRING` PPI + `Pfam` LR + `SPROF-GO` + Naïve prior → **3× Random Forests (4,000 trees)** | Independent **UniProt-GOA 2023-05-18** temporal test set | Non-exp GOA scored as `1 - error_rate(code)` (always dropping `IBA`). Sequence alone gave **98.7%** of score! Controlled test proved **keeping `GO:0005515` ("protein binding")** added **+0.00632**! |
| **6th — `Evans`** (Freddolino Lab, U. Mich.) | **0.56076** | **`InterLabelGO`**: Feedforward NN on **last 3 layers of ESM** + `BLASTp`/`DIAMOND` (bitscore×identity), linear blend | **5-fold random CV** (3 aspects × 5 folds) | **`IA`-weighted Soft F1 loss** (protein-level & term-level) **× ZLPR rank loss** (multiplicative)! Trained all 15 models in **~60 min on 1× RTX 4090**. |
| **9th — `jcerpent` et al.** | *(top 10; Public ~0.605 single / 0.597 prop.)* | Skip-connected **FFNN** (each dense layer concatenated to head) on `Prot-T5` + `ESM2` + taxonomy + QuickGO; merged `SPROF-GO` + `QuickGO` (top 45/aspect) | **10-fold CV** + seed ensembling | Ensembling models trained on **varying target counts (2000–3500, step 500)** + leaf-to-root max propagation. |
| **13th (Public LB) — `Antonina Dolgorukova` & `ogurtsov`** | *(Public 13th; Private not listed in JSON)* | **6 MLPs** (Torch, TF, R; AdamW + OneCycleLR) on Z-scored **`ESM2-3B`**; top 500 or BP>250 / MF,CC>50; averaged w/ non-exp GO annotations | **10-fold random CV** (per-aspect proteins) | **Taxon-constraint filtering** (drop biologically impossible GO terms for a given species) + top-450 + rare (>0.5) filter. No blending of public submission TSVs! |
| **Public 9th → Private 331st — `ISAKA Tsuyoshi`** | *(Huge drop!)* | **Tabular ML:** MLPs + 1D-CNN + kNN on `ESM2`+`T5`+`ProtBERT`+`SGT`, BioPython physicochemical props, Levenshtein dist, t-SNE/UMAP, UniProt time features; **no QuickGO/homology** | **Multi-label Stratified KFold** (`k=4, 5, 6` averaged: +0.03–0.04 CV!) | Textbook `lish-moa` tabular pipeline. **Cautionary tale:** Adversarial val MLP AUC was `0.5` (LGBM/XGB `<0.2`!), leading to random-like CV — completely blind to prospective/external-evidence gap! |
| **Community — `Dmitriy Ershov`** (`435042`) | *(0.58 Public, No QuickGO)* | Ridge (3100 classes) + PyTorch FCNN / ResFCNN / ResCNN (3-head & single-head) on `T5` + `ESM2-650M` + BioPython; **K-means label clustering** | `MultilabelStratifiedKFold` (4/5/6 folds) | Custom **`SampledF1Loss`** (random 20–80% subset of targets per batch → faster + gradient diversity) + **top-50 cap per protein**! |
| **Community — `Marina Pominova`** (`433900`) | *(0.601 Public w/ GOA)* | **`DeepGOZero`-inspired**: GO terms embedded as $n$-D balls with attention mapping + `T5` + learned embeddings for top 48 species | Single split | **Reliability-weighted GOA augmentation** (exp=`1.0`, comp=`0.4`) jumped `0.537 → 0.560` LB before any test-time GOA merge (`0.601`). |

### 6.2 What Did NOT Work (Negative Experiments Log)

Negative results reported across top solutions and community posts are remarkably consistent:

| Idea Tested | Reported By | Outcome & Why It Failed |
| :--- | :--- | :--- |
| **Unfiltered `Net-KNN` (PPI network)** | 1st (`GOCurator`) | **Hurt** ensemble score on sparse/under-studied species with few PPI annotations. *Fix:* Gate strictly to top 15 species. |
| **Concatenating `ESM2` + `ProtT5` + `ESM-1b`** | 1st (`GOCurator`) | Little standalone gain over `ESM-1b` alone; **`ESM-1b` alone gave the best ensemble**. |
| **`ProtBERT` embeddings** | 4th (`ZMC`), Public 9th (`ISAKA`), Ershov (`435042`) | Consistently much weaker than `T5`/`ESM2`; concatenating raw `ProtBERT` *lowered* scores (lower info density — compressing to 3-d via UMAP helped `ISAKA`). |
| **`STRING` PPI database (raw/ungated)** | 4th (`ZMC`), Darek Kłeczek (`433777`) | Did not help final model (echoes `GOCurator`'s finding about sparse species coverage!). |
| **Hierarchy-aware loss (NeurIPS 2020) & `Anc2Vec` GO embeddings** | 4th (`ZMC`), Darek Kłeczek (`433777`) | Failed to beat standard `IA`-weighted BCE on `MLP`s. |
| **CLIP-style contrastive learning (MNRL) & PFresGO-style joint Seq+GO Transformer** | Darek Kłeczek (`433777`) | MNRL failed to converge cleanly (hard to guarantee positives are only on the diagonal inside hierarchical labels). Joint Transformer topped out at **0.48 CV / 0.44 LB** and degraded with further tweaks. |
| **`ESM2-3B` over `ESM2-650M`** | Ershov (`435042`) | Higher overfitting (larger embedding dimension vs. limited labeled positives per term). |
| **K-mers, tSVD on embeddings/labels, BCE/Focal vs. F1 loss, Lion/Sophia optimizers, term-count regression, metamodel stacking** | Ershov (`435042`) | All underperformed F1-optimized NNs + simple blending + fixed top-50 cap. (Note: `ZMC` also saw `Ridge` occasionally beat underfit NNs!) |
| **CNNs on pooled embeddings, nested-CV pseudo-labels, OOF replacement for train–test overlap** | 9th (`jcerpent`) | CNNs performed poorly (1D convs make little inductive sense over unordered mean-pooled embedding dims); overlap tricks failed to beat simple ensemble. |
| **`DART` booster in LightGBM** | 5th (`hfm7zc`) | Underperformed standard GBDT (1,000 trees) and Random Forest (4,000 trees). |
| **`IBA` evidence code annotations** | 5th (`hfm7zc`) | Always excluded due to documented higher error rate in UniProt-GOA (Wei et al., 2020). |
| **LightGBM/XGBoost for adversarial validation on embeddings** | Public 9th (`ISAKA`) | Produced buggy/degenerate AUCs `<0.2` (likely artifact), whereas MLP gave `0.5` — which still hid the prospective temporal shift. |
| **Public `SPROF-GO` / `QuickGO` max-merge heuristics (`merge-datasets.ipynb`, `best-stack-and-leak.ipynb`)** | Reference kernels | Simple `max(score)` merging of uncalibrated files + hardcoding `QuickGO` scores to `1.0` + `top=35`/branch (`best-stack-and-leak.ipynb` literally named itself `leak`) overfit the ~60-protein Public LB and violated probability calibration. |

### 6.3 Key Community Baselines & Reference Kernels

- **`SPROF-GO` baseline (`mtinti`, topic `417561`):** Pre-trained academic deep learning + homology label-diffusion tool run on Colab (truncating sequences >2,000 aa) gave a strong standalone **0.50148** score and became the backbone of dozens of public blends.
- **`ProFun` (`SamusRam`, [`blastp-sprof-go.ipynb`](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/reference_kernels/blastp-sprof-go.ipynb), [`leveraging-foldseek.ipynb`](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/reference_kernels/leveraging-foldseek.ipynb)):** Open-source BLASTp (`n_neighbours=5`, `e_threshold=0.0001`, ~3h on 56 CPUs offline) and FoldSeek (`AlphaFold2` DB structures, hit an OpenMP/MMseqs2 bug on Kaggle) kNN libraries that introduced Kaggle generalists to real bioinformatics search tools.
- **`validate-ridge.ipynb` (`sergeifironov`):** Crucial engineering contribution embedding the full official `CAFA-evaluator` metric locally for proper `wFmax` validation (testing `Ridge(alpha=1.0)` on top-300 labels over `T5` embeddings).
- **Metric / Modeling Gems from the Field:**
  - `6th (Evans)`'s **`IA`-weighted Soft F1 × ZLPR rank loss** ran all 15 models in **60 minutes on 1 consumer RTX 4090** — arguably the best compute-to-performance ratio in the entire competition!
  - `2nd (Btbpanda)`'s **`Py-Boost` GPU multi-output GBDT** proved trees *can* compete at **4,500 outputs** when using GPU sketch/multi-output optimizations (~1.5h/fold on V100) — **and beat every pure PLM neural net on the Private LB**.
  - `3rd (tito)`'s **1D-CNN (`kernel_size=1`) over 11 non-experimental GOA evidence codes** is a super clean, principled way to let a neural network learn exact reliability weights per evidence code!

---

## 7. Key Takeaways & Local Source Artifacts

### 7.1 Actionable Takeaways for Future Competitions (Especially Scientific / Prospective ML)

1. **Modality diversity crushes model-tweaking on one modality:** The difference between 2nd and 6th place (all largely embedding/homology/GOA variations) was `0.02164`; 1st place jumped **`+0.03383`** above 2nd by adding **3D structure (`FoldSeek-KNN`) + biomedical literature/text (`PubMedBERT`, `GOXML`, `GORetrieval`)**. Always ask: *what orthogonal measurement of the same entity exists outside the provided file?*
2. **In prospective/future-data tasks, align validation with *both* time and entity distribution:** Random K-Fold + Public LB chasing caused severe shakeups (`Public 9th → Private 331st`). Match the test **species/entity mix** (1st place) AND/OR mimic the **temporal annotation freeze** (3rd place `tito`, 5th place `hfm7zc`).
3. **Never drop a domain feature globally before testing subgroup gating:** `Net-KNN` hurt overall until gated to the **top 15 data-rich species** (1st place). Whenever a graph/network feature is sparse for tail entities, **condition on entity degree/support** — and pass entity metadata (like a 20-dim species one-hot) into your stacker.
4. **Separate "noisy/electronic labels" into *features*, not ground truth:** Across 2nd, 3rd, 5th, and `DeepGOZero`, feeding non-experimental `IEA`/GOA evidence codes as structured input features (or reliability-weighted priors `1 - error_rate`) consistently outperformed either discarding them or blindly merging them at `p=1.0`.
5. **Optimize the *metric's* weighting & structure directly:** Standard unweighted BCE wastes capacity on `IA = 0` or easy frequent terms. `IA`-weighted BCE (4th), `IA`-weighted Soft F1 × ZLPR rank loss (6th), `SampledF1Loss` (Ershov), conditional DAG masking (2nd), and conditioning specialist models on proteins possessing that subontology (2nd, 13th) all directly target `wFmax`.
6. **Audit ambiguous evaluation policies explicitly (don't guess):** `hfm7zc` literally used their **2nd final submission slot** to hedge the `GO:0005515` ("protein binding") policy — a disciplined Kaggle move worth **+0.00632** (8th → 5th).
7. **Always inspect & deduplicate raw identifiers and respect graph edge direction:** Catching the single duplicate `A0A1D6E0S8`, reversing GO DAG edges (`is_a`/`part_of` only, never `has_part`/`regulates`), and propagating upward (`mode='max'`) prevent silent bugs.

---

### 7.2 Complete Local Source Artifacts Index

All primary evidence used in this report (clickable `file://` links):

**Core Metadata & Pages**
- [README.md](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/README.md)
- [competition_metadata.csv](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/competition_metadata.csv)
- [files.csv](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/files.csv)
- [leaderboard.csv](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/leaderboard.csv)
- [top_kernels.csv](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/top_kernels.csv)
- [discussion_topics.csv](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/discussion_topics.csv) · [page 2](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/discussion_topics_p2.csv) · [page 3](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/discussion_topics_p3.csv)
- [pages/description.md](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/pages/description.md)
- [pages/evaluation.md](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/pages/evaluation.md)
- [pages/data-description.md](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/pages/data-description.md)
- [pages/cafa.md](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/pages/cafa.md)
- [pages/timeline.md](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/pages/timeline.md)
- [pages/prizes.md](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/pages/prizes.md)
- [pages/resources.md](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/pages/resources.md)
- [pages/code-requirements.md](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/pages/code-requirements.md)
- [pages/rules.md](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/pages/rules.md)

**Solutions, Discussions & 1st Place Kernel**
- [1st_place_solution.md](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/1st_place_solution.md)
- [1st_place_solution_topic.json](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/1st_place_solution_topic.json)
- [1st_place_kernel/esm1b.ipynb](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/1st_place_kernel/esm1b.ipynb)
- [1st_place_kernel/kernel-metadata.json](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/1st_place_kernel/kernel-metadata.json)
- [host_and_key_discussions.json](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/host_and_key_discussions.json)
- [community_solutions_and_findings.json](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/community_solutions_and_findings.json)

**Pulled Reference Notebooks (Statically Inspected Without Execution)**
- [submitting-to-the-cafa-competition.ipynb](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/reference_kernels/submitting-to-the-cafa-competition.ipynb)
- [cafa5-train-test-supp-eda.irnb](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/reference_kernels/cafa5-train-test-supp-eda.irnb)
- [cafa5-train-set-go-terms-eda.irnb](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/reference_kernels/cafa5-train-set-go-terms-eda.irnb)
- [duplicates-train-test.ipynb](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/reference_kernels/duplicates-train-test.ipynb)
- [validate-ridge.ipynb](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/reference_kernels/validate-ridge.ipynb)
- [blastp-sprof-go.ipynb](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/reference_kernels/blastp-sprof-go.ipynb)
- [leveraging-foldseek.ipynb](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/reference_kernels/leveraging-foldseek.ipynb)
- [foldseek-blastp-ensemble.ipynb](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/reference_kernels/foldseek-blastp-ensemble.ipynb)
- [cafa-5-t5-embeds-ensemble.ipynb](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/reference_kernels/cafa-5-t5-embeds-ensemble.ipynb)
- [merge-datasets.ipynb](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/reference_kernels/merge-datasets.ipynb)
- [best-stack-and-leak.ipynb](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/reference_kernels/best-stack-and-leak.ipynb)
- [reference_kernels/kernel-metadata.json](file:///home/somesh/git_repos/protien_analysis/cafa_5_protein_function_prediction/competition_details/reference_kernels/kernel-metadata.json)
