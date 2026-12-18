# Kaggle Competition Documentation & Analysis Commands Playbook

This document records the exact commands and scripts used to gather all competition metadata, documentation pages, leaderboard data, discussions, reference notebooks, and 1st-place code for `leash-BELKA`—**without downloading multi-gigabyte data files**—along with a parameterized template you can reuse for any future Kaggle competition.

> **Environment Note:** In this workspace, the `kaggle` CLI and Python SDK live in the `p312_kaggle` environment:
> - CLI: `/home/somesh/python_envs/p312_kaggle/bin/kaggle`
> - Python: `/home/somesh/python_envs/p312_kaggle/bin/python`

---

## 1. Reusable Quick-Start Template (Any Competition)

Set your target competition slug and output directory first:

```bash
export COMP_SLUG="leash-BELKA"
export OUT_DIR="./documentation/competition_details"
export KAGGLE_BIN="/home/somesh/python_envs/p312_kaggle/bin/kaggle"
export PY_BIN="/home/somesh/python_envs/p312_kaggle/bin/python"

mkdir -p "$OUT_DIR/pages" "$OUT_DIR/1st_place_kernel" "$OUT_DIR/reference_kernels" "./documentation/analysis"
```

---

## 2. Competition Overview, Files, Leaderboard & Discussions (Kaggle CLI)

### 2.1 Fetch Competition Pages, Metadata, File Sizes, Leaderboard, Topics & Kernels

```bash
# 1. All overview pages (Description, Evaluation, Data Description, Timeline, Prizes, Rules, etc.)
$KAGGLE_BIN competitions pages list -c "$COMP_SLUG" --content --format csv > "$OUT_DIR/pages.csv"

# 2. Data file names & byte sizes (metadata only — does NOT download files)
$KAGGLE_BIN competitions files -c "$COMP_SLUG" --page-size 600 --format csv > "$OUT_DIR/files.csv"
# If files.csv ends with "Next Page Token = <token>", paginate with:
# $KAGGLE_BIN competitions files -c "$COMP_SLUG" --page-size 600 --page-token "<token>" --format csv > "$OUT_DIR/files_2.csv"

# 3. Competition summary metadata (URL, deadline, category, reward, teamCount)
$KAGGLE_BIN competitions list --search "$COMP_SLUG" --csv > "$OUT_DIR/competition_metadata.csv"

# 4. Top 20 leaderboard entries
$KAGGLE_BIN competitions leaderboard -c "$COMP_SLUG" --show --csv > "$OUT_DIR/leaderboard.csv"

# 5. Top discussion topics
$KAGGLE_BIN competitions topics list -c "$COMP_SLUG" --page-size 50 --format csv > "$OUT_DIR/discussion_topics.csv"

# 6. Top 50 public notebooks/kernels by vote count
$KAGGLE_BIN kernels list --competition "$COMP_SLUG" --sort-by voteCount --page-size 50 --csv > "$OUT_DIR/top_kernels.csv"
```

### 2.2 Clean CSVs, Split `pages.csv` into Markdown, and Generate Index `README.md`

Both `discussion_topics.csv` (line 1 `Warning: ...`) and `leaderboard.csv` (line 1 `Next Page Token = ...`) may contain a non-CSV status line at the top. This Python snippet strips those lines, converts every row of `pages.csv` into `./documentation/competition_details/pages/<slug>.md`, and generates `./documentation/competition_details/README.md`:

```bash
python3 - <<'EOF'
import csv, os, re

base = './documentation/competition_details'
pages_dir = os.path.join(base, 'pages')
os.makedirs(pages_dir, exist_ok=True)

# 1. Strip non-CSV header lines if present
for fn, prefix in [('discussion_topics.csv', 'Warning:'), ('leaderboard.csv', 'Next Page Token')]:
    p = os.path.join(base, fn)
    with open(p, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    if lines and lines[0].startswith(prefix):
        with open(p, 'w', encoding='utf-8') as f:
            f.writelines(lines[1:])

# 2. Extract pages.csv into individual markdown files
slug_map = {}
with open(os.path.join(base, 'pages.csv'), newline='', encoding='utf-8') as f:
    for row in csv.DictReader(f):
        name = row['name'].strip()
        content = row['content'].strip()
        slug = re.sub(r'[^a-z0-9]+', '-', name.lower()).strip('-')
        out_path = os.path.join(pages_dir, f'{slug}.md')
        with open(out_path, 'w', encoding='utf-8') as out:
            out.write(f'# {name}\n\n{content}\n')
        slug_map[name] = f'pages/{slug}.md'

# 3. Build README.md from competition_metadata.csv and files.csv
with open(os.path.join(base, 'competition_metadata.csv'), newline='', encoding='utf-8') as f:
    meta = next(csv.DictReader(f))
with open(os.path.join(base, 'files.csv'), newline='', encoding='utf-8') as f:
    files = list(csv.DictReader(f))

def fmt_size(b):
    b = int(b)
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if b < 1024:
            return f'{b:.2f} {unit}' if unit != 'B' else f'{b} B'
        b /= 1024
    return f'{b:.2f} PB'

lines = [
    f"# {meta['ref'].rstrip('/').split('/')[-1]}",
    '',
    f"- **URL**: {meta['ref']}",
    f"- **Category**: {meta['category']}",
    f"- **Reward**: {meta['reward']}",
    f"- **Deadline**: {meta['deadline']}",
    f"- **Teams**: {meta['teamCount']}",
    '',
    '## Competition Pages',
    '',
]
for name, path in slug_map.items():
    lines.append(f'- [{name}]({path})')

lines += [
    '',
    '## Data Files (Metadata Only — Not Downloaded)',
    '',
    '| File | Size | Human Size | Creation Date |',
    '| --- | ---: | ---: | --- |',
]
for frow in files:
    lines.append(f"| `{frow['name']}` | {frow['size']} | {fmt_size(frow['size'])} | {frow['creationDate'].strip()} |")

with open(os.path.join(base, 'README.md'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines) + '\n')
EOF
```

---

## 3. Fetching Full Writeups & Discussion Posts (Kaggle Python SDK)

### Why the Python SDK Is Needed for Writeups / Topics

- `kaggle competitions topics show <comp> <topic_id> --page-size 100 --format json` returns the **comments** and topic metadata (`id`, `title`, `authorName`, `votes`, `postDate`), **but omits the main post body** (`content`).
- In contrast, `kaggle.api.forums_topic_show(<topic_id>)` returns `(topic, comments, ...)` **with the full HTML `topic.content`**, even for Kaggle `/writeups/...` pages (whose underlying topic ID appears in `discussion_topics.csv`).

### 3.1 Exact Command Used for `leash-BELKA` 1st Place Writeup (Topic `519020`)

```bash
# Optional CLI dump (metadata + comments JSON):
$KAGGLE_BIN competitions topics show leash-BELKA 519020 --page-size 100 --format json > "$OUT_DIR/1st_place_solution_topic.json"

# Full writeup body + comments via Python SDK -> Markdown:
$PY_BIN - <<'EOF'
import kaggle, html, re

api = kaggle.api
api.authenticate()
topic, comments, *_ = api.forums_topic_show(519020)

def clean_html(s):
    if not s:
        return ''
    s = re.sub(r'<br\s*/?>', '\n', s)
    s = re.sub(r'</p>\s*<p>', '\n\n', s)
    s = re.sub(r'<li[^>]*>\s*<p>', '- ', s)
    s = re.sub(r'</p>\s*</li>', '\n', s)
    s = re.sub(r'<li[^>]*>', '- ', s)
    s = re.sub(r'</li>', '\n', s)
    s = re.sub(r'<a\s+href="([^"]+)"[^>]*>(.*?)</a>', r'[\2](\1)', s)
    s = re.sub(r'<hr\s*/?>', '\n---\n', s)
    s = re.sub(r'<[^>]+>', '', s)
    return html.unescape(s).strip()

lines = [
    f'# {topic.title}',
    '',
    f'- **Author**: {topic.author_name}',
    f'- **Topic ID**: {topic.id}',
    f'- **Post Date**: {topic.post_date}',
    f'- **Votes**: {topic.votes}',
    f'- **Comment Count**: {topic.comment_count}',
    '',
    '---',
    '',
    clean_html(topic.content),
    '',
    '---',
    '',
    '## Discussion Comments',
    '',
]
for c in comments:
    lines += [f'### {c.author_name} ({c.post_date}, {c.votes} votes)', '', clean_html(c.content), '']

with open('./documentation/competition_details/1st_place_solution.md', 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines))
EOF
```

### 3.2 Fetching Host Announcements & Key Community Threads in Batch

For `leash-BELKA`, we fetched two batches of topic IDs via `api.forums_topic_show(tid)`:
- **Host & Metric/Split Threads** (`host_and_key_discussions.json`):
  - `503232` — *Announcement: Changes to Scoring Metric in the Competition* (Andrew D. Blevins)
  - `518936` — *Closing Thoughts and Future Directions* (Andrew D. Blevins)
  - `491075` — *Welcome to the BELKA competition!* (Andrew D. Blevins)
  - `519801` — *Recap of Competition - Congratulations to the Winners!* (Elizabeth Park)
  - `523779` — *Average precision scores by protein and subgroup* (KirkDCO)
  - `518943` — *How about we share our best private LB results here?* (Yifan Wu)
  - `523644` — *Full Answer Key* (Andrew D. Blevins)
- **Community Solutions & Structural Analyses** (`community_solutions_and_findings.json`):
  - `519133` — *2nd Public/13th Private Solution* (M Sato)
  - `519135` — *988th Place solution (4th on Public) - GNN and domain adaption* (yamu_duck)
  - `518957` — *0.310 Private LB solution [Did not submit]* (AC)
  - `518967` — *What model gives the best score for non-triazines?* (Antonina Dolgorukova)
  - `493294` — *Scaffold Hopping* (chemdatafarmer)
  - `496576` — *The groupings and permutations of the competition data, in terms of building blocks* (Robert Hatch)
  - `501901` — *Score Calibration Problem* (Ruby)

```bash
$PY_BIN - <<'EOF'
import kaggle, html, re, json

api = kaggle.api
api.authenticate()

def clean_html(s):
    if not s:
        return ''
    s = re.sub(r'<br\s*/?>', '\n', s)
    s = re.sub(r'</p>\s*<p>', '\n\n', s)
    s = re.sub(r'<li[^>]*>\s*<p>', '- ', s)
    s = re.sub(r'</p>\s*</li>', '\n', s)
    s = re.sub(r'<li[^>]*>', '- ', s)
    s = re.sub(r'</li>', '\n', s)
    s = re.sub(r'<a\s+href="([^"]+)"[^>]*>(.*?)</a>', r'[\2](\1)', s)
    s = re.sub(r'<[^>]+>', '', s)
    return html.unescape(s).strip()

def fetch_topics(topic_ids, out_file):
    out = {}
    for tid in topic_ids:
        topic, comments, *_ = api.forums_topic_show(tid)
        out[tid] = {
            'title': topic.title,
            'author': topic.author_name,
            'post_date': str(topic.post_date),
            'votes': topic.votes,
            'comment_count': topic.comment_count,
            'content': clean_html(topic.content),
            'top_comments': [
                {'author': c.author_name, 'date': str(c.post_date), 'votes': c.votes, 'content': clean_html(c.content)}
                for c in comments[:10]
            ],
        }
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

fetch_topics([503232, 518936, 491075, 519801, 523779, 518943, 523644],
             './documentation/competition_details/host_and_key_discussions.json')
fetch_topics([519133, 519135, 518957, 518967, 493294, 496576, 501901],
             './documentation/competition_details/community_solutions_and_findings.json')
EOF
```

---

## 4. Pulling Winning Code, Metric Implementation & Reference Notebooks

### 4.1 Find & Pull the Winner's Kernel + Metadata

```bash
# Find kernels published by a specific user in the competition
$KAGGLE_BIN kernels list --user victorshlepov --competition "$COMP_SLUG" --csv

# Pull the notebook (.ipynb) and kernel-metadata.json (includes dataset_sources!)
$KAGGLE_BIN kernels pull victorshlepov/belka2024-1stplacesolution -p "$OUT_DIR/1st_place_kernel" -m
```

### 4.2 Inspect Linked Dataset Files First (Never Download Blindly)

Checking `kernel-metadata.json` revealed `"dataset_sources": ["victorshlepov/belka2024-finalsolution"]`. Always run `kaggle datasets files` first to inspect byte sizes, then download **only** small code/config files with `-f`:

```bash
# List dataset files and sizes (metadata only)
$KAGGLE_BIN datasets files victorshlepov/belka2024-finalsolution --csv
# Output showed: DNA_Labeled_Data.csv (1.27 GB — SKIPPED), belka.py (35.8 KB), vocab.txt (124 B)

# Download only small source/vocab files
$KAGGLE_BIN datasets download victorshlepov/belka2024-finalsolution -f belka.py -p "$OUT_DIR/1st_place_kernel"
$KAGGLE_BIN datasets download victorshlepov/belka2024-finalsolution -f vocab.txt -p "$OUT_DIR/1st_place_kernel"

# Optional metadata checks on post-competition answer/evaluation datasets (NOT downloaded)
$KAGGLE_BIN datasets files kirkdco/leashbio-competition-subs --csv
$KAGGLE_BIN datasets files andrewdblevins/belka-solution-key --csv
```

### 4.3 Pull Official Metric & Reference EDA / Evaluation Notebooks

```bash
# Official competition evaluation metric implementation
$KAGGLE_BIN kernels pull metric/leash-average-map -p "$OUT_DIR/reference_kernels"

# Community EDA, Public LB probing, and subgroup evaluation notebooks
$KAGGLE_BIN kernels pull antoninadolgorukova/belka-reading-and-quick-stats -p "$OUT_DIR/reference_kernels"
$KAGGLE_BIN kernels pull junkoda/unknowns-in-public-test-set -p "$OUT_DIR/reference_kernels"
$KAGGLE_BIN kernels pull kirkdco/precision-by-protein-and-group -p "$OUT_DIR/reference_kernels"
$KAGGLE_BIN kernels pull antoninadolgorukova/belka-score-submissions -p "$OUT_DIR/reference_kernels"
```

---

## 5. Inspecting Notebooks Locally & Generating the Final Report

### 5.1 Inspect Pulled Notebooks (`.ipynb` / `.irnb`) Without Running Them

```bash
python3 - <<'EOF'
import json, glob

for path in sorted(glob.glob('./documentation/competition_details/reference_kernels/*')):
    print('====================================')
    print('FILE:', path)
    with open(path, encoding='utf-8') as f:
        nb = json.load(f)
    for i, c in enumerate(nb.get('cells', [])):
        ctype = c.get('cell_type')
        src = ''.join(c.get('source', []))
        print(f'--- Cell {i} ({ctype}) ---')
        print(src[:1500])
EOF
```

### 5.2 Verify Disk Usage (Confirm No Large Data Files Were Downloaded)

```bash
ls -lh ./documentation/competition_details/ ./documentation/competition_details/pages/ ./documentation/competition_details/1st_place_kernel/ ./documentation/competition_details/reference_kernels/ ./documentation/analysis/
du -sh ./documentation/
```

---

## 6. Checklist for Generating the Final Analysis Report

Once the commands above have populated `./documentation/competition_details/`, synthesize the report at `./documentation/analysis/<competition>_report.md` using:
1. **`pages/*.md` & `competition_metadata.csv`** — Domain context, targets, timeline, prizes, and submission format.
2. **`files.csv` & EDA notebooks (`*quick-stats*`, `*unknowns*`)** — Exact dataset sizes, schema, combinatorial structure, class imbalance, and train/test split proportions.
3. **`host_and_key_discussions.json` & metric notebook (`leash-average-map`)** — Metric mechanics, any mid-competition metric changes, base-rate/calibration issues, and OOD/scaffold-hopping challenges.
4. **`1st_place_solution.md`, `1st_place_kernel/*`, & `community_solutions_and_findings.json`** — Exact architecture, preprocessing, validation split, pre-training/fine-tuning losses, hyperparameters, negative experiments, and comparison against other model families.
