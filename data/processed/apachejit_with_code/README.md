# ApacheJIT with code changes

`apachejit_with_code.parquet`: all 106,674 ApacheJIT commits (15 project labels, 26.5% bug-inducing), with their labels and 14 change metrics, plus the commit message and code changes for every commit. Code was found for 100% of commits.

Built on 3 Nov 2026 by cloning each Apache repository from GitHub and running `git log -p -U0` on the ApacheJIT commit IDs. The script used is `extract_diffs.py`, so you can describe the process and reproduce it in your methodology chapter.

## Columns

| Column | Meaning |
|---|---|
| `commit_id`, `project`, `year`, `author_date` | Commit identity and time (use `author_date` for time-ordered splits) |
| `buggy` | **Label**: True = bug-inducing (SZZ) |
| `fix` | Commit is itself a bug fix |
| `la, ld, nf, nd, ns, ent, ndev, age, nuc, aexp, arexp, asexp` | Kamei expert change metrics |
| `commit_message` | Full commit message |
| `changes` | JSON string: list of `{"file", "added": [lines], "deleted": [lines]}` per changed file (blank lines dropped) |
| `n_files_in_diff`, `n_changed_lines_kept`, `n_java_files` | Size helpers |
| `truncated` | True for 410 very large commits cut at 5,000 changed lines |

Lines longer than 500 characters were cut (minified or generated code).

## Load it

```python
import pandas as pd, json
df = pd.read_parquet("apachejit_with_code.parquet")   # pip install pyarrow
ch = json.loads(df.changes[0])
added = [l for f in ch if f["file"].endswith(".java") for l in f["added"]]
```

## Preparing CodeBERT input (the JIT-Fine approach)

CodeBERT reads at most 512 tokens, so most studies use the commit message plus the added and deleted lines, truncated:

```python
def to_text(row):
    ch = json.loads(row.changes)
    add = " ".join(l.strip() for f in ch for l in f["added"])
    rem = " ".join(l.strip() for f in ch for l in f["deleted"])
    return row.commit_message, "[ADD] " + add + " [DEL] " + rem
```

Note: SZZ labels are noisy, so validate your best models on JIT-Defects4J's manually checked labels.
