# Datasets: Cross-Project Defect Prediction (MSc dissertation)

Downloaded 3 Nov 2026 from the original authors' public repositories.

## 1_NASA_PROMISE (baseline, research question 1)

| Folder | What it is | Format |
|---|---|---|
| `NASA_cleaned/D'` | NASA MDP with duplicates and inconsistent rows removed (Shepperd et al., 2013). **Use this one.** | .arff |
| `NASA_cleaned/D''` | Stricter cleaning (also removes rows that become duplicates once labels are ignored) | .arff |
| `NASA_original` | Raw NASA MDP, kept only for comparison with older papers | .arff |
| `PROMISE_CK` | Jureczko & Madeyski PROMISE Java projects (ant, camel, jedit, log4j, lucene, poi, xalan, xerces...), 20 CK/OO metrics, `bug` = bug count (defective = bug > 0) | .csv |

Sources: github.com/klainfo/NASADefectDataset, github.com/klainfo/DefectData

Load .arff in Python:
```python
from scipy.io import arff
import pandas as pd
df = pd.DataFrame(arff.loadarff("NASA_cleaned/D'/CM1.arff")[0])
```

## 2_ApacheJIT (main dataset, research questions 2-4)

106,674 commits from Apache projects, 26.5% bug-inducing (SZZ labels).

| File | Use |
|---|---|
| `apachejit_total.csv` | All commits: use this for your own leave-one-project-out splits |
| `apachejit_train.csv`, `apachejit_test_small.csv`, `apachejit_test_large.csv` | The authors' recommended time-ordered splits |
| `apache_metrics_kamei.csv` | The 14 Kamei change metrics per commit |

Columns: `commit_id`, `project`, `buggy` (label), `year`, `author_date`, then the metrics `la, ld, nf, nd, ns, ent, ndev, age, nuc, aexp, arexp, asexp`.

No source code is included: use `commit_id` + `project` to pull each diff from GitHub for the CodeBERT features.

Source: github.com/hosseinkshvrz/apachejit (Keshavarz & Nagappan, MSR 2022)

## 3_JIT-Defects4J (validation on cleaner labels)

27,319 commits from 21 Java projects, ~8.5% defect-inducing, with manually checked line-level labels. Already split into train (16,374) / valid (5,465) / test (5,480).

| File | Contents |
|---|---|
| `features_*.pkl` | pandas DataFrame: commit info, commit message, 14 expert metrics, `is_buggy_commit` label |
| `changes_*.pkl` | List of 4: commit IDs, labels, commit messages, code diffs (added/removed lines). **This is the code you feed to CodeBERT.** |
| `changes_complete_buggy_line_level.pkl` | Which lines in each buggy commit caused the bug |

```python
import pandas as pd
feat = pd.read_pickle("features_train.pkl")
ids, labels, msgs, codes = pd.read_pickle("changes_train.pkl")
```

Source: github.com/jacknichao/JIT-Fine (Ni et al., ESEC/FSE 2022)

## Not included: Defectors (optional Python dataset)

Hosted only on Zenodo (2.2 GB), which this environment can't reach. Download it yourself if you go for the cross-language extension: https://doi.org/10.5281/zenodo.7708984
