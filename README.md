# MSc Dissertation: Cross-Project Software Defect Prediction

El Mehdi Bahri, MSc Computer Science, Ulster University (London)

**Live demo:** https://cross-project-defect-prediction.streamlit.app

## Folder map

| Folder | Contents |
|---|---|
| `Literature Review ... .docx` | Literature review draft |
| `data/raw/1_NASA_PROMISE` | Cleaned NASA MDP (D', D''), raw NASA, PROMISE CK metrics |
| `data/raw/2_ApacheJIT` | ApacheJIT commits, labels, 14 Kamei change metrics, official splits |
| `data/raw/3_JIT-Defects4J` | JIT-Defects4J (manually checked labels, code diffs) |
| `data/raw/_zips` | Original downloads (backup) |
| `data/processed/apachejit_with_code` | ApacheJIT + commit messages + code changes for all 106,674 commits (14 parquet parts; load the folder) |
| `scripts/extract_diffs.py` | Script that pulled the code changes from GitHub |
| `src/cpdp.py` | Step 1 methods: baselines, Naive, LogStd, NN-filter, TCA+, metrics, statistics |
| `src/jit_cpdp.py` | Step 2: time-aware leave-one-project-out on ApacheJIT (expert metrics) |
| `src/semantic.py` | Step 3: CodeBERT input text, expert vs semantic vs fused experiment |
| `src/explain.py` | Step 4a: SHAP consistency of risk factors across projects |
| `src/validate.py` | Step 5: JIT-Defects4J loading, cross-dataset validation |
| `notebooks/01_cpdp_baseline_nasa_promise.ipynb` | Step 1 experiment and findings |
| `notebooks/02_jit_cpdp_apachejit_metrics.ipynb` | Step 2 experiment and findings |
| `notebooks/03a_codebert_embeddings_COLAB.ipynb` | Step 3a: compute CodeBERT embeddings on Google Colab (GPU) |
| `notebooks/03b_semantic_features_analysis.ipynb` | Step 3b: expert vs CodeBERT vs fused, run locally |
| `notebooks/04_domain_adaptation_and_shap.ipynb` | Step 4: SHAP (RQ4) and domain-adversarial training (RQ3) |
| `notebooks/05_validation_jit_defects4j.ipynb` | Step 5: validation on hand-checked labels |
| `scripts/colab/` | The exact scripts run on Google Colab for Steps 3 and 4b |
| `app/` | Interactive Streamlit demo (see below) |
| `results/step1` to `results/step5` | Result tables (CSV) and figures (PNG) |

## Data in this repository

- `data/processed/apachejit_with_code/` (209 MB, included): ApacheJIT with the commit message and code change of all 106,674 commits, built by `scripts/extract_diffs.py`.
- `data/raw/` (not included, 260 MB): the original public datasets. Download links and file descriptions are in `data/raw/README.md`.

Load the processed ApacheJIT data:

```python
import pandas as pd, glob
df = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob("data/processed/apachejit_with_code/part-*.parquet")))
```

## Plan

| Step | Research question | Data | Status |
|---|---|---|---|
| 1 | RQ1: classic CPDP methods versus simple baselines | NASA, PROMISE | Done |
| 2 | Expert-metric CPDP at commit level (time-aware leave-one-project-out) | ApacheJIT | Done |
| 3 | RQ2: CodeBERT semantic features, alone and fused with metrics | ApacheJIT + code | Done (negative result) |
| 4 | RQ3/RQ4: domain adaptation; SHAP consistency across projects | ApacheJIT + code | Done |
| 5 | Validation on manually checked labels | JIT-Defects4J | Done |
| + | Interactive demo app | ApacheJIT | Done |
| 6 | Write-up | | |

## Running Step 1

Requirements (Anaconda already has most of them): `pip install pandas numpy scipy scikit-learn matplotlib pyarrow`

Open `notebooks/01_cpdp_baseline_nasa_promise.ipynb` and run all cells. By default it loads the saved results in `results/step1`. Set `RUN_EXPERIMENTS = True` to recompute everything (about 30–60 minutes on a laptop).

## Data note: Hadoop labels in ApacheJIT

All commits labelled `apache/hadoop` are clean; all bug-inducing Hadoop commits are labelled `apache/hadoop-hdfs` or `apache/hadoop-mapreduce`. From Step 2 on, the three are merged into one project, `hadoop` (16,192 commits, 18.9% buggy). See `src/jit_cpdp.py`.

## CodeBERT embeddings

Computed on Google Colab (T4 GPU, about 13 minutes) on 29 November 2026 and stored in Google Drive at `MyDrive/dissertation/codebert_embeddings/` (`codebert_mean.npy`, 106,674 × 768, float16; `commit_ids.csv`). Download them into `data/processed/codebert_embeddings/` only if you want to recompute Step 3 locally.

## Demo app

```
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

It opens in your browser. Pages: **Commit risk checker** (pick a real commit, see its risk score, a SHAP explanation and a what-if panel), **Results explorer** (Steps 1–5) and **About**. The models in `app/assets/` are rebuilt with `python scripts/build_app_assets.py`. To put it online for free, push the folder to GitHub and deploy `app/streamlit_app.py` on Streamlit Community Cloud.
