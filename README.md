# MSc Dissertation: Cross-Project Software Defect Prediction

El Mehdi Bahri (B01059379), MSc Computer Science, Ulster University (London) · COM748 Masters Project 2026–27

**Live demo:** https://cross-project-defect-prediction.streamlit.app (it may take a minute to wake up)

This repository holds the code, data, notebooks and results behind the dissertation *Cross-Project Software Defect Prediction at Commit Level: Normalised Change Metrics Versus Semantic Features and Domain Adaptation*.

## What the project found

New projects have no defect history, so a defect model has to be trained on other projects. Under a time-aware leave-one-project-out protocol:

| Question | Answer |
|---|---|
| RQ1: Do classic CPDP methods beat a size baseline at file level (NASA, PROMISE)? | No. None beat ranking by size on AUC; TCA+ was significantly worse. |
| Commit level (ApacheJIT, 13 projects) | A log-standardised Random Forest trained on other projects reached AUC 0.830, above within-project training (0.811, p = 0.005). |
| RQ2: Do frozen CodeBERT features help? | No. Alone 0.69; fused with expert metrics, no significant change. |
| RQ3: Does domain-adversarial training (DANN) help? | No significant gain on any feature set. |
| RQ4: Are the risk factors stable across projects (SHAP)? | Yes (mean Spearman ρ = 0.978), led by lines added, fix status and files changed. |
| Validation on hand-checked labels (JIT-Defects4J, 20 projects) | Same ordering (0.766 vs 0.708); an ApacheJIT-only model reached 0.762. |

## Quick start

```bash
git clone https://github.com/elmehdibahri/cross-project-defect-prediction
cd cross-project-defect-prediction
pip install -r requirements.txt
python scripts/setup_data.py        # unpacks the three original datasets into data/raw/
jupyter notebook notebooks/         # open any notebook and run all cells
```

Every notebook loads the saved results in `results/` by default, so it runs in seconds and shows the tables and figures used in the report. Set `RUN_EXPERIMENTS = True` (`RUN_SHAP = True` in notebook 04) at the top of a notebook to recompute from the data.

## Reproducing each step

| Step | Research question | Notebook | Command-line alternative | Runs on |
|---|---|---|---|---|
| 1 | RQ1: classic CPDP vs baselines (NASA, PROMISE) | `01_cpdp_baseline_nasa_promise.ipynb` | `python scripts/run_step1.py data/raw/1_NASA_PROMISE results/step1` | Laptop, 30–60 min |
| 2 | Commit-level CPDP, expert metrics (ApacheJIT) | `02_jit_cpdp_apachejit_metrics.ipynb` | `python scripts/run_step2.py data/processed/apachejit_with_code results/step2` | Laptop |
| 3a | CodeBERT embeddings | `03a_codebert_embeddings_COLAB.ipynb` | – | Google Colab T4 GPU, about 13 min |
| 3b | RQ2: expert vs semantic vs fused | `03b_semantic_features_analysis.ipynb` | `scripts/colab/step3_semantic_models.py` | Laptop or Colab |
| 4 | RQ4: SHAP; RQ3: DANN | `04_domain_adaptation_and_shap.ipynb` | `python scripts/run_step4a.py data/processed/apachejit_with_code results/step4`; DANN: `scripts/colab/step4_dann.py` | Laptop (SHAP), Colab (DANN) |
| 5 | Validation on JIT-Defects4J | `05_validation_jit_defects4j.ipynb` | `python scripts/run_step5.py data/processed/apachejit_with_code data/raw/3_JIT-Defects4J results/step5` | Laptop |

Random seeds are fixed in the code. Result tables (CSV) and figures (PNG) for every step are in `results/step1` to `results/step5`.

## Data in this repository

| Path | Contents | Size |
|---|---|---|
| `data/raw/_zips/` | The three original public datasets, exactly as downloaded (NASA/PROMISE, ApacheJIT, JIT-Defects4J). Unpack with `python scripts/setup_data.py`. | 48 MB |
| `data/raw/README.md` | What each file is, how to load it, and the original source of each dataset | – |
| `data/processed/apachejit_with_code/` | ApacheJIT with the commit message and code change of all 106,674 commits (14 parquet parts), built by `scripts/extract_diffs.py` | 209 MB |

Load the processed ApacheJIT data:

```python
import pandas as pd, glob
df = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob("data/processed/apachejit_with_code/part-*.parquet")))
```

**Not included:** the CodeBERT embeddings (106,674 × 768, about 160 MB) are larger than GitHub's 100 MB file limit. They are only needed to recompute Step 3. Regenerate them with `notebooks/03a_codebert_embeddings_COLAB.ipynb` (about 13 minutes on a free Colab T4 GPU) and place `codebert_mean.npy` and `commit_ids.csv` in `data/processed/codebert_embeddings/`. All Step 3 outputs are already in `results/step3`.

### Data note: Hadoop labels in ApacheJIT

All commits labelled `apache/hadoop` are clean; all bug-inducing Hadoop commits are labelled `apache/hadoop-hdfs` or `apache/hadoop-mapreduce`. From Step 2 on, the three are merged into one project, `hadoop` (16,192 commits, 18.9% bug-inducing). See `src/jit_cpdp.py`.

## Folder map

| Path | Contents |
|---|---|
| `src/cpdp.py` | Step 1 methods: baselines, Naive, LogStd, NN filter, TCA+, metrics, statistics |
| `src/jit_cpdp.py` | Step 2: time-aware leave-one-project-out on ApacheJIT (expert metrics) |
| `src/semantic.py` | Step 3: CodeBERT input text; expert vs semantic vs fused |
| `src/explain.py` | Step 4a: SHAP consistency of risk factors across projects |
| `src/validate.py` | Step 5: JIT-Defects4J loading and cross-dataset validation |
| `scripts/` | Command-line runners, data setup, diff extraction, app asset builder |
| `scripts/colab/` | The exact scripts run on Google Colab for Steps 3 and 4b |
| `notebooks/` | One notebook per step, with the findings written up in each |
| `results/` | All result tables and figures |
| `app/` | Interactive Streamlit demo |

## Demo app

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

Pages: **Commit risk checker** (pick a real commit, see its risk score, a SHAP explanation and a what-if panel), **Results explorer** (Steps 1–5) and **About**. The models in `app/assets/` are rebuilt with `python scripts/build_app_assets.py`. Risk scores describe code changes, not people, and are meant only to help prioritise review.

## Data sources

- NASA MDP (cleaned D′/D″) and PROMISE: M. Shepperd et al., IEEE TSE 2013; M. Jureczko and L. Madeyski, PROMISE 2010 (github.com/klainfo/NASADefectDataset, github.com/klainfo/DefectData)
- ApacheJIT: H. Keshavarz and M. Nagappan, MSR 2022 (github.com/hosseinkshvrz/apachejit)
- JIT-Defects4J: C. Ni et al., ESEC/FSE 2022 (github.com/jacknichao/JIT-Fine)

All datasets are public research data and remain under their original authors' terms; please cite the original papers if you reuse them.
