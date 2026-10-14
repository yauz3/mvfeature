# MVFeature

**Domain-structured multi-view learning for tabular data.**
Train one model per *feature family* (descriptor source, fingerprint type, omics layer, …), add two
*anchor* models (the union of the families and all features), and average their predictions.
MVFeature is scikit-learn compatible and ships the benchmark — with matched-random controls — that
shows when and why this helps.

```python
from mvfeature import DomainViewClassifier, families_by_prefix

families = families_by_prefix(X.columns, {"pocket": "fpocket_", "sequence": "seq_", "network": "net_"})
clf = DomainViewClassifier(families, estimator="cat")      # CatBoost base learner
clf.fit(X_train, y_train)
proba = clf.predict_proba(X_test)[:, 1]
```

## Installation

```bash
pip install git+https://github.com/yauz3/mvfeature.git            # core (numpy, pandas, scikit-learn, networkx)
pip install "mvfeature[boost] @ git+https://github.com/yauz3/mvfeature.git"   # + XGBoost, LightGBM, CatBoost
```

From a clone (development, benchmark):

```bash
git clone https://github.com/yauz3/mvfeature.git
cd mvfeature
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[all]"                                  # + RDKit, Biopython, boosting libraries, pytest
python -m pytest -q
python examples/domain_views_quickstart.py
```

Python ≥ 3.9. Tested with Python 3.13, scikit-learn 1.9, numpy 2.5, pandas 3.0, networkx 3.7,
XGBoost 3.4, LightGBM 4.7, CatBoost 1.2, RDKit 2026.09.

## Usage

### Domain views (recommended)

```python
from mvfeature import DomainViewClassifier, families_by_prefix, families_by_regex

# families: {name: [column names]} — write them by hand or build them from column names
families = families_by_regex(X.columns, {"descriptors": r"^rdkit_", "ecfp": r"^ecfp4_",
                                         "maccs": r"^maccs_"})

clf = DomainViewClassifier(
    families,
    estimator="cat",       # "cat", "rf", "et", "xgb", "lgbm", "hgb", "lr", "rf+et" or any sklearn classifier
    anchors="both",        # + union-of-families model + all-features model ("union", "all", False)
    fusion="mean",         # "mean" | "anchor" | "stacking" | "select" (inner-CV choice)
    tree_budget=500,       # total trees shared by all base models (RF / ET)
    random_state=42, n_jobs=-1,
)
clf.fit(X_train, y_train, groups=protein_ids)   # groups optional (group-aware inner CV)

clf.predict_proba(X_test)
clf.view_summary()          # views, sizes, weights
clf.feature_importances_    # fusion-weighted importances mapped back to the input columns
```

`DomainViewClassifier(..., shuffle=True)` builds the **matched-random control**: every family is replaced
by random features of the same size. Comparing the two tells you whether *your* families carry useful
structure.

### Everything else

`MultiViewClassifier` exposes all view generators, fusions and diagnostics used in the paper:

| `fs_method` | views |
|---|---|
| `"fixed"` | your feature groups (`view_params={"views": families}`); used by `DomainViewClassifier` |
| `"global"` | one model on all features |
| `"selector_ensemble"` / `"selector_multimodel"` | feature selectors (RF, Boruta, ANOVA, mRMR) merged / one view each |
| `"rg_mgfp"` | relevance-guided multi-resolution graph partitioning (optionally `consensus_resamples`) |
| `"spfp"` | Semantic-Preserving Feature Partitioning (Khorshidi et al., 2024), re-implemented |
| `"round_robin"` | round-robin feature-set partitioning |
| `"random_subspace"`, `"random_matched"` | random controls |

Fusions: `mean`, `anchor`, `anchor_cv`, `score_weighted`, `weighted_logloss`, `regularized_weighted`,
`weighted_rank`, `pruned_mean`, `stacking` (meta-model: `meta_estimator="lr" | "rf" | "et" | "cat" | …`),
`select` (every fusion scored by meta-level CV inside the training data). All weights and meta-models are
learnt from out-of-fold predictions of the training set only.

## Benchmark results (paper)

14 independent problems (allosteric pockets, ligand-binding residues for six ligands, multi-omics,
MoleculeNet toxicity/ADME with ~8 600 molecular descriptors), 5 repeats, fixed external test sets,
problem-level Wilcoxon tests. Full tables: [`results/paper_v06/paper_tables.md`](results/paper_v06/paper_tables.md).

| comparison (problems won / 14) | RF | XGBoost | LightGBM | CatBoost |
|---|---|---|---|---|
| domain views + anchors vs tuned single model, same learner | 12 (p = 0.025) | 12 (p = 0.009) | 13 (p = 0.011) | 12 (p = 0.020) |
| domain views vs SPFP | 13 | 12 | 13 | 13 |
| relevance feature selection vs all features | 3 | 2 | 3 | 2 |

- CatBoost-based domain views with anchors had the best average rank of 30 configurations
  (Friedman p < 0.001).
- Domain views beat matched-random groups of the same sizes in the median for every learner
  (significant after Holm correction for RF).
- Generated partitions (relevance graphs, SPFP, round-robin) and complex fusion (stacking, CV selection)
  did not add over the simple domain-view average; feature selection alone did not help.
- Effects are small in absolute terms (≈ +0.005 to +0.02 AP) but consistent across learners;
  no gain was found with ExtraTrees.

Reproduce everything (≈ 1–2 CPU-days, data downloaded automatically):

```bash
nohup bash scripts/reproduce_paper.sh > reproduce.log 2>&1 &
```

Single runs: `python -m mvfeature.benchmarks.run --list-methods`, then e.g.
`python -m mvfeature.benchmarks.run --profile v5 --datasets atp_site --estimators rf et --repeats 5 --out my_results`.

## Repository layout

```
mvfeature/            package
  domain.py           DomainViewClassifier, families_by_prefix / _regex
  core/               MultiViewClassifier, preprocessing, registry
  views/              fixed, relevance graph, SPFP / round-robin, selectors, random controls
  fusion/             late fusion and meta-level (stacking, CV selection)
  benchmarks/         datasets, runner, statistics, reports, paper tables
examples/             quick starts (no downloads)
scripts/              reproduce_paper.sh
results/              paper tables and summaries of the published benchmark
tests/                pytest suite
```

## Citation

See [`CITATION.cff`](CITATION.cff). The article reference will be added on publication.

Related: Ugurlu SY, McDonald D, He S. MEF-AlloSite. *J Cheminform* 16, 116 (2024).

## License

MIT — see [`LICENSE`](LICENSE).
