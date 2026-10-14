# Dataset-level statistics (14 independent problems)

Problems: allosite, atp_site, bace_ext, bbbp, brca, ca_site, clintox, dna_site, hem_site, rna_site, rosmap, sider_hepato, tox21_srmmp, zn_site. Excluded: mfeat. Allosite Test 1/2/3 averaged. Primary metric: group AP (protein-level sets) else AP. Tests across problems: Wilcoxon signed-rank (Holm within learner); TOST equivalence vs CatBoost with margin ±0.01.

## Contrasts

### base learner `cat`

| contrast | A | B | n | wins | losses | median_diff | mean_diff | p_wilcoxon | p_holm | rank_biserial | p_tost | ci90_low | ci90_high |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| domain views vs matched random (naive mean) | `family_views@cat[mean]` | `family_views_shuffled@cat[mean]` | 14 | 9 | 5 | +0.0053 | +0.0078 | 0.078 | 0.235 | 0.543 | – | – | – |
| domain views vs matched random (+anchors) | `family_views_anchor@cat[mean]` | `family_views_shuffled_anchor@cat[mean]` | 14 | 10 | 4 | +0.0064 | +0.0073 | 0.009 | 0.094 | 0.771 | – | – | – |
| domain views vs SPFP (literature FSP) | `family_views@cat[mean]` | `spfp@cat[mean]` | 14 | 13 | 1 | +0.0129 | +0.0130 | 0.011 | 0.107 | 0.752 | – | – | – |
| domain views vs round-robin FSP (+anchors) | `family_views_anchor@cat[mean]` | `rr_views_anchor@cat[mean]` | 14 | 12 | 2 | +0.0052 | +0.0050 | 0.017 | 0.133 | 0.714 | – | – | – |
| domain views vs relevance-selected pool (feature selection) | `family_views@cat[mean]` | `pool_auto@cat` | 14 | 11 | 3 | +0.0095 | +0.0023 | 0.030 | 0.148 | 0.657 | – | – | – |
| SPFP vs matched random | `spfp@cat[mean]` | `family_views_shuffled@cat[mean]` | 14 | 4 | 10 | -0.0134 | -0.0051 | 0.194 | 0.306 | -0.410 | – | – | – |
| domain views (naive mean) vs tuned single model | `family_views@cat[mean]` | `full_tuned@cat` | 14 | 10 | 4 | +0.0070 | +0.0015 | 0.153 | 0.306 | 0.448 | – | – | – |
| domain views (+anchors) vs tuned single model | `family_views_anchor@cat[mean]` | `full_tuned@cat` | 14 | 12 | 2 | +0.0105 | +0.0078 | 0.020 | 0.142 | 0.695 | – | – | – |
| feature selection (pool) vs all features | `pool_auto@cat` | `full@cat` | 14 | 2 | 12 | -0.0055 | -0.0022 | 0.030 | 0.148 | -0.657 | – | – | – |
| SPFP vs tuned single model | `spfp@cat[mean]` | `full_tuned@cat` | 14 | 2 | 12 | -0.0086 | -0.0114 | 0.004 | 0.048 | -0.829 | – | – | – |
| domain views (naive mean) vs tuned XGB | `family_views@cat[mean]` | `full_tuned@xgb` | 14 | 12 | 2 | +0.0280 | +0.0243 | 0.001 | 0.016 | 0.905 | – | – | – |
| domain views (naive mean) vs tuned LGBM | `family_views@cat[mean]` | `full_tuned@lgbm` | 14 | 11 | 3 | +0.0154 | +0.0106 | 0.025 | 0.147 | 0.676 | – | – | – |
| domain views (+anchors) vs tuned XGB | `family_views_anchor@cat[mean]` | `full_tuned@xgb` | 14 | 13 | 1 | +0.0333 | +0.0306 | <0.001 | 0.003 | 0.981 | – | – | – |
| domain views (+anchors) vs tuned LGBM | `family_views_anchor@cat[mean]` | `full_tuned@lgbm` | 14 | 13 | 1 | +0.0227 | +0.0169 | 0.013 | 0.121 | 0.733 | – | – | – |


### base learner `et`

| contrast | A | B | n | wins | losses | median_diff | mean_diff | p_wilcoxon | p_holm | rank_biserial | p_tost | ci90_low | ci90_high |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| domain views vs matched random (naive mean) | `family_views@et[mean]` | `family_views_shuffled@et[mean]` | 14 | 10 | 4 | +0.0052 | +0.0106 | 0.068 | 0.744 | 0.562 | – | – | – |
| domain views vs matched random (+anchors) | `family_views_anchor@et[mean]` | `family_views_shuffled_anchor@et[mean]` | 14 | 10 | 4 | +0.0030 | +0.0090 | 0.042 | 0.544 | 0.619 | – | – | – |
| domain views vs matched random (CV select) | `family_views_anchor@et[select]` | `family_views_shuffled_anchor@et[select]` | 14 | 11 | 3 | +0.0086 | +0.0166 | 0.005 | 0.094 | 0.810 | – | – | – |
| domain views vs SPFP (literature FSP) | `family_views@et[mean]` | `spfp@et[mean]` | 14 | 13 | 1 | +0.0181 | +0.0130 | 0.013 | 0.228 | 0.733 | – | – | – |
| domain views vs round-robin FSP (+anchors) | `family_views_anchor@et[mean]` | `rr_views_anchor@et[mean]` | 14 | 13 | 1 | +0.0065 | +0.0053 | 0.013 | 0.228 | 0.733 | – | – | – |
| domain views vs relevance-selected pool (feature selection) | `family_views@et[mean]` | `pool_auto@et` | 14 | 12 | 2 | +0.0082 | -0.0050 | 0.025 | 0.368 | 0.676 | – | – | – |
| SPFP vs matched random | `spfp@et[mean]` | `family_views_shuffled@et[mean]` | 14 | 3 | 11 | -0.0146 | -0.0025 | 0.025 | 0.368 | -0.676 | – | – | – |
| domain views (naive mean) vs tuned single model | `family_views@et[mean]` | `full_tuned@et` | 14 | 8 | 6 | +0.0046 | -0.0175 | 0.542 | 1.000 | 0.200 | – | – | – |
| domain views (+anchors) vs tuned single model | `family_views_anchor@et[mean]` | `full_tuned@et` | 14 | 9 | 5 | +0.0043 | -0.0151 | 0.241 | 1.000 | 0.371 | – | – | – |
| feature selection (pool) vs all features | `pool_auto@et` | `full@et` | 14 | 2 | 12 | -0.0071 | +0.0046 | 0.058 | 0.696 | -0.581 | – | – | – |
| SPFP vs tuned single model | `spfp@et[mean]` | `full_tuned@et` | 14 | 0 | 14 | -0.0200 | -0.0305 | <0.001 | 0.002 | -1.000 | – | – | – |
| CV fusion selection vs mean | `family_views_anchor@et[select]` | `family_views_anchor@et[mean]` | 14 | 4 | 10 | -0.0035 | +0.0156 | 0.542 | 1.000 | -0.200 | – | – | – |
| consensus graph vs matched random | `rg_consensus_anchor@et[select]` | `rg_consensus_shuffled_anchor@et[select]` | 14 | 10 | 4 | +0.0045 | +0.0025 | 0.068 | 0.744 | 0.562 | – | – | – |
| domain views (naive mean) vs tuned CAT | `family_views@et[mean]` | `full_tuned@cat` | 14 | 11 | 3 | +0.0065 | -0.0194 | 0.268 | 1.000 | 0.352 | 0.668 | -0.0568 | +0.0180 |
| domain views (naive mean) vs tuned XGB | `family_views@et[mean]` | `full_tuned@xgb` | 14 | 10 | 4 | +0.0271 | +0.0033 | 0.173 | 1.000 | 0.429 | – | – | – |
| domain views (naive mean) vs tuned LGBM | `family_views@et[mean]` | `full_tuned@lgbm` | 14 | 11 | 3 | +0.0177 | -0.0103 | 0.153 | 1.000 | 0.448 | – | – | – |
| domain views (+anchors) vs tuned CAT | `family_views_anchor@et[mean]` | `full_tuned@cat` | 14 | 11 | 3 | +0.0101 | -0.0170 | 0.326 | 1.000 | 0.314 | 0.633 | -0.0530 | +0.0189 |
| domain views (+anchors) vs tuned XGB | `family_views_anchor@et[mean]` | `full_tuned@xgb` | 14 | 10 | 4 | +0.0303 | +0.0057 | 0.194 | 1.000 | 0.410 | – | – | – |
| domain views (+anchors) vs tuned LGBM | `family_views_anchor@et[mean]` | `full_tuned@lgbm` | 14 | 11 | 3 | +0.0209 | -0.0079 | 0.194 | 1.000 | 0.410 | – | – | – |


### base learner `lgbm`

| contrast | A | B | n | wins | losses | median_diff | mean_diff | p_wilcoxon | p_holm | rank_biserial | p_tost | ci90_low | ci90_high |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| domain views vs matched random (naive mean) | `family_views@lgbm[mean]` | `family_views_shuffled@lgbm[mean]` | 14 | 8 | 6 | +0.0043 | +0.0062 | 0.542 | 1.000 | 0.200 | – | – | – |
| domain views vs matched random (+anchors) | `family_views_anchor@lgbm[mean]` | `family_views_shuffled_anchor@lgbm[mean]` | 14 | 10 | 4 | +0.0041 | +0.0082 | 0.078 | 0.549 | 0.543 | – | – | – |
| domain views vs SPFP (literature FSP) | `family_views@lgbm[mean]` | `spfp@lgbm[mean]` | 14 | 13 | 1 | +0.0072 | +0.0201 | 0.005 | 0.073 | 0.810 | – | – | – |
| domain views vs round-robin FSP (+anchors) | `family_views_anchor@lgbm[mean]` | `rr_views_anchor@lgbm[mean]` | 14 | 9 | 5 | +0.0026 | +0.0056 | 0.135 | 0.812 | 0.467 | – | – | – |
| domain views vs relevance-selected pool (feature selection) | `family_views@lgbm[mean]` | `pool_auto@lgbm` | 14 | 11 | 3 | +0.0111 | +0.0105 | 0.049 | 0.445 | 0.600 | – | – | – |
| SPFP vs matched random | `spfp@lgbm[mean]` | `family_views_shuffled@lgbm[mean]` | 14 | 3 | 11 | -0.0132 | -0.0139 | 0.020 | 0.223 | -0.695 | – | – | – |
| domain views (naive mean) vs tuned single model | `family_views@lgbm[mean]` | `full_tuned@lgbm` | 14 | 10 | 4 | +0.0048 | +0.0028 | 0.391 | 1.000 | 0.276 | – | – | – |
| domain views (+anchors) vs tuned single model | `family_views_anchor@lgbm[mean]` | `full_tuned@lgbm` | 14 | 13 | 1 | +0.0128 | +0.0115 | 0.011 | 0.129 | 0.752 | – | – | – |
| feature selection (pool) vs all features | `pool_auto@lgbm` | `full@lgbm` | 14 | 3 | 11 | -0.0026 | -0.0050 | 0.049 | 0.445 | -0.600 | – | – | – |
| SPFP vs tuned single model | `spfp@lgbm[mean]` | `full_tuned@lgbm` | 14 | 6 | 8 | -0.0037 | -0.0173 | 0.217 | 1.000 | -0.390 | – | – | – |
| domain views (naive mean) vs tuned CAT | `family_views@lgbm[mean]` | `full_tuned@cat` | 14 | 6 | 8 | -0.0033 | -0.0063 | 0.463 | 1.000 | -0.238 | 0.238 | -0.0152 | +0.0026 |
| domain views (naive mean) vs tuned XGB | `family_views@lgbm[mean]` | `full_tuned@xgb` | 14 | 11 | 3 | +0.0123 | +0.0164 | 0.020 | 0.223 | 0.695 | – | – | – |
| domain views (+anchors) vs tuned CAT | `family_views_anchor@lgbm[mean]` | `full_tuned@cat` | 14 | 6 | 8 | -0.0022 | +0.0024 | 0.670 | 1.000 | 0.143 | 0.102 | -0.0077 | +0.0125 |
| domain views (+anchors) vs tuned XGB | `family_views_anchor@lgbm[mean]` | `full_tuned@xgb` | 14 | 13 | 1 | +0.0205 | +0.0251 | 0.005 | 0.073 | 0.810 | – | – | – |


### base learner `rf`

| contrast | A | B | n | wins | losses | median_diff | mean_diff | p_wilcoxon | p_holm | rank_biserial | p_tost | ci90_low | ci90_high |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| domain views vs matched random (naive mean) | `family_views@rf[mean]` | `family_views_shuffled@rf[mean]` | 14 | 11 | 3 | +0.0116 | +0.0151 | 0.017 | 0.232 | 0.714 | – | – | – |
| domain views vs matched random (+anchors) | `family_views_anchor@rf[mean]` | `family_views_shuffled_anchor@rf[mean]` | 14 | 12 | 2 | +0.0097 | +0.0137 | 0.002 | 0.032 | 0.886 | – | – | – |
| domain views vs matched random (CV select) | `family_views_anchor@rf[select]` | `family_views_shuffled_anchor@rf[select]` | 14 | 13 | 1 | +0.0130 | +0.0231 | 0.003 | 0.055 | 0.848 | – | – | – |
| domain views vs SPFP (literature FSP) | `family_views@rf[mean]` | `spfp@rf[mean]` | 14 | 13 | 1 | +0.0199 | +0.0119 | 0.013 | 0.228 | 0.733 | – | – | – |
| domain views vs round-robin FSP (+anchors) | `family_views_anchor@rf[mean]` | `rr_views_anchor@rf[mean]` | 14 | 13 | 1 | +0.0110 | +0.0079 | 0.013 | 0.228 | 0.733 | – | – | – |
| domain views vs relevance-selected pool (feature selection) | `family_views@rf[mean]` | `pool_auto@rf` | 14 | 12 | 2 | +0.0148 | +0.0055 | 0.020 | 0.263 | 0.695 | – | – | – |
| SPFP vs matched random | `spfp@rf[mean]` | `family_views_shuffled@rf[mean]` | 14 | 2 | 12 | -0.0072 | +0.0033 | 0.058 | 0.580 | -0.581 | – | – | – |
| domain views (naive mean) vs tuned single model | `family_views@rf[mean]` | `full_tuned@rf` | 14 | 12 | 2 | +0.0135 | +0.0034 | 0.042 | 0.461 | 0.619 | – | – | – |
| domain views (+anchors) vs tuned single model | `family_views_anchor@rf[mean]` | `full_tuned@rf` | 14 | 12 | 2 | +0.0127 | +0.0045 | 0.025 | 0.294 | 0.676 | – | – | – |
| feature selection (pool) vs all features | `pool_auto@rf` | `full@rf` | 14 | 3 | 11 | -0.0065 | +0.0040 | 0.194 | 0.969 | -0.410 | – | – | – |
| SPFP vs tuned single model | `spfp@rf[mean]` | `full_tuned@rf` | 14 | 1 | 13 | -0.0080 | -0.0085 | 0.013 | 0.228 | -0.733 | – | – | – |
| CV fusion selection vs mean | `family_views_anchor@rf[select]` | `family_views_anchor@rf[mean]` | 14 | 4 | 10 | -0.0013 | +0.0070 | 0.670 | 1.000 | -0.143 | – | – | – |
| consensus graph vs matched random | `rg_consensus_anchor@rf[select]` | `rg_consensus_shuffled_anchor@rf[select]` | 14 | 8 | 6 | +0.0022 | +0.0032 | 0.502 | 1.000 | 0.219 | – | – | – |
| domain views (naive mean) vs tuned CAT | `family_views@rf[mean]` | `full_tuned@cat` | 14 | 10 | 4 | +0.0085 | -0.0111 | 0.502 | 1.000 | 0.219 | 0.523 | -0.0426 | +0.0205 |
| domain views (naive mean) vs tuned XGB | `family_views@rf[mean]` | `full_tuned@xgb` | 14 | 10 | 4 | +0.0262 | +0.0117 | 0.078 | 0.580 | 0.543 | – | – | – |
| domain views (naive mean) vs tuned LGBM | `family_views@rf[mean]` | `full_tuned@lgbm` | 14 | 10 | 4 | +0.0136 | -0.0020 | 0.119 | 0.713 | 0.486 | – | – | – |
| domain views (+anchors) vs tuned CAT | `family_views_anchor@rf[mean]` | `full_tuned@cat` | 14 | 10 | 4 | +0.0092 | -0.0100 | 0.463 | 1.000 | 0.238 | 0.500 | -0.0408 | +0.0208 |
| domain views (+anchors) vs tuned XGB | `family_views_anchor@rf[mean]` | `full_tuned@xgb` | 14 | 10 | 4 | +0.0279 | +0.0127 | 0.068 | 0.580 | 0.562 | – | – | – |
| domain views (+anchors) vs tuned LGBM | `family_views_anchor@rf[mean]` | `full_tuned@lgbm` | 14 | 10 | 4 | +0.0153 | -0.0009 | 0.058 | 0.580 | 0.581 | – | – | – |


### base learner `xgb`

| contrast | A | B | n | wins | losses | median_diff | mean_diff | p_wilcoxon | p_holm | rank_biserial | p_tost | ci90_low | ci90_high |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| domain views vs matched random (naive mean) | `family_views@xgb[mean]` | `family_views_shuffled@xgb[mean]` | 14 | 7 | 7 | -0.0005 | +0.0049 | 0.626 | 1.000 | 0.162 | – | – | – |
| domain views vs matched random (+anchors) | `family_views_anchor@xgb[mean]` | `family_views_shuffled_anchor@xgb[mean]` | 14 | 9 | 5 | +0.0037 | +0.0070 | 0.173 | 0.863 | 0.429 | – | – | – |
| domain views vs SPFP (literature FSP) | `family_views@xgb[mean]` | `spfp@xgb[mean]` | 14 | 12 | 2 | +0.0166 | +0.0207 | 0.017 | 0.183 | 0.714 | – | – | – |
| domain views vs round-robin FSP (+anchors) | `family_views_anchor@xgb[mean]` | `rr_views_anchor@xgb[mean]` | 14 | 9 | 5 | +0.0068 | +0.0080 | 0.091 | 0.634 | 0.524 | – | – | – |
| domain views vs relevance-selected pool (feature selection) | `family_views@xgb[mean]` | `pool_auto@xgb` | 14 | 12 | 2 | +0.0155 | +0.0214 | 0.013 | 0.161 | 0.733 | – | – | – |
| SPFP vs matched random | `spfp@xgb[mean]` | `family_views_shuffled@xgb[mean]` | 14 | 3 | 11 | -0.0107 | -0.0158 | 0.017 | 0.183 | -0.714 | – | – | – |
| domain views (naive mean) vs tuned single model | `family_views@xgb[mean]` | `full_tuned@xgb` | 14 | 11 | 3 | +0.0073 | +0.0099 | 0.078 | 0.628 | 0.543 | – | – | – |
| domain views (+anchors) vs tuned single model | `family_views_anchor@xgb[mean]` | `full_tuned@xgb` | 14 | 12 | 2 | +0.0174 | +0.0192 | 0.009 | 0.111 | 0.771 | – | – | – |
| feature selection (pool) vs all features | `pool_auto@xgb` | `full@xgb` | 14 | 2 | 12 | -0.0056 | -0.0110 | 0.007 | 0.094 | -0.790 | – | – | – |
| SPFP vs tuned single model | `spfp@xgb[mean]` | `full_tuned@xgb` | 14 | 5 | 9 | -0.0059 | -0.0108 | 0.268 | 1.000 | -0.352 | – | – | – |
| domain views (naive mean) vs tuned CAT | `family_views@xgb[mean]` | `full_tuned@cat` | 14 | 4 | 10 | -0.0094 | -0.0129 | 0.068 | 0.609 | -0.562 | 0.680 | -0.0234 | -0.0023 |
| domain views (naive mean) vs tuned LGBM | `family_views@xgb[mean]` | `full_tuned@lgbm` | 14 | 6 | 8 | -0.0015 | -0.0038 | 1.000 | 1.000 | -0.010 | – | – | – |
| domain views (+anchors) vs tuned CAT | `family_views_anchor@xgb[mean]` | `full_tuned@cat` | 14 | 5 | 9 | -0.0036 | -0.0035 | 0.670 | 1.000 | -0.143 | 0.090 | -0.0116 | +0.0045 |
| domain views (+anchors) vs tuned LGBM | `family_views_anchor@xgb[mean]` | `full_tuned@lgbm` | 14 | 11 | 3 | +0.0087 | +0.0056 | 0.135 | 0.812 | 0.467 | – | – | – |


## Effect of feature grouping per base learner (vs the tuned single model of that learner)

| learner | variant | method_id | n | mean_score | wins_vs_tuned | mean_gain_vs_tuned |
|---|---|---|---|---|---|---|
| cat | tuned single model, all features | `full_tuned@cat` | 14 | 0.527 | – | – |
| cat | single model, all features | `full@cat` | 14 | 0.528 | 10/14 | +0.0015 |
| cat | single model, relevance-selected pool | `pool_auto@cat` | 14 | 0.526 | 2/14 | -0.0007 |
| cat | domain views (naive mean) | `family_views@cat[mean]` | 14 | 0.528 | 10/14 | +0.0015 |
| cat | domain views (+anchors) | `family_views_anchor@cat[mean]` | 14 | 0.535 | 12/14 | +0.0078 |
| cat | matched random views (naive mean) | `family_views_shuffled@cat[mean]` | 14 | 0.521 | 8/14 | -0.0063 |
| cat | matched random views (+anchors) | `family_views_shuffled_anchor@cat[mean]` | 14 | 0.527 | 8/14 | +0.0005 |
| cat | SPFP (literature FSP) | `spfp@cat[mean]` | 14 | 0.515 | 2/14 | -0.0114 |
| cat | round-robin FSP (+anchors) | `rr_views_anchor@cat[mean]` | 14 | 0.530 | 10/14 | +0.0028 |
| et | tuned single model, all features | `full_tuned@et` | 14 | 0.525 | – | – |
| et | single model, all features | `full@et` | 14 | 0.508 | 7/14 | -0.0171 |
| et | single model, relevance-selected pool | `pool_auto@et` | 14 | 0.512 | 2/14 | -0.0125 |
| et | domain views (naive mean) | `family_views@et[mean]` | 14 | 0.507 | 8/14 | -0.0175 |
| et | domain views (+anchors) | `family_views_anchor@et[mean]` | 14 | 0.510 | 9/14 | -0.0151 |
| et | matched random views (naive mean) | `family_views_shuffled@et[mean]` | 14 | 0.497 | 5/14 | -0.0280 |
| et | matched random views (+anchors) | `family_views_shuffled_anchor@et[mean]` | 14 | 0.501 | 7/14 | -0.0241 |
| et | SPFP (literature FSP) | `spfp@et[mean]` | 14 | 0.494 | 0/14 | -0.0305 |
| et | round-robin FSP (+anchors) | `rr_views_anchor@et[mean]` | 14 | 0.504 | 3/14 | -0.0204 |
| lgbm | tuned single model, all features | `full_tuned@lgbm` | 14 | 0.518 | – | – |
| lgbm | single model, all features | `full@lgbm` | 14 | 0.515 | 4/14 | -0.0027 |
| lgbm | single model, relevance-selected pool | `pool_auto@lgbm` | 14 | 0.510 | 2/14 | -0.0077 |
| lgbm | domain views (naive mean) | `family_views@lgbm[mean]` | 14 | 0.520 | 10/14 | +0.0028 |
| lgbm | domain views (+anchors) | `family_views_anchor@lgbm[mean]` | 14 | 0.529 | 13/14 | +0.0115 |
| lgbm | matched random views (naive mean) | `family_views_shuffled@lgbm[mean]` | 14 | 0.514 | 9/14 | -0.0035 |
| lgbm | matched random views (+anchors) | `family_views_shuffled_anchor@lgbm[mean]` | 14 | 0.521 | 10/14 | +0.0033 |
| lgbm | SPFP (literature FSP) | `spfp@lgbm[mean]` | 14 | 0.500 | 6/14 | -0.0173 |
| lgbm | round-robin FSP (+anchors) | `rr_views_anchor@lgbm[mean]` | 14 | 0.524 | 12/14 | +0.0059 |
| rf | tuned single model, all features | `full_tuned@rf` | 14 | 0.512 | – | – |
| rf | single model, all features | `full@rf` | 14 | 0.506 | 8/14 | -0.0061 |
| rf | single model, relevance-selected pool | `pool_auto@rf` | 14 | 0.510 | 3/14 | -0.0021 |
| rf | domain views (naive mean) | `family_views@rf[mean]` | 14 | 0.516 | 12/14 | +0.0034 |
| rf | domain views (+anchors) | `family_views_anchor@rf[mean]` | 14 | 0.517 | 12/14 | +0.0045 |
| rf | matched random views (naive mean) | `family_views_shuffled@rf[mean]` | 14 | 0.501 | 8/14 | -0.0117 |
| rf | matched random views (+anchors) | `family_views_shuffled_anchor@rf[mean]` | 14 | 0.503 | 7/14 | -0.0092 |
| rf | SPFP (literature FSP) | `spfp@rf[mean]` | 14 | 0.504 | 1/14 | -0.0085 |
| rf | round-robin FSP (+anchors) | `rr_views_anchor@rf[mean]` | 14 | 0.509 | 6/14 | -0.0034 |
| xgb | tuned single model, all features | `full_tuned@xgb` | 14 | 0.504 | – | – |
| xgb | single model, all features | `full@xgb` | 14 | 0.504 | 5/14 | -0.0005 |
| xgb | single model, relevance-selected pool | `pool_auto@xgb` | 14 | 0.492 | 1/14 | -0.0116 |
| xgb | domain views (naive mean) | `family_views@xgb[mean]` | 14 | 0.514 | 11/14 | +0.0099 |
| xgb | domain views (+anchors) | `family_views_anchor@xgb[mean]` | 14 | 0.523 | 12/14 | +0.0192 |
| xgb | matched random views (naive mean) | `family_views_shuffled@xgb[mean]` | 14 | 0.509 | 9/14 | +0.0050 |
| xgb | matched random views (+anchors) | `family_views_shuffled_anchor@xgb[mean]` | 14 | 0.516 | 12/14 | +0.0122 |
| xgb | SPFP (literature FSP) | `spfp@xgb[mean]` | 14 | 0.493 | 5/14 | -0.0108 |
| xgb | round-robin FSP (+anchors) | `rr_views_anchor@xgb[mean]` | 14 | 0.515 | 12/14 | +0.0112 |


## Average ranks (14 problems with every method; Friedman p = <0.001)

| method_id | mean_rank | mean_score |
|---|---|---|
| `family_views_anchor@cat[mean]` | 4.786 | 0.535 |
| `family_views_anchor@et[mean]` | 7.643 | 0.510 |
| `family_views@cat[mean]` | 7.857 | 0.528 |
| `family_views_anchor@rf[mean]` | 8.929 | 0.517 |
| `family_views@et[mean]` | 9.000 | 0.507 |
| `family_views@rf[mean]` | 9.571 | 0.516 |
| `full_tuned@et` | 9.714 | 0.525 |
| `full_tuned@cat` | 11.143 | 0.527 |
| `family_views_shuffled@cat[mean]` | 11.429 | 0.521 |
| `family_views_anchor@lgbm[mean]` | 11.429 | 0.529 |
| `family_views_shuffled@et[mean]` | 13.214 | 0.497 |
| `pool_auto@et` | 14.214 | 0.512 |
| `pool_auto@cat` | 14.286 | 0.526 |
| `family_views_anchor@xgb[mean]` | 14.643 | 0.523 |
| `family_views@lgbm[mean]` | 15.500 | 0.520 |
| `full_tuned@rf` | 15.714 | 0.512 |
| `family_views_shuffled@rf[mean]` | 15.857 | 0.501 |
| `family_views_shuffled@lgbm[mean]` | 15.929 | 0.514 |
| `spfp@cat[mean]` | 17.357 | 0.515 |
| `family_views@xgb[mean]` | 18.143 | 0.514 |
| `full_tuned@lgbm` | 19.000 | 0.518 |
| `family_views_shuffled@xgb[mean]` | 19.500 | 0.509 |
| `pool_auto@rf` | 19.857 | 0.510 |
| `spfp@et[mean]` | 20.714 | 0.494 |
| `full_tuned@xgb` | 21.357 | 0.504 |
| `spfp@rf[mean]` | 21.714 | 0.504 |
| `pool_auto@lgbm` | 22.357 | 0.510 |
| `spfp@lgbm[mean]` | 23.286 | 0.500 |
| `pool_auto@xgb` | 25.000 | 0.492 |
| `spfp@xgb[mean]` | 25.857 | 0.493 |

