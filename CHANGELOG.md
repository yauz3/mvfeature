# Changelog

## 0.5.0 — first public release

- `DomainViewClassifier`: the recommended method (one model per feature family + "union" and
  "all features" anchors, mean fusion), scikit-learn compatible; `families_by_prefix`, `families_by_regex`.
- `SPFPViews`, `RoundRobinViews` exported at top level.
- Benchmark results of the paper in `results/` (dataset-level tables, summaries); full reproduction
  with `scripts/reproduce_paper.sh`.

Earlier entries (development versions 0.1–0.4.3) are kept below in Turkish.

# Değişiklikler (geliştirme sürümleri)

## 0.4.3 — son doğrulama deneyleri (yöntem değişmedi)

- Literatür baseline'ları: `fs_method="spfp"` (Semantic-Preserving Feature Partitioning, Khorshidi ve ark.,
  arXiv:2401.06251; makaledeki Algoritma 1'e göre yeniden yazıldı, açık bıraktığı seçimler modül başında
  belgelendi) ve round-robin FSP (`rr_views`, `rr_views_anchor`: relevance sırasıyla view'lara dağıtım).
- Profiller `v6_boost` (aile view'ları, rastgele eşlenikleri, SPFP, round-robin, havuz; XGBoost / LightGBM /
  CatBoost tabanlı) ve `v6_rfet` (RF / ET ile eksik kalanlar). v5 ile aynı seed'ler ve ayrımlar: birleştirilip
  eşli karşılaştırılır.
- `--no-oof`: çok-view yöntemlerde iç CV'yi atlar, yalnız `mean` / `anchor` füzyonları (boosting tabanında hızlı).
- E8 karşılaştırması: aile view'ları vs literatür bölmeleri ve feature seçimi (havuz).
- `python -m mvfeature.benchmarks.paper <klasör>`: problem düzeyinde istatistik (her problem bir kez,
  allosite T1–T3 ortalaması; mfeat tavan etkisi nedeniyle dışarıda): Wilcoxon + Holm, rank-biserial etki,
  CatBoost'a karşı TOST eşdeğerlik testi (±0.01), öğrenici başına gruplama etkisi tablosu, sıralar + Friedman.
- `run_v6.sh`: üç grubu paralel ve terminalden bağımsız çalıştırır, bitince v5 ile birleştirir, makale
  tablolarını üretir ve sonuç zip'ini hazırlar.
- MoleculeNet: deterministik scaffold ayrımı testte bir sınıf bırakırsa tabakalı scaffold ayrımı (BBBP).

## 0.4.2 — domain-view study (veri setleri + boosting baseline'ları; yöntem değişmedi)

- 13 yeni değerlendirme problemi (`mvfeature/benchmarks/datasets/extra.py`), hepsi feature aileleriyle ve
  önceden yazılmış aile tipiyle (`family_type`):
  heterojen kaynak: `mfeat` (UCI, 6 çıkarıcı), `rosmap`, `brca` (MOGONET multi-omics);
  dizi tanımlayıcıları: `dna_site`, `rna_site`, `zn_site`, `ca_site`, `hem_site` (+ `mg_site`, `pep_site`);
  molekül kodlamaları: `bbbp`, `clintox`, `tox21_srmmp`, `sider_hepato` (MoleculeNet, ~8 600 feature).
  `FAMILY_DATASETS` = 15 setlik çalışma listesi; `--datasets family`.
- CatBoost öğrenicisi (`estimator="cat"`, meta seviyede de); `tune_capacity` cat için `depth`.
- `--boost xgb lgbm cat`: ayarlanmış gradient boosting yalnız `full` / `full_tuned` için çalışır.
- Profil `v5`: 11 yöntem (naif aile ensemble'ı `family_views`, aile + anchor, rastgele eşleniği, graph kontrolleri).
- Yeni karşılaştırma E7 (boosting'e karşı, bootstrap'lı) ve rapor bölümü "Domain view'lar ne zaman işe yarıyor?"
  (`domain_view_conditions.csv`: aile hata korelasyonu ↔ kazanç, Spearman, aile tipine göre ortalamalar).
- İnmeyen bir veri seti çalışmayı durdurmuyor, atlanıp terminale yazılıyor.
- `pip install -e ".[benchmarks,boost]"`.

## 0.4.1

- Rapor aşamasındaki cluster bootstrap (pooled AP) vektörleştirildi: grup yeniden örneklemesi satır
  ağırlıklarıyla ifade ediliyor, her yöntem × tekrar için bir kez hesaplanıp önbellekte tutuluyor.
  Sonuçlar eskisiyle birebir aynı; büyük test setlerinde (allosite Test 3) onlarca kat hızlı.
  V0.4.0'da 3 öğrenici × birçok füzyonla rapor üretimi saatler sürebiliyordu.
- Bootstrap yalnız birincil metrikte: grup tanımlı setlerde (allosite, ATP) grup AP; diğerlerinde AP.
- Bootstrap ilerlemesi terminale yazılıyor (`cluster bootstrap: N comparisons`, her 100'de bir).

## 0.4.0

Yöntem
- Meta seviye: `fusion="stacking"` / `"stacking_<m>"`; `meta_estimator` = "lr", "rf", "et", "hgb", "lgbm",
  "xgb", "same", bir liste ("lr+rf+et") veya sklearn modeli; `meta_params`.
- `fusion="score_weighted"`: view'ın OOF görev skoruna göre ağırlık (sabit tahmin skorunun üstü).
- `fusion="anchor_cv"` + `anchor_grid`; `anchor_weight` (sabit anchor payı).
- `fusion="select"` + `select_from`, `meta_cv`: her füzyon OOF matrisi üzerinde meta-seviye CV ile puanlanır,
  en iyisi eğitim içinde seçilir. `meta_cv_scores_`, `selected_fusion_`, `fusion_summary()`, `fusion_info_`.
- Base seviyede birden çok öğrenici: `estimator="rf+et"` veya liste; her view için her öğreniciden bir model,
  ağaç bütçesi tam paylaşılır. `view_learners_`.
- `oof_method="holdout"` + `holdout_size`: ağırlık / meta-model tek ayrılmış parça üzerinde.
- `view_matching` ("auto", "name", "jaccard"); iç fold kararlılığı için ARI / NMI (`oof_alignment_`).
- RG-MGFP: `consensus_resamples`, `consensus_frac`, `consensus_threshold` (kararlı community'ler,
  `coassignment_`, `consensus_cohesion_`; önbellekli); `shuffle_parts` (her yerleşimin eşlenik rastgele kontrolü).
- `FixedViews(shuffle=True)`: alan view'larının eşlenik rastgele kontrolü.
- Füzyon katmanı `mvfeature/fusion/meta.py` (combiner'lar); `combine(P, fusion)`; `fusion_weights_` geriye uyumlu.
- Eşlenemeyen *unsupervised* view'ların dış view'la doldurulması artık `oof_status_="ok_reused_unsupervised_views"`
  olarak raporlanıyor (V0.3'te "partial_alignment"; geçerli bir durumdur, label bilgisi içermez).

Benchmark
- `--estimators rf et rf+et` (varsayılan); `+` kombinasyonları; `full_tuned@rf+et` RF+ET oylamasıyla ayarlanır.
- Yeni yöntemler: `rg_consensus[_anchor]`, `rg_consensus_shuffled[_anchor]`, `rg_balanced_consensus_anchor`,
  `family_views_shuffled[_anchor]`; profil `v4` (varsayılan), çıktı `results_v04`.
- Yeni karşılaştırmalar: alan yapısı vs rastgele eşlenik, E5 meta seviye, E6 öğrenici çeşitliliği; Gate A'ya
  consensus çiftleri. Bootstrap maliyeti `bootstrap_filter` ile sınırlı.
- Yeni çıktılar: `fusion_scores.csv`, `fusion_selection.csv` (seçilme oranı, meta-CV ↔ test Spearman),
  `anchor_cv` payı tablosu, `oof_mean_ari`, `selected_fusion`, `meta_cv_score` kolonları.
- Rapordaki toplam fit süresi düzeltildi (allosite'ın üç test seti tek fit; `run_config.json` ile aynı), duvar saati eklendi.
- Boş maske ile tablo filtrelemede oluşan KeyError düzeltildi.

## 0.3.0

Yöntem
- Anchor (temel) modeller: `include_global="selected_union"` (local view'ların birleşimi),
  `True`/`"all"` (bütün feature'lar), `"both"`; `include_union=True` kısayolu. Anchor view
  seviyeleri `anchor_union` / `anchor_all`. Ağaç bütçesi bütün base modeller arasında eşit
  (`anchor_tree_share="equal"`) veya anchor'lara sabit pay (`anchor_tree_share=0.5`).
  (V0.2.1'deki `union_tree_share` kaldırıldı; kullanıcının V0.2.1 sürümündeki `"selected_union"`
  adı ve eşit bütçe korundu, seviye adı `global_union` → `anchor_union`.)
- Füzyon `anchor` (anchor'lar 0.5, local view'lar 0.5); `union_anchor` takma ad olarak kalır.
- `anchor_report_`: OOF local / union / all / hepsi skorları ve hata korelasyonları.
- View eşleme: `align_views(outer, fold, by_name)`. Anchor'lar ada göre; anlamlı adlı view'lar
  (`semantic_view_names=True`: selector, sabit) ada göre; `view_0…` gibi değiştirilebilir view'lar
  içerik (Hungarian/Jaccard) ile. V0.2'deki konum-adı eşlemesi (fold Jaccard ≈ 0.09) düzeltildi.
- `candidate_features="auto"` = clip(8·√p, 128, 1024) (`auto_pool_size`).
- `estimator="lr"` dahil bütün öğreniciler anchor'larla çalışır.

Veri
- `bace_ext` (~8 600 feature: RDKit + ECFP4 + FCFP4 + atom-pair + torsion 2048'er + MACCS),
  `bioresponse` (OpenML 4134), `arcene` (OpenML 1458, p ≫ n).
- Her veri setinde alan view'ları (`named_views["family_views"]`, `families_by_rules`);
  allosite anahtarları `mef_views`, `fpocket19`, `family_views`.

Benchmark
- `--estimators rf et` (varsayılan; `hgb`, `lr`, `lgbm`, `xgb`): her yöntem her öğreniciyle;
  kimlik `yöntem@öğrenici[füzyon]`. V0.2 `--estimator` seçeneği tek öğrenici için kalır.
- Yöntem seti yeniden düzenlendi (`full`, `full_tuned`, `pool_auto`, `pool_256`,
  `rg_*[_union|_all|_anchor]`, `selector_multimodel[_anchor]`, `family_views[_anchor]`,
  `mef_views[_anchor]`, `fpocket19`, `graph_multires_within` + ikizi); profiller `quick`, `v3`
  (= `standard`), `full`. Varsayılan tekrar 5, varsayılan çıktı `results_v03`.
- Karşılaştırmalar: Gate A (anchor'lı/anchor'sız), E1 anchor katkısı, E3 tek modele karşı,
  E4 öğrenici, alan view'ları vs graph, V0.1 graph vs ikizi, Fpocket19.
- Yeni çıktılar: feature rejimi (`datasets.csv`: p_raw, p_effective, n, p/n, havuz),
  `anchors.csv` + `anchor_diagnostics.csv` (Gate D), `selected_features.csv` +
  `selection_stability.csv`, `gate_verdicts.csv`; rapor ▲/▼ özetleri.
- `python -m mvfeature.benchmarks.merge`: paralel koşulan sonuç klasörlerini birleştirir.
- pandas string dtype'ında boolean maske hatası giderildi.

## 0.2.1

- `include_union=True`: generator view'larının birleşimi ek bir view (taban model) olarak;
  orman öğrenicilerinde bütçenin `union_tree_share` (0.5) kadarı ona ayrılır.
- Yeni füzyon `union_anchor` (birleşik view 0.5, diğerleri 0.5'i paylaşır); OOF gerektirmez.
- Öğreniciler: `hgb` (HistGradientBoostingClassifier), kuruluysa `lgbm`, `xgb`.
- Benchmark: `--estimator rf|et|hgb|lgbm|xgb`; sabit öğrenicili referanslar `full_et`, `full_hgb`,
  `pool_et_256`, `pool_hgb_256`; birleşik view yöntemleri `rg_balanced_union`, `rg_random_union`,
  `selector_multimodel_union`, `mef_views_union`; profil `union`; rapor bölümleri "Birleşik view" ve
  "Öğrenici karşılaştırması" (cluster bootstrap'lı).
- `full_rf_tuned` öğreniciye göre ayar yapar.

## 0.2.0

Yöntem
- RG-MGFP (`fs_method="graph_relevance_multires"`, `"rg_mgfp"`): eğitim-içi consensus relevance
  (RF önem, mutual information, ANOVA F, mRMR sırası; sıra yüzdelikleri, isteğe bağlı bootstrap),
  aday havuzu, relevance ağırlıklı graph, çoklu çözünürlük, yerleşimler `balanced_relevance`,
  `within`, `across`, `random` (aynı havuz kontrolü), `single` (havuz + tek model), `overlap_top`.
- `random_subspace` baseline'ı.
- Füzyon: `weighted_logloss` (V0.1 `weighted_mean`, takma ad korunuyor), `regularized_weighted`
  (`fusion_lambda`), `weighted_rank` (görev metriği doğrudan, eşit ağırlığa doğru büzülme),
  `pruned_mean` görev metriğiyle; `scoring="auto"` grup varsa grup AP.

Doğruluk / sızıntı
- İç fold'larda imputation ve view generator yeniden öğreniliyor (`cross_fit_views=True` artık
  supervised ve unsupervised bütün generator'lar için geçerli; veri bağımsız olanlar —
  şablonlu rastgele, sabit, random subspace — aynı view'ları kullanır).
- Fold view'ları dış view'larla ada göre veya Hungarian/Jaccard ile eşleniyor; eşlenemeyen
  supervised view OOF aşamasını iptal ediyor (V0.1'de sessizce dış view'a dönülüyordu).
  `oof_status_`, `oof_alignment_` kaydediliyor.
- Kesin ağaç bütçesi (`tree_budget_mode="exact"`, varsayılan). V0.1'de 12 view 600 ağaç alıyordu.
- Fixed view'lar iç fold'larda da kopya kolon eşlemesini kullanıyor.
- `fuse` olasılıkları [0, 1]'e kırpıyor (V0.1'de bir ulp taşma Brier hesabını durdurmuştu).
- Tahmin dosyaları float64, yuvarlama yok.

Benchmark
- Allosite Test 2 ve Test 3 (makaledeki bütün dış testler); aynı modeller her test setinde
  ayrı raporlanıyor (`allosite_test1/2/3`). Büyük tablolar dosya dosya ayrıştırılıyor.
- Profiller (`quick`, `standard`, `full`), `--list-methods`, `--allosite-tests`,
  `--atp-train-proteins`, `--bootstrap`.
- Yeni yöntemler: `pool_rf_128/256/512`, `random_subspace`, `rg_*`, `rg_tuned`.
- `full_rf_tuned` grup varsa grup AP ile ayarlanıyor.
- Test grupları üzerinden eşli cluster bootstrap; rapor Gate A / B / C tablolarıyla başlıyor;
  fold Jaccard (view kararlılığı) raporlanıyor.
- Hızlı, sklearn ile birebir aynı AP (`mvfeature.metrics`).
