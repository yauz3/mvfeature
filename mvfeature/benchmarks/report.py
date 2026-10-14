"""Turn raw_results.csv into summary tables, statistics and a readable report (V0.4)."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .methods import (BOOTSTRAP_COMPARISONS, BOOTSTRAP_E3_REFS, BOOTSTRAP_FUSIONS, PRIMARY_FUSIONS,
                      bootstrap_filter, comparison_pairs, parse_id)
from .stats import add_bootstrap, pairwise_table, rank_table, summarize

LEARNER_NAMES = {"rf": "Random Forest", "et": "Extra Trees", "hgb": "HistGradientBoosting",
                 "lgbm": "LightGBM", "xgb": "XGBoost", "lr": "Logistic regression"}


def _bool_map(series, fn):
    """Boolean mask from a per-element predicate (robust to pandas string dtypes)."""
    return np.array([bool(fn(x)) for x in series], dtype=bool)


def _fmt(x, nd=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        if isinstance(x, float) and np.isinf(x):
            return "inf" if x > 0 else "-inf"
        return "–"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def _fmt_p(p):
    if p is None or not np.isfinite(p):
        return "–"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def _md(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _is_primary(m):
    _, _, f = parse_id(m)
    return f is None or f in PRIMARY_FUSIONS


def _pair_rows(tab, metric, dataset):
    sub = tab[(tab["metric"] == metric) & (tab["dataset"] == dataset)]
    rows = []
    for _, r in sub.iterrows():
        rows.append([
            f"`{r.method_a}`", f"`{r.method_b}`", int(r.n), _fmt(r.mean_a), _fmt(r.mean_b),
            f"{r.mean_diff:+.3f}" if np.isfinite(r.mean_diff) else "–",
            f"[{_fmt(r.ci95_low)}, {_fmt(r.ci95_high)}]",
            _fmt_p(r.p_paired), _fmt_p(r.p_student_greater), _fmt(r.cohen_d, 2), _fmt(r.cohen_dz, 2),
            f"{int(r.wins)}/{int(r.n)}" if np.isfinite(r.wins) else "–",
        ])
    return rows


PAIR_HEADERS = ["A", "B", "n", "A ort.", "B ort.", "fark (A−B)", "%95 GA", "p (eşli t)",
                "p (Student, tek yön)", "Cohen d", "Cohen dz", "A kazandı"]


def _boot_cell(r):
    if not np.isfinite(r.get("boot_diff", np.nan)):
        return "–"
    return f"{r.boot_diff:+.3f} [{r.boot_ci_low:+.3f}, {r.boot_ci_high:+.3f}]"


def primary_metric_of(summary, ds):
    s = summary[summary["dataset"] == ds]
    if "group_average_precision_mean" in s and s["group_average_precision_mean"].notna().any():
        return "group_average_precision"
    return "average_precision"


def _verdict(r):
    """+1 = A clearly better, -1 = B clearly better, 0 = undecided. Bootstrap CI when
    available, else paired t (p < 0.05) together with the sign of the mean difference."""
    if np.isfinite(r.get("boot_ci_low", np.nan)):
        return 1 if r.boot_ci_low > 0 else (-1 if r.boot_ci_high < 0 else 0)
    if np.isfinite(r.get("p_paired", np.nan)) and r.p_paired < 0.05:
        return 1 if r.mean_diff > 0 else -1
    return 0


def _gate_table(pair, comp, metric_of, a_filter=None, pair_filter=None):
    """Rows = A − B, columns = evaluation sets; cell = diff (wins/n) [bootstrap CI];
    the metric is the primary metric of each set (group AP when defined, else AP)."""
    t = pair[(pair["comparison"] == comp) & (pair["dataset"] != "ALL")]
    if a_filter is not None:
        t = t[_bool_map(t["method_a"], a_filter) & _bool_map(t["method_b"], a_filter)]
    if pair_filter is not None:
        t = t[np.array([bool(pair_filter(a, b)) for a, b in zip(t["method_a"], t["method_b"])], dtype=bool)]
    t = t[np.array([m == metric_of.get(d) for m, d in zip(t["metric"], t["dataset"])], dtype=bool)]
    if not len(t):
        return None, []
    cols = list(dict.fromkeys(t["dataset"]))
    rows, verdicts = [], []
    for (a, b), g in t.groupby(["method_a", "method_b"], sort=False):
        row, v = [f"`{a}` − `{b}`"], []
        for c in cols:
            h = g[g["dataset"] == c]
            if not len(h):
                row.append("–")
                continue
            r = h.iloc[0]
            mark = {1: " ▲", -1: " ▼", 0: ""}[_verdict(r)]
            cell = f"{r.mean_diff:+.3f} ({int(r.wins)}/{int(r.n)}){mark}"
            if np.isfinite(r.get("boot_diff", np.nan)):
                cell += f"<br>[{r.boot_ci_low:+.3f}, {r.boot_ci_high:+.3f}]"
            row.append(cell)
            v.append(_verdict(r))
        n_up, n_down = sum(x == 1 for x in v), sum(x == -1 for x in v)
        row.append(f"{n_up}▲ / {n_down}▼ / {len(v)}")
        rows.append(row)
        verdicts.append((a, b, n_up, n_down, len(v), float(np.mean(g["mean_diff"]))))
    return _md(["karşılaştırma"] + cols + ["özet"], rows), verdicts


def _feature_stability(fs):
    """Mean pairwise Jaccard of the selected feature set across runs, per dataset/method/learner."""
    rows = []
    for (ds, m, lrn), g in fs.groupby(["dataset", "method", "learner"], sort=False):
        sets = [set(str(x).split("|")) for x in g["features"]]
        jac = [len(a & b) / len(a | b) for a, b in itertools.combinations(sets, 2) if a | b]
        rows.append({"dataset": ds, "method": m, "learner": lrn, "runs": len(sets),
                     "n_selected": float(g["n_selected"].mean()),
                     "jaccard_across_runs": float(np.mean(jac)) if jac else np.nan})
    return pd.DataFrame(rows)


def write_report(out_dir, metrics, higher_is_better, n_bootstrap=1000):
    out = Path(out_dir)
    raw = pd.read_csv(out / "raw_results.csv")
    if "learner" not in raw:                                  # V0.2 results
        raw["learner"] = "rf"
    cfg = json.loads((out / "run_config.json").read_text()) if (out / "run_config.json").exists() else {}
    ds_info = pd.read_csv(out / "datasets.csv") if (out / "datasets.csv").exists() else pd.DataFrame()

    summary = summarize(raw, metrics)
    summary.to_csv(out / "summary.csv", index=False)
    datasets = list(dict.fromkeys(raw["dataset"]))
    metric_of = {d: primary_metric_of(summary, d) for d in datasets}

    ids = list(dict.fromkeys(raw["method_id"]))
    tables = []
    for comp, pairs in comparison_pairs(ids).items():
        if pairs:
            tables.append(pairwise_table(raw, pairs, metrics, comp, higher_is_better))
    pair = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()

    if len(pair) and (out / "predictions").exists():
        pair = add_bootstrap(pair, out / "predictions", BOOTSTRAP_COMPARISONS, n_boot=n_bootstrap,
                             only_primary_fusion=BOOTSTRAP_FUSIONS, row_filter=bootstrap_filter)
    pair.to_csv(out / "pairwise_stats.csv", index=False)

    prim_raw = raw[_bool_map(raw["method_id"], _is_primary)]
    rank_ap, fried_ap = rank_table(prim_raw, "average_precision")
    rank_auc, fried_auc = rank_table(prim_raw, "roc_auc")
    ranks = pd.DataFrame()
    if len(rank_ap):
        ranks = rank_ap.merge(rank_auc, on="method_id", suffixes=("_ap", "_auc"))
        ranks.to_csv(out / "ranks.csv", index=False)

    n_runs = int(raw["run"].nunique())
    key_col = "method_key" if "method_key" in raw else "method"
    # one fit serves every test set of a dataset (allosite_test1/2/3): count it once
    base_ds = raw["dataset"].astype(str).str.replace(r"_test\d+$", "", regex=True)
    fit_total = float(cfg.get("total_fit_seconds") or raw.assign(_ds=base_ds).drop_duplicates(
        ["_ds", "run", key_col])["fit_seconds"].sum())
    wall = cfg.get("wall_seconds")
    learners = list(dict.fromkeys(raw["learner"]))
    L = []
    L.append("# MVFeature V0.4 — benchmark raporu\n")
    L.append(f"Paket sürümü `{cfg.get('mvfeature_version', '?')}` · öğreniciler: "
             + ", ".join(f"**{LEARNER_NAMES.get(x, x)}** (`@{x}`)" for x in learners)
             + f" · {n_runs} tekrar (seed {cfg.get('base_seed', '?')}…) · {len(datasets)} değerlendirme seti · "
             f"{len(ids)} yöntem/öğrenici/füzyon kombinasyonu · toplam fit süresi ≈ {fit_total / 60:.0f} dk"
             + (f" · duvar saati ≈ {float(wall) / 60:.0f} dk" if wall else "") + "\n")
    L.append("Her tekrarda bütün yöntemler aynı eğitim alt örneği üzerinde eğitilir ve aynı sabit dış "
             "test set(ler)inde ölçülür; karşılaştırmalar eşlidir. `allosite_test1/2/3` aynı modellerin "
             "üç ayrı dış test setindeki sonucudur (Test 1 ve Test 2 aynı 56 proteindir, bağımsız değildir).\n")

    L.append("## Nasıl okunmalı\n")
    L.append(
        "- Yöntem kimliği `yöntem@öğrenici[füzyon]`. Örn. `rg_balanced_anchor@et[mean]`. `@rf+et`: her "
        "view için bir RF ve bir ET modeli (öğrenici çeşitliliği), toplam ağaç bütçesi aynı.\n"
        "- **V0.4 meta seviye:** `[stacking_lr|rf|et]` = OOF view olasılıkları üzerinde eğitilen meta-model; "
        "`[score_weighted]` = view'ın kendi OOF skoruna göre basit ağırlık; `[anchor_cv]` = anchor payı "
        "{0, .1, .25, .5} içinden OOF ile seçilir; **`[select]`** = bütün füzyonlar meta-seviye CV ile "
        "dürüstçe puanlanır ve en iyisi eğitim verisi içinde seçilir (önceden belirlenmiş birincil füzyon).\n"
        "- `*_shuffled*`: aynı aday havuzu / aynı view boyutları, rastgele üyelik (her yapısal yöntemin "
        "eşlenik rastgele kontrolü). `rg_consensus*`: satır yeniden örneklemesinde ayakta kalan (kararlı) "
        "community'ler.\n"
        "- **Anchor (temel) modeller:** `*_union` = seçilen local view'ların birleşimi ayrı bir model; "
        "`*_all` = **bütün feature'lar** ayrı bir model; `*_anchor` = ikisi birden. Bütün base modeller "
        "aynı toplam ağaç bütçesini eşit paylaşır (`*_anchor50`: anchor'lar bütçenin yarısı).\n"
        "- **Önceden belirlenmiş birincil füzyonlar: `mean`, `anchor` ve `select`** (anchor: anchor modeller 0.5, local "
        "view'lar 0.5). Diğer füzyonlar (OOF ağırlıklı) ikincil analizdir.\n"
        "- **Birincil metrik:** grup tanımlı setlerde **grup AP** (protein başına AP ortalaması; "
        "MEF-AlloSite ölçümü), diğerlerinde havuzlanmış AP.\n"
        f"- **n = {n_runs} tekrar.** Tekrarlar aynı test setini paylaşır; eşli t-testi yalnızca eğitim "
        "rastlantısallığını ölçer. Köşeli parantezdeki aralık test grupları (protein / scaffold / satır) "
        "üzerinden eşli cluster bootstrap %95 GA'dır. **▲** = A açıkça daha iyi (bootstrap GA > 0; "
        "bootstrap yoksa p<0.05), **▼** = B açıkça daha iyi.\n"
        "- **fark (A−B)** her zaman \"A daha iyi\" yönünde pozitiftir; parantez A'nın kazandığı tekrar sayısı.\n"
        "- `rg_random*`, `rg_balanced*` ile **aynı aday havuzu** ve aynı view boyutlarına sahip rastgele "
        "bölmedir (Gate A kontrolü). `rand~X`, V0.1 graph yöntemi X'in rastgele ikizidir.\n"
        "- Aday havuzu `auto` = clip(8·√p, 128, 1024): feature sayısı arttıkça havuz büyür.\n")

    # ------------------------------------------------------------ datasets / regime
    if len(ds_info):
        L.append("## Veri setleri ve feature rejimi\n")
        L.append("p_raw = ham feature sayısı; p_eff = sabit / kopya kolonlar atıldıktan sonra; n = bir tekrarın "
                 "eğitim satırı; pool = `auto` aday havuzu. Graph/view gruplamasının etkisi için feature "
                 "sayısının (ve p/n'nin) yeterince büyük olması gerekir.\n")
        rows = []
        for _, r in ds_info.iterrows():
            rows.append([f"`{r.dataset}`", r.get("unit", ""), _fmt(r.get("p_raw", r.get("n_features")), 0),
                         _fmt(r.get("p_effective", np.nan), 0), _fmt(r.get("n_train_run", np.nan), 0),
                         _fmt(r.get("n_pos_run", np.nan), 0), _fmt(r.get("p_over_n", np.nan), 2),
                         _fmt(r.get("pool_auto", np.nan), 0), r.get("regime", ""),
                         r.get("named_views", "") if isinstance(r.get("named_views", ""), str) else "",
                         r.get("test_sets", "")])
        L.append(_md(["veri seti", "birim", "p_raw", "p_eff", "n (eğitim)", "pozitif", "p/n", "pool",
                      "rejim", "alan view'ları", "test setleri (satır)"], rows) + "\n")
        for _, r in ds_info.iterrows():
            L.append(f"- `{r.dataset}`: {r.description}")
        L.append("")

    # ------------------------------------------------------------ gates
    summary_lines = []
    if len(pair):
        L.append("## Kapı özeti (birincil füzyonlar, birincil metrik)\n")
        prim = _is_primary
        gate_specs = [
            ("gate_a_vs_pool_random", "Gate A — yapısal katkı: graph bölmesi vs aynı havuzun rastgele bölmesi",
             "A = relevance-graph view'ları, B = aynı aday havuzu ve aynı view boyutlarıyla rastgele bölme. "
             "Anchor'lı satırlar (E2): union / all modeli eklenince graph yapısı fark yaratıyor mu?", None),
            ("domain_vs_shuffled", "Alan yapısı — descriptor aileleri vs aynı boyutlarda rastgele view'lar",
             "A = `family_views*`, B = `family_views_shuffled*` (aynı sayı ve boyutta rastgele feature grupları).",
             None),
            ("e1_anchor_contribution", "E1 — anchor modellerin katkısı (union / bütün feature'lar)",
             "A = aynı local view'lar + anchor model(ler), B = yalnızca local view'lar.", None),
            ("e3_vs_single_model", "E3 / Gate B — tek modele karşı (aynı öğrenici, aynı ağaç bütçesi)",
             "B = `full_tuned` (iç CV ile ayarlanmış tek model, bütün feature'lar) veya `pool_auto` (aynı "
             "aday havuzunda tek model). Tam liste aşağıdaki ayrıntı bölümünde.",
             lambda a, b: parse_id(b)[0] in BOOTSTRAP_E3_REFS),
            ("e4_learner_vs_rf", "E4 — öğrenici: aynı yöntem, RF yerine başka öğrenici",
             "A = `@et` (vb.), B = aynı yöntem `@rf`.",
             lambda a, b: parse_id(a)[0] in ("full", "full_tuned", "pool_auto", "rg_balanced",
                                             "rg_balanced_anchor", "rg_random_anchor",
                                             "family_views_anchor", "mef_views_anchor")),
            ("e7_vs_boosting", "E7 — ayarlanmış gradient boosting'e karşı (XGBoost / LightGBM / CatBoost)",
             "A = RF/ET tabanlı yöntem, B = `full_tuned@xgb|lgbm|cat` (bütün feature'lar, iç CV ile ayarlı).",
             lambda a, b: parse_id(a)[0] in ("family_views_anchor", "full_tuned")),
            ("e5_meta_level", "E5 — meta seviye: stacking / select / ağırlık hesabı − eşit ağırlık",
             "Aynı base modeller; yalnız birleştirme farklı.",
             lambda a, b: parse_id(a)[2] in ("select", "stacking_lr", "stacking_rf", "stacking_et")),
            ("e6_learner_diversity", "E6 — öğrenici çeşitliliği: her view'da RF + ET vs tek öğrenici",
             "A = `@rf+et`, B = aynı yöntem `@rf` veya `@et`.",
             lambda a, b: parse_id(a)[0] in ("full", "pool_auto", "rg_balanced_anchor", "family_views_anchor",
                                             "rg_consensus_anchor")),
            ("family_vs_graph", "Alan (descriptor ailesi) view'ları vs graph view'ları", "", None),
            ("v01_graph_vs_random", "V0.1 graph yöntemi − rastgele ikizi", "", None),
        ]
        for comp, title, intro, pf in gate_specs:
            tab, verdicts = _gate_table(pair, comp, metric_of, None if comp == "e5_meta_level" else prim, pf)
            if tab:
                L.append(f"### {title}\n")
                if intro:
                    L.append(intro + "\n")
                L.append(tab + "\n")
                for a, b, up, down, n, md in verdicts:
                    summary_lines.append((comp, a, b, up, down, n, md))
        L.append("Gate C (genelleme): Gate A / E1 / E3 satırlarının `allosite_test3` ve allosite dışı "
                 "kolonları. Test 2, Test 1 ile aynı proteinlerden gelir.\n")

    # ---- Gate D: OOF complementarity of the anchors
    anchors_path = out / "anchors.csv"
    if anchors_path.exists():
        an = pd.read_csv(anchors_path)
        if len(an):
            g = an.groupby(["dataset", "method", "learner"], sort=False).mean(numeric_only=True).reset_index()
            g["gain_vs_local"] = g["oof_all_mean"] - g["oof_local_mean"]
            g.to_csv(out / "anchor_diagnostics.csv", index=False)
            L.append("## Gate D — anchor modellerin tamamlayıcılığı (eğitim içi OOF)\n")
            L.append("OOF skorları eğitim içi (dış test değil). **local** = yalnız local view'ların ortalaması; "
                     "**union / all** = anchor modelin tek başına skoru; **hepsi** = local + anchor'ların eşit "
                     "ortalaması; **kazanç** = hepsi − local. Hata korelasyonu anchor ile local ortalama "
                     "arasındadır: 1'e yakınsa anchor yeni bilgi getirmiyor.\n")
            for ds in dict.fromkeys(g["dataset"]):
                rows = [[f"`{r.method}@{r.learner}`", _fmt(r.oof_local_mean), _fmt(r.get("oof_union", np.nan)),
                         _fmt(r.get("oof_all", np.nan)), _fmt(r.oof_all_mean), f"{r.gain_vs_local:+.3f}",
                         _fmt(r.get("err_corr_union_vs_local", np.nan)),
                         _fmt(r.get("err_corr_all_vs_local", np.nan))]
                        for _, r in g[g["dataset"] == ds].iterrows()]
                L.append(f"**{ds}**\n")
                L.append(_md(["yöntem", "local", "union", "all", "hepsi", "kazanç", "hata kor. union",
                              "hata kor. all"], rows) + "\n")

    # ---- when do domain views help? (family diversity vs gain, across datasets)
    if len(pair) and "domain_vs_shuffled" in set(pair["comparison"]):
        rows_h = []
        vdiv = None
        if (out / "views.csv").exists():
            vv = pd.read_csv(out / "views.csv")
            vv = vv[vv["oof_roc_auc"].notna() & ~vv["level"].astype(str).str.startswith("anchor")]
            vdiv = vv.groupby(["dataset", "method", "learner"])["mean_error_corr"].mean()
        ftype = {}
        if len(ds_info) and "family_type" in ds_info:
            ftype = dict(zip(ds_info["dataset"], ds_info["family_type"].fillna("")))
        for lrn in learners:
            for d in datasets:
                base = d.rsplit("_test", 1)[0] if "_test" in d else d
                pm = metric_of[d]
                sel = pair[(pair["dataset"] == d) & (pair["metric"] == pm)]

                def diff(a, b):
                    h = sel[(sel["method_a"] == a) & (sel["method_b"] == b)]
                    return float(h["mean_diff"].iloc[0]) if len(h) else np.nan
                g_shuf = diff(f"family_views_anchor@{lrn}[select]", f"family_views_shuffled_anchor@{lrn}[select]")
                g_tun = diff(f"family_views_anchor@{lrn}[select]", f"full_tuned@{lrn}")
                if not np.isfinite(g_shuf):
                    continue
                ec = np.nan if vdiv is None else float(vdiv.get((base, "family_views_anchor", lrn), np.nan))
                rows_h.append({"learner": lrn, "dataset": d, "family_type": ftype.get(base, ""),
                               "family_err_corr": ec, "gain_vs_shuffled": g_shuf, "gain_vs_tuned": g_tun})
        if rows_h:
            H = pd.DataFrame(rows_h)
            H.to_csv(out / "domain_view_conditions.csv", index=False)
            L.append("## Domain view'lar ne zaman işe yarıyor? (veri setleri arası)\n")
            L.append("Her satır bir değerlendirme seti. **aile hata kor.**: family_views_anchor local view'larının "
                     "OOF hata korelasyonu (düşük = aileler farklı bilgi taşıyor). **kazanç**: "
                     "`family_views_anchor[select]` − rastgele eşlenik / − `full_tuned` (aynı öğrenici). "
                     "Hipotez: hata korelasyonu düştükçe kazanç artar (negatif Spearman). Allosite T1/T2 aynı "
                     "proteinler olduğundan korelasyon allosite için T3 ile hesaplanır.\n")
            from scipy.stats import spearmanr
            for lrn in dict.fromkeys(H["learner"]):
                h = H[H["learner"] == lrn]
                L.append(f"**Öğrenici `@{lrn}`**\n")
                L.append(_md(["veri seti", "aile tipi", "aile hata kor.", "kazanç vs rastgele", "kazanç vs tuned"],
                             [[f"`{r.dataset}`", r.family_type, _fmt(r.family_err_corr),
                               f"{r.gain_vs_shuffled:+.3f}", f"{r.gain_vs_tuned:+.3f}" if np.isfinite(r.gain_vs_tuned)
                               else "–"] for r in h.sort_values("family_err_corr").itertuples()]) + "\n")
                hh = h[~h["dataset"].isin(["allosite_test1", "allosite_test2"])].dropna(subset=["family_err_corr"])
                if len(hh) >= 5:
                    rho, pv = spearmanr(hh["family_err_corr"], hh["gain_vs_shuffled"])
                    with np.errstate(all="ignore"):
                        rho2, pv2 = spearmanr(hh["family_err_corr"], hh["gain_vs_tuned"].fillna(0))
                    L.append(f"**@{lrn}**: Spearman ρ(hata kor., kazanç vs rastgele) = {rho:+.2f} (p = {_fmt_p(pv)}), "
                             f"ρ(hata kor., kazanç vs tuned) = {rho2:+.2f} (p = {_fmt_p(pv2)}), n = {len(hh)} set.\n")
                byt = hh.groupby("family_type")[["gain_vs_shuffled", "gain_vs_tuned"]].mean()
                if len(byt) > 1:
                    L.append(_md(["aile tipi", "ort. kazanç vs rastgele", "ort. kazanç vs tuned"],
                                 [[t, f"{r.gain_vs_shuffled:+.3f}", f"{r.gain_vs_tuned:+.3f}"]
                                  for t, r in byt.iterrows()]) + "\n")

    # ---- method x learner matrix (primary metric)
    L.append("## Yöntem × öğrenici (birincil metrik, ortalama ± SS)\n")
    L.append("Yalnız birincil füzyonlar. Bütün füzyonlar ve metrikler `summary.csv` içinde.\n")
    for ds in datasets:
        pm = metric_of[ds]
        s = summary[(summary["dataset"] == ds) & _bool_map(summary["method_id"], _is_primary)].copy()
        if not len(s):
            continue
        s["_name"] = [parse_id(m)[0] + (f"[{parse_id(m)[2]}]" if parse_id(m)[2] else "") for m in s["method_id"]]
        s["_lrn"] = [parse_id(m)[1] for m in s["method_id"]]
        best = s[f"{pm}_mean"].max()
        order = (s.groupby("_name")[f"{pm}_mean"].max().sort_values(ascending=False).index)
        rows = []
        for nm in order:
            row = [f"`{nm}`"]
            for lrn in learners:
                h = s[(s["_name"] == nm) & (s["_lrn"] == lrn)]
                if not len(h):
                    row.append("–")
                    continue
                r = h.iloc[0]
                cell = f"{_fmt(r[f'{pm}_mean'])} ± {_fmt(r[f'{pm}_sd'])}"
                if np.isclose(r[f"{pm}_mean"], best):
                    cell = f"**{cell}**"
                row.append(cell)
            h0 = s[s["_name"] == nm].iloc[0]
            row += [_fmt(h0.get("n_views", np.nan), 1), _fmt(h0.get("n_features_used", np.nan), 0)]
            rows.append(row)
        L.append(f"### `{ds}` — {pm}\n")
        L.append(_md(["yöntem"] + [f"@{x}" for x in learners] + ["view", "kullanılan feature"], rows) + "\n")

    def section(comp, title, intro, metrics_shown=None):
        if not len(pair) or comp not in set(pair["comparison"]):
            return
        t = pair[pair["comparison"] == comp]
        L.append(f"## {title}\n")
        if intro:
            L.append(intro + "\n")
        boot = comp in BOOTSTRAP_COMPARISONS
        for ds in list(dict.fromkeys(t["dataset"])):
            ms = metrics_shown or (["group_average_precision", "average_precision"]
                                   if metric_of.get(ds) == "group_average_precision" or ds == "ALL"
                                   else ["average_precision"])
            for m in ms:
                sub = t[(t["metric"] == m) & (t["dataset"] == ds)]
                rows = _pair_rows(t, m, ds)
                if boot:
                    rows = [r + [_boot_cell(x)] for r, (_, x) in zip(rows, sub.iterrows())]
                if rows:
                    L.append(f"**{m} · {ds}**\n")
                    L.append(_md(PAIR_HEADERS + (["cluster bootstrap fark [%95 GA]"] if boot else []),
                                 rows) + "\n")

    section("gate_a_vs_pool_random", "Ayrıntı: Gate A", "Bütün füzyon varyantları; bootstrap yalnız birincil füzyonlar.")
    section("e1_anchor_contribution", "Ayrıntı: E1 anchor katkısı", "")
    section("e3_vs_single_model", "Ayrıntı: E3 / Gate B", "Bootstrap yalnız `full_tuned` ve `pool_auto` referansları için.")
    section("e4_learner_vs_rf", "Ayrıntı: E4 öğrenici karşılaştırması", "")
    section("domain_vs_shuffled", "Ayrıntı: alan view'ları vs rastgele eşlenik", "")
    section("e7_vs_boosting", "Ayrıntı: E7 gradient boosting'e karşı", "")
    section("e5_meta_level", "Ayrıntı: E5 meta seviye", "Bootstrap yalnız select / stacking ve ana yöntemler için.")
    section("e6_learner_diversity", "Ayrıntı: E6 öğrenici çeşitliliği", "")
    section("family_vs_graph", "Ayrıntı: alan view'ları vs graph view'ları", "")
    section("v01_graph_vs_random", "Ayrıntı: V0.1 graph − rastgele ikizi", "")
    section("multimodel_vs_ensemble", "Multimodel ve ensemble feature selection", "")
    section("vs_fpocket19", "Yalnızca 19 Fpocket feature'ı ile tek modele karşı (allosite)",
            "B = `fpocket19@<öğrenici>`. `mef_views` yayımlanan dört MEF-AlloSite feature setidir.")
    section("fusion_vs_mean", "Füzyon varyantları − eşit ağırlık (ikincil)", "Aynı view modelleri.",
            metrics_shown=["average_precision"])

    # ---- pool / selection stability
    feats_path = out / "selected_features.csv"
    if feats_path.exists():
        fs = pd.read_csv(feats_path)
        if len(fs):
            st = _feature_stability(fs)
            st.to_csv(out / "selection_stability.csv", index=False)
            L.append("## Seçim kararlılığı (tekrarlar arası)\n")
            L.append("Her fit'te seçilen feature kümesinin (local view'ların birleşimi = union anchor) "
                     "tekrarlar arası ortalama ikili Jaccard benzerliği. Tekrarlar farklı eğitim alt "
                     "örnekleri kullanır; 1 = her seferinde aynı küme.\n")
            for ds in dict.fromkeys(st["dataset"]):
                sub = st[st["dataset"] == ds]
                rows = [[f"`{r.method}@{r.learner}`", r.runs, _fmt(r.n_selected, 0),
                         _fmt(r.jaccard_across_runs, 2)] for _, r in sub.iterrows()]
                L.append(f"**{ds}**\n")
                L.append(_md(["yöntem", "tekrar", "ort. seçilen", "Jaccard (tekrarlar arası)"], rows) + "\n")
                ref = fs[(fs["dataset"] == ds) & (fs["method"] == "pool_auto")]
                if len(ref):
                    cnt = pd.Series([f for x in ref["features"] for f in str(x).split("|")]).value_counts()
                    top = cnt.head(15)
                    L.append(f"`pool_auto` içinde en sık seçilen feature'lar ({len(ref)} fit): "
                             + ", ".join(f"`{k}` ({v})" for k, v in top.items()) + "\n")

    views_path = out / "views.csv"
    if views_path.exists():
        v = pd.read_csv(views_path)
        if "learner" not in v:
            v["learner"] = "rf"
        v = v[v["oof_roc_auc"].notna()]
        if len(v):
            v["is_anchor"] = v["level"].astype(str).str.startswith("anchor")
            loc = v[~v["is_anchor"]]
            g = loc.groupby(["dataset", "method", "learner"], sort=False).agg(
                n_views=("view", lambda x: len(x) / loc.loc[x.index, "run"].nunique()),
                view_size=("n_features", "mean"), view_auc=("oof_roc_auc", "mean"),
                view_auc_min=("oof_roc_auc", "min"), view_auc_max=("oof_roc_auc", "max"),
                err_corr=("mean_error_corr", "mean"), disagreement=("mean_disagreement", "mean"),
                fold_jaccard=("oof_mean_jaccard", "mean"),
            ).reset_index()
            if "oof_mean_ari" in raw:
                ari = (raw.assign(_ds=base_ds).drop_duplicates(["_ds", "run", key_col])
                       .groupby(["_ds", "method", "learner"])["oof_mean_ari"].mean())
                g["fold_ari"] = [ari.get((d, m, l), np.nan) for d, m, l in zip(g["dataset"], g["method"], g["learner"])]
            else:
                g["fold_ari"] = np.nan
            g.to_csv(out / "view_diversity.csv", index=False)
            L.append("## View kalitesi, çeşitlilik ve fold kararlılığı (eğitim içi OOF)\n")
            L.append("Local view'lar (anchor'lar hariç). Hata korelasyonu bütün base modeller arasındadır; "
                     "düşük = farklı hatalar. **fold Jaccard**: iç fold'larda yeniden kurulan view'ların dış "
                     "view'larla örtüşmesi (içerik / Hungarian eşleme). **fold ARI**: feature→view atamasının "
                     "etiket permütasyonundan bağımsız uyumu (0 ≈ rastgele, 1 = aynı bölme). Not: `rg_random` ve "
                     "`*_shuffled` kontrolleri feature başına sabit rastgele anahtar kullandığı için yapıları gereği "
                     "kararlıdır; kararlılık karşılaştırması graph yöntemleri arasında (balanced vs consensus) yapılmalı.\n")
            for ds in dict.fromkeys(g["dataset"]):
                rows = [[f"`{r.method}@{r.learner}`", _fmt(r.n_views, 1), _fmt(r.view_size, 0), _fmt(r.view_auc),
                         f"{_fmt(r.view_auc_min)}–{_fmt(r.view_auc_max)}", _fmt(r.err_corr),
                         _fmt(r.disagreement), _fmt(r.fold_jaccard, 2), _fmt(r.fold_ari, 2)]
                        for _, r in g[g["dataset"] == ds].iterrows()]
                L.append(f"**{ds}**\n")
                L.append(_md(["yöntem", "view", "ort. view boyutu", "ort. view AUC", "view AUC aralığı",
                              "hata korelasyonu", "uyuşmazlık", "fold Jaccard", "fold ARI"], rows) + "\n")

    fpath = out / "fusion_scores.csv"
    if fpath.exists():
        fsc = pd.read_csv(fpath)
        if len(fsc):
            L.append("## Füzyon seçimi (meta-seviye CV, eğitim içi)\n")
            L.append("Her multi-view fit'te bütün füzyonlar OOF tahminleri üzerinde ikinci bir CV ile puanlanır "
                     "(base modeller yeniden eğitilmez). **seçilme oranı**: `select`'in o füzyonu seçtiği fit "
                     "oranı; **meta-CV**: ortalama dürüst eğitim-içi skor; **test**: aynı füzyonun dış test "
                     "birincil metriği. Meta-CV sıralaması test sıralamasını izliyorsa seçim mekanizması güvenilirdir.\n")
            test_map = {}
            for d in datasets:
                pm = metric_of[d]
                sub = raw[raw["dataset"] == d]
                base = d.rsplit("_test", 1)[0] if "_test" in d else d
                for (m, l, f), v in sub.groupby(["method", "learner", "fusion"])[pm].mean().items():
                    test_map.setdefault((base, m, l, f), []).append(v)
            rows_all = []
            for (ds_, fz), g in fsc.groupby(["dataset", "fusion"], sort=False):
                tv = [np.mean(test_map[(ds_, m, l, fz)]) for m, l in zip(g["method"], g["learner"])
                      if (ds_, m, l, fz) in test_map]
                rows_all.append({"dataset": ds_, "fusion": fz, "selected_rate": float(g["selected"].mean()),
                                 "meta_cv": float(g["meta_cv_score"].mean()),
                                 "test": float(np.mean(tv)) if tv else np.nan})
            fs_tab = pd.DataFrame(rows_all)
            fs_tab.to_csv(out / "fusion_selection.csv", index=False)
            for ds_ in dict.fromkeys(fs_tab["dataset"]):
                sub = fs_tab[fs_tab["dataset"] == ds_].sort_values("meta_cv", ascending=False)
                rho = sub[["meta_cv", "test"]].corr(method="spearman").iloc[0, 1] if sub["test"].notna().sum() > 2 else np.nan
                L.append(f"**{ds_}** (meta-CV ↔ test Spearman ρ = {_fmt(rho, 2)})\n")
                L.append(_md(["füzyon", "seçilme oranı", "meta-CV", "test"],
                             [[f"`{r.fusion}`", f"{r.selected_rate:.0%}", _fmt(r.meta_cv), _fmt(r.test)]
                              for r in sub.itertuples()]) + "\n")
            if "anchor_cv_weight" in raw:
                aw = raw.drop_duplicates(["dataset", "run", "method_key"]).dropna(subset=["anchor_cv_weight"])
                if len(aw):
                    t = aw.groupby(["dataset"])["anchor_cv_weight"].agg(["mean", lambda x: (x == 0).mean()])
                    L.append("**`anchor_cv` ile seçilen anchor payı** (0 = anchor kapatıldı):\n")
                    L.append(_md(["veri seti", "ortalama pay", "kapatılma oranı"],
                                 [[d, _fmt(r.iloc[0], 2), f"{r.iloc[1]:.0%}"] for d, r in t.iterrows()]) + "\n")

    if len(ranks):
        L.append("## Ortalama sıralar (birincil füzyonlar)\n")
        L.append(f"Değerlendirme seti × tekrar blokları ({fried_ap['blocks']} blok; yalnız bütün bloklarda "
                 f"bulunan yöntemler). Friedman: AP χ² = {_fmt(fried_ap['chi2'], 2)}, p = "
                 f"{_fmt_p(fried_ap['p'])}; ROC AUC χ² = {_fmt(fried_auc['chi2'], 2)}, p = "
                 f"{_fmt_p(fried_auc['p'])}. Bloklar bağımsız değildir; tanımlayıcıdır.\n")
        rows = [[f"`{r.method_id}`", _fmt(r.mean_rank_ap, 2), _fmt(r.average_precision_mean),
                 _fmt(r.mean_rank_auc, 2), _fmt(r.roc_auc_mean)] for _, r in ranks.iterrows()]
        L.append(_md(["yöntem", "ort. sıra (AP)", "AP", "ort. sıra (AUC)", "ROC AUC"], rows) + "\n")

    if summary_lines:
        verdict = pd.DataFrame(summary_lines, columns=["comparison", "method_a", "method_b", "n_better",
                                                       "n_worse", "n_sets", "mean_diff"])
        verdict.to_csv(out / "gate_verdicts.csv", index=False)

    L.append("## Dosyalar\n")
    L.append("- `raw_results.csv`: değerlendirme seti × tekrar × yöntem × öğrenici × füzyon test metrikleri\n"
             "- `summary.csv`, `ranks.csv`, `view_diversity.csv`, `gate_verdicts.csv`\n"
             "- `pairwise_stats.csv`: eşli karşılaştırmalar (t-testleri, Holm, Cohen d/dz, GA, cluster bootstrap)\n"
             "- `anchors.csv` / `anchor_diagnostics.csv`: anchor modellerin OOF katkısı (Gate D)\n"
             "- `domain_view_conditions.csv`: veri seti başına aile çeşitliliği ve kazançlar (ne zaman işe yarar analizi)\n"
             "- `fusion_scores.csv` / `fusion_selection.csv`: her fit'te bütün füzyonların meta-CV skoru ve seçimi\n"
             "- `selected_features.csv` / `selection_stability.csv`: her fit'te seçilen feature'lar\n"
             "- `views.csv`: her fit için view'lar, ağırlıklar, OOF skorları, fold Jaccard\n"
             "- `predictions/<set>_run<k>.npz`: test olasılıkları (float64), `y_true`, `groups`\n"
             "- `datasets.csv` (feature rejimi dahil), `run_config.json`\n")
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")
    return out / "report.md"
