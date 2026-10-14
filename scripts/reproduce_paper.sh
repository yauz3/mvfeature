#!/usr/bin/env bash
# Reproduce the benchmark of the paper (14 problems, 5 repeats). Run from the repository root:
#     pip install -e ".[all]"
#     nohup bash scripts/reproduce_paper.sh > reproduce.log 2>&1 &
# Datasets are downloaded on first use (~1 GB incl. allosite, cache: ~/.cache/mvfeature or $MVFEATURE_CACHE).
# Total CPU time is roughly 1-2 days; the three groups run in parallel.
set -u
J=${J:-$(( $(nproc) / 3 ))}; [ "$J" -lt 1 ] && J=1
R="--repeats 5 --resume --n-jobs $J"
HET="allosite rosmap brca"
SEQ="atp_site dna_site rna_site zn_site ca_site hem_site"
MOL="bace_ext bbbp clintox tox21_srmmp sider_hepato"
group () {
  local n=$1; shift
  python -m mvfeature.benchmarks.run --profile v5 --estimators rf et --boost xgb lgbm cat $R --datasets "$@" --out "r5_$n"
  python -m mvfeature.benchmarks.run --profile v6_boost --estimators xgb lgbm cat --no-oof $R --datasets "$@" --out "r6b_$n"
  python -m mvfeature.benchmarks.run --profile v6_rfet --estimators rf et $R --datasets "$@" --out "r6r_$n"
}
group hetero $HET > log_hetero.txt 2>&1 &
group seq $SEQ > log_seq.txt 2>&1 &
group mol $MOL > log_mol.txt 2>&1 &
wait
python -m mvfeature.benchmarks.merge r5_hetero r5_seq r5_mol r6b_hetero r6b_seq r6b_mol r6r_hetero r6r_seq r6r_mol \
       --out results_paper
python -m mvfeature.benchmarks.paper results_paper --out results_paper/paper
echo "done: results_paper/paper/paper_tables.md"
