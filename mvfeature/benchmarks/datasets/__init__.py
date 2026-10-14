"""Benchmark datasets, each with a fixed external test set.

Feature counts (raw): allosite 10 362, bace_ext ~8 500, arcene 10 000, bioresponse 1 776,
bace 1 408, atp_site 517.
"""
from ._base import BenchmarkDataset, default_cache_dir, families_by_rules
from .allosite import load_allosite
from .atp_site import load_atp_site
from .bace import load_bace, load_bace_ext
from .extra import EXTRA_LOADERS, FAMILY_TYPE, load_brca, load_gpsite, load_mfeat, load_molnet, load_rosmap
from .openml import load_arcene, load_bioresponse

LOADERS = {
    "allosite": load_allosite,         # allosteric binding-site pockets (Test 1/2/3)
    "atp_site": load_atp_site,         # ligand (ATP) binding residues
    "bace": load_bace,                 # active / inactive compounds
    "bace_ext": load_bace_ext,         # same compounds, ~8 500 block-structured features
    "bioresponse": load_bioresponse,   # OpenML molecular descriptors
    "arcene": load_arcene,             # OpenML p >> n mass spectrometry
    **EXTRA_LOADERS,                   # domain-view study: mfeat, rosmap, brca, MoleculeNet, GPSite ligands
}
DEFAULT_DATASETS = ("allosite", "atp_site", "bace", "bace_ext", "bioresponse", "arcene")
# the domain-view study: every dataset has descriptor families, three family types
FAMILY_DATASETS = ("allosite", "mfeat", "rosmap", "brca",                        # heterogeneous sources
                   "atp_site", "dna_site", "rna_site", "zn_site", "ca_site", "hem_site",  # sequence descriptors
                   "bace_ext", "bbbp", "clintox", "tox21_srmmp", "sider_hepato")  # molecular encodings


def load_dataset(name: str, cache_dir=None, **kwargs) -> BenchmarkDataset:
    if name not in LOADERS:
        raise ValueError(f"Unknown dataset '{name}'. Available: {', '.join(LOADERS)}")
    return LOADERS[name](cache_dir=cache_dir, **kwargs)


__all__ = ["BenchmarkDataset", "LOADERS", "DEFAULT_DATASETS", "FAMILY_DATASETS", "FAMILY_TYPE",
           "load_mfeat", "load_rosmap", "load_brca", "load_molnet", "load_gpsite", "load_dataset", "default_cache_dir",
           "families_by_rules", "load_allosite", "load_atp_site", "load_bace", "load_bace_ext",
           "load_bioresponse", "load_arcene"]
