# Semantic Feature Extraction from PE Headers for Malware Classification

Code, data pointers, and results for the SECRYPT 2026 short paper:

> **Semantic Feature Extraction from PE Headers for Malware Classification**
> Fabiha Jalal, Sadia Tasnim Dhruba, Md Moniruzzaman
> Islamic University of Technology (IUT) — SECRYPT 2026 (poster track)

The paper organises 60 PE-header features into seven security-rationale categories
(Structure Integrity, Execution Context, Memory Layout, Security Posture, Code
Characteristics, Resource/Import, Anomaly Indicators) and shows that the
relative importance of these features changes substantially when the benign
corpus is diversified — a finding that calls into question rankings reported
on malware-only or single-source benign data.

The 6-page camera-ready PDF is in [`paper/Semantic Feature Extraction from PE Headers for Machine Learning Based Malware Classification.pdf`](paper/Semantic%20Feature%20Extraction%20from%20PE%20Headers%20for%20Machine%20Learning%20Based%20Malware%20Classification.pdf).

## Repository layout

```
code/                           # extraction + classification pipeline
  semantic_feature_extractor.py # 60-feature LIEF-based extractor
  feature_categories.py         # the seven semantic categories
  extract_all_features.py       # batch driver (ProcessPoolExecutor)
  ml_classifier.py              # malware-only baseline
  ml_classifier_with_benign.py  # malware + benign classification
  ember_comparison.py           # EMBER (2,381 features) head-to-head
  subsystem_robustness.py       # ablations for the subsystem feature
  low_prevalence_eval.py        # PPV under deployment priors
  pefile_vs_lief_bench.py       # extractor speed benchmark
  malware_downloader.py         # MalwareBazaar batch downloader
  redownload_by_hash.py         # rebuild malware corpus from SHA-256 list
  benign_downloader.py          # SysInternals + 7-Zip downloader

data_pointers/
  malware_samples_manifest.csv  # 1,263 SHA-256 hashes (MalwareBazaar)
  benign_samples_manifest.csv   # 172 SHA-256 hashes + URLs
                                # (171 SysInternals + 1 7-Zip)

results/                        # extracted features + experiment outputs
  features_output.csv           # 60-feature vectors for all samples
  ember_comparison.json         # head-to-head metrics
  subsystem_robustness.json     # ablation metrics
  low_prevalence_metrics.json   # PPV / FPR under deployment priors
  pefile_vs_lief_benchmark.json # extractor throughput
  *.csv                         # tables 2 / 3 / 4 source data

paper/
  Semantic Feature Extraction from PE Headers for Machine Learning Based Malware Classification.pdf
                                # 6-page SECRYPT 2026 camera-ready
```

## Data sources

No PE binaries are redistributed in this repository. The two manifest CSVs
in `data_pointers/` let you rebuild the exact corpora used in the paper.

### Malware corpus — 1,263 samples

- Source: [MalwareBazaar](https://bazaar.abuse.ch) (abuse.ch)
- Manifest: `data_pointers/malware_samples_manifest.csv` (SHA-256 + URL)
- Rebuild:
  ```bash
  export MB_AUTH_KEY=<your MalwareBazaar Auth-Key>
  python code/redownload_by_hash.py \
      --hashes data_pointers/malware_samples_manifest.csv \
      --out extracted/
  ```
  MalwareBazaar samples are AES-encrypted ZIPs; the script handles
  decryption with the standard password `infected`.

### Benign corpus — 1,132 samples

The benign corpus is the union of three sources. Only the 172 binaries we
distributed are pinned by SHA-256; the 962 DikeDataset binaries are pulled
from the upstream repository.

| Source | # samples | How to obtain |
|---|---|---|
| Microsoft SysInternals | 171 | `python code/benign_downloader.py` (uses URLs from manifest) |
| 7-Zip 23.01 (x64)      | 1   | listed in benign manifest |
| DikeDataset            | 962 | `git clone https://github.com/iosifache/DikeDataset` — use `files/benign/` |

After downloading, run feature extraction:
```bash
python code/extract_all_features.py \
    --malware-dir extracted/ \
    --benign-dir  benign_samples/ \
    --out         results/features_output.csv
```

## Reproducing the paper results

Each script writes its output to `results/`. All experiments use
`random_state=42` and a stratified 80/20 split.

```bash
# 1. classification benchmark (Table 1)
python code/ml_classifier_with_benign.py

# 2. head-to-head with EMBER (Table 4)
python code/ember_comparison.py

# 3. subsystem robustness ablations (Table 3)
python code/subsystem_robustness.py

# 4. low-prevalence PPV with Wilson 95% bounds (Table 5)
python code/low_prevalence_eval.py

# 5. pefile vs LIEF extraction speed
python code/pefile_vs_lief_bench.py
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Tested on Python 3.11, scikit-learn 1.4, LIEF 0.17.3, pefile 2024.8.26,
LightGBM 4.x. Hardware in the paper: 8-core Apple Silicon.

## Citation

```bibtex
@inproceedings{jalal2026semantic,
  title     = {Semantic Feature Extraction from PE Headers for Malware Classification},
  author    = {Jalal, Fabiha and Dhruba, Sadia Tasnim and Moniruzzaman, Md},
  booktitle = {Proc.\ 23rd Int.\ Conf.\ on Security and Cryptography (SECRYPT)},
  year      = {2026},
  publisher = {SCITEPRESS}
}
```

## License

Code: MIT (see [`LICENSE`](LICENSE)).
Sample manifests are derived metadata only; the underlying PE binaries are
covered by the licenses of their respective sources.
