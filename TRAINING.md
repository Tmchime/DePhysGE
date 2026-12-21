# Training and evaluation

## Inputs

Use Python 3.11 or 3.12 on Linux with a CUDA-enabled build of PyTorch, GNU g++ with C++14 support, and R with bWGR 2.2.18 or later. Install the Python dependencies in a virtual environment.

```bash
python3 -m pip install -r requirements-train.txt
```

Download the **2026 maize prediction competition** training data from [Genomes to Fields](https://www.genomes2fields.org/). Set `G2F` to the extracted `Training_Data` directory with one file matching each pattern.

| File | Input |
| --- | --- |
| `1_Training_Trait_Data_2014_2025.csv` | Plot records, used only for splitting |
| `2_Training_Meta*.csv` | Trial metadata |
| `3_Training_Soil*.csv` | Soil measurements |
| `*full_year.csv` | Daily weather |
| `*2kSites.vcf` | Small marker panel |
| `*400kSites.vcf.gz` | High-density marker panel |

Download the [TabPFN v2 regression checkpoint](https://huggingface.co/Prior-Labs/TabPFN-v2-reg) for DualRAG. Set `TABPFN_CHECKPOINT` to the local path of `tabpfn-v2-regressor.ckpt`.

## Separate the test year

```bash
python3 run.py isolate --run split --traits "$G2F/1_Training_Trait_Data_2014_2025.csv"
```

Training reads `history.csv` (2014–2024) and `roster.csv` (2025 year, environment, hybrid and planting date) from `runs/split/`. Only the scoring command uses `private_labels.csv`. To keep the labels physically separate, supply a directory containing just the first two files to `--split-dir`.

## Fit the models

```bash
python3 run.py train --run study --data "$G2F" \
  --split-dir runs/split --checkpoint "$TABPFN_CHECKPOINT"
```

For each target year from 2018 to 2025, the training set runs from 2014 through the preceding year. The 2016 and 2017 predictions provide early retrieval anchors. Branch weights and yield calibration use only previous years. The 2025 fold uses no yield or auxiliary traits from 2025.

The two known-environment experiments use five folds of 2018–2024 trials plus 2014–2017 history. G+E+ assigns observations within each environment and scores previously seen hybrids. G−E+ groups by hybrid and removes test hybrids from the early history. Both use fixed branch weights.

## Evaluate the held-out predictions

```bash
python3 run.py score --run study --labels runs/split/private_labels.csv --figures
```

The scorer averages plot replicates for each hybrid and environment. Of 10,887 predictions, 10,694 have observed yields across 24 environments. Tables and figures are written to `runs/study/evaluation/`.
