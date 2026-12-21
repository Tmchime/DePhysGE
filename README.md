# DePhysGE

[中文版](README.zh-CN.md)

DePhysGE predicts maize hybrid yield across environments using field trials from the [Genomes to Fields](https://www.genomes2fields.org/) initiative. It estimates how hybrids rank within each trial and converts those scores to grain yield in Mg/ha.

Four branches draw on three sources of information.

- **Genetic effects and environmental interactions.** MK-GE estimates a multi-kernel reaction norm. SymAMMI represents genotype–environment interactions with a bilinear network whose prediction is invariant to the order of the two parents.
- **Crop physiology.** DePhys-ODE separates a linear genetic main effect from the response to daily weather, with flowering time as an auxiliary training target.
- **Historical trials.** DualRAG retrieves related observations in two feature spaces. For each prediction year, the framework estimates branch weights from earlier out-of-fold predictions and shrinks them toward a fixed prior.

Parent effects supply scores when marker profiles are missing. Dual-Baseline calibration combines the long-term yield trend and the recent mean with the predicted within-trial ranking.

## Main results

Table 1 reports within-environment Pearson correlations. G+ and G− denote hybrids seen and unseen in training. E+ denotes five-fold validation within known environments. E− denotes prediction in future years. The two E− columns cover 2018–2024. Each rolling estimate gives equal weight to environments within a year and then to years.

| Model | G+E+ | G−E+ | G+E− | G−E− | 2018–2024 | 2025 | 2018–2025 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GBLUP | 0.3566 | 0.2888 | 0.4134 | 0.1183 | 0.2558 | 0.4364 | 0.2784 |
| GBLUP-G×E | 0.3944 | 0.3320 | 0.4505 | 0.1358 | 0.2772 | 0.4471 | 0.2985 |
| RKHS-G×E | 0.4049 | 0.3480 | 0.4444 | 0.1829 | 0.3000 | 0.4830 | 0.3228 |
| BayesB | 0.3441 | 0.2577 | 0.4030 | 0.1020 | 0.2350 | 0.4107 | 0.2570 |
| CatBoost | 0.3768 | 0.3090 | 0.4306 | 0.1536 | 0.2835 | 0.4413 | 0.3032 |
| LightGBM | 0.4095 | 0.3305 | 0.4394 | 0.1536 | 0.2913 | 0.4617 | 0.3126 |
| TabM | 0.3908 | 0.3345 | 0.4351 | 0.1533 | 0.2808 | 0.4518 | 0.3022 |
| mm + ZSEMF | 0.2419 | 0.2317 | 0.3109 | 0.0481 | 0.1193 | 0.0782 | 0.1142 |
| MegaSEM | 0.2719 | 0.2451 | 0.4058 | 0.1571 | 0.2514 | 0.4048 | 0.2706 |
| **DePhysGE** | **0.4178** | **0.3650** | **0.4586** | **0.2126** | **0.3193** | **0.4920** | **0.3409** |

Rolling validation covers 87,871 hybrid–environment pairs in 189 environments. The 2025 test covers 10,694 scored pairs in 24 environments. The eight-year column includes 2025. See the [model registry](reference/table_s1.csv) for the component and ablation results.

## Repository layout

| Path | Purpose |
| --- | --- |
| `run.py` | Command-line interface |
| `dephysge/` | Data preparation, models, calibration, evaluation and plotting |
| `native/` | C++ sampler for BayesB and R implementations of the competition baselines |
| `reference/` | Environment-level results, projection coordinates, branch weights and model registry |
| `tests/` | Tests on synthetic data and published summary statistics |

## Quick start

Use Python 3.11 or 3.12 in a virtual environment. Run the following commands from the repository root. The included summaries are sufficient to reproduce the tables and figures.

```bash
python3 -m pip install -r requirements.txt
python3 run.py replay --run paper --figures
python3 run.py test
```

Open `runs/paper/table1_leaderboard.csv` for the benchmark, `table1_paired_ci.csv` for paired bootstrap intervals and `calibration.csv` for yield errors. The eight TIFF figures are in `runs/paper/figures/`. Omit `--figures` for tables only. Use `--overwrite` to replace an earlier run of the same command. Tests that require training libraries are skipped when those libraries are absent.

## Training from trial data

[Training guide](TRAINING.md) covers the G2F files, the held-out year, model fitting and evaluation.

## Citation

Provisional BibTeX entry for the manuscript.

```bibtex
@unpublished{fu_dephysge,
  author = {Fu, Rao},
  title  = {{DePhysGE}: Combining Genetic Effects and Decoupled Crop-Physiology Constraints for Maize Genotype-by-Environment Yield Prediction},
  note   = {Manuscript}
}
```

## License

The code is available under the [MIT License](LICENSE). The G2F data and pretrained model weights are distributed separately under their respective terms.
