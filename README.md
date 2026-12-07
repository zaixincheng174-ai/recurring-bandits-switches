# Decoupling Actions from Switches in Recurring Stochastic Bandits

Official code, configurations, archived experiment outputs, and reproduction scripts for the JMLR submission:

> **Decoupling Actions from Switches in Recurring Stochastic Bandits: Minimax Theory, Compromise-Resistant Active Sets, and Two-Rate Bayesian Consolidation**  
> Zaixin Cheng (Western University)

## Overview

In many sequential decision problems—recommender systems serving recurring user segments, online classifiers under alternating labeling rubrics, or controllers cycling through operating modes—a learner chooses among $A$ actions while the hidden reward distribution switches at most $L$ times ($K = L + 1$ segments) across a small library of at most $M$ recurring regimes. Without recurrence, minimax dynamic regret scales as $\widetilde{\Theta}(\min\{T, \sqrt{AKT}\})$, multiplying actions by switches.

This repository accompanies our theoretical and empirical study of recurring stochastic bandits without dwell-time, gap, or detectability assumptions:

1. **Exact VMAT implementation and feasibility audit (`experiments/tier1/`, `scripts/run_vmat_audit.py`):** Exact implementation of *Vote-Thresholded Multi-Scale Active-Set Tracking* (VMAT), which attains the minimax rate $\widetilde{\Theta}(\min\{T, \sqrt{AT} + \sqrt{KT}\})$ for $M = 2$ recurring Bernoulli regimes, together with all 13 deterministic specification checks and the finite-horizon feasibility audit showing zero eligible verification scales up to $T = 10^{12}$.
2. **Synthetic theory stress tests (`experiments/tier1/`):** Finite-switch compromise stress test (immediate admission flooding vs. VMAT-Lite vs. Two-Rate mTS), independent $A$ and $K$ sweeps, late-arrival tests, the offset-library scaling family ($\mcard = 1$), and linear-programming diagnostics for the known-library DEC-style quantity.
3. **Two-Rate Approximate Bayesian Consolidation (`experiments/tier2/`, `experiments/tier3a/`, `experiments/tier3b/`):** A practical approximate Bayesian filter (without frequentist regret guarantees) that separates frequent revisits of archived regimes ($r = L/T$) from rare births of new regimes ($n = M/T$), evaluated with tabular (`Two-Rate mTS`), ridge (`Two-Rate LinTS`), and shared-ReLU (`Two-Rate NeuralTS`) heads against single-rate, stationary, change-detection, sliding-window, and oracle baselines.
4. **Full table, figure, and online-appendix reproduction (`scripts/`, `results/`):** Archived experiment records (every file strictly under 50 MB) and self-contained scripts that reproduce every table, online-appendix CSV (`results/online_appendix/`), and vector data figure (Figures 3–5) in the paper.

## Installation

Python 3.10 or newer is recommended (experiments were run with Python 3.12).

```bash
git clone https://github.com/zaixincheng174-ai/recurring-bandits-switches.git
cd recurring-bandits-switches
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

To re-extract ResNet-50 / ViT-B/16 embeddings and re-run Tier 3A/3B from raw images on a GPU, also install the optional packages listed at the bottom of `requirements.txt` (`torch`, `torchvision`, `datasets`, `huggingface-hub`). All archived-result reproduction commands below run on CPU in seconds.

## Reproducing Paper Results

### 1. Exact VMAT Deterministic Verification and Feasibility Audit (~1 s, CPU)

Runs all 13 deterministic checks of VMAT's calendar, precommitted randomness, majority voting, weight doubling, aborts, counter resets, fallback guards, and a $T = 10^{24}$ nonempty-eligibility prefix test, plus the 10-configuration feasibility audit up to $T = 10^{12}$:

```bash
python scripts/run_vmat_audit.py
```

Expected output:
- `VMAT deterministic checks: 13/13 passed`
- `VMAT feasibility audit: 0/10 eligible configurations up to T=10^12`
- `PASS: Exact VMAT audit matches archived results/tier1/results_t1_vmat_audit.json.`

### 2. All Paper Tables and Online-Appendix CSVs (~2 s, CPU)

Recomputes Tables 2–6 directly from `results/` and writes the online-appendix data tables `results/online_appendix/tier3b_per_seed_diffs.csv` and `results/online_appendix/dec_libraries.csv`:

```bash
python scripts/reproduce_tables.py
```

### 3. All Data Figures: Figures 3, 4, and 5 (~5 s, CPU)

Reproduces vector PDFs (6.00 in wide, verified $\ge 9.0$ pt embedded fonts, zero text collisions) and 300-DPI PNG previews in `figures/`, together with `figures/verification.log`:

```bash
python scripts/reproduce_figures.py
```

Expected outputs in `figures/`:
- `fig3_tier1_theory.pdf` / `.png` (Tier 1: compromise stress test, offset $M$-scaling, DEC diagnostic)
- `fig4_tier2_real_mab.pdf` / `.png` (Tier 2: headline regret, MovieLens $A$-sweep crossover, 72-cell budget sensitivity)
- `fig5_tier3_contextual.pdf` / `.png` (Tier 3B: floor-132 total regret, paired floor ablation 8 vs. 132, online accuracy)
- `verification.log` (asserts 0 JSON mismatches against archived experiment records)

### 4. Re-Running Experiments from Scratch

Large raw datasets (MovieLens-20M, KuaiRec, CIFAR-100, ImageNet-R) and intermediate feature caches are omitted from the repository to stay well below GitHub's 50 MB per-file ceiling. To regenerate the raw experiment JSONs from scratch:

- **Tier 1 (CPU; smoke test ~10 s, full run ~4 min on 6 CPU workers):**
  ```bash
  python experiments/tier1/exp_tier1_theory.py --smoke --workers 4
  python experiments/tier1/exp_tier1_theory.py --workers 6
  ```
- **Tier 2 (CPU; requires downloading [MovieLens-20M](https://grouplens.org/datasets/movielens/20m/) to `data/ml-20m/ml-20m/ratings.csv` and [KuaiRec](https://kuairec.com/) small matrix to `data/kuairec_small.parquet`; full run ~18 min on 6 CPU workers):**
  ```bash
  python experiments/tier2/exp_tier2_real_mab.py --data data --workers 6
  python experiments/tier2/exp_tier2_stationary_ts.py --workers 6
  ```
- **Tier 3A and Tier 3B (GPU recommended; downloads CIFAR-100 and ImageNet-R via Hugging Face `datasets` and ImageNet-1K pretrained ResNet-50 / ViT-B/16 weights via `torchvision`):**
  ```bash
  python experiments/tier3a/exp_tier3_contextual.py prepare
  python experiments/tier3a/exp_tier3_contextual.py gate
  python experiments/tier3a/exp_tier3_contextual.py main --accept-top20-mlp-miss
  python experiments/tier3b/exp_tier3b.py
  ```

All experiment horizons, held-out seeds, validation seeds, tuning grids, capacities, and promotion floors are recorded in `configs/experiments.json`.

## Main Results Summary

All values below are reproduced directly by `python scripts/reproduce_tables.py` and match the paper verbatim (dynamic pseudo-regret; lower is better; `*` marks oracle references).

### Tier 1: Finite-Switch Compromise Stress Test ($T = 200{,}000$, $L = 400$, 5 seeds)

| Policy | $A=16$ Total | $A=16$ Post-window | $A=64$ Total | $A=64$ Post-window |
|---|---:|---:|---:|---:|
| Immediate admission (ESMS-Imm) | 13,562.1 | 7,224.0 | 14,626.2 | 7,817.2 |
| VMAT-Lite | 15,632.0 | 11,747.0 | 20,207.7 | 11,233.8 |
| **Two-Rate mTS** | **4,655.8** | **3,038.0** | **5,352.2** | **2,840.6** |
| Tuned-Single mTS | 6,045.3 | 4,923.6 | 8,669.9 | 5,358.0 |
| GLR-klUCB | 9,361.3 | 6,608.1 | 13,778.3 | 7,179.9 |
| All-Arm Fixed-Share | 13,487.2 | 7,241.0 | 15,014.6 | 7,803.8 |
| Known-2 Fixed-Share* | 10,557.6 | 6,150.9 | 10,634.8 | 6,030.1 |

### Tier 2: Recommendation-Derived Streams ($A = 100$, $L = 200$, $M = 5$, $T = 100{,}000$, 10 seeds)

| Policy | MovieLens Closed | MovieLens Open | KuaiRec Closed | KuaiRec Open |
|---|---:|---:|---:|---:|
| Two-Rate mTS | 6,308.1 | 6,223.4 | 5,028.9 | 4,610.3 |
| Tuned-Single mTS | 11,782.1 | 9,305.7 | 7,220.4 | 6,843.8 |
| **Stationary TS** | **5,004.6** | **3,935.9** | **706.0** | **694.2** |
| GLR-klUCB | 23,213.5 | 22,804.2 | 24,726.7 | 24,132.8 |
| SW-UCB | 24,848.0 | 24,547.1 | 28,322.9 | 27,982.9 |
| MASTER-UCB | 29,000.0 | 28,544.8 | 33,599.5 | 33,271.3 |
| Known-Prototype mTS* | 1,218.5 | 1,221.2 | 474.5 | 455.1 |

*Boundary:* Two-Rate mTS reduced regret by 30.4–46.5% relative to Tuned-Single mTS in all four headline settings, yet Stationary TS beat every learned switching policy in all four (and was favoured over Two-Rate mTS in 20 of 26 Tier 2 settings). On MovieLens at $A = 10$, Two-Rate mTS beat both Stationary TS and the best constant arm in hindsight (1,732.4 vs. 2,607.7 closed; 1,614.7 vs. 3,331.2 open).

### Tier 3B: CIFAR-100 Cyclic Label Shifts at Floor 132 ($T = 100{,}000$, $L = 100$, $M = 5$, $A = 20$, $d = 33$, 5 seeds)

| Policy | ResNet-50 Closed (Reg / Late Acc) | ResNet-50 Open (Reg / Late Acc) | ViT-B/16 Closed (Reg / Late Acc) | ViT-B/16 Open (Reg / Late Acc) |
|---|---:|---:|---:|---:|
| SW-LinUCB | 61,919.1 / 17.42% | 62,059.5 / 17.12% | 59,700.4 / 20.45% | 59,698.5 / 20.36% |
| CUSUM-LinUCB | 66,868.4 / 10.96% | 66,817.2 / 10.99% | 65,582.4 / 12.42% | 65,400.4 / 12.66% |
| MASTER-LinUCB | 68,545.4 / 8.87% | 68,422.6 / 8.95% | 67,514.2 / 10.23% | 67,695.1 / 9.61% |
| Residual-Pool LinUCB | 65,604.0 / 12.61% | 65,872.6 / 11.77% | 64,078.5 / 14.67% | 63,155.7 / 15.53% |
| Online LinTS | 66,744.1 / 12.42% | 63,886.9 / 11.78% | 64,280.6 / 16.21% | 56,901.4 / 12.59% |
| Tuned-Single LinTS | 62,055.2 / 19.90% | 57,596.2 / 17.74% | 60,840.4 / 21.57% | 56,901.4 / 12.59% |
| Two-Rate LinTS | **49,705.3** / **47.08%** | 52,132.3 / 25.12% | 47,982.2 / 46.54% | 48,362.2 / 26.96% |
| Two-Rate NeuralTS | 56,027.7 / 32.79% | **50,436.4** / **35.20%** | **46,719.6** / **51.82%** | **42,383.8** / **45.53%** |
| Known-Library Oracle* | 32,059.7 / 57.16% | 32,067.2 / 57.19% | 26,200.8 / 65.01% | 26,205.2 / 65.03% |

*Boundaries:* Two-Rate LinTS beat all five non-Online comparators in mean regret across all four settings (19/20 paired $t_4$ intervals below zero; ResNet-50 open vs. Tuned-Single LinTS crosses zero). At promotion floor 8 on the shorter Tier 3A schedule (capacity 8, nominal budgets), SW-LinUCB had lower mean regret than Two-Rate LinTS in all four CIFAR-100 settings (3/4 paired $t_4$ intervals excluding zero). Two-Rate NeuralTS lacks a single-rate neural control.

## Repository Layout

```text
.
├── README.md
├── LICENSE                              # MIT License
├── CITATION.cff                         # Machine-readable citation metadata
├── requirements.txt                     # Python dependencies
├── configs/
│   └── experiments.json                 # Complete Tier 1–3B hyperparameters, seeds, and grids
├── experiments/
│   ├── tier1/
│   │   ├── tabular_core.py              # Shared tabular bandit utilities and policies
│   │   ├── theory_stress_core.py        # Stress-test library builders and KL/LP helpers
│   │   ├── exp_tier1_theory.py          # Exact VMAT, VMAT-Lite, compromise, sweeps, offset & DEC
│   │   └── verify_tier1.py              # Tier 1 verification routines
│   ├── tier2/
│   │   ├── exp_tier2_real_mab.py        # MovieLens-20M and KuaiRec streams & learners
│   │   ├── exp_tier2_stationary_ts.py   # Stationary TS and hindsight-constant comparison
│   │   └── verify_tier2.py              # Tier 2 verification routines
│   ├── tier3a/
│   │   └── exp_tier3_contextual.py      # CIFAR-100 & ImageNet-R feature prep, probe gates, floor-8 runs
│   └── tier3b/
│       └── exp_tier3b.py                # CIFAR-100 floor-132 runs and paired floor ablation (8 vs. 132)
├── scripts/
│   ├── run_vmat_audit.py                # Runs VMAT 13/13 deterministic checks and T <= 10^12 audit
│   ├── reproduce_tables.py              # Reproduces Tables 2–6 and online-appendix CSVs from results/
│   └── reproduce_figures.py             # Reproduces Figures 3–5 (PDF & 300-DPI PNG) from results/
└── results/
    ├── tier1/                           # Archived Tier 1 JSON results (all < 6 MB)
    ├── tier2/                           # Archived Tier 2 JSON results (all <= 22 MB)
    ├── tier3a/                          # Archived Tier 3A JSON results (all <= 11 MB)
    ├── tier3b/                          # Archived Tier 3B JSON results (all <= 28 MB)
    └── online_appendix/
        ├── tier3b_per_seed_diffs.csv    # Per-seed held-out differences (seeds 4501–4505) & 95% CIs
        └── dec_libraries.csv            # Specifications & LP diagnostics for the 8 synthetic DEC libraries
```

## Citation

If you use this code or experimental artifacts, please cite:

```bibtex
@article{cheng2026recurring,
  author  = {Cheng, Zaixin},
  title   = {Decoupling Actions from Switches in Recurring Stochastic Bandits:
             Minimax Theory, Compromise-Resistant Active Sets, and Two-Rate
             Bayesian Consolidation},
  journal = {Journal of Machine Learning Research (submitted)},
  year    = {2026},
  url     = {https://github.com/zaixincheng174-ai/recurring-bandits-switches}
}
```

## License

Released under the [MIT License](LICENSE).
