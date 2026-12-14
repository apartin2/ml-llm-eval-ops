# ML & LLM Eval Ops

Production evaluation, calibration, tabular/embedding drift detection, and CI/CD regression gates for hybrid ML + RAG systems.

## Planned Series (3 Parts)
1. **Part 1 (Free):** *Why Accuracy & BLEU Lie: Building a Calibrated LLM-as-a-Judge Pipeline* — human-label agreement, position-bias swaps, and Cohen's kappa.
2. **Part 2 (Paywalled):** *Data Drift vs. Concept Drift in Hybrid ML + RAG Systems* — PSI/Wasserstein on tabular features and embedding centroid shift on queries.
## Observed Benchmark (`scripts/run_eval_ops_benchmark.py`)
- **Judge Calibration (`240` held-out eval rows):** `cohen_kappa = 0.7704`, Platt calibration cuts `ECE` from `0.1856` -> `0.0744` and Brier from `0.1002` -> `0.0619`, with Rogan-Gladen prevalence adjustment (`0.6917` raw -> `0.5646` adjusted vs. `0.6208` human).
- **Drift Diagnostics:**
  - Tabular: `PSI = 0.0307` (`ok`) vs. `PSI = 0.4060` (`alert`, `KS p = 0.0`).
  - Embeddings: `MMD² = -0.00262` (`p = 0.8806`, no drift) vs. `MMD² = 0.03257` (`p = 0.005`, drift detected).
  - Concept drift: `brier_delta = +0.1934` (`0.0777` -> `0.2712`, detected).
- **CI/CD Release Gates:** Passes clean candidate (`+4.0 pp`, `95% CI [-2.5 pp, +10.0 pp]`, `172.65 ms` p95) and blocks regressed candidate (`-20.0 pp`, `657.4 ms` p95, `$3.40/1k`, `0.95` schema).

## Quick start
```bash
python -m pip install -e ".[dev]"
pytest -q
python scripts/run_eval_ops_benchmark.py
```
