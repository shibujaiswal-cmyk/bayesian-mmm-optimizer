# Bayesian Marketing Mix Modeling & Budget Optimizer

**Live Demo:** [Bayesian MMM & Budget Optimizer](https://bayesian-mmm-optimizer-pavlzt9tzg32tapddrysaq.streamlit.app)

An end-to-end Marketing Mix Modeling (MMM) and constrained budget reallocation web app built with Python, PyMC-Marketing, SciPy (SLSQP), FastAPI, Plotly, and Streamlit. It supports both an offline Bayesian MCMC posterior demo model and a fast self-serve bootstrap mode for custom CSV uploads.

## Key Features

- **Executive ROAS:** Inspect channel-level revenue contributions and return on ad spend.
- **Saturation & Adstock:** Visualize adstock carryover and diminishing-returns saturation curves.
- **Live Budget Simulator:** Reallocate total media spend with min/max channel guardrails (Meta Ads, Google Search, YouTube, Email) using SLSQP optimization with marginal-ROAS equalization.
- **Upload Any CSV & Model Health:** Run automated data-validation checks (column mapping, daily-to-weekly resampling, VIF multicollinearity checks, and date continuity) with a fast variable-projection bootstrap fit.

## Quality Gates & Validation

| Quality Gate | Target | Demo Result |
| :--- | :--- | :--- |
| Divergent Transitions | `0` | `0` |
| Max R-hat | `< 1.01` | `1.0095` |
| Min Bulk / Tail ESS | `> 1,000` | `331 / 321` |
| 12-Week Holdout R² | `> 0.80` | `0.9475` |
| 12-Week Holdout MAPE | `< 10.0%` | `1.62%` |

*Note: The committed demo posterior (`data/artifacts/demo_mmm_model.nc`) uses `draws = 250` (~46.1 MB) to stay under GitHub's recommended 50 MB file-size limit; full MCMC sampling is typically used to clear the ESS target.*

On the self-serve sample dataset (`sample_mmm_weekly.csv`), the **Fast Bootstrap** engine (200 draws) fits in **0.14s** with a 12-week holdout R² of **0.954**, **100%** 95% CI coverage, and **1.48%** MAPE.

## Core Modules

- `config.py` — Configuration and model defaults
- `data_gen.py` — Synthetic dataset generation
- `validation.py` — Automated CSV checks, column mapping, and resampling
- `model.py` — Offline Bayesian MCMC modeling with PyMC-Marketing
- `fast_fit.py` — Fast variable-projection bootstrap solver for uploaded CSVs
- `optimizer.py` — Constrained budget reallocation via SLSQP
- `app/streamlit_app.py` — 4-tab interactive Plotly and Streamlit interface

## Local Setup

1. Create and activate a Python virtual environment, then install dependencies from `requirements.txt`.
2. Run the automated test suite:

   ```bash
   python -m pytest tests/ -q