# Fast Rates for Offline KL Regularized Markov Decision Processes

Official extended paper and reproducibility code for **AAAI-27** Main Technical Track paper:

> **Fast Rates for Offline KL Regularized Markov Decision Processes**  
> Pengyu Chen, Minye Huang, Wenyu Yuan, Haozhuo Zheng, Yang Liu*  
> *Harbin Institute of Technology*  
> Proceedings of the 41st AAAI Conference on Artificial Intelligence (AAAI-27)

- **Extended Version PDF (Main Paper + Complete Appendices A–E)**: [`paper_extended.pdf`](paper_extended.pdf)
- **Extended Version LaTeX Source**: [`paper/paper_extended.tex`](paper/paper_extended.tex)

---

## Overview

We study the empirical soft policy obtained by plugging offline reward and transition estimates into the KL-regularized Bellman equations in finite-horizon tabular MDPs. Under target support coverage:

1. **Exact $1/n$ fast rate**: We identify an action-centered problem parameter $\Gamma = \sum_{x:w_x>0} w_x \sigma_x^2 / \mu_x$ and prove the exact asymptotic leading loss
   $$\lim_{n \to \infty} n \, \mathbb{E}_{\mathcal{D}}[\mathcal{L}(\widehat{\pi})] = \frac{\eta \Gamma}{2}.$$
2. **Tight horizon scaling**: We establish $\Gamma \le C_{\mathrm{row}} H \kappa_{\mathrm{vis}} \le C_{\mathrm{row}} H^2$, characterizing the transition from linear ($O(H)$) to worst-case quadratic ($\Theta(H^2)$) horizon dependence with a matching minimax lower bound.
3. **Finite-sample fast rate & data-based locality check**: We construct an observable action-centered interval bound $\widehat{L}_{\mathrm{ACI}}(\eta)$ from offline trajectories to certify the local KL curvature condition $B_\star(\widehat{Q}-Q^\star) \le c$ and guide conservative selection of $\eta$.

---

## Repository Structure

| Path | Description |
|---|---|
| [`paper_extended.pdf`](paper_extended.pdf) | Full 20-page extended paper with complete theoretical proofs (Appendices A–D) and full experimental tables & nonuniform behavior policy tests (Appendix E) |
| [`paper/`](paper/) | Self-contained LaTeX source (`paper_extended.tex`, `references.bib`, `figures/`) |
| [`kl_mdp/`](kl_mdp/) | Shared numerical library: empirical soft Bellman DP, exact $\Gamma$ evaluation, synthetic MDPs, and the Section 4.3 ACI locality certificate |
| [`experiment_1_rate.py`](experiment_1_rate.py) | **Experiment 1** (Section 5.2): $1/n$ sample-size scaling across varying $H$, $|\mathcal{S}|$, and $|\mathcal{A}|$ |
| [`experiment_2_constant.py`](experiment_2_constant.py) | **Experiment 2** (Section 5.3): Calibration against the exact $\eta\Gamma/(2n)$ constant across 40 MDPs |
| [`experiment_3_horizon.py`](experiment_3_horizon.py) | **Experiment 3** (Section 5.4): Controlled branch-hold-reset horizon scaling ($\beta \in [0, 1]$) |
| [`experiment_4_locality.py`](experiment_4_locality.py) | **Experiment 4** (Section 5.5): Data-based locality certificate $\widehat{L}_{\mathrm{ACI}}(\eta)$ and $\eta$ selection |
| [`experiment_5_nonuniform.py`](experiment_5_nonuniform.py) | **Additional Tests** (Section 5.3 & Appendix E.6): Nonuniform behavior policies ($p \in \{0.01, 0.10, 0.80\}$) |
| [`run_all_smoke.py`](run_all_smoke.py) | Deterministic unit tests and quick smoke verification of all core experiments |
| [`verify_reported_results.py`](verify_reported_results.py) | Verifies SHA-256 checksums of `frozen_results/` and recomputes all headline numbers in the paper |
| [`plot_paper_figures.py`](plot_paper_figures.py) | Reproduces vector PDF figures (`exp1`–`exp4`) from `frozen_results/` |
| [`frozen_results/`](frozen_results/) | Frozen formal simulation CSV outputs and summary tables |

---

## Quick Start

### 1. Environment Setup

The simulation and verification scripts are CPU-only (`numpy` is the only required dependency for running experiments; `pandas` and `matplotlib` are used only by `plot_paper_figures.py`):

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Audit Frozen Formal Results (Instant)

Verify the SHA-256 hashes of the formal simulation outputs in `frozen_results/` and independently recompute every headline slope, correlation, and certificate statistic reported in the paper:

```bash
python verify_reported_results.py
```

### 3. Run Quick Smoke Verification (< 30s on CPU)

Run deterministic unit checks (RNG reproducibility, $L_1$ simplex extrema, zero-oracle-leakage check on `robust_interval_certificate`) and small-scale smoke runs of Experiments 1–4 + nonuniform behavior tests:

```bash
python run_all_smoke.py
python experiment_5_nonuniform.py --mode smoke
```

### 4. Run Full Paper-Scale Simulations

```bash
python experiment_1_rate.py --mode formal
python experiment_2_constant.py --mode formal
python experiment_3_horizon.py --mode formal
python experiment_4_locality.py --mode formal
python experiment_5_nonuniform.py --mode formal
```

### 5. Regenerate Paper Figures

```bash
python plot_paper_figures.py
```

---

## Citation

```bibtex
@inproceedings{chen2027fastrates,
  title     = {Fast Rates for Offline {KL} Regularized {Markov} Decision Processes},
  author    = {Chen, Pengyu and Huang, Minye and Yuan, Wenyu and Zheng, Haozhuo and Liu, Yang},
  booktitle = {Proceedings of the 41st AAAI Conference on Artificial Intelligence (AAAI-27)},
  year      = {2027}
}
```

## License

This project is released under the [MIT License](LICENSE).
