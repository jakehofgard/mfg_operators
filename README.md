# `mfg_operators`: Operator Learning for Families of Finite-State Mean-Field Games

Code for **"Operator Learning for Families of Finite-State Mean-Field Games"** by William Hofgard, Asaf Cohen, and Mathieu Laurière.

- **Preprint (arXiv):** https://arxiv.org/abs/2602.13169
- **Video Presentation:** https://www.youtube.com/watch?v=-a7-QBnKCgg

---

## Overview

Finite-state, continuous-time mean-field games (MFGs) over $d$ states $\{1, \ldots, d\}$ and horizon $[0, T]$ are characterized by a coupled forward–backward system of ordinary differential equations (Equation 2.3 in the paper):
- **Backward Hamilton–Jacobi–Bellman (HJB) equation** for the representative player's value function $u^{\eta, \kappa} : [0, T] \times [d] \to \mathbb{R}$, with terminal condition $u^{\eta, \kappa}(T, x) = g_\kappa(x, \mu^{\eta, \kappa}(T))$.
- **Forward Kolmogorov–Fokker–Planck (KFP) equation** for the population distribution $\mu^{\eta, \kappa} : [0, T] \to \mathcal{P}([d])$, with initial distribution $\mu^{\eta, \kappa}(0, x) = \eta(x)$ and transition rates determined by the optimal rate selector $\gamma^*_\kappa(x, \Delta_x u^{\eta, \kappa}(t, \cdot))$.

Rather than solving each MFG instance from scratch or discretizing the nonlinear master equation directly, we learn the **flow map** operator (Definition 3):

$$\Phi : [0, T] \times \mathcal{P}([d]) \times \mathcal{K} \to \mathbb{R}^d, \qquad (t, \eta, \kappa) \mapsto u^{\eta, \kappa}(t, \cdot),$$

which maps any evaluation time $t \in [0, T]$, initial population distribution $\eta \in \mathcal{P}([d])$, and cost parameter vector $\kappa \in \mathcal{K} \subseteq \mathbb{R}^k$ to the equilibrium value vector at time $t$. From a learned value trajectory $\widehat{u}^{\eta, \kappa}$, the equilibrium feedback controls $\widehat{\alpha}_y(t, x) = \gamma^*_{\kappa, y}(x, \Delta_x \widehat{u}^{\eta, \kappa}(t, \cdot))$ and equilibrium flow of measures $\widehat{\mu}^{\eta, \kappa}$ are recovered directly by integrating the forward KFP ODE once.

The workflow proceeds in two stages:
1. **Reference Trajectory Generation (Algorithm 2 / Appendix D):** Sample $(\eta_i, \kappa_i) \sim \rho_0$ on $\mathcal{P}([d]) \times \mathcal{K}$ and solve the forward–backward ODE system on an $M$-step uniform time grid ($\Delta t = T / M$) via explicit backward–forward Euler **Picard iteration**.
2. **Operator Training (Algorithm 1 / Section 3):** Construct time-augmented supervision pairs $((t, \eta_i, \kappa_i), \widetilde{u}^{\eta_i, \kappa_i}(t))$ and learn the value function using a neural network, trained with stochastic gradient descent.

---

## Installation

Requires Python 3.10+ with PyTorch, NumPy, Matplotlib, SciKit-Learn, tqdm, and pytest:

```bash
python -m pip install -r requirements.txt
```

Run all commands below from the **repository root** (`mfg_operators/`).

---

## Reproducibility

### 1. Cybersecurity Model (Section 5.1 & Appendix G)

```bash
# 1. Generate 2,000 Picard-solved trajectories with kappa in [0, 10]
python -m generation.generate_cs_data

# 2. Train and evaluate the time-parameterized flow map Phi (Figures 2, 3, 8, 9)
python -m tests.train_cs_operator_time
python -m tests.test_cs_operator_errors
python -m tests.test_cs_operator_time

# 3. Train and evaluate the fixed-discretization operator Phi_tilde, M = 50 (Figure 11)
python -m tests.train_cs_operator
```

### 2. Variable-Cost High-Dimensional Quadratic Model (Section 5.2)

**Dimensions $d = 3, 4, 5$ (CPU, $n = 8000$ trajectories, 5 seeds — Table 1 & Figures 4–5):**

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B -u -m running_cost.experiments.local_8000 --normal-priority
```

**Width scaling study in $d = 3$ ($W \in \{32, 64, 128\}$, 5 seeds — Figure 6):**

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B -u -m running_cost.experiments.d3_width_study --threads 2
```

**High-dimensional runs in $d = 10$ ($n = 64000, W = 512$) and $d = 20$ ($n = 80000, W = 512$) (CUDA GPU — Table 1 & Figures 4–5):**

```bash
python -B -u -m running_cost.experiments.gpu_run --d 10 --generation-device cuda
python -B -u -m running_cost.experiments.gpu_run --d 20 --generation-device cuda
```

**Training and Validation**

```bash
# Generate a full dataset, fit a checkpoint, and validate on unseen samples
python -B -m running_cost.generation.generate_quad_data \
  --samples 4000 --d 3 --Nt 200 --tol 1e-8 \
  --theta-bounds 0 10 --c-bounds 0 10 --b-bounds 2 10 \
  --output data/quad_varcost_d3.npz

python -B -m running_cost.train_quad_operator_time \
  --data data/quad_varcost_d3.npz --output models/quad_varcost_d3.pt \
  --width 128 --depth 3 --epochs 300 --learning-rate 2e-3 \
  --batch-size 256 --times-per-sample 16 --preprocessing center_costs

python -B -m running_cost.validate_quad_operator \
  --model models/quad_varcost_d3.pt --samples 100 --seed 98765 \
  --output results/quad_varcost_d3_val.npz --plot results/quad_varcost_d3_val.png
```

### 3. Fixed-Running-Cost & Fixed-Discretization Quadratic Models (Appendix G)

Edit `d` (e.g., `d = 3, 4, 5, 10, 20`) and `samples` in the scripts below to match Table 3 and Table 4:

```bash
# 1. Generate fixed-running-cost trajectories (b = 4, c = 0, kappa in [0, 1]^d)
python -m generation.generate_quad_data

# 2. Train & evaluate time-parameterized flow map Phi (Figures 7, 12–16)
python -m tests.train_quad_operator_time
python -m tests.test_quad_operator_time
python -m tests.test_quad_operator_mus

# 3. Train & evaluate fixed-discretization operator Phi_tilde, M = 100 (Figures 17–21)
python -m tests.train_quad_operator
python -m tests.test_quad_operator
```

---

## Citation

If you use this code in your research, please cite:

```bibtex
@article{hofgard2026operator,
  title         = {Operator Learning for Families of Finite-State Mean-Field Games},
  author        = {Hofgard, William and Cohen, Asaf and Lauri{\`e}re, Mathieu},
  journal       = {arXiv preprint arXiv:2602.13169},
  year          = {2026},
  eprint        = {2602.13169},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2602.13169}
}
```
