# Coffee Shop Queue Optimization with Reinforcement Learning

Dynamic barista staffing optimization in a stochastic coffee shop simulation using tabular **Q-Learning** (off-policy) and **SARSA** (on-policy), built on a custom **Gymnasium** environment.

---

## Overview

Customer demand in service operations fluctuates sharply across morning rush, lunch, and late afternoon peaks. Static staffing schedules either overstaff quiet periods (inflating wage costs) or understaff demand spikes (causing long queues and lost customers).

This project models a 12-hour operating day (**07:00–19:00**) as a finite-horizon Markov Decision Process (MDP):
- **Two-timescale simulation:** Customer arrivals (`Poisson(λ(h))`) and service completions (`Binomial(min(c, q), p = 0.5)`) are simulated minute by minute (~828 expected customers/day).
- **State space (`1,512` states):** `s = (t, q)`, combining the 10-minute time block `t ∈ {0, ..., 71}` and current queue length `q ∈ {0, ..., 20}`.
- **Action space (`6` actions):** Number of active baristas `a ∈ {1, ..., 6}` assigned for the next 10-minute block.
- **Cost-minimization reward:** Penalizes barista wages (`40 SEK` / barista / block), customer time in system (`2 SEK` / customer-minute), balking when the queue is full at `q = 20` (`40 SEK` / lost customer), and unserved customers remaining at closing (`40 SEK` / customer).

---

## Key Results (500 Independent Evaluation Days)

All policies were evaluated on 500 held-out test days (`seeds 101–105`, 100 days each) using paired arrival and service random number generators so every policy faces identical customer streams:

| Policy / Baseline | Mean Cost / Day (SEK) | Daily Std | Seed Std | Time / Customer (min) | Lost Customers / Day | Blocks w/ Balking (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Always 1 barista | 42,649 | 1,893 | — | 29.1 | 464.4 | 54.9% |
| Always 6 baristas | 19,368 | 305 | — | 2.2 | 0.4 | 0.1% |
| Queue-Threshold (`⌈q / 3⌉`) | 16,684 | 904 | — | 6.2 | 23.8 | 9.4% |
| Fixed Hourly Schedule (`ρ = 0.8`) | 12,425 | 909 | — | 3.2 | 0.7 | 0.3% |
| Q-Learning (`γ = 1.0`) | 15,915 | 1,650 | 129 | 4.9 | 22.9 | 6.5% |
| SARSA (`γ = 1.0`) | 16,158 | 1,720 | 160 | 5.1 | 26.2 | 7.0% |
| **Q-Learning (`γ = 0.75`)** | **12,078** | **570** | **6** | **2.8** | **0.7** | **0.3%** |
| **SARSA (`γ = 0.75`)** | **12,039** | **530** | **26** | **2.8** | **0.6** | **0.2%** |

### Highlights
- **Outperforms queueing-theory schedule:** Both Q-Learning and SARSA (`γ = 0.75`) reduce daily operational cost by **~3%** compared to the hourly utilization schedule (`12,425 SEK`), cut average customer time in system from **3.2 to 2.8 minutes**, and lower day-to-day cost variance by **~40%**.
- **Variance reduction via discount factor:** Tuning `γ = 0.75` (~4 blocks effective lookahead) substantially outperforms undiscounted `γ = 1.0` by filtering stochastic arrival noise from up to 72 future blocks.
- **Adaptive transition handling:** Rather than cutting staff abruptly at hour boundaries (e.g., 13:00 post-lunch drop), the learned policies step down baristas gradually as the live queue clears.

### Learned Policy Maps (`γ = 0.75`)
![Policy Maps](results/policy_maps.png)

### Single-Day Operational Trace vs. Fixed Schedule
![Single-Day Trace](results/day_detail.png)

### Training Curves (`25,000` Episodes)
![Learning Curves (gamma = 0.75)](results/learning_curves_g0.75.png)

---

## Project Structure

```text
├── env/
│   └── coffee_shop_env.py   # Custom Gymnasium environment (minute-level Poisson/Binomial dynamics)
├── agents/
│   ├── policy.py            # Epsilon-greedy exploration & deterministic greedy evaluation wrapper
│   ├── Q_learning.py        # Tabular off-policy Q-Learning implementation
│   └── SARSA.py             # Tabular on-policy SARSA implementation
├── baselines.py             # Four rule-based operational benchmarks (Always 1, Always 6, Threshold, Schedule)
├── config.py                # Centralized environment, cost, training, and seed parameters
├── train.py                 # Multi-seed batch training pipeline exporting compressed .npz artifacts
├── tuning.py                # Sequential hyperparameter sweeps (gamma, alpha, episode budget)
├── evaluate.py              # Statistical evaluation across 500 independent test days
├── plots.py                 # Generates learning curves, policy heatmaps, and single-day traces
└── results/                 # Saved Q-tables (.npz), tuning logs (.csv), and figures (.png)
```

---

## Installation

Requires **Python 3.10+**.

```bash
python -m venv coffee_shop

# Windows
coffee_shop\Scripts\activate
# macOS / Linux
source coffee_shop/bin/activate

pip install -r requirements.txt
```

---

## Reproducing Results & Figures

1. **Train agents** (Q-Learning & SARSA across `γ ∈ {0.75, 1.0}` and 3 training seeds; saves `.npz` artifacts to `results/`):
   ```bash
   python train.py
   ```
2. **Evaluate all baselines and trained agents** over 500 held-out test days:
   ```bash
   python evaluate.py
   ```
3. **Generate figures** (`learning_curves_*.png`, `policy_maps.png`, `day_detail.png`):
   ```bash
   python plots.py
   ```
4. **Verify environment constants / run hyperparameter sweeps (optional):**
   ```bash
   python config.py
   python tuning.py
   ```

---

## Authors & Acknowledgments

Developed by **Ghadi Khalil**, **Rebecca Huynh**, **Amanda Nyander**, and **George Saba** as the final project for the *Introduction to Reinforcement Learning* course (with Dr. Teddy Lazebnik) at the School of Engineering, Jönköping University (JTH).
