This project fits the final project requirements well: it allows for a clear discrete Markov Decision Process (MDP) formulation, fits tabular or semi-tabular RL methods like SARSA and Q-learning, enables systematic hyperparameter exploration, and can be benchmarked against intuitive rule-based baselines.

---

### Step 1: Formalize the MDP & Coffee Shop Dynamics

To avoid trivial solutions where the agent simply runs at maximum capacity indefinitely, balance customer wait times against the operational cost of high service speeds.

* **Time Step ($\Delta t$):** Discrete time intervals (e.g., 1 minute per step, running over an 8-hour shift of $T = 480$ steps).
* **State Space ($\mathcal{S}$):**
* $q_t \in \{0, 1, \dots, Q_{\max}\}$: Current number of customers waiting in queue.
* $h_t \in \{0, 1, \dots, 7\}$: Hour of the day (captures peak morning/lunch rush vs. off-peak hours).
* State tuple: $s = (q_t, h_t)$, keeping the state space small enough for tabular representation ($Q_{\max} \times 8$).


* **Action Space ($\mathcal{A}$):**
* Active service levels/baristas: $a_t \in \{1, 2, 3, 4\}$.
* Each service level determines a nominal departure probability/rate $\mu(a)$ (e.g., $\mu = [0.2, 0.5, 0.8, 1.2]$ customers/min).


* **Environment Dynamics ($\mathcal{P}$):**
* **Arrivals ($A_t$):** Non-homogeneous Poisson process where arrival rate $\lambda(h)$ peaks during 8:00–10:00 and 12:00–13:00.
* **Departures ($D_t$):** Binomial or Poisson departure based on the selected service rate $\mu(a_t)$.
* **Transitions:** $q_{t+1} = \min(Q_{\max}, \max(0, q_t + A_t - D_t))$. If $q_t + A_t > Q_{\max}$, excess customers renege/balk.


* **Reward Function ($\mathcal{R}$):**
* Penalize queue wait time, service operation costs, and lost customers:

$$R(s_t, a_t) = -\Big(c_{\text{wait}} \cdot q_t + c_{\text{staff}} \cdot a_t + c_{\text{balk}} \cdot \text{balked}_t\Big)$$





---

### Step 2: Implement the Environment in Gymnasium

Build a custom environment following standard API patterns:

```python
import gymnasium as gym
from gymnasium import spaces
import numpy as np

class CoffeeShopQueueEnv(gym.Env):
    def __init__(self, max_queue=25, max_servers=4, episode_length=480):
        super().__init__()
        self.max_queue = max_queue
        self.max_servers = max_servers
        self.episode_length = episode_length
        
        # State: (queue_length, hour_index)
        self.observation_space = spaces.MultiDiscrete([max_queue + 1, 8])
        # Actions: 0 -> 1 server, 1 -> 2 servers, ..., 3 -> 4 servers
        self.action_space = spaces.Discrete(max_servers)
        
        # Cost weights
        self.c_wait = 1.0
        self.c_server = 3.0
        self.c_balk = 20.0
        
    def _get_arrival_rate(self, hour):
        # Morning and lunch peaks
        rates = [2.5, 4.0, 3.0, 1.0, 3.5, 2.0, 1.0, 0.5]
        return rates[hour]

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.queue = 0
        self.step_idx = 0
        return np.array([self.queue, 0], dtype=np.int32), {}

    def step(self, action):
        hour = self.step_idx // 60
        num_servers = action + 1
        
        # Stochastic arrivals and departures
        arrivals = np.random.poisson(self._get_arrival_rate(hour))
        service_rate = num_servers * 0.8
        departures = min(self.queue, np.random.poisson(service_rate))
        
        # Queue update and balking
        raw_queue = self.queue - departures + arrivals
        balked = max(0, raw_queue - self.max_queue)
        self.queue = min(self.max_queue, max(0, raw_queue))
        
        # Calculate cost-based reward
        reward = -(self.c_wait * self.queue + self.c_server * num_servers + self.c_balk * balked)
        
        self.step_idx += 1
        terminated = self.step_idx >= self.episode_length
        next_state = np.array([self.queue, min(hour, 7)], dtype=np.int32)
        
        return next_state, reward, terminated, False, {"balked": balked}

```

---

### Step 3: Implement Classical RL Agents (Q-Learning & SARSA)

Implement tabular updates to satisfy the algorithm comparison requirement:

1. **Tabular Q-Learning (Off-Policy):**

$$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \Big[R_{t+1} + \gamma \max_a Q(S_{t+1}, a) - Q(S_t, A_t)\Big]$$


2. **Tabular SARSA (On-Policy):**

$$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \Big[R_{t+1} + \gamma Q(S_{t+1}, A_{t+1}) - Q(S_t, A_t)\Big]$$


3. **Exploration Strategy:**
* $\epsilon$-greedy action selection with exponential decay: $\epsilon_{t} = \max(\epsilon_{\min}, \epsilon_0 \cdot d^t)$.



---

### Step 4: Define Baselines for Comparison

To score well under "Evaluation Metrics" and "Discussion", benchmark your agents against conventional heuristic policies:

* **Static Heuristic Baseline:** Fixed staffing across the entire shift (e.g., always 2 baristas or always 3 baristas).
* **Threshold-Based Heuristic Baseline:**
* If $q_t \le 3 \rightarrow a = 1$.
* If $4 \le q_t \le 8 \rightarrow a = 2$.
* If $9 \le q_t \le 14 \rightarrow a = 3$.
* If $q_t > 14 \rightarrow a = 4$.


* **Random Agent:** Random discrete action selection at each step.

---

### Step 5: Hyperparameter Tuning & Experiments

Run controlled experiments to evaluate performance:

* **Tuning Grid:**
* Learning rate: $\alpha \in \{0.01, 0.05, 0.1, 0.2\}$.
* Discount factor: $\gamma \in \{0.90, 0.95, 0.99\}$.
* $\epsilon$-decay rates: slow decay vs. fast decay.


* **Key Metrics:**
* Cumulative episodic reward.
* Average customer queue length ($\bar{q}$).
* Total customer balking count per shift.
* Total operating cost (staff costs + wait penalties).



---

### Step 6: Generate Visualizations

Prepare figures to satisfy report and presentation deliverables:

* **Learning Curves:** Mean reward $\pm$ standard deviation across 5 random seeds over 1,000 training episodes for both Q-Learning and SARSA.
* **Policy Heatmaps:** A 2D heatmap showing learned optimal actions $a^*(q, h)$ across queue lengths (Y-axis) vs. hours of the day (X-axis).
* **Shift Simulation Profiles:** Plot customer arrivals, queue lengths, and chosen server counts across a sample 8-hour shift to visualize peak-hour adaptation.

---

### Step 7: Draft Report & Presentation (Rubric Checklist)

* **Written Report (8–20 pages, Arial 12, 1.5 line spacing, 1-inch margins):**
* *Problem Formulation:* Mathematical definition of $S, A, R, P$ and queueing balance equations.
* *Methodology:* Algorithmic difference between on-policy SARSA vs. off-policy Q-learning.
* *Results:* Tabular summary comparing Heuristics vs. Q-learning vs. SARSA on operational costs, queue lengths, and balking rates.
* *Limitations:* Scalability limitations of discretization, assumption of known Poisson distributions.


* **Presentation (15 minutes):**
* Present motivation, MDP formulation, policy heatmaps, comparative performance tables, and conclusions.
