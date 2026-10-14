import os
import numpy as np
import matplotlib.pyplot as plt
import config
from env.coffee_shop_env import CoffeeShop, encode_state
from baselines import base_schedule
from evaluate import eval_policy, summarize
from agents.policy import greedy_policy

def moving_average(values, window = 500):

    # used to smooth out 1D array noise using a moving average window
    if len(values) < window:
        return values
    
    weights = np.ones(window) / window
    return np.convolve(values, weights, mode='valid')

def load_runs(algorithm_name, gamma_value):

    all_costs = []
    last_q_table = None
    last_visit_count = None

    for seed in config.TRAIN_SEEDS: 
        filename = f"results/{algorithm_name}_g{gamma_value}_s{seed}.npz"
        if not os.path.exists(filename):
            raise FileExistsError(f"Result file not found; {filename}. Please run train.py first")

        data = np.load(filename)
        all_costs.extend(data['daily_costs'])
        last_q_table = data['q_table']
        last_visit_count = data['visit_count']

    return np.array(all_costs), last_q_table, last_visit_count

def plot_learning_curves(gamma_value=config.GAMMA, window=500):

    ql_costs, _, _ = load_runs("q_learning", gamma_value)
    sarsa_costs, _, _ = load_runs("sarsa", gamma_value)

    env = CoffeeShop()
    schedule_data = eval_policy(env, base_schedule)
    schedule_stats = summarize(schedule_data)
    baseline_cost = schedule_stats['total_cost_mean']

   
    for seed_run in ql_costs:
        ql_smoothed = moving_average(seed_run, window)

    for seed_run in sarsa_costs:
        sarsa_smoothed = moving_average(seed_run, window)

    ql_mean = np.mean(ql_smoothed, axis=0)
    ql_std = np.std(ql_smoothed, axis=0)

    sarsa_mean = np.mean(sarsa_smoothed, axis=0)
    sarsa_std = np.std(sarsa_smoothed, axis=0)

    episodes_x = np.arange(len(ql_mean))

    plt.figure(figsize=(10,6))

    # Q learning line and shaded confidence band
    plt.plot(episodes_x, ql_mean, label="Q-Learning", color="blue", linewidth=1.5)
    plt.fill_between(episodes_x, ql_mean - ql_std, ql_mean + ql_std, color="blue", alpha=0.2)

    # SARSA line and shaded confidence band
    plt.plot(episodes_x, sarsa_mean, label="SARSA", color="green", linewidth=1.5)
    plt.fill_between(episodes_x, sarsa_mean - sarsa_std, sarsa_mean + sarsa_std, color="green", alpha=0.2)

    # baseline horizontal
    plt.axhline(y=baseline_cost, color="red", linestyle="--", linewidth=1.5, label=f"Fixed schedule baseline ({baseline_cost:,.0f} kr)")

    plt.xlabel("Episode")
    plt.ylabel("Daily cost (SEK)")
    plt.title(f"Learning curves: Q-Learning vs SARSA (gamma = {gamma_value})")
    plt.legend(loc="upper right")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()

    os.makedirs("results", exist_ok=True)
    plt.savefig("results/learning_curves.png", dpi=300)
    plt.close()
    print("Saved: results/learning_curves.png")

def plot_single_map(q_table, visit_count, ax, map_title):

    action_grid = np.zeros((config.NUM_QUEUE_STATES, config.NUM_BLOCKS))
    unvisited_mask = np.zeros((config.NUM_QUEUE_STATES, config.NUM_BLOCKS), dtype=bool)

    for block_t in range(config.NUM_BLOCKS):
        for queue_q in range(config.NUM_QUEUE_STATES):
            state_code = encode_state(block_t, queue_q)

            best_action = np.argmax(q_table[state_code])
            action_grid[queue_q, block_t] = best_action + 1

            if np.sum(visit_count[state_code]) < 10:
                unvisited_mask[queue_q, block_t] = True

    # display action heatmap
    im = ax.imshow(action_grid, origin='lower', aspect='auto', cmap='Viridis', vmin=1, vmax=6)

    # overlay semi transparent grey mask over low-visited states
    ax.imshow(np.ma.masked_where(~unvisited_mask, unvisited_mask), origin='lower', aspect='auto',
              cmap='Greys', alpha=0.5, vmin=0, vmax=1)

    # format X ticks with actual time of day
    time_tick_positions = [0, 18, 36, 54, 71]
    time_tick_labels = ["07:00", "10:00", "13:00", "16:00", "19:00"]

    ax.set_xticks(time_tick_positions)
    ax.set_xticklabels(time_tick_labels)
    ax.set_yticks([0, 5, 10, 15, 20])

    ax.set_xlabel("Time of Day")
    ax.set_ylabel("Oueue Length (q)")
    ax.set_title(map_title)

    return im

def plot_policy_maps(ql_q_table, ql_visits, sarsa_q_table, sarsa_visits):

def run_day_trace(policy_fn, seed_val):

def plot_day_detail(agent_q_table, eval_seed=42):