import numpy as np
import matplotlib.pyplot as plt
import config
from env.coffee_shop_env import CoffeeShop

def moving_average(values, window = 500):

    weights = array_of_ones(window) / window

    smoothed_array = convolve_1d(values, weights, mode='valid')
    return smoothed_array

def load_runs(algorithm_name, gamma_value):

    all_costs = []
    last_q_table = None
    last_visit_count = None

    for seed in config.TRAIN_SEEDS: 
        filename = "results/" + algo_name + "_g" + STR(gamma_value) + "_s" + STR(seed) + ".npz"
        data = load_npz_file(filename)

        all_costs.extend(data['daily_costs'])
        last_q_table = data['q_table']
        last_visit_count = data['visit_count']

    return covert_to_numpy_array(all_costs), last_q_table, last_visit_count

def plot_learning_curves(gamma_value):

    ql_costs, _, _ = load_runs("q_learning", gamma_value)
    sarsa_costs, _, _ = load_runs("sarsa", gamma_value)

    env = CoffeeShop()
    schedule_data = eval_policy(env, base_schedule)
    schedule_stats = summarize(schedule_data)
    baseline_cost = schedule_stats['total_cost_mean']


def plot_single_map(q_table, visit_count, subplot_ax, map_title):

def plot_policy_maps(ql_q_table, ql_visits, sarsa_q_table, sarsa_visits):

def run_day_trace(policy_fn, seed_val):

def plot_day_detail(agent_q_table, eval_seed=42):