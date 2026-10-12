import time 
import csv
import os
import numpy as np
import config
from env.coffee_shop_env import CoffeeShop
from evaluate import eval_policy, summarize
from agents.policy import greedy_policy
from agents.Q_learning import train_q_learning
from agents.SARSA import train_sarsa


# Makes sure that epsilon reaches EPSILON_MIN after 70% of the episodes
def compute_decay(episodes): 
    target_epsilon = episodes * 0.7 
    
    decay = (config.EPSILON_MIN / config.EPSILON_START) ** (1.0 / target_epsilon)
    return decay

# Trains the given values and correct decay and evaluates the greedy policy on tuning days
# Returns a dict with algorithm, gamma, alpha, episods, seed, cost, lost customers and training time.
def run_config(algorithm_name, train_function, gamma, alpha, episodes, seed):
    env = CoffeeShop() 
    decay = compute_decay(episodes)
    
    start_time = time.time() 
    
    q_table, _ = train_function(env, seed=seed, gamma=gamma, alpha=alpha, epsilon_decay = decay, episodes=episodes)
    end_time = time.time()
    training_time = end_time - start_time
    
    # Evaluation 
    agent = greedy_policy(q_table)
    days_data = eval_policy(env, agent, seeds=config.TUNING_SEEDS, days_per_seed=config.TUNING_EPISODES)
    stats = summarize(days_data)
    
    results = {
        "Algorithm" : algorithm_name, 
        "Gamma": gamma,
        "Alpha": alpha, 
        "Episodes": episodes,
        "Seed": seed,
        "Mean_cost": round(stats['total_cost_mean'], 2),
        "STD_cost": round(stats['total_cost_std'], 2),
        "Mean_Balked": round(stats['balked_mean'], 2),
        "Training_time": round(training_time, 1)
    } 
    
    return results


def save_results(rows): 
    os.makedirs("results", exist_ok=True)
    filename = "results/tuning.csv"
    
    if not rows:
        return
    
    keys= rows[0].keys()
    with open(filename, 'w', newline='', encoding='utf-8') as f:
        dictonary_writer = csv.DictWriter(f, fieldnames=keys)
        dictonary_writer.writeheader()
        dictonary_writer.writerows(rows)
    print(f"\nSaved al results to {filename}")
    
