# Batch training script for tabular Q-learning and SARSA across seeds and discount factors.
# Note: Pass `seed` to env.reset() only on episode 0 so the agent trains across distinct days.

import time 
import os 
import numpy as np
from env.coffee_shop_env import CoffeeShop
import config
from agents.SARSA import train_sarsa
from agents.Q_learning import train_q_learning

# Creates a new CoffeeShop environment, trains an agent, logs runtime, and returns (q_table, logs)
def run_training (algorithm_name, train_function, seed, gamma, episodes = config.EPISODES): 
    print(f"\nStarting training of {algorithm_name} | Seed: {seed}, gamma: {gamma}, episodes: {episodes}")    
    
    env = CoffeeShop() 
    
    start = time.time() 
    
    q_table, logs = train_function(env, seed = seed, gamma = gamma, episodes=episodes) 
    
    end = time.time()
    training_time = end - start 
    
    print(f"Training of {algorithm_name} finished in {training_time:.2f} seconds")
    return q_table, logs

# Saves Q-table, daily costs, epsilon schedule, and state-action visit counts to results/
# File naming format: {algorithm_name}_g{gamma}_s{seed}.npz
def save_run (algorithm_name, seed, gamma, q_table, logs):
    
    os.makedirs("results", exist_ok= True)
    
    filename =  f"results/{algorithm_name}_g{gamma}_s{seed}.npz"
    
    # Save training artifacts as a compressed NumPy archive
    np.savez(
        filename,
        q_table = q_table,
        daily_costs = logs["daily_costs"],
        epsilon_history=logs["epsilon_history"],
        visit_count=logs["visit_count"]
    )
    print(f"Saved run logs to: {filename}")
    
    
if __name__ == "__main__": 
    
    # Train both undiscounted (gamma = 1.0) and tuned discount factor (config.GAMMA = 0.75)
    gammas      = [1.0, config.GAMMA]
    
    algorithms  = [
        ("sarsa", train_sarsa),
        ("q_learning", train_q_learning)
    ]
    
    print("Starting batch training...")
    
    for gamma in gammas: 
        print(f"\n=== Running with gamma = {gamma} ===")
        for algorithm_name, train_function in algorithms:
            for seed in config.TRAIN_SEEDS: 
                q_table, logs = run_training(algorithm_name=algorithm_name, train_function=train_function, seed= seed, gamma=gamma, episodes=config.EPISODES)
                
                # Average cost over the last 1,000 training episodes
                all_costs = logs["daily_costs"]  
                starting_index  = len(all_costs) - 1000
                last_1000_costs = all_costs[starting_index:]
                average_cost_1000_last = np.mean(last_1000_costs)
                
                # Save the results
                save_run(algorithm_name, seed, gamma, q_table, logs)
                
                print(f"{algorithm_name.upper()} / Seed: {seed:<3} / Mean cost (last 1,000 episodes): {average_cost_1000_last:,.0f} SEK\n")
    
    print("============ All runs completed and saved in 'results/' ============")
                
