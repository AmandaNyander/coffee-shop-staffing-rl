## KOM IHÅG DETTA
# Skickar bara med Seed to reset() i första episoden. I resten anropa bara reset() utan seed. 
# Annars tränar agenten på exakt samma dag 25 000 gr

import time 
import os 
import numpy as np
from env.coffee_shop_env import CoffeeShop
import config
from agents.SARSA import train_sarsa
from agents.Q_learning import train_q_learning

# algorithm_name: q_learning, sarsa 
# Creates a new CoffeShop env, trains it and saves the time, give out a Q-table and the log
def run_training (algorithm_name, train_function, seed, gamma, episodes = config.EPISODES): 
    print(f"\nStarting traing of {algorithm_name} Seed: {seed}, gamma:{gamma}, episodes:{episodes}")    
    
    env = CoffeeShop() 
    
    # Starting the time 
    start = time.time() 
    
    q_table, logs = train_function(env, seed = seed, gamma = gamma, episodes=episodes) 
    
    end = time.time()
    training_time = end - start 
    
    print(f"Taining of {algorithm_name} is done and took {training_time:.2f} seconds")
    return q_table, logs

# Saves q_table, cost list, epsilon list and customer table
# save the run i results, file name is: algorithm, gamma and seed: sarsa_g0.9._s40.npz 
def save_run (algorithm_name, seed, gamma, q_table, logs):
    
    os.makedirs("results", exist_ok= True)
    
    filename =  f"results/{algorithm_name}_g{gamma}_s{seed}.npz"
    
    # saves the logs in a dictonary 
    np.savez(
        filename,
        q_table = q_table,
        daily_costs = logs["daily_costs"],
        epsilon_history=logs["epsilon_history"],
        visit_count=logs["visit_count"]
    )
    print(f"Saved the run logs in file: {filename}")
    
    
if __name__ == "__main__": 
    
    # testing with gamma = 0.95 and 1.0 
    gammas      = [1.0, config.GAMMA]
    
    algorithms  = [
        ("sarsa", train_sarsa),
        ("q_learning", train_q_learning)
    ]
    
    print("Starting Batch training")
    
    for gamma in gammas: 
        print(f"\n=== Going with gamma: {gamma} ===")
        for algorithm_name, train_function in algorithms:
            for seed in config.TRAIN_SEEDS: 
                q_table, logs = run_training(algorithm_name=algorithm_name, train_function=train_function, seed= seed, gamma=gamma, episodes=config.EPISODES)
                
                # Avg cost for the last 1000 episods 
                all_costs = logs["daily_costs"]  
                starting_index  = len(all_costs) - 1000
                last_1000_costs = all_costs[starting_index:]
                average_cost_1000_last = np.mean(last_1000_costs)
                
                # Save the resutlts
                save_run(algorithm_name, seed, gamma, q_table, logs)
                
                print(f"{algorithm_name.upper()} / Seed: {seed:<3} / Average_Cost last 1000: {average_cost_1000_last:,.0f} kr\n")
    
    print("============ All runs are done now and got saved in 'results' folder")
                
