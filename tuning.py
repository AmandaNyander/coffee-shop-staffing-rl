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
from baselines import base_one_staff, base_six_staff, base_threshold, base_schedule

# Makes sure that epsilon reaches EPSILON_MIN after 70% of the episodes
def compute_decay(episodes): 
    target_epsilon = episodes * 0.7 
    
    decay = (config.EPSILON_MIN / config.EPSILON_START) ** (1.0 / target_epsilon)
    return decay

# Trains with the given hyperparameters and evaluates the greedy policy on tuning days.
# Returns a dictionary with algorithm, gamma, alpha, episodes, seed, cost, balked customers, and runtime.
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

# Saves all tuning results to results/tuning.csv
def save_results(rows): 
    os.makedirs("results", exist_ok=True)
    filename = "results/tuning.csv"
    
    if not rows:
        return
    
    keys= rows[0].keys()
    with open(filename, 'w', newline='', encoding='utf-8') as f:
        dictionary_writer = csv.DictWriter(f, fieldnames=keys)
        dictionary_writer.writeheader()
        dictionary_writer.writerows(rows)
    print(f"\nSaved all results to {filename}")
    
if __name__ == "__main__": 
    
    
    algorithms                  = [("Q-learning", train_q_learning), ("SARSA", train_sarsa)]
    
    # Use the first training seed for consistency across sweeps
    tuning_seed                 = config.TRAIN_SEEDS[0] 
    results                     = []
    best_cost                   = float('inf')
    best_configuration          = None
    
    # Step 1: sweep discount factor (gamma)
    test_gammas                 = [0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99, 1.0]
    first_step_alpha            = 0.1 
    first_step_episodes         = 25000
    best_gamma_per_algorithm    = {}
    
    # Step 2: sweep learning rate (alpha) using the best gamma from Step 1
    best_alpha_per_algorithm    = {}
    test_alphas                 = [0.05, 0.1, 0.2]
    
    # Step 3: extended training test with 50,000 episodes on the best configuration
    last_step_episode           = 50000
    
    # Evaluate baselines on tuning days for direct comparison
    print("\n---- Evaluating Baselines on Tuning Days ----")
    baseline_env                = CoffeeShop() 
    
    baselines = [
        ("Always 1 staff", base_one_staff),
        ("Always 6 staff", base_six_staff),
        ("Threshold (k=3)", base_threshold),
        ("Predefined schedule", base_schedule)
    ]
    
    # Run and evaluate each baseline and store results for tuning.csv
    for baseline_name, baseline_function in baselines: 
        data = eval_policy(baseline_env, baseline_function, seeds=config.TUNING_SEEDS, days_per_seed=config.TUNING_EPISODES)
        stats = summarize(data)
        baseline_results = {
            "Algorithm": f"Baseline: {baseline_name}",
            "Gamma": "N/A",
            "Alpha": "N/A",
            "Episodes": 0,
            "Seed": "N/A",
            "Mean_cost": round(stats['total_cost_mean'], 2),
            "STD_cost": round(stats['total_cost_std'], 2),
            "Mean_Balked": round(stats['balked_mean'], 2),
            "Training_time": 0.0
        }        

        results.append(baseline_results)
        
        print(f"[{baseline_name}] evaluated on tuning days.")    

    
    
    print("\n---- Starting Hyperparameter Tuning ----")
    print("\n---- Step 1: Searching for the best gamma ----")
    for algorithm_name, algorithm_function in algorithms: 
        best_gamma_cost = float('inf')
        
        for gamma in test_gammas: 
            result = run_config(algorithm_name, algorithm_function, gamma=gamma, alpha=first_step_alpha, episodes=first_step_episodes, seed=tuning_seed)
            results.append(result)
            print(f"[{algorithm_name}] Gamma = {gamma} / Cost: {result['Mean_cost']:,.0f} SEK / Time: {result['Training_time']}s")
            
            # Track the best gamma for the given algorithm
            if result['Mean_cost'] < best_gamma_cost: 
                best_gamma_cost = result['Mean_cost']
                best_gamma_per_algorithm[algorithm_name] = gamma
    save_results(results)
            
    print("\n---- Step 2: Searching for the best alpha using the best gamma ----")
    for algorithm_name, algorithm_function in algorithms: 
        gamma_best  = best_gamma_per_algorithm[algorithm_name]
        best_alpha_cost = float('inf')
        
        for alpha in test_alphas: 
            # Reuse alpha = 0.1 run already computed in Step 1
            if alpha == 0.1:  
                for r in results: 
                    if r['Algorithm']== algorithm_name and r['Gamma'] == gamma_best and r['Alpha'] == 0.1: 
                        cost = r['Mean_cost']
                        break
            else:
                result = run_config(algorithm_name, algorithm_function, gamma= gamma_best, alpha=alpha, episodes=first_step_episodes, seed=tuning_seed)
                results.append(result)
                cost = result['Mean_cost']
            
            print(f"[{algorithm_name}] Gamma = {gamma_best}, Alpha = {alpha} / Cost: {cost:,.0f} SEK")
            
            # Track the overall best configuration
            if cost < best_cost: 
                best_cost = cost
                best_configuration = {"algorithm": algorithm_name, "algorithm_function": algorithm_function, "gamma": gamma_best, "alpha": alpha}
    
    
    print(f"\n---- Step 3: Extended run ({best_configuration['algorithm']}, g={best_configuration['gamma']}, alpha={best_configuration['alpha']}, {last_step_episode} episodes) ----")
    
    final_result = run_config(algorithm_name=best_configuration['algorithm'] + " 50 000", train_function=best_configuration['algorithm_function'], gamma=best_configuration['gamma'], alpha=best_configuration['alpha'], episodes=last_step_episode, seed=tuning_seed)
    
    results.append(final_result)
    print(f"[{final_result['Algorithm']}] Cost: {final_result['Mean_cost']:,.0f} SEK / Time: {final_result['Training_time']}s")
    
    # Save all tuning runs
    save_results(results)
    print("---- Tuning complete ----")
    
    
    
    