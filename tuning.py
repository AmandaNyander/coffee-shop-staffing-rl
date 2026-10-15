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

# This function saves all the results in the tuning.csv file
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
    
if __name__ == "__main__": 
    
    
    algorithms                  = [("Q-learing", train_q_learning), ("SARSA", train_sarsa)]
    
    # Use the first ssed for consistency
    tuning_seed                 = config.TRAIN_SEEDS[0] 
    results                     = []
    best_cost                   = float('inf') # Positive infinite number
    best_configuration          = None
    
    # First step tuning variables to find the best gamma 
    test_gammas                 = [0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99, 1.0]
    first_step_alpha            = 0.1 
    first_step_episodes         = 25000
    best_gamma_per_algorthim    = {}
    
    # Second step tuning variables to find the best alpha using the the gamma of the first tuning 
    best_alpha_per_algorithm    = {}
    test_alphas                 = [0.05, 0.1, 0.2]
    
    # last tuning step with 50 000 epsidoes, now when we know the best combination 
    last_step_episode           = 50000
    
    # Runing the baseline on Tuning days to make a comparision between the agents and the baseline schedule possible
    print("\n ---- Evaluating Predefined Schedule on Tuning Days ----")
    baseline_env                = CoffeeShop() 
    
    # list with all the baselines 
    baselines = [
        ("Always 1 staff", base_one_staff),
        ("Always 6 staff", base_six_staff),
        ("Threshold (k=3)", base_threshold),
        ("Predefined schedule", base_schedule)
    ]
    
    # Run and evaulate each baseline, afterwards insert the results into the csv file 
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

        # Save the result in the csv file with all the result data
        results.append(baseline_results)
        
        print(f"[{baseline_name}] cost on tuning days is done and saved in the tuning.csv file")    

    
    
    print("---- Starting Tuning ----")
    print("\n---- First we search for the best gamma value ----")
    for algorithm_name, algorithm_function in algorithms: 
        best_gamma_cost = float('inf')
        
        for gamma in test_gammas: 
            result = run_config(algorithm_name, algorithm_function, gamma=gamma, alpha=first_step_alpha, episodes=first_step_episodes, seed=tuning_seed)
            results.append(result)
            print(f"[{algorithm_name}] Gamma = {gamma} / Cost: {result['Mean_cost']:,.0f} / Time: {result['Training_time']}s")
            
            # Save the best gamma for the given algorithm 
            if result['Mean_cost'] < best_gamma_cost: 
                best_gamma_cost = result['Mean_cost']
                best_gamma_per_algorthim[algorithm_name] = gamma
    save_results(results)
            
    print("\n--- Secondly we search for the best alpha with the best gamma ---")
    for algorithm_name, algorithm_function in algorithms: 
        gamma_best  = best_gamma_per_algorthim[algorithm_name]
        best_alpha_cost = float('inf')
        
        for alpha in test_alphas: 
            # Skip the run that we already did in the first step 
            if alpha == 0.1:  
                for r in results: 
                    if r['Algorithm']== algorithm_name and r['Gamma'] == gamma_best and r['Alpha'] == 0.1: 
                        cost = r['Mean_cost']
                        break
            else:
                result = run_config(algorithm_name, algorithm_function, gamma= gamma_best, alpha=alpha, episodes=first_step_episodes, seed=tuning_seed)
                results.append(result)
                cost = result['Mean_cost']
            
            print(f"[{algorithm_name}] Gamma ={gamma_best}, Alpha = {alpha} / Cost: {cost:,.0f}")
            
            # The absolut best combination 
            if cost < best_cost: 
                best_cost = cost
                best_configuration = {"algorithm": algorithm_name, "algorithm_function": algorithm_function, "gamma": gamma_best, "alpha": alpha}
    
    
    print(f"\n --- Last step run the best combination of gamma and alpha. {best_configuration['algorithm']}, g={best_configuration['gamma']}, a = {best_configuration['alpha']} with {last_step_episode} episodes ---")
    
    final_result = run_config(algorithm_name=best_configuration['algorithm'] + " 50 000", train_function=best_configuration['algorithm_function'], gamma=best_configuration['gamma'], alpha=best_configuration['alpha'], episodes=last_step_episode, seed=tuning_seed)
    
    results.append(final_result)
    print(f"[{final_result['Algorithm']}] Cost : {final_result['Mean_cost']:,.0f} / Time: {final_result['Training_time']}s")
    
    # Save everything
    save_results(results)
    print("--- Tuning is done")
    
    
    
    