# Evaluation of trained RL agents and rule-based operational baselines
import numpy as np
import config
from env.coffee_shop_env import CoffeeShop
from baselines import (base_one_staff, base_six_staff, base_threshold, base_schedule, schedule_actions )
import os
from agents.policy import greedy_policy

# Simulates a complete 12-hour day (72 blocks) under a given policy and returns daily metrics
def run_a_day(env, policy, seed = None): 
    state, _ = env.reset(seed = seed)
    terminated = False
    
    # dict to collect to the information from a day
    
    daily_stats = {
        "total_cost"            : 0.0,
        "staff_cost"            : 0.0,
        "wait_cost"             : 0.0,
        "balking_cost"          : 0.0,
        "closing_cost"          : 0.0,
        "queue_minutes"         : 0,
        "balked"                : 0,
        "served"                : 0,
        "remaining_queue"       : 0,
        "total_staff"           : 0,
        "blocks_with_balking"   : 0,
        "total_blocks"          : 0,
        "average_staff"         : 0.0
    }
    
    while not terminated:
        # The policy (action) 
        action                          = policy(state)
        
        # make the action 
        next_state, reward, terminated, truncated, info = env.step(action)
        
        # Save the data 
        daily_stats["total_cost"]       += -reward
        daily_stats["staff_cost"]       += info["staff_cost"]
        daily_stats["wait_cost"]        += info["wait_cost"]
        daily_stats["balking_cost"]     += info["balking_cost"]
        daily_stats["closing_cost"]     += info["closing_cost"]
        daily_stats["queue_minutes"]    += info["queue_minutes"]
        daily_stats["served"]           += info["served"]
        daily_stats["balked"]           += info["balked"]
        daily_stats["total_staff"]      += info["staff"]
        
        
        # Check if the queue reached capacity and customers balked
        if info["balked"] > 0: 
            daily_stats["blocks_with_balking"] += 1 
        
        # Last block: record unserved customers remaining at closing
        if terminated: 
            daily_stats["remaining_queue"] = info["queue"]
        
        # Increment block counter
        daily_stats["total_blocks"] +=1
        
        # Move to the next state
        state = next_state
    
    # Calculate mean active baristas across the day
    daily_stats["average_staff"] = daily_stats["total_staff"] / daily_stats["total_blocks"]
    
    return daily_stats

# Evaluates a policy across all evaluation seeds and episodes per seed
def eval_policy (env, policy, seeds = config.EVAL_SEEDS, days_per_seed = config.EVALUATION_EPISODES): 
    
    all_days = [] 
    
    for seed in seeds: 
        for episode in range(days_per_seed): 
            # Seed the RNG on episode 0 of each seed stream
            if episode == 0: 
                day = run_a_day(env, policy, seed=seed)
            else: 
                day = run_a_day(env, policy, seed=None)
                
            all_days.append(day) 
    
    return all_days

# Computes mean and standard deviation across a list of daily metric dictionaries
def summarize(days):
    summary = {}
    
    keys = days[0].keys()
    for key in keys:
        values =  [day[key] for day in days]
        
        summary[f"{key}_mean"]  = np.mean(values)
        summary[f"{key}_std"]   = np.std(values)
    
    # Calculate average time in the system per customer across the evaluation period
    total_q_mins                = sum(day["queue_minutes"] for day in days)
    total_customers_entered     = sum(day["served"] + day["remaining_queue"] for day in days)
    
    if total_customers_entered > 0:
        summary["average_time_per_customer"] = (total_q_mins / total_customers_entered) + 1 # +1 min includes customers served within their arrival minute
    else:
        summary["average_time_per_customer"] = 0.0
    return summary


if __name__ == "__main__":
    env = CoffeeShop() 
    
    policies = [
        ("Always 1 staff", base_one_staff),
        ("Always 6 staff", base_six_staff),
        ("Threshold (k=3)", base_threshold),
        ("Predefined schedule", base_schedule),
    ]
    
    # Gamma list for policies
    gammas = [1.0, config.GAMMA]
    algorithms = [("q_learning", "Q-learning"), ("sarsa", "SARSA")]
    
    for algorithm_file, algorithm_display in algorithms:
        for gamma in gammas:
            for seed in config.TRAIN_SEEDS:
                filename = f"results/{algorithm_file}_g{gamma}_s{seed}.npz"
                
                if os.path.exists(filename): 
                    # Load the data and create the policy 
                    data = np.load(filename) 
                    q_table = data["q_table"]
                    agent = greedy_policy(q_table)
                    
                    name = f"{algorithm_display} g={gamma} s{seed}"
                    
                    # Put in the same list as the baselines 
                    policies.append((name, agent))
    
    print("\n==== EVALUATION OF BASELINES AND AGENTS ====")
    print(f"Evaluating each policy over {len(config.EVAL_SEEDS) * config.EVALUATION_EPISODES} days.")
    print("------------------------------------------------------------------------------------------------------------------------")
    print(f"{'Policy':<25} | {'Cost (SEK)':<20} | {'Time/customer (min)':<19} | {'Lost':<10} | {'Full queue (%)'}")
    print("------------------------------------------------------------------------------------------------------------------------")
    
    # Dictionary to aggregate mean costs per algorithm and gamma across training seeds
    aggregated_costs = {}
    for policy, policy_function, in policies: 
        # Evaluation
        days_data = eval_policy(env, policy_function)
        
        # Summary statistics
        stats = summarize(days_data)
        
        cost_string = f"{stats['total_cost_mean']:,.0f} ± {stats['total_cost_std']:.0f}"
        
        time_string = f"{stats['average_time_per_customer']:.1f}"
        
        balked_string = f"{stats['balked_mean']:.1f}"
        
        # Percentage of blocks with balking
        queue_full = (stats['blocks_with_balking_mean'] / config.NUM_BLOCKS) * 100 
        procent_string = f"{queue_full:.1f}%"
        
        print(f"{policy:<25} | {cost_string:<20} | {time_string:<19} | {balked_string:<10} | {procent_string}")
        
        # Group trained RL runs by algorithm and gamma (excluding baselines)
        if " s" in policy and "g=" in policy: 
            key= policy.rsplit(" s",1)[0]
            if key not in aggregated_costs: 
                aggregated_costs[key]= []
            aggregated_costs[key].append(stats['total_cost_mean'])
    print("-"*50 )
    print("--- Aggregated Agent Performance ----")
    print("----------------------------------------------------------")
    print(f"{'Algorithm & Gamma':<25} | {'Aggregated Cost (SEK)'}")
    print("----------------------------------------------------------")
            
    for key, costs in aggregated_costs.items(): 
        mean = np.mean(costs)
        std  = np.std(costs)
        print(f"{key:<25} | {mean:,.0f} ± {std:.0f}")
    print("----------------------------------------------------------")
        
        
        
    
    