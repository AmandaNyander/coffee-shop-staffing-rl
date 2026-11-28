import numpy as np 
import config

# q_values: 1D NumPy array of 6 action values (one per staffing level)
# epsilon: exploration probability in [0.0, 1.0] (e.g., 0.2 = 20% chance of random action)
# rng: NumPy random Generator instance
def epsilon_greedy (q_values, epsilon, rng):  
    rand_chance = rng.random () 
    
    # Explore
    if rand_chance < epsilon: 
        action = rng.integers(0, config.NUM_ACTIONS) 
        return int(action)
    
    else: 
        # Exploit: select uniformly at random among actions tied for the maximum Q-value
        max_v = np.max(q_values) 
        best_actions = np.where(q_values == max_v)[0]
        action = rng.choice (best_actions) 
        return int(action)
    
# Returns a deterministic greedy policy function from a trained Q-table,
# matching the baseline signature: state -> action
def greedy_policy(q_table):  
    def policy_function (state):  
        q_values = q_table[state]
        best_action = int(np.argmax(q_values))
        return best_action 
    
    return policy_function
    
    
    