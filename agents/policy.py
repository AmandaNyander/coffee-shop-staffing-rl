import numpy as np 
import config

# q_values is a numpy array of 6 values, one for each posssible staffing 
# epsilon is a float value between 0.0 and 1.0, and it describes the chance of exploring. 0.2 means 20 % chance
# rng is a numpy random generator 
def epsilon_greedy (q_values, epsilon, rng):  
    rand_chance = rng.random () 
    
    # Explore ?  
    if rand_chance < epsilon: 
        # agent will explore 
        action = rng.integers(0, config.NUM_ACTIONS) 
        return int(action)
    
    else: 
        # Find the highest value in the available actions 
        max_v = np.max(q_values) 
        
        # Find all actions that have this max value 
        best_actions = np.where(q_values == max_v)[0]
        
        # Choose one action with that list at random 
        action = rng.choice (best_actions) 
        return int(action)
    
# Input: fully trained q table matrix and returns a policy funktion.
# Exact same format as our baselines, state goes in and action comes out 
def greedy_policy(q_table):  
    def policy_function (state):  
        # get the 6 q values for this state 
        q_values = q_table[state]
        
        # Choosse the best action, training is done here so no need for random or anything else 
        best_action = int(np.argmax(q_values)) # finds the index for the highst value 
        
        return best_action 
    
    return policy_function
    
    
    