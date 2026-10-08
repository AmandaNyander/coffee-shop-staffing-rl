import math 
import config
from env.coffee_shop_env import decode_state, CoffeeShop

# First baseline, always one staff the whole day
# Return: Action 0 which means 1 staff
# Tests the performs while min staff cost and max queue time
def base_one_staff (state):
    return 0 

# Second baseline, always 6 staff the whole day 
# Tests the performs while max staff cost and min queue time
def base_six_staff (state):
    staff_number = config.MAX_STAFF - config.MIN_STAFF #(6-1= 5 )
    return staff_number # Action 5 means 6 staff 

# Third baseline, looks at the queue and adds a staff for every third customer
def base_threshold (state): 
    block, queue = decode_state(state)
    
    # the queue is empty
    if queue == 0: 
        staff = config.MIN_STAFF
    else: 
        # staff based on the number of customers in queue
        staff = math.ceil(queue/config.THRESHOLD) 
    
    # Make sure that the number of staff doesn't go above or under the limit of the staff number
    staff = max(config.MIN_STAFF, min(config.MAX_STAFF, staff))
    
    # Convert the number of staff to an action 
    staff_number =  staff - config.MIN_STAFF
    
    return staff_number

# Getting the schedule
schedule_actions = []
for la in config.LAMBDA: 
    # c  = ceil(lambda/(p* rho_target))
    c = math.ceil(la/(config.SERVICE_PROBABILITY * config.RHO_TARGET))        
    # Make sure that max number of staff is 6 
    c = max(config.MIN_STAFF, min(config.MAX_STAFF, c))
    # Convert to action 0 to 5 
    schedule_actions.append(c-config.MIN_STAFF)
        
# Forth baseline, a fixed schema, only looks at the time
def base_schedule (state):
    block, queue = decode_state (state)
    
    hour_index = block // config.BLOCKS_PER_HOUR
        
    staff_number_hour = schedule_actions[hour_index]
    
    return staff_number_hour

# To test all the baselines
if __name__ == "__main__":
    
    # Create envirnment 
    env  = CoffeeShop() 
    
    # List with all baselines
    baselines = [
        ("Always 1 staff", base_one_staff),
        ("Always 6 staff", base_six_staff),
        ("Threshold (k=3)", base_threshold),
        ("Predefined schedule", base_schedule),
    ]
    
    seed = 42 # Same seed for all of them so all gets the same customers 
    
    for base_name, base_function in baselines: 
        print(f"\n===================================")
        print(f"BASELINE: {base_name}")
        print(f"===================================")
        
        state, info = env.reset(seed=seed)
        terminated = False
        total_reward = 0.0 
        
        
        while not terminated: 
            # get the action from the baseline
            action = base_function(state)
            
            # Take a step 
            next_state, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            
            # Just give out status for baseline 3 and 4 
            
            env.render()
            
            # Update the state 
            state = next_state
        
        total_cost = -total_reward
        print(f"--> Dagens totala kostnad för {base_name} = {total_cost:,.1f} kr")
        