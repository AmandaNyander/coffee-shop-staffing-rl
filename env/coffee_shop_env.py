import gymnasium as gym
from gymnasium import spaces
import numpy as np
import config 

## Helper functions
# Encodes (block, queue) into a single integer state index in [0, 1511]
def encode_state (block, queue):
    encoded_state = block * config.NUM_QUEUE_STATES + queue
    return encoded_state

# Decodes a flat state index back into (block, queue)
def decode_state (state):
    block = state // config.NUM_QUEUE_STATES
    queue = state % config.NUM_QUEUE_STATES
    
    return block, queue

class CoffeeShop (gym.Env): 
    def __init__(self):
        super().__init__()
        
        self.action_space           = spaces.Discrete(config.NUM_ACTIONS) # Actions 0-5 correspond to 1-6 baristas
        self.observation_space      = spaces.Discrete(config.NUM_STATES)  # Observation space: 1512 discrete states
        
        # Internal variables
        self.current_block          = 0
        self.queue                  = config.START_QUEUE
        self.last_staff             = 0 
        
        # Random number generators initialized in reset()
        self.arrival_range          = None
        self.service_range          = None
    
    # Resets the environment to the start of the operating day (07:00)
    def reset(self, seed = None, options = None): 
        super().reset(seed=seed)
        # Draw two sub-seeds so the agent can experience over 2 billion unique days
        seed_num_1, seed_num_2 = self.np_random.integers(0, 2**31, size = 2)
        # Separate RNGs for arrivals and service ensure all policies face identical customer arrivals
        self.arrival_range = np.random.default_rng(seed_num_1)
        self.service_range = np.random.default_rng(seed_num_2)
        
        # reset the internal values
        self.current_block = 0
        self.queue = config.START_QUEUE
        self.last_staff = 0 
        
        state = encode_state(self.current_block, self.queue)
        return state, {}
    
    # Calc the number of staff from action (0 is 1 staff, 4 is 5 staff and so on)
    def calc_staff_from_action (self, action): 
        number_of_staff = action + config.MIN_STAFF
        return number_of_staff
    
    # Finds the correct lambda value whichs tells the number of customers per minute for the given time period
    def lambda_per_block (self, block): 
        # Locate the lambda index at the given block
        hour_ind = block // config.BLOCKS_PER_HOUR
        # Get the lambda value in that lambda index
        lambda_value = config.LAMBDA [hour_ind]
        return lambda_value
    
    # Simulates customer arrivals and service completions for a single minute
    def simulate_minute (self, staff, lambd_a): 
        # Poisson arrivals: incoming customers
        arrivals = self.arrival_range.poisson(lambd_a)
        
        # Check remaining queue capacity and calculate balking (lost customers)
        space_left = config.MAX_QUEUE - self.queue
        if arrivals > space_left:
            balked = arrivals - space_left # Number of lost customers
            customers_added = space_left   # Customers able to join the queue
        else: 
            balked = 0 # Queue is not full
            customers_added = arrivals
        
        self.queue = self.queue + customers_added # Add arriving customers to the queue
        busy_staff = min(staff, self.queue)       # Number of busy baristas
        served_customers = self.service_range.binomial(busy_staff, config.SERVICE_PROBABILITY) # Binomial service (p=0.5)
        self.queue -= served_customers            # Remove served customers from the queue
        
        # Return arrivals, balked customers, and served customers
        return arrivals, balked, served_customers
    
    # Advances the simulation by one 10-minute decision block
    def step (self, action): 
        staff_number = self.calc_staff_from_action(action)
        self.last_staff = staff_number
        lambd_a = self.lambda_per_block(self.current_block)
        
        # Block accumulators
        total_arrivals  = 0
        total_balked    = 0 
        total_served    = 0
        queue_minutes   = 0 
        
        # Simulate the block minute by minute
        for _ in range(config.DECISION_INTERVAL_MIN):
            arrivals, balked, served = self.simulate_minute(staff_number, lambd_a)
            total_arrivals += arrivals
            total_balked += balked
            total_served += served
            queue_minutes += self.queue 
        
        # Calculate operational costs for the current block
        staff_cost = config.W_STAFF * staff_number
        wait_cost = config.W_WAIT * queue_minutes
        balking_cost = config.W_BALKING * total_balked
        closing_cost = 0
        
        self.current_block += 1 
        terminated = False # True once all 72 blocks of the day have completed
        
        # Check if the episode has reached closing time (end of the day)
        if self.current_block >= config.NUM_BLOCKS:
            terminated = True
            closing_cost = config.W_CLOSING * self.queue # Penalty for unserved customers remaining at closing
        
        # Reward is defined as negative total cost
        reward = - (staff_cost + wait_cost + balking_cost + closing_cost)
        
        # Clamp block index on termination so next_state stays within valid bounds
        safe_block = min(self.current_block, config.NUM_BLOCKS - 1) 
        next_state = encode_state(safe_block, self.queue)   
        
        # Diagnostics dictionary for evaluation and plotting
        info_dict = {
            "staff_cost": staff_cost,
            "wait_cost": wait_cost,
            "balking_cost": balking_cost,
            "closing_cost": closing_cost,
            "arrivals" : total_arrivals,
            "queue_minutes": queue_minutes,
            "balked": total_balked,
            "served": total_served,
            "queue": self.queue,
            "staff": staff_number
        }
        
        # Gymnasium step() returns: (next_state, reward, terminated, truncated, info)
        return next_state, float(reward), terminated, False, info_dict
    
    # Prints the current time, queue length, and active baristas to the terminal
    def render(self):
        total_minutes  = self.current_block * config.DECISION_INTERVAL_MIN
        hour = config.OPEN_HOUR + (total_minutes // 60) 
        minute = total_minutes % 60
        
        if self.current_block >= config.NUM_BLOCKS: 
            print(f"{config.CLOSE_HOUR:02d}:00 | QUEUE: {self.queue:2d} | BARISTAS: {self.last_staff} [CLOSED]")
        else: 
            print(f"{hour:02d}:{minute:02d} | QUEUE: {self.queue:2d} | BARISTAS: {self.last_staff}")
            
        
    
        
        
    