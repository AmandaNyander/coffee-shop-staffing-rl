import gymnasium as gym
from gymnasium import spaces
import numpy as np
import config 

## Help functions
# Makes a pair to a single int value 0-1511
def encode_state (block, queue):
    encoded_state = block * config.NUM_QUEUE_STATES + queue
    return encoded_state

# Makes the value from encode_state back to normal block and queue values
def decode_state (state):
    block = state // config.NUM_QUEUE_STATES
    queue = state % config.NUM_QUEUE_STATES
    
    return block, queue

class CoffeeShop (gym.Env): 
    def __init__(self):
        super().__init__()
        
        self.action_space           = spaces.Discrete(config.NUM_ACTIONS) # Action space 0-5 for 1 to 6 staff 
        self.observation_space      = spaces.Discrete(config.NUM_STATES) # Obervation space : 1512 states 
        
        # Interna variables
        self.current_block          = 0
        self.queue                  = config.START_QUEUE
        self.last_staff             = 0 
        
        # Random Generation for reset() 
        self.arrival_range          = None
        self.service_range          = None
    
    # Resets the whole environment to starting state (07:00)    
    def reset(self, seed = None, options = None): 
        super().reset(seed=seed)
        # 2**31 is to give the agent over 2 billions unique days to train
        seed_num_1, seed_num_2 = self.np_random.integers(0, 2**31, size = 2)
        # Two diffrent generations for seeds to make sure that different policies meets same customers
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
    
    # Simulates what happens in exactly one minute
    def simulate_minute (self, staff, lambd_a): 
        # poisson arrivals, incomming customers
        arrivals = self.arrival_range.poisson(lambd_a)
        
        # Check the status of the queue and calculate balking (amount of lost customers)
        space_left = config.MAX_QUEUE - self.queue
        if arrivals > space_left:
            balked = arrivals - space_left # amount of lost customers
            customers_added = space_left # amount of customers that can be added to the queue
        else: 
            balked = 0 # the queue is not full 
            customers_added = arrivals
        
        self.queue = self.queue + customers_added # Growing the actual queue
        busy_staff = min(staff, self.queue) # Amount of busy staff 
        served_customers = self.service_range.binomial(busy_staff, config.SERVICE_PROBABILITY) # Binomail service (p=0.5)
        self.queue -= served_customers # The customers that got served is no longer in the queue
        
        # return the amount of lost customers and the customers that got served and the arrivals
        return arrivals, balked, served_customers
    
    # Runs once per each 10 minutes block 
    def step (self, action): 
        # Using the functions in the class
        staff_number = self.calc_staff_from_action(action)
        self.last_staff = staff_number
        lambd_a = self.lambda_per_block(self.current_block)
        
        # Internal start values
        total_arrivals  = 0
        total_balked    = 0 
        total_served    = 0
        queue_minutes   = 0 
        
        # Simulate the block for 10 minutes and update the internal values 
        for minuter in range(config.DECISION_INTERVAL_MIN):
            arrivals, balked, served = self.simulate_minute(staff_number, lambd_a)
            total_arrivals += arrivals
            total_balked += balked
            total_served += served
            queue_minutes += self.queue 
        
        # Now Calculate the cost of the current block 
        staff_cost = config.W_STAFF * staff_number
        wait_cost = config.W_WAIT * queue_minutes
        balking_cost = config.W_BALKING * total_balked
        closing_cost = 0 # we don't know yet if it is the last block 
        
        self.current_block += 1 
        terminated = False # If true that means that the episode is done, after 72 blocks
        
        # Check is the episode is done (end of the day) 
        if self.current_block >= config.NUM_BLOCKS:
            terminated = True # Signal for the agent 
            closing_cost = config.W_CLOSING * self.queue # End penalty for customers that didn't get served
        
        # The total reward, it's always negative that's why we use "-" before the bractes
        reward = - (staff_cost + wait_cost +  balking_cost + closing_cost)
        
        # We lock the max value when rendering of the last state, the episode is terminated anyway
        safe_block = min(self.current_block, config.NUM_BLOCKS - 1) 
        next_state = encode_state(safe_block, self.queue)   
        
        # prepares a dict with all the information to give out 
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
        
        # In gymnasium step() function needs to return 2 values that tells that the episode is done
        # 1. terminated: tells that the episode is done because there is no more blocks
        # 2. truncated: tells that the episode got interupted from the outside
        # retunn: the next state, the reward, terminated, truncated = false and the dictionary with the infomation
        return next_state, float(reward), terminated, False, info_dict
    
    # This function writes information (status update) in the terminal
    def render(self):
        total_minutes  = self.current_block * config.DECISION_INTERVAL_MIN
        hour = config.OPEN_HOUR + (total_minutes // 60) 
        minute = total_minutes % 60
        
        if self.current_block >= config.NUM_BLOCKS: 
            print(f"{config.CLOSE_HOUR:02d}:00 | KÖ: {self.queue:2d} | BARISTOR: {self.last_staff} [STÄNGT]")
        else: 
            print(f"{hour:02d}:{minute:02d} | KÖ: {self.queue:2d} | BARISTOR: {self.last_staff}")
            
        
    
        
        
    