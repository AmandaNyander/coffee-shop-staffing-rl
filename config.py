# Central configuration for environment, cost, training, and evaluation parameters.
# Avoid hardcoding parameters outside this module.

# Time and Episode
SIM_STEP_MIN                = 1  # Simulation step in minutes
DECISION_INTERVAL_MIN       = 10 # Decision interval in minutes
OPEN_HOUR                   = 7  # Open at 07:00
CLOSE_HOUR                  = 19 # Close at 19:00

# Baseline parameters
THRESHOLD                   = 3   # 1 barista for every 3 customers in the system
RHO_TARGET                  = 0.8 # Target server utilization for the fixed hourly schedule

# Arrivals, 12 values for hours 07:00 - 19:00
LAMBDA                      = (1.5, 2.0,0.3, 0.3, 1.5, 2.5, 0.8, 0.3, 0.3, 0.8, 1.5, 2.0)

# Service
SERVICE_PROBABILITY         = 0.5
MIN_STAFF                   = 1 
MAX_STAFF                   = 6
MAX_QUEUE                   = 20 
START_QUEUE                 = 0


# Cost weights in Sek (kr) 
W_STAFF                     = 40.0  # The cost in kr per a staff per block
W_WAIT                      = 2.0   # The cost (penalty) for each minute a customer waits in the queue and until it gets its order
W_BALKING                   = 40.0  # The cost (penalty) for each customer that leaves 
W_CLOSING                   = 40.0  # The cost (penalty) for each customer that is still in the café after closing hour

# Training parameters (Q-learning and SARSA)
ALPHA                       = 0.1   # Chosen after tuning
GAMMA                       = 0.75  # Chosen after tuning
EPSILON_START               = 1.0 
EPSILON_MIN                 = 0.01
EPISODES                    = 25000
INITIAL_Q_VALUE             = 0.0
EVALUATION_EPISODES         = 100   # Number of days per evaluation seed for stable averages
# Seeds for reproducibility
TRAIN_SEEDS                 = (42, 123, 999)
EVAL_SEEDS                  = (101, 102, 103, 104, 105)

# MDP VALUES 
HOURS_OPEN                  = CLOSE_HOUR - OPEN_HOUR
NUM_BLOCKS                  = (HOURS_OPEN * 60) // DECISION_INTERVAL_MIN
NUM_QUEUE_STATES            = MAX_QUEUE + 1 

NUM_STATES                  = NUM_BLOCKS * NUM_QUEUE_STATES
NUM_ACTIONS                 = MAX_STAFF - MIN_STAFF + 1 

EXPECTED_CUSTOMERS_PER_DAY  = sum(LAMBDA) * 60

BLOCKS_PER_HOUR = 60 // DECISION_INTERVAL_MIN
# Calculates the decay needed to reach epsilon_min after 70% of the episodes
TARGET_EPISODES             = 0.7 * EPISODES
EPSILON_DECAY               = (EPSILON_MIN / EPSILON_START) ** (1.0 / TARGET_EPISODES)

# Tuning 
TUNING_SEEDS                = [201, 202, 203]
TUNING_EPISODES             = 100

# Plots 
MIN_VISITS                  = 100 


# Validation 
assert len(LAMBDA) == HOURS_OPEN, "LAMBDA must have exactly one value per open hour."
assert 60 % DECISION_INTERVAL_MIN == 0, "60 must be evenly divisible by the decision interval."
assert 0 < SERVICE_PROBABILITY <= 1, "The service probability (p) must be between 0 and 1."
assert 1 <= MIN_STAFF <= MAX_STAFF, "MIN_STAFF must be at least 1 and must not exceed MAX_STAFF."

# Sanity check
if __name__ == "__main__": 
    print("=== CONFIGURATION CHECK ===")
    print(f"Number of blocks:               {NUM_BLOCKS} (expected 72)")
    print(f"Number of queue positions:      {NUM_QUEUE_STATES} (expected 21)")
    print(f"Total number of states:         {NUM_STATES} (expected 1512)")
    print(f"Number of actions:              {NUM_ACTIONS} (expected 6)")
    print(f"Expected customers/day:         {EXPECTED_CUSTOMERS_PER_DAY:.0f} (expected 828)")
    print(f"Epsilon decay factor:           {EPSILON_DECAY:.6f}")