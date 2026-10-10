import numpy as np
import config
from agents.policy import epsilon_greedy

def train_sarsa(env,
    seed: int = 42,
    alpha: float = config.ALPHA,
    gamma: float = config.GAMMA,
    epsilon_start: float = config.EPSILON_START,
    epsilon_min: float = config.EPSILON_MIN,
    epsilon_decay: float = config.EPSILON_DECAY,
    episodes: int = config.EPISODES,
    initial_q_value: float = config.INITIAL_Q_VALUE):

    rng = np.random.default_rng(seed)
    
    q_table = np.full((config.NUM_STATES, config.NUM_ACTIONS), initial_q_value, dtype=np.float64)
    visit_count = np.zeros((config.NUM_STATES, config.NUM_ACTIONS), dtype=np.int64)
    
    daily_costs = []
    epsilon_history = []
    epsilon = epsilon_start

    for episode in range(episodes):

        if episode == 0:
            current_state, _ = env.reset(seed=seed)
        else:
            current_state, _ = env.reset()

        terminated = False
        truncated = False
        total_reward = 0.0

        current_action = epsilon_greedy(q_table[current_state], epsilon, rng)

        while not (terminated or truncated):
            visit_count[current_state, current_action] += 1

            next_state, reward, terminated, truncated, _ = env.step(current_action)
            total_reward += reward

            if terminated or truncated:
                td_target = reward
            else:
                # Välj nästa handling endast om episoden INTE är slut
                next_action = epsilon_greedy(q_table[next_state], epsilon, rng)
                next_q = q_table[next_state, next_action]
                td_target = reward + gamma * next_q

            current_q = q_table[current_state, current_action]
            q_table[current_state, current_action] = current_q + alpha * (td_target - current_q)

            current_state = next_state
            if not (terminated or truncated):
                current_action = next_action

        daily_costs.append(-total_reward)
        epsilon_history.append(epsilon)

        epsilon = max(epsilon_min, epsilon * epsilon_decay)

    logs = {
        "daily_costs": daily_costs,
        "epsilon_history": epsilon_history,
        "visit_count": visit_count
    }

    return q_table, logs