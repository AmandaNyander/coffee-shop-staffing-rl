import numpy as np
import config
from agents.policy import epsilon_greedy

def train_q_learning(
    env,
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

        while not (terminated or truncated):

            action = epsilon_greedy(q_table[current_state], epsilon, rng)

            visit_count[current_state, action] += 1

            next_state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward

            if terminated or truncated:
                td_target = reward
            else:
                max_future_q = np.max(q_table[next_state])
                td_target = reward + (gamma * max_future_q)

            current_q = q_table[current_state, action]
            q_table[current_state, action] = current_q + (alpha * (td_target - current_q))

            current_state = next_state

        daily_costs.append(-total_reward)
        epsilon_history.append(epsilon)

        epsilon = max(epsilon_min, epsilon * epsilon_decay)

    logs = {
        "daily_costs": daily_costs,
        "epsilon_history": epsilon_history,
        "visit_count": visit_count
    }

    return q_table, logs