import numpy as np
def run_sarsa(environment, num_episodes, alpha, gamma, epsilon, epsilon_decay, min_epsilon):
    num_states = environment.observation_space.n
    num_actions = environment.action_space.n
    Q_table = np.zeros((num_states, num_actions))

    for episode in range(num_episodes):

        current_state, _ = environment.reset()
        is_terminal = False

        random_draw = np.random.rand()

        if random_draw < epsilon:
            current_action = environment.action_space.sample()
        else:
            current_action = np.argmax(Q_table[current_state])

        while not is_terminal:

            next_state, reward, terminated, truncated, _ = environment.step(current_action)
            is_terminal = terminated or truncated

            random_draw = np.random.rand()

            if random_draw < epsilon:
                next_action = environment.action_space.sample()
            else:
                next_action = np.argmax(Q_table[next_state])

            if is_terminal:
                td_target = reward
            else:
                next_q = Q_table[next_state][next_action]
                td_target = reward + (gamma * next_q)

            current_q = Q_table[current_state][current_action]
            td_error = td_target - current_q

            Q_table[current_state][current_action] = current_q + (alpha * td_error)

            current_state = next_state
            current_action = next_action

        epsilon = max(min_epsilon, epsilon * epsilon_decay)

    return Q_table