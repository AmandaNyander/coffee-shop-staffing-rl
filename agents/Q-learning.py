import numpy as np

def q_learning(environment, num_episodes, alpha, gamma, epsilon, epsilon_decay, min_epsilon):
    num_states = environment.observation_space.n
    num_actions = environment.action_space.n
    Q_table = np.zeros((num_states, num_actions))

    for episode in range(num_episodes ):

        current_state, _ = environment.reset()
        is_terminal = False

        while not is_terminal:

            random_draw = np.random.rand()

            if random_draw < epsilon:
                selected_action = environment.action_space.sample()
            else:
                selected_action = np.argmax(Q_table[current_state])

            next_state, reward, terminated, truncated, _ = environment.step(selected_action)
            is_terminal = terminated or truncated

            if is_terminal:
                td_target = reward
            else:
                max_future_q = np.max(Q_table[next_state])
                td_target = reward + (gamma * max_future_q)

            current_q = Q_table[current_state][selected_action]
            td_error = td_target - current_q

            Q_table[current_state][selected_action] = current_q + (alpha * td_error)

            current_state = next_state

        epsilon = max(min_epsilon, epsilon * epsilon_decay)

    return Q_table
