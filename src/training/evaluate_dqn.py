import numpy as np
import torch
from src.env.factory_env import SmartFactoryEnv
from src.agents.dqn_agent import DQNAgent

# -----------------------------------------
# EVALUATE TRAINED DQN MODEL
# -----------------------------------------
def evaluate_dqn(episodes=100):

    env = SmartFactoryEnv()

    state_size = len(env.reset())
    action_size = env.ACTION_SIZE

    agent = DQNAgent(state_size, action_size)

    # Load trained weights
    agent.model.load_state_dict(
        torch.load("dqn_factory_model.pt")
    )

    # Turn OFF exploration for true evaluation
    agent.epsilon = 0

    rewards = []

    for ep in range(episodes):

        state = env.reset()
        total_reward = 0
        done = False

        while not done:

            action = agent.choose_action(state)
            state, reward, done, _ = env.step(action)
            total_reward += reward

        rewards.append(total_reward)

    return np.mean(rewards)


# -----------------------------------------
# RUN EVALUATION
# -----------------------------------------
if __name__ == "__main__":

    EPISODES = 100

    avg_reward = evaluate_dqn(EPISODES)

    print("\n🤖 DQN RESULTS (Average Reward over", EPISODES , "episodes)")
    print("---------------------------------------------")
    print("Trained DQN Policy :", round(avg_reward, 2))
