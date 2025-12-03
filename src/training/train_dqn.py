"""
TRAINING SCRIPT

This file connects:

FACTORY ENVIRONMENT + DQN AGENT

The AI learns by:
    - Observing factory state
    - Picking worker assignments
    - Receiving rewards
    - Remembering experiences
    - Learning from past behavior

Over time rewards should improve,
proving that the AI is learning better scheduling.
"""

import os
import torch
import numpy as np

from src.env.factory_env import SmartFactoryEnv
from src.agents.dqn_agent import DQNAgent


# ----------------------------------------
# MAIN TRAINING FUNCTION
# ----------------------------------------

def train_dqn():

    print("\nStarting DQN Training...\n")

    # Create environment
    env = SmartFactoryEnv()

    # Measure state length reliably
    initial_state = env.reset()
    STATE_SIZE = len(initial_state)

    # Get total number of actions
    ACTION_SIZE = env.ACTION_SIZE

    print("State size:", STATE_SIZE)
    print("Action size:", ACTION_SIZE)

    # Create DQN agent
    agent = DQNAgent(
        state_size=STATE_SIZE,
        action_size=ACTION_SIZE
    )

    # ---------------------------------------

    EPISODES = 300
    BATCH_SIZE = 64
    TARGET_SYNC_RATE = 10

    rewards_history = []

    # ---------------------------------------
    # TRAINING LOOP
    # ---------------------------------------

    for episode in range(EPISODES):

        state = env.reset()
        done = False

        episode_reward = 0

        while not done:

            # 1️⃣ Pick action
            action = agent.choose_action(state)

            # 2️⃣ Apply action
            next_state, reward, done, _ = env.step(action)

            # 3️⃣ Save memory
            agent.remember(
                state,
                action,
                reward,
                next_state,
                done
            )

            # 4️⃣ Learn from memory
            agent.learn(BATCH_SIZE)

            state = next_state
            episode_reward += reward

        rewards_history.append(episode_reward)

        # Sync target brain
        if episode % TARGET_SYNC_RATE == 0:
            agent.update_target_network()

        # Print progress
        print(
            f"Episode {episode+1}/{EPISODES} | "
            f"Reward: {round(episode_reward,2)} | "
            f"Epsilon: {round(agent.epsilon,3)}"
        )

    # ---------------------------------------
    # SAVE FINAL MODEL
    # ---------------------------------------

    print("\nTraining completed — saving model")

    # Create results folder safely
    os.makedirs("results", exist_ok=True)

    # Save model to correct evaluation folder
    torch.save(agent.model.state_dict(), "results/dqn_model.pth")

    print("Model saved as: results/dqn_model.pth\n")

    return rewards_history


# ----------------------------------------
# RUN
# ----------------------------------------

if __name__ == "__main__":
    train_dqn()
