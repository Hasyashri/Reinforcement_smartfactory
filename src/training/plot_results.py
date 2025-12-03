"""
PLOTTING TRAINING RESULTS

This script shows how our DQN agent learned over time.

It loads the reward history saved during training
and draws learning curves for demonstration.
"""

import matplotlib.pyplot as plt
import numpy as np
from training.train_dqn import train_dqn
import os

# Create results folder automatically if not exists
os.makedirs("results", exist_ok=True)

# ----------------------------------------
# TRAIN AGAIN BUT CAPTURE REWARDS
# ----------------------------------------

print(" Re-running quick training for plotting...")
rewards = train_dqn()


# ----------------------------------------
# SIMPLE REWARD CURVE
# ----------------------------------------

plt.figure(figsize=(10, 5))
plt.plot(rewards, label="Total Reward per Episode")
plt.xlabel("Episode (Factory Shifts)")
plt.ylabel("Episode Reward")
plt.title("DQN Learning Progress — Smart Factory Scheduling")
plt.legend()
plt.grid(True)
plt.savefig("results/training_rewards_raw.png")
plt.show()


# ----------------------------------------
# SMOOTHED MOVING AVERAGE
# ----------------------------------------

window = 20
moving_avg = np.convolve(
    rewards,
    np.ones(window)/window,
    mode="valid"
)

plt.figure(figsize=(10, 5))
plt.plot(moving_avg, label="20-Episode Moving Average", color="orange")
plt.xlabel("Episode (Factory Shifts)")
plt.ylabel("Average Reward")
plt.title("Smoothed Learning Curve (Moving Average)")
plt.legend()
plt.grid(True)
plt.savefig("results/training_rewards_smoothed.png")
plt.show()


print(" Plots saved:")
print("  results/training_rewards_raw.png")
print("  results/training_rewards_smoothed.png")