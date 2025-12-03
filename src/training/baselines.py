"""
BASELINE POLICIES

These are "human-style" scheduling rules.
They do NOT learn — they follow fixed logic.

We will compare their performance
to our trained DQN agent.
"""

import numpy as np
from src.env.factory_env import SmartFactoryEnv


# -----------------------------------------
# 1. RANDOM POLICY
# -----------------------------------------
def random_policy(env):
    return np.random.randint(env.ACTION_SIZE)


# -----------------------------------------
# 2. GREEDY POLICY
#    Send a worker to the machine
#    with the biggest job queue
# -----------------------------------------
def greedy_policy(env):

    busiest_machine = np.argmax(env.machine_queues)

    random_worker = np.random.randint(env.NUM_WORKERS)

    action = random_worker * env.NUM_TARGETS + busiest_machine

    return action


# -----------------------------------------
# 3. ROUND ROBIN POLICY
# -----------------------------------------
def round_robin_policy(env, counter):

    worker = counter % env.NUM_WORKERS
    machine = counter % env.NUM_MACHINES

    action = worker * env.NUM_TARGETS + machine

    return action


# -----------------------------------------
# RUN ANY POLICY
# -----------------------------------------
def evaluate_policy(policy_name, episodes=100):

    env = SmartFactoryEnv()

    rewards = []

    rr_counter = 0

    for ep in range(episodes):

        state = env.reset()
        done = False
        ep_reward = 0

        while not done:

            if policy_name == "random":
                action = random_policy(env)

            elif policy_name == "greedy":
                action = greedy_policy(env)

            elif policy_name == "round_robin":
                action = round_robin_policy(env, rr_counter)
                rr_counter += 1

            else:
                raise ValueError("Unknown policy")

            state, reward, done, _ = env.step(action)
            ep_reward += reward

        rewards.append(ep_reward)

    return np.mean(rewards)


# -----------------------------------------
# MAIN RUN
# -----------------------------------------
if __name__ == "__main__":

    EPISODES = 100

    rand_score = evaluate_policy("random", EPISODES)
    rr_score = evaluate_policy("round_robin", EPISODES)
    greedy_score = evaluate_policy("greedy", EPISODES)

    print("\n BASELINE RESULTS (Average reward over", EPISODES , "episodes)")
    print("----------------------------------")
    print("Random Policy      :", round(rand_score,2))
    print("Round Robin Policy :", round(rr_score,2))
    print("Greedy Policy      :", round(greedy_score,2))
