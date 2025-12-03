from src.env.factory_env import SmartFactoryEnv

# Create factory
env = SmartFactoryEnv()

# Reset factory
state = env.reset()

print(" Factory started")
print("State size:", len(state))

# Try a few test actions
for step in range(5):

    # Random action
    random_action = env.ACTION_SIZE // 2

    state, reward, done, _ = env.step(random_action)

    print(
        f"Step: {step+1}",
        "| Reward:", round(reward, 2),
        "| Shift done:", done
    )
