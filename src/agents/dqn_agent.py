"""
DQN AGENT (Deep Q-Network)

This file teaches our AI how to LEARN.

The agent:
- Looks at the factory state
- Chooses actions
- Stores memories
- Learns from past decisions using a neural network

This code is written VERY simply so beginners can understand it.
"""

from turtle import done
import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim

# ----------------------------------------
#  NEURAL NETWORK - THE AI BRAIN
# ----------------------------------------

class DQNNet(nn.Module):
    """
    This neural network predicts the Q-value
    of each possible action for a given state.
    """

    def __init__(self, input_size, output_size):
        super().__init__()

        self.model = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),

            nn.Linear(128, 128),
            nn.ReLU(),

            nn.Linear(128, output_size)
        )

    def forward(self, x):
        return self.model(x)


# ----------------------------------------
#  MEMORY BUFFER
# ----------------------------------------

class ReplayBuffer:
    """
    Stores experience:

    (state, action, reward, next_state, done)

    We randomly sample memories later to teach the AI.
    """

    def __init__(self, max_size=50_000):
        self.memory = []
        self.max_size = max_size

    def add(self, experience):
        self.memory.append(experience)
        if len(self.memory) > self.max_size:
            self.memory.pop(0)

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def size(self):
        return len(self.memory)


# ----------------------------------------
#  DQN AGENT
# ----------------------------------------

class DQNAgent:

    def __init__(self, state_size, action_size):

        self.state_size = state_size
        self.action_size = action_size

        # Learning controls
        self.gamma = 0.95
        self.learning_rate = 0.001

        # Exploration controls
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.995

        # Memory
        self.memory = ReplayBuffer()

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # AI Brain and Target Brain
        self.model = DQNNet(state_size, action_size).to(self.device)
        self.target_model = DQNNet(state_size, action_size).to(self.device)

        # Start target brain same as main brain
        self.update_target_network()

        # Learning optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate
        )

        self.loss_function = nn.MSELoss()

    # ----------------------------------------
    #  Sync main brain to target brain
    # ----------------------------------------

    def update_target_network(self):
        self.target_model.load_state_dict(
            self.model.state_dict()
        )

    # ----------------------------------------
    #  Choose action
    # ----------------------------------------

    def choose_action(self, state):

        # Exploration: random choice
        if np.random.rand() < self.epsilon:
            return random.randint(0, self.action_size - 1)

        # Exploitation: choose best AI prediction
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        with torch.no_grad():
            q_values = self.model(state_tensor)

        return q_values.argmax().item()

    # ----------------------------------------
    #  Store memory
    # ----------------------------------------

    def remember(self, state, action, reward, next_state, done):
        self.memory.add(
            (state, action, reward, next_state, done)
        )

    # ----------------------------------------
    #  Learn from memory
    # ----------------------------------------

    def learn(self, batch_size=64):

        if self.memory.size() < batch_size:
            return

        # Get random memories
        batch = self.memory.sample(batch_size)

        for state, action, reward, next_state, done in batch:

            state_tensor = torch.FloatTensor(state).to(self.device)
            next_state_tensor = torch.FloatTensor(next_state).to(self.device)

            q_current = self.model(state_tensor)[action]

            with torch.no_grad():
                q_future = torch.max(
                    self.target_model(next_state_tensor)
                )

            """# Bellman Equation
            q_target = reward
            if not done:
                q_target = reward + self.gamma * q_future

            loss = self.loss_function(q_current, q_target)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()"""
            # Bellman Equation
            q_target_value = reward
            if not done:
                q_target_value = reward + self.gamma * q_future.item()

            # Convert target into a Tensor
            q_target = torch.tensor(q_target_value).to(self.device)

            # Compute loss safely
            loss = self.loss_function(q_current, q_target)

        # Reduce exploration over time
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        