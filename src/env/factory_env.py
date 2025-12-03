"""
SMART FACTORY ENVIRONMENT

This file creates a simple factory world for Reinforcement Learning.

We simulate:

- 4 workers
- 5 machines
- 1 workday = 8 hours = 16 steps (30 minutes per step)

At each step:
    - The AI picks ONE worker
    - And assigns that worker to ONE machine (or idle)

The environment then:
    - Simulates job production
    - Increases worker fatigue
    - Damages machine health
    - Calculates a reward

This code is written in VERY SIMPLE STYLE
so beginners can understand it easily.
"""

import numpy as np


class SmartFactoryEnv:
    """
    This class represents the entire factory.

    It follows the normal RL design:

    - reset() -> start a new day
    - step(action) -> take one action and move time forward
    """

    def __init__(self):
        """
        Create the basic factory settings.
        """

        # ----- FACTORY SETTINGS -----
        self.NUM_WORKERS = 4             # Total number of workers
        self.NUM_MACHINES = 5            # Total number of machines

        # Machines + 1 option for IDLE
        self.NUM_TARGETS = self.NUM_MACHINES + 1

        # Total number of possible actions:
        # Worker 1 -> Machine/Idle
        # Worker 2 -> Machine/Idle
        # ...
        self.ACTION_SIZE = self.NUM_WORKERS * self.NUM_TARGETS

        # One day shift = 8 hours
        self.MAX_STEPS = 16

        # Start first episode
        self.reset()

    # ----------------------------------------------------

    def reset(self):
        """
        This function starts a new episode (new work day).

        We randomly create a new factory state:

        - Workers are randomly assigned
        - Workers start fresh with low fatigue
        - Machines start healthy
        - Job queues are randomly filled
        """

        self.step_count = 0

        # Random initial assignments
        self.worker_assignments = np.random.randint(
            0,
            self.NUM_TARGETS,
            self.NUM_WORKERS
        )

        # Fatigue values between 0 and 0.3
        self.worker_fatigue = np.random.uniform(
            0.0,
            0.3,
            self.NUM_WORKERS
        )

        # Machines start healthy
        self.machine_health = np.random.uniform(
            0.7,
            1.0,
            self.NUM_MACHINES
        )

        # Each machine has jobs waiting
        self.machine_queues = np.random.randint(
            3,
            10,
            self.NUM_MACHINES
        )

        # Return the full state to the AI
        return self.get_state()

    # ----------------------------------------------------

    def get_state(self):
        """
        This makes the factory info into ONE long list of numbers
        so the AI brain (neural network) can read it easily.

        The state includes:

        - Which machine each worker is on
        - Worker fatigue values
        - Machine health values
        - Number of jobs waiting on each machine
        - Current time of the shift

        Everything is scaled to small numbers
        so the AI trains more smoothly.
        """

        state = np.concatenate([
            self.worker_assignments,

            self.worker_fatigue,

            self.machine_health,

            self.machine_queues / 20.0,

            np.array([self.step_count / self.MAX_STEPS])
        ])

        # Convert to simple float numbers
        return state.astype(np.float32)

    # ----------------------------------------------------

    def step(self, action):
        """
        Take ONE action and move time forward by 30 minutes.

        The action means:

            Pick ONE worker
            Assign that worker to ONE machine (or idle)

        Then the factory:

            - Produces jobs
            - Increases fatigue
            - Damages machines
            - Calculates reward

        Finally:

            - Increases step count
            - Returns new state, reward, done
        """

        # ---------------------------------------
        # Decode action into worker + target
        # ---------------------------------------

        worker_id = action // self.NUM_TARGETS
        target_id = action % self.NUM_TARGETS

        # Assign worker to machine
        self.worker_assignments[worker_id] = target_id

        # ---------------------------------------
        # SIMULATE FACTORY WORK
        # ---------------------------------------

        completed_jobs = 0

        for machine in range(self.NUM_MACHINES):

            # Skip machines with no jobs
            if self.machine_queues[machine] == 0:
                continue

            # Count how many workers are at this machine
            workers_here = np.sum(self.worker_assignments == machine)

            if workers_here > 0:

                # Each worker helps complete 1 job
                jobs_done = min(
                    workers_here,
                    self.machine_queues[machine]
                )

                self.machine_queues[machine] -= jobs_done
                completed_jobs += jobs_done

                # Machines lose health when used
                self.machine_health[machine] -= 0.01 * workers_here

        # ---------------------------------------
        # UPDATE FATIGUE
        # ---------------------------------------

        self.worker_fatigue += 0.03
        self.worker_fatigue = np.clip(self.worker_fatigue, 0.0, 1.0)

        # ---------------------------------------
        # CALCULATE PENALTIES
        # ---------------------------------------

        # Overloaded machines = queues too large
        overloaded = np.sum(self.machine_queues > 10)

        avg_fatigue = self.worker_fatigue.mean()

        # ---------------------------------------
        # CALCULATE REWARD
        # ---------------------------------------

        reward = (
            completed_jobs * 10    # Good work gives reward
            - overloaded           # Overload = small penalty
            - avg_fatigue          # Tired workers = penalty
        )

        # ---------------------------------------
        # FINISH STEP
        # ---------------------------------------

        self.step_count += 1

        done = self.step_count >= self.MAX_STEPS

        return self.get_state(), reward, done, {}
