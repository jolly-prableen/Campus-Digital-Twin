"""
Campus Digital Twin — RL Environment
====================================
Gymnasium-style environment for learning optimal campus energy management
actions. Uses discretized state spaces compatible with Q-learning.

State: [hour_of_day, occupancy_level, temperature_c]
  - hour_of_day:        0-23 (integer)
  - occupancy_level:    0.0-1.0 (fraction, 0 = empty, 1 = full)
  - temperature_c:      22-35 (Celsius, typical Vellore range)

Actions:
  0 = reduce_hvac       — cut HVAC load during low-occupancy hours
  1 = efficient_lighting — switch to energy-efficient lighting mode
  2 = load_shifting     — defer non-critical loads to off-peak hours
  3 = water_recycling   — optimize water recycling system usage
  4 = normal_operation  — no changes needed

Reward:
  - Negative of electricity cost (minimize cost)
  - Penalty for discomfort (if HVAC reduced during peak hours with high occupancy)
  - Bonus for water savings when water_recycling is active

Usage:
    env = CampusEnergyEnv(building_id="TT")
    state = env.reset()
    reward, next_state, done, info = env.step(action)
"""

import numpy as np
from app.ml.whatif import get_baseline_forecast, ELECTRICITY_TARIFF_INR_PER_KWH

# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------
HOURS_PER_DAY = 24
MAX_OCCUPANCY = 1.0
MIN_TEMP_C = 22.0
MAX_TEMP_C = 35.0

# Discretization bins
OCCUPANCY_BINS = np.array([0.0, 0.25, 0.5, 0.75, 1.01])  # 4 bins
TEMP_BINS = np.array([22, 26, 30, 36])  # 3 bins

# HVAC reduction impact
HVAC_REDUCTION_FRACTION = 0.30  # 30% savings when reducing HVAC
HVAC_DISCOMFORT_PENALTY = -5.0  # penalty for reducing HVAC when uncomfortable

# Efficient lighting savings
LIGHTING_SAVINGS_FRACTION = 0.20  # 20% savings from efficient lighting

# Load shifting savings
LOAD_SHIFT_SAVINGS_FRACTION = 0.15  # 15% savings from off-peak shifting
PEAK_HOURS = set(range(10, 18))  # 10am-6pm

# Water recycling savings
WATER_RECYCLING_SAVINGS_FRACTION = 0.25  # 25% water savings

ACTION_NAMES = [
    "reduce_hvac",
    "efficient_lighting",
    "load_shifting",
    "water_recycling",
    "normal_operation",
]


class CampusEnergyEnv:
    """Simplified RL environment for campus energy management."""

    def __init__(self, building_id="TT"):
        self.building_id = building_id
        self.action_names = ACTION_NAMES
        self.n_actions = len(ACTION_NAMES)

        # State dimensions: [hour, occupancy, temperature]
        self.n_hours = HOURS_PER_DAY
        self.n_occupancy = len(OCCUPANCY_BINS) - 1
        self.n_temp = len(TEMP_BINS) - 1
        self.state_size = self.n_hours * self.n_occupancy * self.n_temp

        # Get baseline forecast for this building
        try:
            self.baseline = get_baseline_forecast(building_id, "electricity_kwh")
        except Exception:
            self.baseline = np.full(24, 100.0)  # fallback

        self.mean_baseline = float(np.mean(self.baseline))
        self.current_hour = 0
        self.current_occupancy = 0.5
        self.current_temp = 28.0
        self.steps_taken = 0

    def _get_obs(self):
        return np.array([
            self.current_hour,
            self.current_occupancy,
            self.current_temp,
        ], dtype=np.float32)

    def _discretize(self, state):
        hour = int(state[0]) % HOURS_PER_DAY
        occ_idx = np.digitize(state[1], OCCUPANCY_BINS) - 1
        occ_idx = np.clip(occ_idx, 0, self.n_occupancy - 1)
        temp_idx = np.digitize(state[2], TEMP_BINS) - 1
        temp_idx = np.clip(temp_idx, 0, self.n_temp - 1)
        return hour * self.n_occupancy * self.n_temp + occ_idx * self.n_temp + temp_idx

    def reset(self):
        self.current_hour = np.random.randint(0, HOURS_PER_DAY)
        self.current_occupancy = np.random.uniform(0.0, 1.0)
        self.current_temp = np.random.uniform(MIN_TEMP_C, MAX_TEMP_C)
        self.steps_taken = 0
        return self._get_obs()

    def step(self, action):
        if action not in range(self.n_actions):
            raise ValueError(f"Invalid action {action}. Must be 0-{self.n_actions-1}")

        # Baseline cost for current hour
        base_elec = float(self.baseline[self.current_hour % 24])
        base_cost = base_elec * ELECTRICITY_TARIFF_INR_PER_KWH

        # Apply action
        if action == 0:  # reduce_hvac
            # Only beneficial during low occupancy
            if self.current_occupancy < 0.5:
                elec_saved = base_elec * HVAC_REDUCTION_FRACTION
                reward = elec_saved * ELECTRICITY_TARIFF_INR_PER_KWH
            else:
                # Penalize for discomfort
                reward = HVAC_DISCOMFORT_PENALTY

        elif action == 1:  # efficient_lighting
            elec_saved = base_elec * LIGHTING_SAVINGS_FRACTION
            reward = elec_saved * ELECTRICITY_TARIFF_INR_PER_KWH

        elif action == 2:  # load_shifting
            if self.current_hour in PEAK_HOURS:
                elec_saved = base_elec * LOAD_SHIFT_SAVINGS_FRACTION
                reward = elec_saved * ELECTRICITY_TARIFF_INR_PER_KWH
            else:
                # Already off-peak, minimal benefit
                reward = 0.5

        elif action == 3:  # water_recycling
            # Water savings converted to electricity-equivalent savings
            water_savings_litre = base_elec * WATER_RECYCLING_SAVINGS_FRACTION
            reward = water_savings_litre * 0.04  # Rs 0.04/litre savings

        else:  # normal_operation (4)
            reward = -base_cost * 0.01  # small baseline cost signal

        # Advance time
        self.current_hour = (self.current_hour + 1) % HOURS_PER_DAY
        self.current_occupancy = np.clip(
            self.current_occupancy + np.random.uniform(-0.1, 0.1), 0.0, 1.0
        )
        self.current_temp = np.clip(
            self.current_temp + np.random.uniform(-1.0, 1.0), MIN_TEMP_C, MAX_TEMP_C
        )
        self.steps_taken += 1

        done = self.steps_taken >= HOURS_PER_DAY
        next_state = self._get_obs()

        info = {
            "building_id": self.building_id,
            "hour": (self.current_hour - 1) % HOURS_PER_DAY,
            "baseline_cost_rs": round(base_cost, 4),
            "action_taken": ACTION_NAMES[action],
        }

        return reward, next_state, done, info
