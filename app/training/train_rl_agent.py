"""
Campus Digital Twin — RL Agent Training (Q-Learning)
====================================================
Trains a Q-learning agent for each of the 8 campus buildings.
State space is discretized (hour x occupancy_bins x temperature_bins)
for tabular Q-learning — no PyTorch or deep RL needed.

Usage:
    python train_rl_agent.py                # all buildings
    python train_rl_agent.py --building TT  # one building
    python train_rl_agent.py --episodes 1000

Saves Q-tables as .npy files in models/:
    models/q_table_TT.npy
    models/q_table_SMV.npy
    ...
"""

import os
import argparse
import numpy as np
from app.ml.rl_environment import CampusEnergyEnv

MODELS_DIR = "models"


def train_q_learning(building_id, episodes=500, alpha=0.1, gamma=0.95, epsilon=0.2, verbose=True):
    """Train a Q-learning agent for one building.

    Args:
        building_id: e.g. "TT"
        episodes: number of training episodes
        alpha: learning rate
        gamma: discount factor
        epsilon: exploration rate (epsilon-greedy)
        verbose: print progress

    Returns:
        dict with training summary
    """
    env = CampusEnergyEnv(building_id=building_id)
    n_states = env.state_size
    n_actions = env.n_actions

    # Initialize Q-table
    q_table = np.zeros((n_states, n_actions))

    episode_rewards = []

    for ep in range(episodes):
        state = env.reset()
        state_idx = env._discretize(state)
        total_reward = 0
        done = False

        while not done:
            # Epsilon-greedy action selection
            if np.random.random() < epsilon:
                action = np.random.randint(n_actions)
            else:
                action = int(np.argmax(q_table[state_idx]))

            reward, next_state, done, info = env.step(action)
            next_state_idx = env._discretize(next_state)

            # Q-learning update
            best_next = np.max(q_table[next_state_idx])
            td_target = reward + gamma * best_next * (1 - done)
            td_error = td_target - q_table[state_idx, action]
            q_table[state_idx, action] += alpha * td_error

            state_idx = next_state_idx
            total_reward += reward

        episode_rewards.append(total_reward)

        if verbose and (ep + 1) % 50 == 0:
            avg_50 = np.mean(episode_rewards[-50:])
            print(f"  Episode {ep+1:4d}/{episodes} | Last-50 avg reward: {avg_50:8.2f}")

    # Save Q-table
    os.makedirs(MODELS_DIR, exist_ok=True)
    q_path = os.path.join(MODELS_DIR, f"q_table_{building_id}.npy")
    np.save(q_path, q_table)

    avg_reward = float(np.mean(episode_rewards[-100:])) if len(episode_rewards) >= 100 else float(np.mean(episode_rewards))
    max_reward = float(np.max(episode_rewards))
    min_reward = float(np.min(episode_rewards))

    if verbose:
        print(f"\n  Q-table saved: {q_path}")
        print(f"  States explored: {n_states} | Actions: {n_actions}")
        print(f"  Avg reward (last 100): {avg_reward:.2f} | Max: {max_reward:.2f} | Min: {min_reward:.2f}")

    return {
        "building_id": building_id,
        "episodes": episodes,
        "avg_reward": round(avg_reward, 2),
        "max_reward": round(max_reward, 2),
        "min_reward": round(min_reward, 2),
        "q_table_path": q_path,
        "state_size": n_states,
        "action_size": n_actions,
    }


def main():
    parser = argparse.ArgumentParser(description="Train RL agents for campus buildings")
    parser.add_argument("--building", type=str, default=None,
                        help="Specific building ID (default: all 8)")
    parser.add_argument("--episodes", type=int, default=500,
                        help="Number of training episodes (default: 500)")
    parser.add_argument("--alpha", type=float, default=0.1,
                        help="Learning rate (default: 0.1)")
    parser.add_argument("--gamma", type=float, default=0.95,
                        help="Discount factor (default: 0.95)")
    parser.add_argument("--epsilon", type=float, default=0.2,
                        help="Exploration rate (default: 0.2)")
    args = parser.parse_args()

    from app.config import VALID_BUILDINGS
    buildings = [args.building] if args.building else VALID_BUILDINGS

    results = []
    for bid in buildings:
        print(f"\n{'='*60}")
        print(f"Training RL agent: {bid}")
        print(f"{'='*60}")
        result = train_q_learning(
            building_id=bid,
            episodes=args.episodes,
            alpha=args.alpha,
            gamma=args.gamma,
            epsilon=args.epsilon,
        )
        results.append(result)

    print(f"\n{'='*60}")
    print("TRAINING COMPLETE")
    print(f"{'='*60}")
    for r in results:
        print(f"  {r['building_id']}: avg_reward={r['avg_reward']}, "
              f"states={r['state_size']}, actions={r['action_size']} -> {r['q_table_path']}")


if __name__ == "__main__":
    main()
