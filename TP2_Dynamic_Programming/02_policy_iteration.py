"""
TP2 Exercice 2: Iteration de Politique (Policy Iteration)

Objectif:
- Implementer l'evaluation de politique (Policy Evaluation)
- Implementer l'amelioration de politique (Policy Improvement)
- Trouver la politique optimale

Theorie:
  Policy Evaluation: V(s) ← Σ_a π(a|s) Σ_s' P(s'|s,a)[R + γV(s')]
  Policy Improvement: π'(s) = argmax_a Σ_s' P(s'|s,a)[R + γV(s')]
"""

import gymnasium as gym
import numpy as np
from typing import Tuple
import matplotlib.pyplot as plt

class PolicyIteration:
    """Implementation de l'iteration de politique."""

    def __init__(self, env: gym.Env, gamma: float = 1.0,
                 threshold: float = 1e-20, max_iterations: int = 1000):
        """Initialise l'algorithme."""
        self.env = env.unwrapped  # Acceder a env non-wrapped pour P
        self.gamma = gamma
        self.threshold = threshold
        self.max_iterations = max_iterations
        self.num_states = env.observation_space.n
        self.num_actions = env.action_space.n

        # Initialiser la politique uniformement
        self.policy = np.ones((self.num_states, self.num_actions)) / self.num_actions
        self.value_table = np.zeros(self.num_states)

        self.policy_eval_iterations = []
        self.policy_improvement_steps = []

    def compute_value_function(self, policy: np.ndarray) -> np.ndarray:
        """
        Exercice 2.1: Évaluation de politique - Calcule V(s) pour une politique donnee.

        V(s) = Σ_a π(a|s) Σ_s' P(s'|s,a)[R(s,a,s') + γV(s')]
        """
        value_table = np.zeros(self.num_states)
        eval_iterations = 0

        print(f"\n  Policy Evaluation:")
        print(f"  {'-' * 60}")

        for eval_iter in range(self.max_iterations):
            value_table_old = value_table.copy()

            # Pour chaque etat
            for state in range(self.num_states):
                v = 0.0

                # Pour chaque action
                for action in range(self.num_actions):
                    # Probabilite de prendre cette action dans cette politique
                    action_prob = policy[state, action]

                    # Transitions
                    transitions = self.env.P[state][action]

                    # V(s) = π(a|s) * Σ_s' P(s'|s,a)[R + γV(s')]
                    for prob, next_state, reward, done in transitions:
                        v += action_prob * prob * (reward + self.gamma * value_table[next_state])

                value_table[state] = v

            # Verifier convergence
            delta = np.max(np.abs(value_table_old - value_table))
            eval_iterations += 1

            if eval_iter % 50 == 0:
                print(f"    Iter {eval_iter:3d}: Delta = {delta:.2e}")

            if delta < self.threshold:
                print(f"    [OK] Convergence en {eval_iterations} iterations")
                break

        self.policy_eval_iterations.append(eval_iterations)
        return value_table

    def improve_policy(self, value_table: np.ndarray) -> Tuple[np.ndarray, bool]:
        """
        Exercice 2.2: Amelioration de politique - Extrait une meilleure politique.

        π'(s) = argmax_a Σ_s' P(s'|s,a)[R + γV(s')]
        """
        policy_old = self.policy.copy()
        policy_new = np.zeros_like(self.policy)

        print(f"\n  Policy Improvement:")
        print(f"  {'-' * 60}")

        for state in range(self.num_states):
            q_values = []

            for action in range(self.num_actions):
                transitions = self.env.P[state][action]

                q_value = 0.0
                for prob, next_state, reward, done in transitions:
                    q_value += prob * (reward + self.gamma * value_table[next_state])

                q_values.append(q_value)

            # Politique deterministe: greedy
            best_action = np.argmax(q_values)
            policy_new[state, best_action] = 1.0

        # Verifier si politique changee
        policy_changed = not np.allclose(policy_old, policy_new)

        if not policy_changed:
            print(f"    [OK] Politique convergeante (stable)")
        else:
            print(f"    -> Politique amelioree")

        self.policy_improvement_steps.append(1 if policy_changed else 0)

        return policy_new, policy_changed

    def policy_iteration(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Exercice 2.3: Algorithme complet d'iteration de politique.

        Alterne entre Policy Evaluation et Policy Improvement jusqu'a convergence.
        """
        print("=" * 70)
        print("POLICY ITERATION")
        print("=" * 70)
        print(f"Nombre d'etats: {self.num_states}")
        print(f"Nombre d'actions: {self.num_actions}")
        print(f"Gamma: {self.gamma}, Threshold: {self.threshold}")
        print("-" * 70)

        for policy_iter in range(self.max_iterations):
            print(f"\nIteration {policy_iter + 1}:")

            # Étape 1: Évaluation de politique
            self.value_table = self.compute_value_function(self.policy)

            # Étape 2: Amelioration de politique
            self.policy, policy_changed = self.improve_policy(self.value_table)

            # Arreter si politique stable
            if not policy_changed:
                print(f"\n[OK] Convergence atteinte a l'iteration {policy_iter + 1}")
                break

        return self.policy, self.value_table

    def policy_to_deterministic(self, policy: np.ndarray) -> np.ndarray:
        """Convertit une politique stochastique en politique deterministe."""
        return np.argmax(policy, axis=1)

    def policy_to_grid(self, policy: np.ndarray) -> str:
        """Affiche la politique sous forme de grille."""
        action_names = ['U', 'D', 'L', 'R']
        deterministic_policy = self.policy_to_deterministic(policy)

        grid = ""
        for i in range(4):
            row = ""
            for j in range(4):
                state = i * 4 + j
                action = deterministic_policy[state]
                row += action_names[action] + " "
            grid += row + "\n"
        return grid

def solve_frozen_lake_pi():
    """Resout Frozen Lake avec Policy Iteration - Exercice 2.3"""
    print("\n" + "=" * 70)
    print("RÉSOLUTION DU FROZEN LAKE - POLICY ITERATION")
    print("=" * 70)

    env = gym.make('FrozenLake-v1')

    pi = PolicyIteration(env, gamma=1.0, threshold=1e-20, max_iterations=100)
    policy, value_table = pi.policy_iteration()

    # Resultats
    print("\n" + "=" * 70)
    print("RÉSULTATS")
    print("=" * 70)

    print(f"\nFonction de valeur (premiers etats):")
    for i in range(min(4, len(value_table))):
        print(f"  V[{i}] = {value_table[i]:.4f}")

    deterministic_policy = pi.policy_to_deterministic(policy)
    print(f"\nPolitique optimale (grille 4x4):")
    print(pi.policy_to_grid(policy))

    # Test
    test_policy(env, deterministic_policy, "Policy Iteration")

    env.close()
    return pi, policy, value_table

def test_policy(env: gym.Env, policy: np.ndarray, method_name: str,
               num_episodes: int = 10):
    """Teste une politique."""
    print("\n" + "=" * 70)
    print(f"TEST DE LA POLITIQUE - {method_name}")
    print("=" * 70)

    successes = 0

    print(f"{'Episode':>10} {'Return':>10} {'Success':>10}")
    print("-" * 70)

    for episode_num in range(num_episodes):
        state, _ = env.reset()
        total_reward = 0
        done = False

        while not done:
            action = policy[state]
            next_state, reward, done, truncated, info = env.step(action)
            total_reward += reward
            state = next_state

        if total_reward > 0:
            successes += 1

        if episode_num < 10:
            status = "[OK] Win" if total_reward > 0 else "✗ Fail"
            print(f"{episode_num:10d} {total_reward:10.1f} {status:>10}")

    print("-" * 70)
    print(f"Taux de succes: {successes}/{num_episodes} = {100*successes/num_episodes:.1f}%")

def main():
    """Programme principal."""
    pi, policy, value_table = solve_frozen_lake_pi()

if __name__ == "__main__":
    np.random.seed(42)
    main()
