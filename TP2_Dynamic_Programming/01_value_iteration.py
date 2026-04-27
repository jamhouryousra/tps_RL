"""
TP2 Exercice 1: Iteration de Valeur (Value Iteration)

Objectif:
- Implementer l'equation de Bellman iterativement
- Calculer la fonction de valeur optimale
- Extraire une politique optimale

Theorie:
  V(s) ← max_a Σ_s' P(s'|s,a)[R(s,a,s') + γV(s')]

Utilite dans Frozen Lake: Trouver le chemin optimal de S a G sans passer par H
"""

import gymnasium as gym
import numpy as np
from typing import Dict, Tuple, List
import matplotlib.pyplot as plt

class ValueIteration:
    """Implementation de l'iteration de valeur."""

    def __init__(self, env: gym.Env, gamma: float = 1.0,
                 threshold: float = 1e-20, max_iterations: int = 1000):
        """
        Initialise l'algorithme.

        Args:
            env: Environnement Gym
            gamma: Facteur d'actualisation
            threshold: Seuil de convergence
            max_iterations: Nombre maximum d'iterations
        """
        self.env = env.unwrapped  # Acceder a env non-wrapped pour P
        self.gamma = gamma
        self.threshold = threshold
        self.max_iterations = max_iterations
        self.num_states = env.observation_space.n
        self.num_actions = env.action_space.n

        # Initialiser la table de valeurs
        self.value_table = np.zeros(self.num_states)
        self.convergence_history = []

    def value_iteration(self) -> np.ndarray:
        """
        Calcule la fonction de valeur optimale par iteration.

        Retourne: Table de valeurs optimales
        """
        print("=" * 70)
        print("VALUE ITERATION")
        print("=" * 70)
        print(f"Nombre d'etats: {self.num_states}")
        print(f"Nombre d'actions: {self.num_actions}")
        print(f"Gamma: {self.gamma}, Threshold: {self.threshold}")
        print("-" * 70)

        for iteration in range(self.max_iterations):
            # Copier la table precedente
            value_table_old = self.value_table.copy()

            # Mettre a jour chaque etat
            for state in range(self.num_states):
                # Calculer les Q-values pour toutes les actions
                q_values = []

                for action in range(self.num_actions):
                    # Obtenir les transitions P(s'|s,a)
                    transitions = self.env.P[state][action]

                    # Calculer Q(s,a) = Σ_s' P(s'|s,a)[R + γV(s')]
                    q_value = 0.0
                    for prob, next_state, reward, done in transitions:
                        q_value += prob * (reward + self.gamma * self.value_table[next_state])

                    q_values.append(q_value)

                # V(s) = max Q(s,a)
                self.value_table[state] = max(q_values)

            # Verifier la convergence
            delta = np.max(np.abs(value_table_old - self.value_table))
            self.convergence_history.append(delta)

            if (iteration + 1) % 100 == 0:
                print(f"Iteration {iteration + 1:4d} | Delta: {delta:.2e}")

            # Arreter si converge
            if delta < self.threshold:
                print(f"\n[OK] Convergence atteinte a l'iteration {iteration + 1}")
                print(f"   Delta final: {delta:.2e}")
                break

        return self.value_table

    def extract_policy(self, value_table: np.ndarray = None) -> np.ndarray:
        """
        Extrait la politique optimale a partir de la fonction de valeur.

        Exercice 1.2: Extraire politique en selectionnant l'action avec Q max

        Retourne: Policy[state] = action optimal
        """
        if value_table is None:
            value_table = self.value_table

        print("\n" + "=" * 70)
        print("EXTRACTION DE LA POLITIQUE OPTIMALE")
        print("=" * 70)

        policy = np.zeros(self.num_states, dtype=int)

        for state in range(self.num_states):
            q_values = []

            for action in range(self.num_actions):
                transitions = self.env.P[state][action]

                q_value = 0.0
                for prob, next_state, reward, done in transitions:
                    q_value += prob * (reward + self.gamma * value_table[next_state])

                q_values.append(q_value)

            # Policy(s) = argmax Q(s,a)
            policy[state] = np.argmax(q_values)

        print("Politique extraite (premier etat de chaque ligne):")
        print(self.policy_to_grid(policy))

        return policy

    def policy_to_grid(self, policy: np.ndarray) -> str:
        """Affiche la politique sous forme de grille 4x4 pour Frozen Lake."""
        action_names = ['U', 'D', 'L', 'R']  # Up, Down, Left, Right
        grid = ""
        for i in range(4):
            row = ""
            for j in range(4):
                state = i * 4 + j
                action = policy[state]
                row += action_names[action] + " "
            grid += row + "\n"
        return grid

    def plot_convergence(self):
        """Affiche la courbe de convergence."""
        if not self.convergence_history:
            return

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.semilogy(self.convergence_history, linewidth=2)
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Delta (log scale)')
        ax.set_title('Value Iteration: Convergence')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('value_iteration_convergence.png', dpi=100)
        print("[OK] Graphique sauvegarde: value_iteration_convergence.png")
        plt.show()

def solve_frozen_lake_vi():
    """Resout Frozen Lake avec Value Iteration - Exercice 1.3"""
    print("\n" + "=" * 70)
    print("RÉSOLUTION DU FROZEN LAKE - VALUE ITERATION")
    print("=" * 70)

    # Creer l'environnement
    env = gym.make('FrozenLake-v1')

    # Appliquer Value Iteration
    vi = ValueIteration(env, gamma=1.0, threshold=1e-20, max_iterations=1000)
    value_table = vi.value_iteration()

    # Extraire la politique
    policy = vi.extract_policy(value_table)

    # Afficher les resultats
    print("\n" + "=" * 70)
    print("RÉSULTATS")
    print("=" * 70)

    print(f"\nFonction de valeur (premiers etats):")
    for i in range(min(4, len(value_table))):
        print(f"  V[{i}] = {value_table[i]:.4f}")

    print(f"\nPolitique optimale (grille 4x4):")
    print(vi.policy_to_grid(policy))

    # Visualiser la convergence
    vi.plot_convergence()

    # Test: executer un episode avec la politique optimale
    test_policy_on_environment(env, policy, "Value Iteration")

    env.close()
    return vi, policy

def test_policy_on_environment(env: gym.Env, policy: np.ndarray,
                              method_name: str, num_episodes: int = 10):
    """Teste la politique sur l'environnement."""
    print("\n" + "=" * 70)
    print(f"TEST DE LA POLITIQUE - {method_name}")
    print("=" * 70)

    returns = []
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

        returns.append(total_reward)
        if total_reward > 0:
            successes += 1

        if episode_num < 10:
            status = "[OK] Win" if total_reward > 0 else "[FAIL]"
            print(f"{episode_num:10d} {total_reward:10.1f} {status:>10}")

    print("-" * 70)
    print(f"Taux de succes: {successes}/{num_episodes} = {100*successes/num_episodes:.1f}%")
    print(f"Moyenne returns: {np.mean(returns):.3f}")

def main():
    """Programme principal."""
    vi, policy = solve_frozen_lake_vi()

if __name__ == "__main__":
    np.random.seed(42)
    main()
