"""
TP3 Exercices 3-4: Commande Monte Carlo avec Epsilon-Greedy

Objectif:
- Implementer l'algorithme MC Control
- Utiliser une politique epsilon-greedy
- Apprendre une politique optimale sans modele

Theorie:
  1. Generer episodes avec epsilon-greedy sur Q-table courante
  2. Pour chaque (s,a) visite: Q(s,a) ← moyenne des retours
  3. Ameliorer politique: π(s) = greedy par rapport a Q
"""

import gymnasium as gym
import numpy as np
from typing import List, Tuple, Dict, Callable
import matplotlib.pyplot as plt

class MCControl:
    """Implementation de la commande Monte Carlo."""

    def __init__(self, env: gym.Env, epsilon: float = 0.1):
        """
        Initialise l'algorithme.

        Args:
            env: Environnement Gym
            epsilon: Parametre d'exploration (epsilon-greedy)
        """
        self.env = env
        self.epsilon = epsilon

        # Q-function et statistiques
        self.Q = {}              # Q[(state, action)] = valeur Q
        self.N = {}              # N[(state, action)] = nombre de visites
        self.returns = {}        # returns[(state, action)] = somme des retours

        # Policy
        self.policy = {}         # policy[state] = action

        # Pour tracking
        self.episode_returns = []

    def epsilon_greedy_policy(self, state: Tuple, Q: Dict) -> int:
        """
        Exercice 4.2: Politique epsilon-greedy.

        Avec probabilite epsilon: action aleatoire
        Sinon: action avec Q max (greedy)
        """
        if np.random.random() < self.epsilon:
            # Exploration: action aleatoire
            return self.env.action_space.sample()
        else:
            # Exploitation: greedy sur Q
            # Si etat jamais vu, retourner action aleatoire
            if state not in Q or all(Q.get((state, a), 0) == 0
                                     for a in range(self.env.action_space.n)):
                return self.env.action_space.sample()

            # Selectionner action avec max Q
            q_values = [Q.get((state, a), 0) for a in range(self.env.action_space.n)]
            return np.argmax(q_values)

    def generate_episode(self, Q: Dict) -> List[Tuple]:
        """
        Exercice 4.3: Genere un episode avec politique epsilon-greedy.

        Retourne: [(state, action, reward), ...]
        """
        episode = []
        state, _ = self.env.reset()

        for _ in range(100):  # max 100 pas
            action = self.epsilon_greedy_policy(state, Q)
            next_state, reward, done, truncated, info = self.env.step(action)

            episode.append((state, action, reward))

            if done:
                break

            state = next_state

        return episode

    def mc_control_on_policy(self, num_iterations: int = 100000) -> Dict:
        """
        Exercice 4.4: Implemente MC Control On-Policy.

        Alterne entre:
        1. Generation d'episodes avec epsilon-greedy
        2. Mise a jour de Q et politique
        """
        print("=" * 70)
        print("MONTE CARLO CONTROL - ON-POLICY")
        print("=" * 70)
        print(f"Epsilon: {self.epsilon}")
        print(f"Nombre d'iterations: {num_iterations}")
        print("-" * 70)

        for iteration in range(num_iterations):
            # Generer episode
            episode = self.generate_episode(self.Q)

            # Calculer retours et mettre a jour Q
            G = 0  # Retour
            visited_sa = set()

            for t in range(len(episode) - 1, -1, -1):
                state, action, reward = episode[t]
                G += reward

                # Cle (state, action)
                sa_pair = (state, action)

                # First-visit: updater seulement premiere visite
                if sa_pair not in visited_sa:
                    visited_sa.add(sa_pair)

                    if sa_pair not in self.returns:
                        self.returns[sa_pair] = 0.0
                        self.N[sa_pair] = 0

                    self.returns[sa_pair] += G
                    self.N[sa_pair] += 1
                    self.Q[sa_pair] = self.returns[sa_pair] / self.N[sa_pair]

            # Mettre a jour politique pour etats visites
            for state, action in visited_sa:
                if state not in self.policy:
                    self.policy[state] = 0

                # Amelioration de politique: greedy
                q_values = [self.Q.get((state, a), 0)
                           for a in range(self.env.action_space.n)]
                self.policy[state] = np.argmax(q_values)

            # Tracking du retour
            episode_return = sum(r for _, _, r in episode)
            self.episode_returns.append(episode_return)

            # Afficher progres
            if (iteration + 1) % (num_iterations // 10) == 0:
                avg_return = np.mean(self.episode_returns[-(num_iterations//10):])
                print(f"  Iteration {iteration + 1:7d} | Retour moyen: {avg_return:+.2f}")

        print("\n[OK] MC Control termine!")
        return self.Q, self.policy

def test_blackjack_mc_control():
    """Teste MC Control sur Blackjack - Exercice 4.5"""
    print("\n" + "=" * 70)
    print("TEST: MC CONTROL - BLACKJACK")
    print("=" * 70)

    env = gym.make('Blackjack-v1')

    # Entrainer l'agent
    mc = MCControl(env, epsilon=0.1)
    Q, policy = mc.mc_control_on_policy(num_iterations=20000)

    print(f"\n1. STATISTIQUES D'ENTRAÎNEMENT:")
    print("-" * 70)
    print(f"Nombre d'etats visites: {len(policy)}")
    print(f"Nombre de (s,a) pairs visites: {len(Q)}")
    print(f"Retour moyen (dernier 1000): {np.mean(mc.episode_returns[-1000:]):+.3f}")
    print(f"Retour max: {np.max(mc.episode_returns):+.3f}")

    # Exemples de politique apprise
    print(f"\n2. POLITIQUE APPRISE (Exemples):")
    print("-" * 70)
    print(f"{'État':25} {'Action':10} {'Q-Value':>10}")
    print("-" * 70)

    example_states = [
        (10, 1, False),
        (15, 2, False),
        (18, 4, False),
        (20, 5, False),
        (12, 4, True),
        (21, 1, True),
    ]

    for state in example_states:
        if state in policy:
            action = policy[state]
            action_name = "Stand" if action == 0 else "Hit"
            q_val = Q.get((state, action), 0)
            print(f"{str(state):25} {action_name:10} {q_val:+10.4f}")

    # Tester la politique apprise
    print(f"\n3. TEST DE LA POLITIQUE APPRISE:")
    print("-" * 70)

    wins = 0
    losses = 0
    draws = 0

    for _ in range(10000):
        state, _ = env.reset()
        done = False

        while not done:
            if state not in policy:
                # Si etat jamais vu: politique aleatoire
                action = env.action_space.sample()
            else:
                action = policy[state]

            next_state, reward, done, truncated, info = env.step(action)

            if done:
                if reward > 0:
                    wins += 1
                elif reward < 0:
                    losses += 1
                else:
                    draws += 1

            state = next_state

    total = wins + losses + draws
    print(f"Resultats sur 10000 episodes:")
    print(f"  Victoires: {wins:5d} ({100*wins/total:5.1f}%)")
    print(f"  Defaites:  {losses:5d} ({100*losses/total:5.1f}%)")
    print(f"  Nuls:      {draws:5d} ({100*draws/total:5.1f}%)")

    env.close()
    return mc, Q, policy

def plot_mc_control_learning(mc: MCControl):
    """Affiche l'apprentissage du MC Control."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Retours bruts
    axes[0].plot(mc.episode_returns, alpha=0.5, linewidth=0.5)
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Return')
    axes[0].set_title('MC Control: Returns par Episode')
    axes[0].grid(True, alpha=0.3)

    # Plot 2: Moyennes mobiles
    window = 100
    moving_avg = np.convolve(mc.episode_returns, np.ones(window)/window, mode='valid')
    axes[1].plot(moving_avg, linewidth=2, color='orange')
    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel(f'Moyenne Mobile (window={window})')
    axes[1].set_title('MC Control: Tendance d\'apprentissage')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('mc_control_learning.png', dpi=100, bbox_inches='tight')
    print("\n[OK] Graphique sauvegarde: mc_control_learning.png")
    plt.show()

def plot_learned_policy(policy: Dict):
    """Visualise la politique apprise."""
    # Creer une grille
    player_range = range(12, 22)
    dealer_range = range(1, 11)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for usable_ace_idx, usable_ace in enumerate([False, True]):
        policy_matrix = np.zeros((len(player_range), len(dealer_range)))

        for i, player_sum in enumerate(player_range):
            for j, dealer_showing in enumerate(dealer_range):
                state = (player_sum, dealer_showing, usable_ace)
                action = policy.get(state, 0)
                policy_matrix[i, j] = action

        im = axes[usable_ace_idx].imshow(policy_matrix, cmap='RdYlGn', aspect='auto',
                                        vmin=0, vmax=1)
        axes[usable_ace_idx].set_xticks(range(len(dealer_range)))
        axes[usable_ace_idx].set_yticks(range(len(player_range)))
        axes[usable_ace_idx].set_xticklabels(dealer_range)
        axes[usable_ace_idx].set_yticklabels(player_range)
        axes[usable_ace_idx].set_xlabel('Dealer Showing')
        axes[usable_ace_idx].set_ylabel('Player Sum')
        axes[usable_ace_idx].set_title(f'Policy - Usable Ace = {usable_ace}')

        # Ajouter texte (Stand/Hit)
        for i in range(len(player_range)):
            for j in range(len(dealer_range)):
                action = policy_matrix[i, j]
                text = "Stand" if action == 0 else "Hit"
                axes[usable_ace_idx].text(j, i, text[0], ha='center', va='center',
                                         color='white' if action == 0 else 'black',
                                         fontweight='bold')

    plt.tight_layout()
    plt.savefig('blackjack_policy_learned.png', dpi=100, bbox_inches='tight')
    print("[OK] Graphique sauvegarde: blackjack_policy_learned.png")
    plt.show()

def main():
    """Programme principal."""
    print("\n" + "=" * 70)
    print("TP3 EXERCICES 3-4: MONTE CARLO CONTROL")
    print("=" * 70)

    mc, Q, policy = test_blackjack_mc_control()
    plot_mc_control_learning(mc)
    plot_learned_policy(policy)

    print("\n[OK] MC Control termine!")

if __name__ == "__main__":
    np.random.seed(42)
    main()
