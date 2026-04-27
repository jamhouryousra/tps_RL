"""
TP3 Exercices 1-2: Prediction Monte Carlo (Every-visit et First-visit)

Objectif:
- Implementer la prediction MC avec une politique donnee
- Generer des episodes selon la politique
- Estimer V(s) par la moyenne des retours

Environnement: Blackjack-v1
État: (player_sum, dealer_showing, usable_ace)
Actions: 0 (Stand), 1 (Hit)
Recompense: +1 (win), -1 (loss), 0 (draw)
"""

import gymnasium as gym
import numpy as np
from typing import List, Tuple, Dict
import matplotlib.pyplot as plt

class MCPrediction:
    """Implementation de la prediction Monte Carlo."""

    def __init__(self, env: gym.Env):
        """Initialise l'environnement et structures de donnees."""
        self.env = env
        # Structures pour stocker les retours
        self.total_return = {}  # total_return[state] = somme des retours
        self.N = {}              # N[state] = nombre de visites
        self.value_table = {}    # value_table[state] = V(s) moyen

    def policy_simple(self, state: Tuple) -> int:
        """
        Exercice 2.1: Politique simple pour Blackjack.

        Regle: Hit si player_sum <= 19, sinon Stand
        """
        player_sum, dealer_showing, usable_ace = state

        if player_sum >= 20:
            return 0  # Stand
        else:
            return 1  # Hit

    def generate_episode(self, policy_fn) -> List[Tuple]:
        """
        Exercice 2.2: Genere un episode suivant une politique.

        Retourne: [(state, action, reward), ...]
        """
        episode = []
        state, _ = self.env.reset()

        for _ in range(100):  # max 100 pas
            # Selectionner action selon politique
            action = policy_fn(state)

            # Executer action
            next_state, reward, done, truncated, info = self.env.step(action)

            # Stocker dans episode
            episode.append((state, action, reward))

            if done:
                break

            state = next_state

        return episode

    def mc_prediction_every_visit(self, policy_fn, num_iterations: int = 500000) -> Dict:
        """
        Exercice 2.3: Prediction MC - Every-visit.

        Calcule V(s) = moyenne des retours chaque fois que s est visite.
        """
        print("=" * 70)
        print("MONTE CARLO PREDICTION - EVERY-VISIT")
        print("=" * 70)
        print(f"Nombre d'iterations (episodes): {num_iterations}")
        print("-" * 70)

        for iteration in range(num_iterations):
            # Generer episode
            episode = self.generate_episode(policy_fn)

            # Calculer retours et mettre a jour
            G = 0  # Retour cumulatif
            for t in range(len(episode) - 1, -1, -1):
                state, action, reward = episode[t]

                # G(t) = R(t+1) + R(t+2) + ... + R(T)
                G += reward

                # Initialiser dictionnaires si necessaire
                if state not in self.total_return:
                    self.total_return[state] = 0.0
                    self.N[state] = 0

                # Mettre a jour (every-visit: meme si state apparait multiple fois)
                self.total_return[state] += G
                self.N[state] += 1
                self.value_table[state] = self.total_return[state] / self.N[state]

            # Afficher progres
            if (iteration + 1) % (num_iterations // 10) == 0:
                print(f"  Iteration {iteration + 1:7d}/{num_iterations}")

        print("\n[OK] Prediction terminee!")
        return self.value_table

    def mc_prediction_first_visit(self, policy_fn, num_iterations: int = 500000) -> Dict:
        """
        Exercice 3.1: Prediction MC - First-visit.

        Calcule V(s) = moyenne des retours seulement a la premiere visite de s.
        """
        print("=" * 70)
        print("MONTE CARLO PREDICTION - FIRST-VISIT")
        print("=" * 70)
        print(f"Nombre d'iterations (episodes): {num_iterations}")
        print("-" * 70)

        # Reinitialiser structures
        self.total_return = {}
        self.N = {}
        self.value_table = {}

        for iteration in range(num_iterations):
            episode = self.generate_episode(policy_fn)

            # Tracking des etats visites (pour first-visit)
            visited_states = set()

            G = 0
            for t in range(len(episode) - 1, -1, -1):
                state, action, reward = episode[t]
                G += reward

                # First-visit: updater seulement si premiere visite
                if state not in visited_states:
                    visited_states.add(state)

                    if state not in self.total_return:
                        self.total_return[state] = 0.0
                        self.N[state] = 0

                    self.total_return[state] += G
                    self.N[state] += 1
                    self.value_table[state] = self.total_return[state] / self.N[state]

            if (iteration + 1) % (num_iterations // 10) == 0:
                print(f"  Iteration {iteration + 1:7d}/{num_iterations}")

        print("\n[OK] Prediction First-Visit terminee!")
        return self.value_table

def test_blackjack_prediction():
    """Teste la prediction MC sur Blackjack - Exercice 2.4 et 3.2"""
    print("\n" + "=" * 70)
    print("TEST: PREDICTION MONTE CARLO - BLACKJACK")
    print("=" * 70)

    env = gym.make('Blackjack-v1')

    mc = MCPrediction(env)

    # Generer un episode d'exemple
    print("\n1. EXEMPLE D'EPISODE:")
    print("-" * 70)
    episode = mc.generate_episode(mc.policy_simple)
    print(f"Longueur episode: {len(episode)} pas")
    print(f"Exemple de transitions:")
    for i, (state, action, reward) in enumerate(episode[:3]):
        action_name = "Stand" if action == 0 else "Hit"
        print(f"  Pas {i}: State={state}, Action={action_name}, Reward={reward}")

    # Prediction Every-Visit
    value_ev = mc.mc_prediction_every_visit(mc.policy_simple, num_iterations=10000)

    print(f"\n2. RESULTATS EVERY-VISIT:")
    print("-" * 70)
    print(f"Nombre d'etats visites: {len(value_ev)}")
    print(f"Exemples de valeurs:")

    # Afficher quelques etats importants
    important_states = [
        (10, 1, False),  # Weak hand
        (15, 2, False),
        (20, 2, False),
        (12, 4, True),   # Usable ace
        (21, 5, False),  # Strong hand
    ]

    for state in important_states:
        if state in value_ev:
            print(f"  V({state}) = {value_ev[state]:+.4f}")

    # Prediction First-Visit
    value_fv = mc.mc_prediction_first_visit(mc.policy_simple, num_iterations=10000)

    print(f"\n3. RÉSULTATS FIRST-VISIT:")
    print("-" * 70)
    print(f"Nombre d'etats visites: {len(value_fv)}")

    # Comparer every-visit vs first-visit
    print(f"\n4. COMPARAISON EVERY-VISIT vs FIRST-VISIT:")
    print("-" * 70)

    differences = []
    for state in value_ev:
        if state in value_fv:
            diff = abs(value_ev[state] - value_fv[state])
            differences.append(diff)

    if differences:
        print(f"Differences moyennes: {np.mean(differences):.6f}")
        print(f"Difference max: {np.max(differences):.6f}")

    env.close()
    return mc, value_ev, value_fv

def plot_value_function(mc: MCPrediction):
    """Visualise la fonction de valeur apprise."""
    # Creer une grille player_sum x dealer_showing
    player_range = range(12, 22)  # 12-21
    dealer_range = range(1, 11)   # 1-10

    # Creer des matrices pour usable_ace=True et False
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for usable_ace_idx, usable_ace in enumerate([False, True]):
        v_matrix = np.zeros((len(player_range), len(dealer_range)))

        for i, player_sum in enumerate(player_range):
            for j, dealer_showing in enumerate(dealer_range):
                state = (player_sum, dealer_showing, usable_ace)
                v_matrix[i, j] = mc.value_table.get(state, 0.0)

        im = axes[usable_ace_idx].imshow(v_matrix, cmap='RdYlGn', aspect='auto')
        axes[usable_ace_idx].set_xticks(range(len(dealer_range)))
        axes[usable_ace_idx].set_yticks(range(len(player_range)))
        axes[usable_ace_idx].set_xticklabels(dealer_range)
        axes[usable_ace_idx].set_yticklabels(player_range)
        axes[usable_ace_idx].set_xlabel('Dealer Showing')
        axes[usable_ace_idx].set_ylabel('Player Sum')
        axes[usable_ace_idx].set_title(f'V(s) - Usable Ace = {usable_ace}')

        plt.colorbar(im, ax=axes[usable_ace_idx])

    plt.tight_layout()
    plt.savefig('blackjack_value_function.png', dpi=100, bbox_inches='tight')
    print("\n[OK] Graphique sauvegarde: blackjack_value_function.png")
    plt.show()

def main():
    """Programme principal."""
    print("\n" + "=" * 70)
    print("TP3 EXERCICES 1-2: PRÉDICTION MONTE CARLO")
    print("=" * 70)

    mc, value_ev, value_fv = test_blackjack_prediction()
    plot_value_function(mc)

    print("\n[OK] Prediction MC terminee!")

if __name__ == "__main__":
    np.random.seed(42)
    main()
