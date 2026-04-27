"""
TP1 Exercice 3: Équilibrage du Cart-Pole

Objectif:
- Explorer un environnement avec etat continu
- Implementer un agent avec politique aleatoire
- Analyser les performances

Environnement: CartPole-v1
- État: [position_chariot, vitesse_chariot, angle_perche, vitesse_angulaire]
- Actions: 0 (Push left), 1 (Push right)
- Recompense: +1 pour chaque pas ou la perche est droite
"""

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple

def explore_cartpole_environment():
    """Exploration du CartPole - État et action continus."""
    print("=" * 70)
    print("EXPLORATION DE L'ENVIRONNEMENT CARTPOLE")
    print("=" * 70)

    env = gym.make('CartPole-v1')

    print("\n1. ESPACE D'ÉTAT (Continu):")
    print(f"   Type: {env.observation_space}")
    print(f"   Forme: Box(4,)")
    print(f"   Min: {env.observation_space.low}")
    print(f"   Max: {env.observation_space.high}")

    # État initial
    state, info = env.reset()
    print(f"\n   État initial (aleatoire):")
    print(f"   - Position chariot:    {state[0]:+.4f} ([-2.4, 2.4])")
    print(f"   - Vitesse chariot:     {state[1]:+.4f}")
    print(f"   - Angle perche:        {state[2]:+.4f} ([-0.418, 0.418] rad)")
    print(f"   - Vitesse angulaire:   {state[3]:+.4f}")

    print("\n2. ESPACE D'ACTION (Discret):")
    print(f"   Type: {env.action_space}")
    print(f"   Actions: 0 (Push left), 1 (Push right)")

    return env

def generate_episode_random_cartpole(env: gym.Env,
                                   max_timesteps: int = 50) -> Tuple[List, float]:
    """
    Genere un episode du CartPole avec politique aleatoire.

    Retourne: (episode, total_reward)
    """
    episode = []
    state, _ = env.reset()
    total_reward = 0

    print(f"\nGeneration d'un episode CartPole (max {max_timesteps} pas):")
    print("-" * 70)
    print(f"{'Pas':>4} {'Position':>12} {'Angle':>12} {'Action':>8} {'Reward':>8}")
    print("-" * 70)

    for t in range(max_timesteps):
        action = env.action_space.sample()
        next_state, reward, done, truncated, info = env.step(action)

        episode.append((state, action, reward))
        total_reward += reward

        if t % 5 == 0 or t == max_timesteps - 1 or done:
            action_name = "Left " if action == 0 else "Right"
            print(f"{t:4d} {state[0]:+12.3f} {state[2]:+12.3f} {action_name:>8} {reward:8.1f}")

        if done:
            print(f"{'':50} EPISODE TERMINÉ")
            break

        state = next_state

    print("-" * 70)
    print(f"Total Reward: {total_reward:.1f} | Longueur: {len(episode)} pas\n")

    return episode, total_reward

def cartpole_random_agent(env: gym.Env,
                         num_episodes: int = 100,
                         max_timesteps: int = 50) -> List[float]:
    """
    Cree un agent jouant au CartPole avec politique aleatoire.

    Exercice 3.2: Generer 100 episodes et afficher le return tous les 10.
    """
    print("=" * 70)
    print(f"AGENT ALÉATOIRE - {num_episodes} ÉPISODES DE {max_timesteps} PAS")
    print("=" * 70)

    returns = []

    print(f"{'Episode':>10} {'Return':>10} {'Status':>20}")
    print("-" * 70)

    for episode_num in range(num_episodes):
        state, _ = env.reset()
        total_reward = 0

        for _ in range(max_timesteps):
            action = env.action_space.sample()
            next_state, reward, done, truncated, info = env.step(action)
            total_reward += reward

            if done:
                break
            state = next_state

        returns.append(total_reward)

        # Afficher tous les 10 episodes
        if (episode_num) % 10 == 0 or episode_num == num_episodes - 1:
            status = "[OK]" if total_reward > 200 else "[low]"
            print(f"{episode_num:10d} {total_reward:10.1f} {status:>20}")

    print("-" * 70)
    print(f"\nStatistiques:")
    print(f"  Moyenne:     {np.mean(returns):.2f}")
    print(f"  Écart-type:  {np.std(returns):.2f}")
    print(f"  Min:         {np.min(returns):.1f}")
    print(f"  Max:         {np.max(returns):.1f}")

    return returns

def plot_training_progress(returns: List[float], window: int = 10):
    """Affiche l'evolution des returns."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))

    # Plot 1: Returns bruts
    ax1.plot(returns, alpha=0.6, linewidth=0.8)
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Return (Episode Length)')
    ax1.set_title('CartPole: Return par Épisode (Politique Aleatoire)')
    ax1.grid(True, alpha=0.3)

    # Plot 2: Moyennes mobiles
    moving_avg = np.convolve(returns, np.ones(window)/window, mode='valid')
    ax2.plot(moving_avg, linewidth=2, color='orange')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Moyenne Mobile (window=10)')
    ax2.set_title('CartPole: Tendance (Politique Aleatoire)')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('cartpole_random_policy.png', dpi=100, bbox_inches='tight')
    print("[OK] Graphique sauvegarde: cartpole_random_policy.png")
    plt.show()

def main():
    """Programme principal."""
    print("\n" + "="*70)
    print("TP1 EXERCICE 3: ÉQUILIBRAGE DU CART-POLE")
    print("="*70)

    # Exploration de l'environnement
    env = explore_cartpole_environment()

    # Generer un episode simple
    generate_episode_random_cartpole(env, max_timesteps=50)

    # Creer un agent aleatoire et generer 100 episodes
    returns = cartpole_random_agent(env, num_episodes=100, max_timesteps=500)

    # Visualiser les resultats
    plot_training_progress(returns, window=10)

    env.close()
    print("\n[OK] TP1 Exercice 3 (CartPole) termine!")

if __name__ == "__main__":
    np.random.seed(42)
    main()
