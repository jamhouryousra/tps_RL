"""
TP1 Exercice 1-2: Decouverte de Gym - Frozen Lake Environment

Objectif:
- Decouvrir l'API OpenAI Gym
- Explorer la structure d'un environnement MDP
- Generer des episodes avec une politique aleatoire

Environnement: FrozenLake-v1
- Grille 4x4 avec etats S (Start), G (Goal), F (Frozen), H (Hole)
- 4 actions: Up(0), Down(1), Left(2), Right(3)
- Recompense: +1 en etat G, 0 ailleurs
"""

import gymnasium as gym
import numpy as np
from typing import Tuple, List

def explore_frozen_lake():
    """Exploration de base de l'environnement Frozen Lake."""
    print("=" * 70)
    print("EXPLORATION DU FROZEN LAKE")
    print("=" * 70)

    # Creer l'environnement
    env = gym.make('FrozenLake-v1')

    # 1.a) Afficher les espaces d'etats et d'actions
    print("\n1. ESPACE D'ÉTAT:")
    print(f"   Nombre d'etats: {env.observation_space.n}")
    print(f"   Type: {env.observation_space}")

    print("\n2. ESPACE D'ACTION:")
    print(f"   Nombre d'actions: {env.action_space.n}")
    print(f"   Actions: 0=Up, 1=Down, 2=Left, 3=Right")
    print(f"   Type: {env.action_space}")

    # 1.d) Visualiser l'environnement
    print("\n3. VISUALISATION INITIALE:")
    env.reset()
    env.render()

    return env

def explore_transition_probabilities(env: gym.Env):
    """Exploration des probabilites de transition - Exercice 1.f"""
    print("\n" + "=" * 70)
    print("PROBABILITÉS DE TRANSITION")
    print("=" * 70)

    # Afficher les transitions pour l'etat initial (0) et action right (3)
    print("\nResultat de env.P[0][3] (action right depuis etat 0):")
    print(f"Format: [(probabilite, etat_suivant, recompense, terminal)]")
    # Acceder a l'env non-wrapped pour gymnasium
    unwrapped_env = env.unwrapped
    print(unwrapped_env.P[0][3])

    # Exemple 2: Action down (1) depuis etat 3 (position F)
    print("\nResultat de env.P[3][1] (action down depuis etat 3):")
    print(unwrapped_env.P[3][1])

    # Afficher sous forme de tableau
    print("\nTableau des transitions pour state=3, action=1:")
    print("-" * 60)
    transitions = unwrapped_env.P[3][1]
    for prob, next_state, reward, done in transitions:
        status = "TERMINAL" if done else "actif"
        print(f"  Prob: {prob:.4f} -> State {next_state:2d} | Reward: {reward:+.1f} | {status}")

    return env

def generate_episode_random(env: gym.Env, max_timesteps: int = 20) -> List[Tuple]:
    """
    Genere un episode avec une politique aleatoire.

    Retourne: List[(state, action, reward)]
    """
    episode = []
    state = env.reset()[0]  # v1 retourne (state, info)

    print(f"\nGeneration d'un episode (max {max_timesteps} pas):")
    print("-" * 60)
    print(f"{'Pas':>4} {'État':>6} {'Action':>8} {'Action_nom':>12} {'Recompense':>10} {'Terminal':>8}")
    print("-" * 60)

    action_names = ['Up', 'Down', 'Left', 'Right']
    total_reward = 0

    for t in range(max_timesteps):
        # Selectionner une action aleatoire
        action = env.action_space.sample()

        # Executer l'action
        next_state, reward, done, truncated, info = env.step(action)

        # Stocker dans l'episode
        episode.append((state, action, reward))
        total_reward += reward

        # Afficher
        print(f"{t:4d} {state:6d} {action:8d} {action_names[action]:>12} {reward:10.1f} {str(done):>8}")

        if done:
            print(f"{'':4} {'TERMINAL ATTEINT':>60}")
            break

        state = next_state

    print("-" * 60)
    print(f"Longueur episode: {len(episode)} pas | Total reward: {total_reward:.1f}")
    return episode

def generate_multiple_episodes(env: gym.Env, num_episodes: int = 10,
                             max_timesteps: int = 20) -> List[List[Tuple]]:
    """
    Genere plusieurs episodes avec politique aleatoire.

    Retourne les recompenses cumulees de chaque episode.
    """
    print("\n" + "=" * 70)
    print("GÉNÉRATION DE PLUSIEURS ÉPISODES")
    print("=" * 70)

    episodes = []
    returns = []

    for episode_num in range(num_episodes):
        state = env.reset()[0]
        episode = []
        total_reward = 0

        for _ in range(max_timesteps):
            action = env.action_space.sample()
            next_state, reward, done, truncated, info = env.step(action)
            episode.append((state, action, reward))
            total_reward += reward

            if done:
                break
            state = next_state

        episodes.append(episode)
        returns.append(total_reward)

        # Afficher tous les 10 episodes
        if (episode_num) % 10 == 0 or episode_num == num_episodes - 1:
            print(f"Episode: {episode_num:3d}, Return: {total_reward:+.1f}")

    print(f"\nMoyenne des returns: {np.mean(returns):.2f}")
    print(f"Max return: {np.max(returns):.1f}, Min return: {np.min(returns):.1f}")

    return episodes, returns

def main():
    """Programme principal."""
    print("\n" + "="*70)
    print("TP1 EXERCICE 1-2: DÉCOUVERTE DE L'OUTIL GYM - FROZEN LAKE")
    print("="*70)

    # Exercice 1: Exploration de base
    env = explore_frozen_lake()

    # Exercice 1.f: Probabilites de transition
    explore_transition_probabilities(env)

    # Exercice 2.2.d-e: Generer un episode avec politique aleatoire
    generate_episode_random(env, max_timesteps=20)

    # Exercice 2.2.e: Generer plusieurs episodes
    generate_multiple_episodes(env, num_episodes=30, max_timesteps=20)

    env.close()
    print("\n[OK] TP1 Exercice 1-2 termine avec succes!")

if __name__ == "__main__":
    np.random.seed(42)  # Pour reproductibilite
    main()
