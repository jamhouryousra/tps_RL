"""
TP1 Exercice 4: Jeux Atari avec Gym

Objectif:
- Explorer les environnements Atari
- Comprendre les etats en tant qu'images
- Enregistrer des videos avec le wrapper Monitor

Note: Les environnements Atari sont optionnels et requierent gymnasium[atari]
"""

import gymnasium as gym
import numpy as np
from typing import List, Tuple

# Enregistrer les environnements Atari (ALE = Arcade Learning Environment)
try:
    import ale_py
    gym.register_envs(ale_py)
except ImportError:
    pass

def explore_atari_environment(game: str = 'Tennis'):
    """
    Explore un environnement Atari.

    Args:
        game: Nom du jeu Atari (Tennis, Pong, SpaceInvaders, etc.)
    """
    print("=" * 70)
    print(f"EXPLORATION DE L'ENVIRONNEMENT ATARI: {game}")
    print("=" * 70)

    # Dans gymnasium recent, les jeux Atari sont sous le namespace ALE/
    env_id = f'ALE/{game}-v5'
    try:
        env = gym.make(env_id)
        print(f"\n[OK] Environnement {env_id} cree avec succes")
    except Exception as e:
        print(f"\n[ERREUR] Environnement {env_id} non disponible")
        print(f"   Detail: {type(e).__name__}")
        print("   Installer avec: pip install gymnasium[atari] ale-py")
        print("   Pour les ROMs: pip install autorom[accept-rom-license]")
        return None

    print("\n1. ESPACE D'ÉTAT (Images):")
    print(f"   Type: {env.observation_space}")
    print(f"   Shape: {env.observation_space.shape}")
    print(f"   Valeurs: [0, {env.observation_space.high[0][0][0]}] (pixels)")
    print(f"   L'etat est l'ecran du jeu en pixels RGB")

    print("\n2. ESPACE D'ACTION:")
    print(f"   Nombre d'actions: {env.action_space.n}")
    print(f"   Actions: Dependent du jeu")

    return env

def generate_atari_episode(env, max_timesteps: int = 50) -> Tuple[List, float]:
    """Genere un episode Atari avec politique aleatoire."""
    state, _ = env.reset()
    episode = []
    total_reward = 0

    print(f"\nGeneration d'un episode {max_timesteps} pas:")
    print("-" * 70)
    print(f"{'Pas':>4} {'Action':>8} {'Reward':>10} {'Episode Termine':>20}")
    print("-" * 70)

    for t in range(max_timesteps):
        action = env.action_space.sample()
        next_state, reward, done, truncated, info = env.step(action)

        episode.append((state.shape, action, reward))
        total_reward += reward

        if t % 10 == 0 or done:
            print(f"{t:4d} {action:8d} {reward:10.1f} {str(done):>20}")

        if done:
            print(f"{'':50} EPISODE TERMINE")
            break

        state = next_state

    print("-" * 70)
    print(f"Total Reward: {total_reward:.1f} | Longueur: {len(episode)} pas")

    return episode, total_reward

def atari_random_agent(env, num_episodes: int = 10,
                      max_timesteps: int = 50) -> List[float]:
    """Cree un agent Atari avec politique aleatoire."""
    print("\n" + "=" * 70)
    print(f"AGENT ALÉATOIRE ATARI - {num_episodes} ÉPISODES")
    print("=" * 70)

    returns = []

    print(f"{'Episode':>10} {'Return':>10}")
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
        print(f"{episode_num:10d} {total_reward:10.1f}")

    print("-" * 70)
    print(f"Moyenne: {np.mean(returns):.2f} | Max: {np.max(returns):.1f}")

    return returns

def record_atari_gameplay(game: str = 'Tennis', num_episodes: int = 5):
    """
    Enregistre une video d'un agent jouant au jeu Atari.

    Exercice 4.1.c: Enregistrement avec Monitor wrapper
    """
    print("\n" + "=" * 70)
    print(f"ENREGISTREMENT DU GAMEPLAY: {game}")
    print("=" * 70)

    try:
        env = gym.make(f'{game}-v1')

        # Wrapper Monitor pour enregistrement video
        # Note: Necessite ffmpeg installe
        recording_dir = f'./recordings/{game}'
        env = gym.wrappers.RecordVideo(env, recording_dir, episode_trigger=lambda x: True)

        print(f"[OK] Enregistrement dans: {recording_dir}")

    except Exception as e:
        print(f"[WARN] Erreur lors de l'enregistrement: {e}")
        print("   FFmpeg peut etre requis: pip install imageio[ffmpeg]")
        return

    for episode_num in range(num_episodes):
        state, _ = env.reset()
        total_reward = 0

        for _ in range(500):
            action = env.action_space.sample()
            next_state, reward, done, truncated, info = env.step(action)
            total_reward += reward

            if done:
                break
            state = next_state

        print(f"Episode {episode_num}: Return = {total_reward:.1f}")

    env.close()
    print(f"[OK] {num_episodes} episodes enregistres!")

def list_available_atari_games():
    """Affiche les jeux Atari disponibles."""
    print("\n" + "=" * 70)
    print("JEUX ATARI DISPONIBLES (Exemples)")
    print("=" * 70)

    games = [
        "Pong", "Tennis", "SpaceInvaders", "Asteroids",
        "Centipede", "MsPacman", "Breakout", "Pacman",
        "VideoPoker", "WizardOfWor", "YarsRevenge"
    ]

    print("\nChaque jeu a differentes variantes (namespace ALE/) :")
    print("  - ALE/{Game}-v5           : Etat = pixels RGB (standard)")
    print("  - ALE/{Game}-ram-v5       : Etat = RAM Atari (128 bytes)")
    print("  - ALE/{Game}NoFrameskip-v5: Tous les frames visibles")

    print("\nExemples de jeux disponibles:")
    for i, game in enumerate(games, 1):
        print(f"  {i:2d}. {game:20s} (ALE/{game}-v5)")

def main():
    """Programme principal."""
    print("\n" + "="*70)
    print("TP1 EXERCICE 4: JEUX ATARI")
    print("="*70)

    # Afficher les jeux disponibles
    list_available_atari_games()

    # Essayer Tennis (jeu simple)
    game = "Tennis"
    env = explore_atari_environment(game)

    if env is not None:
        # Generer un episode
        generate_atari_episode(env, max_timesteps=100)

        # Agent aleatoire
        atari_random_agent(env, num_episodes=5, max_timesteps=100)

        # Optionnel: enregistrer (requiert ffmpeg)
        # record_atari_gameplay(game, num_episodes=1)

        env.close()
        print("\n[OK] TP1 Exercice 4 (Atari) termine!")
    else:
        print("\n[WARN] Exercice Atari non disponible")
        print("   Installer avec: pip install gymnasium[atari] ale-py")
        print("   Et accepter les ROMs: pip install autorom[accept-rom-license]")

if __name__ == "__main__":
    np.random.seed(42)
    main()
