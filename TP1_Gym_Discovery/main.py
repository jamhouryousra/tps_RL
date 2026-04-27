"""
Launcher TP1 - Decouverte de l'outil Gym.
Lance les 3 exercices dans l'ordre :
  01_frozen_lake.py    -> Exercices 1-2 (Frozen Lake)
  02_cartpole.py       -> Exercice 3 (CartPole)
  03_atari_games.py    -> Exercice 4 (Atari)

Usage:
    python TP1_Gym_Discovery/main.py
"""

import subprocess
import sys
import os


def run_script(script_name: str, exo_label: str):
    """Lance un script Python et affiche un header clair."""
    print("\n" + "=" * 70)
    print(f">>> {exo_label}")
    print(f">>> Fichier: {script_name}")
    print("=" * 70)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    script_path = os.path.join(script_dir, script_name)

    result = subprocess.run(
        [sys.executable, script_path],
        cwd=script_dir
    )

    if result.returncode == 0:
        print(f"\n[OK] {exo_label} termine avec succes\n")
    else:
        print(f"\n[WARN] {exo_label} termine avec code {result.returncode}\n")

    return result.returncode


def main():
    print("\n" + "#" * 70)
    print("#" + " " * 68 + "#")
    print("#" + "  TP1 - DECOUVERTE DE L'OUTIL GYM  ".center(68) + "#")
    print("#" + "  Apprentissage par Renforcement - M1 Informatique  ".center(68) + "#")
    print("#" + " " * 68 + "#")
    print("#" * 70)

    exercises = [
        ("01_frozen_lake.py",  "EXERCICES 1-2 : Frozen Lake (MDP discret stochastique)"),
        ("02_cartpole.py",     "EXERCICE 3   : CartPole (etat continu)"),
        ("03_atari_games.py",  "EXERCICE 4   : Jeux Atari (images RGB)"),
    ]

    for script, label in exercises:
        run_script(script, label)

    print("\n" + "#" * 70)
    print("#" + "  TP1 COMPLET - TOUS LES EXERCICES TERMINES  ".center(68) + "#")
    print("#" * 70 + "\n")


if __name__ == "__main__":
    main()
