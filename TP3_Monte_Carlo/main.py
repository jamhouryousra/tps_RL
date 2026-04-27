"""
Launcher TP3 - Methodes de Monte Carlo.
Lance les 2 scripts dans l'ordre :
  01_mc_prediction.py    -> Exercices 1-3 (MC Prediction Every-visit/First-visit)
  02_mc_control.py       -> Exercice 4 (MC Control + epsilon-greedy)

Usage:
    python TP3_Monte_Carlo/main.py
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
    print("#" + "  TP3 - METHODES DE MONTE CARLO  ".center(68) + "#")
    print("#" + "  Apprentissage sans modele - M1 Informatique  ".center(68) + "#")
    print("#" + " " * 68 + "#")
    print("#" * 70)

    exercises = [
        ("01_mc_prediction.py",  "EXERCICES 1-3 : MC Prediction (Every-visit + First-visit)"),
        ("02_mc_control.py",     "EXERCICE 4    : MC Control + epsilon-greedy"),
    ]

    for script, label in exercises:
        run_script(script, label)

    print("\n" + "#" * 70)
    print("#" + "  TP3 COMPLET - TOUS LES EXERCICES TERMINES  ".center(68) + "#")
    print("#" * 70 + "\n")


if __name__ == "__main__":
    main()
