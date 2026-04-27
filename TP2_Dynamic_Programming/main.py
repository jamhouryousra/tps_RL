"""
Launcher TP2 - Programmation Dynamique.
Lance les 3 exercices dans l'ordre :
  01_value_iteration.py    -> Exercice 1 (Value Iteration)
  02_policy_iteration.py   -> Exercice 2 (Policy Iteration)
  03_comparison.py         -> Exercice 3 (Comparaison VI vs PI)

Usage:
    python TP2_Dynamic_Programming/main.py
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
    print("#" + "  TP2 - PROGRAMMATION DYNAMIQUE  ".center(68) + "#")
    print("#" + "  Equation de Bellman - M1 Informatique  ".center(68) + "#")
    print("#" + " " * 68 + "#")
    print("#" * 70)

    exercises = [
        ("01_value_iteration.py",   "EXERCICE 1 : Value Iteration (V*(s) = max_a Q(s,a))"),
        ("02_policy_iteration.py",  "EXERCICE 2 : Policy Iteration (Eval + Improvement)"),
        ("03_comparison.py",        "EXERCICE 3 : Comparaison VI vs PI"),
    ]

    for script, label in exercises:
        run_script(script, label)

    print("\n" + "#" * 70)
    print("#" + "  TP2 COMPLET - TOUS LES EXERCICES TERMINES  ".center(68) + "#")
    print("#" * 70 + "\n")


if __name__ == "__main__":
    main()
