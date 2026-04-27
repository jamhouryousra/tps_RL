"""
Launcher GLOBAL pour les 3 TPs d'Apprentissage par Renforcement.
Lance dans l'ordre TP1, TP2, TP3.

Usage:
    python run_all_tps.py
"""

import subprocess
import sys
import os


def run_tp(tp_folder: str, tp_label: str):
    """Lance le main.py d'un TP."""
    print("\n" + "*" * 70)
    print(f"*** {tp_label} ***".center(70))
    print("*" * 70 + "\n")

    main_path = os.path.join(os.path.dirname(__file__), tp_folder, "main.py")
    result = subprocess.run([sys.executable, main_path])
    return result.returncode


def main():
    print("\n" + "=" * 70)
    print(" PROJET COMPLET - APPRENTISSAGE PAR RENFORCEMENT ".center(70, "="))
    print(" Master 1 Informatique - Universite de Corse ".center(70, "="))
    print(" Pr. Santucci JEAN-FRANCOIS - 2025-2026 ".center(70, "="))
    print("=" * 70)

    tps = [
        ("TP1_Gym_Discovery",        "TP1 - Decouverte de l'outil Gym"),
        ("TP2_Dynamic_Programming",  "TP2 - Programmation Dynamique"),
        ("TP3_Monte_Carlo",          "TP3 - Methodes de Monte Carlo"),
    ]

    for folder, label in tps:
        run_tp(folder, label)

    print("\n" + "=" * 70)
    print(" PROJET COMPLET TERMINE ".center(70, "="))
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
