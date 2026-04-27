"""
TP2 Exercice 3: Comparaison Value Iteration vs Policy Iteration

Objectif:
- Comparer les performances des deux methodes
- Analyser le nombre d'iterations et le temps de convergence
- Verifier que les politiques obtenues sont identiques
"""

import gymnasium as gym
import numpy as np
import time
import matplotlib.pyplot as plt
from typing import Tuple, Dict
import importlib

vi_module = importlib.import_module("01_value_iteration")
pi_module = importlib.import_module("02_policy_iteration")

ValueIteration = vi_module.ValueIteration
PolicyIteration = pi_module.PolicyIteration

# Classes reimplementees directement (plutot que imports complexes)
# Les imports sont evites pour simplicite

def compare_methods():
    """Compare Value Iteration et Policy Iteration."""
    print("\n" + "=" * 70)
    print("COMPARAISON: VALUE ITERATION vs POLICY ITERATION")
    print("=" * 70)

    env = gym.make('FrozenLake-v1')

    # Resultats
    results = {
        'value_iteration': {},
        'policy_iteration': {}
    }

    # ========== VALUE ITERATION ==========
    print("\n 1  VALUE ITERATION")
    print("-" * 70)

    start_time = time.time()
    vi = ValueIteration(env, gamma=1.0, threshold=1e-20, max_iterations=1000)
    vi_value_table = vi.value_iteration()
    vi_policy = vi.extract_policy(vi_value_table)
    vi_time = time.time() - start_time

    vi_iterations = len(vi.convergence_history)
    results['value_iteration']['iterations'] = vi_iterations
    results['value_iteration']['time'] = vi_time
    results['value_iteration']['policy'] = vi_policy
    results['value_iteration']['value_table'] = vi_value_table

    print(f"\nResultats VI:")
    print(f"  Iterations: {vi_iterations}")
    print(f"  Temps: {vi_time:.4f}s")

    # ========== POLICY ITERATION ==========
    print("\n 2  POLICY ITERATION")
    print("-" * 70)

    start_time = time.time()
    pi = PolicyIteration(env, gamma=1.0, threshold=1e-20, max_iterations=100)
    pi_policy, pi_value_table = pi.policy_iteration()
    pi_time = time.time() - start_time

    pi_det_policy = pi.policy_to_deterministic(pi_policy)
    pi_iterations = len(pi.policy_eval_iterations)
    total_evals = sum(pi.policy_eval_iterations)

    results['policy_iteration']['iterations'] = pi_iterations
    results['policy_iteration']['eval_iterations'] = total_evals
    results['policy_iteration']['time'] = pi_time
    results['policy_iteration']['policy'] = pi_det_policy
    results['policy_iteration']['value_table'] = pi_value_table

    print(f"\nResultats PI:")
    print(f"  Iterations de politique: {pi_iterations}")
    print(f"  Total iterations d'evaluation: {total_evals}")
    print(f"  Temps: {pi_time:.4f}s")

    # ========== COMPARAISON ==========
    print("\n" + "=" * 70)
    print("ANALYSE COMPARATIVE")
    print("=" * 70)

    # 1. Politiques identiques?
    print("\n1. Politiques optimales identiques?")
    policies_same = np.allclose(vi_policy, pi_det_policy)
    print(f"   {'[OK] OUI' if policies_same else '✗ NON'}")
    if not policies_same:
        diffs = np.sum(vi_policy != pi_det_policy)
        print(f"   Nombre de differences: {diffs}/{len(vi_policy)}")

    # 2. Fonctions de valeur identiques?
    print("\n2. Fonctions de valeur identiques?")
    values_same = np.allclose(vi_value_table, pi_value_table, atol=1e-10)
    print(f"   {'[OK] OUI' if values_same else '✗ NON'}")
    if not values_same:
        max_diff = np.max(np.abs(vi_value_table - pi_value_table))
        print(f"   Difference max: {max_diff:.2e}")

    # 3. Comparaison iterations
    print("\n3. Nombre d'iterations:")
    print(f"   Value Iteration:    {vi_iterations:4d} iterations")
    print(f"   Policy Iteration:   {pi_iterations:4d} iterations (+ {total_evals} evals)")
    if vi_iterations < pi_iterations:
        print(f"   -> VI plus rapide: {pi_iterations/vi_iterations:.1f}x")
    else:
        print(f"   -> PI plus rapide: {vi_iterations/pi_iterations:.1f}x")

    # 4. Comparaison temps
    print("\n4. Temps d'execution:")
    print(f"   Value Iteration:    {vi_time*1000:.2f} ms")
    print(f"   Policy Iteration:   {pi_time*1000:.2f} ms")
    if vi_time < pi_time:
        print(f"   -> VI plus rapide: {pi_time/vi_time:.1f}x")
    else:
        print(f"   -> PI plus rapide: {vi_time/pi_time:.1f}x")

    # 5. Politiques sur la grille
    print("\n5. Politiques obtenues:")
    print(f"\n   Value Iteration:")
    print(vi.policy_to_grid(vi_policy).rstrip('\n').replace('\n', '\n   '))
    print(f"\n   Policy Iteration:")
    print(pi.policy_to_grid(pi_policy).rstrip('\n').replace('\n', '\n   '))

    env.close()
    return results

def plot_comparison(results: Dict):
    """Affiche les graphiques de comparaison."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Nombre d'iterations
    methods = ['Value Iteration', 'Policy Iteration']
    iterations = [
        results['value_iteration']['iterations'],
        results['policy_iteration']['iterations']
    ]

    axes[0].bar(methods, iterations, color=['#3498db', '#e74c3c'], alpha=0.7)
    axes[0].set_ylabel('Nombre d\'iterations')
    axes[0].set_title('Comparaison: Iterations')
    axes[0].grid(True, alpha=0.3, axis='y')

    for i, v in enumerate(iterations):
        axes[0].text(i, v + 5, str(v), ha='center', va='bottom', fontweight='bold')

    # Plot 2: Temps d'execution
    times = [
        results['value_iteration']['time'] * 1000,
        results['policy_iteration']['time'] * 1000
    ]

    axes[1].bar(methods, times, color=['#3498db', '#e74c3c'], alpha=0.7)
    axes[1].set_ylabel('Temps (ms)')
    axes[1].set_title('Comparaison: Temps d\'execution')
    axes[1].grid(True, alpha=0.3, axis='y')

    for i, v in enumerate(times):
        axes[1].text(i, v + 0.1, f'{v:.2f}ms', ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    plt.savefig('vi_vs_pi_comparison.png', dpi=100, bbox_inches='tight')
    print("\n[OK] Graphique sauvegarde: vi_vs_pi_comparison.png")
    plt.show()

def main():
    """Programme principal."""
    print("\n" + "=" * 70)
    print("TP2 EXERCICE 3: COMPARAISON DES MÉTHODES")
    print("=" * 70)

    results = compare_methods()
    plot_comparison(results)

    print("\n[OK] Comparaison complete!")

if __name__ == "__main__":
    np.random.seed(42)
    main()
