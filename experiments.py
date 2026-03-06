"""
=============================================================================
experiments.py — Simulation Monte-Carlo et comparaison des algorithmes
=============================================================================
Script d'experimentation qui execute les 3 experiences du projet et
genere les figures de comparaison.

Experiences :
    E1 : Comparaison UCS / Greedy / A* (noeuds explores, cout, temps)
    E2 : Impact de epsilon sur P(GOAL) via Monte-Carlo
    E3 : Validation Monte-Carlo vs Markov theorique + graphiques

Livrables generes :
    - resultats.png : 3 graphiques d'analyse
    - grille.png    : visualisation du chemin A* sur la grille

Auteur  : ABOUBAKER ID HAMIDE
Filiere : SDIA
Module  : Intelligence Artificielle — Bases
Encadrant : Prof. Mohamed MESTARI
=============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import time

from astar import START, GOAL, GRID, ROWS, COLS, search, is_valid
from markov import (
    construire_matrice_P,
    calculer_distribution,
    analyser_absorption,
    EPSILON,
)

# Graine aleatoire pour la reproductibilite des simulations
np.random.seed(42)


# =============================================================================
# SIMULATION MONTE-CARLO
# =============================================================================


def extraire_politique_depuis_chemin(chemin):
    """
    Reconstruit la politique (cellule -> direction) depuis le chemin A*.

    Args:
        chemin (list): Chemin retourne par A*

    Returns:
        dict: {cellule (tuple): direction (dr, dc)}
    """
    politique = {}
    for i in range(len(chemin) - 1):
        dr = chemin[i + 1][0] - chemin[i][0]
        dc = chemin[i + 1][1] - chemin[i][1]
        politique[chemin[i]] = (dr, dc)
    return politique


def get_deviations(direction):
    """
    Retourne les deux directions perpendiculaires a une direction donnee.

    Args:
        direction (tuple): Direction principale (dr, dc)

    Returns:
        tuple: (deviation1, deviation2)
    """
    dr, dc = direction
    return (-dc, dr), (dc, -dr)


def simuler_trajectoire(politique, epsilon, max_etapes=100):
    """
    Simule une trajectoire d'un agent suivant une politique avec incertitude.

    A chaque etape :
      - Avec probabilite (1 - epsilon) : l'agent suit l'action de la politique
      - Avec probabilite epsilon/2     : l'agent devie lateralement (gauche)
      - Avec probabilite epsilon/2     : l'agent devie lateralement (droite)

    Si le mouvement est bloque (obstacle ou bord), l'agent reste sur place.

    Args:
        politique  (dict) : {cellule: direction}
        epsilon    (float): Taux d'incertitude
        max_etapes (int)  : Nombre maximum d'etapes avant echec

    Returns:
        tuple: (resultat, nb_etapes)
               resultat  : 'GOAL' ou 'BLOQUE'
               nb_etapes : nombre d'etapes effectuees
    """
    etat = START

    for etape in range(1, max_etapes + 1):

        # Condition d'arret : objectif atteint
        if etat == GOAL:
            return "GOAL", etape - 1

        # Etat hors politique (ne devrait pas arriver)
        if etat not in politique:
            return "BLOQUE", etape

        direction = politique[etat]
        dev1, dev2 = get_deviations(direction)

        # Tirage aleatoire : action voulue ou deviation ?
        tirage = np.random.random()
        if tirage < 1 - epsilon:
            action = direction  # Action voulue
        elif tirage < 1 - epsilon / 2:
            action = dev1  # Deviation gauche
        else:
            action = dev2  # Deviation droite

        # Calculer la nouvelle position tentee
        nouveau = (etat[0] + action[0], etat[1] + action[1])

        # Appliquer le mouvement si la destination est valide
        if is_valid(nouveau[0], nouveau[1]) or nouveau == GOAL:
            etat = nouveau
        # Sinon : l'agent reste sur place (obstacle ou bord)

    return "BLOQUE", max_etapes


def monte_carlo(politique, epsilon, N=1000, max_etapes=100):
    """
    Lance N simulations Monte-Carlo et collecte les statistiques.

    Args:
        politique  (dict) : {cellule: direction}
        epsilon    (float): Taux d'incertitude
        N          (int)  : Nombre de simulations (defaut: 1000)
        max_etapes (int)  : Limite d'etapes par simulation

    Returns:
        tuple: (prob_goal, temps_moyen, temps_arrivee)
               prob_goal    : proportion de simulations atteignant GOAL
               temps_moyen  : moyenne des etapes pour atteindre GOAL
               temps_arrivee: liste des etapes de chaque succes
    """
    resultats = []
    temps_arrivee = []

    for _ in range(N):
        resultat, etapes = simuler_trajectoire(politique, epsilon, max_etapes)
        resultats.append(resultat)
        if resultat == "GOAL":
            temps_arrivee.append(etapes)

    prob_goal = resultats.count("GOAL") / N
    temps_moyen = np.mean(temps_arrivee) if temps_arrivee else None

    return prob_goal, temps_moyen, temps_arrivee


# =============================================================================
# EXPERIENCE 1 : Comparaison UCS / Greedy / A*
# =============================================================================


def experience_1():
    """
    Compare les trois algorithmes de recherche sur la meme grille.
    Mesure : cout du chemin, noeuds explores, temps d'execution.
    """
    print("=" * 55)
    print("   EXPERIENCE 1 : Comparaison UCS / Greedy / A*")
    print("=" * 55)
    print(f"\n{'Algo':<10} {'Cout':<8} {'Noeuds':<16} {'Temps (ms)'}")
    print("-" * 45)

    for mode in ["ucs", "greedy", "astar"]:
        debut = time.perf_counter()
        chemin, explores, cout = search(START, GOAL, mode=mode)
        fin = time.perf_counter()
        duree = (fin - debut) * 1000  # en millisecondes

        print(f"{mode.upper():<10} {cout:<8} {explores:<16} {duree:.3f}")

    print()


# =============================================================================
# EXPERIENCE 2 : Impact de epsilon sur P(GOAL)
# =============================================================================


def experience_2(chemin, politique):
    """
    Etudie comment le taux d'incertitude epsilon affecte la performance.
    Compare P(GOAL) et le temps moyen pour epsilon in {0.0, 0.1, 0.2, 0.3}.

    Args:
        chemin   (list): Chemin A*
        politique (dict): Politique extraite du chemin
    """
    print("=" * 55)
    print("   EXPERIENCE 2 : Impact de epsilon sur P(GOAL)")
    print("=" * 55)
    print(f"\n{'epsilon':<10} {'P(GOAL) MC':<16} {'Temps moyen':<16} {'Degradation'}")
    print("-" * 55)

    prob_reference = None
    for eps in [0.0, 0.1, 0.2, 0.3]:
        prob, tmoy, _ = monte_carlo(politique, eps, N=1000)

        if prob_reference is None:
            prob_reference = prob
            degradation = "---"
        else:
            degradation = f"{((prob - prob_reference) / prob_reference * 100):.1f}%"

        tmoy_str = f"{tmoy:.2f}" if tmoy else "N/A"
        print(f"{eps:<10} {prob:<16.4f} {tmoy_str:<16} {degradation}")

    print()


# =============================================================================
# EXPERIENCE 3 : Monte-Carlo vs Markov theorique
# =============================================================================


def experience_3(chemin, politique, P, goal_idx):
    """
    Valide le modele Markov theorique par simulation Monte-Carlo.
    Compare P(GOAL) theorique (matrice P^n) vs empirique (simulation).

    Args:
        chemin    (list)    : Chemin A*
        politique (dict)    : Politique extraite
        P         (np.array): Matrice de transition
        goal_idx  (int)     : Indice de l'etat GOAL
    """
    print("=" * 55)
    print("   EXPERIENCE 3 : Monte-Carlo vs Markov theorique")
    print("=" * 55)

    prob_mc, temps_moy, _ = monte_carlo(politique, EPSILON, N=1000)
    probs_markov = analyser_absorption(P, {}, goal_idx, max_etapes=50)

    print(f"\n[Monte-Carlo — 1000 simulations, epsilon={EPSILON}]")
    print(f"  P(GOAL) estimee        : {prob_mc:.4f}")
    print(f"  Temps moyen d'arrivee  : {temps_moy:.2f} etapes")

    print(f"\n[Markov theorique — pi(n) = pi(0) * P^n]")
    for n in [8, 10, 15, 20, 30, 50]:
        print(f"  P(GOAL) a l'etape {n:2d}   : {probs_markov[n]:.4f}")

    print()


# =============================================================================
# GRAPHIQUES
# =============================================================================


def generer_graphiques(chemin, politique, P, goal_idx):
    """
    Genere les 3 graphiques d'analyse et les sauvegarde dans resultats.png.

        Graphique 1 : Evolution de P(GOAL) theorique (Markov)
        Graphique 2 : Impact de epsilon sur P(GOAL) (Monte-Carlo)
        Graphique 3 : Distribution du temps d'arrivee (epsilon=0.2)

    Args:
        chemin    (list)    : Chemin A*
        politique (dict)    : Politique extraite
        P         (np.array): Matrice de transition
        goal_idx  (int)     : Indice de l'etat GOAL
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Analyse A* + Chaines de Markov", fontsize=14, fontweight="bold")

    # --- Graphique 1 : Convergence theorique vers GOAL ---
    probs = analyser_absorption(P, {}, goal_idx, max_etapes=50)
    axes[0].plot(range(51), probs, color="steelblue", linewidth=2)
    axes[0].axvline(x=8, color="red", linestyle="--", label="Longueur chemin A* (8)")
    axes[0].axhline(y=0.5, color="gray", linestyle=":", label="Seuil 50%")
    axes[0].set_xlabel("Etapes")
    axes[0].set_ylabel("P(GOAL)")
    axes[0].set_title("Convergence vers GOAL (Markov)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # --- Graphique 2 : Impact de epsilon ---
    epsilons = [0.0, 0.1, 0.2, 0.3]
    probs_mc = []
    for eps in epsilons:
        prob, _, _ = monte_carlo(politique, eps, N=1000)
        probs_mc.append(prob)

    couleurs = ["green", "steelblue", "orange", "red"]
    axes[1].bar([str(e) for e in epsilons], probs_mc, color=couleurs)
    axes[1].set_xlabel("Epsilon")
    axes[1].set_ylabel("P(GOAL) estimee")
    axes[1].set_title("Impact de epsilon sur P(GOAL) (Monte-Carlo)")
    axes[1].set_ylim(0, 1.15)
    for i, v in enumerate(probs_mc):
        axes[1].text(i, v + 0.02, f"{v:.2f}", ha="center", fontweight="bold")
    axes[1].grid(True, alpha=0.3, axis="y")

    # --- Graphique 3 : Distribution du temps d'arrivee ---
    _, _, temps_liste = monte_carlo(politique, 0.2, N=1000)
    axes[2].hist(temps_liste, bins=20, color="steelblue", edgecolor="white")
    axes[2].axvline(x=8, color="red", linestyle="--", label="Chemin A* (8 etapes)")
    axes[2].axvline(
        x=np.mean(temps_liste),
        color="orange",
        linestyle="--",
        label=f"Moyenne ({np.mean(temps_liste):.1f})",
    )
    axes[2].set_xlabel("Etapes pour atteindre GOAL")
    axes[2].set_ylabel("Nombre de simulations")
    axes[2].set_title("Distribution du temps d'arrivee (epsilon=0.2)")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("resultats.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Graphiques sauvegardes dans resultats.png")


def visualiser_grille(chemin):
    """
    Affiche la grille 2D avec le chemin A*, les obstacles et les fleches.

    Legende :
        Vert  = START
        Rouge = GOAL
        Bleu clair = cellules du chemin
        Noir  = obstacles
        Blanc = cellules libres non utilisees

    Args:
        chemin (list): Chemin A* a visualiser
    """
    fig, ax = plt.subplots(figsize=(6, 6))

    # Dessiner chaque cellule de la grille
    for r in range(ROWS):
        for c in range(COLS):
            couleur = "black" if GRID[r][c] == 1 else "white"
            ax.add_patch(
                plt.Rectangle((c, ROWS - 1 - r), 1, 1, color=couleur, ec="gray", lw=0.5)
            )

    # Surligner les cellules du chemin en bleu clair
    for r, c in chemin:
        if (r, c) != START and (r, c) != GOAL:
            ax.add_patch(
                plt.Rectangle(
                    (c, ROWS - 1 - r), 1, 1, color="lightblue", ec="gray", lw=0.5
                )
            )

    # Dessiner les fleches de direction sur le chemin
    for i in range(len(chemin) - 1):
        r1, c1 = chemin[i]
        r2, c2 = chemin[i + 1]
        x, y = c1 + 0.5, ROWS - 1 - r1 + 0.5
        dx, dy = (c2 - c1) * 0.4, -(r2 - r1) * 0.4
        ax.annotate(
            "",
            xy=(x + dx, y + dy),
            xytext=(x, y),
            arrowprops=dict(arrowstyle="->", color="steelblue", lw=1.5),
        )

    # Marquer START en vert
    sr, sc = START
    ax.add_patch(plt.Rectangle((sc, ROWS - 1 - sr), 1, 1, color="green", ec="gray"))
    ax.text(
        sc + 0.5,
        ROWS - 1 - sr + 0.5,
        "S",
        ha="center",
        va="center",
        color="white",
        fontweight="bold",
        fontsize=12,
    )

    # Marquer GOAL en rouge
    gr, gc = GOAL
    ax.add_patch(plt.Rectangle((gc, ROWS - 1 - gr), 1, 1, color="red", ec="gray"))
    ax.text(
        gc + 0.5,
        ROWS - 1 - gr + 0.5,
        "G",
        ha="center",
        va="center",
        color="white",
        fontweight="bold",
        fontsize=12,
    )

    # Numerotation des etapes sur le chemin
    for step, (r, c) in enumerate(chemin):
        if (r, c) != START and (r, c) != GOAL:
            ax.text(
                c + 0.5,
                ROWS - 1 - r + 0.15,
                str(step),
                ha="center",
                va="bottom",
                fontsize=7,
                color="navy",
            )

    ax.set_xlim(0, COLS)
    ax.set_ylim(0, ROWS)
    ax.set_xticks(range(COLS + 1))
    ax.set_yticks(range(ROWS + 1))
    ax.set_title("Grille 5x5 — Chemin A* (S -> G)", fontweight="bold")
    ax.grid(True, lw=0.5, color="gray")
    ax.set_aspect("equal")

    plt.tight_layout()
    plt.savefig("grille.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Grille sauvegardee dans grille.png")


# =============================================================================
# POINT D'ENTREE PRINCIPAL
# =============================================================================

if __name__ == "__main__":

    # --- Preparation ---
    chemin, _, cout = search(START, GOAL, mode="astar")
    politique = extraire_politique_depuis_chemin(chemin)
    P, index, goal_idx = construire_matrice_P(chemin)

    print(f"\nChemin A* : {chemin}")
    print(f"Cout      : {cout} etapes\n")

    # --- Lancement des 3 experiences ---
    experience_1()
    experience_2(chemin, politique)
    experience_3(chemin, politique, P, goal_idx)

    # --- Generation des figures ---
    generer_graphiques(chemin, politique, P, goal_idx)
    visualiser_grille(chemin)
