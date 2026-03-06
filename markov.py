"""
=============================================================================
markov.py — Modele de Markov induit par la politique A*
=============================================================================
Module de construction et d'analyse de la chaine de Markov associee
au chemin planifie par A* sur une grille 2D stochastique.

Contenu :
    - extraire_politique()       : politique deterministe depuis le chemin A*
    - get_deviations()           : directions laterales perpendiculaires
    - construire_matrice_P()     : matrice de transition stochastique
    - calculer_distribution()    : pi(n) = pi(0) * P^n
    - analyser_absorption()      : evolution de P(GOAL) sur n etapes

Auteur  : ABOUBAKER ID HAMIDE
Filiere : SDIA
Module  : Intelligence Artificielle — Bases
Encadrant : Prof. Mohamed MESTARI
=============================================================================
"""

import numpy as np
from astar import GRID, ROWS, COLS, START, GOAL, search, is_valid


# =============================================================================
# PARAMETRES
# =============================================================================

EPSILON = 0.2  # Taux d'incertitude : probabilite de deviation laterale
# Repartition : action voulue = 1-e, gauche = e/2, droite = e/2


# =============================================================================
# CONSTRUCTION DE LA POLITIQUE
# =============================================================================


def extraire_politique(chemin):
    """
    Extrait la politique deterministe a partir du chemin A*.

    Pour chaque cellule du chemin (sauf la derniere), calcule la direction
    de deplacement vers la cellule suivante.

    Exemple :
        chemin = [(4,0), (3,0), (2,0)]
        politique = {(4,0): (-1,0), (3,0): (-1,0)}  # direction 'haut'

    Args:
        chemin (list): Liste ordonnee de cellules retournee par A*

    Returns:
        dict: {cellule (tuple): direction (dr, dc)}
    """
    politique = {}
    for i in range(len(chemin) - 1):
        cellule_actuelle = chemin[i]
        cellule_suivante = chemin[i + 1]
        dr = cellule_suivante[0] - cellule_actuelle[0]
        dc = cellule_suivante[1] - cellule_actuelle[1]
        politique[cellule_actuelle] = (dr, dc)
    return politique


def get_deviations(direction):
    """
    Calcule les deux directions laterales perpendiculaires a une direction.

    Modele physique : quand un agent rate son action, il devie lateralement
    (glissement d'un robot, derive d'un vehicule). Il ne recule pas.

    Exemple :
        direction = (0, 1)  => droite
        deviations = (-1, 0) et (1, 0)  => haut et bas

    Formule geometrique (rotation de 90 degres) :
        deviation1 = (-dc,  dr)
        deviation2 = ( dc, -dr)

    Args:
        direction (tuple): Direction principale (dr, dc)

    Returns:
        tuple: (deviation1, deviation2) — deux directions perpendiculaires
    """
    dr, dc = direction
    deviation1 = (-dc, dr)
    deviation2 = (dc, -dr)
    return deviation1, deviation2


# =============================================================================
# CONSTRUCTION DE LA MATRICE DE TRANSITION P
# =============================================================================


def construire_matrice_P(chemin, epsilon=EPSILON):
    """
    Construit la matrice de transition stochastique P.

    La matrice P est de taille (n+1) x (n+1) ou n = len(chemin) - 1.
    Le dernier etat est GOAL (absorbant) : P[GOAL][GOAL] = 1.

    Pour chaque etat i sur le chemin, la ligne P[i] est remplie selon :
        P[i][destination(action_voulue)]  += 1 - epsilon
        P[i][destination(deviation_gauche)] += epsilon / 2
        P[i][destination(deviation_droite)] += epsilon / 2

    Si une action mene vers un obstacle ou hors grille, l'agent reste sur place.

    Args:
        chemin  (list) : Chemin A* (liste de cellules)
        epsilon (float): Taux d'incertitude (defaut: EPSILON = 0.2)

    Returns:
        tuple: (P, index, goal_idx)
               P        : matrice numpy (n+1) x (n+1)
               index    : dict {cellule: indice dans P}
               goal_idx : indice de l'etat GOAL dans P
    """
    politique = extraire_politique(chemin)

    # Les etats sont toutes les cellules du chemin sauf le goal
    # Le goal devient un etat absorbant separe
    etats = chemin[:-1]
    index = {etat: i for i, etat in enumerate(etats)}
    n = len(etats) + 1  # +1 pour l'etat GOAL
    goal_idx = n - 1  # Indice de GOAL dans la matrice

    # Initialiser P a zero
    P = np.zeros((n, n))

    for etat in etats:
        i = index[etat]
        direction = politique[etat]
        dev1, dev2 = get_deviations(direction)

        # Cellules cibles pour chaque action possible
        voisin_principal = (etat[0] + direction[0], etat[1] + direction[1])
        voisin_dev1 = (etat[0] + dev1[0], etat[1] + dev1[1])
        voisin_dev2 = (etat[0] + dev2[0], etat[1] + dev2[1])

        def destination(voisin):
            """
            Retourne l'indice de destination d'un mouvement tente.
            - Si c'est le GOAL -> goal_idx
            - Si c'est une cellule valide sur le chemin -> son indice
            - Sinon (obstacle ou bord) -> rester sur place (indice i)
            """
            if voisin == chemin[-1]:
                return goal_idx
            elif is_valid(voisin[0], voisin[1]) and voisin in index:
                return index[voisin]
            else:
                return i  # Bloque : reste sur place

        # Remplir la ligne i de P
        P[i][destination(voisin_principal)] += 1 - epsilon
        P[i][destination(voisin_dev1)] += epsilon / 2
        P[i][destination(voisin_dev2)] += epsilon / 2

    # GOAL est un etat absorbant : une fois atteint, on y reste
    P[goal_idx][goal_idx] = 1.0

    return P, index, goal_idx


# =============================================================================
# ANALYSE DE LA DISTRIBUTION
# =============================================================================


def calculer_distribution(P, n_etapes, goal_idx):
    """
    Calcule la distribution de probabilite apres n etapes.

    Formule : pi(n) = pi(0) * P^n

    La distribution initiale pi(0) place l'agent a 100% a l'etat 0 (START).

    Args:
        P        (np.array): Matrice de transition (m x m)
        n_etapes (int)     : Nombre d'etapes
        goal_idx (int)     : Indice de l'etat GOAL

    Returns:
        tuple: (pi_n, P_n)
               pi_n : vecteur de distribution apres n etapes
               P_n  : matrice P a la puissance n
    """
    m = P.shape[0]

    # Distribution initiale : agent a 100% au depart (index 0)
    pi_0 = np.zeros(m)
    pi_0[0] = 1.0

    # Calcul de P^n par exponentiation matricielle
    P_n = np.linalg.matrix_power(P, n_etapes)
    pi_n = pi_0 @ P_n

    return pi_n, P_n


def analyser_absorption(P, index, goal_idx, max_etapes=50):
    """
    Calcule l'evolution de P(GOAL) de l'etape 0 a max_etapes.

    Utilise calculer_distribution() a chaque etape pour obtenir
    la probabilite d'etre dans GOAL en fonction du temps.

    Args:
        P          (np.array): Matrice de transition
        index      (dict)    : Dictionnaire cellule -> indice
        goal_idx   (int)     : Indice de l'etat GOAL
        max_etapes (int)     : Nombre maximum d'etapes a calculer

    Returns:
        list: probabilites_goal[n] = P(GOAL a l'etape n)
    """
    probabilites_goal = []
    for n in range(max_etapes + 1):
        pi_n, _ = calculer_distribution(P, n, goal_idx)
        probabilites_goal.append(pi_n[goal_idx])
    return probabilites_goal


# =============================================================================
# TEST RAPIDE
# =============================================================================

if __name__ == "__main__":
    chemin, _, _ = search(START, GOAL, mode="astar")
    print("Chemin A* :", chemin)

    P, index, goal_idx = construire_matrice_P(chemin)

    print("\nIndices des etats :")
    for etat, idx in index.items():
        print(f"  {etat} -> index {idx}")
    print(f"  GOAL -> index {goal_idx}")

    print("\nMatrice P (arrondie a 2 decimales) :")
    print(np.round(P, 2))

    print("\nVerification stochasticite (chaque ligne somme a 1) :")
    print(np.round(P.sum(axis=1), 5))

    print("\n=== Distribution pi(n) ===")
    for n in [5, 8, 10, 15, 20, 30, 50]:
        pi_n, _ = calculer_distribution(P, n, goal_idx)
        print(f"  Etape {n:2d} -> P(GOAL) = {pi_n[goal_idx]:.4f}")
