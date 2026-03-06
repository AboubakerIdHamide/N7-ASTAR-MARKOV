"""
=============================================================================
astar.py — Planification sur grille : UCS, Greedy, A*
=============================================================================
Module de recherche heuristique sur une grille 2D avec obstacles.

Contenu :
    - Definition de la grille et des parametres
    - Fonctions utilitaires : is_valid(), get_neighbors(), manhattan()
    - Algorithme de recherche unifie : search() (UCS / Greedy / A*)
    - Reconstruction du chemin : reconstruire_chemin()

Auteur  : ABOUBAKER ID HAMIDE
Filiere : SDIA
Module  : Intelligence Artificielle — Bases
Encadrant : Prof. Mohamed MESTARI
=============================================================================
"""

import heapq  # File de priorite (min-heap) pour la liste OPEN


# =============================================================================
# DEFINITION DE LA GRILLE
# =============================================================================

# Grille 5x5 : 0 = cellule libre, 1 = obstacle
GRID = [
    [0, 0, 0, 0, 0],
    [0, 1, 1, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0],
]

ROWS = len(GRID)  # Nombre de lignes
COLS = len(GRID[0])  # Nombre de colonnes

START = (4, 0)  # Position de depart : coin bas-gauche
GOAL = (0, 4)  # Position objectif  : coin haut-droite


# =============================================================================
# FONCTIONS UTILITAIRES
# =============================================================================


def is_valid(row, col):
    """
    Verifie si une cellule est accessible.

    Une cellule est valide si :
      - Elle est dans les limites de la grille
      - Elle n'est pas un obstacle (valeur != 1)

    Args:
        row (int): Indice de ligne
        col (int): Indice de colonne

    Returns:
        bool: True si la cellule est accessible, False sinon
    """
    return 0 <= row < ROWS and 0 <= col < COLS and GRID[row][col] == 0


def get_neighbors(pos):
    """
    Retourne les cellules voisines valides d'une position (4-voisinage).

    Les 4 directions possibles sont : haut, bas, gauche, droite.
    Les diagonales ne sont pas considerees.

    Args:
        pos (tuple): Position courante (row, col)

    Returns:
        list: Liste de tuples (row, col) des voisins accessibles
    """
    row, col = pos
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # haut, bas, gauche, droite
    neighbors = []
    for dr, dc in directions:
        new_row, new_col = row + dr, col + dc
        if is_valid(new_row, new_col):
            neighbors.append((new_row, new_col))
    return neighbors


def manhattan(pos, goal):
    """
    Calcule la distance de Manhattan entre une cellule et l'objectif.

    h(n) = |x - x_g| + |y - y_g|

    Cette heuristique est :
      - Admissible  : ne surestime jamais le vrai cout (obstacles allongent le chemin)
      - Coherente   : satisfait l'inegalite triangulaire h(n) <= c(n,n') + h(n')

    Args:
        pos  (tuple): Position courante (row, col)
        goal (tuple): Position objectif (row, col)

    Returns:
        int: Distance de Manhattan
    """
    return abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])


# =============================================================================
# ALGORITHME DE RECHERCHE UNIFIE
# =============================================================================


def reconstruire_chemin(parent, goal):
    """
    Reconstruit le chemin optimal depuis le goal jusqu'au depart.

    Remonte la chaine de parents en partant du goal jusqu'a
    atteindre None (le noeud de depart n'a pas de parent).

    Args:
        parent (dict): Dictionnaire {noeud: parent_noeud}
        goal   (tuple): Position objectif

    Returns:
        list: Chemin ordonne du depart vers le goal
    """
    chemin = []
    current = goal
    while current is not None:
        chemin.append(current)
        current = parent[current]
    chemin.reverse()  # Inverser pour obtenir depart -> goal
    return chemin


def search(start, goal, mode="astar"):
    """
    Algorithme de recherche sur grille : UCS, Greedy ou A*.

    Les trois modes partagent la meme structure OPEN/CLOSED.
    Seule la fonction de priorite f(n) change :

        UCS    : f(n) = g(n)           — cout reel uniquement
        Greedy : f(n) = h(n)           — heuristique uniquement
        A*     : f(n) = g(n) + h(n)    — combinaison optimale

    Structure de donnees :
        OPEN   : min-heap de tuples (f, position)
        CLOSED : ensemble des noeuds deja explores
        parent : dictionnaire pour reconstruire le chemin
        g_cost : dictionnaire des couts reels accumules

    Args:
        start (tuple): Position de depart (row, col)
        goal  (tuple): Position objectif  (row, col)
        mode  (str)  : 'ucs' | 'greedy' | 'astar' (defaut: 'astar')

    Returns:
        tuple: (chemin, noeuds_explores, cout_total)
               chemin          : liste de positions du depart au goal
               noeuds_explores : nombre de noeuds developpes
               cout_total      : cout du chemin trouve (inf si echec)
    """
    # --- Initialisation ---
    open_list = []
    heapq.heappush(open_list, (0, start))  # (f, position)

    parent = {start: None}  # Pour reconstruire le chemin
    g_cost = {start: 0}  # Cout reel depuis le depart
    closed_set = set()  # Noeuds deja explores
    noeuds_explores = 0

    # --- Boucle principale ---
    while open_list:

        # Extraire le noeud de priorite minimale
        _, current = heapq.heappop(open_list)

        # Ignorer si deja explore (entrees obsoletes dans le heap)
        if current in closed_set:
            continue

        closed_set.add(current)
        noeuds_explores += 1

        # Condition d'arret : objectif atteint
        if current == goal:
            return reconstruire_chemin(parent, goal), noeuds_explores, g_cost[goal]

        # --- Expansion des voisins ---
        for voisin in get_neighbors(current):
            if voisin in closed_set:
                continue

            # Cout pour atteindre ce voisin (cout uniforme = 1)
            nouveau_g = g_cost[current] + 1

            # Mettre a jour si on trouve un meilleur chemin vers ce voisin
            if voisin not in g_cost or nouveau_g < g_cost[voisin]:
                g_cost[voisin] = nouveau_g
                parent[voisin] = current

                # Calcul de f selon le mode choisi
                h = manhattan(voisin, goal)
                if mode == "ucs":
                    f = nouveau_g  # Dijkstra : cout reel uniquement
                elif mode == "greedy":
                    f = h  # Greedy : heuristique uniquement
                else:  # astar
                    f = nouveau_g + h  # A* : cout reel + heuristique

                heapq.heappush(open_list, (f, voisin))

    # Aucun chemin trouve
    return None, noeuds_explores, float("inf")


# =============================================================================
# TEST RAPIDE
# =============================================================================

if __name__ == "__main__":
    print("=" * 52)
    print("   Comparaison UCS / Greedy / A*")
    print("=" * 52)

    for mode in ["ucs", "greedy", "astar"]:
        chemin, explores, cout = search(START, GOAL, mode)
        print(f"\n[{mode.upper()}]")
        print(f"  Chemin         : {chemin}")
        print(f"  Cout total     : {cout}")
        print(f"  Noeuds explores: {explores}")
