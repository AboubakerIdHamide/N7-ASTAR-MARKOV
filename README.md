# Planification Robuste sur Grille : A\* + Chaînes de Markov

> Mini-projet — Module : Intelligence Artificielle (Bases)  
> **Étudiant :** ABOUBAKER ID HAMIDE | **Filière :** SDIA  
> **Encadrant :** Prof. Mohamed MESTARI  
> **Établissement :** ENSET Mohammedia — Université Hassan II de Casablanca  
> **Date :** Mars 2026

---

## Présentation

Ce projet propose une solution hybride au problème de navigation d'un agent sur une grille 2D avec obstacles. L'agent doit atteindre un objectif en minimisant son coût de déplacement, dans un environnement où les transitions sont **incertaines** (glissements, déviations latérales).

La solution combine deux approches complémentaires :

- **Recherche heuristique (A\*)** — planification d'un chemin optimal sous hypothèse déterministe
- **Chaînes de Markov** — modélisation de l'incertitude et évaluation probabiliste de la robustesse du plan

---

## Question centrale

> Comment planifier un chemin peu coûteux (A\*) tout en tenant compte d'une dynamique stochastique (Markov), et évaluer la robustesse du plan par simulation et mesures probabilistes ?

---

## Structure du projet

```
astar-markov-robustness/
│
├── astar.py            # Grille, voisinage, UCS / Greedy / A*
├── markov.py           # Matrice P, distribution π(n), analyse absorption
├── experiments.py      # Expériences, simulation Monte-Carlo, graphiques
│
├── resultats.png       # Figures d'analyse (3 graphiques)
├── grille.png          # Visualisation du chemin A* sur la grille
│
└── rapport_mini_projet.pdf   # Rapport complet (8 pages)
```

---

## Méthodologie

### Phase 1 — Modélisation de la grille

Grille `5×5` avec obstacles, coût uniforme `c(n,n') = 1`.  
Heuristique Manhattan : `h(x,y) = |x - xg| + |y - yg|` (admissible et cohérente).

### Phase 2 — Planification déterministe

Trois algorithmes comparés sur la même structure OPEN/CLOSED :

| Algorithme | f(n)       | Nœuds explorés | Optimalité     |
|------------|------------|----------------|----------------|
| UCS        | g(n)       | 22             | ✅ Garantie    |
| Greedy     | h(n)       | 9              | ❌ Non garantie |
| A\*        | g(n)+h(n)  | 9              | ✅ Garantie    |

### Phase 3 — Construction de la matrice de Markov

À partir du chemin A*, on extrait une **politique** (direction par cellule), puis on construit la matrice de transition `P` avec un paramètre d'incertitude `ε` :

```
Action voulue       →  probabilité  1 - ε
Déviation gauche    →  probabilité  ε / 2
Déviation droite    →  probabilité  ε / 2
```

### Phase 4 — Analyse probabiliste

Distribution après `n` étapes : `π(n) = π(0) · Pⁿ`

| Étape n | P(GOAL) théorique |
|---------|-------------------|
| 8       | 0.1678            |
| 10      | 0.6459            |
| 20      | 0.9998            |
| 30      | 1.0000            |

### Phase 5 — Validation Monte-Carlo

Simulation de `N = 1000` trajectoires avec `ε = 0.2` :

| ε   | P(GOAL) Monte-Carlo | Temps moyen |
|-----|---------------------|-------------|
| 0.0 | 1.0000              | 8.00 étapes |
| 0.1 | 0.7860              | 8.73 étapes |
| 0.2 | 0.6570              | 9.55 étapes |
| 0.3 | 0.4590              | 10.75 étapes |

---

## Résultats

### Chemin A* optimal
```
(4,0) → (3,0) → (2,0) → (1,0) → (0,0) → (0,1) → (0,2) → (0,3) → (0,4)
Coût = 8 étapes
```

### Grille et chemin
![Grille](grille.png)

### Graphiques d'analyse
![Résultats](resultats.png)

---

## Installation et exécution

### Prérequis

```bash
pip install numpy matplotlib
```

### Lancer les expériences

```bash
# Tester A* seul
python astar.py

# Tester le modèle Markov seul
python markov.py

# Lancer toutes les expériences + générer les figures
python experiments.py
```

---

## Conclusions

- A\* garantit un chemin optimal sous hypothèse de mouvement parfait.
- L'heuristique Manhattan est **admissible** : `h(n) ≤ h*(n)` pour tout `n`.
- Avec `ε = 0.2`, seulement **16.8%** des agents arrivent en 8 étapes (longueur prédite par A\*).
- La probabilité d'atteindre GOAL chute de **100% à 46%** quand `ε` passe de 0 à 0.3.
- La simulation Monte-Carlo **valide** le modèle Markov théorique.

> **Conclusion finale :** Le plan A\* reste fiable pour `ε ≤ 0.1` (P(GOAL) > 78%). Au-delà, une stratégie de re-planification dynamique est nécessaire.

---

## Références

- Synthèse *Chaînes de Markov à temps discret* — cours IA, ENSET Mohammedia
- Synthèse *Recherche heuristique : du Best-First à A\** — cours IA, ENSET Mohammedia
