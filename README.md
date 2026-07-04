# Poisson PINN — Résolution paramétrique par réseau de neurones

Résolution de l'équation de Poisson 2D `-µ·Δu = µ²` sur le carré unité `[0,1]×[0,1]`,
avec conditions de Dirichlet homogènes, via une méthode **PINN** (Physics-Informed
Neural Network) paramétrée par `µ`.

## Contexte

Ce projet implémente un PINN qui apprend la solution `u_θ(x, y, µ)` pour toute valeur
du paramètre `µ` dans un intervalle donné, plutôt qu'une seule solution fixe pour un
`µ` particulier. La solution exacte (développement en série de Fourier) sert de
référence pour :

- valider les dérivées calculées analytiquement,
- valider les dérivées obtenues par différentiation automatique (autograd),
- évaluer la qualité de la solution apprise par le réseau une fois entraîné.

## Méthode

- Réseau *fully-connected* : entrées `(x, y, µ)` → sortie `u_θ` — architecture `[32, 32, 16]`, activation `tanh`
- Fonction de perte = résidu de l'EDP (Laplacien pondéré par `µ`) + terme de bord pondéré par `w`
- Optimiseur **Adam**, `lr = 1e-3`
- Points d'entraînement générés aléatoirement : à l'intérieur du domaine et sur son bord, à chaque époque
- Le paramètre `µ` est lui aussi tiré aléatoirement dans un intervalle `Γ = [0.5, 1]` à chaque époque

## Installation

```bash
pip install -r requirements.txt
```

## Utilisation

```bash
python src/train_pinn.py
```

Le script entraîne le modèle (20000 époques par défaut) puis affiche trois figures
côte à côte :

1. la solution apprise par le réseau (`u_θ`)
2. la solution exacte (`u*`)
3. l'erreur absolue entre les deux (`|u* - u_θ|`)

## Structure du dépôt

```
poisson-pinn/
├── README.md
├── requirements.txt
├── LICENSE
├── src/
│   └── train_pinn.py     # script principal (modèle, entraînement, visualisation)
├── data/
│   └── points_10.txt     # grille de points (générée avec FreeFem)
└── results/
    └── ...                # captures d'écran des résultats obtenus
```

## Données

Le fichier `data/points_10.txt` contient les points de la grille utilisée pour
l'entraînement, générés avec **FreeFem**. Si vous souhaitez régénérer cette grille
vous-même, précisez ici le script `.edp` correspondant et la commande utilisée.

## Pistes d'amélioration

- Augmenter l'ordre `M` de troncature de la série de Fourier pour affiner la référence
- Étendre le domaine à des géométries non carrées
- Comparer les performances avec une résolution FEM classique (FreeFem)

## Références

- (Ajoutez ici un cours, un papier sur les PINNs, ou la documentation FreeFem utilisée)

## Licence

Ce projet est distribué sous licence MIT — voir le fichier [LICENSE](LICENSE).
