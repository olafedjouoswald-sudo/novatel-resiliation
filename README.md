# NovaTel Bénin — Plateforme de prédiction de la résiliation

Projet du cours **Introduction à l'intelligence artificielle**.

Cette application web prédit si un abonné de l'opérateur fictif **NovaTel Bénin** risque de
résilier son abonnement dans les trois prochains mois. Elle explique pourquoi et propose des
actions pour le retenir.

## Fonctionnalités

| Page | Ce qu'elle fait |
|---|---|
| 🏠 Accueil | Présentation, chiffres clés, méthode suivie |
| 🔮 Prédire un abonné | Fiche client → probabilité de départ, niveau de risque, raisons, actions conseillées |
| 📂 Analyser un fichier | Import d'un CSV d'abonnés → liste des clients à contacter en priorité (téléchargeable) |
| 📊 Tableau de bord | Taux de résiliation par offre, zone, mobile money, réclamations, département |
| 🎯 Performance du modèle | Comparaison de 5 modèles, courbes ROC, réglage du seuil, impact financier |
| 🧪 Simulation « Et si ? » | Modifier la situation d'un client et voir son risque évoluer |

## Structure du dossier

```
novatel_resiliation/
├── app.py                 # l'application Streamlit (interface)
├── nettoyage.py           # nettoyage des données (chapitre 4)
├── entrainer.py           # entraînement, comparaison et sauvegarde du modèle
├── requirements.txt       # bibliothèques nécessaires
├── .streamlit/config.toml # thème de l'application
├── data/
│   ├── abonnes_brut_graine7.csv      # données brutes fournies
│   ├── abonnes_propre.csv            # données nettoyées (créé par entrainer.py)
│   └── exemple_nouveaux_abonnes.csv  # 300 abonnés pour tester la page « Analyser un fichier »
└── modele/
    ├── modele.joblib      # modèle entraîné
    └── resultats.json     # résultats de l'évaluation
```

## Lancer l'application sur son ordinateur

Dans Anaconda Prompt :

```
cd chemin\vers\novatel_resiliation
pip install -r requirements.txt
streamlit run app.py
```

L'application s'ouvre dans le navigateur (adresse `http://localhost:8501`).

Pour réentraîner le modèle : `python entrainer.py`.

## Méthode

1. **Nettoyage** (6 120 → 5 940 abonnés) :
   - suppression de 120 doublons et de 60 abonnés à la résiliation inconnue ;
   - uniformisation des textes ;
   - conversion de la dépense en nombre ;
   - âges impossibles et consommations négatives transformés en valeurs manquantes ;
   - 65 consommations saisies en kilo-octets corrigées (÷ 1024) ;
   - date d'activation transformée en ancienneté ;
   - création d'un indicateur « n'a pas répondu à l'enquête ».
2. **Fuite de données évitée** : la colonne `motif_resiliation`, remplie uniquement pour les
   clients partis, est exclue.
3. **Préparation dans un pipeline** : imputation par la médiane, one-hot, standardisation, toutes
   apprises sur les données d'entraînement seulement.
4. **Comparaison de 5 modèles** par validation croisée à 5 découpages : régression logistique,
   arbre de décision, k plus proches voisins, forêt aléatoire, gradient boosting.
5. **Modèle retenu** : la régression logistique, qui a la meilleure AUC. C'est aussi un modèle
   « boîte blanche », dont on peut expliquer les décisions.
6. **Seuil de décision** de 0,36, choisi pour équilibrer les départs détectés et les fausses alertes.
7. **Évaluation** sur 1 188 abonnés de test jamais vus.

## Résultats (jeu de test)

| Mesure | Valeur |
|---|---|
| AUC | 0,875 (validation croisée : 0,898) |
| Exactitude | 88,9 % (modèle « paresseux » : 85,5 %) |
| Départs détectés (rappel) | 49 % |
| Précision des alertes | 65 % |

Le seuil est réglable dans l'application : à 0,20, par exemple, on détecte davantage de départs,
au prix de plus de fausses alertes.

**Pourquoi pas 100 % ?** Le fichier ne contient pas toutes les raisons d'un départ
(déménagement, offre d'un concurrent…). Un score proche de 100 % sur ces données trahirait une
fuite de données.

## Explication des prédictions

Pour chaque client, on remplace tour à tour chaque caractéristique par sa valeur typique (la
médiane) et on mesure de combien la probabilité de départ change. On obtient ainsi les facteurs
qui augmentent ou diminuent le risque de ce client.
