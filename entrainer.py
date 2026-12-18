"""
Entraînement et évaluation du modèle de prédiction de résiliation NovaTel.

Étapes :
  1. charger et nettoyer le fichier brut (module nettoyage.py) ;
  2. séparer entraînement (80 %) et test (20 %), en gardant 14,5 % de départs dans chaque partie ;
  3. comparer 5 modèles par validation croisée (5 découpages) sur l'entraînement ;
  4. retenir le meilleur modèle (critère : AUC) et choisir le seuil de décision ;
  5. évaluer une seule fois sur le test, jamais vu pendant l'apprentissage ;
  6. sauvegarder le modèle final et ses résultats (dossier modele/).

Lancement : python entrainer.py
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from nettoyage import (CIBLE, COLONNES_CATEGORIELLES, COLONNES_MODELE,
                       COLONNES_NUMERIQUES, preparer_entrainement)

DOSSIER = Path(__file__).parent
FICHIER_BRUT = DOSSIER / "data" / "abonnes_brut_graine7.csv"
DOSSIER_MODELE = DOSSIER / "modele"
GRAINE = 42


def creer_preparation():
    """Préparation des colonnes : imputation, one-hot et standardisation."""
    numeriques = Pipeline([
        ("imputation", SimpleImputer(strategy="median")),   # médiane apprise sur l'entraînement
        ("standardisation", StandardScaler()),              # moyenne 0, écart-type 1
    ])
    categorielles = Pipeline([
        ("imputation", SimpleImputer(strategy="most_frequent")),
        ("one_hot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeriques, COLONNES_NUMERIQUES),
        ("cat", categorielles, COLONNES_CATEGORIELLES),
    ])


def modeles_candidats():
    """Les modèles comparés (tous vus dans le cours)."""
    return {
        "Régression logistique": LogisticRegression(max_iter=2000),
        "Arbre de décision": DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=GRAINE),
        "K plus proches voisins": KNeighborsClassifier(n_neighbors=35),
        "Forêt aléatoire": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                  random_state=GRAINE, n_jobs=-1),
        "Gradient boosting": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05,
                                                            max_iter=300, random_state=GRAINE),
    }


def mesures(y_vrai, proba, seuil):
    """Calcule les mesures d'évaluation pour un seuil de décision donné."""
    pred = (proba >= seuil).astype(int)
    return {
        "auc": float(roc_auc_score(y_vrai, proba)),
        "exactitude": float(accuracy_score(y_vrai, pred)),
        "precision": float(precision_score(y_vrai, pred, zero_division=0)),
        "rappel": float(recall_score(y_vrai, pred)),
        "f1": float(f1_score(y_vrai, pred)),
    }


def choisir_seuil(y_vrai, proba):
    """Seuil qui maximise le F1 (équilibre entre départs détectés et fausses alertes)."""
    seuils = np.arange(0.10, 0.71, 0.01)
    f1s = [f1_score(y_vrai, (proba >= s).astype(int)) for s in seuils]
    return float(round(seuils[int(np.argmax(f1s))], 2))


def main():
    # 1. Données
    df = preparer_entrainement(pd.read_csv(FICHIER_BRUT))
    df.to_csv(DOSSIER / "data" / "abonnes_propre.csv", index=False)
    X, y = df[COLONNES_MODELE], df[CIBLE]
    print(f"Abonnés après nettoyage : {len(df)} — taux de résiliation : {y.mean():.1%}")

    # 2. Entraînement / test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=GRAINE, stratify=y)

    # 3. Comparaison par validation croisée (sur l'entraînement uniquement)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=GRAINE)
    comparaison, probas_cv = [], {}
    for nom, clf in modeles_candidats().items():
        pipe = Pipeline([("preparation", creer_preparation()), ("modele", clf)])
        proba = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        probas_cv[nom] = proba
        m = mesures(y_train, proba, 0.5)
        m["modele"] = nom
        comparaison.append(m)
        print(f"{nom:25s} AUC={m['auc']:.3f}  exactitude={m['exactitude']:.3f}  rappel={m['rappel']:.3f}")

    # 4. Meilleur modèle et seuil
    meilleur = max(comparaison, key=lambda m: m["auc"])["modele"]
    seuil = choisir_seuil(y_train, probas_cv[meilleur])
    print(f"Modèle retenu : {meilleur} — seuil choisi : {seuil}")

    # 5. Évaluation finale sur le test
    pipe = Pipeline([("preparation", creer_preparation()), ("modele", modeles_candidats()[meilleur])])
    pipe.fit(X_train, y_train)
    proba_test = pipe.predict_proba(X_test)[:, 1]
    test_05 = mesures(y_test, proba_test, 0.5)
    test_seuil = mesures(y_test, proba_test, seuil)
    modele_paresseux = float((y_test == 0).mean())
    print(f"Test (seuil 0,5)   : {test_05}")
    print(f"Test (seuil {seuil}) : {test_seuil}")
    print(f"Modèle « paresseux » (répond toujours « reste ») : exactitude {modele_paresseux:.3f}")

    # Courbes ROC des modèles sur le test, pour la page « Performance »
    roc = {}
    for nom, clf in modeles_candidats().items():
        p = Pipeline([("preparation", creer_preparation()), ("modele", clf)]).fit(X_train, y_train)
        fpr, tpr, _ = roc_curve(y_test, p.predict_proba(X_test)[:, 1])
        idx = np.linspace(0, len(fpr) - 1, min(len(fpr), 120)).astype(int)
        roc[nom] = {"fpr": fpr[idx].round(4).tolist(), "tpr": tpr[idx].round(4).tolist()}

    # 6. Modèle final : réentraîné sur toutes les données pour la mise en service
    final = Pipeline([("preparation", creer_preparation()), ("modele", modeles_candidats()[meilleur])])
    final.fit(X, y)

    # Valeurs typiques (médiane / valeur la plus fréquente), pour expliquer les prédictions
    typiques = {c: float(X[c].median()) for c in COLONNES_NUMERIQUES}
    typiques.update({c: str(X[c].mode()[0]) for c in COLONNES_CATEGORIELLES})

    DOSSIER_MODELE.mkdir(exist_ok=True)
    joblib.dump(final, DOSSIER_MODELE / "modele.joblib")
    resultats = {
        "modele_retenu": meilleur,
        "seuil": seuil,
        "nb_abonnes": int(len(df)),
        "taux_resiliation": float(y.mean()),
        "nb_train": int(len(X_train)),
        "nb_test": int(len(X_test)),
        "comparaison_cv": comparaison,
        "test_seuil_05": test_05,
        "test_seuil_choisi": test_seuil,
        "exactitude_modele_paresseux": modele_paresseux,
        "test_y": y_test.astype(int).tolist(),
        "test_proba": proba_test.round(5).tolist(),
        "roc": roc,
        "valeurs_typiques": typiques,
    }
    with open(DOSSIER_MODELE / "resultats.json", "w", encoding="utf-8") as f:
        json.dump(resultats, f, ensure_ascii=False, indent=1)
    print("Modèle et résultats enregistrés dans le dossier modele/")


if __name__ == "__main__":
    main()
