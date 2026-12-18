"""
Nettoyage des données d'abonnés NovaTel.

Ce module reprend, sous forme de fonctions réutilisables, le nettoyage fait en
cours (chapitre 4) :
  - uniformisation des textes (type d'offre, mobile money, résiliation, département) ;
  - conversion de la dépense « 4 060 FCFA » en nombre ;
  - valeurs manquantes déguisées (âges à 0 ou 999, consommations négatives) -> NaN ;
  - correction des consommations saisies en kilo-octets (division par 1024) ;
  - date d'activation -> ancienneté en mois ;
  - indicateur « note_manquante » (le manque de note est lié au départ).

Important : on NE remplit PAS les valeurs manquantes ici. Le remplissage
(imputation) est fait dans le pipeline du modèle, avec des médianes calculées
sur les données d'entraînement seulement, pour éviter toute fuite de données.
"""

import numpy as np
import pandas as pd

# Date à laquelle les données décrivent les abonnés (1er janvier 2025).
DATE_REFERENCE = pd.Timestamp("2025-01-01")

# Au-delà de ce seuil, une consommation mensuelle est invraisemblable :
# ce sont des relevés saisis en kilo-octets (section 5.7 du cours).
SEUIL_PLAUSIBLE_MO = 100_000

# Colonnes utilisées par le modèle
COLONNES_CATEGORIELLES = ["departement", "zone", "type_offre"]
COLONNES_NUMERIQUES = [
    "age", "appels_min", "data_mo", "sms", "depense_fcfa", "nb_recharges",
    "mobile_money", "reclamations_3m", "note_reseau", "variation_conso_pct",
    "anciennete_mois", "note_manquante",
]
COLONNES_MODELE = COLONNES_CATEGORIELLES + COLONNES_NUMERIQUES
CIBLE = "resilie"

DEPARTEMENTS = ["Alibori", "Atacora", "Atlantique", "Borgou", "Collines", "Couffo",
                "Donga", "Littoral", "Mono", "Ouémé", "Plateau", "Zou"]

# Noms lisibles des variables, pour l'interface
LIBELLES = {
    "departement": "Département",
    "zone": "Zone",
    "type_offre": "Type d'offre",
    "age": "Âge",
    "appels_min": "Appels (min/mois)",
    "data_mo": "Données (Mo/mois)",
    "sms": "SMS (par mois)",
    "depense_fcfa": "Dépense (FCFA/mois)",
    "nb_recharges": "Nombre de recharges",
    "mobile_money": "Utilise le mobile money",
    "reclamations_3m": "Réclamations (3 derniers mois)",
    "note_reseau": "Note du réseau (1 à 5)",
    "variation_conso_pct": "Variation de consommation (%)",
    "anciennete_mois": "Ancienneté (mois)",
    "note_manquante": "N'a pas répondu à l'enquête",
}


def _texte(serie):
    """Met une colonne de texte en minuscules, sans espaces au début et à la fin."""
    return serie.astype("string").str.strip().str.lower()


def _oui_non(serie):
    """Transforme toutes les façons d'écrire oui / non en 1 / 0."""
    if pd.api.types.is_numeric_dtype(serie):
        return serie
    correspondance = {"oui": 1, "o": 1, "1": 1, "1.0": 1, "true": 1, "vrai": 1,
                      "non": 0, "n": 0, "0": 0, "0.0": 0, "false": 0, "faux": 0}
    return _texte(serie).map(correspondance)


def nettoyer(df_brut):
    """
    Nettoie un tableau d'abonnés (format brut du fichier NovaTel ou déjà propre).

    Renvoie un nouveau DataFrame avec les colonnes du modèle, prêtes pour le pipeline.
    Les lignes ne sont pas supprimées ici (sauf dans preparer_entrainement).
    """
    df = df_brut.copy()

    # 1. Textes : type d'offre, département, zone
    if "type_offre" in df:
        offre = _texte(df["type_offre"]).str.replace("-", "", regex=False).str.replace("é", "e", regex=False)
        df["type_offre"] = offre.map({"prepaye": "prépayé", "postpaye": "postpayé"})
    if "departement" in df:
        dep = df["departement"].astype("string").str.strip().str.title()
        df["departement"] = dep.where(dep.isin(DEPARTEMENTS), "Inconnu").fillna("Inconnu")
    if "zone" in df:
        df["zone"] = _texte(df["zone"]).map({"urbaine": "urbaine", "rurale": "rurale",
                                             "urbain": "urbaine", "rural": "rurale"})

    # 2. Oui / non -> 1 / 0
    for col in ["mobile_money", CIBLE]:
        if col in df:
            df[col] = _oui_non(df[col])

    # 3. Dépense : "4 060 FCFA" -> 4060
    if "depense_fcfa" in df and not pd.api.types.is_numeric_dtype(df["depense_fcfa"]):
        dep = df["depense_fcfa"].astype("string").str.replace("FCFA", "", regex=False)
        dep = dep.str.replace(" ", "", regex=False).str.replace("\u202f", "", regex=False)
        df["depense_fcfa"] = pd.to_numeric(dep, errors="coerce")

    # 4. Toutes les colonnes numériques en nombres
    for col in COLONNES_NUMERIQUES:
        if col in df and col not in ("note_manquante",):
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # 5. Valeurs impossibles -> manquantes ; erreurs d'unité -> corrigées
    if "age" in df:
        df.loc[(df["age"] < 15) | (df["age"] > 100), "age"] = np.nan
    if "data_mo" in df:
        df.loc[df["data_mo"] < 0, "data_mo"] = np.nan
        erreur_unite = df["data_mo"] > SEUIL_PLAUSIBLE_MO
        df.loc[erreur_unite, "data_mo"] = (df.loc[erreur_unite, "data_mo"] / 1024).round()
    if "note_reseau" in df:
        df.loc[(df["note_reseau"] < 1) | (df["note_reseau"] > 5), "note_reseau"] = np.nan

    # 6. Date d'activation -> ancienneté en mois
    if "date_activation" in df:
        dates = pd.to_datetime(df["date_activation"], format="mixed", dayfirst=True, errors="coerce")
        df["anciennete_mois"] = ((DATE_REFERENCE - dates).dt.days / 30.44).round(1)
        df.loc[df["anciennete_mois"] < 0, "anciennete_mois"] = np.nan

    # 7. Indicateur : la note du réseau manquait-elle ?
    if "note_reseau" in df:
        df["note_manquante"] = df["note_reseau"].isna().astype(int)

    return df


def preparer_entrainement(df_brut):
    """Nettoyage complet pour l'entraînement : supprime doublons et cibles inconnues."""
    df = df_brut.drop_duplicates()
    df = nettoyer(df)
    df = df.dropna(subset=[CIBLE])
    df[CIBLE] = df[CIBLE].astype(int)
    return df


def verifier_colonnes(df):
    """Renvoie la liste des colonnes du modèle absentes d'un fichier importé."""
    return [c for c in COLONNES_MODELE if c not in df.columns]
