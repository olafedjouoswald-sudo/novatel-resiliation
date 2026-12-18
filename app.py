"""
NovaTel Bénin — Plateforme de prédiction de la résiliation des abonnés.

Lancement en local :  streamlit run app.py
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from nettoyage import (CIBLE, COLONNES_CATEGORIELLES, COLONNES_MODELE,
                       COLONNES_NUMERIQUES, DEPARTEMENTS, LIBELLES, nettoyer,
                       verifier_colonnes)

DOSSIER = Path(__file__).parent
BLEU, ROUGE, ORANGE, VERT = "#1f4e8c", "#d1495b", "#edae49", "#2a9d8f"

st.set_page_config(page_title="NovaTel — Prédiction de résiliation", page_icon="📶", layout="wide")


# ---------------------------------------------------------------------------
# Chargement du modèle et des données (mis en cache : une seule fois)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Chargement du modèle…")
def charger_modele():
    """Charge le modèle sauvegardé. S'il est absent ou incompatible, on le réentraîne."""
    try:
        modele = joblib.load(DOSSIER / "modele" / "modele.joblib")
        with open(DOSSIER / "modele" / "resultats.json", encoding="utf-8") as f:
            resultats = json.load(f)
        modele.predict_proba(pd.DataFrame([resultats["valeurs_typiques"]])[COLONNES_MODELE])
    except Exception:
        import entrainer
        entrainer.main()
        modele = joblib.load(DOSSIER / "modele" / "modele.joblib")
        with open(DOSSIER / "modele" / "resultats.json", encoding="utf-8") as f:
            resultats = json.load(f)
    return modele, resultats


@st.cache_data
def charger_donnees():
    return pd.read_csv(DOSSIER / "data" / "abonnes_propre.csv")


modele, R = charger_modele()
donnees = charger_donnees()
SEUIL_DEFAUT = R["seuil"]
TYPIQUES = R["valeurs_typiques"]


# ---------------------------------------------------------------------------
# Fonctions utiles
# ---------------------------------------------------------------------------
def probas(X):
    return modele.predict_proba(X[COLONNES_MODELE])[:, 1]


def niveau_risque(p, seuil):
    if p >= seuil:
        return "Élevé"
    if p >= seuil / 2:
        return "Modéré"
    return "Faible"


COULEUR_NIVEAU = {"Élevé": ROUGE, "Modéré": ORANGE, "Faible": VERT}


def formater(col, v):
    """Affiche une valeur de façon lisible."""
    if pd.isna(v):
        return "inconnue"
    if col == "mobile_money":
        return "oui" if v >= 0.5 else "non"
    if col == "note_manquante":
        return "oui" if v >= 0.5 else "non"
    if col == "variation_conso_pct":
        return f"{v:+.1f} %"
    if col == "depense_fcfa":
        return f"{v:,.0f} FCFA".replace(",", " ")
    if col == "note_reseau":
        return f"{v:.0f} / 5"
    if col in ("data_mo", "appels_min", "sms", "anciennete_mois", "age", "nb_recharges", "reclamations_3m"):
        return f"{v:,.0f}".replace(",", " ")
    if isinstance(v, float):
        return f"{v:.1f}"
    return str(v)


def expliquer(ligne):
    """
    Explique une prédiction : pour chaque variable, on remplace la valeur du client
    par une valeur « typique » (médiane ou valeur la plus fréquente) et on mesure
    de combien la probabilité de départ change. Une différence positive veut dire
    que cette caractéristique du client AUGMENTE son risque.
    """
    base = probas(ligne)[0]
    variables = [c for c in COLONNES_MODELE if c != "note_manquante"]
    essais = []
    for c in variables:
        copie = ligne.copy()
        copie[c] = TYPIQUES[c]
        if c == "note_reseau":
            copie["note_manquante"] = 0
        essais.append(copie)
    p_typique = probas(pd.concat(essais, ignore_index=True))
    effets = pd.DataFrame({"variable": variables, "effet": base - p_typique})
    effets["valeur"] = [formater(c, ligne.iloc[0][c]) for c in variables]
    effets["typique"] = [formater(c, TYPIQUES[c]) for c in variables]
    if ligne.iloc[0]["note_manquante"] == 1:
        effets.loc[effets["variable"] == "note_reseau", "valeur"] = "pas de réponse"
    effets["libelle"] = effets["variable"].map(LIBELLES)
    return base, effets.sort_values("effet", ascending=False)


CONSEILS = {
    "reclamations_3m": "📞 Rappeler le client pour résoudre ses réclamations : c'est le premier motif de départ.",
    "variation_conso_pct": "🎁 Sa consommation baisse : proposer un bonus (data ou minutes) pour le réengager.",
    "note_reseau": "📡 Client insatisfait ou silencieux sur le réseau : vérifier la couverture de sa zone et le contacter.",
    "type_offre": "📄 Proposer un forfait postpayé avantageux : les clients en postpayé partent 3 fois moins.",
    "anciennete_mois": "🤝 Client récent : lui proposer une offre de bienvenue ou un programme de fidélité.",
    "mobile_money": "💳 Lui présenter le mobile money (les utilisateurs partent moins — lien à confirmer par un test).",
    "zone": "📶 Zone rurale : vérifier la qualité du réseau dans son secteur.",
    "depense_fcfa": "💰 Petit budget : proposer un pass adapté à sa dépense.",
    "data_mo": "📱 Faible usage des données : proposer un pass data découverte.",
    "appels_min": "☎️ Faible usage des appels : proposer un pass appels adapté.",
}


def conseils(effets, p, seuil):
    if p < seuil / 2:
        return ["✅ Risque faible : aucune action urgente, suivi normal du client."]
    liste = [CONSEILS[v] for v in effets.loc[effets["effet"] > 0.01, "variable"] if v in CONSEILS]
    return liste[:4] or ["👀 Risque présent sans cause dominante : garder ce client sous surveillance."]


def jauge(p, seuil):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100, number={"suffix": " %", "font": {"size": 44}},
        title={"text": "Probabilité de résiliation"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": BLEU},
               "steps": [{"range": [0, seuil * 50], "color": "#d8f3ee"},
                         {"range": [seuil * 50, seuil * 100], "color": "#fbeccf"},
                         {"range": [seuil * 100, 100], "color": "#f6d5d9"}],
               "threshold": {"line": {"color": ROUGE, "width": 4}, "value": seuil * 100}}))
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=60, b=10))
    return fig


def graphe_effets(effets, n=8):
    e = effets.reindex(effets["effet"].abs().sort_values(ascending=False).index).head(n)
    e = e.iloc[::-1]
    fig = go.Figure(go.Bar(
        x=e["effet"] * 100, y=e["libelle"] + " : " + e["valeur"], orientation="h",
        marker_color=[ROUGE if v > 0 else VERT for v in e["effet"]],
        hovertemplate="%{y}<br>Effet : %{x:+.1f} points<extra></extra>"))
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=10),
                      xaxis_title="Effet sur le risque (points de %)",
                      title="Ce qui augmente (rouge) ou diminue (vert) son risque")
    return fig


def afficher_resultat(ligne, seuil):
    p, effets = expliquer(ligne)
    niveau = niveau_risque(p, seuil)
    c1, c2 = st.columns([1, 1.3])
    with c1:
        st.plotly_chart(jauge(p, seuil), width="stretch")
        couleur = COULEUR_NIVEAU[niveau]
        st.markdown(f"<div style='text-align:center;font-size:1.3rem'>Niveau de risque : "
                    f"<b style='color:{couleur}'>{niveau}</b></div>", unsafe_allow_html=True)
        st.caption(f"Le client est classé « à risque » au-delà de {seuil:.0%} (seuil choisi pour le modèle).")
    with c2:
        st.plotly_chart(graphe_effets(effets), width="stretch")
    st.subheader("Actions conseillées")
    for c in conseils(effets, p, seuil):
        st.markdown(f"- {c}")
    return p


# ---------------------------------------------------------------------------
# Page : Accueil
# ---------------------------------------------------------------------------
def page_accueil():
    st.title("📶 NovaTel Bénin — Prédire la résiliation des abonnés")
    st.markdown(
        "Cette plateforme aide l'opérateur **NovaTel** à repérer **à l'avance** les abonnés qui risquent "
        "de partir dans les trois prochains mois, à comprendre **pourquoi**, et à choisir **quoi faire** "
        "pour les garder. Retenir un client coûte beaucoup moins cher que d'en conquérir un nouveau.")

    t = R["test_seuil_choisi"]
    c = st.columns(4)
    c[0].metric("Abonnés étudiés", f"{R['nb_abonnes']:,}".replace(",", " "))
    c[1].metric("Taux de résiliation", f"{R['taux_resiliation']:.1%}")
    c[2].metric("Qualité du modèle (AUC)", f"{t['auc']:.3f}")
    c[3].metric("Exactitude sur le test", f"{t['exactitude']:.1%}")

    st.subheader("Que peut-on faire ici ?")
    a, b = st.columns(2)
    with a:
        st.markdown("""
**🔮 Prédire un abonné** — remplir la fiche d'un client et obtenir son risque de départ, les raisons
et les actions conseillées.

**📂 Analyser un fichier** — importer une liste d'abonnés (CSV) et obtenir la liste des clients à
contacter en priorité.

**🧪 Simulation « Et si ? »** — modifier la situation d'un client (réclamations, offre…) et voir son
risque évoluer.
""")
    with b:
        st.markdown("""
**📊 Tableau de bord** — les chiffres clés : qui part, où, et dans quelles situations.

**🎯 Performance du modèle** — comparaison de 5 modèles, réglage du seuil de décision et impact
financier pour l'opérateur.
""")

    with st.expander("🛠️ Comment le modèle a été construit"):
        st.markdown(f"""
1. **Données** : fichier brut de 6 120 abonnés et 17 colonnes, issu de la fusion de plusieurs exports.
2. **Nettoyage** : suppression de 120 doublons et de 60 abonnés dont la résiliation était inconnue ;
   uniformisation des textes (« prépayé » était écrit de 5 façons) ; conversion de la dépense
   (« 4 060 FCFA ») en nombre ; âges impossibles (0 ou 999 ans) mis en valeurs manquantes ;
   65 consommations saisies en kilo-octets corrigées (÷ 1024) ; date d'activation transformée en
   ancienneté ; création d'un indicateur « n'a pas répondu à l'enquête ».
3. **Colonne retirée** : `motif_resiliation`, remplie uniquement pour les clients partis. La garder
   aurait donné un faux score proche de 100 % (fuite de données).
4. **Préparation** : imputation par la médiane, encodage one-hot des catégories, standardisation —
   tout est appris sur les données d'entraînement uniquement (pipeline scikit-learn).
5. **Modèles comparés** par validation croisée à 5 découpages : régression logistique, arbre de
   décision, k plus proches voisins, forêt aléatoire, gradient boosting.
6. **Modèle retenu** : **{R['modele_retenu']}** (meilleure AUC), avec un seuil de décision de
   **{SEUIL_DEFAUT:.0%}** choisi pour équilibrer départs détectés et fausses alertes.
7. **Évaluation** sur {R['nb_test']} abonnés de test jamais vus pendant l'apprentissage.
""")
    st.info("💡 Pourquoi pas 100 % ? Le fichier ne contient pas toutes les raisons d'un départ "
            "(déménagement, offre d'un concurrent…). Un modèle annonçant 100 % sur ces données "
            "utiliserait forcément une information qui révèle la réponse.")


# ---------------------------------------------------------------------------
# Page : Prédire un abonné
# ---------------------------------------------------------------------------
def page_prediction():
    st.title("🔮 Prédire le risque d'un abonné")
    st.write("Remplissez la fiche du client, ou chargez un abonné existant pour tester rapidement.")

    ids = ["— Nouveau client —"] + donnees["id_client"].tolist()
    choix = st.selectbox("Charger un abonné du fichier (facultatif)", ids)
    if choix == ids[0]:
        d = dict(TYPIQUES)
        d["note_manquante"] = 0
    else:
        d = donnees.loc[donnees["id_client"] == choix].iloc[0].to_dict()
        # Valeurs inconnues dans le fichier : on affiche la valeur typique
        d = {c: (TYPIQUES[c] if c in TYPIQUES and c != "note_reseau" and pd.isna(v) else v) for c, v in d.items()}
        if pd.isna(d["note_reseau"]):
            d["note_reseau"], d["note_manquante"] = TYPIQUES["note_reseau"], 1
        reel = "a résilié" if d[CIBLE] == 1 else "est resté"
        st.caption(f"En réalité, cet abonné {reel}.")
    k = str(choix)

    with st.form("fiche"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Profil**")
            deps = DEPARTEMENTS + ["Inconnu"]
            departement = st.selectbox("Département", deps, index=deps.index(d["departement"]), key="dep" + k)
            zone = st.radio("Zone", ["urbaine", "rurale"], index=["urbaine", "rurale"].index(d["zone"]),
                            horizontal=True, key="zone" + k)
            offre = st.radio("Type d'offre", ["prépayé", "postpayé"],
                             index=["prépayé", "postpayé"].index(d["type_offre"]), horizontal=True, key="of" + k)
            age = st.number_input("Âge", 15, 100, int(round(d["age"])), key="age" + k)
            anciennete = st.number_input("Ancienneté (mois)", 0, 300, int(round(d["anciennete_mois"])), key="anc" + k)
        with c2:
            st.markdown("**Consommation mensuelle**")
            appels = st.number_input("Appels (minutes)", 0.0, 5000.0, float(round(d["appels_min"], 1)), key="ap" + k)
            data = st.number_input("Données (Mo)", 0.0, 100000.0, float(round(d["data_mo"])), step=100.0, key="da" + k)
            sms = st.number_input("SMS", 0, 2000, int(d["sms"]), key="sms" + k)
            depense = st.number_input("Dépense (FCFA)", 0, 500000, int(d["depense_fcfa"]), step=100, key="de" + k)
            recharges = st.number_input("Nombre de recharges", 0, 200, int(d["nb_recharges"]), key="re" + k)
        with c3:
            st.markdown("**Relation client**")
            mm = st.radio("Utilise le mobile money", ["oui", "non"], index=0 if d["mobile_money"] >= 0.5 else 1,
                          horizontal=True, key="mm" + k)
            reclam = st.number_input("Réclamations (3 derniers mois)", 0, 20, int(d["reclamations_3m"]), key="rc" + k)
            notes = ["Pas de réponse", "1", "2", "3", "4", "5"]
            idx_note = 0 if d["note_manquante"] == 1 else notes.index(str(int(round(d["note_reseau"]))))
            note = st.select_slider("Note donnée au réseau", notes, value=notes[idx_note], key="no" + k)
            variation = st.slider("Variation de consommation sur 3 mois (%)", -100.0, 100.0,
                                  float(round(d["variation_conso_pct"], 1)), 0.5, key="va" + k)
        envoye = st.form_submit_button("Calculer le risque", type="primary", width="stretch")

    if envoye:
        ligne = pd.DataFrame([{
            "departement": departement, "zone": zone, "type_offre": offre, "age": age,
            "appels_min": appels, "data_mo": data, "sms": sms, "depense_fcfa": depense,
            "nb_recharges": recharges, "mobile_money": 1 if mm == "oui" else 0,
            "reclamations_3m": reclam,
            "note_reseau": np.nan if note == "Pas de réponse" else float(note),
            "variation_conso_pct": variation, "anciennete_mois": anciennete,
            "note_manquante": 1 if note == "Pas de réponse" else 0,
        }])
        st.divider()
        afficher_resultat(ligne, SEUIL_DEFAUT)


# ---------------------------------------------------------------------------
# Page : Analyser un fichier
# ---------------------------------------------------------------------------
def page_fichier():
    st.title("📂 Analyser une liste d'abonnés")
    st.write("Importez un fichier CSV d'abonnés (au format brut NovaTel ou déjà nettoyé). "
             "La plateforme le nettoie, calcule le risque de chaque client et classe les clients "
             "à contacter en priorité.")
    with st.expander("Colonnes attendues dans le fichier"):
        st.write(", ".join(["id_client", "date_activation (ou anciennete_mois)"] +
                           [c for c in COLONNES_MODELE if c not in ("anciennete_mois", "note_manquante")]))

    c1, c2 = st.columns([2, 1])
    fichier = c1.file_uploader("Fichier CSV", type=["csv"])
    exemple = c2.button("Utiliser le fichier d'exemple (300 abonnés)", width="stretch")
    if exemple:
        st.session_state["source"] = "exemple"
    if fichier is not None:
        st.session_state["source"] = "import"

    source = st.session_state.get("source")
    if source is None:
        st.info("Importez un fichier ou cliquez sur « Utiliser le fichier d'exemple ».")
        return
    try:
        if source == "import" and fichier is not None:
            brut = pd.read_csv(fichier, sep=None, engine="python")
        else:
            brut = pd.read_csv(DOSSIER / "data" / "exemple_nouveaux_abonnes.csv")
    except Exception as err:
        st.error(f"Impossible de lire le fichier : {err}")
        return

    df = nettoyer(brut)
    manquantes = verifier_colonnes(df)
    if manquantes:
        st.error("Colonnes manquantes dans le fichier : " + ", ".join(manquantes))
        return
    if "id_client" not in df:
        df["id_client"] = [f"Client {i + 1}" for i in range(len(df))]

    seuil = st.slider("Seuil d'alerte (probabilité au-delà de laquelle un client est « à risque »)",
                      0.10, 0.80, float(SEUIL_DEFAUT), 0.01)
    df["probabilite"] = probas(df)
    df["niveau"] = [niveau_risque(p, seuil) for p in df["probabilite"]]

    # Raison principale de chaque client : la variable dont la valeur augmente le plus son risque
    # (même méthode que la page « Prédire », calculée pour tous les clients d'un coup)
    variables = [c for c in COLONNES_MODELE if c != "note_manquante"]
    effets = {}
    for c in variables:
        copie = df[COLONNES_MODELE].copy()
        copie[c] = TYPIQUES[c]
        if c == "note_reseau":
            copie["note_manquante"] = 0
        effets[c] = df["probabilite"].to_numpy() - probas(copie)
    effets = pd.DataFrame(effets)
    top = effets.idxmax(axis=1)
    raisons = []
    for i, c in enumerate(top):
        if df["niveau"].iat[i] == "Faible":
            raisons.append("—")
        elif c == "note_reseau" and df["note_manquante"].iat[i] == 1:
            raisons.append(f"{LIBELLES[c]} : pas de réponse")
        else:
            raisons.append(f"{LIBELLES[c]} : {formater(c, df[c].iat[i])}")
    df["raison_principale"] = raisons

    eleves = df[df["niveau"] == "Élevé"]
    c = st.columns(4)
    c[0].metric("Abonnés analysés", len(df))
    c[1].metric("Risque élevé", len(eleves), f"{len(eleves) / len(df):.0%} du fichier", delta_color="off")
    c[2].metric("Risque modéré", int((df["niveau"] == "Modéré").sum()))
    menace = eleves["depense_fcfa"].sum()
    c[3].metric("Chiffre d'affaires mensuel menacé", f"{menace:,.0f} FCFA".replace(",", " "))

    g1, g2 = st.columns(2)
    with g1:
        rep = df["niveau"].value_counts().reindex(["Élevé", "Modéré", "Faible"]).fillna(0)
        fig = px.pie(values=rep.values, names=rep.index, hole=0.5, color=rep.index,
                     color_discrete_map=COULEUR_NIVEAU, title="Répartition des niveaux de risque")
        st.plotly_chart(fig, width="stretch")
    with g2:
        fig = px.histogram(df, x="probabilite", nbins=30, title="Distribution des probabilités de départ",
                           color_discrete_sequence=[BLEU])
        fig.add_vline(x=seuil, line_color=ROUGE, line_dash="dash", annotation_text="seuil")
        fig.update_layout(xaxis_title="Probabilité de résiliation", yaxis_title="Nombre d'abonnés")
        st.plotly_chart(fig, width="stretch")

    st.subheader("Clients à contacter en priorité")
    filtre = st.multiselect("Niveaux affichés", ["Élevé", "Modéré", "Faible"], default=["Élevé", "Modéré"])
    tableau = df[df["niveau"].isin(filtre)].sort_values("probabilite", ascending=False)
    colonnes = ["id_client", "probabilite", "niveau", "raison_principale", "type_offre", "zone",
                "departement", "reclamations_3m", "variation_conso_pct", "depense_fcfa"]
    st.dataframe(tableau[colonnes], width="stretch", hide_index=True,
                 column_config={"probabilite": st.column_config.ProgressColumn(
                     "Probabilité", min_value=0, max_value=1, format="percent")})
    st.download_button("⬇️ Télécharger les résultats (CSV)",
                       df.sort_values("probabilite", ascending=False)[colonnes].to_csv(index=False).encode("utf-8"),
                       "predictions_resiliation.csv", "text/csv")

    if CIBLE in df and df[CIBLE].notna().any():
        connu = df[df[CIBLE].notna()]
        pred = (connu["probabilite"] >= seuil).astype(int)
        vrais = connu[CIBLE].astype(int)
        detectes = int(((pred == 1) & (vrais == 1)).sum())
        st.success(f"Ce fichier contient la vraie résiliation : exactitude {(pred == vrais).mean():.1%}, "
                   f"{detectes} départs détectés sur {int(vrais.sum())}.")


# ---------------------------------------------------------------------------
# Page : Tableau de bord
# ---------------------------------------------------------------------------
def taux_par(df, col):
    t = df.groupby(col)[CIBLE].agg(["mean", "size"]).reset_index()
    t["taux"] = t["mean"] * 100
    return t


def page_tableau():
    st.title("📊 Tableau de bord des résiliations")
    df = donnees.copy()
    f1, f2 = st.columns(2)
    zones = f1.multiselect("Zone", ["urbaine", "rurale"], default=["urbaine", "rurale"])
    offres = f2.multiselect("Type d'offre", ["prépayé", "postpayé"], default=["prépayé", "postpayé"])
    df = df[df["zone"].isin(zones) & df["type_offre"].isin(offres)]
    if df.empty:
        st.warning("Aucun abonné ne correspond aux filtres.")
        return

    c = st.columns(4)
    c[0].metric("Abonnés", f"{len(df):,}".replace(",", " "))
    c[1].metric("Taux de résiliation", f"{df[CIBLE].mean():.1%}")
    c[2].metric("Dépense médiane", f"{df['depense_fcfa'].median():,.0f} FCFA".replace(",", " "))
    c[3].metric("Ancienneté médiane", f"{df['anciennete_mois'].median():.0f} mois")
    global_ = df[CIBLE].mean() * 100

    def barres(col, titre, etiquettes=None):
        t = taux_par(df, col)
        if etiquettes:
            t[col] = t[col].map(etiquettes)
        fig = px.bar(t, x=col, y="taux", text=t["taux"].round(1).astype(str) + " %",
                     custom_data=["size"], title=titre, color_discrete_sequence=[BLEU])
        fig.update_traces(hovertemplate="%{x}<br>%{y:.1f} % de départs<br>%{customdata[0]} abonnés<extra></extra>")
        fig.add_hline(y=global_, line_dash="dash", line_color=ROUGE, annotation_text="moyenne")
        fig.update_layout(yaxis_title="% de résiliation", xaxis_title="", height=340)
        fig.update_xaxes(type="category")
        return fig

    a, b = st.columns(2)
    a.plotly_chart(barres("type_offre", "Par type d'offre"), width="stretch")
    b.plotly_chart(barres("zone", "Par zone"), width="stretch")
    a, b = st.columns(2)
    a.plotly_chart(barres("mobile_money", "Selon l'usage du mobile money", {0: "non", 1: "oui"}), width="stretch")
    rec = df.copy()
    rec["reclamations"] = rec["reclamations_3m"].clip(upper=3).map({0: "0", 1: "1", 2: "2", 3: "3 et +"})
    t = taux_par(rec, "reclamations")
    fig = px.bar(t, x="reclamations", y="taux", text=t["taux"].round(1).astype(str) + " %", custom_data=["size"],
                 title="Selon le nombre de réclamations", color_discrete_sequence=[ROUGE])
    fig.update_traces(hovertemplate="%{x} réclamation(s)<br>%{y:.1f} %<br>%{customdata[0]} abonnés<extra></extra>")
    fig.add_hline(y=global_, line_dash="dash", line_color=BLEU, annotation_text="moyenne")
    fig.update_layout(yaxis_title="% de résiliation", xaxis_title="Réclamations (3 mois)", height=340)
    fig.update_xaxes(type="category")
    b.plotly_chart(fig, width="stretch")

    t = taux_par(df, "departement").sort_values("taux")
    fig = px.bar(t, x="taux", y="departement", orientation="h", custom_data=["size"],
                 title="Taux de résiliation par département", color="taux", color_continuous_scale="Reds")
    fig.update_traces(hovertemplate="%{y}<br>%{x:.1f} %<br>%{customdata[0]} abonnés<extra></extra>")
    fig.update_layout(xaxis_title="% de résiliation", yaxis_title="", height=430, coloraxis_showscale=False)
    st.plotly_chart(fig, width="stretch")

    st.subheader("Ceux qui partent sont-ils différents ?")
    df["statut"] = df[CIBLE].map({0: "Resté", 1: "Parti"})
    couleurs = {"Resté": VERT, "Parti": ROUGE}
    a, b = st.columns(2)
    fig = px.box(df, x="statut", y="variation_conso_pct", color="statut", color_discrete_map=couleurs,
                 title="Variation de consommation sur 3 mois")
    fig.update_layout(showlegend=False, yaxis_title="Variation (%)", xaxis_title="")
    a.plotly_chart(fig, width="stretch")
    fig = px.histogram(df, x="anciennete_mois", color="statut", barmode="overlay", histnorm="percent",
                       nbins=40, color_discrete_map=couleurs, title="Ancienneté des abonnés")
    fig.update_layout(xaxis_title="Ancienneté (mois)", yaxis_title="% des abonnés")
    b.plotly_chart(fig, width="stretch")
    st.caption("À retenir : ceux qui partent ont une consommation en baisse et sont plus récents. "
               "Attention, une corrélation n'est pas une causalité : par exemple, le mobile money est "
               "surtout utilisé en ville, où l'on résilie déjà moins.")


# ---------------------------------------------------------------------------
# Page : Performance du modèle
# ---------------------------------------------------------------------------
def page_performance():
    st.title("🎯 Performance du modèle")
    st.markdown(f"Le modèle a été entraîné sur **{R['nb_train']}** abonnés et évalué sur **{R['nb_test']}** "
                "abonnés de test qu'il n'avait jamais vus.")

    st.subheader("1. Comparaison de 5 modèles (validation croisée, 5 découpages)")
    comp = pd.DataFrame(R["comparaison_cv"]).set_index("modele")
    comp = comp[["auc", "exactitude", "precision", "rappel", "f1"]].sort_values("auc", ascending=False)
    a, b = st.columns([1.2, 1])
    a.dataframe(comp.style.format("{:.3f}").highlight_max(axis=0, color="#cfe8e3"), width="stretch")
    fig = go.Figure()
    for nom, r in R["roc"].items():
        fig.add_trace(go.Scatter(x=r["fpr"], y=r["tpr"], mode="lines", name=nom,
                                 line=dict(width=4 if nom == R["modele_retenu"] else 1.5)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="grey"),
                             name="Hasard"))
    fig.update_layout(title="Courbes ROC sur le test", xaxis_title="Taux de fausses alertes",
                      yaxis_title="Taux de départs détectés", height=380, legend=dict(font=dict(size=10)))
    b.plotly_chart(fig, width="stretch")
    st.caption(f"Modèle retenu : **{R['modele_retenu']}** — meilleure AUC, et c'est un modèle « boîte "
               "blanche » dont on peut expliquer chaque décision. L'AUC mesure la capacité à classer un "
               "client qui part au-dessus d'un client qui reste (0,5 = hasard, 1 = parfait).")

    st.subheader("2. Choisir le seuil de décision")
    st.write("Le modèle donne une probabilité. Le seuil décide à partir de quand on alerte : un seuil bas "
             "détecte plus de départs mais crée plus de fausses alertes.")
    y = np.array(R["test_y"])
    p = np.array(R["test_proba"])
    seuil = st.slider("Seuil", 0.05, 0.90, float(SEUIL_DEFAUT), 0.01)
    pred = (p >= seuil).astype(int)
    vp, fp = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
    fn, vn = int(((pred == 0) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    c = st.columns(4)
    c[0].metric("Exactitude", f"{(vp + vn) / len(y):.1%}",
                f"{(vp + vn) / len(y) - R['exactitude_modele_paresseux']:+.1%} vs modèle paresseux")
    c[1].metric("Départs détectés (rappel)", f"{vp / (vp + fn):.0%}", f"{vp} sur {vp + fn}", delta_color="off")
    c[2].metric("Fiabilité des alertes (précision)", f"{vp / max(vp + fp, 1):.0%}")
    c[3].metric("Fausses alertes", fp)
    a, b = st.columns(2)
    mat = np.array([[vn, fp], [fn, vp]])
    fig = px.imshow(mat, text_auto=True, color_continuous_scale="Blues",
                    x=["Prédit : reste", "Prédit : part"], y=["Réel : reste", "Réel : part"],
                    title="Matrice de confusion (test)")
    fig.update_layout(coloraxis_showscale=False, height=360)
    a.plotly_chart(fig, width="stretch")
    b.info(f"Un modèle « paresseux » qui répond toujours « reste » obtient déjà "
           f"**{R['exactitude_modele_paresseux']:.1%}** d'exactitude, sans détecter aucun départ. "
           "C'est pourquoi on regarde surtout l'**AUC** et le **rappel**, pas seulement l'exactitude.")

    st.subheader("3. Impact financier pour l'opérateur")
    st.write("Combien NovaTel gagne-t-il en contactant les clients signalés ? (calcul sur les abonnés de test)")
    k = st.columns(3)
    cout = k[0].number_input("Coût d'une action de fidélisation (FCFA)", 0, 50000, 1500, 100)
    succes = k[1].slider("Part des clients contactés qui restent grâce à l'action", 0, 100, 30) / 100
    mois = k[2].number_input("Mois de revenus préservés par client retenu", 1, 36, 12)
    revenu = donnees.loc[donnees[CIBLE] == 1, "depense_fcfa"].median()
    seuils = np.round(np.arange(0.05, 0.91, 0.01), 2)
    gains = []
    for s in seuils:
        pr = p >= s
        gains.append(((pr & (y == 1)).sum() * succes * revenu * mois) - pr.sum() * cout)
    gains = np.array(gains)
    meilleur = seuils[int(np.argmax(gains))]
    fig = px.line(x=seuils, y=gains, title="Gain net estimé selon le seuil",
                  labels={"x": "Seuil", "y": "Gain net (FCFA)"})
    fig.add_vline(x=seuil, line_dash="dash", line_color=BLEU, annotation_text="seuil choisi")
    fig.add_vline(x=meilleur, line_dash="dot", line_color=VERT, annotation_text="meilleur gain")
    st.plotly_chart(fig, width="stretch")
    gain_actuel = gains[int(np.argmin(np.abs(seuils - seuil)))]
    st.markdown(f"Avec le seuil **{seuil:.2f}**, gain net estimé : **{gain_actuel:,.0f} FCFA** sur "
                f"{len(y)} abonnés. Le seuil le plus rentable avec ces hypothèses est **{meilleur:.2f}**. "
                f"(Revenu mensuel médian d'un client qui part : {revenu:,.0f} FCFA.)".replace(",", " "))


# ---------------------------------------------------------------------------
# Page : Simulation « Et si ? »
# ---------------------------------------------------------------------------
def page_simulation():
    st.title("🧪 Simulation « Et si ? »")
    st.write("Choisissez un client à risque, modifiez sa situation, et observez comment son risque "
             "de départ évolue.")
    df = donnees.copy()
    df["probabilite"] = probas(df)
    risques = df[df[CIBLE] == 0].sort_values("probabilite", ascending=False).head(60)
    choix = st.selectbox("Client (parmi les abonnés encore présents les plus à risque)",
                         risques["id_client"],
                         format_func=lambda i: f"{i} — risque {risques.set_index('id_client').loc[i, 'probabilite']:.0%}")
    client = df[df["id_client"] == choix].iloc[[0]][COLONNES_MODELE].reset_index(drop=True)
    avant = probas(client)[0]
    c = client.iloc[0]

    a, b = st.columns(2)
    with a:
        st.markdown("**Situation actuelle**")
        st.write(f"Offre : {c['type_offre']} — zone {c['zone']} — {c['departement']}")
        st.write(f"Réclamations : {int(c['reclamations_3m'])} — variation de consommation : "
                 f"{c['variation_conso_pct']:+.1f} % — note réseau : "
                 f"{'pas de réponse' if c['note_manquante'] == 1 else int(c['note_reseau'])}")
        st.write(f"Mobile money : {'oui' if c['mobile_money'] == 1 else 'non'} — ancienneté : "
                 f"{c['anciennete_mois']:.0f} mois")
    with b:
        st.markdown("**Et si…**")
        k = str(choix)
        reclam = st.slider("…ses réclamations étaient résolues (nombre restant)", 0,
                           max(int(c["reclamations_3m"]), 1), int(c["reclamations_3m"]), key="r" + k)
        variation = st.slider("…sa consommation évoluait de (%)", -60.0, 40.0,
                              float(np.clip(c["variation_conso_pct"], -60, 40)), 1.0, key="v" + k)
        note_init = 3 if c["note_manquante"] == 1 else int(c["note_reseau"])
        note = st.slider("…sa note du réseau devenait", 1, 5, note_init, key="n" + k)
        offre = st.radio("…il passait en offre", ["prépayé", "postpayé"],
                         index=["prépayé", "postpayé"].index(c["type_offre"]), horizontal=True, key="o" + k)
        mm = st.radio("…il utilisait le mobile money", ["non", "oui"], index=int(c["mobile_money"]),
                      horizontal=True, key="m" + k)

    modifie = client.copy()
    modifie["reclamations_3m"] = reclam
    modifie["variation_conso_pct"] = variation
    note_changee = note != note_init or c["note_manquante"] == 0
    if note_changee:
        modifie["note_reseau"] = note
        modifie["note_manquante"] = 0
    modifie["type_offre"] = offre
    modifie["mobile_money"] = 1 if mm == "oui" else 0
    apres = probas(modifie)[0]

    m = st.columns(3)
    m[0].metric("Risque actuel", f"{avant:.0%}")
    m[1].metric("Risque après changements", f"{apres:.0%}", f"{(apres - avant) * 100:+.1f} points",
                delta_color="inverse")
    m[2].metric("Niveau", niveau_risque(apres, SEUIL_DEFAUT))
    fig = go.Figure(go.Bar(x=["Avant", "Après"], y=[avant * 100, apres * 100],
                           marker_color=[COULEUR_NIVEAU[niveau_risque(avant, SEUIL_DEFAUT)],
                                         COULEUR_NIVEAU[niveau_risque(apres, SEUIL_DEFAUT)]],
                           text=[f"{avant:.0%}", f"{apres:.0%}"], textposition="outside"))
    fig.add_hline(y=SEUIL_DEFAUT * 100, line_dash="dash", line_color=ROUGE, annotation_text="seuil d'alerte")
    fig.update_layout(yaxis_title="Probabilité de départ (%)", yaxis_range=[0, 112], height=330)
    st.plotly_chart(fig, width="stretch")
    st.warning("⚠️ Cette simulation montre ce que le modèle a appris des données (des corrélations). "
               "Elle aide à choisir quoi essayer, mais seule une vraie expérience (tester une offre sur un "
               "groupe tiré au hasard) peut prouver qu'une action fait rester les clients.")


# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------
pages = st.navigation([
    st.Page(page_accueil, title="Accueil", icon="🏠", default=True),
    st.Page(page_prediction, title="Prédire un abonné", icon="🔮", url_path="prediction"),
    st.Page(page_fichier, title="Analyser un fichier", icon="📂", url_path="fichier"),
    st.Page(page_tableau, title="Tableau de bord", icon="📊", url_path="tableau"),
    st.Page(page_performance, title="Performance du modèle", icon="🎯", url_path="performance"),
    st.Page(page_simulation, title="Simulation « Et si ? »", icon="🧪", url_path="simulation"),
])
with st.sidebar:
    st.caption(f"Modèle : {R['modele_retenu']} · seuil {SEUIL_DEFAUT:.0%}")
    st.caption("Projet — Introduction à l'intelligence artificielle")
pages.run()
