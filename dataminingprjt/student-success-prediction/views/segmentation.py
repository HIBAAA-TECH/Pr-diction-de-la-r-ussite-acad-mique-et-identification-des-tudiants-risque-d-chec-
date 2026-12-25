"""Page 5 : segmentation K-Means."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.clustering import CLUSTER_FEATURES, project_2d
from src.config import LABELS, SERIES
from src.eda import DIVERGING, fig_line, style
from views.common import chart, get_artifacts, get_data, num, pct

ADVICE = {
    "Réguliers et performants": "Maintenir la dynamique, proposer des approfondissements ou du tutorat entre élèves.",
    "Moyens, très tournés vers les sorties": "Aider à organiser le temps de travail et surveiller l'assiduité.",
    "En difficulté académique": "Priorité d'accompagnement : remise à niveau et suivi individuel.",
}


def render():
    df = get_data()
    _, cluster, results = get_artifacts()
    info = results["clustering"]
    k_table, k = pd.DataFrame(info["k_table"]), info["k"]
    names = cluster["names"]
    labels = pd.Series(cluster["model"].predict(df[CLUSTER_FEATURES]), index=df.index).map(names)
    profiles = pd.DataFrame(info["profils"]).set_index("nom").sort_values("taux_echec")
    order = list(profiles.index)
    colors = {name: SERIES[i % len(SERIES)] for i, name in enumerate(order)}

    st.title("Segmentation des élèves")
    st.write("K-Means regroupe les élèves qui se ressemblent, **sans connaître leur résultat final**. "
             "Variables utilisées : " + ", ".join(LABELS[c].lower() for c in CLUSTER_FEATURES) + ".")

    st.subheader("Profils obtenus")
    for col, name in zip(st.columns(len(order)), order):
        row = profiles.loc[name]
        with col.container(border=True):
            st.markdown(f"**{name}**")
            st.metric("Taux d'échec observé", pct(row["taux_echec"]))
            st.write(f"{int(row['effectif'])} élèves. G1 moyenne : {num(row['G1'], 1)} / 20, "
                     f"absences : {num(row['absences'], 1)}.")
            st.caption(ADVICE.get(name, ""))

    points, variance = project_2d(cluster["model"], df)
    points["Profil"] = labels
    points["G1"], points["absences"] = df["G1"], df["absences"]
    fig = px.scatter(points, x="axe1", y="axe2", color="Profil", symbol="Profil", color_discrete_map=colors,
                     category_orders={"Profil": order}, hover_data={"G1": True, "absences": True,
                                                                    "axe1": False, "axe2": False})
    fig.update_traces(marker=dict(size=9, opacity=0.8, line=dict(color="white", width=1)))
    fig.update_layout(title="Élèves projetés sur deux axes (ACP)",
                      xaxis_title=f"Axe 1 ({pct(variance[0], 0)} de la variance)",
                      yaxis_title=f"Axe 2 ({pct(variance[1], 0)} de la variance)")
    chart(style(fig, 480), "clusters")
    st.caption(f"Ces deux axes ne résument que {pct(sum(variance), 0)} de l'information : "
               "des groupes distincts peuvent s'y chevaucher.")

    st.subheader("Ce qui distingue les groupes")
    mean, std = df[CLUSTER_FEATURES].mean(), df[CLUSTER_FEATURES].std()
    z = (profiles[CLUSTER_FEATURES] - mean) / std
    limit = float(z.abs().max().max())
    heat = go.Figure(go.Heatmap(
        z=z.to_numpy(), x=[LABELS[c] for c in CLUSTER_FEATURES], y=order, zmin=-limit, zmax=limit,
        colorscale=[[0, DIVERGING[2][1]], [0.5, DIVERGING[1][1]], [1, DIVERGING[0][1]]], xgap=2, ygap=2,
        text=profiles[CLUSTER_FEATURES].round(1).to_numpy(), texttemplate="%{text}",
        colorbar_title="Écart", hovertemplate="%{y}<br>%{x} : %{text}<extra></extra>"))
    heat.update_layout(title="Moyenne par groupe (rouge : au-dessus de l'ensemble, bleu : en dessous)")
    heat = style(heat, 320)
    heat.update_yaxes(autorange="reversed")
    chart(heat, "heat")

    st.subheader("Choix du nombre de groupes")
    cols = st.columns(2)
    with cols[0]:
        chart(fig_line(k_table, "inertie", "Méthode du coude", "Inertie", k), "elbow")
    with cols[1]:
        chart(fig_line(k_table, "silhouette", "Score de silhouette", "Silhouette", k), "silhouette")
    st.dataframe(k_table.rename(columns={"inertie": "Inertie", "silhouette": "Silhouette", "stabilite": "Stabilité"})
                 .set_index("k").style.format("{:.3f}", decimal=","))
    row = k_table.set_index("k").loc[k]
    st.write(f"Le coude est peu marqué (repère géométrique : k = {info['k_coude']}). Nous retenons **k = {k}** : "
             f"sa silhouette ({num(row['silhouette'], 3)}) est proche de la meilleure et ses groupes sont stables "
             f"d'un échantillon à l'autre (stabilité {num(row['stabilite'])} sur 1).")
    st.info("La silhouette reste faible (1 = groupes parfaitement séparés). Les profils sont des tendances utiles, "
            "pas des catégories étanches.")
