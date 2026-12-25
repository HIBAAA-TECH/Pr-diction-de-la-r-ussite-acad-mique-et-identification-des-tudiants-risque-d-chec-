"""Page 6 : prédiction pour un élève."""
import plotly.graph_objects as go
import streamlit as st

from src.config import CATEGORICAL, COLOR_SUCCESS, DOMAINS, LABELS, VALUE_LABELS, value_label
from src.eda import style
from src.prediction import ModelError, predict_student
from views.common import chart, get_artifacts, num, pct

MAIN = ["G1", "failures", "absences", "studytime", "age", "higher", "schoolsup", "goout", "internet"]
SCALES = {"goout": "1 = très rares, 5 = très fréquentes", "freetime": "1 = très peu, 5 = beaucoup",
          "famrel": "1 = très mauvaises, 5 = excellentes", "health": "1 = très mauvais, 5 = très bon",
          "Dalc": "1 = très faible, 5 = très élevé", "Walc": "1 = très faible, 5 = très élevé"}
RISK_BOX = {"Faible": st.success, "Modéré": st.warning, "Élevé": st.error}


def field(col: str, reference: dict):
    """Champ de saisie adapté au type de la variable, prérempli avec la valeur typique."""
    default = reference[col]
    if col in CATEGORICAL:
        options = list(VALUE_LABELS[col])
        return st.selectbox(LABELS[col], options, index=options.index(default),
                            format_func=lambda v: value_label(col, v), key=f"in_{col}")
    low, high = DOMAINS[col]
    if col in VALUE_LABELS:
        options = list(range(low, high + 1))
        return st.selectbox(LABELS[col], options, index=options.index(int(default)),
                            format_func=lambda v: value_label(col, v), key=f"in_{col}")
    if col in SCALES:
        return st.slider(LABELS[col], low, high, int(default), help=SCALES[col], key=f"in_{col}")
    return st.number_input(LABELS[col], low, high, int(default), step=1, key=f"in_{col}",
                           help=f"Entre {low} et {high}")


def fig_factors(table) -> go.Figure:
    data = table.iloc[::-1]
    fig = go.Figure(go.Bar(
        x=data["effet"] * 100, orientation="h",
        y=[f"{LABELS[v]} : {val}" for v, val in zip(data["variable"], data["valeur"])],
        marker_color=[COLOR_SUCCESS if e > 0 else "#dc3c3d" for e in data["effet"]],
        text=[f"{e * 100:+.1f}".replace(".", ",") for e in data["effet"]], textposition="outside", cliponaxis=False,
        customdata=data["reference"],
        hovertemplate="%{y}<br>Valeur typique : %{customdata}<br>Effet : %{x:.1f} points<extra></extra>"))
    fig.update_layout(title="Facteurs associés au résultat",
                      xaxis_title="Effet sur la probabilité de réussite (points)")
    fig = style(fig, 110 + 45 * len(data))
    peak = float(data["effet"].abs().max() * 100) * 1.35
    fig.update_xaxes(range=[-peak, peak], zeroline=True, zerolinecolor="#c2c2c2")
    return fig


def render():
    bundle, cluster, _ = get_artifacts()
    reference, columns = bundle["reference"], bundle["columns"]
    st.title("Prédiction individuelle")
    st.write("Renseignez le profil d'un élève après la 1re période. "
             "Les champs sont préremplis avec les valeurs typiques du dataset.")

    student = {}
    with st.form("student"):
        cols = st.columns(3)
        for i, col in enumerate(MAIN):
            with cols[i % 3]:
                student[col] = field(col, reference)
        with st.expander("Autres caractéristiques (facultatif)"):
            cols = st.columns(3)
            for i, col in enumerate(c for c in columns if c not in MAIN):
                with cols[i % 3]:
                    student[col] = field(col, reference)
        submitted = st.form_submit_button("Prédire", type="primary")
    if not submitted:
        return

    try:
        result = predict_student(student, bundle, cluster)
    except ModelError as exc:
        st.error(str(exc))
        return

    st.subheader("Résultat")
    cols = st.columns(3)
    cols[0].metric("Prédiction", "Réussite" if result["prediction"] == 1 else "Risque d'échec")
    cols[1].metric("Probabilité estimée de réussite", pct(result["p_success"]))
    cols[2].metric("Niveau de risque", result["risk"])
    RISK_BOX[result["risk"]](
        f"Probabilité d'échec : **{pct(1 - result['p_success'])}**. Le modèle lance une alerte à partir de "
        f"**{pct(result['threshold'], 0)}**, un seuil volontairement bas pour manquer le moins d'élèves possible. "
        "Un élève peut donc être signalé même si sa réussite reste plus probable que son échec.")
    st.write(f"Groupe K-Means le plus proche : **{result['cluster']}**.")
    st.caption("Ce groupe résume surtout les habitudes (sorties, alcool, absences, temps d'étude). Il peut différer du "
               "niveau de risque, qui vient du modèle de classification et fait foi ici.")

    left, right = st.columns([3, 2], gap="large")
    with left:
        factors = result["factors"]
        factors = factors[factors["effet"].abs() >= 0.001].head(6)
        if factors.empty:
            st.info("Ce profil correspond aux valeurs typiques : aucun facteur ne se détache.")
        else:
            chart(fig_factors(factors), "factors")
            st.caption("Chaque barre compare l'élève à la valeur typique, une variable à la fois. "
                       "Ce sont des associations apprises par le modèle, pas des causes.")
    with right:
        st.subheader("Recommandations")
        for tip in result["recommendations"]:
            st.markdown(f"- {tip}")
        st.caption("Ces conseils suivent des règles pédagogiques fixées dans le code. "
                   "La décision revient toujours à l'équipe éducative.")
