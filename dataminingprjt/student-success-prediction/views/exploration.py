"""Page 2 : analyse exploratoire."""
import streamlit as st

from src import eda
from src.config import BASE_NUMERIC, CATEGORICAL, LABELS, TARGET
from views.common import chart, get_data, num, pct


def render():
    df = get_data()
    st.title("Exploration des données")
    data_tab, dist_tab, factor_tab, corr_tab, outlier_tab = st.tabs(
        ["Données", "Distributions", "Taux d'échec", "Corrélations", "Valeurs atypiques"])

    with data_tab:
        cols = st.columns(4)
        cols[0].metric("Lignes", len(df))
        cols[1].metric("Colonnes d'origine", df.shape[1] - 1)
        cols[2].metric("Valeurs manquantes", int(df.isna().sum().sum()))
        cols[3].metric("Doublons", int(df.duplicated().sum()))
        choice = st.segmented_control("Élèves affichés", ["Tous", "Réussite", "Échec"], default="Tous")
        shown = df if choice in (None, "Tous") else df[df[TARGET] == int(choice == "Réussite")]
        st.dataframe(shown, height=300)
        st.subheader("Statistiques descriptives")
        st.dataframe(df.describe().T.rename(columns={
            "count": "Effectif", "mean": "Moyenne", "std": "Écart-type", "min": "Min",
            "50%": "Médiane", "max": "Max"}).round(2))
        with st.expander("Types et signification des variables"):
            st.dataframe(eda.variable_summary(df))

    with dist_tab:
        options = ["G1", "G2", "G3", "absences"] + [c for c in BASE_NUMERIC if c != "absences"]
        col = st.selectbox("Variable", options, format_func=LABELS.get, key="dist_col")
        chart(eda.fig_distribution(df, col), "dist")
        chart(eda.fig_box(df, col), "box")
        means = df.groupby(TARGET)[col].mean()
        st.write(f"Moyenne : **{num(means[1])}** chez les élèves en réussite, "
                 f"**{num(means[0])}** chez les élèves en échec.")

    with factor_tab:
        options = ["failures", "higher", "studytime", "schoolsup", "internet", "famsup"]
        options += [c for c in CATEGORICAL + BASE_NUMERIC if c not in options + ["absences"]]
        col = st.selectbox("Variable", options, format_func=LABELS.get, key="rate_col")
        chart(eda.fig_fail_rate(df, col), "rate")
        table = eda.fail_rate_by(df, col)
        reliable = table[table["effectif"] >= 20]
        top, low = reliable.loc[reliable["taux_echec"].idxmax()], reliable.loc[reliable["taux_echec"].idxmin()]
        st.write(f"Parmi les modalités d'au moins 20 élèves, le taux d'échec va de **{pct(low['taux_echec'])}** "
                 f"({low['modalite']}) à **{pct(top['taux_echec'])}** ({top['modalite']}).")
        st.caption("Un écart entre groupes est une association, pas la preuve d'une cause. "
                   "Les très petits effectifs sont à lire avec prudence.")

    with corr_tab:
        chart(eda.fig_target_correlation(df), "target_corr")
        corr = eda.correlation_matrix(df)
        st.write(f"Les notes sont très liées entre elles : G1 et G3 ont une corrélation de "
                 f"**{num(corr.loc['G1', 'G3'])}**, G2 et G3 de **{num(corr.loc['G2', 'G3'])}**. "
                 "La note finale G3 définit la cible : elle est donc exclue des modèles.")
        chart(eda.fig_correlation(df), "corr")

    with outlier_tab:
        table = eda.outlier_table(df)
        st.dataframe(table, hide_index=True)
        zeros = int((df["G3"] == 0).sum())
        st.write(f"**{zeros} élèves** ont une note finale de 0, probablement par abandon ou absence à l'examen. "
                 "Ce sont précisément des élèves à repérer : ils sont conservés.")
        st.write("Les absences élevées sont plausibles (maximum observé : "
                 f"{df['absences'].max()}, maximum prévu par la source : 93). Elles sont aussi conservées.")
        chart(eda.fig_box(df, "absences"), "outlier_box")
