"""Analyse exploratoire : tableaux et graphiques interactifs (Plotly)."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.config import (
    BASE_NUMERIC, CLASS_COLORS, CLASS_NAMES, COLOR_SUCCESS, LABELS, SERIES, TARGET, value_label,
)

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
DIVERGING = [[0, "#dc3c3d"], [0.5, "#efefef"], [1, "#257de0"]]
ALL_NUMERIC = BASE_NUMERIC + ["G1", "G2", "G3"]


def style(fig: go.Figure, height=380) -> go.Figure:
    """Habillage commun : fond blanc, grille discrète, texte lisible."""
    fig.update_layout(
        height=height, template="plotly_white", bargap=0.15, bargroupgap=0.05,
        font=dict(family="system-ui, 'Segoe UI', sans-serif", color=MUTED, size=13),
        title_font=dict(color=INK, size=16), margin=dict(l=10, r=20, t=55, b=10),
        legend=dict(orientation="h", y=1.0, yanchor="bottom", x=1, xanchor="right", title_text=""),
        separators=", ",
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True)
    return fig


# --- Tableaux ---------------------------------------------------------------
def variable_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Type, valeurs manquantes et nombre de valeurs distinctes."""
    return pd.DataFrame({
        "Signification": [LABELS.get(c, c) for c in df.columns],
        "Type": ["Quantitative / ordinale" if pd.api.types.is_numeric_dtype(df[c]) else "Nominale"
                 for c in df.columns],
        "Manquantes": df.isna().sum().to_numpy(),
        "Valeurs distinctes": df.nunique().to_numpy(),
    }, index=pd.Index(df.columns, name="Variable"))


def outlier_table(df: pd.DataFrame) -> pd.DataFrame:
    """Valeurs hors de [Q1 - 1,5 IQR ; Q3 + 1,5 IQR]."""
    rows = []
    for col in ["age", "absences", "G1", "G2", "G3"]:
        q1, q3 = df[col].quantile([0.25, 0.75])
        low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        rows.append({"Variable": LABELS[col], "Borne basse": low, "Borne haute": high,
                     "Valeurs atypiques": int((~df[col].between(low, high)).sum()),
                     "Minimum": df[col].min(), "Maximum": df[col].max()})
    return pd.DataFrame(rows)


def fail_rate_by(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Taux d'échec et effectif pour chaque modalité."""
    out = df.groupby(col)[TARGET].agg(taux_echec=lambda s: 1 - s.mean(), effectif="size").reset_index()
    out["modalite"] = [value_label(col, v) for v in out[col]]
    return out


# --- Graphiques -------------------------------------------------------------
def fig_target(df: pd.DataFrame) -> go.Figure:
    counts = df[TARGET].map(CLASS_NAMES).value_counts().reindex(["Réussite", "Échec"])
    fig = go.Figure(go.Bar(
        x=counts.to_numpy(), y=counts.index, orientation="h", width=0.5,
        marker_color=[CLASS_COLORS[c] for c in counts.index],
        text=[f"{n} ({n / len(df):.1%})".replace(".", ",") for n in counts], textposition="auto",
        hovertemplate="%{y} : %{x} élèves<extra></extra>"))
    fig.update_layout(title="Répartition des résultats", xaxis_title="Nombre d'élèves")
    fig.update_yaxes(autorange="reversed")
    return style(fig, 260)


def fig_distribution(df: pd.DataFrame, col: str) -> go.Figure:
    """Distribution d'une variable numérique, séparée par résultat."""
    data = df.assign(Résultat=df[TARGET].map(CLASS_NAMES))
    fig = px.histogram(data, x=col, color="Résultat", color_discrete_map=CLASS_COLORS,
                       category_orders={"Résultat": ["Réussite", "Échec"]},
                       nbins=int(min(df[col].nunique() * 2, 40)), labels={col: LABELS[col]})
    fig.update_traces(marker_line=dict(color="white", width=2))
    fig.update_layout(title=f"Distribution : {LABELS[col]}", yaxis_title="Nombre d'élèves")
    return style(fig)


def fig_box(df: pd.DataFrame, col: str) -> go.Figure:
    data = df.assign(Résultat=df[TARGET].map(CLASS_NAMES))
    fig = px.box(data, x=col, y="Résultat", color="Résultat", color_discrete_map=CLASS_COLORS,
                 category_orders={"Résultat": ["Réussite", "Échec"]}, labels={col: LABELS[col]})
    fig.update_layout(title=f"{LABELS[col]} selon le résultat", showlegend=False, yaxis_title="")
    return style(fig, 300)


def fig_fail_rate(df: pd.DataFrame, col: str) -> go.Figure:
    """Taux d'échec par modalité, avec la moyenne générale en repère."""
    data = fail_rate_by(df, col)
    mean = 1 - df[TARGET].mean()
    fig = go.Figure(go.Bar(
        x=data["modalite"], y=data["taux_echec"], marker_color=CLASS_COLORS["Échec"],
        width=0.5, customdata=data["effectif"],
        text=[f"{r:.0%}<br>n = {n}" for r, n in zip(data["taux_echec"], data["effectif"])],
        textposition="outside", cliponaxis=False,
        hovertemplate="%{x}<br>Taux d'échec : %{y:.1%}<br>%{customdata} élèves<extra></extra>"))
    fig.add_hline(y=mean, line=dict(color=MUTED, dash="dot", width=1),
                  annotation_text=f"Moyenne {mean:.1%}".replace(".", ","), annotation_position="top right")
    fig.update_layout(title=f"Taux d'échec : {LABELS[col]}", yaxis_title="Taux d'échec")
    fig.update_yaxes(tickformat=".0%", range=[0, max(data["taux_echec"].max(), mean) * 1.3])
    fig.update_xaxes(type="category")
    return style(fig)


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Spearman : adaptée aux variables ordinales et aux valeurs extrêmes."""
    return df[ALL_NUMERIC + [TARGET]].corr(method="spearman")


def fig_correlation(df: pd.DataFrame) -> go.Figure:
    corr = correlation_matrix(df)
    names = [LABELS[c] for c in corr.columns]
    fig = go.Figure(go.Heatmap(
        z=corr.to_numpy(), x=names, y=names, zmin=-1, zmax=1, colorscale=DIVERGING, xgap=2, ygap=2,
        text=corr.round(2).to_numpy(), texttemplate="%{text}", textfont_size=10,
        hovertemplate="%{y} × %{x}<br>Corrélation : %{z:.2f}<extra></extra>"))
    fig.update_layout(title="Corrélations de Spearman")
    fig = style(fig, 720)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(tickangle=-45)
    return fig


def fig_target_correlation(df: pd.DataFrame) -> go.Figure:
    """Lien de chaque variable numérique avec la réussite."""
    corr = correlation_matrix(df)[TARGET].drop([TARGET, "G3"]).sort_values()
    fig = go.Figure(go.Bar(
        x=corr.to_numpy(), y=[LABELS[c] for c in corr.index], orientation="h",
        marker_color=["#dc3c3d" if v < 0 else COLOR_SUCCESS for v in corr],
        text=[f"{v:+.2f}".replace(".", ",") for v in corr], textposition="outside", cliponaxis=False,
        hovertemplate="%{y} : %{x:.2f}<extra></extra>"))
    fig.update_layout(title="Corrélation avec la réussite", xaxis_title="Coefficient de Spearman")
    fig = style(fig, 480)
    fig.update_xaxes(range=[corr.min() - 0.12, corr.max() + 0.12])
    return fig


def fig_grouped_scores(rows: pd.DataFrame, metric: str, title: str, ytitle: str) -> go.Figure:
    """Barres groupées : une métrique, par modèle et par variante."""
    fig = go.Figure()
    for i, variant in enumerate(rows["variante"].unique()):
        part = rows[rows["variante"] == variant]
        fig.add_bar(name=variant, x=part["modele"], y=part[metric], marker_color=SERIES[i],
                    text=[f"{v:.2f}".replace(".", ",") for v in part[metric]], textposition="outside", cliponaxis=False,
                    hovertemplate=f"%{{x}}<br>{variant} : %{{y:.3f}}<extra></extra>")
    fig.update_layout(title=title, yaxis_title=ytitle, barmode="group")
    fig.update_yaxes(range=[0, 1])
    return style(fig, 400)


def fig_confusion(matrix, title: str) -> go.Figure:
    """Matrice de confusion : réalité en lignes, prédiction en colonnes."""
    names = ["Échec", "Réussite"]
    peak = max(max(row) for row in matrix)
    fig = go.Figure(go.Heatmap(z=matrix, x=names, y=names, zmin=0, zmax=peak, showscale=False,
                               colorscale=[[0, "#eef5fe"], [1, "#1757ac"]], xgap=3, ygap=3,
                               hovertemplate="Réel : %{y}<br>Prédit : %{x}<br>%{z} élèves<extra></extra>"))
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            fig.add_annotation(x=names[j], y=names[i], text=f"<b>{value}</b>", showarrow=False,
                               font=dict(size=20, color="white" if value > peak * 0.5 else INK))
    fig.update_layout(title=title, xaxis_title="Prédiction", yaxis_title="Réalité")
    fig = style(fig, 300)
    fig.update_yaxes(autorange="reversed")
    return fig


def fig_importance(table: pd.DataFrame, top=12) -> go.Figure:
    data = table.head(top).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=data["importance"], y=[LABELS[v] for v in data["variable"]], orientation="h",
        marker_color=COLOR_SUCCESS, text=[f"{v:.3f}".replace(".", ",") for v in data["importance"]],
        textposition="outside", cliponaxis=False, hovertemplate="%{y} : %{x:.4f}<extra></extra>"))
    fig.update_layout(title="Variables les plus utiles au modèle", xaxis_title="Baisse de l'aire ROC")
    fig = style(fig, 440)
    fig.update_xaxes(range=[min(0, data["importance"].min()), data["importance"].max() * 1.15])
    return fig


def fig_line(table: pd.DataFrame, y: str, title: str, ytitle: str, chosen_k: int) -> go.Figure:
    """Courbe par nombre de groupes, avec la valeur retenue."""
    fig = go.Figure(go.Scatter(x=table["k"], y=table[y], mode="lines+markers",
                               line=dict(color=COLOR_SUCCESS, width=2), marker_size=9,
                               hovertemplate="k = %{x}<br>%{y:.3f}<extra></extra>"))
    fig.add_vline(x=chosen_k, line=dict(color=MUTED, dash="dot", width=1),
                  annotation_text=f"k = {chosen_k} retenu")
    fig.update_layout(title=title, xaxis_title="Nombre de groupes (k)", yaxis_title=ytitle, showlegend=False)
    fig = style(fig, 340)
    fig.update_xaxes(dtick=1)
    return fig
