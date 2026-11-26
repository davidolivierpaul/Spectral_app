"""
Visualisations interactives Plotly.

Superposition de spectres, heatmaps, scores/loadings PCA, résultats de modèles.
"""

from typing import List, Optional, Sequence

import numpy as np
import plotly.graph_objects as go

import config


def spectra_plot(
    X: np.ndarray,
    wavenumbers: np.ndarray,
    sample_ids: Optional[Sequence[str]] = None,
    color_values: Optional[np.ndarray] = None,
    max_spectra: int = config.MAX_SPECTRA_DISPLAY,
    title: str = "Spectres",
    show_mean: bool = True,
) -> go.Figure:
    """
    Superposition interactive de spectres (zoom, pan, hover).

    Args:
        color_values: valeurs numériques pour colorer les spectres (optionnel).
        max_spectra: nombre max de spectres affichés (sous-échantillonnage).
        show_mean: ajoute le spectre moyen en trait épais.
    """
    n = X.shape[0]
    ids = list(sample_ids) if sample_ids is not None else [f"{i + 1}" for i in range(n)]
    step = max(1, int(np.ceil(n / max_spectra)))
    indices = list(range(0, n, step))

    fig = go.Figure()
    if color_values is not None:
        color_values = np.asarray(color_values, dtype=float)
        cmin, cmax = float(np.nanmin(color_values)), float(np.nanmax(color_values))
        sampled = plotly_colors(color_values[indices], cmin, cmax)
    else:
        sampled = None
    for k, i in enumerate(indices):
        color = sampled[k] if sampled else config.COLOR_PALETTE[k % len(config.COLOR_PALETTE)]
        fig.add_trace(
            go.Scattergl(
                x=wavenumbers,
                y=X[i],
                mode="lines",
                name=ids[i],
                line=dict(width=1, color=color),
                opacity=0.7,
                hovertemplate=f"{ids[i]}<br>%{{x:.1f}} cm-1<br>%{{y:.4f}}<extra></extra>",
            )
        )
    if show_mean and n > 1:
        fig.add_trace(
            go.Scatter(
                x=wavenumbers,
                y=X.mean(axis=0),
                mode="lines",
                name="Moyenne",
                line=dict(width=3, color="black"),
            )
        )
    fig.update_layout(
        title=title,
        xaxis_title="Nombre d'onde (cm-1)",
        yaxis_title="Intensité",
        template=config.PLOT_TEMPLATE,
        height=config.PLOT_HEIGHT,
        hovermode="closest",
        showlegend=n <= 15,
    )
    return fig


def plotly_colors(values: np.ndarray, vmin: float, vmax: float) -> List[str]:
    """Convertit des valeurs numériques en couleurs d'échelle Viridis."""
    import plotly.colors as pc

    rng = vmax - vmin if vmax > vmin else 1.0
    return [
        pc.sample_colorscale(
            config.COLORSCALE, [float(np.clip((v - vmin) / rng, 0.0, 1.0)) if np.isfinite(v) else 0.0]
        )[0]
        for v in values
    ]


def heatmap_plot(
    X: np.ndarray,
    wavenumbers: np.ndarray,
    sample_ids: Optional[Sequence[str]] = None,
    title: str = "Heatmap des spectres",
) -> go.Figure:
    """Heatmap échantillons x nombres d'onde."""
    ids = list(sample_ids) if sample_ids is not None else [f"S{i + 1}" for i in range(X.shape[0])]
    fig = go.Figure(
        go.Heatmap(
            z=X,
            x=wavenumbers,
            y=ids,
            colorscale=config.COLORSCALE,
            colorbar=dict(title="Intensité"),
            hovertemplate="%{y}<br>%{x:.1f} cm-1<br>%{z:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Nombre d'onde (cm-1)",
        yaxis_title="Échantillon",
        template=config.PLOT_TEMPLATE,
        height=config.PLOT_HEIGHT,
    )
    return fig


def pca_scores_plot(
    scores: np.ndarray,
    explained_variance_ratio: np.ndarray,
    pc_x: int = 0,
    pc_y: int = 1,
    color_values: Optional[Sequence] = None,
    sample_ids: Optional[Sequence[str]] = None,
    color_label: str = "",
    title: str = "Scores PCA",
) -> go.Figure:
    """
    Nuage de points des scores PCA (PCx vs PCy).

    Si color_values est numérique : échelle continue ; sinon : une trace par catégorie.
    """
    ids = list(sample_ids) if sample_ids is not None else [f"S{i + 1}" for i in range(scores.shape[0])]
    xl = f"PC{pc_x + 1} ({explained_variance_ratio[pc_x] * 100:.1f} %)"
    yl = f"PC{pc_y + 1} ({explained_variance_ratio[pc_y] * 100:.1f} %)"
    hover = "%{text}<br>x=%{x:.3f}<br>y=%{y:.3f}<extra></extra>"
    fig = go.Figure()
    if color_values is None:
        fig.add_trace(
            go.Scatter(
                x=scores[:, pc_x],
                y=scores[:, pc_y],
                mode="markers",
                text=ids,
                marker=dict(size=8, color=config.COLOR_PALETTE[0]),
                hovertemplate=hover,
            )
        )
    else:
        cv = np.asarray(color_values)
        if np.issubdtype(cv.dtype, np.number) and not np.issubdtype(cv.dtype, np.bool_):
            fig.add_trace(
                go.Scatter(
                    x=scores[:, pc_x],
                    y=scores[:, pc_y],
                    mode="markers",
                    text=ids,
                    marker=dict(
                        size=8,
                        color=cv,
                        colorscale=config.COLORSCALE,
                        showscale=True,
                        colorbar=dict(title=color_label),
                    ),
                    hovertemplate=hover,
                )
            )
        else:
            cv_str = cv.astype(str)
            for k, cat in enumerate(np.unique(cv_str)):
                mask = cv_str == cat
                fig.add_trace(
                    go.Scatter(
                        x=scores[mask, pc_x],
                        y=scores[mask, pc_y],
                        mode="markers",
                        name=str(cat),
                        text=np.array(ids)[mask],
                        marker=dict(
                            size=8,
                            color=config.COLOR_PALETTE[k % len(config.COLOR_PALETTE)],
                        ),
                        hovertemplate=hover,
                    )
                )
    fig.add_hline(y=0, line_dash="dot", line_color="grey")
    fig.add_vline(x=0, line_dash="dot", line_color="grey")
    fig.update_layout(
        title=title,
        xaxis_title=xl,
        yaxis_title=yl,
        template=config.PLOT_TEMPLATE,
        height=config.PLOT_HEIGHT,
    )
    return fig


def pca_loadings_plot(
    loadings: np.ndarray,
    wavenumbers: np.ndarray,
    components: Sequence[int] = (0, 1),
    title: str = "Loadings PCA",
) -> go.Figure:
    """Loadings PCA en fonction du nombre d'onde (shape (n_comp, n_wn))."""
    fig = go.Figure()
    for k, c in enumerate(components):
        fig.add_trace(
            go.Scatter(
                x=wavenumbers,
                y=loadings[c],
                mode="lines",
                name=f"PC{c + 1}",
                line=dict(width=2, color=config.COLOR_PALETTE[k % len(config.COLOR_PALETTE)]),
            )
        )
    fig.update_layout(
        title=title,
        xaxis_title="Nombre d'onde (cm-1)",
        yaxis_title="Loading",
        template=config.PLOT_TEMPLATE,
        height=config.PLOT_HEIGHT,
    )
    return fig


def explained_variance_plot(explained_variance_ratio: np.ndarray) -> go.Figure:
    """Diagramme de variance expliquée (barres + cumul)."""
    evr = np.asarray(explained_variance_ratio)
    pcs = [f"PC{i + 1}" for i in range(len(evr))]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=pcs,
            y=evr * 100,
            name="Variance (%)",
            marker_color=config.COLOR_PALETTE[0],
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pcs,
            y=np.cumsum(evr) * 100,
            mode="lines+markers",
            name="Cumul (%)",
            line=dict(color=config.COLOR_PALETTE[3]),
        )
    )
    fig.update_layout(
        title="Variance expliquée",
        yaxis_title="%",
        template=config.PLOT_TEMPLATE,
        height=400,
    )
    return fig


def predicted_vs_actual_plot(
    y_true: np.ndarray, y_pred: np.ndarray, title: str = "Prédit vs Mesuré"
) -> go.Figure:
    """Graphique prédit vs mesuré avec droite d'identité."""
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    lo = float(min(y_true.min(), y_pred.min()))
    hi = float(max(y_true.max(), y_pred.max()))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=y_true,
            y=y_pred,
            mode="markers",
            name="Échantillons",
            marker=dict(size=8, color=config.COLOR_PALETTE[0]),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[lo, hi],
            y=[lo, hi],
            mode="lines",
            name="y = x",
            line=dict(dash="dash", color="black"),
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Mesuré",
        yaxis_title="Prédit",
        template=config.PLOT_TEMPLATE,
        height=config.PLOT_HEIGHT,
    )
    return fig


def pls_coefficients_plot(coefs: np.ndarray, wavenumbers: np.ndarray) -> go.Figure:
    """Coefficients de régression PLS en fonction du nombre d'onde."""
    fig = go.Figure(
        go.Scatter(
            x=wavenumbers,
            y=np.ravel(coefs),
            mode="lines",
            line=dict(color=config.COLOR_PALETTE[1], width=2),
        )
    )
    fig.update_layout(
        title="Coefficients de régression PLS",
        xaxis_title="Nombre d'onde (cm-1)",
        yaxis_title="Coefficient",
        template=config.PLOT_TEMPLATE,
        height=config.PLOT_HEIGHT,
    )
    return fig


def confusion_matrix_plot(cm: np.ndarray, labels: Sequence[str]) -> go.Figure:
    """Matrice de confusion annotée."""
    fig = go.Figure(
        go.Heatmap(
            z=cm,
            x=list(labels),
            y=list(labels),
            colorscale="Blues",
            text=cm,
            texttemplate="%{text}",
            showscale=False,
        )
    )
    fig.update_layout(
        title="Matrice de confusion",
        xaxis_title="Prédit",
        yaxis_title="Réel",
        template=config.PLOT_TEMPLATE,
        height=450,
    )
    return fig