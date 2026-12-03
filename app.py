"""
Spectral Analysis App - Main Streamlit application.

Provides an interactive interface for generating, loading, processing,
visualizing and modeling spectral data (Raman, NIR, IR, UV-Vis, ...).

Run with:
    streamlit run app.py
"""

import importlib
import io
import traceback

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from src.data_loader import SpectralDataLoader, SpectralDataset
from src.modeling import SpectralModeler
from src.preprocessing import SpectralPreprocessor
from src.utils import (
    dataframe_to_csv_bytes,
    dataframes_to_excel_bytes,
    expand_to_full,
    get_logger,
    setup_logging,
    valid_target_mask,
)
from src import visualization as viz

# ---------------------------------
# Initialisation
# ---------------------------------

setup_logging()
logger = get_logger("app")

st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon=config.APP_ICON,
    layout="wide",
)

NONE_LABEL = "(Aucun)"
MAX_RANGES = 6

# Emplacements possibles des scripts de génération (selon l'arborescence du projet)
_GEN_BATCHES_MODULES = [
    "generate_batches",
    "src.generate_batches",
    "data_generation.generate_batches",
    "spectral_tool.data_generation.generate_batches",
]
_GEN_SAMPLE_MODULES = [
    "generate_sample_data",
    "src.generate_sample_data",
    "data_generation.generate_sample_data",
    "spectral_tool.data_generation.generate_sample_data",
]

# ---------------------------------
# Fonctions utilitaires (cache)
# ---------------------------------


@st.cache_data(show_spinner="Chargement du fichier...")
def load_file(file_bytes: bytes, filename: str) -> SpectralDataset:
    """Charge et valide un fichier uploadé (résultat mis en cache)."""
    return SpectralDataLoader().load(io.BytesIO(file_bytes), filename=filename)


def _import_first(modules: list, attr: str):
    """Importe `attr` depuis le premier module de la liste qui existe."""
    last_exc = None
    for name in modules:
        try:
            return getattr(importlib.import_module(name), attr)
        except ImportError as exc:
            last_exc = exc
    raise ImportError(
        f"Impossible d'importer `{attr}` (modules essayés : {', '.join(modules)}). "
        f"Dernière erreur : {last_exc}"
    )


def _jsonable(value):
    """Convertit récursivement tuples/arrays en listes pour st.json."""
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def sidebar_preprocessing(wn_min: float, wn_max: float) -> dict:
    """Construit l'interface de sélection du prétraitement et retourne les paramètres."""
    st.sidebar.header("🧪 Prétraitement")
    p = dict(config.DEFAULT_PREPROCESSING)

    with st.sidebar.expander("Régions spectrales", expanded=False):
        st.caption(
            "Une ou plusieurs plages (éventuellement non contiguës) sont conservées. "
            "Exemple : exclure la bande d'eau en gardant les régions de part et d'autre."
        )
        n_ranges = int(st.number_input("Nombre de plages", 1, MAX_RANGES, 1, key="n_ranges"))
        ranges = []
        for k in range(n_ranges):
            lo, hi = st.slider(
                f"Plage {k + 1} (cm-1)",
                float(wn_min),
                float(wn_max),
                (float(wn_min), float(wn_max)),
                key=f"range_{k}_{wn_min:.1f}_{wn_max:.1f}",
            )
            ranges.append((float(lo), float(hi)))
        p["ranges"] = ranges

    p["baseline_method"] = st.sidebar.selectbox(
        "Correction de baseline",
        ["none", "polynomial", "als"],
        format_func=lambda x: {
            "none": "Aucune",
            "polynomial": "Polynomiale",
            "als": "ALS (moindres carrés asymétriques)",
        }[x],
    )
    if p["baseline_method"] == "polynomial":
        p["baseline_poly_order"] = st.sidebar.slider("Ordre du polynôme", 1, 8, 3)
    elif p["baseline_method"] == "als":
        p["als_lambda"] = 10 ** st.sidebar.slider("log10(lambda)", 2.0, 9.0, 5.0, 0.5)
        p["als_p"] = st.sidebar.slider(
            "Asymétrie p", 0.0001, 0.1, 0.01, 0.001, format="%.4f"
        )

    p["smoothing"] = st.sidebar.checkbox("Lissage Savitzky-Golay", value=False)
    with st.sidebar.expander("Paramètres Savitzky-Golay"):
        p["sg_window"] = st.slider("Fenêtre (impaire)", 5, 51, 11, 2)
        p["sg_polyorder"] = st.slider("Ordre polynomial", 1, 5, 3)

    p["derivative_order"] = st.sidebar.selectbox(
        "Dérivée",
        [0, 1, 2],
        format_func=lambda x: {0: "Aucune", 1: "1ère dérivée", 2: "2ème dérivée"}[x],
    )
    p["normalization"] = st.sidebar.selectbox(
        "Normalisation",
        ["none", "snv", "msc", "minmax"],
        format_func=lambda x: {
            "none": "Aucune",
            "snv": "SNV",
            "msc": "MSC",
            "minmax": "Min-Max",
        }[x],
    )
    return p


# ---------------------------------
# Onglet Génération de dataset
# ---------------------------------


def _is_spectral_column(name) -> bool:
    """Colonne spectrale : nom numérique ("600.00") ou préfixé "wn_"."""
    text = str(name)
    if text.startswith("wn_"):
        text = text[3:]
    try:
        float(text)
        return True
    except ValueError:
        return False


def _to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def _generate_cho(n_batches, base_seed, duration, sim_int, out_int) -> dict:
    """Génère le dataset CHO multi-batchs (generate_batches.py)."""
    generate_batches = _import_first(_GEN_BATCHES_MODULES, "generate_batches")
    build_combined = _import_first(_GEN_BATCHES_MODULES, "build_combined")

    progress = st.progress(0.0, text="Simulation des batchs...")

    def on_progress(i: int, n: int) -> None:
        progress.progress(i / n, text=f"Batch {i}/{n} simulé")

    process_all, spectra_all = generate_batches(
        n_batches=n_batches,
        base_seed=base_seed,
        duration_h=duration,
        sim_interval_h=sim_int,
        output_interval_h=out_int,
        progress_callback=on_progress,
    )
    progress.progress(1.0, text="Assemblage des fichiers...")
    combined = build_combined(process_all, spectra_all)
    progress.empty()

    prefix = f"cho_{n_batches}_batches"
    return {
        "combined": combined,
        "primary": f"{prefix}_combined.csv",
        "files": {
            f"{prefix}_combined.csv": _to_csv_bytes(combined),
            f"{prefix}_process_data.csv": _to_csv_bytes(process_all),
            f"{prefix}_raman_spectra.csv": _to_csv_bytes(spectra_all),
        },
    }


def _generate_simple(n_samples, n_points, wn_lo, wn_hi, noise, seed) -> dict:
    """Génère le dataset de spectres synthétiques (generate_sample_data.py)."""
    generate_dataset = _import_first(_GEN_SAMPLE_MODULES, "generate_dataset")
    df = generate_dataset(
        n_samples=n_samples,
        n_points=n_points,
        wn_min=wn_lo,
        wn_max=wn_hi,
        noise=noise,
        seed=seed,
    )
    name = "sample_spectra.csv"
    return {"combined": df, "primary": name, "files": {name: _to_csv_bytes(df)}}


def render_generation_ui() -> None:
    """Génération : paramètres, aperçu, téléchargement, chargement dans l'app."""
    st.subheader("Générer un dataset")
    st.caption(
        "Crée un jeu de données de démonstration, que vous pouvez télécharger "
        "et/ou analyser directement."
    )

    mode = st.radio(
        "Type de dataset",
        ["Bioréacteur CHO (multi-batchs)", "Spectres Raman synthétiques (simple)"],
        horizontal=True,
        key="gen_mode",
    )
    is_cho = mode.startswith("Bior")

    if is_cho:
        c1, c2, c3 = st.columns(3)
        n_batches = int(c1.number_input("Nombre de batchs", 1, 200, 50, key="gen_nb"))
        base_seed = int(c2.number_input("Graine de base", 0, 1_000_000, 42, key="gen_seed"))
        duration = int(c3.number_input("Durée d'un batch (h)", 4, 1000, 336, key="gen_dur"))
        c4, c5 = st.columns(2)
        sim_int = int(c4.number_input("Pas de simulation (h)", 1, 24, 4, key="gen_sim"))
        out_int = int(c5.number_input("Pas d'export (h)", 1, 168, 12, key="gen_out"))

        error = None
        if duration % sim_int != 0:
            error = "La durée doit être un multiple du pas de simulation."
        elif out_int % sim_int != 0:
            error = "Le pas d'export doit être un multiple du pas de simulation."
        if error:
            st.error(error)
        else:
            n_rows = n_batches * (duration // out_int + 1)
            st.caption(
                f"≈ {n_rows} spectres de 1200 points (600-1800 cm-1). "
                "Chaque batch est simulé avec la graine « graine de base + n° du batch »."
            )
    else:
        c1, c2, c3 = st.columns(3)
        n_samples = int(c1.number_input("Nombre de spectres", 10, 5000, 120, key="gen_ns"))
        n_points = int(c2.number_input("Points par spectre", 50, 5000, 600, key="gen_np"))
        seed = int(c3.number_input("Graine", 0, 1_000_000, 42, key="gen_seed2"))
        c4, c5, c6 = st.columns(3)
        wn_lo = float(c4.number_input("Nombre d'onde min", 100.0, 5000.0, 600.0, key="gen_wlo"))
        wn_hi = float(c5.number_input("Nombre d'onde max", 100.0, 5000.0, 1800.0, key="gen_whi"))
        noise = float(c6.number_input("Bruit", 0.0, 0.5, 0.01, 0.005, format="%.3f", key="gen_noise"))
        error = "Le nombre d'onde min doit être < max." if wn_lo >= wn_hi else None
        if error:
            st.error(error)

    if st.button("Générer le dataset", type="primary", disabled=bool(error), key="gen_go"):
        try:
            with st.spinner("Génération en cours..."):
                if is_cho:
                    result = _generate_cho(n_batches, base_seed, duration, sim_int, out_int)
                else:
                    result = _generate_simple(n_samples, n_points, wn_lo, wn_hi, noise, seed)
            st.session_state["gen_result"] = result
        except Exception as exc:
            logger.error("Erreur de génération : %s\n%s", exc, traceback.format_exc())
            st.session_state.pop("gen_result", None)
            st.error(f"❌ Erreur de génération : {exc}")

    result = st.session_state.get("gen_result")
    if result is None:
        return

    df = result["combined"]
    spec_cols = [c for c in df.columns if _is_spectral_column(c)]
    meta_cols = [c for c in df.columns if c not in spec_cols]
    st.success(
        f"Dataset prêt : {len(df)} spectres x {len(spec_cols)} points, "
        f"{len(meta_cols)} colonnes de métadonnées."
    )

    st.markdown("**Aperçu des métadonnées**")
    st.dataframe(df[meta_cols].head(15), width="stretch")

    wn = np.array([float(str(c).replace("wn_", "")) for c in spec_cols])
    step = max(1, len(df) // 30)
    st.plotly_chart(
        viz.spectra_plot(
            df[spec_cols].to_numpy(dtype=float)[::step],
            wn,
            df[meta_cols[0]].astype(str).to_numpy()[::step],
            title="Aperçu des spectres générés",
        ),
        width="stretch",
    )

    st.markdown("**Téléchargement**")
    cols = st.columns(len(result["files"]))
    for col, (fname, data) in zip(cols, result["files"].items()):
        col.download_button(f"⬇️ {fname}", data, fname, "text/csv", key=f"dl_{fname}")

    if st.button("📥 Analyser ce dataset", type="primary", key="gen_use"):
        st.session_state["source"] = (
            result["files"][result["primary"]],
            result["primary"],
            "généré",
        )
        st.rerun()


def render_home() -> None:
    """Page d'accueil : générer un dataset ou utiliser son propre fichier."""
    mode = st.session_state.get("data_mode")

    if mode is None:
        st.markdown("### Par où commencer ?")
        c1, c2 = st.columns(2)
        with c1.container(border=True):
            st.markdown("#### 🧬 Générer un dataset")
            st.write(
                "Crée un jeu de données de démonstration : bioréacteur CHO multi-batchs "
                "ou spectres Raman synthétiques simples."
            )
            if st.button("Générer un dataset", type="primary", width="stretch", key="home_gen"):
                st.session_state["data_mode"] = "generate"
                st.rerun()
        with c2.container(border=True):
            st.markdown("#### 📁 Utiliser mon dataset")
            st.write(
                "Chargez votre fichier CSV / Excel / JCAMP : colonnes numériques = "
                "nombres d'ondes, autres colonnes = métadonnées."
            )
            if st.button("Charger mon fichier", type="primary", width="stretch", key="home_up"):
                st.session_state["data_mode"] = "upload"
                st.rerun()
        return

    if st.button("← Changer de choix", key="home_back"):
        st.session_state.pop("data_mode", None)
        st.rerun()

    if mode == "generate":
        render_generation_ui()
    else:
        st.subheader("Charger mon dataset")
        uploaded = st.file_uploader(
            "Fichier spectral",
            type=config.ALLOWED_EXTENSIONS,
            help="CSV / Excel : colonnes numériques = nombres d'ondes, autres colonnes = métadonnées.",
            key="home_uploader",
        )
        if uploaded is not None:
            st.session_state["source"] = (uploaded.getvalue(), uploaded.name, "fichier")
            st.rerun()


# ---------------------------------
# Onglet Régression
# ---------------------------------


def _show_regression_cv(
    cv_res: dict, y: np.ndarray, title: str, state_key: str, ids, mask: np.ndarray
) -> None:
    """
    Affiche métriques + prédit/mesuré (CV) et mémorise les résultats pour l'export.

    `y` ne contient que les échantillons valides ; l'export est réaligné sur tous
    les échantillons (cellules vides pour ceux exclus).
    """
    k1, k2 = st.columns(2)
    k1.metric("Q² (CV)", f"{cv_res['R2_cv']:.3f}")
    k2.metric("RMSECV", f"{cv_res['RMSECV']:.3f}")
    st.plotly_chart(
        viz.predicted_vs_actual_plot(y, cv_res["y_pred_cv"], title),
        width="stretch",
    )
    st.session_state[state_key] = pd.DataFrame(
        {
            "sample_id": ids,
            "mesure": expand_to_full(y, mask),
            "predit_cv": expand_to_full(cv_res["y_pred_cv"], mask),
        }
    )


def render_pls_tab(dataset, X_proc, wn, num_cols) -> None:
    if not num_cols:
        st.info("Aucune colonne numérique de métadonnées disponible comme cible.")
        return

    method = st.radio(
        "Méthode de régression",
        ["PLS (global)", "LWPLS (local)"],
        horizontal=True,
        key="reg_method",
        help=(
            "PLS global : un seul modèle ajusté sur tout le jeu de données.\n\n"
            "LWPLS (Locally Weighted PLS) : un modèle local est ré-ajusté pour chaque "
            "spectre à prédire, pondéré par sa proximité aux échantillons "
            "d'entraînement. Utile si la relation X→y est non linéaire."
        ),
    )
    target = st.selectbox("Variable cible", num_cols, key="pls_target")
    y_full = pd.to_numeric(dataset.metadata[target], errors="coerce").to_numpy(dtype=float)

    # Valeurs manquantes : seuls les échantillons renseignés pour cette cible sont utilisés
    mask = valid_target_mask(y_full)
    n_total, n_valid = len(mask), int(mask.sum())
    if n_valid < n_total:
        st.info(
            f"🧹 {n_total - n_valid} échantillon(s) sans valeur pour « {target} » exclus : "
            f"{n_valid}/{n_total} utilisés pour le modèle."
        )
    X_fit, y = X_proc[mask], y_full[mask]
    c1, c2 = st.columns(2)
    n_lv = c1.slider(
        "Variables latentes", 1, 20, config.DEFAULT_MODELING["pls_n_components"], key="pls_nlv"
    )
    folds = c2.slider(
        "Plis de validation croisée", 2, 10, config.DEFAULT_MODELING["cv_folds"], key="pls_folds"
    )
    random_state = config.DEFAULT_MODELING["random_state"]
    if n_valid < max(10, 2 * folds):
        st.warning(
            f"Seulement {n_valid} échantillon(s) exploitable(s) pour « {target} » : "
            "trop peu pour une validation croisée fiable."
        )
        return

    # --------------------------- PLS global ---------------------------
    if method == "PLS (global)":
        if st.button("Lancer la PLS", type="primary", key="pls_go"):
            try:
                m = SpectralModeler(random_state)
                m.fit_pls(X_fit, y, n_lv, cross_validate=False)
                y_cal = m.predict(X_fit)
                cal = m.get_metrics(y, y_cal)
                cv_res = m.cross_validate_pls(X_fit, y, n_lv, folds)

                k1, k2, k3, k4 = st.columns(4)
                k1.metric("R² (calibration)", f"{cal['R2']:.3f}")
                k2.metric("RMSEC", f"{cal['RMSE']:.3f}")
                k3.metric("Q² (CV)", f"{cv_res['R2_cv']:.3f}")
                k4.metric("RMSECV", f"{cv_res['RMSECV']:.3f}")

                p1, p2 = st.columns(2)
                with p1:
                    st.plotly_chart(
                        viz.predicted_vs_actual_plot(
                            y, cv_res["y_pred_cv"], "Prédit vs Mesuré (CV)"
                        ),
                        width="stretch",
                    )
                with p2:
                    st.plotly_chart(
                        viz.pls_coefficients_plot(m.get_pls_coefficients(), wn),
                        width="stretch",
                    )
                st.session_state["pls_results"] = pd.DataFrame(
                    {
                        "sample_id": dataset.sample_ids,
                        "mesure": y_full,
                        "predit_calibration": expand_to_full(y_cal, mask),
                        "predit_cv": expand_to_full(cv_res["y_pred_cv"], mask),
                    }
                )
            except Exception as exc:
                logger.error("Erreur PLS : %s\n%s", exc, traceback.format_exc())
                st.error(f"❌ Erreur PLS : {exc}")
        return

    # --------------------------- LWPLS ---------------------------
    st.subheader("Paramètres LWPLS")
    metric = st.selectbox(
        "Métrique de distance",
        ["euclidean", "correlation"],
        key="lw_metric",
        help=(
            "euclidean : distance classique entre spectres prétraités.\n\n"
            "correlation : 1 - corrélation de Pearson, utile si la forme spectrale "
            "compte plus que l'intensité absolue."
        ),
    )
    sigma_mode = st.radio(
        "Réglage de sigma (largeur de bande du noyau)",
        ["Manuel", "Recherche automatique (grille)"],
        horizontal=True,
        key="lw_sigma_mode",
    )
    m = SpectralModeler(random_state)

    if sigma_mode == "Manuel":
        sigma = st.slider(
            "sigma",
            0.01,
            100.0,
            2.0,
            0.01,
            key="lw_sigma",
            help=(
                "Petit sigma = modèle très local (risque de surapprentissage). "
                "Grand sigma = se rapproche de la PLS globale."
            ),
        )
        if st.button("Lancer la validation croisée LWPLS", type="primary", key="lw_go"):
            try:
                with st.spinner("Validation croisée LWPLS en cours (plus lent que la PLS)..."):
                    cv_res = m.cross_validate_lwpls(
                        X_fit, y, n_components=n_lv, sigma=sigma, metric=metric, cv=folds
                    )
                _show_regression_cv(
                    cv_res, y, f"LWPLS (sigma={sigma:.2f}) - Prédit vs Mesuré (CV)",
                    "lwpls_results", dataset.sample_ids, mask,
                )
            except Exception as exc:
                logger.error("Erreur LWPLS : %s\n%s", exc, traceback.format_exc())
                st.error(f"❌ Erreur LWPLS : {exc}")
    else:
        st.info(
            "La recherche automatique teste une grille de valeurs de sigma par validation "
            "croisée et retient celle qui minimise le RMSECV. Cela peut prendre plusieurs "
            "secondes selon la taille des données."
        )
        if st.button("Rechercher le meilleur sigma", type="primary", key="lw_opt"):
            try:
                with st.spinner("Recherche du sigma optimal en cours..."):
                    opt = m.optimize_lwpls_sigma(
                        X_fit, y, n_components=n_lv, metric=metric, cv=folds
                    )
                    cv_res = m.cross_validate_lwpls(
                        X_fit, y, n_components=n_lv,
                        sigma=opt["best_sigma"], metric=metric, cv=folds,
                    )
                st.success(
                    f"Meilleur sigma : **{opt['best_sigma']:.4g}** "
                    f"(RMSECV = {opt['best_rmsecv']:.4g})"
                )
                fig = go.Figure(
                    go.Scatter(
                        x=opt["sigma_grid"], y=opt["rmsecv_values"],
                        mode="lines+markers", name="RMSECV",
                    )
                )
                fig.add_vline(
                    x=opt["best_sigma"], line_dash="dash", line_color="red",
                    annotation_text="sigma optimal",
                )
                fig.update_layout(
                    title="Recherche du sigma optimal - RMSECV par validation croisée",
                    xaxis_title="sigma (échelle log)", yaxis_title="RMSECV",
                    xaxis_type="log", template=config.PLOT_TEMPLATE,
                    height=config.PLOT_HEIGHT,
                )
                st.plotly_chart(fig, width="stretch")
                _show_regression_cv(
                    cv_res, y,
                    f"LWPLS (sigma optimal={opt['best_sigma']:.3g}) - Prédit vs Mesuré (CV)",
                    "lwpls_results", dataset.sample_ids, mask,
                )
            except Exception as exc:
                logger.error("Erreur LWPLS : %s\n%s", exc, traceback.format_exc())
                st.error(f"❌ Erreur LWPLS : {exc}")

    st.caption(
        "La LWPLS n'ajuste pas un modèle unique : un modèle local est recalculé pour "
        "chaque spectre à prédire. Elle est donc plus lente que la PLS globale sur de "
        "grands jeux de données."
    )


def render_nan_report(dataset) -> None:
    """Résumé des valeurs manquantes détectées au chargement (barre latérale)."""
    rep = getattr(dataset, "nan_report", None) or {}
    meta_nan = rep.get("metadata_nan", {})
    issues = (
        rep.get("spectral_nan", 0) or rep.get("dropped_columns") or meta_nan
    )
    if not issues:
        return
    with st.sidebar.expander("⚠️ Valeurs manquantes", expanded=False):
        if rep.get("spectral_nan"):
            st.write(
                f"**Spectres :** {rep['spectral_nan']} valeur(s) dans "
                f"{rep['spectra_affected']} spectre(s), interpolées linéairement."
            )
        if rep.get("dropped_columns"):
            st.write(
                f"**{len(rep['dropped_columns'])} colonne(s) spectrale(s) vide(s)** supprimée(s)."
            )
        if meta_nan:
            st.write("**Métadonnées / cibles** (lignes exclues automatiquement des modèles) :")
            st.dataframe(
                pd.DataFrame({"colonne": list(meta_nan), "manquants": list(meta_nan.values())}),
                hide_index=True,
                width="stretch",
            )


# ---------------------------------
# Application principale
# ---------------------------------


def main() -> None:
    st.title(f"{config.APP_ICON} {config.APP_TITLE}")
    st.caption(f"Version {config.APP_VERSION}")

    # --- page d'accueil tant qu'aucune source n'est choisie ----
    source = st.session_state.get("source")
    if source is None:
        render_home()
        return

    data_bytes, data_name, origin = source
    st.sidebar.header("📁 Données")
    st.sidebar.caption(f"Source ({origin}) : {data_name}")
    if st.sidebar.button("↩️ Changer de source", width="stretch"):
        st.session_state.pop("source", None)
        st.session_state.pop("data_mode", None)
        st.rerun()

    try:
        dataset = load_file(data_bytes, data_name)
    except Exception as exc:
        logger.error("Erreur de chargement : %s\n%s", exc, traceback.format_exc())
        st.error(f"❌ Impossible de charger le fichier : {exc}")
        return

    tab_viz, tab_pca, tab_pls, tab_clf, tab_export = st.tabs(
        [
            "📈 Visualisation",
            "🔍 PCA",
            "📉 Régression (PLS / LWPLS)",
            "🏷️ Classification",
            "💾 Export",
        ]
    )

    st.sidebar.success(f"{dataset.n_samples} spectres x {dataset.n_features} points")
    render_nan_report(dataset)

    # --- prétraitement ----
    params = sidebar_preprocessing(dataset.wavenumbers.min(), dataset.wavenumbers.max())

    try:
        pre = SpectralPreprocessor(dataset.wavenumbers)
        X_raw, wn, mask = pre.select_ranges(dataset.X, dataset.wavenumbers, params["ranges"])
        if wn.size < 3:
            raise ValueError("Les plages sélectionnées contiennent moins de 3 points.")

        has_gap = bool(np.any(np.diff(np.flatnonzero(mask)) > 1))
        if has_gap and (
            params["baseline_method"] != "none"
            or params["smoothing"]
            or params["derivative_order"] > 0
        ):
            st.sidebar.warning(
                "Plages non contiguës : baseline, lissage et dérivée sont appliqués sur "
                "les plages concaténées, ce qui peut créer des artefacts aux jonctions."
            )
        st.sidebar.caption(f"{wn.size} points conservés sur {dataset.n_features}")

        pre = SpectralPreprocessor(wn)
        X_proc = pre.apply_pipeline(X_raw, dict(params))
    except Exception as exc:
        logger.error("Erreur de prétraitement : %s\n%s", exc, traceback.format_exc())
        st.error(f"❌ Erreur de prétraitement : {exc}")
        return

    num_cols = SpectralDataLoader.get_numeric_metadata(dataset)
    cat_cols = SpectralDataLoader.get_categorical_metadata(dataset)

    # ---------------------------------
    # Onglet Visualisation
    # ---------------------------------

    with tab_viz:
        color_by = st.selectbox("Colorer par", [NONE_LABEL] + num_cols, key="viz_color")
        cv = dataset.metadata[color_by].to_numpy() if color_by != NONE_LABEL else None
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                viz.spectra_plot(X_raw, wn, dataset.sample_ids, cv, title="Spectres bruts"),
                width="stretch",
            )
        with c2:
            st.plotly_chart(
                viz.spectra_plot(X_proc, wn, dataset.sample_ids, cv, title="Spectres prétraités"),
                width="stretch",
            )
        if st.checkbox("Afficher la heatmap", value=False):
            st.plotly_chart(
                viz.heatmap_plot(X_proc, wn, dataset.sample_ids),
                width="stretch",
            )

    # ---------------------------------
    # Onglet PCA
    # ---------------------------------

    with tab_pca:
        modeler = SpectralModeler(config.DEFAULT_MODELING["random_state"])
        n_comp = st.slider(
            "Nombre de composantes",
            2,
            15,
            config.DEFAULT_MODELING["pca_n_components"],
            key="pca_n",
        )
        scale = st.checkbox("Réduire les variables (auto-scaling)", value=False)
        try:
            res = modeler.fit_pca(X_proc, n_comp, scale=scale)
            n_eff = res["scores"].shape[1]
            if n_eff < 2:
                st.warning("Au moins deux composantes sont nécessaires.")
            else:
                c1, c2 = st.columns(2)
                pcx = c1.selectbox("Axe X", range(n_eff), 0, format_func=lambda i: f"PC{i + 1}")
                pcy = c2.selectbox("Axe Y", range(n_eff), 1, format_func=lambda i: f"PC{i + 1}")
                color_opts = [NONE_LABEL] + num_cols + cat_cols
                color_pca = st.selectbox("Colorer par", color_opts, key="pca_color")
                cvals = (
                    dataset.metadata[color_pca].to_numpy()
                    if color_pca != NONE_LABEL
                    else None
                )

                st.plotly_chart(
                    viz.pca_scores_plot(
                        res["scores"],
                        res["explained_variance_ratio"],
                        pcx,
                        pcy,
                        cvals,
                        dataset.sample_ids,
                        color_pca if cvals is not None else "",
                    ),
                    width="stretch",
                )
                c1, c2 = st.columns(2)
                with c1:
                    st.plotly_chart(
                        viz.explained_variance_plot(res["explained_variance_ratio"]),
                        width="stretch",
                    )
                with c2:
                    st.plotly_chart(
                        viz.pca_loadings_plot(res["loadings"], wn, components=[pcx, pcy]),
                        width="stretch",
                    )
                st.session_state["pca_scores"] = res["scores"]
        except Exception as exc:
            logger.error("Erreur PCA : %s\n%s", exc, traceback.format_exc())
            st.error(f"❌ Erreur PCA : {exc}")

    # ---------------------------------
    # Onglet Régression (PLS / LWPLS)
    # ---------------------------------

    with tab_pls:
        render_pls_tab(dataset, X_proc, wn, num_cols)

    # ---------------------------------
    # Onglet Classification
    # ---------------------------------

    with tab_clf:
        if not cat_cols:
            st.info("Aucune colonne catégorielle de métadonnées disponible.")
        else:
            label_col = st.selectbox("Variable de classe", cat_cols, key="clf_target")
            raw_labels = dataset.metadata[label_col].to_numpy()
            lab_mask = valid_target_mask(raw_labels)
            labels = raw_labels[lab_mask].astype(str)
            X_clf = X_proc[lab_mask]
            if not lab_mask.all():
                st.info(
                    f"🧹 {int((~lab_mask).sum())} échantillon(s) sans classe renseignée "
                    f"pour « {label_col} » exclus : {int(lab_mask.sum())}/{len(lab_mask)} utilisés."
                )
            method = st.radio(
                "Algorithme",
                ["svm", "rf"],
                horizontal=True,
                format_func=lambda x: {"svm": "SVM", "rf": "Random Forest"}[x],
            )
            kwargs = {}
            if method == "svm":
                kwargs["kernel"] = st.selectbox("Noyau", ["rbf", "linear", "poly"])
                kwargs["C"] = st.number_input("C", 0.01, 1000.0, 1.0)
            else:
                kwargs["n_estimators"] = st.slider("Nombre d'arbres", 10, 500, 100, 10)
            cv_k = st.slider("Plis (CV)", 2, 10, 5, key="clf_cv")

            if st.button("Lancer la classification", type="primary"):
                try:
                    m = SpectralModeler(config.DEFAULT_MODELING["random_state"])
                    res = m.cross_validate_classifier(X_clf, labels, method, cv_k, **kwargs)
                    k1, k2 = st.columns(2)
                    k1.metric("Exactitude (CV)", f"{res['accuracy']:.3f}")
                    k2.metric("F1 macro", f"{res['f1_macro']:.3f}")
                    st.plotly_chart(
                        viz.confusion_matrix_plot(
                            res["confusion_matrix"], res["class_names"]
                        ),
                        width="stretch",
                    )
                    st.session_state["clf_results"] = pd.DataFrame(
                        res["confusion_matrix"],
                        index=res["class_names"],
                        columns=res["class_names"],
                    )
                except Exception as exc:
                    logger.error("Erreur Classification : %s\n%s", exc, traceback.format_exc())
                    st.error(f"❌ Erreur Classification : {exc}")

    # ---------------------------------
    # Onglet Export
    # ---------------------------------

    with tab_export:
        st.subheader("Téléchargement des résultats")
        df_proc = pd.DataFrame(X_proc, index=dataset.sample_ids, columns=np.round(wn, 3))
        df_proc.index.name = "sample_id"

        sheets = {"Spectres_pretraites": df_proc}
        if not dataset.metadata.empty:
            sheets["Metadonnees"] = dataset.metadata.set_index(
                pd.Index(dataset.sample_ids, name="sample_id")
            )
        if "pls_results" in st.session_state:
            sheets["PLS"] = st.session_state["pls_results"].set_index("sample_id")
        if "lwpls_results" in st.session_state:
            sheets["LWPLS"] = st.session_state["lwpls_results"].set_index("sample_id")
        if "clf_results" in st.session_state:
            sheets["Confusion"] = st.session_state["clf_results"]
        if "pca_scores" in st.session_state:
            sc = st.session_state["pca_scores"]
            sheets["PCA_scores"] = pd.DataFrame(
                sc,
                index=dataset.sample_ids,
                columns=[f"PC{i + 1}" for i in range(sc.shape[1])],
            )

        c1, c2 = st.columns(2)
        c1.download_button(
            "⬇️ Spectres prétraités (CSV)",
            dataframe_to_csv_bytes(df_proc),
            "spectres_pretraites.csv",
            "text/csv",
        )
        c2.download_button(
            "⬇️ Tous les résultats (Excel)",
            dataframes_to_excel_bytes(sheets),
            "resultats_spectraux.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

        with st.expander("Paramètres de prétraitement utilisés"):
            st.json({k: _jsonable(v) for k, v in params.items()})


if __name__ == "__main__":
    main()