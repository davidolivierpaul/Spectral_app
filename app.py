"""
Spectral Analysis App - Main Streamlit application.

Provides an interactive interface for loading, processing, visualizing
and modeling spectral data (Raman, NIR, IR, UV-Vis, ...).

Run with:
    streamlit run app.py
"""

import io
import traceback

import numpy as np
import pandas as pd
import streamlit as st

import config
from src.data_loader import SpectralDataLoader, SpectralDataset
from src.modeling import SpectralModeler
from src.preprocessing import SpectralPreprocessor
from src.utils import (
    dataframe_to_csv_bytes,
    dataframes_to_excel_bytes,
    get_logger,
    setup_logging,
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

# ---------------------------------
# Fonctions utilitaires (cache)
# ---------------------------------


@st.cache_data(show_spinner="Chargement du fichier...")
def load_file(file_bytes: bytes, filename: str) -> SpectralDataset:
    """Charge et valide un fichier uploadé (résultat mis en cache)."""
    return SpectralDataLoader().load(io.BytesIO(file_bytes), filename=filename)


def sidebar_preprocessing(wn_min: float, wn_max: float) -> dict:
    """Construit l'interface de sélection du prétraitement et retourne les paramètres."""
    st.sidebar.header("🧪 Prétraitement")
    p = dict(config.DEFAULT_PREPROCESSING)

    with st.sidebar.expander("Région spectrale", expanded=False):
        region = st.slider(
            "Plage (cm-1)",
            float(wn_min),
            float(wn_max),
            (float(wn_min), float(wn_max)),
        )
        p["region"] = region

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
# Application principale
# ---------------------------------


def main() -> None:
    st.title(f"{config.APP_ICON} {config.APP_TITLE}")
    st.caption(f"Version {config.APP_VERSION}")

    # --- upload ----
    st.sidebar.header("📁 Données")
    uploaded = st.sidebar.file_uploader(
        "Charger un fichier spectral",
        type=config.ALLOWED_EXTENSIONS,
        help="CSV / Excel : colonnes numériques = nombres d'ondes, autres colonnes = métadonnées.",
    )
    if uploaded is None:
        st.info(
            "Chargez un fichier CSV/Excel dans la barre latérale pour commencer. "
            "Vous pouvez générer des données d'exemple avec "
            "`python generate_sample_data.py`."
        )
        return

    try:
        dataset = load_file(uploaded.getvalue(), uploaded.name)
    except Exception as exc:
        logger.error("Erreur de chargement : %s\n%s", exc, traceback.format_exc())
        st.error(f"❌ Impossible de charger le fichier : {exc}")
        return

    st.sidebar.success(f"{dataset.n_samples} spectres x {dataset.n_features} points")

    # --- prétraitement ----
    params = sidebar_preprocessing(dataset.wavenumbers.min(), dataset.wavenumbers.max())

    try:
        pre = SpectralPreprocessor(dataset.wavenumbers)
        X_raw, wn = pre.select_region(dataset.X, dataset.wavenumbers, *params["region"])
        pre = SpectralPreprocessor(wn)
        X_proc = pre.apply_pipeline(X_raw, dict(params))
    except Exception as exc:
        logger.error("Erreur de prétraitement : %s\n%s", exc, traceback.format_exc())
        st.error(f"❌ Erreur de prétraitement : {exc}")
        return

    num_cols = SpectralDataLoader.get_numeric_metadata(dataset)
    cat_cols = SpectralDataLoader.get_categorical_metadata(dataset)

    tab_viz, tab_pca, tab_pls, tab_clf, tab_export = st.tabs(
        ["📈 Visualisation", "🔍 PCA", "📉 Régression PLS", "🏷️ Classification", "💾 Export"]
    )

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
    # Onglet PLS
    # ---------------------------------

    with tab_pls:
        if not num_cols:
            st.info("Aucune colonne numérique de métadonnées disponible comme cible.")
        else:
            target = st.selectbox("Variable cible", num_cols, key="pls_target")
            y = dataset.metadata[target].to_numpy(dtype=float)
            c1, c2 = st.columns(2)
            n_lv = c1.slider(
                "Variables latentes", 1, 20, config.DEFAULT_MODELING["pls_n_components"]
            )
            folds = c2.slider(
                "Plis de validation croisée", 2, 10, config.DEFAULT_MODELING["cv_folds"]
            )

            if st.button("Lancer la PLS", type="primary"):
                try:
                    m = SpectralModeler(config.DEFAULT_MODELING["random_state"])
                    m.fit_pls(X_proc, y, n_lv, cross_validate=False)
                    y_cal = m.predict(X_proc)
                    cal = m.get_metrics(y, y_cal)
                    cv_res = m.cross_validate_pls(X_proc, y, n_lv, folds)

                    k1, k2, k3, k4 = st.columns(4)
                    k1.metric("R² (calibration)", f"{cal['R2']:.3f}")
                    k2.metric("RMSEC", f"{cal['RMSE']:.3f}")
                    k3.metric("Q² (CV)", f"{cv_res['R2_cv']:.3f}")
                    k4.metric("RMSECV", f"{cv_res['RMSECV']:.3f}")

                    c1, c2 = st.columns(2)
                    with c1:
                        st.plotly_chart(
                            viz.predicted_vs_actual_plot(
                                y, cv_res["y_pred_cv"], "Prédit vs Mesuré (CV)"
                            ),
                            width="stretch",
                        )
                    with c2:
                        st.plotly_chart(
                            viz.pls_coefficients_plot(m.get_pls_coefficients(), wn),
                            width="stretch",
                        )
                    st.session_state["pls_results"] = pd.DataFrame(
                        {
                            "sample_id": dataset.sample_ids,
                            "mesure": y,
                            "predit_calibration": np.ravel(y_cal),
                            "predit_cv": np.ravel(cv_res["y_pred_cv"]),
                        }
                    )
                except Exception as exc:
                    logger.error("Erreur PLS : %s\n%s", exc, traceback.format_exc())
                    st.error(f"❌ Erreur PLS : {exc}")

    # ---------------------------------
    # Onglet Classification
    # ---------------------------------

    with tab_clf:
        if not cat_cols:
            st.info("Aucune colonne catégorielle de métadonnées disponible.")
        else:
            label_col = st.selectbox("Variable de classe", cat_cols, key="clf_target")
            labels = dataset.metadata[label_col].astype(str).to_numpy()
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
                    res = m.cross_validate_classifier(X_proc, labels, method, cv_k, **kwargs)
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
            st.json({k: (list(v) if isinstance(v, tuple) else v) for k, v in params.items()})


if __name__ == "__main__":
    main()