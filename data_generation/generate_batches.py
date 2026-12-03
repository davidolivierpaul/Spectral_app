"""
Génère N batchs CHO avec CHOBioreactorSimulator et exporte trois CSV :
  - process data (une ligne par batch et par pas de temps)
  - spectres Raman (même lignes, dans le même ordre)
  - fichier cumulé : process data + spectres sur la même ligne
    (directement utilisable dans l'application Spectral App)

Les fichiers partagent les colonnes batch_id et time_h, ce qui permet de
les apparier ligne à ligne ou via une jointure.

Usage :
    python generate_batches.py
"""

import numpy as np
import pandas as pd

try:
    from data_generation.CHO_Batch_Process_Simulator import CHOBioreactorSimulator
except ImportError:
    from CHO_Batch_Process_Simulator import CHOBioreactorSimulator

# ----------------------------- Paramètres -----------------------------
N_BATCHES = 50
BASE_SEED = 42               # batch i utilise la graine BASE_SEED + i
DURATION_H = 336             # 14 jours
SIM_INTERVAL_H = 4           # pas de la simulation (garde la dynamique stable)
OUTPUT_INTERVAL_H = 12       # pas des fichiers exportés (mettre 4 pour tout garder)
PREFIX = "cho_50_batches"
# ----------------------------------------------------------------------


def generate_batches(
    n_batches=N_BATCHES,
    base_seed=BASE_SEED,
    duration_h=DURATION_H,
    sim_interval_h=SIM_INTERVAL_H,
    output_interval_h=OUTPUT_INTERVAL_H,
    progress_callback=None,
):
    """
    Génère n_batches batchs CHO.

    progress_callback(i, n) est appelé après chaque batch (utile pour l'UI).
    Retourne (process_all, spectra_all).
    """
    process_frames = []
    spectra_frames = []
    wn_cols = None

    for b in range(n_batches):
        sim = CHOBioreactorSimulator(
            duration_hours=duration_h,
            sampling_interval_hours=sim_interval_h,
            seed=base_seed + b,
        )
        process = sim.run_process_simulation()
        spectra = sim.generate_all_spectra()

        # Sous-échantillonnage au pas de sortie (même masque pour les deux)
        mask = (process["time_h"] % output_interval_h).round(6) == 0
        process = process[mask].reset_index(drop=True)
        spectra = spectra[mask.values]

        batch_id = f"B{b + 1:03d}"

        process = process.copy()
        process.insert(0, "batch_id", batch_id)
        process_frames.append(process)

        if wn_cols is None:
            wn_cols = [f"wn_{wn:.1f}" for wn in sim.wavenumbers]
        df_spec = pd.DataFrame(spectra, columns=wn_cols)
        df_spec.insert(0, "time_h", process["time_h"].values)
        df_spec.insert(0, "batch_id", batch_id)
        spectra_frames.append(df_spec)
        if progress_callback is not None:
            progress_callback(b + 1, n_batches)

    process_all = pd.concat(process_frames, ignore_index=True)
    spectra_all = pd.concat(spectra_frames, ignore_index=True)
    return process_all, spectra_all


def build_combined(process_all: pd.DataFrame, spectra_all: pd.DataFrame) -> pd.DataFrame:
    """
    Fusionne process data et spectres en un seul tableau (une ligne = un spectre
    avec ses variables de procédé).

    Colonnes : sample_id, batch_id, time_h, variables de procédé, phase, wn_*...
    """
    # Les deux tableaux ont les mêmes lignes dans le même ordre : on vérifie, puis on juxtapose
    keys = ["batch_id", "time_h"]
    if not process_all[keys].equals(spectra_all[keys]):
        raise ValueError("process data et spectres ne sont pas alignés (batch_id / time_h)")

    spectral_part = spectra_all.drop(columns=keys)
    combined = pd.concat([process_all, spectral_part], axis=1)

    sample_id = combined["batch_id"] + "_" + combined["time_h"].astype(int).astype(str).str.zfill(3) + "h"
    combined.insert(0, "sample_id", sample_id)
    return combined


if __name__ == "__main__":
    process_all, spectra_all = generate_batches()
    combined = build_combined(process_all, spectra_all)

    process_all.to_csv(f"{PREFIX}_process_data.csv", index=False)
    spectra_all.to_csv(f"{PREFIX}_raman_spectra.csv", index=False)
    combined.to_csv(f"{PREFIX}_combined.csv", index=False)

    print("\n" + "=" * 60)
    print(f"{N_BATCHES} batchs générés, pas de {OUTPUT_INTERVAL_H} h")
    print(f"Process data : {process_all.shape}  -> {PREFIX}_process_data.csv")
    print(f"Spectres     : {spectra_all.shape}  -> {PREFIX}_raman_spectra.csv")
    print(f"Cumulé       : {combined.shape}  -> {PREFIX}_combined.csv")