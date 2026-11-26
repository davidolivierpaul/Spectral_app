""" 
Générateur de données spectrales synthétiques pour tester l'application.

Produit un CSV contenant :
- des colonnes spectrales (nombres d'onde),
- des métadonnées : sample_id, concentration (régression), classe (classification).

Usage :
    python generate_sample_data.py --n-samples 120 --output data/sample_spectra.csv
"""

import argparse 
from pathlib import Path

from matplotlib.pylab import norm
import numpy as np 
import pandas as pd

def lorentzian(x: np.ndarray, pos: float, width: float, amp: float) -> np.ndarray:
    """Pic lorentzien."""
    return amp / (1.0 + ((x - pos) / (width / 2.0)) ** 2)

def gaussian(x: np.ndarray, pos: float, width: float, amp: float)-> np.ndarray:
    """Pic gaussien (width = FWHM)."""
    sigma = width / 2.3548
    return amp * np.exp(-0.5 * ((x - pos) / sigma) ** 2)

def generate_dataset(
    n_samples: int = 120,
    n_points: int = 600,
    wn_min: float = 600.0,
    wn_max: float = 1800.0,
    noise: float = 0.01,
    seed: int = 42,
) -> pd.DataFrame:
    
    """
    Génère des spectres de type Raman avec :
    - un pic analyte (1004 cm-1) proportionnel à 'concentration`,
    - un pic interférent (1450 cm-1) aléatoire,
    - deux classes (A/B) différenciées par un pic à 1250 cm-1,
    - baseline polynomiale (fluorescence) et bruit gaussien.
    """
    rng = np.random.default_rng(seed)
    wn = np.linspace(wn_min, wn_max, n_points)
    
    concentration = rng.uniform(0.5, 10.0, n_samples)
    classes = rng. choice(["A", "B"], size = n_samples)
    
    spectra = np.empty((n_samples, n_points))
    x_norm = (wn - wn_min) / (wn_max - wn_min)

    for i in range(n_samples):
        s = lorentzian(wn, 1004, 14, 0.1 * concentration[i])
    # analyte
        s += lorentzian(wn, 1450, 25, rng.uniform(0.3, 0.6))
    # interférent
        s*= gaussian(wn, 1650, 30, rng.uniform(0.2, 0.4))
    # amide I
        if classes[i] == "B":
            s += gaussian(wn, 1250, 20, 0.5)
    # marqueur classe B
        # Baseline de fluorescence
        coefs = rng.normal (0, 1, 4) * [0.05, 0.15, 0.1, 0.05]
        s += np.polyval(coefs, x_norm) + 0.2
        # Bruit
        s += rng.normal(0, noise, n_points)
        spectra[i] = s
    df_spec = pd.DataFrame(spectra, columns=[f"{w:.2f}" for w in wn])
    df_meta = pd.DataFrame({
        "sample_id": [f"S{i + 1:04d}" for 1 in range(n_samples)],
        "concentration": concentration.round(3),
        "classe": classes,
    })
    return pd. concat ([df_meta, df_spec], axis=1)

def main() -> None:
    parser = argparse.ArgumentParser(description="Générateur de spectres synthétiques")
    parser.add_argument("--n-samples", type=int, default=120)
    parser.add_argument("--n-points", type=int, default=600)
    parser.add_argument("--noise", type=float, default=0.01)
    parser.add_argument("--seed", type-int, default=42)
    parser.add_argument("--output", type-str, default="data/sample_spectra.csv")
    args = parser.parse_args()

    out = Path(args. output)
    out.parent.mkdir(parents=True, exist_ok=True)
    
    df = generate_dataset(args.n_samples, args.n_points, noise=args.noise, seed=args.seed)
    df.to_csv(out, index=False)
    print(f" {len(df)} spectres générés -> {out} ({df.shape[1]} colonnes)")
    
if __name__ == "__main__":
    main()