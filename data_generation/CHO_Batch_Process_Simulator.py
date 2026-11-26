"""
CHO Cell Bioreactor Batch Process Simulator
Simulates a CHO (Chinese Hamster Ovary) cell bioreactor batch process
with realistic spectral features and process variable correlations.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class CHOBioreactorSimulator:
    """
    Simulates a CHO cell culture batch process with correlated Raman spectra.

    Based on typical CHO fed-batch bioprocessing parameters:
    - Culture duration: 10-14 days
    - VCD peak: 10-20 x10^6 cells/mL
    - Product titer: 1-5 g/L
    - Glucose control: 3-6 g/L
    - Lactate metabolism shift
    """

    def __init__(self, duration_hours=336, sampling_interval_hours=4, seed=42, decimals=3):
        """
        Parameters
        ----------
        duration_hours : int
            Total batch duration (default: 336 h = 14 days)
        sampling_interval_hours : float
            Time between samples (default: 4 h)
        seed : int
            Random seed for reproducibility
        decimals : int or None
            Number of decimals kept in the process data and the spectra
            (default: 3). Use None to keep full precision.
        """
        self.decimals = decimals
        self.duration = duration_hours
        self.interval = sampling_interval_hours
        self.n_samples = int(duration_hours / sampling_interval_hours) + 1
        self.time = np.linspace(0, duration_hours, self.n_samples)
        np.random.seed(seed)

        # Raman spectral parameters
        self.wavenumber_range = (600, 1800)
        self.n_wavenumbers = 1200
        self.wavenumbers = np.linspace(*self.wavenumber_range, self.n_wavenumbers)

        # Process parameters
        self.process_data = None
        self.spectra = None

    def simulate_cell_growth(self):
        """
        Simulates VCD with lag, exponential, stationary, and decline phases.
        Uses logistic growth model with death phase.
        """
        t = self.time

        # Growth parameters
        vcd_max = 15.0 + np.random.normal(0, 1.5)   # 10^6 cells/mL
        mu_max = 0.035                              # h^-1 (doubling time ~20 h)
        lag_time = 24 + np.random.normal(0, 4)
        t_mid = 96 + np.random.normal(0, 8)         # logistic midpoint (h)
        peak_time = 200 + np.random.normal(0, 20)   # start of decline (h)
        death_rate = 0.008

        # Logistic growth
        vcd = vcd_max / (1 + np.exp(-mu_max * (t - t_mid)))

        # Add lag phase
        lag_mask = t < lag_time
        vcd[lag_mask] = 0.5 * (1 + np.tanh((t[lag_mask] - lag_time / 2) / 5))

        # Add death phase
        decline_mask = t > peak_time
        vcd[decline_mask] *= np.exp(-death_rate * (t[decline_mask] - peak_time))

        # Add biological noise
        vcd += np.random.normal(0, 0.2, len(t))
        vcd = np.clip(vcd, 0.5, vcd_max)

        return vcd

    def simulate_viability(self, vcd):
        """
        Cell viability (%) decreases over time, especially in decline phase.
        """
        t = self.time

        # High viability in growth phase, slow drift down
        viability = 98 - 0.0015 * t**1.5

        # Accelerated decline after the VCD peak
        t_peak = t[np.argmax(vcd)]
        decline = t > t_peak
        viability[decline] -= 0.08 * (t[decline] - t_peak)

        viability += np.random.normal(0, 0.5, len(t))
        viability = np.clip(viability, 65, 99)

        return viability

    def simulate_glucose(self, vcd):
        """
        Glucose with feeding strategy to maintain 3-6 g/L.
        Consumption rate proportional to VCD.
        """
        t = self.time
        glucose = np.zeros(len(t))
        glucose[0] = 5.0                    # Initial concentration (g/L)

        dt = self.interval
        q_glc = 0.012                       # g/L/h per 10^6 cells/mL
        feed_rate = 0.15                    # Feeding rate to maintain glucose

        for i in range(1, len(t)):
            consumption = q_glc * vcd[i - 1] * dt
            feeding = feed_rate * (6 - glucose[i - 1]) * dt if glucose[i - 1] < 5 else 0
            glucose[i] = glucose[i - 1] - consumption + feeding
            glucose[i] = np.clip(glucose[i], 0.5, 8)
        glucose += np.random.normal(0, 0.15, len(t))
        return np.clip(glucose, 0, 10)

    def simulate_lactate(self, vcd, glucose):
        """
        Lactate: production in exponential phase, consumption in stationary.
        Metabolic shift typical of CHO cells.
        """
        t = self.time
        lactate = np.zeros(len(t))
        dt = self.interval

        # Metabolic shift: when VCD first reaches 80% of its maximum
        shift_idx = np.argmax(vcd >= 0.8 * vcd.max())

        for i in range(1, len(t)):
            if i < shift_idx and glucose[i] > 2:
                # Production proportional to VCD
                production = 0.005 * vcd[i] * dt
            else:
                # Consumption phase (lactate shift)
                production = -0.08 * lactate[i - 1] * dt

            lactate[i] = lactate[i - 1] + production
            lactate[i] = np.clip(lactate[i], 0, 6)

        lactate += np.random.normal(0, 0.1, len(t))
        return np.clip(lactate, 0, 8)

    def simulate_glutamine(self):
        """
        Glutamine: exponential decay due to consumption and instability.
        """
        t = self.time
        gln_0 = 6.0                     # mM
        k_decay = 0.012                 # h^-1

        glutamine = gln_0 * np.exp(-k_decay * t)
        glutamine += np.random.normal(0, 0.1, len(t))
        return np.clip(glutamine, 0, gln_0)

    def simulate_glutamate(self, glutamine):
        """
        Glutamate: accumulates as glutamine degrades.
        """
        gln_0 = 6.0
        glutamate = (gln_0 - glutamine) * 0.7
        glutamate += np.random.normal(0, 0.15, len(self.time))
        return np.clip(glutamate, 0, 8)

    def simulate_ammonia(self, vcd, glutamine):
        """
        Ammonia: toxic byproduct from glutamine metabolism.
        """
        t = self.time
        ammonia = np.zeros(len(t))
        dt = self.interval

        for i in range(1, len(t)):
            production = 0.001 * vcd[i] * dt + 0.002 * (6 - glutamine[i]) * dt
            ammonia[i] = ammonia[i - 1] + production

        ammonia += np.random.normal(0, 0.1, len(t))
        return np.clip(ammonia, 0, 8)

    def simulate_product_titer(self, vcd, viability):
        """
        Product (IgG) titer: accumulates with viable cell mass.
        Specific productivity (qP) increases over time.
        """
        t = self.time
        titer = np.zeros(len(t))
        dt = self.interval

        for i in range(1, len(t)):
            # Specific productivity increases in stationary phase
            qP = 0.001 * (1 + 0.5 * np.tanh((t[i] - 150) / 50))   # g/L/h per 10^6 cells/mL
            production = qP * vcd[i] * (viability[i] / 100) * dt
            titer[i] = titer[i - 1] + production
        titer += np.random.normal(0, 0.02, len(t))
        return np.clip(titer, 0, 6)

    def simulate_pH(self, lactate, ammonia):
        """
        pH: controlled around 7.0, influenced by lactate and ammonia.
        """
        pH_setpoint = 7.0
        pH = pH_setpoint - 0.05 * lactate + 0.03 * ammonia

        # Control noise
        pH += np.random.normal(0, 0.03, len(self.time))
        return np.clip(pH, 6.7, 7.3)

    def simulate_DO(self):
        """
        Dissolved oxygen: controlled at setpoint with oscillations.
        """
        t = self.time
        DO_setpoint = 40                        # %

        DO = DO_setpoint + 5 * np.sin(0.05 * t) + 3 * np.sin(0.15 * t)
        DO += np.random.normal(0, 1.5, len(t))
        return np.clip(DO, 25, 60)

    def simulate_osmolality(self, vcd):
        """
        Osmolality: increases with feeding and metabolite accumulation.
        """
        osmo_0 = 290                            # mOsm/kg
        osmo = osmo_0 + 0.25 * self.time + 2 * vcd
        osmo += np.random.normal(0, 3, len(self.time))
        return np.clip(osmo, 280, 400)

    def simulate_temperature(self):
        """
        Temperature: tightly controlled at 37 °C.
        """
        return 37.0 + np.random.normal(0, 0.1, len(self.time))

    def run_process_simulation(self):
        """
        Runs complete process simulation with all variables.
        """
        print("Simulating CHO batch process...")

        # Cell growth and viability
        vcd = self.simulate_cell_growth()
        viability = self.simulate_viability(vcd)

        # Nutrients and metabolites
        glucose = self.simulate_glucose(vcd)
        lactate = self.simulate_lactate(vcd, glucose)
        glutamine = self.simulate_glutamine()
        glutamate = self.simulate_glutamate(glutamine)
        ammonia = self.simulate_ammonia(vcd, glutamine)

        # Product
        titer = self.simulate_product_titer(vcd, viability)

        # Process parameters
        pH = self.simulate_pH(lactate, ammonia)
        DO = self.simulate_DO()
        osmolality = self.simulate_osmolality(vcd)
        temperature = self.simulate_temperature()

        # Compile into DataFrame
        self.process_data = pd.DataFrame({
            'time_h': self.time,
            'VCD_e6_cells_mL': vcd,
            'viability_pct': viability,
            'glucose_g_L': glucose,
            'lactate_g_L': lactate,
            'glutamine_mM': glutamine,
            'glutamate_mM': glutamate,
            'ammonia_mM': ammonia,
            'titer_g_L': titer,
            'pH': pH,
            'DO_pct': DO,
            'osmolality_mOsm_kg': osmolality,
            'temperature_C': temperature,
        })

        # Round numeric columns
        if self.decimals is not None:
            num_cols = self.process_data.select_dtypes('number').columns
            self.process_data[num_cols] = self.process_data[num_cols].round(self.decimals)

        # Add process phase labels
        self.process_data['phase'] = pd.cut(
            self.time,
            bins=[0, 48, 144, 264, self.duration],
            labels=['Lag', 'Exponential', 'Stationary', 'Decline'],
            include_lowest=True,
        )

        print(f"  Process simulation complete: {self.n_samples} samples over {self.duration} h")
        return self.process_data

    def lorentzian_peak(self, wn, center, width, amplitude):
        """Lorentzian peak shape for Raman bands."""
        return amplitude / (1 + ((wn - center) / (width / 2))**2)

    def generate_raman_spectrum(self, analytes):
        """
        Generates a synthetic Raman spectrum based on analyte concentrations.
        Key Raman bands for CHO bioprocessing:
        - Glucose: 1125, 1064, 1340 cm-1
        - Lactate: 1044, 1090, 855 cm-1
        - Glutamine: 1410, 875 cm-1
        - Proteins (VCD): 1658 (Amide I), 1268 (Amide III), 1004 (Phe)
        - Lipids: 1300, 1440 cm-1
        - DNA/RNA: 785, 1090 cm-1
        """
        wn = self.wavenumbers
        spectrum = np.zeros(len(wn))

        # Normalize concentrations
        norm = {
            'glucose': analytes['glucose_g_L'] / 6.0,
            'lactate': analytes['lactate_g_L'] / 4.0,
            'glutamine': analytes['glutamine_mM'] / 6.0,
            'glutamate': analytes['glutamate_mM'] / 5.0,
            'vcd': analytes['VCD_e6_cells_mL'] / 15.0,
            'viability': analytes['viability_pct'] / 98.0,
            'titer': analytes['titer_g_L'] / 3.0,
        }

        # Raman band definitions: (center, width, analyte, relative_intensity)
        bands = [
            (760, 12, 'vcd', 0.6),                          # Tryptophan
            (785, 10, 'vcd', 0.8),                          # DNA/RNA
            (855, 10, 'lactate', 0.4),                      # Lactate
            (875, 12, 'glutamine', 0.5),                    # Glutamine
            (1004, 8, 'vcd', 1.0),                          # Phenylalanine (reference)
            (1044, 12, 'lactate', 1.0),                     # Lactate (main)
            (1064, 10, 'glucose', 0.7),                     # Glucose
            (1090, 10, 'vcd', 0.5),                         # DNA/RNA, Lactate
            (1125, 12, 'glucose', 1.0),                     # Glucose (main)
            (1260, 15, 'vcd', 0.7),                         # Amide III
            (1300, 15, 'viability', 0.6),                   # Lipids
            (1340, 10, 'glucose', 0.5),                     # Glucose
            (1360, 12, 'vcd', 0.4),                         # Tryptophan
            (1400, 12, 'glutamate', 0.8),                   # Glutamate
            (1410, 12, 'glutamine', 1.0),                   # Glutamine (main)
            (1440, 12, 'viability', 0.7),                   # Lipids
            (1450, 10, 'vcd', 0.6),                         # CH2 deformation
            (1640, 40, None, 0.3),                          # Water (broad)
            (1650, 18, 'titer', 0.9),                       # Amide I (protein/IgG)
        ]

        # Add all Raman bands
        for center, width, analyte, rel_int in bands:
            if analyte is not None:
                amplitude = rel_int * norm[analyte] * (1 + 0.03 * np.random.randn())
            else:
                amplitude = rel_int
            spectrum += self.lorentzian_peak(wn, center, width, amplitude)

        # Fluorescence background (polynomial baseline)
        x_norm = (wn - self.wavenumber_range[0]) / (self.wavenumber_range[1] - self.wavenumber_range[0])
        baseline_coeffs = np.random.randn(4) * [0.05, 0.1, 0.08, 0.03]
        spectrum += np.polyval(baseline_coeffs, x_norm) + 0.15

        # Shot noise (Poisson)
        spectrum = np.random.poisson(np.clip(spectrum * 1000, 0, None)) / 1000

        # Detector noise (Gaussian)
        spectrum += 0.02 * np.random.randn(len(wn))
        return np.clip(spectrum, 0, None)

    def generate_all_spectra(self):
        """
        Generates Raman spectra for all time points in the process.
        """
        if self.process_data is None:
            raise ValueError("Run process simulation first using run_process_simulation()")
        print("Generating Raman spectra...")
        spectra_list = []

        for _, row in self.process_data.iterrows():
            spectrum = self.generate_raman_spectrum(row.to_dict())
            spectra_list.append(spectrum)

        self.spectra = np.array(spectra_list)
        if self.decimals is not None:
            self.spectra = np.round(self.spectra, self.decimals)
        print(f"  Generated {len(spectra_list)} spectra x {self.n_wavenumbers} wavenumbers")
        return self.spectra

    def export_data(self, prefix="cho_batch"):
        """
        Exports process data and spectra to CSV and Excel files.
        """
        if self.process_data is None or self.spectra is None:
            raise ValueError("Run simulations first")

        # Process metadata
        self.process_data.to_csv(f"{prefix}_process_data.csv", index=False)

        # Spectra
        wn_cols = [f"wn_{wn:.1f}" for wn in self.wavenumbers]
        df_spectra = pd.DataFrame(self.spectra, columns=wn_cols)
        df_spectra.to_csv(f"{prefix}_raman_spectra.csv", index=False)

        # Combined Excel
        with pd.ExcelWriter(f"{prefix}_complete.xlsx", engine='openpyxl') as writer:
            self.process_data.to_excel(writer, sheet_name='Process_Data', index=False)
            df_spectra.iloc[:, :100].to_excel(writer, sheet_name='Spectra_Preview', index=False)

            # Summary
            summary = pd.DataFrame({
                'Parameter': ['Duration (h)', 'Samples', 'Interval (h)', 'Wavenumbers', 'WN Range'],
                'Value': [self.duration, self.n_samples, self.interval, self.n_wavenumbers,
                          f"{self.wavenumber_range[0]}-{self.wavenumber_range[1]}"],
            })
            summary.to_excel(writer, sheet_name='Summary', index=False)

        print("  Data exported:")
        print(f"    - {prefix}_process_data.csv")
        print(f"    - {prefix}_raman_spectra.csv")
        print(f"    - {prefix}_complete.xlsx")

    def plot_process_overview(self, save=True, filename="cho_process_overview.png"):
        """
        Creates comprehensive process trajectory plots.
        """
        if self.process_data is None:
            raise ValueError("Run process simulation first")

        fig, axes = plt.subplots(3, 3, figsize=(16, 12))
        fig.suptitle('CHO Batch Process Overview', fontsize=16, fontweight='bold')

        t = self.process_data['time_h']

        # Plot 1: VCD and Viability
        ax = axes[0, 0]
        ax.plot(t, self.process_data['VCD_e6_cells_mL'], 'b-', linewidth=2, label='VCD')
        ax.set_ylabel('VCD (10$^6$ cells/mL)', color='b')
        ax.tick_params(axis='y', labelcolor='b')
        ax2 = ax.twinx()
        ax2.plot(t, self.process_data['viability_pct'], 'r--', linewidth=2, label='Viability')
        ax2.set_ylabel('Viability (%)', color='r')
        ax2.tick_params(axis='y', labelcolor='r')
        ax.set_title('Cell Growth & Viability')
        ax.grid(alpha=0.3)

        # Plot 2: Glucose and Lactate
        ax = axes[0, 1]
        ax.plot(t, self.process_data['glucose_g_L'], 'g-', linewidth=2, label='Glucose')
        ax.plot(t, self.process_data['lactate_g_L'], 'm-', linewidth=2, label='Lactate')
        ax.set_ylabel('Concentration (g/L)')
        ax.set_title('Glucose & Lactate')
        ax.legend()
        ax.grid(alpha=0.3)

        # Plot 3: Glutamine and Glutamate
        ax = axes[0, 2]
        ax.plot(t, self.process_data['glutamine_mM'], 'c-', linewidth=2, label='Glutamine')
        ax.plot(t, self.process_data['glutamate_mM'], 'orange', linewidth=2, label='Glutamate')
        ax.set_ylabel('Concentration (mM)')
        ax.set_title('Glutamine & Glutamate')
        ax.legend()
        ax.grid(alpha=0.3)

        # Plot 4: Product Titer
        ax = axes[1, 0]
        ax.plot(t, self.process_data['titer_g_L'], 'purple', linewidth=2)
        ax.set_ylabel('Titer (g/L)')
        ax.set_title('Product (IgG) Titer')
        ax.grid(alpha=0.3)

        # Plot 5: pH
        ax = axes[1, 1]
        ax.plot(t, self.process_data['pH'], 'brown', linewidth=2)
        ax.axhline(7.0, color='k', linestyle='-.', alpha=0.5, label='Setpoint')
        ax.set_ylabel('pH')
        ax.set_title('pH Control')
        ax.legend()
        ax.grid(alpha=0.3)

        # Plot 6: DO
        ax = axes[1, 2]
        ax.plot(t, self.process_data['DO_pct'], 'teal', linewidth=2)
        ax.set_ylabel('DO (%)')
        ax.set_title('Dissolved Oxygen')
        ax.grid(alpha=0.3)

        # Plot 7: Osmolality
        ax = axes[2, 0]
        ax.plot(t, self.process_data['osmolality_mOsm_kg'], 'navy', linewidth=2)
        ax.set_ylabel('Osmolality (mOsm/kg)')
        ax.set_xlabel('Time (h)')
        ax.set_title('Osmolality')
        ax.grid(alpha=0.3)

        # Plot 8: Ammonia
        ax = axes[2, 1]
        ax.plot(t, self.process_data['ammonia_mM'], 'red', linewidth=2)
        ax.set_ylabel('Ammonia (mM)')
        ax.set_xlabel('Time (h)')
        ax.set_title('Ammonia Accumulation')
        ax.grid(alpha=0.3)

        # Plot 9: Phase diagram
        ax = axes[2, 2]
        phases = self.process_data['phase'].cat.codes
        scatter = ax.scatter(self.process_data['glucose_g_L'],
                             self.process_data['VCD_e6_cells_mL'],
                             c=phases, cmap='viridis', s=50, alpha=0.7)
        ax.set_xlabel('Glucose (g/L)')
        ax.set_ylabel('VCD (10$^6$ cells/mL)')
        ax.set_title('Process Phase Diagram')
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Phase')
        ax.grid(alpha=0.3)

        plt.tight_layout()

        if save:
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"  Plot saved: {filename}")

        plt.show()

    def plot_spectra_overview(self, save=True, filename="raman_spectra_overview.png"):
        """
        Plots Raman spectra colored by process phase.
        """
        if self.spectra is None:
            raise ValueError("Generate spectra first using generate_all_spectra()")

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Raman Spectra Overview', fontsize=16, fontweight='bold')

        # Plot 1: All spectra
        ax = axes[0, 0]
        for i in range(0, len(self.spectra), max(1, len(self.spectra) // 20)):
            ax.plot(self.wavenumbers, self.spectra[i], alpha=0.3, linewidth=0.5)
        ax.set_xlabel('Wavenumber (cm$^{-1}$)')
        ax.set_ylabel('Intensity (a.u.)')
        ax.set_title('All Spectra')
        ax.grid(alpha=0.3)

        # Plot 2: Mean spectrum with std
        ax = axes[0, 1]
        mean_spec = np.mean(self.spectra, axis=0)
        std_spec = np.std(self.spectra, axis=0)
        ax.plot(self.wavenumbers, mean_spec, 'b-', linewidth=2, label='Mean')
        ax.fill_between(self.wavenumbers, mean_spec - std_spec, mean_spec + std_spec,
                        alpha=0.3, label='+/-1 std')
        ax.set_xlabel('Wavenumber (cm$^{-1}$)')
        ax.set_ylabel('Intensity (a.u.)')
        ax.set_title('Mean Spectrum +/- Std Dev')
        ax.legend()
        ax.grid(alpha=0.3)

        # Plot 3: Spectra by phase
        ax = axes[1, 0]
        phases = self.process_data['phase'].cat.categories
        colors = ['blue', 'green', 'orange', 'red']
        for phase, color in zip(phases, colors):
            mask = (self.process_data['phase'] == phase).values
            if not mask.any():
                continue
            mean_phase = np.mean(self.spectra[mask], axis=0)
            ax.plot(self.wavenumbers, mean_phase, color=color, linewidth=2,
                    label=phase, alpha=0.8)
        ax.set_xlabel('Wavenumber (cm$^{-1}$)')
        ax.set_ylabel('Intensity (a.u.)')
        ax.set_title('Mean Spectra by Process Phase')
        ax.legend()
        ax.grid(alpha=0.3)

        # Plot 4: Key peaks annotation
        ax = axes[1, 1]
        ax.plot(self.wavenumbers, mean_spec, 'k-', linewidth=2)

        key_peaks = {
            1004: 'Phe',
            1044: 'Lactate',
            1125: 'Glucose',
            1260: 'Amide III',
            1410: 'Glutamine',
            1650: 'Amide I',
        }
        for wn, label in key_peaks.items():
            idx = np.argmin(np.abs(self.wavenumbers - wn))
            ax.annotate(label, xy=(wn, mean_spec[idx]),
                        xytext=(wn, mean_spec[idx] * 1.1),
                        arrowprops=dict(arrowstyle='->', color='red'),
                        fontsize=9, ha='center')

        ax.set_xlabel('Wavenumber (cm$^{-1}$)')
        ax.set_ylabel('Intensity (a.u.)')
        ax.set_title('Peak Assignments')
        ax.grid(alpha=0.3)

        plt.tight_layout()

        if save:
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"  Plot saved: {filename}")

        plt.show()


# ------------------------------------------------------
# EXAMPLE USAGE
# ------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("CHO BIOREACTOR BATCH SIMULATOR")
    print("=" * 60)

    # Initialize simulator
    sim = CHOBioreactorSimulator(
        duration_hours=336,             # 14 days
        sampling_interval_hours=4,
        seed=42,
    )

    # Run process simulation
    process_df = sim.run_process_simulation()

    # Generate Raman spectra
    spectra = sim.generate_all_spectra()

    # Export data
    sim.export_data(prefix="cho_batch_simulation")

    # Create visualizations
    sim.plot_process_overview(save=True)
    sim.plot_spectra_overview(save=True)

    # Display summary statistics
    print("\n" + "=" * 60)
    print("PROCESS SUMMARY STATISTICS")
    print("=" * 60)
    print(process_df.describe().round(2))

    print("\nSimulation complete!")
    print(f"  Total samples: {len(process_df)}")
    print(f"  Duration: {sim.duration} hours ({sim.duration / 24:.1f} days)")
    print(f"  Spectral range: {sim.wavenumber_range[0]}-{sim.wavenumber_range[1]} cm-1")