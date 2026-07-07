"""
master_analysis.py
===================
THE SINGLE SCRIPT TO RUN. Ties everything together:

1. Loads your 3 real measured spectra (300/350/400 mC)
2. Fits each one individually (delta_n, period_nm, k_abs) - this is
   "reading off the real physics" from each measurement, sample by sample
3. Fits K in:  period_nm = K * charge_mC   <- restores REAL sensitivity
   to charge_mC, using Faraday's-law-motivated physics (see chat explanation)
4. Lets you predict color for ANY charge_mC (including ones you haven't
   fabricated yet) using that fitted K - this is the genuine
   "process parameter -> color" tool you were trying to build

HOW TO RUN
----------
1. Put this file, rugate_color_predictor.py, and your 3 CSVs in the same folder
2. Edit the SAMPLES list below: file paths, charge_mC, n_cycles for each
3. In a terminal, in that folder, run:
       python3 master_analysis.py
4. Read the printed table + look at the saved PNG figures
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from rugate_color_predictor import (fit_rugate_fixed_n0, fit_rugate_fixed_period,
                                     simulate_rugate_reflectance, spectrum_to_color, predict_color)
from process_model import fit_process_regression, predict_from_regression

plt.rcParams.update({'font.size': 11, 'font.family': 'serif', 'figure.dpi': 150})

# ======================================================================
# EDIT THIS: one entry per charge condition, each with a BEFORE (as-grown,
# widening_time=0) and AFTER (post pore-widening, widening_time=20 min)
# measured spectrum. This gives a real 3 (charge) x 2 (time) factorial
# dataset - enough to fit genuine trends for BOTH charge_mC and
# widening_time_min, not just charge_mC alone.
# ======================================================================
SAMPLE_PAIRS = [
    {'label': '300 mC', 'charge_mC': 300.0, 'n_cycles': 256,
     'csv_before': 'data_300mC_before.csv', 'csv_after': 'data_300mC_after.csv'},
    {'label': '350 mC', 'charge_mC': 350.0, 'n_cycles': 220,
     'csv_before': 'data_350mC_before.csv', 'csv_after': 'data_350mC_after.csv'},
    {'label': '400 mC', 'charge_mC': 400.0, 'n_cycles': 192,
     'csv_before': 'data_400mC_before.csv', 'csv_after': 'data_400mC_after.csv'},
]
WIDENING_TIME_MIN = 20.0   # your pore-widening (phosphoric acid) time
N0_FIXED = 1.58            # assumed n0 at widening_time=0 (as-grown, unwidened)


# ----------------------------------------------------------------------
# STEP 1: calibrate a "before" (as-grown) spectrum -> gives period_nm
# ----------------------------------------------------------------------
def load_spectrum(csv_path, wl_range=(400, 780)):
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    df = df.sort_values('Wavelength')
    vis = df[(df['Wavelength'] >= wl_range[0]) & (df['Wavelength'] <= wl_range[1])]
    return vis['Wavelength'].values.astype(float), vis['Reflectance'].values.astype(float)


def calibrate_before(csv_path, n_cycles, n0_fixed=N0_FIXED):
    wl, R = load_spectrum(csv_path)
    peak_wl = wl[np.argmax(R)]
    period_guess = peak_wl / (2 * n0_fixed)
    delta_n_fit, period_fit, k_abs_fit = fit_rugate_fixed_n0(
        wl, R, n_periods=n_cycles, n0_fixed=n0_fixed,
        initial_guess=(0.15, period_guess, 0.01)
    )
    return wl, R, delta_n_fit, period_fit, k_abs_fit


# ----------------------------------------------------------------------
# STEP 2: calibrate the matching "after" (widened) spectrum, with period
# HELD FIXED at the "before" value (widening doesn't change growth depth)
# ----------------------------------------------------------------------
def calibrate_after(csv_path, n_cycles, period_fixed, n0_start_guess):
    wl, R = load_spectrum(csv_path)
    n0_fit, delta_n_fit, k_abs_fit = fit_rugate_fixed_period(
        wl, R, n_periods=n_cycles, period_fixed=period_fixed,
        initial_guess=(n0_start_guess, 0.1, 0.02)
    )
    return wl, R, n0_fit, delta_n_fit, k_abs_fit


# ----------------------------------------------------------------------
# STEP 3: fit K in period_nm = K * charge_mC  (from the "before" spectra)
# ----------------------------------------------------------------------
def fit_charge_to_period(charge_values, period_values):
    charge_values = np.array(charge_values, dtype=float)
    period_values = np.array(period_values, dtype=float)
    K_origin = np.sum(charge_values * period_values) / np.sum(charge_values ** 2)
    print(f"\nFitted charge -> period relationship (from 'before' spectra):")
    print(f"  period_nm = {K_origin:.4f} * charge_mC")
    return K_origin


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
if __name__ == '__main__':
    rows = []  # calibration table: one row per (charge, time) real measurement

    for s in SAMPLE_PAIRS:
        print(f"\n--- {s['label']}: BEFORE (0 min) ---")
        wl_b, R_b, dn_b, period_b, k_b = calibrate_before(s['csv_before'], s['n_cycles'])
        rows.append({'label': s['label']+' before', 'charge_mC': s['charge_mC'],
                      'n_cycles': s['n_cycles'], 'widening_time_min': 0.0,
                      'n0': N0_FIXED, 'delta_n': dn_b, 'period_nm': period_b, 'k_abs': k_b,
                      'wl': wl_b, 'R': R_b})

        print(f"--- {s['label']}: AFTER ({WIDENING_TIME_MIN:.0f} min, period fixed at {period_b:.1f}nm) ---")
        wl_a, R_a, n0_a, dn_a, k_a = calibrate_after(s['csv_after'], s['n_cycles'],
                                                       period_fixed=period_b,
                                                       n0_start_guess=N0_FIXED - 0.05)
        rows.append({'label': s['label']+' after', 'charge_mC': s['charge_mC'],
                      'n_cycles': s['n_cycles'], 'widening_time_min': WIDENING_TIME_MIN,
                      'n0': n0_a, 'delta_n': dn_a, 'period_nm': period_b, 'k_abs': k_a,
                      'wl': wl_a, 'R': R_a})

    # --- charge -> period trend (from the 3 "before" rows only) ---
    before_rows = [r for r in rows if r['widening_time_min'] == 0.0]
    K_period = fit_charge_to_period([r['charge_mC'] for r in before_rows],
                                     [r['period_nm'] for r in before_rows])

    # --- n0 -> f(charge, widening_time) trend (from all 6 rows) ---
    print("\n" + "="*60)
    print("n0 REGRESSION: sensitivity to charge_mC AND widening_time_min")
    print("="*60)
    reg_n0 = fit_process_regression(rows, target='n0',
                                     predictors=('charge_mC', 'widening_time_min'))

    # --- summary table ---
    print("\n=== SUMMARY TABLE ===")
    print(f"{'Sample':<18}{'Charge':<8}{'Time(min)':<11}{'n0':<8}{'delta_n':<10}{'period(nm)':<12}{'k_abs':<8}")
    for r in rows:
        print(f"{r['label']:<18}{r['charge_mC']:<8.0f}{r['widening_time_min']:<11.0f}"
              f"{r['n0']:<8.3f}{r['delta_n']:<10.3f}{r['period_nm']:<12.1f}{r['k_abs']:<8.4f}")

    # --- validation figure: all 6 spectra, before/after paired ---
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharey=True)
    for col, s in enumerate(SAMPLE_PAIRS):
        for row_i, suffix in enumerate(['before', 'after']):
            r = next(x for x in rows if x['label'] == s['label']+' '+suffix)
            ax = axes[row_i, col]
            ax.scatter(r['wl'], r['R'], s=8, facecolors='none', edgecolors='black', label='Measured')
            wl_sim = np.linspace(400, 780, 400)
            R_sim = simulate_rugate_reflectance(r['n0'], r['delta_n'], r['period_nm'],
                                                 r['n_cycles'], wl_sim, k_abs=r['k_abs']) * 100
            ax.plot(wl_sim, R_sim, color='crimson', lw=1.4, label='Fitted model')
            ax.set_title(r['label'], fontsize=9.5)
            if row_i == 1:
                ax.set_xlabel('Wavelength (nm)')
            if col == 0:
                ax.set_ylabel('Reflectance (%)')
            ax.legend(fontsize=7, frameon=False)
    plt.tight_layout()
    plt.savefig('before_after_all6.png', dpi=300, bbox_inches='tight')
    print("\nSaved before_after_all6.png")

    # --- 2D prediction: charge_mC AND widening_time_min -> color ---
    def predict_2D(charge_mC, widening_time_min):
        period = K_period * charge_mC
        n0 = predict_from_regression(reg_n0, charge_mC=charge_mC, widening_time_min=widening_time_min)
        charges_known = [r['charge_mC'] for r in rows]
        dn = np.interp(charge_mC, sorted(set(charges_known)),
                        [np.mean([x['delta_n'] for x in rows if x['charge_mC']==c]) for c in sorted(set(charges_known))])
        k = np.interp(charge_mC, sorted(set(charges_known)),
                       [np.mean([x['k_abs'] for x in rows if x['charge_mC']==c]) for c in sorted(set(charges_known))])
        n_cycles = int(np.interp(charge_mC, [s['charge_mC'] for s in SAMPLE_PAIRS],
                                   [s['n_cycles'] for s in SAMPLE_PAIRS]))
        return n0, dn, period, n_cycles, k

    # example: predict at an UNTESTED combination
    test_charge, test_time = 400.0, 120.0
    n0_p, dn_p, period_p, N_p, k_p = predict_2D(test_charge, test_time)
    print(f"\n--- Genuine 2D prediction: charge_mC={test_charge}, widening_time_min={test_time} ---")
    predict_color(n0=n0_p, delta_n=dn_p, period_nm=period_p, n_periods=N_p, k_abs=k_p,
                  save_path='prediction_2D_example.png')


