"""
process_model.py
=================
Replaces the single-sample script with a proper CALIBRATION TABLE:
one row per real fabricated sample, each row = process settings +
the rugate parameters fit to THAT sample's real measured spectrum.

A regression is then fit across the table to learn how process settings
(charge, cycles, amplitude, offset) actually influence (delta_n, period,
k_abs) - genuinely, from data, not guessed.

IMPORTANT AND HONEST LIMITATION:
A parameter can only show up as influential if it was actually VARIED
across your real samples. If amp_v and offset_v are the same in every
row of your table, the regression CANNOT and WILL NOT learn anything
about their effect - it will correctly report them as having zero
fitted sensitivity, because there is no data to support anything else.
This script detects that automatically and tells you, instead of
silently inventing a number (which was the original problem).

WORKFLOW
--------
1. For each real fabricated sample: load its measured spectrum,
   run fit_rugate_fixed_n0() to get (delta_n, period_nm, k_abs).
2. Add a row to CALIBRATION_TABLE with the process settings + fitted values.
3. Once you have >= 2-3 samples where a given process parameter varies,
   fit_process_regression() learns a trend for that parameter.
4. predict_from_process() uses the regression to predict a spectrum/color
   for a NEW combination of process settings - this is the genuine
   "process -> prediction" tool, built from real calibration data.
"""

import numpy as np
import pandas as pd
from rugate_color_predictor import fit_rugate_fixed_n0, predict_color, simulate_rugate_reflectance


# ----------------------------------------------------------------------
# STEP 1-2: Build your calibration table (one row per REAL sample)
# ----------------------------------------------------------------------
def calibrate_sample(csv_path, charge_mC, n_cycles, amp_v, offset_v,
                      n0_fixed=1.58, wl_range=(400, 780)):
    """
    Loads one real measured spectrum and fits the rugate model to it.
    Returns a dict - one row for your calibration table.
    """
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    df = df.sort_values('Wavelength')
    vis = df[(df['Wavelength'] >= wl_range[0]) & (df['Wavelength'] <= wl_range[1])]
    wl = vis['Wavelength'].values.astype(float)
    R = vis['Reflectance'].values.astype(float)

    peak_wl = wl[np.argmax(R)]
    period_guess = peak_wl / (2 * n0_fixed)

    delta_n_fit, period_fit, k_abs_fit = fit_rugate_fixed_n0(
        wl, R, n_periods=n_cycles, n0_fixed=n0_fixed,
        initial_guess=(0.15, period_guess, 0.01)
    )

    return {
        'charge_mC': charge_mC, 'n_cycles': n_cycles,
        'amp_v': amp_v, 'offset_v': offset_v,
        'n0': n0_fixed, 'delta_n': delta_n_fit,
        'period_nm': period_fit, 'k_abs': k_abs_fit,
    }


# ----------------------------------------------------------------------
# STEP 3: Fit a regression ONLY where your table actually has variation
# ----------------------------------------------------------------------
def fit_process_regression(calibration_table, target='period_nm',
                            predictors=('charge_mC', 'n_cycles', 'amp_v', 'offset_v')):
    """
    Fits target (e.g. 'period_nm') as a linear function of the given
    predictors, using ONLY predictors that actually vary across your table.
    Predictors with zero variation are reported as "not learnable" instead
    of silently getting a coefficient.

    Returns
    -------
    dict with 'coefficients' (predictor -> slope), 'intercept',
    'usable_predictors', and 'dropped_predictors' (with reason)
    """
    df = pd.DataFrame(calibration_table)
    n_rows = len(df)

    usable = []
    dropped = {}
    for p in predictors:
        spread = df[p].max() - df[p].min()
        if spread == 0:
            dropped[p] = "no variation across your samples - cannot learn its effect"
        else:
            usable.append(p)

    if n_rows < len(usable) + 1:
        dropped['(regression)'] = (
            f"only {n_rows} sample(s) available but {len(usable)} varying "
            f"predictor(s) requested - need at least {len(usable)+1} samples "
            f"to fit this many predictors reliably. Reduce predictors or add samples."
        )
        usable_fit = usable[:max(n_rows - 1, 0)]
    else:
        usable_fit = usable

    if len(usable_fit) == 0 or n_rows < 2:
        print(f"[{target}] Not enough data/variation to fit a regression yet.")
        for p, reason in dropped.items():
            print(f"    - {p}: {reason}")
        mean_val = df[target].mean()
        print(f"    -> falling back to the mean of your real fitted values: "
              f"{target} = {mean_val:.3f}")
        return {'coefficients': {}, 'intercept': mean_val,
                'usable_predictors': [], 'dropped_predictors': dropped}

    X = df[usable_fit].values.astype(float)
    X = np.column_stack([X, np.ones(n_rows)])  # add intercept column
    y = df[target].values.astype(float)
    coeffs, residuals, rank, sv = np.linalg.lstsq(X, y, rcond=None)

    result = {
        'coefficients': dict(zip(usable_fit, coeffs[:-1])),
        'intercept': coeffs[-1],
        'usable_predictors': usable_fit,
        'dropped_predictors': dropped,
    }

    print(f"[{target}] Regression fit using {usable_fit} "
          f"(from {n_rows} real sample(s)):")
    for p, c in result['coefficients'].items():
        print(f"    {target} = ... + ({c:.4g}) * {p}")
    print(f"    intercept = {result['intercept']:.4g}")
    if dropped:
        print(f"    NOT fit (insufficient variation/data):")
        for p, reason in dropped.items():
            print(f"      - {p}: {reason}")
    return result


def predict_from_regression(regression_result, **process_settings):
    """
    Evaluate a fitted regression at new process settings.
    Any predictor NOT in the regression's usable_predictors is ignored
    (its effect is unknown - see dropped_predictors) rather than guessed.
    """
    val = regression_result['intercept']
    for p, coeff in regression_result['coefficients'].items():
        if p not in process_settings:
            raise ValueError(f"Missing required process setting: {p}")
        val += coeff * process_settings[p]
    return val


# ----------------------------------------------------------------------
# DEMO: shows the mechanics with your 1 real sample + 2 PLACEHOLDER rows
# ----------------------------------------------------------------------
if __name__ == '__main__':
    # === Row 1: YOUR REAL 400 mC SAMPLE ===
    row_400 = calibrate_sample('experiment_data.csv', charge_mC=400.0, n_cycles=200,
                                amp_v=3.0, offset_v=25.0)
    print(row_400)

    # === Rows 2-3: PLACEHOLDERS - replace with your real 300/350 mC data ===
    # row_300 = calibrate_sample('experiment_data_300mC.csv', charge_mC=300.0,
    #                            n_cycles=256, amp_v=3.0, offset_v=25.0)
    # row_350 = calibrate_sample('experiment_data_350mC.csv', charge_mC=350.0,
    #                            n_cycles=220, amp_v=3.0, offset_v=25.0)
    # calibration_table = [row_300, row_350, row_400]

    # For now, demonstrate with just the 1 real row (regression will
    # correctly report "not enough data" - this is expected and honest):
    calibration_table = [row_400]

    reg_period = fit_process_regression(calibration_table, target='period_nm')
    reg_deltan = fit_process_regression(calibration_table, target='delta_n')

    # Once you have >= 2 samples with varying charge_mC, this works properly:
    # predicted_period = predict_from_regression(reg_period, charge_mC=350, n_cycles=220)
