"""
app.py - Streamlit PSB (Photonic Stopband) Predictor
======================================================
Enter charge density per cycle and pore-widening time -> get the predicted
PSB wavelength, reflectance spectrum, and color, from the model calibrated
to your real measured spectra (rugate_color_predictor.py + master_analysis.py).

HOW TO RUN
----------
1. Put this file in the same folder as:
     rugate_color_predictor.py, process_model.py, master_analysis.py,
     and your 6 CSVs (data_300mC_before.csv ... data_400mC_after.csv)
2. Install requirements (once):
     pip install streamlit numpy scipy matplotlib colour-science pandas
3. Run:
     streamlit run app.py
4. It opens in your browser automatically (usually http://localhost:8501)
"""

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

from rugate_color_predictor import simulate_rugate_reflectance, spectrum_to_color
from process_model import fit_process_regression, predict_from_regression
from master_analysis import (SAMPLE_PAIRS, WIDENING_TIME_MIN, N0_FIXED,
                              calibrate_before, calibrate_after, fit_charge_to_period)

st.set_page_config(page_title="PSB Predictor", page_icon="🔬", layout="centered")


# ----------------------------------------------------------------------
# Calibrate once, cache the result (re-fitting on every slider move would
# be slow and pointless - the calibration only depends on your CSVs)
# ----------------------------------------------------------------------
@st.cache_resource
def calibrate_all():
    rows = []
    for s in SAMPLE_PAIRS:
        _, _, dn_b, period_b, k_b = calibrate_before(s['csv_before'], s['n_cycles'])
        rows.append({'charge_mC': s['charge_mC'], 'n_cycles': s['n_cycles'],
                      'widening_time_min': 0.0, 'n0': N0_FIXED,
                      'delta_n': dn_b, 'period_nm': period_b, 'k_abs': k_b})

        _, _, n0_a, dn_a, k_a = calibrate_after(s['csv_after'], s['n_cycles'],
                                                  period_fixed=period_b,
                                                  n0_start_guess=N0_FIXED - 0.05)
        rows.append({'charge_mC': s['charge_mC'], 'n_cycles': s['n_cycles'],
                      'widening_time_min': WIDENING_TIME_MIN, 'n0': n0_a,
                      'delta_n': dn_a, 'period_nm': period_b, 'k_abs': k_a})

    before_rows = [r for r in rows if r['widening_time_min'] == 0.0]
    K_period = fit_charge_to_period([r['charge_mC'] for r in before_rows],
                                     [r['period_nm'] for r in before_rows])
    reg_n0 = fit_process_regression(rows, target='n0',
                                     predictors=('charge_mC', 'widening_time_min'))
    return rows, K_period, reg_n0


def predict(charge_mC, widening_time_min, rows, K_period, reg_n0):
    wl = np.linspace(380, 780, 400)
    period = K_period * charge_mC
    n0 = predict_from_regression(reg_n0, charge_mC=charge_mC,
                                  widening_time_min=widening_time_min)

    charges_known = sorted(set(r['charge_mC'] for r in rows))
    dn = np.interp(charge_mC, charges_known,
                    [np.mean([r['delta_n'] for r in rows if r['charge_mC'] == c]) for c in charges_known])
    k = np.interp(charge_mC, charges_known,
                   [np.mean([r['k_abs'] for r in rows if r['charge_mC'] == c]) for c in charges_known])
    charge_axis = [s['charge_mC'] for s in SAMPLE_PAIRS]
    n_cycles_axis = [s['n_cycles'] for s in SAMPLE_PAIRS]
    n_cycles = int(np.interp(charge_mC, charge_axis, n_cycles_axis))

    R = simulate_rugate_reflectance(n0, dn, period, n_cycles, wl, k_abs=k)
    color = spectrum_to_color(wl, R)
    peak_wl = wl[np.argmax(R)]
    return wl, R, color, peak_wl, n0, dn, period, k


# ----------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------
st.title("🔬 PSB Wavelength & Color Predictor")
st.caption("Rugate-model prediction calibrated to your measured anodized-alumina spectra.")

with st.spinner("Calibrating model from your measured spectra..."):
    rows, K_period, reg_n0 = calibrate_all()

st.success(f"Model calibrated: Λ = {K_period:.4f} × charge_mC  (from your 'before' spectra)")

col_a, col_b = st.columns(2)
with col_a:
    charge = st.slider("Charge density per cycle (mC)", 250, 450, 350, step=5)
with col_b:
    widen_time = st.slider("Pore-widening time (min)", 0, 120, int(WIDENING_TIME_MIN), step=10)

wl, R, color, peak_wl, n0, dn, period, k = predict(charge, widen_time, rows, K_period, reg_n0)

rgb = tuple(int(255 * c) for c in color['sRGB'])
hex_color = '#%02x%02x%02x' % rgb

col1, col2 = st.columns([2, 1])
with col1:
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.plot(wl, R * 100, color='black', lw=1.6)
    ax.axvline(peak_wl, color='crimson', ls='--', lw=1.2)
    ax.set_xlabel('Wavelength (nm)')
    ax.set_ylabel('Reflectance (%)')
    ax.set_title(f'Predicted PSB spectrum (peak = {peak_wl:.0f} nm)')
    st.pyplot(fig)

with col2:
    st.markdown(f"""
    <div style="width:100%;height:120px;background-color:{hex_color};
    border:2px solid black;border-radius:8px;"></div>
    """, unsafe_allow_html=True)
    st.metric("PSB peak wavelength", f"{peak_wl:.0f} nm")
    st.write(f"**CIE xy:** ({color['xy'][0]:.3f}, {color['xy'][1]:.3f})")
    st.write(f"**sRGB:** {rgb}")

with st.expander("Model parameters used for this prediction"):
    st.write(f"- Period Λ = {period:.1f} nm  (= {K_period:.4f} × {charge})")
    st.write(f"- n₀ = {n0:.3f}  (from fitted charge/time regression)")
    st.write(f"- Δn = {dn:.3f}  (interpolated from calibrated samples)")
    st.write(f"- k_abs = {k:.4f}  (interpolated from calibrated samples)")

if widen_time > 0 and widen_time != WIDENING_TIME_MIN:
    st.info(
        f"Note: your calibration data only has widening times of 0 and "
        f"{WIDENING_TIME_MIN:.0f} min. Predictions at {widen_time} min are "
        f"linear interpolation/extrapolation, not directly measured."
    )

st.caption(
    "⚠️ If your 'after widening' CSVs are still placeholders (not real "
    "measured data), treat all widening-time predictions as illustrative only."
)
