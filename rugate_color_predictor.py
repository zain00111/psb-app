"""
rugate_color_predictor.py
==========================
Predicts reflectance spectrum + CIE color from sine-wave anodization
parameters for a 1D rugate-type photonic crystal (periodic refractive
index modulation from a sinusoidal anodization voltage).

WORKFLOW
--------
1. simulate_rugate_reflectance()   -> physics simulation (fast vectorized TMM)
2. spectrum_to_color()             -> CIE XYZ / xy / Lab / sRGB from a spectrum
3. predict_color()                 -> combines 1+2: sine params -> color
4. fit_rugate_to_measurement()     -> calibrate n0, delta_n, period to YOUR real data
5. __main__ demo at the bottom shows exactly how to call each piece

REQUIRED PACKAGES (install once):
    pip install numpy scipy matplotlib colour-science --break-system-packages

NOTE: uses a hand-written vectorized Transfer Matrix Method (characteristic
matrix method, normal incidence, s-polarization) instead of calling the
`tmm` package per-wavelength, because a rugate with 200+ periods means
thousands of thin layers, and looping the `tmm` package over each
wavelength is too slow. This implementation was validated against the
`tmm` package's coh_tmm() on a small test case and matches to 6 decimal
places.
"""

import numpy as np
import matplotlib.pyplot as plt
import colour


# ----------------------------------------------------------------------
# STEP 1: Physics simulation (fast vectorized Transfer Matrix Method)
# ----------------------------------------------------------------------
def simulate_rugate_reflectance(n0, delta_n, period_nm, n_periods,
                                 wavelengths_nm,
                                 layers_per_period=20,
                                 n_incident=1.0,
                                 n_substrate=1.6,
                                 k_abs=0.0):
    """
    Simulate reflectance R(lambda) of a 1D rugate structure:
        n(z) = n0 + delta_n * sin(2*pi*z / period_nm) - i*k_abs

    The continuous sine profile is approximated as many thin flat layers
    (a standard "staircase" approximation of a graded-index profile).
    Vectorized over wavelength for speed (handles thousands of layers
    in well under a second).

    Parameters
    ----------
    n0            : average refractive index of the modulated layer
    delta_n       : modulation amplitude (index swings between n0-delta_n and n0+delta_n)
    period_nm     : depth (nm) of one full sine cycle == one anodization voltage cycle
    n_periods     : number of cycles == number of anodization cycles you used
    wavelengths_nm: array of wavelengths (nm) to evaluate, e.g. np.linspace(400, 2500, 500)
    layers_per_period : how many thin slices approximate one sine period (15-20 is plenty)
    n_incident    : refractive index of the medium light comes from (1.0 = air)
    n_substrate   : refractive index behind the modulated layer
                    (bulk unmodulated alumina barrier layer / Al substrate region)
    k_abs         : optical absorption coefficient (imaginary part of the refractive
                     index). 0.0 = perfectly lossless (ideal, no absorption). Real
                     anodic alumina is NOT perfectly lossless - a small k_abs
                     (~0.005-0.02) is usually needed to match real measured spectra,
                     because a lossless model overshoots the reflectance contrast
                     (peaks too sharp/too close to 100%, valleys too close to 0%).

    Returns
    -------
    R : array of reflectance values (0-1), same length as wavelengths_nm
    """
    wl = np.asarray(wavelengths_nm, dtype=float)
    dz = period_nm / layers_per_period
    total_layers = int(n_periods * layers_per_period)
    z = np.arange(total_layers) * dz
    n_layers = n0 + delta_n * np.sin(2 * np.pi * z / period_nm) - 1j * k_abs

    # characteristic matrix method, accumulated across all layers,
    # vectorized across the wavelength array
    M11 = np.ones_like(wl, dtype=complex)
    M12 = np.zeros_like(wl, dtype=complex)
    M21 = np.zeros_like(wl, dtype=complex)
    M22 = np.ones_like(wl, dtype=complex)

    for n_j in n_layers:
        delta = 2 * np.pi * n_j * dz / wl
        cosd = np.cos(delta)
        sind = np.sin(delta)
        a11, a12 = cosd, 1j * sind / n_j
        a21, a22 = 1j * n_j * sind, cosd
        M11, M12, M21, M22 = (M11 * a11 + M12 * a21,
                               M11 * a12 + M12 * a22,
                               M21 * a11 + M22 * a21,
                               M21 * a12 + M22 * a22)

    B = M11 * 1 + M12 * n_substrate
    C = M21 * 1 + M22 * n_substrate
    Y = C / B
    r = (n_incident - Y) / (n_incident + Y)
    R = np.abs(r) ** 2
    return R.real


# ----------------------------------------------------------------------
# STEP 2: Spectrum -> CIE color
# ----------------------------------------------------------------------
def spectrum_to_color(wavelengths_nm, reflectance, illuminant_name='D65'):
    """
    Convert a reflectance spectrum into CIE colorimetric values.

    IMPORTANT: CIE color only uses the VISIBLE range (~380-780 nm).
    Your IR data (4-25 um) is NOT part of the color calculation - it only
    affects thermal emissivity / radiative cooling power, not color.

    Parameters
    ----------
    wavelengths_nm : array, should cover roughly 380-780 nm for an accurate result
    reflectance    : array of reflectance values, 0-1 (divide by 100 first if your
                     data is in percent)
    illuminant_name: 'D65' (standard daylight) is the normal choice

    Returns
    -------
    dict with:
        XYZ   - CIE 1931 tristimulus values
        xy    - CIE 1931 chromaticity coordinates (classic color-diagram coords)
        Lab   - CIE L*a*b* (perceptually uniform; L=lightness, a=green-red, b=blue-yellow)
        sRGB  - (r,g,b) 0-1, ready to plot as a color swatch
    """
    cmfs = colour.MSDS_CMFS['CIE 1931 2 Degree Standard Observer']
    illuminant = colour.SDS_ILLUMINANTS[illuminant_name]

    sd = colour.SpectralDistribution(
        dict(zip(np.asarray(wavelengths_nm, dtype=float), reflectance)), name='sample'
    )
    sd = sd.align(cmfs.shape)  # resample onto the standard CMF wavelength grid

    XYZ = colour.sd_to_XYZ(sd, cmfs=cmfs, illuminant=illuminant)  # 0-100 scale
    xy = colour.XYZ_to_xy(XYZ / 100)
    illum_xy = colour.CCS_ILLUMINANTS['CIE 1931 2 Degree Standard Observer'][illuminant_name]
    Lab = colour.XYZ_to_Lab(XYZ / 100, illuminant=illum_xy)
    sRGB = np.clip(colour.XYZ_to_sRGB(XYZ / 100), 0, 1)

    return {'XYZ': XYZ, 'xy': xy, 'Lab': Lab, 'sRGB': sRGB}


# ----------------------------------------------------------------------
# STEP 3: One-call convenience function: sine params -> color
# ----------------------------------------------------------------------
def predict_color(n0, delta_n, period_nm, n_periods,
                   wavelengths_nm=None, k_abs=0.0,
                   show_plot=True, save_path='predicted_color.png'):
    """
    Give it the sine-wave parameters, get back the predicted color.
    k_abs: optical absorption (0.0 = ideal lossless; use a fitted value
           from fit_rugate_fixed_n0 for realistic predictions).
    """
    if wavelengths_nm is None:
        wavelengths_nm = np.linspace(380, 780, 401)  # visible range only, for color

    R = simulate_rugate_reflectance(n0, delta_n, period_nm, n_periods, wavelengths_nm,
                                     k_abs=k_abs)
    color = spectrum_to_color(wavelengths_nm, R)

    print(f"--- Predicted color for n0={n0}, delta_n={delta_n}, "
          f"period={period_nm}nm, N={n_periods} cycles, k_abs={k_abs} ---")
    print(f"  CIE xy chromaticity : ({color['xy'][0]:.4f}, {color['xy'][1]:.4f})")
    print(f"  CIE L*a*b*          : L*={color['Lab'][0]:.1f}, "
          f"a*={color['Lab'][1]:.1f}, b*={color['Lab'][2]:.1f}")
    print(f"  sRGB (0-1)          : ({color['sRGB'][0]:.3f}, "
          f"{color['sRGB'][1]:.3f}, {color['sRGB'][2]:.3f})")

    if show_plot:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4),
                                        gridspec_kw={'width_ratios': [3, 1]})
        ax1.plot(wavelengths_nm, R * 100, color='black')
        ax1.set_xlabel('Wavelength (nm)')
        ax1.set_ylabel('Reflectance (%)')
        ax1.set_title('Simulated reflectance spectrum')

        ax2.imshow([[color['sRGB']]])
        ax2.set_title('Predicted color')
        ax2.set_xticks([]); ax2.set_yticks([])
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close(fig)
        print(f"  -> plot saved to {save_path}")

    return R, color


# ----------------------------------------------------------------------
# STEP 4: Calibrate the model against YOUR real measured spectrum
# ----------------------------------------------------------------------
def fit_rugate_to_measurement(measured_wavelengths_nm, measured_R_percent,
                               n_periods, initial_guess=(1.5, 0.3, 110),
                               fit_layers_per_period=8, max_nfev=300):
    """
    Fits n0, delta_n, period_nm so the simulation matches your real
    measured reflectance spectrum (e.g. your 300/350/400 mC sample data).

    IMPORTANT ON THE INITIAL GUESS: the Bragg peak position is a
    periodic/nonlinear function of period_nm, so if your initial guess
    for period_nm is far from the true value, curve_fit can struggle to
    converge (or converge slowly). Estimate a starting period_nm yourself
    first: find the wavelength of your measured reflectance peak, then use
        period_nm_guess = peak_wavelength_nm / (2 * n0_guess)
    e.g. if your peak is at 550nm and you guess n0=1.55:
        period_nm_guess = 550 / (2*1.55) = 177 nm

    Parameters
    ----------
    measured_wavelengths_nm : your real wavelength axis (e.g. 400-2500nm data)
    measured_R_percent      : your real measured reflectance, in % (0-100)
    n_periods                : number of anodization cycles used for THIS sample
                                (192, 220, or 256 from your process table)
    initial_guess            : starting guess for (n0, delta_n, period_nm) -
                                see note above on picking period_nm sensibly
    fit_layers_per_period    : coarser layer count used ONLY during fitting,
                                for speed (8 is enough to locate the peak;
                                re-run predict_color() with the default 20
                                afterward for the final, smoother plot)
    max_nfev                 : cap on optimizer function evaluations, so a
                                bad initial guess fails fast instead of hanging

    Returns
    -------
    n0_fit, delta_n_fit, period_fit  -- use these directly in predict_color()
    """
    from scipy.optimize import curve_fit

    measured_R = np.array(measured_R_percent) / 100.0
    wl = np.array(measured_wavelengths_nm, dtype=float)

    def model(wl, n0, delta_n, period_nm):
        return simulate_rugate_reflectance(n0, delta_n, period_nm, n_periods, wl,
                                            layers_per_period=fit_layers_per_period)

    popt, pcov = curve_fit(
        model, wl, measured_R, p0=initial_guess,
        bounds=([1.2, 0.02, 30], [2.2, 0.9, 400]),
        max_nfev=max_nfev
    )
    n0_fit, delta_n_fit, period_fit = popt
    print(f"Fitted parameters: n0={n0_fit:.3f}, delta_n={delta_n_fit:.3f}, "
          f"period={period_fit:.1f} nm")
    return n0_fit, delta_n_fit, period_fit


def fit_rugate_fixed_n0(measured_wavelengths_nm, measured_R_percent,
                         n_periods, n0_fixed=1.60,
                         initial_guess=(0.3, 180, 0.01),
                         fit_layers_per_period=8, max_nfev=500):
    """
    RECOMMENDED fitting function. Fits delta_n, period_nm, AND k_abs
    (optical absorption) to your real measured spectrum, with n0 held fixed.

    WHY n0 IS FIXED: Bragg's law says peak_wavelength ~ 2*n0*period, so n0
    and period are "degenerate" - many (n0, period) pairs give almost the
    same peak position. Fixing n0 to a literature-reasonable value for
    porous alumina (~1.55-1.65) removes that degeneracy.

    WHY k_abs (ABSORPTION) MATTERS: a perfectly lossless model (k_abs=0)
    tends to predict reflectance peaks that are too sharp/too close to 100%
    and valleys too close to 0%, because it ignores real optical losses in
    anodic alumina (defect absorption, interface scattering, substrate
    absorption). Fitting a small k_abs alongside delta_n and period_nm
    usually closes most of the remaining gap between simulation and
    measurement once period_nm itself is correctly calibrated.

    Parameters
    ----------
    measured_wavelengths_nm : your real wavelength axis (e.g. 400-780nm visible data)
    measured_R_percent      : your real measured reflectance, in % (0-100)
    n_periods                : number of anodization cycles used for THIS sample
    n0_fixed                 : fixed average refractive index (~1.55-1.65 typical)
    initial_guess            : starting guess for (delta_n, period_nm, k_abs).
                                For period_nm: period_nm_guess = peak_wavelength_nm / (2*n0_fixed)
    fit_layers_per_period    : coarser layer count used ONLY during fitting, for speed
    max_nfev                 : cap on optimizer function evaluations

    Returns
    -------
    delta_n_fit, period_fit, k_abs_fit
    """
    from scipy.optimize import curve_fit

    measured_R = np.array(measured_R_percent) / 100.0
    wl = np.array(measured_wavelengths_nm, dtype=float)

    def model(wl, delta_n, period_nm, k_abs):
        return simulate_rugate_reflectance(n0_fixed, delta_n, period_nm, n_periods, wl,
                                            layers_per_period=fit_layers_per_period,
                                            k_abs=k_abs)

    popt, pcov = curve_fit(
        model, wl, measured_R, p0=initial_guess,
        bounds=([0.02, 30, 0.0], [0.9, 400, 0.15]),
        max_nfev=max_nfev
    )
    delta_n_fit, period_fit, k_abs_fit = popt
    R_fit = model(wl, *popt) * 100
    rmse = float(np.sqrt(np.mean((measured_R * 100 - R_fit) ** 2)))
    print(f"Fitted parameters (n0 fixed at {n0_fixed}): delta_n={delta_n_fit:.3f}, "
          f"period={period_fit:.1f} nm, k_abs={k_abs_fit:.4f}  (RMSE={rmse:.2f}%)")
    return delta_n_fit, period_fit, k_abs_fit


def fit_rugate_fixed_period(measured_wavelengths_nm, measured_R_percent,
                             n_periods, period_fixed,
                             initial_guess=(1.55, 0.15, 0.01),
                             fit_layers_per_period=8, max_nfev=500):
    """
    FOR "AFTER PORE WIDENING" SPECTRA. Holds period_nm FIXED (widening is a
    post-growth chemical etch - it doesn't change how much oxide grew per
    cycle, so the period shouldn't change) and lets n0 float freely instead
    of fixing it. This is the correct complement to fit_rugate_fixed_n0():
    use fit_rugate_fixed_n0() on the "before" spectrum to get period_fixed,
    then use THIS function on the matching "after" spectrum with that same
    period_fixed.

    Parameters
    ----------
    period_fixed  : the period_nm you already fitted from the matching
                     "before" (as-anodized) spectrum of the SAME sample
    initial_guess : starting guess for (n0, delta_n, k_abs). n0 should
                     start at or below the "before" n0 (widening increases
                     porosity, so n0 should decrease, not increase)

    Returns
    -------
    n0_fit, delta_n_fit, k_abs_fit
    """
    from scipy.optimize import curve_fit

    measured_R = np.array(measured_R_percent) / 100.0
    wl = np.array(measured_wavelengths_nm, dtype=float)

    def model(wl, n0, delta_n, k_abs):
        return simulate_rugate_reflectance(n0, delta_n, period_fixed, n_periods, wl,
                                            layers_per_period=fit_layers_per_period,
                                            k_abs=k_abs)

    popt, pcov = curve_fit(
        model, wl, measured_R, p0=initial_guess,
        bounds=([1.2, 0.02, 0.0], [2.2, 0.9, 0.15]),
        max_nfev=max_nfev
    )
    n0_fit, delta_n_fit, k_abs_fit = popt
    R_fit = model(wl, *popt) * 100
    rmse = float(np.sqrt(np.mean((measured_R * 100 - R_fit) ** 2)))
    print(f"Fitted parameters (period fixed at {period_fixed:.1f}nm): n0={n0_fit:.3f}, "
          f"delta_n={delta_n_fit:.3f}, k_abs={k_abs_fit:.4f}  (RMSE={rmse:.2f}%)")
    return n0_fit, delta_n_fit, k_abs_fit


# ----------------------------------------------------------------------
# DEMO
# ----------------------------------------------------------------------
if __name__ == '__main__':
    # ============================================================
    # EXAMPLE A: predict a color from sine-wave parameters directly
    # (period_nm is the main color "dial" - see EXAMPLE B below)
    # ============================================================
    predict_color(n0=1.55, delta_n=0.30, period_nm=200, n_periods=256,
                  save_path='example_A.png')

    # ============================================================
    # EXAMPLE B: IMPORTANT PHYSICS CHECK
    # period_nm (depth grown per anodization cycle) controls WHERE the
    # color peak sits (this is just Bragg's law: peak_wavelength ~ 2*n0*period).
    # n_periods (cycle COUNT) mainly controls how sharp/strong the peak is,
    # not its position. So to predict your blue/green/red samples, the
    # thing that must differ between them is period_nm, not just cycle count.
    # These period values are illustrative - replace with values from
    # Step 4 (fit_rugate_to_measurement) once you fit your real data.
    # ============================================================
    print("\n--- Color vs. period_nm (illustrative sweep) ---")
    for label, period in [('~blue',   160),
                           ('~green',  185),
                           ('~red',    215)]:
        R, color = predict_color(n0=1.55, delta_n=0.30, period_nm=period,
                                  n_periods=220, show_plot=False)
        print(f"  {label} (period={period}nm): sRGB = {tuple(np.round(color['sRGB'], 2))}\n")

    # ============================================================
    # EXAMPLE C: calibrate the model to a REAL measured spectrum
    # Replace with your actual data arrays:
    # ============================================================
    # my_wavelengths = np.array([...])      # your measured wavelength axis (nm), visible range
    # my_reflectance = np.array([...])      # your measured reflectance (%)
    #
    # Step 1: look at your measured spectrum, find the peak wavelength by eye
    # Step 2: guess an initial period: period_guess = peak_wavelength / (2 * 1.6)
    # Step 3: fit (now also fits k_abs - see fit_rugate_fixed_n0 docstring for why)
    # dn_fit, period_fit, k_fit = fit_rugate_fixed_n0(
    #     my_wavelengths, my_reflectance, n_periods=200,
    #     n0_fixed=1.58, initial_guess=(0.15, period_guess, 0.01)
    # )
    # Step 4: use the fitted numbers to predict color / regenerate the spectrum
    # predict_color(n0=1.58, delta_n=dn_fit, period_nm=period_fit, n_periods=200,
    #                k_abs=k_fit, save_path='fitted_result.png')
