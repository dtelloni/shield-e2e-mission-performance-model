import io
import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import scipy.special as sp
import scipy.signal as signal
from scipy.optimize import fsolve, minimize

# Physical constants (SI and heliospheric units)
MU_0 = 4.0 * np.pi * 1e-7          # Vacuum permeability [H m^-1]
K_B = 1.380649e-23                 # Boltzmann constant [J K^-1]
M_P = 1.67262192369e-27            # Proton mass [kg]
Q_E = 1.602176634e-19              # Elementary charge [C = J eV^-1]
AU_TO_KM = 1.495978707e8           # Astronomical unit [km]
OMEGA_SUN_SYN = 2.665e-6           # Synodic solar rotation rate [rad s^-1]
C_LIGHT_KMS = 2.99792458e5         # Speed of light [km s^-1]
E_REST_P_MEV = 938.27208816        # Proton rest energy [MeV]

# RML-RAD (REMRED Ltd, PRO2021-RR-PQA-DS-2001) 11 proton channels:
# (label, E_min [MeV], E_max [MeV], SAPPHIRE 1-in-10-yr max omni flux [cm^-2 s^-1 MeV^-1 or cm^-2 s^-1], is_integral)
RML_PROTON_CHANNELS = [
    ("P1: 3-6 MeV",      3.0,   6.0,    2.0e5, False),
    ("P2: 6-10 MeV",     6.0,   10.0,   5.0e4, False),
    ("P3: 10-16 MeV",    10.0,  16.0,   2.0e4, False),
    ("P4: 16-25 MeV",    16.0,  25.0,   4.0e3, False),
    ("P5: 25-40 MeV",    25.0,  40.0,   7.0e2, False),
    ("P6: 40-63 MeV",    40.0,  63.0,   6.0e2, False),
    ("P7: 63-100 MeV",   63.0,  100.0,  1.0e2, False),
    ("P8: 100-160 MeV",  100.0, 160.0,  2.0e1, False),
    ("P9: 160-250 MeV",  160.0, 250.0,  5.0e0, False),
    ("P10: 250-500 MeV", 250.0, 500.0,  6.0e-1, False),
    ("P11: >500 MeV",    500.0, np.inf, 5.0e-1, True),
]

# Unit conversion factors: B [nT] / sqrt(n [cm^-3]) -> v_A [km s^-1], and proton beta
ALFVEN_CONV = 1e-12 / np.sqrt(MU_0 * M_P * 1e6)
BETA_CONV = (2.0 * MU_0 * K_B * 1e6) / 1e-18

# Default 7-node ecliptic constellation used when no external orbit file is present
DEFAULT_R_AU = [0.8833, 0.9279, 1.0151, 1.0753, 1.0748, 1.0139, 0.9268]
DEFAULT_LON_DEG = [0.0000, 350.2386, 349.1390, 355.5660, 4.5586, 10.9124, 9.6783]

# ===========================================
# == 1. TURBULENCE & MATHEMATICAL ROUTINES ==
# ===========================================

def theoretical_zeta_q(q_values, cascade_model, param):
    """Analytical inertial-range scaling exponents zeta_q for the selected cascade model."""
    q = np.asarray(q_values, dtype=float)
    if cascade_model == "lognormal":
        lam2 = float(param)
        return (q / 3.0) - 0.5 * lam2 * q * (q - 2.0)
    else:
        p_sim = float(param)
        term = 0.5 * ((2.0 * p_sim) ** (0.5 * q) + (2.0 * (1.0 - p_sim)) ** (0.5 * q))
        return (q / 3.0) - np.log2(term)

def compute_spatial_correlation_matrix(
    r_au, lon_deg, lat_deg, v_avg_kms, lambda_perp_au, tau_c_hours, enable_corr=True
):
    """Inter-node advective correlation matrix C_ij and its Cholesky factor L."""
    n = len(r_au)
    if (not enable_corr) or n <= 1:
        return np.eye(n), np.eye(n)

    r_arr = np.asarray(r_au, dtype=float)
    phi_rad = np.radians((np.asarray(lon_deg, dtype=float) + 180.0) % 360.0 - 180.0)
    lat_rad = np.radians(np.asarray(lat_deg, dtype=float))

    rx = np.cos(lat_rad) * np.cos(phi_rad)
    ry = np.cos(lat_rad) * np.sin(phi_rad)
    rz = np.sin(lat_rad)
    ray_coords = np.column_stack([rx, ry, rz])

    diff_ray = ray_coords[:, None, :] - ray_coords[None, :, :]
    ds_perp_au = np.linalg.norm(diff_ray, axis=-1)
    dt_adv_h = np.abs(r_arr[:, None] - r_arr[None, :]) * AU_TO_KM / (max(v_avg_kms, 1.0) * 3600.0)

    inv_lam = 1.0 / max(float(lambda_perp_au), 1e-6)
    inv_tau = 1.0 / max(float(tau_c_hours), 1e-6)

    C = np.exp(-ds_perp_au * inv_lam - dt_adv_h * inv_tau)
    C = 0.5 * (C + C.T)
    np.fill_diagonal(C, 1.0)

    try:
        L = np.linalg.cholesky(C)
    except np.linalg.LinAlgError:
        L = np.linalg.cholesky(C + 1e-10 * np.eye(n))

    return C, L

def _lognormal_logfield_psd(n_buf, dt, t_integral, lambda2):
    """Real-FFT spectrum of the stationary logarithmic Gaussian field omega(t)."""
    k = np.arange(n_buf)
    lag_steps = np.minimum(k, n_buf - k)
    tau = lag_steps * dt

    t_L = max(float(t_integral), 2.0 * dt)
    c_tau = float(lambda2) * np.maximum(0.0, np.log(t_L / (tau + 0.25 * dt)))
    c0 = float(c_tau[0])
    s_omega = np.maximum(np.real(np.fft.rfft(c_tau)), 0.0)
    return s_omega, c0

def _generate_correlated_confined_p_model(
    num_probes, n_buf, dt, t_integral, p_sim, chol_L, rng_list
):
    """Inertial-range-confined binomial cascade with Gaussian-copula inter-node mixing."""
    n_steps = max(1, int(np.floor(np.log2(max(t_integral / dt, 2.0)))))
    block_len = 2 ** n_steps
    n_blocks = int(np.ceil(n_buf / block_len)) + 1
    total_len = n_blocks * block_len

    out = np.ones((num_probes, total_len), dtype=float)
    for s in range(n_steps):
        n_seg = 1 << s
        seg_len = block_len // n_seg
        half = seg_len // 2
        z_indep = np.vstack([r.standard_normal(n_blocks * n_seg) for r in rng_list])
        z_corr = chol_L @ z_indep
        flips = z_corr > 0.0

        m1 = np.where(flips, 2.0 * p_sim, 2.0 * (1.0 - p_sim))
        m2 = np.where(flips, 2.0 * (1.0 - p_sim), 2.0 * p_sim)

        view = out.reshape(num_probes, n_blocks * n_seg, seg_len)
        view[:, :, :half] *= m1[:, :, None]
        view[:, :, half:] *= m2[:, :, None]

    shift = int(rng_list[0].integers(0, block_len))
    return out[:, shift : shift + n_buf]

def generate_correlated_turbulent_fields(
    num_probes,
    n_points,
    dt,
    time_shifts_sec,
    chol_L,
    f_break,
    t_integral,
    cascade_model,
    intermittency_param,
    variance,
    has_break,
    seed_seq,
):
    """Synthesizes multi-point spectrally shaped, intermittent turbulent series."""
    if variance <= 0.0:
        return np.zeros((num_probes, n_points), dtype=float)

    shifts = np.asarray(time_shifts_sec, dtype=float)
    max_shift_pts = int(np.ceil(np.max(np.abs(shifts)) / dt)) if len(shifts) > 0 else 0
    min_buf = max(2 * n_points, n_points + 2 * max_shift_pts + 64)
    n_buf = 1 << (min_buf - 1).bit_length()

    rfreqs = np.fft.rfftfreq(n_buf, d=dt)

    p_f = np.zeros_like(rfreqs)
    if has_break:
        idx_inj = (rfreqs > 0.0) & (rfreqs < f_break)
        idx_inr = rfreqs >= f_break
        p_f[idx_inj] = rfreqs[idx_inj] ** (-1.0)
        p_f[idx_inr] = (f_break ** (2.0 / 3.0)) * (rfreqs[idx_inr] ** (-5.0 / 3.0))
    else:
        p_f[1:] = rfreqs[1:] ** (-5.0 / 3.0)
    sqrt_p_f = np.sqrt(p_f)

    child_seeds = seed_seq.spawn(2 * num_probes)
    rng_meas = [np.random.default_rng(child_seeds[i]) for i in range(num_probes)]
    rng_eta = [np.random.default_rng(child_seeds[num_probes + i]) for i in range(num_probes)]

    eta_indep = np.vstack([r.standard_normal(n_buf) for r in rng_eta])

    if cascade_model == "lognormal":
        s_omega, c0 = _lognormal_logfield_psd(n_buf, dt, t_integral, intermittency_param)
        sqrt_s_omega = np.sqrt(s_omega)

        w_indep = np.vstack([r.standard_normal(n_buf) for r in rng_meas])
        w_corr = chol_L @ w_indep
        eta_corr = chol_L @ eta_indep

        delta_xi = np.empty((num_probes, n_buf), dtype=float)
        for i in range(num_probes):
            if intermittency_param > 0.0:
                omega_i = np.fft.irfft(np.fft.rfft(w_corr[i]) * sqrt_s_omega, n=n_buf)
                mod_i = np.exp(omega_i - c0)
            else:
                mod_i = 1.0
            delta_xi[i] = eta_corr[i] * mod_i
    else:
        eta_corr = chol_L @ eta_indep
        if intermittency_param > 0.5:
            mu_corr = _generate_correlated_confined_p_model(
                num_probes, n_buf, dt, t_integral, intermittency_param, chol_L, rng_meas
            )
            delta_xi = eta_corr * np.sqrt(mu_corr)
        else:
            delta_xi = eta_corr

    start = (n_buf - n_points) // 2
    end = start + n_points
    out = np.empty((num_probes, n_points), dtype=float)

    for i in range(num_probes):
        spec = np.fft.rfft(delta_xi[i]) * sqrt_p_f
        spec[0] = 0.0
        phase = np.exp(-1j * 2.0 * np.pi * rfreqs * shifts[i])
        phase[-1] = 1.0
        comp_buf = np.fft.irfft(spec * phase, n=n_buf)

        seg = comp_buf[start:end]
        seg = seg - np.mean(seg)
        std_emp = np.std(seg)
        if std_emp > 0.0:
            seg = seg * (np.sqrt(variance) / std_emp)
        out[i] = seg

    return out

def _longest_contiguous_true_slice(mask):
    """Returns (start, end) of the longest contiguous True interval in mask."""
    if not np.any(mask):
        return 0, len(mask)
    padded = np.concatenate([[False], mask, [False]])
    diffs = np.diff(padded.astype(int))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    best = int(np.argmax(ends - starts))
    return int(starts[best]), int(ends[best])

def compute_structure_functions_and_flatness(
    series, dt, t_break, tau_steps, q_values=(1, 2, 3, 4, 5, 6), mask=None
):
    """Computes flatness F(tau), structure functions S_q(tau), and ESS scaling exponents zeta_q."""
    n_tau = len(tau_steps)
    n_q = len(q_values)
    flatness = np.full(n_tau, np.nan, dtype=float)
    sq = np.full((n_q, n_tau), np.nan, dtype=float)
    s2_arr = np.full(n_tau, np.nan, dtype=float)

    for k, tk in enumerate(tau_steps):
        tk = int(tk)
        if tk >= len(series):
            continue
        inc = series[tk:] - series[:-tk]
        if mask is not None:
            valid = mask[tk:] & mask[:-tk]
            if np.sum(valid) < 32:
                continue
            inc = inc[valid]
        abs_inc = np.abs(inc)
        s2 = np.mean(abs_inc ** 2)
        if s2 > 0.0:
            s2_arr[k] = s2
            flatness[k] = np.mean(abs_inc ** 4) / (s2 ** 2)
            for qi, q in enumerate(q_values):
                sq[qi, k] = np.mean(abs_inc ** q)

    tau_sec = tau_steps * dt
    fit_mask = (tau_sec >= 2.0 * dt) & (tau_sec <= max(0.4 * t_break, 8.0 * dt))
    zeta_q = np.full(n_q, np.nan, dtype=float)
    for qi in range(n_q):
        valid_fit = fit_mask & np.isfinite(sq[qi]) & (sq[qi] > 0.0) & np.isfinite(s2_arr) & (s2_arr > 0.0)
        if np.sum(valid_fit) >= 3:
            rel_slope, _ = np.polyfit(np.log(s2_arr[valid_fit]), np.log(sq[qi, valid_fit]), 1)
            zeta_q[qi] = float((2.0 / 3.0) * rel_slope)

    return flatness, sq, zeta_q

def compute_psd_segment(x, dt, mask=None):
    """One-sided Fourier PSD on the full series or longest contiguous stationary segment."""
    if mask is not None:
        s0, s1 = _longest_contiguous_true_slice(mask)
        x_seg = x[s0:s1] if (s1 - s0) >= 256 else x
    else:
        x_seg = x

    n_seg = len(x_seg)
    x_zero = x_seg - np.mean(x_seg)
    if mask is not None and n_seg < len(x):
        win = np.hanning(n_seg)
        win_norm = np.mean(win ** 2)
        fft_x = np.fft.rfft(x_zero * win)
        psd = (np.abs(fft_x[1:-1]) ** 2) * (2.0 * dt / (n_seg * win_norm))
    else:
        fft_x = np.fft.rfft(x_zero)
        psd = (np.abs(fft_x[1:-1]) ** 2) * (2.0 * dt / n_seg)

    freqs = np.fft.rfftfreq(n_seg, d=dt)[1:-1]
    return freqs, psd

def compute_welch_compressibility(b_mag, bx, by, bz, dt, mask=None):
    """Welch-estimated magnetic compressibility spectrum C_B(f) and integrated ratio."""
    if mask is not None:
        s0, s1 = _longest_contiguous_true_slice(mask)
        if (s1 - s0) < 256:
            s0, s1 = 0, len(b_mag)
    else:
        s0, s1 = 0, len(b_mag)

    n_seg = s1 - s0
    nperseg = min(512, n_seg, max(64, n_seg // 8))
    fs = 1.0 / dt

    f_w, p_b = signal.welch(b_mag[s0:s1] - np.mean(b_mag[s0:s1]), fs=fs, nperseg=nperseg)
    _, p_bx = signal.welch(bx[s0:s1] - np.mean(bx[s0:s1]), fs=fs, nperseg=nperseg)
    _, p_by = signal.welch(by[s0:s1] - np.mean(by[s0:s1]), fs=fs, nperseg=nperseg)
    _, p_bz = signal.welch(bz[s0:s1] - np.mean(bz[s0:s1]), fs=fs, nperseg=nperseg)

    p_tr = p_bx + p_by + p_bz
    cb_welch = np.clip(p_b[1:] / (p_tr[1:] + 1e-30), 0.0, 1.0)
    cb_integrated = float(np.sum(p_b[1:]) / (np.sum(p_tr[1:]) + 1e-30))
    return f_w[1:], cb_welch, cb_integrated

def compute_dbm_forecast(vx_series, cme_mask, r_au, gamma):
    """Computes DBM transit time forecast to 1 au from a radial velocity time series."""
    if not np.any(cme_mask) or not np.isfinite(gamma) or gamma <= 0.0:
        return np.nan, np.nan, np.nan

    vx_mc = vx_series[cme_mask]
    vx_bg = vx_series[~cme_mask]
    vx_mc = vx_mc[np.isfinite(vx_mc)]
    vx_bg = vx_bg[np.isfinite(vx_bg)]
    if len(vx_mc) == 0 or len(vx_bg) == 0:
        return np.nan, np.nan, np.nan

    v0_cme = float(np.mean(vx_mc))
    w_bg = float(np.mean(vx_bg))
    dist_to_go = (1.0 - r_au) * AU_TO_KM

    if dist_to_go <= 0.0:
        return v0_cme, w_bg, 0.0

    def dbm_root(t):
        delta_v = v0_cme - w_bg
        drag_term = np.sign(delta_v) * (1.0 / gamma) * np.log(1.0 + gamma * np.abs(delta_v) * t)
        return (w_bg * t + drag_term) - dist_to_go

    t_guess = dist_to_go / max(v0_cme, 100.0)
    try:
        tt_hours = float(fsolve(dbm_root, t_guess)[0] / 3600.0)
    except Exception:
        tt_hours = np.nan

    return v0_cme, w_bg, tt_hours

def calculate_probe_metrics(
    b_mag,
    bx,
    by,
    bz,
    vx,
    vy,
    vz,
    v_mag,
    n_density,
    t_temperature,
    u_p1_x,
    u_p1_y,
    magnetic_compressibility,
    zeta_4_meas,
    cme_mask,
    r_au,
    flux_rope,
    gamma,
    stationary_mask,
):
    """Computes summary physical parameters and DBM transit time forecast for one probe."""
    beta_profile = BETA_CONV * (n_density * t_temperature) / (b_mag ** 2 + 1e-12)

    s0, s1 = _longest_contiguous_true_slice(stationary_mask)
    if (s1 - s0) < 64:
        s0, s1 = 0, len(b_mag)

    db_p1 = (bx[s0:s1] - np.mean(bx[s0:s1])) * u_p1_x[s0:s1] + (by[s0:s1] - np.mean(by[s0:s1])) * u_p1_y[s0:s1]
    db_p2 = bz[s0:s1] - np.mean(bz[s0:s1])
    dv_p1 = (vx[s0:s1] - np.mean(vx[s0:s1])) * u_p1_x[s0:s1] + (vy[s0:s1] - np.mean(vy[s0:s1])) * u_p1_y[s0:s1]
    dv_p2 = vz[s0:s1] - np.mean(vz[s0:s1])

    n_mean_seg = max(float(np.mean(n_density[s0:s1])), 1e-6)
    db_a1 = ALFVEN_CONV * db_p1 / np.sqrt(n_mean_seg)
    db_a2 = ALFVEN_CONV * db_p2 / np.sqrt(n_mean_seg)

    ev = float(np.mean(dv_p1 ** 2 + dv_p2 ** 2))
    eb = float(np.mean(db_a1 ** 2 + db_a2 ** 2))
    cross = float(np.mean(dv_p1 * db_a1 + dv_p2 * db_a2))

    sigma_c = (2.0 * cross) / (ev + eb) if (ev + eb) > 0.0 else 0.0
    r_alfven_meas = ev / eb if eb > 0.0 else np.nan

    if flux_rope.lower() == "y" and np.any(cme_mask):
        v0_cme, w_bg, tt_hours = compute_dbm_forecast(vx, cme_mask, r_au, gamma)
    else:
        v0_cme, w_bg, gamma, tt_hours = np.nan, np.nan, np.nan, np.nan

    return {
        "mean_beta": float(np.mean(beta_profile)),
        "sigma_c": float(sigma_c),
        "r_alfven_meas": float(r_alfven_meas),
        "zeta_4_meas": float(zeta_4_meas),
        "mean_b": float(np.mean(b_mag)),
        "max_b": float(np.max(b_mag)),
        "mean_v": float(np.mean(v_mag)),
        "mean_n": float(np.mean(n_density)),
        "mean_t": float(np.mean(t_temperature)),
        "mean_comp": float(np.nanmean(magnetic_compressibility)) if magnetic_compressibility is not None else np.nan,
        "dbm_v0": float(v0_cme),
        "dbm_w": float(w_bg),
        "dbm_gamma": float(gamma),
        "dbm_tt_hours": float(tt_hours),
    }

def default_config(r_probes=None, lon_probes=None, lat_probes=None):
    """Default simulation parameter dictionary at 1 au."""
    if r_probes is None:
        r_probes = list(DEFAULT_R_AU)
    if lon_probes is None:
        lon_probes = list(DEFAULT_LON_DEG)
    if lat_probes is None:
        lat_probes = [0.0] * len(r_probes)

    return {
        "probe": {
            "r_au": r_probes,
            "phi_probe_deg": lon_probes,
            "lambda_probe_deg": lat_probes,
        },
        "flags": {
            "include_shock": "n",
            "wind_type": "Fast",
            "flux_rope": "n",
            "include_hcs": "n",
            "stationary_diag_only": True,
        },
        "simulation": {
            "n_points": 8192,
            "dt": 60.0,
            "cascade_model": "lognormal",
            "lambda2": 0.02,
            "p_param": 0.60,
            "t_break": 3600.0,
            "enable_advective_corr": True,
            "lambda_perp_au": 0.015,
            "tau_c_hours": 12.0,
            "use_fixed_seed": "y",
            "fixed_seed_value": 42,
        },
        "background": {
            "v_fast_target": 800.0,
            "v_slow_target": 400.0,
            "n_fast_target": 3.0,
            "n_slow_target": 10.0,
            "t_fast_target": 250000.0,
            "t_slow_target": 50000.0,
            "b0_mag": 7.5,
            "var_b_tot": 9.0,
            "var_v_par": 120.0,
            "var_n_tot": 1.0,
            "var_t_tot": 4.0e8,
            "alfven_ratio_fast": 0.85,
            "alfven_ratio_slow": 0.50,
            "corr_vb_fast": 0.90,
            "corr_vb_slow": 0.30,
            "mag_comp_fast": 0.10,
            "mag_comp_slow": 0.80,
            "omega_sun": OMEGA_SUN_SYN,
        },
        "cir_shock": {
            "shock_width_pts": 360.0,
            "cir_comp_width_pts": 360.0,
            "compression_ratio_shock": 2.5,
            "si_tilt_deg": 0.0,
        },
        "cme": {
            "fr_amp_max": 12.0,
            "fr_dur_max_h": 15.0,
            "fr_expansion_speed": 40.0,
            "fr_density_dip": 0.5,
            "fr_temp_dip": 0.3,
            "helicity": 1,
            "theta_fr_deg": 0.0,
            "phi_fr_deg": 90.0,
            "front_curvature": 0.5,
            "cme_v_jump_scale": 80.0,
            "gap_shock_cme_hours": 3.0,
            "shock_cme_width_pts": 4.0,
            "cme_shock_efficiency": 0.6,
            "sheath_var_amp": 4.0,
            "sheath_lambda2": 0.05,
            "sheath_p_param": 0.68,
            "cme_sheath_t_scale": 1.3,
            "mc_var_quench": 0.09,
            "lambda_cme_deg": 3.0,
            "phi_cme_deg": 5.0,
            "half_width_cme_deg": 30.0,
            "shock_width_ratio": 1.5,
        },
        "hcs": {
            "hcs_width_pts": 30.0,
            "hps_width_pts": 60.0,
            "hps_temp_dip": 0.5,
            "hcs_si_offset_h": 6.0,
        },
        "energetic": {
            "gcr_phi_mv": 600.0,
            "gcr_radial_grad_pct_au": 3.0,
            "gcr_scint_pct": 1.2,
            "solar_polarity": "A > 0",
            "quiet_supra_3mev": 0.004,
            "sep_turb_sigma": 0.28,
            "ep_he_lambda_perp_au": 0.25,
            "enable_dropouts": True,
            "pad_boresight": "parker_sunward",
            "pad_kappa_onset": 2.5,
            "pad_iso_h": 8.0,
            "pad_kappa_mc_bi": 2.0,
            "hcs_gcr_mod_pct": 3.0,
            "hps_supra_amp": 0.15,
            "cir_fd_pct": 5.0,
            "cir_sep_amp": 1.5,
            "cme_sep_amp_10mev": 150.0,
            "cme_sep_gamma1": 1.5,
            "cme_sep_gamma2": 3.8,
            "cme_sep_e0_mev": 35.0,
            "cme_hts_delta_g1": 0.45,
            "cme_sep_conn_sigma_deg": 35.0,
            "enable_reservoir": True,
            "cme_res_eq_h": 18.0,
            "cme_esp_amp_3mev": 600.0,
            "cme_fd_precursor_pct": 2.0,
            "cme_fd_sheath_pct": 5.0,
            "cme_fd_mc_pct": 8.0,
            "cme_fd_rec_h": 24.0,
        },
    }

# =============================
# == 2. COMPUTATIONAL ENGINE ==
# =============================

def run_simulation(cfg):
    """Runs the multi-point heliospheric simulation for the provided configuration."""
    sim = cfg["simulation"]
    bg = cfg["background"]
    flg = cfg["flags"]
    prb = cfg["probe"]

    n_points = int(sim["n_points"])
    dt = float(sim["dt"])
    t_break = float(sim["t_break"])
    f_break = 1.0 / t_break
    cascade_model = sim["cascade_model"]
    interm_param = float(sim["lambda2"] if cascade_model == "lognormal" else sim["p_param"])

    r_probes = np.asarray(prb["r_au"], dtype=float)
    lon_probes = np.asarray(prb["phi_probe_deg"], dtype=float)
    lat_probes = np.asarray(prb["lambda_probe_deg"], dtype=float)
    num_probes = len(r_probes)

    t_array = np.arange(n_points, dtype=float)
    time_sec = t_array * dt
    time_hours = time_sec / 3600.0

    n_tau = max(1, int(np.log2(n_points)) - 2)
    tau_steps = 2 ** np.arange(n_tau)
    tau_minutes = tau_steps * (dt / 60.0)
    q_values = np.array([1, 2, 3, 4, 5, 6], dtype=float)
    zeta_q_theory = theoretical_zeta_q(q_values, cascade_model, interm_param)

    if sim["use_fixed_seed"] == "y":
        master_seed = int(sim["fixed_seed_value"])
    else:
        master_seed = int(time.time_ns() % (2 ** 31 - 1))
    master_ss = np.random.SeedSequence(master_seed)

    stream_names = [
        "gb_par_f", "db_p1_f", "db_p2_f", "dw_p1_f", "dw_p2_f", "dv_par_f", "gn_f", "gt_f",
        "gb_par_s", "db_p1_s", "db_p2_s", "dw_p1_s", "dw_p2_s", "dv_par_s", "gn_s", "gt_s",
        "sh_bx", "sh_by", "sh_bz", "sh_vx", "sh_vy", "sh_vz", "sh_gn", "sh_gt",
        "cme_drag",
    ]
    seeds = dict(zip(stream_names, master_ss.spawn(len(stream_names))))
    ep_ss = np.random.SeedSequence([master_seed, 9001])
    ep_stream_names = [
        "g_gcr_f", "g_gcr_s", "g_sep_f", "g_sep_s", "g_drop_f", "g_drop_s", "g_sep_sh",
        "g_gcr_he_f", "g_gcr_he_s", "g_sep_he_f", "g_sep_he_s",
    ]
    ep_seeds = dict(zip(ep_stream_names, ep_ss.spawn(len(ep_stream_names))))

    has_cir = flg["include_shock"].lower() == "y"
    has_hcs = flg["include_hcs"].lower() == "y"
    has_cme = flg["flux_rope"].lower() == "y"

    if has_cir:
        v_avg_ref = 0.5 * (bg["v_slow_target"] + bg["v_fast_target"])
    else:
        v_avg_ref = bg["v_fast_target"] if flg["wind_type"].lower() == "fast" else bg["v_slow_target"]

    omega_sun = float(bg["omega_sun"])
    lon_wrapped = (lon_probes + 180.0) % 360.0 - 180.0
    tan_tilt = np.tan(np.radians(cfg["cir_shock"].get("si_tilt_deg", 0.0)))

    # Radial advection lag and corotating arrival lag relative to (1 au, lon=0)
    delta_t_adv_sec = ((r_probes - 1.0) * AU_TO_KM) / v_avg_ref
    delta_t_corot_sec = (
        delta_t_adv_sec
        + np.radians(lon_wrapped) / omega_sun
        + (tan_tilt * np.radians(lat_probes)) / omega_sun
    )
    mid_delay_sec = 0.5 * (np.max(delta_t_corot_sec) + np.min(delta_t_corot_sec))

    t_si_ref_sec = 0.5 * (n_points * dt) - mid_delay_sec
    if has_cir:
        t_hcs_ref_sec = t_si_ref_sec - cfg["hcs"]["hcs_si_offset_h"] * 3600.0
    else:
        t_hcs_ref_sec = 0.5 * (n_points * dt) - mid_delay_sec

    corr_matrix, chol_L = compute_spatial_correlation_matrix(
        r_probes,
        lon_probes,
        lat_probes,
        v_avg_ref,
        sim["lambda_perp_au"],
        sim["tau_c_hours"],
        enable_corr=bool(sim["enable_advective_corr"]),
    )

    # Background turbulence synthesis at 1 au
    var_b_par_f = bg["mag_comp_fast"] * bg["var_b_tot"]
    var_b_perp_f = 0.5 * (1.0 - bg["mag_comp_fast"]) * bg["var_b_tot"]
    var_b_par_s = bg["mag_comp_slow"] * bg["var_b_tot"]
    var_b_perp_s = 0.5 * (1.0 - bg["mag_comp_slow"]) * bg["var_b_tot"]

    def gen_bank(stream_key, variance, has_break, custom_interm=None):
        ip = interm_param if custom_interm is None else custom_interm
        return generate_correlated_turbulent_fields(
            num_probes=num_probes,
            n_points=n_points,
            dt=dt,
            time_shifts_sec=delta_t_adv_sec,
            chol_L=chol_L,
            f_break=f_break,
            t_integral=t_break,
            cascade_model=cascade_model,
            intermittency_param=ip,
            variance=variance,
            has_break=has_break,
            seed_seq=seeds[stream_key],
        )

    need_fast = has_cir or (flg["wind_type"].lower() == "fast")
    need_slow = has_cir or (flg["wind_type"].lower() == "slow")
    zeros_bank = np.zeros((num_probes, n_points), dtype=float)

    if need_fast:
        gb_par_f = gen_bank("gb_par_f", 1.0, True)
        db_p1_f = gen_bank("db_p1_f", var_b_perp_f, True)
        db_p2_f = gen_bank("db_p2_f", var_b_perp_f, True)
        dw_p1_f = gen_bank("dw_p1_f", var_b_perp_f, True)
        dw_p2_f = gen_bank("dw_p2_f", var_b_perp_f, True)
        dv_par_f = gen_bank("dv_par_f", bg["var_v_par"], True)
        gn_f = gen_bank("gn_f", 1.0, True)
        gt_f = gen_bank("gt_f", 1.0, True)
    else:
        gb_par_f = db_p1_f = db_p2_f = dw_p1_f = dw_p2_f = dv_par_f = gn_f = gt_f = zeros_bank

    if need_slow:
        gb_par_s = gen_bank("gb_par_s", 1.0, False)
        db_p1_s = gen_bank("db_p1_s", var_b_perp_s, False)
        db_p2_s = gen_bank("db_p2_s", var_b_perp_s, False)
        dw_p1_s = gen_bank("dw_p1_s", var_b_perp_s, False)
        dw_p2_s = gen_bank("dw_p2_s", var_b_perp_s, False)
        dv_par_s = gen_bank("dv_par_s", bg["var_v_par"], False)
        gn_s = gen_bank("gn_s", 1.0, False)
        gt_s = gen_bank("gt_s", 1.0, False)
    else:
        gb_par_s = db_p1_s = db_p2_s = dw_p1_s = dw_p2_s = dv_par_s = gn_s = gt_s = zeros_bank

    # Energy-dependent spatial correlation: broad high-E coherence (large r_L / lambda_par) + fast Parker-spiral lag
    ep_cfg_top = cfg["energetic"]
    lam_perp_he = max(float(ep_cfg_top.get("ep_he_lambda_perp_au", 0.25)), 2.0 * float(sim["lambda_perp_au"]))
    tau_c_he = max(36.0, 3.0 * float(sim["tau_c_hours"]))
    corr_matrix_he, chol_L_he = compute_spatial_correlation_matrix(
        r_probes,
        lon_probes,
        lat_probes,
        v_avg_ref,
        lam_perp_he,
        tau_c_he,
        enable_corr=bool(sim["enable_advective_corr"]),
    )
    l_spiral_1au_ref = parker_spiral_length_au(1.0, v_avg_ref, omega_sun=omega_sun)
    l_spiral_probes = np.array([parker_spiral_length_au(float(rp), v_avg_ref, omega_sun=omega_sun) for rp in r_probes])
    # Fast ballistic propagation lag (~0.5c along Parker spiral -> ~1-3 min across DRO)
    delta_t_he_sec = ((l_spiral_probes - l_spiral_1au_ref) * AU_TO_KM) / (0.5 * C_LIGHT_KMS)

    def gen_ep_bank(stream_key, has_break, custom_interm=None, use_he_corr=False):
        ip = interm_param if custom_interm is None else custom_interm
        return generate_correlated_turbulent_fields(
            num_probes=num_probes,
            n_points=n_points,
            dt=dt,
            time_shifts_sec=delta_t_he_sec if use_he_corr else delta_t_adv_sec,
            chol_L=chol_L_he if use_he_corr else chol_L,
            f_break=f_break,
            t_integral=t_break,
            cascade_model=cascade_model,
            intermittency_param=ip,
            variance=1.0,
            has_break=has_break,
            seed_seq=ep_seeds[stream_key],
        )

    if need_fast:
        g_gcr_f = gen_ep_bank("g_gcr_f", True)
        g_sep_f = gen_ep_bank("g_sep_f", True)
        g_drop_f = gen_ep_bank("g_drop_f", False)
        g_gcr_he_f = gen_ep_bank("g_gcr_he_f", True, use_he_corr=True)
        g_sep_he_f = gen_ep_bank("g_sep_he_f", True, use_he_corr=True)
    else:
        g_gcr_f = g_sep_f = g_drop_f = g_gcr_he_f = g_sep_he_f = zeros_bank

    if need_slow:
        g_gcr_s = gen_ep_bank("g_gcr_s", False)
        g_sep_s = gen_ep_bank("g_sep_s", False)
        g_drop_s = gen_ep_bank("g_drop_s", False)
        g_gcr_he_s = gen_ep_bank("g_gcr_he_s", False, use_he_corr=True)
        g_sep_he_s = gen_ep_bank("g_sep_he_s", False, use_he_corr=True)
    else:
        g_gcr_s = g_sep_s = g_drop_s = g_gcr_he_s = g_sep_he_s = zeros_bank

    g_sep_sh_bank = zeros_bank
    if has_cme:
        cme_cfg = cfg["cme"]
        sheath_ip = float(
            cme_cfg["sheath_lambda2"] if cascade_model == "lognormal" else cme_cfg["sheath_p_param"]
        )
        g_sep_sh_bank = gen_ep_bank("g_sep_sh", False, custom_interm=sheath_ip)
        sh_bx_bank = gen_bank("sh_bx", 1.0, False, custom_interm=sheath_ip)
        sh_by_bank = gen_bank("sh_by", 1.0, False, custom_interm=sheath_ip)
        sh_bz_bank = gen_bank("sh_bz", 1.0, False, custom_interm=sheath_ip)
        sh_vx_bank = gen_bank("sh_vx", 1.0, False, custom_interm=sheath_ip)
        sh_vy_bank = gen_bank("sh_vy", 1.0, False, custom_interm=sheath_ip)
        sh_vz_bank = gen_bank("sh_vz", 1.0, False, custom_interm=sheath_ip)
        sh_gn_bank = gen_bank("sh_gn", 1.0, False, custom_interm=sheath_ip)
        sh_gt_bank = gen_bank("sh_gt", 1.0, False, custom_interm=sheath_ip)

        t_center_1au_sec = 0.5 * (n_points * dt)
        rng_drag = np.random.default_rng(seeds["cme_drag"])
        mean_drag_fast, std_drag_fast = 1.39e-7, 0.45e-7
        mean_drag_slow, std_drag_slow = 0.67e-7, 0.12e-7
        if has_cir:
            gamma_drag = max(
                1e-8,
                float(rng_drag.normal(0.5 * (mean_drag_fast + mean_drag_slow), 0.5 * (std_drag_fast + std_drag_slow))),
            )
        elif flg["wind_type"].lower() == "fast":
            gamma_drag = max(1e-8, float(rng_drag.normal(mean_drag_fast, std_drag_fast)))
        else:
            gamma_drag = max(1e-8, float(rng_drag.normal(mean_drag_slow, std_drag_slow)))

        w_bg_1au = v_avg_ref
        cme_strength_1au = cme_cfg["fr_amp_max"] / max(bg["b0_mag"], 0.1)
        cr_shock_cme_1au = float(np.clip(1.2 + cme_strength_1au * cme_cfg["cme_shock_efficiency"], 1.05, 3.5))
        v0_cme = w_bg_1au + (cr_shock_cme_1au - 1.0) * cme_cfg["cme_v_jump_scale"]
    else:
        v0_cme, w_bg_1au, gamma_drag = np.nan, np.nan, np.nan

    keys_list = [
        "cme_mask", "stationary_mask", "cme_bounds", "hcs_time", "sheath_bounds",
        "sep_flux_ch", "sep_pfu10", "sep_pfu100", "ep_meta",
        "bx", "by", "bz", "b", "vx", "vy", "vz", "v", "n_density", "t_temperature",
        "n_macro", "t_macro", "p_tot_macro", "psd_freqs", "comp_freqs",
        "psd_com_b", "psd_dir_b", "psd_dir_v", "psd_rho", "psd_t", "mag_comp",
        "flatness_b", "flatness_v", "flatness_rho", "flatness_t",
        "zeta_q_b", "zeta_q_v", "zeta_q_rho", "zeta_q_t",
        "y_ref_b_53", "y_ref_b_1", "y_ref_v_53", "y_ref_v_1",
        "y_ref_rho_53", "y_ref_rho_1", "y_ref_t_53", "y_ref_t_1",
        "metrics",
    ]
    out_lists = {k: [] for k in keys_list}

    # Per-probe reconstruction
    for i in range(num_probes):
        r_i = float(r_probes[i])
        lon_rad_i = np.radians(lon_wrapped[i])
        lat_rad_i = np.radians(lat_probes[i])

        cme_mask_i = np.zeros(n_points, dtype=bool)
        stationary_mask_i = np.ones(n_points, dtype=bool)
        cme_bounds_h_i = (np.nan, np.nan)
        sheath_bounds_h_i = (np.nan, np.nan)
        hcs_time_h_i = np.nan
        ep_t_si_sec = np.nan
        ep_w_cir_sec = float(cfg["cir_shock"]["cir_comp_width_pts"]) * dt
        ep_t_hcs_sec = np.nan
        ep_w_hps_sec = float(cfg["hcs"]["hps_width_pts"]) * dt
        ep_hits_shock = False
        ep_hits_mc = False
        ep_t_sh_sec = np.nan
        ep_t_sh_end_sec = np.nan
        ep_t_mc_start_sec = np.nan
        ep_t_mc_end_sec = np.nan
        ep_cr_shock = 1.2
        ep_w_sh_sec = float(cfg["cme"]["shock_cme_width_pts"]) * dt
        ep_mc_chord_frac = 1.0
        ep_v_sh_kms = float(v0_cme) if np.isfinite(v0_cme) else float(v_avg_ref)
        ep_b0_mean_nt = float(bg["b0_mag"])
        ep_hps_gauss = np.zeros(n_points, dtype=float)
        ep_xi_sheath = np.zeros(n_points, dtype=float)
        ep_xi_mc = np.zeros(n_points, dtype=float)
        ep_var_mod = np.ones(n_points, dtype=float)

        t_ref_sec_i = time_sec - delta_t_corot_sec[i]

        if has_cir:
            w_s_sec = cfg["cir_shock"]["shock_width_pts"] * dt
            chi_i = 0.5 * (1.0 + np.tanh((t_ref_sec_i - t_si_ref_sec) / w_s_sec))
            stationary_mask_i &= (chi_i < 0.02) | (chi_i > 0.98)
        else:
            chi_i = np.ones(n_points) if flg["wind_type"].lower() == "fast" else np.zeros(n_points)

        one_m_chi = 1.0 - chi_i

        v_sw_i = bg["v_slow_target"] * one_m_chi + bg["v_fast_target"] * chi_i
        n_0_1au = bg["n_slow_target"] * one_m_chi + bg["n_fast_target"] * chi_i
        t_0_1au = bg["t_slow_target"] * one_m_chi + bg["t_fast_target"] * chi_i
        r_A_i = bg["alfven_ratio_slow"] * one_m_chi + bg["alfven_ratio_fast"] * chi_i
        rho_vb_i = bg["corr_vb_slow"] * one_m_chi + bg["corr_vb_fast"] * chi_i

        # Radial expansion factors (MHD background and WKB transverse modes)
        scale_r2 = (1.0 / r_i) ** 2
        scale_r15 = (1.0 / r_i) ** 1.5
        scale_r1 = 1.0 / r_i
        scale_r05 = (1.0 / r_i) ** 0.5
        scale_t = (1.0 / r_i) ** 0.8

        n_profile_i = n_0_1au * scale_r2
        t_profile_i = t_0_1au * scale_t

        # Stationary Parker spiral background
        psi_1au = np.arctan((omega_sun * AU_TO_KM) / v_sw_i)
        b0_r_1au = bg["b0_mag"] * np.cos(psi_1au)
        b0_phi_1au = -bg["b0_mag"] * np.sin(psi_1au)

        b0_x_i = b0_r_1au * scale_r2
        b0_y_i = b0_phi_1au * scale_r1
        b0_z_i = np.zeros(n_points)

        # Localized CIR compression profile
        if has_cir:
            r_c = float(cfg["cir_shock"]["compression_ratio_shock"])
            w_cir_sec = float(cfg["cir_shock"]["cir_comp_width_pts"]) * dt
            sech2_cir = 1.0 / (np.cosh((t_ref_sec_i - t_si_ref_sec) / w_cir_sec) ** 2)
            gamma_cir_i = 1.0 + (r_c - 1.0) * sech2_cir
            ep_t_si_sec = float(t_si_ref_sec + delta_t_corot_sec[i])

            n_profile_i = n_profile_i * gamma_cir_i
            t_profile_i = t_profile_i * gamma_cir_i
            b0_y_i = b0_y_i * gamma_cir_i
        else:
            gamma_cir_i = np.ones(n_points)

        n_bg_pre_hps = n_profile_i.copy()

        b0_mag_i = np.sqrt(b0_x_i ** 2 + b0_y_i ** 2 + b0_z_i ** 2)
        u_par_x = b0_x_i / b0_mag_i
        u_par_y = b0_y_i / b0_mag_i
        u_p1_x = -u_par_y
        u_p1_y = u_par_x

        # HCS polarity reversal and total-pressure-balanced HPS
        if has_hcs:
            w_hcs_sec = cfg["hcs"]["hcs_width_pts"] * dt
            w_hps_sec = cfg["hcs"]["hps_width_pts"] * dt
            delta_hps = float(cfg["hcs"]["hps_temp_dip"])

            pi_hcs_i = -np.tanh((t_ref_sec_i - t_hcs_ref_sec) / w_hcs_sec)
            hps_gauss = np.exp(-0.5 * ((t_ref_sec_i - t_hcs_ref_sec) / w_hps_sec) ** 2)
            ep_hps_gauss = hps_gauss.copy()

            beta_0_i = BETA_CONV * (n_profile_i * t_profile_i) / (b0_mag_i ** 2 + 1e-12)
            t_hps_factor = np.maximum(1.0 - delta_hps * hps_gauss, 0.05)

            t_profile_i = t_profile_i * t_hps_factor
            n_profile_i = n_profile_i * (1.0 / t_hps_factor) * (
                1.0 + (1.0 - pi_hcs_i ** 2) / np.maximum(beta_0_i, 1e-6)
            )

            zero_x = np.where(np.diff(np.sign(pi_hcs_i)))[0]
            ep_t_hcs_sec = float(t_hcs_ref_sec + delta_t_corot_sec[i])
            if len(zero_x) > 0:
                hcs_time_h_i = float(time_hours[zero_x[0]])

            stationary_mask_i &= np.abs(t_ref_sec_i - t_hcs_ref_sec) > (4.0 * max(w_hcs_sec, w_hps_sec))
        else:
            pi_hcs_i = np.ones(n_points)

        p_tot_macro_i = (n_profile_i * 1e6 * K_B * t_profile_i + ((pi_hcs_i * b0_mag_i * 1e-9) ** 2) / (2.0 * MU_0)) * 1e12

        s_f = np.sqrt(chi_i)
        s_s = np.sqrt(one_m_chi)

        gb_par_i = gb_par_f[i] * s_f + gb_par_s[i] * s_s
        db_p1_i = (db_p1_f[i] * s_f + db_p1_s[i] * s_s) * scale_r15 * gamma_cir_i
        db_p2_i = (db_p2_f[i] * s_f + db_p2_s[i] * s_s) * scale_r15 * gamma_cir_i

        dw_p1_b = (dw_p1_f[i] * s_f + dw_p1_s[i] * s_s) * scale_r15 * gamma_cir_i
        dw_p2_b = (dw_p2_f[i] * s_f + dw_p2_s[i] * s_s) * scale_r15 * gamma_cir_i

        dv_par_i = (dv_par_f[i] * s_f + dv_par_s[i] * s_s) * scale_r05
        gn_i = gn_f[i] * s_f + gn_s[i] * s_s
        gt_i = gt_f[i] * s_f + gt_s[i] * s_s

        # 3D magnetic field reconstruction with norm-controlled directional projection
        b0_signed_x = pi_hcs_i * b0_x_i
        b0_signed_y = pi_hcs_i * b0_y_i

        bx_dir = b0_signed_x + db_p1_i * u_p1_x
        by_dir = b0_signed_y + db_p1_i * u_p1_y
        bz_dir = db_p2_i
        b_dir_mag = np.sqrt(bx_dir ** 2 + by_dir ** 2 + bz_dir ** 2) + 1e-12

        var_b_par_local = (var_b_par_f * chi_i + var_b_par_s * one_m_chi) * (scale_r2 ** 2)
        rel_var_b = var_b_par_local / (b0_mag_i ** 2 + 1e-12)
        sig_ln_b = np.sqrt(np.log(1.0 + rel_var_b))
        mod_factor = np.exp(sig_ln_b * gb_par_i - 0.5 * sig_ln_b ** 2)

        b_base_mag = (pi_hcs_i ** 2) * b0_mag_i + (1.0 - pi_hcs_i ** 2) * b_dir_mag
        b_target_mag = b_base_mag * mod_factor

        bx_i = bx_dir * (b_target_mag / b_dir_mag)
        by_i = by_dir * (b_target_mag / b_dir_mag)
        bz_i = bz_dir * (b_target_mag / b_dir_mag)

        bx_bg_mean = b0_signed_x.copy()
        by_bg_mean = b0_signed_y.copy()
        bz_bg_mean = np.zeros(n_points)

        # Transverse velocity fluctuations coupled in Alfvén units
        db_p1_eff = bx_i * u_p1_x + by_i * u_p1_y
        db_p1_eff = db_p1_eff - np.mean(db_p1_eff)
        db_p2_eff = bz_i - np.mean(bz_i)

        std_dw1 = float(np.std(dw_p1_b))
        std_dw2 = float(np.std(dw_p2_b))
        dw_p1_eff = (dw_p1_b - np.mean(dw_p1_b)) * (float(np.std(db_p1_eff)) / std_dw1) if std_dw1 > 1e-12 else np.zeros(n_points)
        dw_p2_eff = (dw_p2_b - np.mean(dw_p2_b)) * (float(np.std(db_p2_eff)) / std_dw2) if std_dw2 > 1e-12 else np.zeros(n_points)

        inv_sqrt_n_bg = ALFVEN_CONV / np.sqrt(np.maximum(n_bg_pre_hps, 1e-6))
        db_a1_i = db_p1_eff * inv_sqrt_n_bg
        db_a2_i = db_p2_eff * inv_sqrt_n_bg
        dw_a1_i = dw_p1_eff * inv_sqrt_n_bg
        dw_a2_i = dw_p2_eff * inv_sqrt_n_bg

        sqrt_rA = np.sqrt(r_A_i)
        rho_eff_i = -pi_hcs_i * rho_vb_i
        sqrt_1m_rho_eff2 = np.sqrt(np.maximum(1.0 - rho_eff_i ** 2, 0.0))

        dv_p1_i = sqrt_rA * (rho_eff_i * db_a1_i + sqrt_1m_rho_eff2 * dw_a1_i)
        dv_p2_i = sqrt_rA * (rho_eff_i * db_a2_i + sqrt_1m_rho_eff2 * dw_a2_i)

        vx_i = v_sw_i + dv_par_i * u_par_x + dv_p1_i * u_p1_x
        vy_i = dv_par_i * u_par_y + dv_p1_i * u_p1_y
        vz_i = dv_p2_i

        # Log-normal variance parameters for n and T
        rel_var_n = (bg["var_n_tot"] * (scale_r2 ** 2)) / (n_profile_i ** 2 + 1e-12)
        rel_var_t = (bg["var_t_tot"] * (scale_t ** 2)) / (t_profile_i ** 2 + 1e-12)
        sig_ln_n = np.sqrt(np.log(1.0 + rel_var_n))
        sig_ln_t = np.sqrt(np.log(1.0 + rel_var_t))

        # Expanding 3D Lundquist CME, curved front, and turbulent sheath
        if has_cme:
            cme_cfg = cfg["cme"]

            r_hat_i = np.array([
                np.cos(lat_rad_i) * np.cos(lon_rad_i),
                np.cos(lat_rad_i) * np.sin(lon_rad_i),
                np.sin(lat_rad_i),
            ])
            r_vec_i = r_i * r_hat_i

            lam_cme = np.radians(cme_cfg["lambda_cme_deg"])
            phi_cme = np.radians(cme_cfg["phi_cme_deg"])
            n_cme = np.array([
                np.cos(lam_cme) * np.cos(phi_cme),
                np.cos(lam_cme) * np.sin(phi_cme),
                np.sin(lam_cme),
            ])

            cos_delta = float(np.clip(np.dot(r_hat_i, n_cme), -1.0, 1.0))
            delta_i = float(np.arccos(cos_delta))
            half_w_mc = np.radians(cme_cfg["half_width_cme_deg"])
            half_w_shock = half_w_mc * float(cme_cfg["shock_width_ratio"])

            kappa_c = float(cme_cfg["front_curvature"])
            r_eff_au = r_i * (1.0 + kappa_c * (1.0 - cos_delta))
            delta_r_km = (r_eff_au - 1.0) * AU_TO_KM

            def dbm_root(t):
                dv = v0_cme - w_bg_1au
                drag_term = np.sign(dv) * (1.0 / gamma_drag) * np.log(1.0 + gamma_drag * np.abs(dv) * t)
                return (w_bg_1au * t + drag_term) - np.abs(delta_r_km)

            if np.abs(delta_r_km) > 1000.0:
                t_guess = np.abs(delta_r_km) / max(v0_cme, 100.0)
                try:
                    dt_flight = float(fsolve(dbm_root, t_guess)[0])
                    shift_cme_sec = dt_flight if delta_r_km > 0.0 else -dt_flight
                except Exception:
                    shift_cme_sec = delta_r_km / max(v0_cme, 100.0)
            else:
                shift_cme_sec = 0.0

            t_center_sec_i = t_center_1au_sec + shift_cme_sec

            z_axis = np.array([0.0, 0.0, 1.0])
            e_T = np.cross(z_axis, n_cme)
            e_T = np.array([0.0, 1.0, 0.0]) if np.linalg.norm(e_T) < 1e-8 else (e_T / np.linalg.norm(e_T))
            e_N = np.cross(n_cme, e_T)

            theta_fr = np.radians(cme_cfg["theta_fr_deg"])
            phi_fr = np.radians(cme_cfg["phi_fr_deg"])
            a_hat = (
                np.cos(theta_fr) * np.cos(phi_fr) * n_cme
                + np.cos(theta_fr) * np.sin(phi_fr) * e_T
                + np.sin(theta_fr) * e_N
            )
            a_hat = a_hat / np.linalg.norm(a_hat)

            q_vec = n_cme - np.dot(n_cme, a_hat) * a_hat
            e_1 = e_T.copy() if np.linalg.norm(q_vec) < 1e-6 else (q_vec / np.linalg.norm(q_vec))
            e_2 = np.cross(a_hat, e_1)
            e_2 = e_2 / np.linalg.norm(e_2)

            r_mc_1au_au = (0.5 * cme_cfg["fr_dur_max_h"] * 3600.0 * v0_cme) / AU_TO_KM
            r_mc_i_au = r_mc_1au_au * r_i

            dr_trans = r_vec_i - np.dot(r_vec_i, n_cme) * n_cme
            p0_signed_au = float(np.dot(dr_trans, e_2))
            p0_abs_au = abs(p0_signed_au)

            hits_mc = (delta_i <= half_w_mc) and (p0_abs_au < r_mc_i_au)
            hits_shock = delta_i <= half_w_shock

            if hits_shock:
                shock_lat_decay = np.exp(-0.5 * (delta_i / max(half_w_mc, 1e-4)) ** 2)
                b_mc0_center_i = cme_cfg["fr_amp_max"] * (1.0 / r_i) ** 2
                cme_strength_i = (b_mc0_center_i * shock_lat_decay) / max(float(np.mean(b0_mag_i)), 0.1)
                cr_shock_i = float(np.clip(1.2 + cme_strength_i * cme_cfg["cme_shock_efficiency"], 1.05, 3.5))

                if hits_mc:
                    chord_half_au = np.sqrt(r_mc_i_au ** 2 - p0_abs_au ** 2)
                    half_dur_sec_i = (chord_half_au * AU_TO_KM) / max(v0_cme, 100.0)
                else:
                    half_dur_sec_i = 0.0

                cme_start_sec_i = t_center_sec_i - half_dur_sec_i
                cme_end_sec_i = t_center_sec_i + half_dur_sec_i
                gap_sec_i = (cme_cfg["gap_shock_cme_hours"] * 3600.0) * r_i
                shock_time_sec_i = cme_start_sec_i - gap_sec_i

                w_sh_sec = max(cme_cfg["shock_cme_width_pts"] * dt, dt)
                fade_sheath_sec = max(10.0 * dt, 2.0 * w_sh_sec)

                sheath_end_sec_i = cme_start_sec_i if hits_mc else (shock_time_sec_i + 1.5 * gap_sec_i)

                xi_sheath = 0.5 * (
                    np.tanh((time_sec - shock_time_sec_i) / w_sh_sec)
                    - np.tanh((time_sec - sheath_end_sec_i) / fade_sheath_sec)
                )
                xi_sheath = np.clip(xi_sheath, 0.0, 1.0)
                sheath_bounds_h_i = (shock_time_sec_i / 3600.0, sheath_end_sec_i / 3600.0)
                ep_hits_shock = True
                ep_hits_mc = bool(hits_mc and half_dur_sec_i > 2.0 * dt)
                ep_t_sh_sec = float(shock_time_sec_i)
                ep_t_sh_end_sec = float(sheath_end_sec_i)
                ep_t_mc_start_sec = float(cme_start_sec_i) if ep_hits_mc else np.nan
                ep_t_mc_end_sec = float(cme_end_sec_i) if ep_hits_mc else np.nan
                ep_cr_shock = float(cr_shock_i)
                ep_w_sh_sec = float(w_sh_sec)
                ep_mc_chord_frac = float(chord_half_au / max(r_mc_i_au, 1e-6)) if ep_hits_mc else 0.0
                ep_v_sh_kms = float(v_avg_ref + (cr_shock_i - 1.0) * cme_cfg["cme_v_jump_scale"])
                ep_b0_mean_nt = float(np.mean(b0_mag_i))

                if hits_mc and half_dur_sec_i > 2.0 * dt:
                    fade_mc_sec = max(6.0 * dt, 0.06 * 2.0 * half_dur_sec_i)
                    xi_mc = 0.5 * (
                        np.tanh((time_sec - cme_start_sec_i) / fade_mc_sec)
                        - np.tanh((time_sec - cme_end_sec_i) / fade_mc_sec)
                    )
                    xi_mc = np.clip(xi_mc, 0.0, 1.0)
                    cme_mask_i = (time_sec >= cme_start_sec_i) & (time_sec <= cme_end_sec_i)
                    cme_bounds_h_i = (cme_start_sec_i / 3600.0, cme_end_sec_i / 3600.0)
                else:
                    xi_mc = np.zeros(n_points)

                stationary_mask_i &= (time_sec < shock_time_sec_i - 5.0 * w_sh_sec) | (
                    time_sec > max(cme_end_sec_i, sheath_end_sec_i) + 10.0 * dt
                )

                v_jump_i = (cr_shock_i - 1.0) * cme_cfg["cme_v_jump_scale"]
                vx_i = vx_i + v_jump_i * (xi_sheath + 0.5 * xi_mc)

                shock_b_comp = 1.0 + (cr_shock_i - 1.0) * xi_sheath
                by_i = by_i * shock_b_comp
                bz_i = bz_i * shock_b_comp

                n_profile_i = n_profile_i * (1.0 + (cr_shock_i - 1.0) * xi_sheath)
                n_profile_i = n_profile_i * (1.0 - xi_mc * (1.0 - cme_cfg["fr_density_dip"]))

                t_profile_i = t_profile_i * (1.0 + (cr_shock_i * cme_cfg["cme_sheath_t_scale"] - 1.0) * xi_sheath)
                t_profile_i = t_profile_i * (1.0 - xi_mc * (1.0 - cme_cfg["fr_temp_dip"]))

                gamma_sh = max(float(cme_cfg["sheath_var_amp"]), 1.0)
                eta_q = float(np.clip(cme_cfg["mc_var_quench"], 0.0, 1.0))

                b_sh_std = np.sqrt(bg["var_b_tot"] * (gamma_sh - 1.0)) * scale_r15
                v_sh_std = np.sqrt(max(bg["var_v_par"], 100.0) * (gamma_sh - 1.0)) * scale_r05
                s_sh = np.sqrt(xi_sheath)

                bx_i = bx_i + s_sh * b_sh_std * 0.5 * sh_bx_bank[i]
                by_i = by_i + s_sh * b_sh_std * sh_by_bank[i]
                bz_i = bz_i + s_sh * b_sh_std * sh_bz_bank[i]

                vx_i = vx_i + s_sh * v_sh_std * sh_vx_bank[i]
                vy_i = vy_i + s_sh * v_sh_std * 0.5 * sh_vy_bank[i]
                vz_i = vz_i + s_sh * v_sh_std * 0.5 * sh_vz_bank[i]

                gn_i = gn_i * np.sqrt(1.0 - xi_sheath) + sh_gn_bank[i] * s_sh
                gt_i = gt_i * np.sqrt(1.0 - xi_sheath) + sh_gt_bank[i] * s_sh
                var_mod_thermo = np.sqrt(
                    np.maximum(1.0 + (gamma_sh - 1.0) * xi_sheath - (1.0 - eta_q) * xi_mc, 1e-4)
                )
                sig_ln_n = sig_ln_n * var_mod_thermo
                sig_ln_t = sig_ln_t * var_mod_thermo
                ep_xi_sheath = xi_sheath.copy()
                ep_xi_mc = xi_mc.copy()
                ep_var_mod = var_mod_thermo.copy()

                if hits_mc and half_dur_sec_i > 2.0 * dt:
                    tau_fr = (time_sec - t_center_sec_i) / half_dur_sec_i
                    tau_clamped = np.clip(tau_fr, -1.0, 1.0)

                    v_exp = float(cme_cfg["fr_expansion_speed"])
                    max_dr = 0.4 * r_mc_i_au
                    dr_t = np.clip((v_exp * (time_sec - t_center_sec_i)) / AU_TO_KM, -max_dr, max_dr)
                    r_mc_t = r_mc_i_au + dr_t
                    b_mc0_t = b_mc0_center_i * (r_mc_i_au / r_mc_t) ** 2

                    eps_exp = min(v_exp / (2.0 * max(v0_cme, 100.0)), 0.45)
                    tau_asym = np.clip(tau_clamped - eps_exp * (tau_clamped ** 2 - 1.0), -1.0, 1.0)
                    x_chord_au = -tau_asym * chord_half_au

                    r_tilde = np.clip(np.sqrt(x_chord_au ** 2 + p0_signed_au ** 2) / r_mc_t, 0.0, 1.0)
                    phi_cyl = np.arctan2(p0_signed_au, x_chord_au)

                    chi_01 = 2.4048255577
                    H_chir = float(cme_cfg["helicity"])
                    b_axial = b_mc0_t * sp.j0(chi_01 * r_tilde)
                    b_poloidal = H_chir * b_mc0_t * sp.j1(chi_01 * r_tilde)

                    ephi_x = -np.sin(phi_cyl) * e_1[0] + np.cos(phi_cyl) * e_2[0]
                    ephi_y = -np.sin(phi_cyl) * e_1[1] + np.cos(phi_cyl) * e_2[1]
                    ephi_z = -np.sin(phi_cyl) * e_1[2] + np.cos(phi_cyl) * e_2[2]

                    b_mc_x = b_axial * a_hat[0] + b_poloidal * ephi_x
                    b_mc_y = b_axial * a_hat[1] + b_poloidal * ephi_y
                    b_mc_z = b_axial * a_hat[2] + b_poloidal * ephi_z

                    fluct_bx = bx_i - bx_bg_mean
                    fluct_by = by_i - by_bg_mean
                    fluct_bz = bz_i - bz_bg_mean
                    sqrt_eta = np.sqrt(eta_q)

                    bx_i = (1.0 - xi_mc) * bx_i + xi_mc * (b_mc_x + sqrt_eta * fluct_bx)
                    by_i = (1.0 - xi_mc) * by_i + xi_mc * (b_mc_y + sqrt_eta * fluct_by)
                    bz_i = (1.0 - xi_mc) * bz_i + xi_mc * (b_mc_z + sqrt_eta * fluct_bz)

                    vx_i = vx_i - (v_exp * tau_clamped) * xi_mc
                    if p0_abs_au > 0.0:
                        defl = v_exp * (p0_signed_au / r_mc_i_au) * xi_mc
                        vy_i = vy_i + defl * e_2[1]
                        vz_i = vz_i + defl * e_2[2]

        n_density_i = n_profile_i * np.exp(sig_ln_n * gn_i - 0.5 * sig_ln_n ** 2)
        t_temperature_i = t_profile_i * np.exp(sig_ln_t * gt_i - 0.5 * sig_ln_t ** 2)

        b_mag_i = np.sqrt(bx_i ** 2 + by_i ** 2 + bz_i ** 2)
        v_mag_i = np.sqrt(vx_i ** 2 + vy_i ** 2 + vz_i ** 2)

        # Spectral and intermittency diagnostics
        diag_mask = stationary_mask_i if flg.get("stationary_diag_only", True) else None

        f_psd, psd_com_b_i = compute_psd_segment(b_mag_i, dt, mask=diag_mask)
        _, psd_bx = compute_psd_segment(bx_i, dt, mask=diag_mask)
        _, psd_by = compute_psd_segment(by_i, dt, mask=diag_mask)
        _, psd_bz = compute_psd_segment(bz_i, dt, mask=diag_mask)
        psd_dir_b_i = psd_bx + psd_by + psd_bz

        _, psd_vx = compute_psd_segment(vx_i, dt, mask=diag_mask)
        _, psd_vy = compute_psd_segment(vy_i, dt, mask=diag_mask)
        _, psd_vz = compute_psd_segment(vz_i, dt, mask=diag_mask)
        psd_dir_v_i = psd_vx + psd_vy + psd_vz

        _, psd_rho_i = compute_psd_segment(n_density_i, dt, mask=diag_mask)
        _, psd_t_i = compute_psd_segment(t_temperature_i, dt, mask=diag_mask)

        f_comp_i, mag_comp_i, cb_mean_i = compute_welch_compressibility(
            b_mag_i, bx_i, by_i, bz_i, dt, mask=diag_mask
        )

        idx_brk_arr = np.where(f_psd >= f_break)[0]
        idx_brk = int(idx_brk_arr[0]) if len(idx_brk_arr) > 0 else max(1, len(f_psd) // 10)
        win_end = min(idx_brk + 15, len(f_psd) - 1)
        y_53 = f_psd ** (-5.0 / 3.0)
        y_1 = f_psd ** (-1.0)

        def anchor_refs(psd_arr):
            sc = np.mean(psd_arr[idx_brk:win_end]) / np.mean(y_53[idx_brk:win_end])
            return y_53 * sc, y_1 * sc * (f_break ** (-2.0 / 3.0))

        y_ref_b_53_i, y_ref_b_1_i = anchor_refs(psd_dir_b_i)
        y_ref_v_53_i, y_ref_v_1_i = anchor_refs(psd_dir_v_i)
        y_ref_rho_53_i, y_ref_rho_1_i = anchor_refs(psd_rho_i)
        y_ref_t_53_i, y_ref_t_1_i = anchor_refs(psd_t_i)

        flat_b_i, _, zeta_b_i = compute_structure_functions_and_flatness(
            bz_i, dt, t_break, tau_steps, q_values=q_values, mask=diag_mask
        )
        flat_v_i, _, zeta_v_i = compute_structure_functions_and_flatness(
            vz_i, dt, t_break, tau_steps, q_values=q_values, mask=diag_mask
        )
        flat_rho_i, _, zeta_rho_i = compute_structure_functions_and_flatness(
            n_density_i, dt, t_break, tau_steps, q_values=q_values, mask=diag_mask
        )
        flat_t_i, _, zeta_t_i = compute_structure_functions_and_flatness(
            t_temperature_i, dt, t_break, tau_steps, q_values=q_values, mask=diag_mask
        )

        metrics_i = calculate_probe_metrics(
            b_mag=b_mag_i,
            bx=bx_i,
            by=by_i,
            bz=bz_i,
            vx=vx_i,
            vy=vy_i,
            vz=vz_i,
            v_mag=v_mag_i,
            n_density=n_density_i,
            t_temperature=t_temperature_i,
            u_p1_x=u_p1_x,
            u_p1_y=u_p1_y,
            magnetic_compressibility=cb_mean_i,
            zeta_4_meas=zeta_b_i[3],
            cme_mask=cme_mask_i,
            r_au=r_i,
            flux_rope=flg["flux_rope"],
            gamma=gamma_drag,
            stationary_mask=stationary_mask_i,
        )

        out_lists["cme_mask"].append(cme_mask_i)
        out_lists["stationary_mask"].append(stationary_mask_i)
        out_lists["cme_bounds"].append(cme_bounds_h_i)
        out_lists["hcs_time"].append(hcs_time_h_i)
        out_lists["sheath_bounds"].append(sheath_bounds_h_i)
        out_lists["bx"].append(bx_i)
        out_lists["by"].append(by_i)
        out_lists["bz"].append(bz_i)
        out_lists["b"].append(b_mag_i)
        out_lists["vx"].append(vx_i)
        out_lists["vy"].append(vy_i)
        out_lists["vz"].append(vz_i)
        out_lists["v"].append(v_mag_i)
        out_lists["n_density"].append(n_density_i)
        out_lists["t_temperature"].append(t_temperature_i)
        out_lists["n_macro"].append(n_profile_i)
        out_lists["t_macro"].append(t_profile_i)
        out_lists["p_tot_macro"].append(p_tot_macro_i)
        out_lists["psd_freqs"].append(f_psd)
        out_lists["comp_freqs"].append(f_comp_i)
        out_lists["psd_com_b"].append(psd_com_b_i)
        out_lists["psd_dir_b"].append(psd_dir_b_i)
        out_lists["psd_dir_v"].append(psd_dir_v_i)
        out_lists["psd_rho"].append(psd_rho_i)
        out_lists["psd_t"].append(psd_t_i)
        out_lists["mag_comp"].append(mag_comp_i)
        out_lists["flatness_b"].append(flat_b_i)
        out_lists["flatness_v"].append(flat_v_i)
        out_lists["flatness_rho"].append(flat_rho_i)
        out_lists["flatness_t"].append(flat_t_i)
        out_lists["zeta_q_b"].append(zeta_b_i)
        out_lists["zeta_q_v"].append(zeta_v_i)
        out_lists["zeta_q_rho"].append(zeta_rho_i)
        out_lists["zeta_q_t"].append(zeta_t_i)
        out_lists["y_ref_b_53"].append(y_ref_b_53_i)
        out_lists["y_ref_b_1"].append(y_ref_b_1_i)
        out_lists["y_ref_v_53"].append(y_ref_v_53_i)
        out_lists["y_ref_v_1"].append(y_ref_v_1_i)
        out_lists["y_ref_rho_53"].append(y_ref_rho_53_i)
        out_lists["y_ref_rho_1"].append(y_ref_rho_1_i)
        out_lists["y_ref_t_53"].append(y_ref_t_53_i)
        out_lists["y_ref_t_1"].append(y_ref_t_1_i)
        # Synthetic energetic proton environment (GCR + HCS/HPS + CIR + CME SEP/ESP/FD)
        # Coupled to local MHD fields (B_i, V_i), PAD/FoV geometry, cumulative ForbMod barriers,
        # and energy-dependent Cholesky-correlated multifractal turbulence (C_ij_LE & C_ij_HE)
        v_sw_mean_i = float(np.mean(v_sw_i))
        l_spiral_i = parker_spiral_length_au(r_i, v_sw_mean_i, omega_sun=omega_sun)

        g_gcr_le_i = g_gcr_f[i] * s_f + g_gcr_s[i] * s_s
        g_sep_le_i = g_sep_f[i] * s_f + g_sep_s[i] * s_s
        g_gcr_he_i = g_gcr_he_f[i] * s_f + g_gcr_he_s[i] * s_s
        g_sep_he_i = g_sep_he_f[i] * s_f + g_sep_he_s[i] * s_s
        g_drop_i = g_drop_f[i] * s_f + g_drop_s[i] * s_s
        if has_cme and ep_hits_shock:
            g_sep_le_i = g_sep_le_i * np.sqrt(1.0 - ep_xi_sheath) + g_sep_sh_bank[i] * np.sqrt(ep_xi_sheath)
            g_gcr_le_i = g_gcr_le_i * np.sqrt(1.0 - ep_xi_sheath) + g_sep_sh_bank[i] * np.sqrt(ep_xi_sheath)

        # Convected intermittent flux-tube dropouts (Mazur et al. 2000), suppressed inside closed MC
        drop_excess = np.maximum(-g_drop_i - 1.50, 0.0)
        dropout_raw = np.clip(np.exp(-0.78 * drop_excess), 0.16, 1.0)
        dropout_i = dropout_raw + (1.0 - dropout_raw) * ep_xi_mc

        # Local MHD coupling drivers: turbulent V*|B| barrier fluctuations and |B|/B0 compression ratio
        vb_macro_i = np.maximum(v_sw_i * b0_mag_i, 1.0)
        vb_turb_i = np.clip((v_mag_i * b_mag_i) / vb_macro_i - 1.0, -0.6, 2.5)
        b_comp_ratio_i = np.clip(b_mag_i / np.maximum(b0_mag_i, 0.5), 0.30, 3.50)

        # Pitch-angle geometry: cos(theta_B) between RML-RAD boresight and sunward local field line b_sun(t)
        # In outward sector (Pi >= 0), anti-sunward streaming particles arrive from -B/|B|; in inward sector, from +B/|B|.
        pol_sgn = np.where(pi_hcs_i >= 0.0, 1.0, -1.0)
        inv_bmag = 1.0 / np.maximum(b_mag_i, 1e-6)
        bsun_x = -pol_sgn * bx_i * inv_bmag
        bsun_y = -pol_sgn * by_i * inv_bmag
        bsun_z = -pol_sgn * bz_i * inv_bmag

        boresight_mode = cfg["energetic"].get("pad_boresight", "parker_sunward")
        if boresight_mode == "radial_sunward":
            n_fov = np.array([-1.0, 0.0, 0.0])
        elif boresight_mode == "anti_sunward":
            n_fov = np.array([1.0, 0.0, 0.0])
        else:
            # Nominal sunward Parker spiral (45 deg solar west of Sun-SC line)
            n_fov = np.array([-np.cos(np.radians(45.0)), np.sin(np.radians(45.0)), 0.0])
        cos_theta_b_i = np.clip(bsun_x * n_fov[0] + bsun_y * n_fov[1] + bsun_z * n_fov[2], -1.0, 1.0)

        # Cumulative magnetic-barrier Forbush Decrease profiles (ForbMod-inspired, driven by actual |B_i|, |V_i|)
        tau_rec_sec = max(float(cfg["energetic"]["cme_fd_rec_h"]) * 3600.0, 3600.0)
        fd_sh_barrier_i = np.zeros(n_points, dtype=float)
        fd_mc_barrier_i = np.zeros(n_points, dtype=float)

        if has_cme:
            cme_cfg_ep = cfg["cme"]
            # Realistic Parker-spiral footpoint connectivity with East-West asymmetry (Lario et al. 2013)
            phi_fp_deg_i = float(lon_wrapped[i] + np.degrees((omega_sun * r_i * AU_TO_KM) / max(v_sw_mean_i, 100.0)))
            phi_src_deg = float(cme_cfg_ep["phi_cme_deg"] + np.degrees((omega_sun * AU_TO_KM) / max(v_avg_ref, 100.0)))
            dphi_signed = float(((phi_fp_deg_i - phi_src_deg + 180.0) % 360.0) - 180.0)
            delta_conn = dphi_signed - 8.0
            sig_conn = max(float(cfg["energetic"]["cme_sep_conn_sigma_deg"]), 5.0)
            sig_side = (1.15 * sig_conn) if (delta_conn >= 0.0) else (0.85 * sig_conn)
            w_conn_i = float(np.exp(-0.5 * (delta_conn / sig_side) ** 2))
            dphi_eff_i = abs(delta_conn)

            # Solar release time preceding 1 au CME arrival (kept safely inside simulation window)
            t_sh_1au_est = t_center_1au_sec - 0.5 * cme_cfg_ep["fr_dur_max_h"] * 3600.0 - cme_cfg_ep["gap_shock_cme_hours"] * 3600.0
            t_transit_est = min(0.32 * (n_points * dt), (0.85 * AU_TO_KM) / max(v0_cme, 400.0))
            t_rel_sec_i = float(max(0.08 * (n_points * dt), t_sh_1au_est - t_transit_est))

            # Exact non-relativistic DSA spectral index & physical ESP cutoff energy
            gamma_dsa_esp = float(np.clip((ep_cr_shock + 2.0) / (2.0 * max(ep_cr_shock - 1.0, 0.15)), 1.0, 6.0))
            emax_esp_mev = float(np.clip(20.0 * ((ep_v_sh_kms / 800.0) ** 2) * (ep_b0_mean_nt / 7.5), 6.0, 150.0))

            if ep_hits_shock:
                decay_rec = float(np.exp(-dt / tau_rec_sec))
                # Step 1: leaky cumulative integral of actual simulated sheath excess V*|B| - V_bg*B0
                vb_excess_sh = np.maximum(v_mag_i * b_mag_i - vb_macro_i, 0.0) * ep_xi_sheath
                i_sh_cum = signal.lfilter([dt], [1.0, -decay_rec], vb_excess_sh)
                gap_ref_sec = max(float(cme_cfg_ep["gap_shock_cme_hours"]) * 3600.0 * r_i, 1800.0)
                i_sh_ref = max(0.85 * float(np.mean(vb_macro_i)) * gap_ref_sec, 1.0)
                fd_sh_barrier_i = np.clip(i_sh_cum / i_sh_ref, 0.0, 3.0)

                # Step 2: closed-loop Lundquist MC diffusive barrier + leaky wake recovery
                if ep_hits_mc and np.isfinite(ep_t_mc_start_sec) and np.isfinite(ep_t_mc_end_sec):
                    mc_dur = max(ep_t_mc_end_sec - ep_t_mc_start_sec, 1800.0)
                    u_mc = np.clip((time_sec - ep_t_mc_start_sec) / mc_dur, 0.0, 1.0)
                    b_mc_ref = max(float(cme_cfg_ep["fr_amp_max"]) * ((1.0 / r_i) ** 2), 1.0)
                    b_mc_loc = b_mag_i * ep_xi_mc
                    # Diffusive penetration core proportional to actual local |B_MC(t)| * sin(pi u)
                    core_diff = (b_mc_loc / b_mc_ref) * np.sin(np.pi * u_mc) * ((time_sec >= ep_t_mc_start_sec) & (time_sec <= ep_t_mc_end_sec))
                    # Cumulative leaky wake from actual local MC magnetic barrier
                    i_mc_cum = signal.lfilter([dt], [1.0, -decay_rec], b_mc_loc)
                    mc_dur_ref = max(float(cme_cfg_ep["fr_dur_max_h"]) * 3600.0 * r_i, 3600.0)
                    i_mc_ref = max(0.55 * b_mc_ref * mc_dur_ref, 1.0)
                    fd_mc_barrier_i = np.clip(ep_mc_chord_frac * (0.65 * core_diff + 0.45 * (i_mc_cum / i_mc_ref)), 0.0, 3.0)
        else:
            dphi_signed, dphi_eff_i, w_conn_i, t_rel_sec_i = 0.0, 0.0, 0.0, np.nan
            gamma_dsa_esp, emax_esp_mev = np.nan, np.nan

        ep_meta_i = {
            "r_au": r_i,
            "lon_deg": float(lon_wrapped[i]),
            "v_sw_mean_kms": v_sw_mean_i,
            "l_spiral_au": l_spiral_i,
            "t_si_sec": ep_t_si_sec,
            "w_cir_sec": ep_w_cir_sec,
            "r_c_cir": float(cfg["cir_shock"]["compression_ratio_shock"]),
            "t_hcs_sec": ep_t_hcs_sec,
            "w_hps_sec": ep_w_hps_sec,
            "t_rel_sec": t_rel_sec_i,
            "w_conn": w_conn_i,
            "dphi_signed_deg": dphi_signed,
            "dphi_eff_deg": dphi_eff_i,
            "hits_shock": ep_hits_shock,
            "hits_mc": ep_hits_mc,
            "t_sh_sec": ep_t_sh_sec,
            "t_sh_end_sec": ep_t_sh_end_sec,
            "t_mc_start_sec": ep_t_mc_start_sec,
            "t_mc_end_sec": ep_t_mc_end_sec,
            "cr_shock_i": ep_cr_shock,
            "w_sh_sec": ep_w_sh_sec,
            "mc_chord_frac": ep_mc_chord_frac,
            "gamma_dsa_esp": gamma_dsa_esp,
            "emax_esp_mev": emax_esp_mev,
            # Time-resolved local MHD, PAD/FoV, ForbMod barrier & dual-scale Cholesky turbulent drivers
            "time_sec": time_sec,
            "g_gcr_le": g_gcr_le_i,
            "g_gcr_he": g_gcr_he_i,
            "g_sep_le": g_sep_le_i,
            "g_sep_he": g_sep_he_i,
            "ep_var_mod": ep_var_mod,
            "dropout": dropout_i,
            "vb_turb": vb_turb_i,
            "b_comp_ratio": b_comp_ratio_i,
            "cos_theta_b": cos_theta_b_i,
            "fd_sh_barrier": fd_sh_barrier_i,
            "fd_mc_barrier": fd_mc_barrier_i,
            "chi": chi_i,
            "gamma_cir": gamma_cir_i,
            "pi_hcs": pi_hcs_i,
            "hps_gauss": ep_hps_gauss,
            "xi_sheath": ep_xi_sheath,
            "xi_mc": ep_xi_mc,
        }
        sep_flux_ch_i, sep_pfu10_i, sep_pfu100_i = compute_synthetic_ep_summary(time_sec, ep_meta_i, cfg)

        out_lists["sep_flux_ch"].append(sep_flux_ch_i)
        out_lists["sep_pfu10"].append(sep_pfu10_i)
        out_lists["sep_pfu100"].append(sep_pfu100_i)
        out_lists["ep_meta"].append(ep_meta_i)
        out_lists["metrics"].append(metrics_i)

    ragged_keys = {
        "psd_freqs", "comp_freqs", "psd_com_b", "psd_dir_b", "psd_dir_v", "psd_rho", "psd_t",
        "mag_comp", "y_ref_b_53", "y_ref_b_1", "y_ref_v_53", "y_ref_v_1",
        "y_ref_rho_53", "y_ref_rho_1", "y_ref_t_53", "y_ref_t_1", "ep_meta", "metrics",
    }
    sim_data = {
        k: (out_lists[k] if k in ragged_keys else np.array(out_lists[k]))
        for k in keys_list
    }
    sim_data["corr_matrix"] = corr_matrix
    sim_data["corr_matrix_he"] = corr_matrix_he
    sim_data["delta_t_adv_sec"] = delta_t_adv_sec
    sim_data["delta_t_corot_sec"] = delta_t_corot_sec
    sim_data["q_values"] = q_values
    sim_data["zeta_q_theory"] = zeta_q_theory

    return time_hours, tau_minutes, master_seed, sim_data

# ==============================================
# == 3. PLASMA ANALYZER (PLA) TRANSFER ENGINE ==
# ==============================================

def default_pla_config():
    """Default top-hat electrostatic analyzer parameters (Nicolaou et al., 2020)."""
    return {
        "n_e": 64,
        "e_min_ev": 50.0,
        "e_max_ev": 36000.0,
        "n_theta": 16,
        "fov_theta_deg": 22.5,
        "n_phi": 9,
        "fov_phi_deg": 22.5,
        # G_U = A_0 * (dU/U) * dTheta * dPhi = 7.8e-6 cm^2 sr (Nicolaou et al. 2020, Eq. 3)
        # Equivalently G_E = A_0 * (dE/E) * dTheta * dPhi = 2 * G_U = 1.56e-5 cm^2 sr
        "g_factor_u_cm2_sr": 7.8e-6,
        "dtau_ms": 1.0,
        "enable_deadtime": True,
        "dead_time_s": 1.0e-7,
        "noise_order": "poisson_then_deadtime",  # or "deadtime_then_poisson"
        "pla_seed": 1234,
    }

def build_pla_grid(pla_cfg):
    """Builds the 3D (E, Theta, Phi) pixel grid and integration weights for the plasma analyzer."""
    n_e = int(pla_cfg["n_e"])
    e_min_ev = float(pla_cfg["e_min_ev"])
    e_max_ev = float(pla_cfg["e_max_ev"])
    n_theta = int(pla_cfg["n_theta"])
    fov_theta_deg = float(pla_cfg["fov_theta_deg"])
    n_phi = int(pla_cfg["n_phi"])
    fov_phi_deg = float(pla_cfg["fov_phi_deg"])

    # Logarithmic energy grid centered on n_e steps between e_min_ev and e_max_ev
    e_ev = np.geomspace(e_min_ev, e_max_ev, n_e)
    dlog_e = np.log(e_max_ev / e_min_ev) / max(n_e - 1, 1)
    e_edges_ev = np.geomspace(
        e_min_ev * np.exp(-0.5 * dlog_e),
        e_max_ev * np.exp(0.5 * dlog_e),
        n_e + 1,
    )

    e_j = e_ev * Q_E
    u_ms = np.sqrt(2.0 * e_j / M_P)
    u_edges_ms = np.sqrt(2.0 * (e_edges_ev * Q_E) / M_P)
    du_ms = np.diff(u_edges_ms)

    # Elevation (Theta) and azimuth (Phi) grids
    theta_edges_deg = np.linspace(-fov_theta_deg, fov_theta_deg, n_theta + 1)
    theta_deg = 0.5 * (theta_edges_deg[:-1] + theta_edges_deg[1:])
    theta_rad = np.radians(theta_deg)
    dtheta_rad = np.radians(np.diff(theta_edges_deg))

    phi_edges_deg = np.linspace(-fov_phi_deg, fov_phi_deg, n_phi + 1)
    phi_deg = 0.5 * (phi_edges_deg[:-1] + phi_edges_deg[1:])
    phi_rad = np.radians(phi_deg)
    dphi_rad = np.radians(np.diff(phi_edges_deg))

    # 3D Cartesian velocity coordinates of each (E, Theta, Phi) pixel center [m s^-1]
    cos_t = np.cos(theta_rad)
    sin_t = np.sin(theta_rad)
    cos_p = np.cos(phi_rad)
    sin_p = np.sin(phi_rad)

    ux_3d = u_ms[:, None, None] * cos_t[None, :, None] * cos_p[None, None, :]
    uy_3d = u_ms[:, None, None] * cos_t[None, :, None] * sin_p[None, None, :]
    uz_3d = np.broadcast_to(
        u_ms[:, None, None] * sin_t[None, :, None],
        (n_e, n_theta, n_phi),
    ).copy()

    # Phase-space volume element d^3u = U^2 dU' cos(Theta) dTheta' dPhi' [m^3 s^-3]
    d3u_3d = (
        (u_ms ** 2 * du_ms)[:, None, None]
        * (cos_t * dtheta_rad)[None, :, None]
        * dphi_rad[None, None, :]
    )

    # Forward conversion factor: C(E, Theta, Phi) = VDF * G_E * E^2 * Dtau * 2 / m_p^2
    # where G_E = 2 * G_U (since dE/E = 2 dU/U) and 1 cm^2 = 1e-4 m^2
    g_e_m2_sr = 2.0 * float(pla_cfg["g_factor_u_cm2_sr"]) * 1e-4
    dtau_s = float(pla_cfg["dtau_ms"]) * 1e-3
    count_factor_e = g_e_m2_sr * (e_j ** 2) * dtau_s * (2.0 / (M_P ** 2))
    count_factor_3d = np.broadcast_to(count_factor_e[:, None, None], (n_e, n_theta, n_phi)).copy()

    return {
        "n_e": n_e,
        "n_theta": n_theta,
        "n_phi": n_phi,
        "e_ev": e_ev,
        "e_edges_ev": e_edges_ev,
        "u_ms": u_ms,
        "theta_deg": theta_deg,
        "theta_edges_deg": theta_edges_deg,
        "phi_deg": phi_deg,
        "phi_edges_deg": phi_edges_deg,
        "ux_flat": ux_3d.ravel(),
        "uy_flat": uy_3d.ravel(),
        "uz_flat": uz_3d.ravel(),
        "d3u_flat": d3u_3d.ravel(),
        "factor_flat": count_factor_3d.ravel(),
        "dtau_s": dtau_s,
    }

def _sample_poisson(rng, lam):
    """Safely draws Poisson counts, falling back to Gaussian approximation for lambda > 1e8."""
    lam_clean = np.maximum(np.nan_to_num(lam, nan=0.0, posinf=1e12, neginf=0.0), 0.0)
    out = np.empty_like(lam_clean, dtype=float)
    high = lam_clean > 1e8
    if np.any(~high):
        out[~high] = rng.poisson(lam_clean[~high])
    if np.any(high):
        out[high] = np.maximum(0.0, np.rint(rng.normal(lam_clean[high], np.sqrt(lam_clean[high]))))
    return out

def _apply_detector_and_invert(c_exp, pla_cfg, dtau_s, rng):
    """Applies Poisson counting statistics + optional dead-time saturation and recovers C_out."""
    enable_dt = bool(pla_cfg["enable_deadtime"])
    td_s = float(pla_cfg["dead_time_s"])
    alpha = td_s / max(dtau_s, 1e-12)
    order = pla_cfg.get("noise_order", "poisson_then_deadtime")

    if enable_dt and alpha > 0.0:
        if order == "deadtime_then_poisson":
            # Nicolaou et al. (2020), Eqs. (5)-(6)
            c_sat = c_exp / (1.0 + alpha * c_exp)
            c_meas = _sample_poisson(rng, c_sat)
        else:
            # Updated physical order: Poisson first, then non-paralyzable dead-time counter
            c_pois = _sample_poisson(rng, c_exp)
            c_meas = np.rint(c_pois / (1.0 + alpha * c_pois))

        # Dead-time correction, Eq. (7) of Nicolaou et al. (2020)
        denom = 1.0 - alpha * c_meas
        c_out = np.where(denom > 0.0, c_meas / np.where(denom > 0.0, denom, 1.0), -1.0)

        # Replace saturated/negative C_out with max valid value in each sample (Sec. 2.5)
        invalid = c_out < 0.0
        if np.any(invalid):
            valid_vals = np.where(~invalid, c_out, 0.0)
            row_max = np.max(valid_vals, axis=-1, keepdims=True)
            c_out = np.where(invalid, row_max, c_out)
    else:
        c_meas = _sample_poisson(rng, c_exp)
        c_out = c_meas.copy()

    return c_meas, c_out

def simulate_pla_single_step(n_cm3, vx_kms, vy_kms, vz_kms, t_k, pla_cfg, grid=None, rng=None):
    """Simulates a single 3D (E, Theta, Phi) instrument scan and returns counts + derived moments."""
    if grid is None:
        grid = build_pla_grid(pla_cfg)
    if rng is None:
        rng = np.random.default_rng(int(pla_cfg.get("pla_seed", 1234)))

    n_m3 = float(n_cm3) * 1e6
    vx_ms = float(vx_kms) * 1e3
    vy_ms = float(vy_kms) * 1e3
    vz_ms = float(vz_kms) * 1e3
    t_k = max(float(t_k), 100.0)

    du2 = (
        (grid["ux_flat"] - vx_ms) ** 2
        + (grid["uy_flat"] - vy_ms) ** 2
        + (grid["uz_flat"] - vz_ms) ** 2
    )
    vth2 = 2.0 * K_B * t_k / M_P
    pref = n_m3 * (M_P / (2.0 * np.pi * K_B * t_k)) ** 1.5
    vdf_in = pref * np.exp(-du2 / vth2)

    c_exp = (vdf_in * grid["factor_flat"])[None, :]
    c_meas_2d, c_out_2d = _apply_detector_and_invert(c_exp, pla_cfg, grid["dtau_s"], rng)
    c_meas = c_meas_2d[0]
    c_out = c_out_2d[0]

    # Inverse formula: VDF_out = C_out * m_p^2 / (2 * E^2 * G_E * Dtau)
    vdf_out = c_out / grid["factor_flat"]
    w_f = vdf_out * grid["d3u_flat"]
    n_out_m3 = float(np.sum(w_f))

    if n_out_m3 > 0.0:
        vx_out_ms = float(np.dot(w_f, grid["ux_flat"]) / n_out_m3)
        vy_out_ms = float(np.dot(w_f, grid["uy_flat"]) / n_out_m3)
        vz_out_ms = float(np.dot(w_f, grid["uz_flat"]) / n_out_m3)
        v_out_ms = float(np.sqrt(vx_out_ms ** 2 + vy_out_ms ** 2 + vz_out_ms ** 2))
        dw2 = (
            (grid["ux_flat"] - vx_out_ms) ** 2
            + (grid["uy_flat"] - vy_out_ms) ** 2
            + (grid["uz_flat"] - vz_out_ms) ** 2
        )
        t_out_k = float((M_P / (3.0 * K_B * n_out_m3)) * np.dot(w_f, dw2))
    else:
        vx_out_ms = vy_out_ms = vz_out_ms = v_out_ms = t_out_k = np.nan

    shape_3d = (grid["n_e"], grid["n_theta"], grid["n_phi"])
    return {
        "c_exp_3d": c_exp[0].reshape(shape_3d),
        "c_meas_3d": c_meas.reshape(shape_3d),
        "c_out_3d": c_out.reshape(shape_3d),
        "n_out_cm3": n_out_m3 * 1e-6,
        "vx_out_kms": vx_out_ms * 1e-3,
        "vy_out_kms": vy_out_ms * 1e-3,
        "vz_out_kms": vz_out_ms * 1e-3,
        "v_out_kms": v_out_ms * 1e-3,
        "t_out_k": t_out_k,
        "n_active_pixels": int(np.sum(c_out > 1.0)),
    }

def run_pla_timeseries(n_cm3, vx_kms, vy_kms, vz_kms, t_k, pla_cfg, batch_size=256):
    """Passes full synthetic plasma time series through the PLA forward/inverse pipeline."""
    grid = build_pla_grid(pla_cfg)
    rng = np.random.default_rng(int(pla_cfg.get("pla_seed", 1234)))

    n_pts = len(n_cm3)
    n_out_cm3 = np.full(n_pts, np.nan, dtype=float)
    vx_out_kms = np.full(n_pts, np.nan, dtype=float)
    vy_out_kms = np.full(n_pts, np.nan, dtype=float)
    vz_out_kms = np.full(n_pts, np.nan, dtype=float)
    v_out_kms = np.full(n_pts, np.nan, dtype=float)
    t_out_k = np.full(n_pts, np.nan, dtype=float)
    n_active_pixels = np.zeros(n_pts, dtype=int)
    max_counts_ts = np.zeros(n_pts, dtype=float)

    ux = grid["ux_flat"]
    uy = grid["uy_flat"]
    uz = grid["uz_flat"]
    d3u = grid["d3u_flat"]
    fac = grid["factor_flat"]
    dtau_s = grid["dtau_s"]

    for start in range(0, n_pts, batch_size):
        end = min(start + batch_size, n_pts)
        n_b = np.asarray(n_cm3[start:end], dtype=float)[:, None] * 1e6
        vx_b = np.asarray(vx_kms[start:end], dtype=float)[:, None] * 1e3
        vy_b = np.asarray(vy_kms[start:end], dtype=float)[:, None] * 1e3
        vz_b = np.asarray(vz_kms[start:end], dtype=float)[:, None] * 1e3
        t_b = np.maximum(np.asarray(t_k[start:end], dtype=float)[:, None], 100.0)

        du2 = (ux[None, :] - vx_b) ** 2 + (uy[None, :] - vy_b) ** 2 + (uz[None, :] - vz_b) ** 2
        vth2 = 2.0 * K_B * t_b / M_P
        pref = n_b * (M_P / (2.0 * np.pi * K_B * t_b)) ** 1.5
        vdf_in = pref * np.exp(-du2 / vth2)

        c_exp = vdf_in * fac[None, :]
        c_meas, c_out = _apply_detector_and_invert(c_exp, pla_cfg, dtau_s, rng)

        max_counts_ts[start:end] = np.max(c_meas, axis=1)
        n_active_pixels[start:end] = np.sum(c_out > 1.0, axis=1)

        # Inverse transform C_out -> VDF_out and numerical integration of moments (Eqs. 8-13)
        w_f = (c_out / fac[None, :]) * d3u[None, :]
        n_m3 = np.sum(w_f, axis=1)
        valid = n_m3 > 0.0
        safe_n = np.where(valid, n_m3, 1.0)

        vx_m = np.where(valid, (w_f @ ux) / safe_n, np.nan)
        vy_m = np.where(valid, (w_f @ uy) / safe_n, np.nan)
        vz_m = np.where(valid, (w_f @ uz) / safe_n, np.nan)
        v_m = np.sqrt(vx_m ** 2 + vy_m ** 2 + vz_m ** 2)

        vx_s = np.where(valid, vx_m, 0.0)[:, None]
        vy_s = np.where(valid, vy_m, 0.0)[:, None]
        vz_s = np.where(valid, vz_m, 0.0)[:, None]
        dw2 = (ux[None, :] - vx_s) ** 2 + (uy[None, :] - vy_s) ** 2 + (uz[None, :] - vz_s) ** 2
        t_m = np.where(valid, (M_P / (3.0 * K_B * safe_n)) * np.sum(w_f * dw2, axis=1), np.nan)

        n_out_cm3[start:end] = n_m3 * 1e-6
        vx_out_kms[start:end] = vx_m * 1e-3
        vy_out_kms[start:end] = vy_m * 1e-3
        vz_out_kms[start:end] = vz_m * 1e-3
        v_out_kms[start:end] = v_m * 1e-3
        t_out_k[start:end] = t_m

    return {
        "grid": grid,
        "n_meas": n_out_cm3,
        "vx_meas": vx_out_kms,
        "vy_meas": vy_out_kms,
        "vz_meas": vz_out_kms,
        "v_meas": v_out_kms,
        "t_meas": t_out_k,
        "n_active_pixels": n_active_pixels,
        "max_counts": max_counts_ts,
    }

# ===========================================
# == 4. MAGNETOMETER (MAG) TRANSFER ENGINE ==
# ===========================================

MAG_PRESETS = {
    "Vigil / Solar Orbiter heritage (FGM)": {
        "noise_floor_1hz_pt": 10.0,
        "noise_corner_hz": 0.05,
        "noise_alpha": 1.0,
        "adc_res_pt": 8.0,
        "full_scale_nt": 200.0,
        "d_obs_m": 7.0,
        "d_ibs_m": 3.5,
    },
    "Low-SWaP SmallSat / AMR (trade-off)": {
        "noise_floor_1hz_pt": 500.0,
        "noise_corner_hz": 0.08,
        "noise_alpha": 1.2,
        "adc_res_pt": 50.0,
        "full_scale_nt": 256.0,
        "d_obs_m": 1.8,
        "d_ibs_m": 0.9,
    },
}

def default_mag_config():
    """Default dual-sensor fluxgate magnetometer parameters (Vigil / Solar Orbiter heritage)."""
    return {
        "dual_sensor": True,
        "d_obs_m": 7.0,
        "d_ibs_m": 3.5,
        "d_ref_m": 1.0,
        # Front-end low-pass anti-aliasing filter
        "enable_lpf": False,
        "lpf_frac_nyq": 0.70,
        # Intrinsic fluxgate noise S_eta(f) = a0^2 * (1 + (fc / f)^alpha)
        "noise_floor_1hz_pt": 10.0,
        "noise_corner_hz": 0.05,
        "noise_alpha": 1.0,
        # ADC range and quantization
        "full_scale_nt": 200.0,
        "adc_res_pt": 8.0,
        # 12-parameter calibration errors (OBS reference; IBS receives distinct seeded variations)
        "gain_err_pct": 0.50,
        "misalign_deg": 0.50,
        "nonorth_deg": 0.20,
        "offset_x_nt": 0.80,
        "offset_y_nt": -0.50,
        "offset_z_nt": 0.40,
        "drift_sin_nt": 0.20,
        "drift_rw_nt": 0.10,
        "apply_ground_cal": True,
        "cal_residual_frac": 0.25,
        # Spacecraft disturbances specified at d_ref_m = 1.0 m
        "sc_dc_nt": 80.0,
        "sc_step_nt": 120.0,
        "sc_ac_nt": 60.0,
        "sc_ac_freq_frac_nyq": 0.25,
        "sc_quad_frac": 0.08,
        # Cleaning / in-flight calibration
        "grad_method": "dipole_ness",
        "enable_ds_offset": True,
        "ds_window_min": 60.0,
        "ds_alfven_thr": 0.35,
        "ds_mask_transients": True,
        "mag_seed": 2026,
    }

def _build_sensor_matrix(gain_pct_vec, euler_deg_vec, nonorth_deg_vec):
    """Builds the 3x3 linear fluxgate matrix M = G * S_nonorth * R_misalign."""
    g_diag = 1.0 + np.asarray(gain_pct_vec, dtype=float) / 100.0
    G = np.diag(g_diag)

    rx, ry, rz = np.radians(euler_deg_vec)
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    R = Rz @ Ry @ Rx

    uxy, uxz, uyz = np.radians(nonorth_deg_vec)
    s_xy, c_xy = np.sin(uxy), np.cos(uxy)
    s_xz, c_xz = np.sin(uxz), np.cos(uxz)
    s_yz = np.sin(uyz)
    z3_sq = max(1.0 - s_xz ** 2 - (s_yz * c_xz) ** 2, 1e-6)
    S = np.array([
        [1.0, 0.0, 0.0],
        [s_xy, c_xy, 0.0],
        [s_xz, s_yz * c_xz, np.sqrt(z3_sq)],
    ])
    return G @ S @ R

def _fgm_noise_psd_target(freqs, noise_floor_1hz_pt, noise_corner_hz, noise_alpha):
    """One-sided fluxgate noise PSD S_eta(f) [nT^2 Hz^-1]."""
    f = np.asarray(freqs, dtype=float)
    a0_nt = float(noise_floor_1hz_pt) * 1e-3  # pT -> nT
    s0 = a0_nt ** 2
    out = np.zeros_like(f, dtype=float)
    pos = f > 0.0
    fc = max(float(noise_corner_hz), 0.0)
    alpha = max(float(noise_alpha), 0.0)
    if fc > 0.0 and alpha > 0.0:
        out[pos] = s0 * (1.0 + (fc / f[pos]) ** alpha)
    else:
        out[pos] = s0
    return out

def _generate_fgm_noise(n_pts, dt, noise_floor_1hz_pt, noise_corner_hz, noise_alpha, rng):
    """Generates 3-axis fluxgate noise matching target one-sided PSD S_eta(f) [nT^2 Hz^-1]."""
    if noise_floor_1hz_pt <= 0.0:
        return np.zeros((n_pts, 3), dtype=float)

    n_buf = 1 << (max(2 * n_pts, 256) - 1).bit_length()
    rfreqs = np.fft.rfftfreq(n_buf, d=dt)
    psd_target = _fgm_noise_psd_target(rfreqs, noise_floor_1hz_pt, noise_corner_hz, noise_alpha)
    psd_target[0] = 0.0

    # For real white noise w ~ N(0,1), E[|rfft(w)|^2] = n_buf.
    # Scaling by sqrt(S_eta(f) / (2 * dt)) yields one-sided PSD E(f) = (2*dt/n_buf)*|X|^2 = S_eta(f).
    scale = np.sqrt(psd_target / (2.0 * dt))
    start = (n_buf - n_pts) // 2
    end = start + n_pts

    noise = np.empty((n_pts, 3), dtype=float)
    for ax_i in range(3):
        w = rng.standard_normal(n_buf)
        spec = np.fft.rfft(w) * scale
        spec[0] = 0.0
        noise[:, ax_i] = np.fft.irfft(spec, n=n_buf)[start:end]
    return noise

def _apply_mag_lpf(b_vec, lpf_frac_nyq):
    """Applies a 4th-order zero-phase Butterworth low-pass filter to a (N, 3) vector series."""
    if len(b_vec) < 30:
        return b_vec.copy()
    wn = float(np.clip(lpf_frac_nyq, 0.05, 0.95))
    sos = signal.butter(4, wn, btype="low", output="sos")
    out = np.empty_like(b_vec, dtype=float)
    for k in range(3):
        out[:, k] = signal.sosfiltfilt(sos, b_vec[:, k])
    return out

def _build_sc_disturbance_at_ref(time_sec, dt, mag_cfg):
    """Builds spacecraft dipole and quadrupole disturbance waveforms at d_ref_m [nT]."""
    n_pts = len(time_sec)
    t_win = max(float(time_sec[-1] - time_sec[0] + dt), dt)
    f_nyq = 0.5 / dt

    # Normalized distinct polarization directions for DC, step pulses, AC tone, and quadrupole leakage
    def _unit(v):
        arr = np.asarray(v, dtype=float)
        return arr / np.linalg.norm(arr)

    u_dc = _unit([0.70, -0.55, 0.45])
    u_step = _unit([-0.40, 0.80, 0.45])
    u_ac = _unit([0.30, -0.50, 0.81])
    u_quad = _unit([0.60, 0.40, -0.70])

    # Static dipole component
    b_dc = float(mag_cfg["sc_dc_nt"]) * u_dc[None, :]

    # Periodic switching step pulses (e.g., heaters, solar-array actuators, thruster firings)
    t_norm = (time_sec - time_sec[0]) / t_win
    w_edge = max(0.002, dt / t_win)
    pulses = np.zeros(n_pts, dtype=float)
    for t0, t1, amp in [(0.16, 0.24, 1.0), (0.48, 0.58, -0.75), (0.76, 0.86, 0.90)]:
        pulses += amp * 0.5 * (np.tanh((t_norm - t0) / w_edge) - np.tanh((t_norm - t1) / w_edge))
    b_step = (float(mag_cfg["sc_step_nt"]) * pulses)[:, None] * u_step[None, :]

    # Monochromatic AC tone (e.g., reaction wheel or bus harmonic inside resolved band)
    f_ac = float(np.clip(mag_cfg["sc_ac_freq_frac_nyq"], 0.02, 0.90)) * f_nyq
    b_ac = (float(mag_cfg["sc_ac_nt"]) * np.sin(2.0 * np.pi * f_ac * time_sec))[:, None] * u_ac[None, :]

    b_dipole_ref = b_dc + b_step + b_ac

    # Non-dipole (quadrupole) term decaying as 1/d^4 instead of 1/d^3
    q_frac = max(float(mag_cfg["sc_quad_frac"]), 0.0)
    q_wave = 0.35 * float(mag_cfg["sc_dc_nt"]) + 0.65 * float(mag_cfg["sc_step_nt"]) * pulses + 0.50 * float(mag_cfg["sc_ac_nt"]) * np.sin(2.0 * np.pi * f_ac * time_sec)
    b_quad_ref = (q_frac * q_wave)[:, None] * u_quad[None, :]

    return b_dipole_ref, b_quad_ref, f_ac

def _build_offset_drift(time_sec, drift_sin_nt, drift_rw_nt, rng):
    """Generates slow orbital sinusoidal drift plus Brownian random-walk offset drift [nT]."""
    n_pts = len(time_sec)
    t_win = max(float(time_sec[-1] - time_sec[0]), 1.0)
    phase = rng.uniform(0.0, 2.0 * np.pi, size=3)
    signs = np.array([1.0, -0.8, 0.6])
    sin_drift = float(drift_sin_nt) * signs[None, :] * np.sin(2.0 * np.pi * (time_sec[:, None] / t_win) + phase[None, :])

    if drift_rw_nt > 0.0 and n_pts > 1:
        steps = rng.standard_normal((n_pts, 3))
        rw = np.cumsum(steps, axis=0)
        rw = rw - rw[0:1, :]
        # Scale so typical end-to-end RMS excursion matches drift_rw_nt
        rw = rw * (float(drift_rw_nt) / np.sqrt(float(n_pts)))
    else:
        rw = np.zeros((n_pts, 3), dtype=float)
    return sin_drift + rw

def _quantize_and_clip(b_analog, full_scale_nt, adc_res_pt):
    """Applies symmetric range clipping and uniform ADC quantization."""
    fs = max(float(full_scale_nt), 1e-3)
    sat_mask = np.any(np.abs(b_analog) >= fs, axis=1)
    b_clip = np.clip(b_analog, -fs, fs)
    q_nt = float(adc_res_pt) * 1e-3
    if q_nt > 0.0:
        b_out = np.round(b_clip / q_nt) * q_nt
    else:
        b_out = b_clip
    return b_out, sat_mask

def _apply_gradiometry(b_obs, b_ibs, d_obs_m, d_ibs_m, method):
    """Applies dual-sensor gradiometer cleaning and returns cleaned field plus diagnostics."""
    d_ratio3 = (d_ibs_m / d_obs_m) ** 3
    alpha_dip = d_ratio3 / max(1.0 - d_ratio3, 1e-6)
    noise_amp_factor = float(np.sqrt((1.0 + alpha_dip) ** 2 + alpha_dip ** 2))

    info = {
        "method": method,
        "alpha_dipole": float(alpha_dip),
        "noise_amp_factor": noise_amp_factor,
        "picog_alphas": [np.nan, np.nan, np.nan],
        "picog_u1": [np.nan, np.nan, np.nan],
    }

    if method == "none":
        return b_obs.copy(), info

    dB = b_ibs - b_obs
    if method == "dipole_ness":
        # Classical dual-magnetometer method (Ness et al., 1971)
        b_clean = b_obs - alpha_dip * dB
        return b_clean, info

    # Maximum-variance / PiCoG-inspired AC cleaning (Constantinescu et al., 2020)
    if len(b_obs) < 8:
        return b_obs.copy(), info

    d_obs_hp = np.diff(b_obs, axis=0)
    d_diff_hp = np.diff(dB, axis=0)

    cov_dd = np.cov(d_diff_hp, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov_dd)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]  # columns are principal axes u_k

    dB_mean = np.mean(dB, axis=0, keepdims=True)
    dB_ac = dB - dB_mean
    b_clean = b_obs.copy()
    max_alpha = min(10.0, max(2.5 * alpha_dip, 3.0))
    tot_var_obs = max(float(np.trace(np.cov(d_obs_hp, rowvar=False))), 1e-12)

    alphas = []
    for k in range(3):
        uk = eigvecs[:, k]
        vk = float(eigvals[k])
        if vk > max(1e-8, 1e-4 * tot_var_obs):
            proj_o = d_obs_hp @ uk
            proj_d = d_diff_hp @ uk
            ck = float(np.cov(proj_o, proj_d)[0, 1])
            ak = float(np.clip(ck / vk, 0.0, max_alpha))
        else:
            ak = 0.0
        alphas.append(ak)
        if ak > 0.0:
            b_clean = b_clean - ak * ((dB_ac @ uk)[:, None] * uk[None, :])

    info["picog_alphas"] = alphas
    info["picog_u1"] = eigvecs[:, 0].tolist()
    return b_clean, info

def estimate_offset_davis_smith(b_vec, dt, window_min=60.0, alfven_thr=0.35, mask=None):
    """Estimates a constant 3-axis zero-offset via modulus-variance minimization
    (Hedgecock, 1975; Leinweber et al., 2008), avoiding the Davis-Smith |B|^2 compressibility bias."""
    n_pts = len(b_vec)
    block_len = max(10, int(round((float(window_min) * 60.0) / dt)))
    n_blocks = n_pts // block_len

    alf_blocks = []
    cov_tot = np.zeros((3, 3), dtype=float)
    n_total = 0

    for bi in range(n_blocks):
        s0 = bi * block_len
        s1 = s0 + block_len
        seg = b_vec[s0:s1]
        valid = np.all(np.isfinite(seg), axis=1)
        if mask is not None:
            valid &= mask[s0:s1]
        if np.sum(valid) < max(8, int(0.8 * block_len)):
            continue
        n_total += 1
        m = seg[valid]
        var_vec = float(np.sum(np.var(m, axis=0)))
        std_vec = np.sqrt(max(var_vec, 0.0))
        std_mag = float(np.std(np.linalg.norm(m, axis=1)))

        # Alfvénic filter: sufficient vector fluctuation with low |B| compressibility
        if std_vec < 0.20:
            continue
        if (std_mag / std_vec) > float(alfven_thr):
            continue

        dm = m - np.mean(m, axis=0)
        cov_tot += (dm.T @ dm) / len(m)
        alf_blocks.append(m)

    n_used = len(alf_blocks)
    if n_used < 2:
        return np.zeros(3, dtype=float), {
            "status": "insufficient_alfvenic_windows",
            "n_used": n_used,
            "n_total": n_total,
            "cond": np.inf,
        }

    try:
        cond = float(np.linalg.cond(cov_tot))
    except np.linalg.LinAlgError:
        cond = np.inf

    if (not np.isfinite(cond)) or cond > 1e8:
        return np.zeros(3, dtype=float), {
            "status": "ill_conditioned",
            "n_used": n_used,
            "n_total": n_total,
            "cond": cond,
        }

    # Minimize sum_i Var(|M_i - O|) with analytical gradient (unbiased under mild C_B > 0)
    def _loss_and_grad(o):
        loss = 0.0
        grad = np.zeros(3, dtype=float)
        for m in alf_blocks:
            diff = m - o[None, :]
            r = np.sqrt(np.sum(diff ** 2, axis=1) + 1e-12)
            r_mean = float(np.mean(r))
            dr = r - r_mean
            loss += float(np.mean(dr ** 2))
            u = diff / r[:, None]
            # d/do mean((r - r_mean)^2) = -2 * mean((r - r_mean) * u)
            grad += -2.0 * np.mean(dr[:, None] * u, axis=0)
        return loss / n_used, grad / n_used

    # Bound offset search within +/- half the typical field magnitude to prevent trivial collapse
    b_scale = max(float(np.median([np.mean(np.linalg.norm(m, axis=1)) for m in alf_blocks])), 2.0)
    bound = 0.65 * b_scale
    res = minimize(
        _loss_and_grad,
        np.zeros(3, dtype=float),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-bound, bound)] * 3,
    )
    offset_est = res.x if res.success and np.all(np.isfinite(res.x)) else np.zeros(3, dtype=float)

    return offset_est, {
        "status": "ok" if res.success else "optimizer_failed",
        "n_used": n_used,
        "n_total": n_total,
        "cond": cond,
    }

def run_mag_timeseries(bx, by, bz, dt, mag_cfg, stationary_mask=None):
    """Runs the Vigil/Solar Orbiter dual-sensor magnetometer forward and inverse pipeline."""
    rng = np.random.default_rng(int(mag_cfg.get("mag_seed", 2026)))
    b_true = np.column_stack([bx, by, bz]).astype(float)
    n_pts = len(b_true)
    time_sec = np.arange(n_pts, dtype=float) * float(dt)

    # Optional front-end anti-aliasing / cadence filter
    if mag_cfg["enable_lpf"]:
        b_band = _apply_mag_lpf(b_true, mag_cfg["lpf_frac_nyq"])
    else:
        b_band = b_true.copy()

    # Spacecraft disturbance waveforms at d_ref_m
    d_ref = max(float(mag_cfg["d_ref_m"]), 0.1)
    d_obs = max(float(mag_cfg["d_obs_m"]), 0.2)
    d_ibs = float(np.clip(mag_cfg["d_ibs_m"], 0.1, d_obs - 0.05))
    b_dip_ref, b_quad_ref, f_ac_hz = _build_sc_disturbance_at_ref(time_sec, dt, mag_cfg)

    sc_obs = b_dip_ref * ((d_ref / d_obs) ** 3) + b_quad_ref * ((d_ref / d_obs) ** 4)
    sc_ibs = b_dip_ref * ((d_ref / d_ibs) ** 3) + b_quad_ref * ((d_ref / d_ibs) ** 4)

    # True 12-parameter calibration matrices and offsets for OBS and IBS
    g_p = float(mag_cfg["gain_err_pct"])
    mis_d = float(mag_cfg["misalign_deg"])
    no_d = float(mag_cfg["nonorth_deg"])
    obs_gain_true = np.array([1.0, -0.7, 0.4]) * g_p
    obs_euler_true = np.array([0.8, -0.6, 1.0]) * mis_d
    obs_nonorth_true = np.array([0.9, -0.5, 0.7]) * no_d
    obs_off_true = np.array([mag_cfg["offset_x_nt"], mag_cfg["offset_y_nt"], mag_cfg["offset_z_nt"]], dtype=float)

    ibs_gain_true = np.array([-0.85, 0.90, -0.55]) * g_p
    ibs_euler_true = np.array([-0.7, 0.9, -0.6]) * mis_d
    ibs_nonorth_true = np.array([-0.6, 0.8, -0.5]) * no_d
    ibs_off_true = obs_off_true * np.array([1.25, 1.35, 1.15]) + np.array([0.15, -0.10, 0.10])

    M_obs_true = _build_sensor_matrix(obs_gain_true, obs_euler_true, obs_nonorth_true)
    M_ibs_true = _build_sensor_matrix(ibs_gain_true, ibs_euler_true, ibs_nonorth_true)

    # Slow thermal / temporal offset drifts (unknown to static ground calibration)
    obs_drift = _build_offset_drift(time_sec, mag_cfg["drift_sin_nt"], mag_cfg["drift_rw_nt"], rng)
    ibs_drift = _build_offset_drift(time_sec, 1.2 * mag_cfg["drift_sin_nt"], 1.2 * mag_cfg["drift_rw_nt"], rng)

    # Intrinsic fluxgate noise (independent for OBS and IBS)
    noise_obs = _generate_fgm_noise(
        n_pts, dt, mag_cfg["noise_floor_1hz_pt"], mag_cfg["noise_corner_hz"], mag_cfg["noise_alpha"], rng
    )
    noise_ibs = _generate_fgm_noise(
        n_pts, dt, mag_cfg["noise_floor_1hz_pt"], mag_cfg["noise_corner_hz"], mag_cfg["noise_alpha"], rng
    )

    # Forward sensor model
    b_obs_analog = (b_band + sc_obs) @ M_obs_true.T + obs_off_true[None, :] + obs_drift + noise_obs
    b_ibs_analog = (b_band + sc_ibs) @ M_ibs_true.T + ibs_off_true[None, :] + ibs_drift + noise_ibs

    b_obs_raw, sat_obs = _quantize_and_clip(b_obs_analog, mag_cfg["full_scale_nt"], mag_cfg["adc_res_pt"])
    b_ibs_raw, sat_ibs = _quantize_and_clip(b_ibs_analog, mag_cfg["full_scale_nt"], mag_cfg["adc_res_pt"])

    # Static ground calibration (inverse 12-parameter linear model with optional residual error)
    if mag_cfg["apply_ground_cal"]:
        r_res = float(np.clip(mag_cfg["cal_residual_frac"], 0.0, 1.0))
        M_obs_est = _build_sensor_matrix(
            obs_gain_true * (1.0 - r_res),
            obs_euler_true * (1.0 - r_res),
            obs_nonorth_true * (1.0 - r_res),
        )
        M_ibs_est = _build_sensor_matrix(
            ibs_gain_true * (1.0 - r_res),
            ibs_euler_true * (1.0 - r_res),
            ibs_nonorth_true * (1.0 - r_res),
        )
        obs_off_est = obs_off_true * (1.0 - r_res)
        ibs_off_est = ibs_off_true * (1.0 - r_res)
        inv_M_obs = np.linalg.inv(M_obs_est)
        inv_M_ibs = np.linalg.inv(M_ibs_est)
        b_obs_cal = (b_obs_raw - obs_off_est[None, :]) @ inv_M_obs.T
        b_ibs_cal = (b_ibs_raw - ibs_off_est[None, :]) @ inv_M_ibs.T
        res_static_obs_off = obs_off_true - obs_off_est
    else:
        b_obs_cal = b_obs_raw.copy()
        b_ibs_cal = b_ibs_raw.copy()
        res_static_obs_off = obs_off_true.copy()

    # Dual-sensor gradiometry cleaning
    if mag_cfg["dual_sensor"]:
        b_post_grad, grad_info = _apply_gradiometry(
            b_obs_cal, b_ibs_cal, d_obs, d_ibs, mag_cfg["grad_method"]
        )
    else:
        b_post_grad = b_obs_cal.copy()
        grad_info = {
            "method": "single_sensor",
            "alpha_dipole": np.nan,
            "noise_amp_factor": 1.0,
            "picog_alphas": [np.nan, np.nan, np.nan],
            "picog_u1": [np.nan, np.nan, np.nan],
        }

    # In-flight zero-offset calibration (Davis-Smith 1968 / Leinweber 2008)
    ds_mask = stationary_mask if (mag_cfg["ds_mask_transients"] and stationary_mask is not None) else None
    if mag_cfg["enable_ds_offset"]:
        ds_offset_est, ds_info = estimate_offset_davis_smith(
            b_post_grad,
            dt,
            window_min=mag_cfg["ds_window_min"],
            alfven_thr=mag_cfg["ds_alfven_thr"],
            mask=ds_mask,
        )
        b_meas = b_post_grad - ds_offset_est[None, :]
    else:
        ds_offset_est = np.zeros(3, dtype=float)
        ds_info = {"status": "disabled", "n_used": 0, "n_total": 0, "cond": np.nan}
        b_meas = b_post_grad.copy()

    b_true_mag = np.linalg.norm(b_true, axis=1)
    b_obs_cal_mag = np.linalg.norm(b_obs_cal, axis=1)
    b_ibs_cal_mag = np.linalg.norm(b_ibs_cal, axis=1)
    b_post_grad_mag = np.linalg.norm(b_post_grad, axis=1)
    b_meas_mag = np.linalg.norm(b_meas, axis=1)

    return {
        "b_true": b_true,
        "b_true_mag": b_true_mag,
        "b_obs_raw": b_obs_raw,
        "b_obs_cal": b_obs_cal,
        "b_obs_cal_mag": b_obs_cal_mag,
        "b_ibs_cal": b_ibs_cal,
        "b_ibs_cal_mag": b_ibs_cal_mag,
        "b_post_grad": b_post_grad,
        "b_post_grad_mag": b_post_grad_mag,
        "b_meas": b_meas,
        "b_meas_mag": b_meas_mag,
        "sc_obs": sc_obs,
        "sc_ibs": sc_ibs,
        "noise_obs": noise_obs,
        "obs_drift": obs_drift,
        "sat_obs_count": int(np.sum(sat_obs)),
        "sat_ibs_count": int(np.sum(sat_ibs)),
        "f_ac_hz": float(f_ac_hz),
        "d_obs_m": d_obs,
        "d_ibs_m": d_ibs,
        "res_static_obs_off": res_static_obs_off,
        "ds_offset_est": ds_offset_est,
        "ds_info": ds_info,
        "grad_info": grad_info,
    }


# ================================================================
# == 4B. ENERGETIC PARTICLES (GCR / SEP) & RML-RAD ENGINE       ==
# ================================================================

def _trapz(y, x, axis=-1):
    """NumPy 1.x / 2.x compatible trapezoidal integration."""
    if hasattr(np, "trapezoid"):
        return np.trapezoid(y, x, axis=axis)
    return np.trapz(y, x, axis=axis)


def gcr_proton_lis(e_mev):
    """Proton Local Interstellar Spectrum (Vos & Potgieter, 2015) [cm^-2 s^-1 sr^-1 MeV^-1]."""
    t_gev = np.maximum(np.asarray(e_mev, dtype=float) * 1e-3, 1e-6)
    er_gev = E_REST_P_MEV * 1e-3
    gamma = 1.0 + t_gev / er_gev
    beta2 = np.maximum(1.0 - 1.0 / (gamma ** 2), 1e-12)
    j_m2_gev = 2.7e3 * (t_gev ** 1.12 / beta2) * ((t_gev + 0.67) / 1.67) ** (-3.93)
    return j_m2_gev * 1e-7


def gcr_proton_force_field(e_mev, phi_mv=600.0):
    """Force-field modulated GCR proton flux (Gleeson & Axford, 1968) [cm^-2 s^-1 sr^-1 MeV^-1]."""
    e = np.maximum(np.asarray(e_mev, dtype=float), 1e-3)
    phi = max(float(phi_mv), 0.0)
    e_lis = e + phi
    j_lis = gcr_proton_lis(e_lis)
    factor = (e * (e + 2.0 * E_REST_P_MEV)) / (e_lis * (e_lis + 2.0 * E_REST_P_MEV))
    return j_lis * factor


def parker_spiral_length_au(r_au, v_sw_kms, omega_sun=OMEGA_SUN_SYN):
    """Exact arc length [au] along an equatorial Parker spiral from the Sun to radius r_au."""
    a = (float(omega_sun) * AU_TO_KM) / max(float(v_sw_kms), 100.0)
    r = max(float(r_au), 0.01)
    ar = a * r
    return 0.5 * (r * np.sqrt(1.0 + ar ** 2) + np.arcsinh(ar) / max(a, 1e-12))


def _build_pad_fov_lut(fov_half_deg=60.0, n_ct=81, n_k=81, k_max=4.5):
    """Precomputes 2D lookup tables for exact FoV-cone-averaged unidirectional and bidirectional PADs."""
    c0 = np.cos(np.radians(fov_half_deg))
    gl_x, gl_w = np.polynomial.legendre.leggauss(12)
    cos_psi = 0.5 * (1.0 - c0) * gl_x + 0.5 * (1.0 + c0)
    sin_psi = np.sqrt(np.maximum(1.0 - cos_psi ** 2, 0.0))
    w_psi = 0.5 * gl_w

    ct_grid = np.linspace(-1.0, 1.0, n_ct)
    k_grid = np.linspace(0.0, k_max, n_k)
    ct, kap = np.meshgrid(ct_grid, k_grid, indexing="ij")
    st = np.sqrt(np.maximum(1.0 - ct ** 2, 0.0))

    a = kap[..., None] * ct[..., None] * cos_psi
    b = kap[..., None] * st[..., None] * sin_psi
    i0e_b = sp.i0e(b)

    small = kap < 1e-4
    safe_k = np.where(small, 1.0, kap)
    norm_fac = (2.0 * safe_k) / np.maximum(1.0 - np.exp(-2.0 * safe_k), 1e-12)

    uni = norm_fac * np.sum(np.exp(a + b - safe_k[..., None]) * i0e_b * w_psi, axis=-1)
    bi = norm_fac * np.sum(
        0.5 * (np.exp(a + b - safe_k[..., None]) + np.exp(-a + b - safe_k[..., None])) * i0e_b * w_psi,
        axis=-1,
    )
    return {
        "n_ct": n_ct,
        "n_k": n_k,
        "k_max": k_max,
        "uni": np.where(small, 1.0, uni),
        "bi": np.where(small, 1.0, bi),
    }


_PAD_FOV_LUT_60 = _build_pad_fov_lut(fov_half_deg=60.0)


def eval_pad_fov_factor(cos_theta_b, kappa, bidirectional=False):
    """Fast 2D bilinear evaluation of exact 60-deg FoV-averaged PAD modulation factor."""
    lut_tbl = _PAD_FOV_LUT_60["bi"] if bidirectional else _PAD_FOV_LUT_60["uni"]
    n_ct = _PAD_FOV_LUT_60["n_ct"]
    n_k = _PAD_FOV_LUT_60["n_k"]
    k_max = _PAD_FOV_LUT_60["k_max"]

    ct_b, k_b = np.broadcast_arrays(np.asarray(cos_theta_b, dtype=float), np.asarray(kappa, dtype=float))
    ct_c = np.clip(ct_b, -1.0, 1.0)
    k_c = np.clip(k_b, 0.0, k_max)

    fi = (ct_c + 1.0) * 0.5 * (n_ct - 1)
    fj = (k_c / k_max) * (n_k - 1)
    i0 = np.clip(np.floor(fi).astype(int), 0, n_ct - 2)
    j0 = np.clip(np.floor(fj).astype(int), 0, n_k - 2)
    di = fi - i0
    dj = fj - j0

    return (
        (1.0 - di) * (1.0 - dj) * lut_tbl[i0, j0]
        + di * (1.0 - dj) * lut_tbl[i0 + 1, j0]
        + (1.0 - di) * dj * lut_tbl[i0, j0 + 1]
        + di * dj * lut_tbl[i0 + 1, j0 + 1]
    )


def band_spectrum_norm10(e_mev, gamma1=1.5, gamma2=3.8, e0_mev=35.0):
    """Double power-law Band function (Band et al., 1993; Mewaldt et al., 2012), normalized to 1 at 10 MeV.
    Supports both scalar and time-varying (Nt, 1) arrays for gamma1 and e0_mev."""
    e = np.maximum(np.asarray(e_mev, dtype=float), 1e-3)
    g1 = np.asarray(gamma1, dtype=float)
    g2 = np.maximum(np.asarray(gamma2, dtype=float), g1 + 0.15)
    e0 = np.maximum(np.asarray(e0_mev, dtype=float), 2.0)
    eb = (g2 - g1) * e0

    def _raw(x):
        low = (x / 10.0) ** (-g1) * np.exp(-x / e0)
        high = ((eb / 10.0) ** (g2 - g1)) * np.exp(g1 - g2) * ((x / 10.0) ** (-g2))
        return np.where(x <= eb, low, high)

    norm_val = np.maximum(_raw(10.0), 1e-30)
    return _raw(e) / norm_val


def _extract_ep_drivers(time_sec_batch, ep_meta, idx_batch=None):
    """Slices (fast path) or interpolates local MHD, PAD, ForbMod & dual-scale turbulent drivers."""
    keys = (
        "g_gcr_le", "g_gcr_he", "g_sep_le", "g_sep_he",
        "ep_var_mod", "dropout", "vb_turb", "b_comp_ratio", "cos_theta_b",
        "fd_sh_barrier", "fd_mc_barrier",
        "chi", "gamma_cir", "pi_hcs", "hps_gauss", "xi_sheath", "xi_mc",
    )
    if idx_batch is not None:
        return {k: ep_meta[k][idx_batch][:, None] for k in keys}
    t_full = ep_meta["time_sec"]
    t_q = np.asarray(time_sec_batch, dtype=float)
    return {k: np.interp(t_q, t_full, ep_meta[k])[:, None] for k in keys}


def evaluate_sep_gcr_flux_batch(time_sec_batch, e_grid_mev, ep_meta, cfg, idx_batch=None):
    """Evaluates continuous turbulent differential proton flux j_true(t, E) [cm^-2 s^-1 sr^-1 MeV^-1]
    including:
    - GCR Force-Field + rigidity-dependent scintillations + A>0/A<0 HCS polarity drifts
    - Asymmetric reverse-wave CIR/SIR protons + convective-diffusive recurrent FD
    - CME gradual SEP with hard-to-soft Band spectral evolution, Parker velocity dispersion,
      SEP Reservoir convergence, pitch-angle anisotropy (onset beaming + MC bidirectional)
      averaged over RML-RAD 60-deg FoV, exact DSA ESP shock spectrum, shock GCR precursor,
      ForbMod-inspired cumulative magnetic-barrier 2-step FD, convected flux-tube dropouts,
      and energy-dependent inter-spacecraft spatial correlation (LE plasma vs HE wide coherence)."""
    t_s = np.asarray(time_sec_batch, dtype=float)[:, None]  # (Nt, 1)
    e_mev = np.asarray(e_grid_mev, dtype=float)[None, :]    # (1, Ne)
    nt = t_s.shape[0]
    ne = e_mev.shape[1]

    ep_cfg = cfg["energetic"]
    flg = cfg["flags"]
    r_i = float(ep_meta["r_au"])
    drv = _extract_ep_drivers(time_sec_batch, ep_meta, idx_batch=idx_batch)

    # Rigidity P [GV] and relativistic speed beta = v/c
    rig_gv = np.sqrt(e_mev ** 2 + 2.0 * e_mev * E_REST_P_MEV) * 1e-3
    rig_scale = np.maximum(rig_gv, 0.35) ** (-0.80)          # 1.0 at 1 GV
    rig_scint = np.maximum(rig_gv, 0.35) ** (-0.55)          # GCR scintillation rigidity scaling
    gamma_rel = 1.0 + e_mev / E_REST_P_MEV
    beta_rel = np.sqrt(np.maximum(1.0 - 1.0 / (gamma_rel ** 2), 1e-10))
    v_p_kms = C_LIGHT_KMS * beta_rel

    # 1. Baseline GCR Force-Field spectrum + heliocentric radial gradient
    j_gcr_base = gcr_proton_force_field(e_mev[0], phi_mv=ep_cfg["gcr_phi_mv"])[None, :]
    rad_grad = 1.0 + (float(ep_cfg["gcr_radial_grad_pct_au"]) / 100.0) * (r_i - 1.0)
    j_gcr_base = j_gcr_base * max(rad_grad, 0.5)

    gcr_macro_mod = np.zeros((nt, ne), dtype=float)
    j_sep_macro = np.zeros((nt, ne), dtype=float)

    # 1b. Quiet-time ambient suprathermal tail (Dayeh et al. 2009)
    q_amp = max(float(ep_cfg.get("quiet_supra_3mev", 0.004)), 0.0)
    if q_amp > 0.0:
        spec_q = ((e_mev / 3.0) ** (-3.6)) * np.exp(-e_mev / 20.0)
        j_sep_macro += q_amp * ((1.0 / r_i) ** 0.8) * spec_q

    # 2. HCS / HPS crossing signatures with Solar Cycle Polarity A>0 / A<0 (Jokipii drift theory)
    if flg["include_hcs"].lower() == "y" and np.isfinite(ep_meta["t_hcs_sec"]):
        t_hcs = float(ep_meta["t_hcs_sec"])
        w_hps = max(float(ep_meta["w_hps_sec"]), 60.0)
        hps_env = drv["hps_gauss"]
        hcs_gcr_env = np.exp(-0.5 * ((t_s - t_hcs) / (2.5 * w_hps)) ** 2)
        sector_step = 0.5 * (1.0 - drv["pi_hcs"])

        # A > 0: GCR protons drift outward along HCS -> local minimum (-);
        # A < 0: GCR protons drift inward along HCS -> local maximum (+)
        pol_str = str(ep_cfg.get("solar_polarity", "A > 0"))
        pol_sign = 1.0 if (">" in pol_str or "+" in pol_str) else -1.0
        hcs_amp = float(ep_cfg["hcs_gcr_mod_pct"]) / 100.0
        gcr_macro_mod += (-pol_sign * hcs_amp * hcs_gcr_env - 0.25 * pol_sign * hcs_amp * sector_step) * rig_scale

        amp_hps = float(ep_cfg["hps_supra_amp"])
        if amp_hps > 0.0:
            spec_hps = ((e_mev / 3.0) ** (-3.8)) * np.exp(-e_mev / 15.0)
            j_sep_macro += amp_hps * hps_env * spec_hps

    # 3. CIR / SIR signatures (asymmetric reverse-wave protons + convective-diffusive recurrent FD)
    if flg["include_shock"].lower() == "y" and np.isfinite(ep_meta["t_si_sec"]):
        t_si = float(ep_meta["t_si_sec"])
        w_cir = max(float(ep_meta["w_cir_sec"]), 300.0)
        r_c = max(float(ep_meta.get("r_c_cir", 2.5)), 1.05)
        dt_si = t_s - t_si

        comp_norm = np.clip((drv["gamma_cir"] - 1.0) / max(r_c - 1.0, 0.2), 0.0, 2.0)
        fast_wake = drv["chi"] * np.exp(-np.maximum(dt_si, 0.0) / (65.0 * 3600.0))
        fd_cir_env = 0.45 * comp_norm + 0.55 * fast_wake
        gcr_macro_mod -= (float(ep_cfg["cir_fd_pct"]) / 100.0) * fd_cir_env * rig_scale

        amp_cir = float(ep_cfg["cir_sep_amp"])
        if amp_cir > 0.0:
            t_rev = t_si + 2.0 * w_cir
            dt_rev = t_s - t_rev
            fwd_part = 0.28 * np.where(
                dt_si < 0.0,
                np.exp(np.clip(dt_si / (1.5 * w_cir), -40.0, 0.0)),
                np.exp(np.clip(-dt_si / (0.8 * w_cir), -40.0, 0.0)),
            )
            rev_part = np.where(
                dt_rev < 0.0,
                np.exp(np.clip(dt_rev / (0.85 * w_cir), -40.0, 0.0)),
                np.exp(np.clip(-dt_rev / (4.5 * w_cir), -40.0, 0.0)),
            )
            si_dip = 1.0 - 0.18 * np.exp(-0.5 * (dt_si / (0.35 * w_cir)) ** 2)
            cir_prof = (fwd_part + rev_part) * si_dip
            spec_cir = ((e_mev / 3.0) ** (-3.4)) * np.exp(-e_mev / 22.0)
            j_sep_macro += amp_cir * ((1.0 / r_i) ** 0.5) * cir_prof * spec_cir

    # 4. CME signatures:
    #    (a) Gradual SEP (hard-to-soft Band + Parker dispersion + SEP Reservoir + PAD FoV)
    #    (b) ESP shock spike with exact non-relativistic DSA spectral index & physical E_max
    #    (c) GCR shock precursor + ForbMod-inspired cumulative magnetic-barrier 2-step FD
    pad_boresight = str(ep_cfg.get("pad_boresight", "parker_sunward"))
    use_pad = pad_boresight != "isotropic"

    if flg["flux_rope"].lower() == "y" and np.isfinite(ep_meta["t_rel_sec"]):
        t_rel = float(ep_meta["t_rel_sec"])
        l_spiral_au = float(ep_meta["l_spiral_au"])
        w_conn = float(ep_meta["w_conn"])
        dphi_eff_deg = float(ep_meta["dphi_eff_deg"])

        # (a) Gradual SEP event
        sep10_base = float(ep_cfg["cme_sep_amp_10mev"])
        if sep10_base > 0.0:
            tof_sec = (l_spiral_au * AU_TO_KM) / v_p_kms
            t_onset = t_rel + tof_sec
            tau = t_s - t_onset                                      # (Nt, Ne)
            dt_rel = np.maximum(t_s - t_rel, 0.0)                    # (Nt, 1) global clock since release

            def _reid_axford(tau_arr, tc_arr, td_arr, nu=1.25):
                tpk = 0.5 * td_arr * (-nu + np.sqrt(nu ** 2 + 4.0 * tc_arr / td_arr))
                p_mask = tau_arr > 1.0
                ts = np.where(p_mask, tau_arr, 1.0)
                l_ra = (
                    nu * np.log(tpk / ts)
                    - (tc_arr / ts - tc_arr / tpk)
                    - (ts / td_arr - tpk / td_arr)
                )
                return np.where(p_mask, np.exp(np.clip(l_ra, -80.0, 0.0)), 0.0), p_mask

            conn_delay_fac = 1.0 + 0.025 * dphi_eff_deg
            tau_c_prompt = (2.6 * 3600.0) * conn_delay_fac * ((0.15 / np.maximum(beta_rel, 0.04)) ** 0.55)
            tau_d_prompt = (14.0 * 3600.0) * ((10.0 / np.maximum(e_mev, 1.0)) ** 0.22)
            ra_prompt, pos = _reid_axford(tau, tau_c_prompt, tau_d_prompt)
            prof_prompt = (w_conn * ((1.0 / r_i) ** 1.7)) * ra_prompt

            # SEP Reservoir equilibration (Roelof et al. 1992; McKibben et al. 2001):
            # At late times behind the CME, all nodes converge to a spatially uniform adiabatic decay profile
            if bool(ep_cfg.get("enable_reservoir", True)):
                tau_res_eq = max(float(ep_cfg.get("cme_res_eq_h", 18.0)) * 3600.0, 3600.0)
                f_res = 1.0 - np.exp(-np.maximum(dt_rel - 8.0 * 3600.0, 0.0) / tau_res_eq)
                tof_1au = (1.15 * AU_TO_KM) / v_p_kms
                tau_global = t_s - (t_rel + tof_1au)
                tau_c_ref = (2.6 * 3600.0) * ((0.15 / np.maximum(beta_rel, 0.04)) ** 0.55)
                tau_d_res = np.full_like(e_mev, 22.0 * 3600.0)
                ra_res, _ = _reid_axford(tau_global, tau_c_ref, tau_d_res)
                prof_res = (0.72 * ((1.0 / r_i) ** 0.25)) * ra_res
                prof_sep = (1.0 - f_res) * prof_prompt + f_res * prof_res
            else:
                prof_sep = prof_prompt

            # Hard-to-soft spectral evolution: gamma1 softens and E0(t) decays toward uniform reservoir value
            tau_hts = 16.0 * 3600.0
            hts_prog = 1.0 - np.exp(-dt_rel / tau_hts)
            g1_0 = float(ep_cfg["cme_sep_gamma1"])
            g2_0 = float(ep_cfg["cme_sep_gamma2"])
            dg1_hts = max(float(ep_cfg.get("cme_hts_delta_g1", 0.45)), 0.0)
            g1_t = np.minimum(g1_0 + dg1_hts * hts_prog, max(g2_0 - 0.25, g1_0))

            e0_cfg = float(ep_cfg["cme_sep_e0_mev"])
            e0_node = e0_cfg * (0.65 + 0.35 * w_conn)
            e0_res = 0.45 * e0_cfg
            e0_t = e0_res + (e0_node - e0_res) * np.exp(-dt_rel / tau_hts)

            s_band = band_spectrum_norm10(e_mev, gamma1=g1_t, gamma2=g2_0, e0_mev=e0_t)
            j_sep_grad = sep10_base * prof_sep * s_band

            # Pitch-Angle Distribution (PAD) anisotropy coupled to B_i(t) & RML-RAD 60-deg FoV
            if use_pad:
                kap_on = max(float(ep_cfg.get("pad_kappa_onset", 2.5)), 0.0)
                tau_iso = max(float(ep_cfg.get("pad_iso_h", 8.0)) * 3600.0, 1800.0)
                kap_bi = max(float(ep_cfg.get("pad_kappa_mc_bi", 2.0)), 0.0)

                # Onset beaming strongest at prompt arrival on well-connected nodes, decaying to isotropy
                kap1_te = np.where(
                    pos,
                    np.clip(kap_on * w_conn * ((e_mev / 10.0) ** 0.15) * np.exp(-np.maximum(tau, 0.0) / tau_iso), 0.0, 4.5),
                    0.0,
                )
                w_uni = eval_pad_fov_factor(drv["cos_theta_b"], kap1_te, bidirectional=False)
                if ep_meta["hits_mc"] and kap_bi > 0.0:
                    w_bi = eval_pad_fov_factor(drv["cos_theta_b"], np.full_like(drv["cos_theta_b"], kap_bi), bidirectional=True)
                    w_pad = (1.0 - drv["xi_mc"]) * w_uni + drv["xi_mc"] * w_bi
                else:
                    w_pad = w_uni
                j_sep_grad = j_sep_grad * w_pad

            # Partial exclusion of low-energy SEPs inside the closed Magnetic Cloud flux rope
            if ep_meta["hits_mc"]:
                mc_excl = 1.0 - 0.45 * drv["xi_mc"] * ((10.0 / np.maximum(e_mev, 3.0)) ** 0.22)
                j_sep_grad = j_sep_grad * np.clip(mc_excl, 0.25, 1.0)

            j_sep_macro += j_sep_grad

        # (b) ESP peak at local CME shock (exact DSA index & physical E_max) + (c) Precursor & ForbMod 2-step FD
        if ep_meta["hits_shock"] and np.isfinite(ep_meta["t_sh_sec"]):
            t_sh = float(ep_meta["t_sh_sec"])
            t_sh_end = float(ep_meta["t_sh_end_sec"])
            cr_i = float(ep_meta["cr_shock_i"])
            w_sh_s = max(float(ep_meta["w_sh_sec"]), 120.0)

            amp_esp = float(ep_cfg["cme_esp_amp_3mev"]) * max(cr_i - 1.0, 0.05) * ((1.0 / r_i) ** 1.5)
            if amp_esp > 0.0:
                dt_sh = t_s - t_sh
                tau_up = (1.8 * 3600.0) * ((e_mev / 3.0) ** 0.35)
                tau_dn = max(0.5 * (t_sh_end - t_sh), 1800.0)
                esp_t = np.where(
                    dt_sh < 0.0,
                    np.exp(np.clip(dt_sh / tau_up, -50.0, 0.0)),
                    np.exp(np.clip(-dt_sh / tau_dn, -50.0, 0.0)),
                )
                if ep_meta["hits_mc"]:
                    esp_t = esp_t * (1.0 - 0.85 * drv["xi_mc"])
                gamma_dsa = float(ep_meta.get("gamma_dsa_esp", np.clip((cr_i + 2.0) / (2.0 * max(cr_i - 1.0, 0.15)), 1.0, 6.0)))
                emax_esp = float(ep_meta.get("emax_esp_mev", 20.0))
                spec_esp = ((e_mev / 3.0) ** (-gamma_dsa)) * np.exp(-e_mev / max(emax_esp, 4.0))
                j_sep_macro += amp_esp * esp_t * spec_esp

            # GCR Shock Precursor (pre-increase from upstream shock reflection)
            amp_pre = max(float(ep_cfg.get("cme_fd_precursor_pct", 2.0)) / 100.0, 0.0)
            if amp_pre > 0.0 and cr_i > 1.15:
                dt_sh = t_s - t_sh
                tau_pre = 4.5 * 3600.0
                pre_cut = 0.5 * (1.0 - np.tanh(dt_sh / max(450.0, 1.5 * w_sh_s)))
                pre_env = np.exp(np.clip(np.minimum(dt_sh, 0.0) / tau_pre, -40.0, 0.0)) * pre_cut
                sh_str = min((cr_i - 1.0) / 1.2, 1.5)
                gcr_macro_mod += (amp_pre * sh_str) * pre_env * rig_scale

            # ForbMod-inspired cumulative magnetic-barrier 2-step Forbush Decrease (driven by actual |B_i|, |V_i|)
            fd_step1 = (float(ep_cfg["cme_fd_sheath_pct"]) / 100.0) * drv["fd_sh_barrier"]
            fd_step2 = (float(ep_cfg["cme_fd_mc_pct"]) / 100.0) * drv["fd_mc_barrier"]
            gcr_macro_mod -= (fd_step1 + fd_step2) * rig_scale

    # 5. Apply energy-dependent Cholesky-correlated multifractal turbulence & local MHD coupling
    #    Low-E (3-25 MeV): plasma-convected (C_ij_LE, lag dr/V); High-E (>100 MeV): broad coherence (C_ij_HE, fast lag)
    w_he_sep = 0.5 * (1.0 + np.tanh(np.log10(np.maximum(e_mev, 1.0) / 60.0) / 0.35))
    w_he_gcr = 0.5 * (1.0 + np.tanh(np.log10(np.maximum(rig_gv, 0.05) / 0.80) / 0.35))

    g_gcr_blend = np.sqrt(1.0 - w_he_gcr) * drv["g_gcr_le"] + np.sqrt(w_he_gcr) * drv["g_gcr_he"]
    g_sep_blend = np.sqrt(1.0 - w_he_sep) * drv["g_sep_le"] + np.sqrt(w_he_sep) * drv["g_sep_he"]

    # (a) GCR scintillations: anti-correlated with local turbulent V*|B| + energy-dependent correlated g_gcr
    sig_gcr_0 = max(float(ep_cfg.get("gcr_scint_pct", 1.2)) / 100.0, 0.0)
    if sig_gcr_0 > 0.0:
        sig_gcr_e = sig_gcr_0 * rig_scint
        gcr_vmod = np.clip(0.5 + 0.5 * drv["ep_var_mod"], 0.5, 1.8)
        gcr_turb = sig_gcr_e * gcr_vmod * (-0.50 * drv["vb_turb"] + 0.8660254 * g_gcr_blend)
        gcr_turb_fac = np.exp(np.clip(gcr_turb - 0.5 * (sig_gcr_e * gcr_vmod) ** 2, -0.8, 0.8))
    else:
        gcr_turb_fac = 1.0

    gcr_macro_fac = np.clip(1.0 + gcr_macro_mod, 0.05, 1.50)
    j_gcr = j_gcr_base * gcr_macro_fac * gcr_turb_fac

    # (b) SEP / CIR / ESP / quiet-suprathermal multifractal turbulence + local |B| coupling + convected dropouts
    sig_sep_0 = max(float(ep_cfg.get("sep_turb_sigma", 0.28)), 0.0)
    if sig_sep_0 > 0.0:
        sig_sep_e = sig_sep_0 * ((10.0 / np.maximum(e_mev, 2.0)) ** 0.18) * np.clip(drv["ep_var_mod"], 0.25, 2.2)
        sep_turb_fac = np.exp(np.clip(sig_sep_e * g_sep_blend - 0.5 * (sig_sep_e ** 2), -3.5, 3.5))
        alpha_b = 0.20 * ((10.0 / np.maximum(e_mev, 2.0)) ** 0.25)
        b_mirror_fac = drv["b_comp_ratio"] ** alpha_b
    else:
        sep_turb_fac = 1.0
        b_mirror_fac = 1.0

    if bool(ep_cfg.get("enable_dropouts", True)):
        drop_w = 1.0 / (1.0 + (e_mev / 28.0) ** 2)
        drop_fac = 1.0 - drop_w * (1.0 - drv["dropout"])
    else:
        drop_fac = 1.0

    j_sep = j_sep_macro * sep_turb_fac * b_mirror_fac * drop_fac
    j_tot = np.maximum(j_gcr + j_sep, 1e-12)
    return j_tot, j_gcr

def compute_synthetic_ep_summary(time_sec, ep_meta, cfg, batch_size=512):
    """Computes ideal 11-channel RML-RAD proton fluxes, >10/>100 MeV pfu, and GCR modulation for one probe."""
    e_grid = np.geomspace(1.0, 20000.0, 200)
    n_pts = len(time_sec)
    n_ch = len(RML_PROTON_CHANNELS)

    flux_ch = np.zeros((n_ch, n_pts), dtype=float)
    pfu_10 = np.zeros(n_pts, dtype=float)
    pfu_100 = np.zeros(n_pts, dtype=float)

    m_10 = e_grid >= 10.0
    m_100 = e_grid >= 100.0
    m_500 = e_grid >= 500.0
    ch_masks = []
    ch_widths = []
    for _, e_lo, e_hi, _, is_int in RML_PROTON_CHANNELS:
        if is_int:
            ch_masks.append(m_500)
            ch_widths.append(1.0)
        else:
            mk = (e_grid >= e_lo) & (e_grid <= e_hi)
            ch_masks.append(mk)
            ch_widths.append(e_hi - e_lo)

    for s0 in range(0, n_pts, batch_size):
        s1 = min(s0 + batch_size, n_pts)
        idx_sl = slice(s0, s1)
        j_tot, _ = evaluate_sep_gcr_flux_batch(time_sec[s0:s1], e_grid, ep_meta, cfg, idx_batch=idx_sl)
        pfu_10[s0:s1] = _trapz(j_tot[:, m_10], e_grid[m_10], axis=1)
        pfu_100[s0:s1] = _trapz(j_tot[:, m_100], e_grid[m_100], axis=1)
        for k, (_, _, _, _, is_int) in enumerate(RML_PROTON_CHANNELS):
            mk = ch_masks[k]
            integ = _trapz(j_tot[:, mk], e_grid[mk], axis=1)
            flux_ch[k, s0:s1] = integ if is_int else (integ / ch_widths[k])

    return flux_ch, pfu_10, pfu_100

def noaa_s_scale(pfu_10_peak):
    """Returns NOAA Solar Radiation Storm scale label from peak >10 MeV proton flux [pfu]."""
    if not np.isfinite(pfu_10_peak) or pfu_10_peak < 10.0:
        return "None (<S1)"
    if pfu_10_peak < 100.0:
        return "S1 (Minor)"
    if pfu_10_peak < 1000.0:
        return "S2 (Moderate)"
    if pfu_10_peak < 10000.0:
        return "S3 (Strong)"
    if pfu_10_peak < 100000.0:
        return "S4 (Severe)"
    return "S5 (Extreme)"


RML_RAD_PRESETS = {
    "RML-RAD Nominal (REMRED datasheet: <10% DT @ 50 kcps)": {
        "g_le_cm2_sr": 0.12,
        "g_he_cm2_sr": 3.50,
        "e_res_pct": 8.0,
        "leak_pct": 0.20,
        "dead_time_us": 2.0,
        "bg_cps": 0.02,
    },
    "Storm / Small Aperture (high-flux anti-saturation)": {
        "g_le_cm2_sr": 0.03,
        "g_he_cm2_sr": 1.50,
        "e_res_pct": 8.0,
        "leak_pct": 0.15,
        "dead_time_us": 1.5,
        "bg_cps": 0.01,
    },
    "High-Sensitivity GCR / Large Aperture": {
        "g_le_cm2_sr": 0.25,
        "g_he_cm2_sr": 6.00,
        "e_res_pct": 8.0,
        "leak_pct": 0.30,
        "dead_time_us": 2.0,
        "bg_cps": 0.03,
    },
}


def default_rad_config():
    """Default RML-RAD silicon telescope transfer-function parameters (REMRED datasheet)."""
    return {
        "g_le_cm2_sr": 0.12,
        "g_he_cm2_sr": 3.50,
        "e_res_pct": 8.0,
        "leak_pct": 0.20,
        "enable_deadtime": True,
        "dead_time_us": 2.0,       # 2 us -> 9.1% dead-time loss at 50,000 cps (<10% spec)
        "noise_order": "poisson_then_deadtime",
        "bg_cps": 0.02,
        "cadence_mult": 1,         # integration cadence = cadence_mult * sim dt (10-600 s spec)
        "rad_seed": 2027,
    }


def build_rml_rad_response(rad_cfg):
    """Builds continuous RML-RAD channel response functions G_k(E) [cm^2 sr] and Bow-Tie calibration."""
    e_grid = np.geomspace(1.0, 20000.0, 320)  # 1 MeV -> 20 GeV
    n_ch = len(RML_PROTON_CHANNELS)
    g_le = max(float(rad_cfg["g_le_cm2_sr"]), 1e-4)
    g_he = max(float(rad_cfg["g_he_cm2_sr"]), 1e-4)
    e_res_frac = max(float(rad_cfg["e_res_pct"]) / 100.0, 0.01)
    leak_frac = max(float(rad_cfg["leak_pct"]) / 100.0, 0.0)

    g_mat = np.zeros((n_ch, len(e_grid)), dtype=float)
    e_nom_mid = np.zeros(n_ch, dtype=float)

    for k, (_, e_lo, e_hi, _, is_int) in enumerate(RML_PROTON_CHANNELS):
        e_mid = np.sqrt(e_lo * e_hi) if not is_int else e_lo
        e_nom_mid[k] = e_mid
        # Smooth telescope transition from thin front-Si low-E stack to thick high-E stack around ~30 MeV
        w_he = 0.5 * (1.0 + np.tanh((np.log10(e_mid) - np.log10(30.0)) / 0.25))
        g0 = g_le * (1.0 - w_he) + g_he * w_he

        sig_lo = max(e_res_frac * e_lo, 1e-3)
        step_lo = 0.5 * (1.0 + sp.erf((e_grid - e_lo) / (np.sqrt(2.0) * sig_lo)))
        if is_int:
            g_mat[k] = g0 * step_lo
        else:
            sig_hi = max(e_res_frac * e_hi, 1e-3)
            step_hi = 0.5 * (1.0 + sp.erf((e_grid - e_hi) / (np.sqrt(2.0) * sig_hi)))
            passband = np.maximum(step_lo - step_hi, 0.0)
            he_leak = leak_frac * step_hi * ((e_grid / e_hi) ** (-0.3))
            g_mat[k] = g0 * (passband + he_leak)

    # Bow-Tie calibration (Van Allen et al., 1974; Raukunen et al., 2020) over gamma in [1.5, 5.5]
    gammas = np.linspace(1.5, 5.5, 21)
    e_eff = np.zeros(n_ch, dtype=float)
    gde_eff = np.zeros(n_ch, dtype=float)
    dg_rel_pct = np.zeros(n_ch, dtype=float)
    bowtie_data = []

    for k, (_, e_lo, e_hi, _, is_int) in enumerate(RML_PROTON_CHANNELS):
        if is_int:
            e_eff[k] = e_lo
            gde_eff[k] = float(g_mat[k, -1])
            dg_rel_pct[k] = 0.0
            bowtie_data.append(None)
        else:
            e_search = np.geomspace(e_lo * 0.78, e_hi * 1.28, 75)
            curves = np.zeros((len(gammas), len(e_search)), dtype=float)
            for gi, gam in enumerate(gammas):
                spec_norm = (e_grid / e_lo) ** (-gam)
                integ = float(_trapz(g_mat[k] * spec_norm, e_grid))
                curves[gi] = integ / ((e_search / e_lo) ** (-gam))
            log_c = np.log(np.maximum(curves, 1e-30))
            best_j = int(np.argmin(np.std(log_c, axis=0)))
            e_eff[k] = float(e_search[best_j])
            gde_eff[k] = float(np.exp(np.mean(log_c[:, best_j])))
            dg_rel_pct[k] = float(
                (np.percentile(curves[:, best_j], 95) - np.percentile(curves[:, best_j], 5))
                / (2.0 * max(gde_eff[k], 1e-30))
                * 100.0
            )
            bowtie_data.append({"e_search": e_search, "gammas": gammas, "curves": curves})

    # Precompute trapezoidal integration weights along e_grid for fast matrix folding R = J @ W_G.T
    de = np.diff(e_grid)
    trap_w = np.empty_like(e_grid)
    trap_w[0] = 0.5 * de[0]
    trap_w[-1] = 0.5 * de[-1]
    trap_w[1:-1] = 0.5 * (de[:-1] + de[1:])
    fold_weights = g_mat * trap_w[None, :]  # shape (n_ch, n_e)

    return {
        "e_grid": e_grid,
        "g_mat": g_mat,
        "fold_weights": fold_weights,
        "e_nom_mid": e_nom_mid,
        "e_eff": e_eff,
        "gde_eff": gde_eff,
        "dg_rel_pct": dg_rel_pct,
        "bowtie_data": bowtie_data,
    }


def _rad_detector_and_invert(c_exp_mat, dt_acc_s, rad_cfg, rng):
    """Applies Poisson counting + shared telescope dead time and recovers dead-time-corrected counts."""
    enable_dt = bool(rad_cfg["enable_deadtime"])
    td_s = max(float(rad_cfg["dead_time_us"]) * 1e-6, 0.0)
    alpha = td_s / max(float(dt_acc_s), 1e-9)
    order = rad_cfg.get("noise_order", "poisson_then_deadtime")

    if enable_dt and alpha > 0.0:
        if order == "deadtime_then_poisson":
            c_tot_exp = np.sum(c_exp_mat, axis=1, keepdims=True)
            live_frac = 1.0 / (1.0 + alpha * c_tot_exp)
            c_sat = c_exp_mat * live_frac
            c_meas = _sample_poisson(rng, c_sat)
        else:
            c_pois = _sample_poisson(rng, c_exp_mat)
            c_tot_pois = np.sum(c_pois, axis=1, keepdims=True)
            live_frac = 1.0 / (1.0 + alpha * c_tot_pois)
            c_meas = np.rint(c_pois * live_frac)

        c_tot_meas = np.sum(c_meas, axis=1, keepdims=True)
        # Non-paralyzable dead-time inversion: C_out = C_meas / max(1 - R_meas * t_d, 0.05)
        denom = np.maximum(1.0 - alpha * c_tot_meas, 0.05)
        c_out = c_meas / denom
        dt_frac = 1.0 - live_frac[:, 0]
    else:
        c_meas = _sample_poisson(rng, c_exp_mat)
        c_out = c_meas.copy()
        dt_frac = np.zeros(c_exp_mat.shape[0], dtype=float)

    return c_meas, c_out, dt_frac


def simulate_rml_rad_single_step(t_sec, ep_meta, cfg, rad_cfg, resp=None, dt_acc_s=60.0, rng=None):
    """Simulates a single spectral integration of RML-RAD and returns true curve + measured channel points."""
    if resp is None:
        resp = build_rml_rad_response(rad_cfg)
    if rng is None:
        rng = np.random.default_rng(int(rad_cfg.get("rad_seed", 2027)))

    e_grid = resp["e_grid"]
    j_tot_2d, j_gcr_2d = evaluate_sep_gcr_flux_batch(np.array([t_sec]), e_grid, ep_meta, cfg)
    j_true_curve = j_tot_2d[0]
    j_gcr_curve = j_gcr_2d[0]

    # Forward folding into expected counts per channel
    r_exp = j_tot_2d @ resp["fold_weights"].T + max(float(rad_cfg["bg_cps"]), 0.0)
    c_exp = r_exp * float(dt_acc_s)
    c_meas_2d, c_out_2d, dt_frac = _rad_detector_and_invert(c_exp, dt_acc_s, rad_cfg, rng)
    c_meas = c_meas_2d[0]
    c_out = c_out_2d[0]

    # Subtract nominal background rate and convert via Bow-Tie factors
    bg_cnt = max(float(rad_cfg["bg_cps"]), 0.0) * float(dt_acc_s)
    c_net = np.maximum(c_out - bg_cnt, 0.0)
    j_meas = c_net / (resp["gde_eff"] * float(dt_acc_s))
    # 1-sigma Poisson uncertainty propagated through dead-time factor
    dt_corr_fac = np.where(c_meas > 0.0, c_out / np.maximum(c_meas, 1.0), 1.0)
    j_sigma = (np.sqrt(np.maximum(c_meas, 1.0)) * dt_corr_fac) / (resp["gde_eff"] * float(dt_acc_s))

    # True values evaluated at Bow-Tie E_eff (and integral >500 MeV for P11)
    j_true_at_eff = np.interp(resp["e_eff"], e_grid, j_true_curve)
    m500 = e_grid >= 500.0
    j_true_at_eff[-1] = float(_trapz(j_true_curve[m500], e_grid[m500]))

    return {
        "e_grid": e_grid,
        "j_true_curve": j_true_curve,
        "j_gcr_curve": j_gcr_curve,
        "j_true_at_eff": j_true_at_eff,
        "j_meas": j_meas,
        "j_sigma": j_sigma,
        "c_meas": c_meas,
        "r_tot_cps": float(np.sum(c_meas) / float(dt_acc_s)),
        "dt_frac": float(dt_frac[0]),
    }


def run_rml_rad_timeseries(time_sec, ep_meta, cfg, rad_cfg, batch_size=256):
    """Passes full synthetic energetic-proton environment through RML-RAD forward/inverse model,
    accumulating exact counts over native time steps when cadence_mult > 1."""
    resp = build_rml_rad_response(rad_cfg)
    rng = np.random.default_rng(int(rad_cfg.get("rad_seed", 2027)))

    cad_mult = max(int(rad_cfg.get("cadence_mult", 1)), 1)
    dt_base = float(time_sec[1] - time_sec[0]) if len(time_sec) > 1 else 60.0
    dt_acc = dt_base * cad_mult
    n_bins = len(time_sec) // cad_mult
    n_use = n_bins * cad_mult
    t_eval = np.mean(time_sec[:n_use].reshape(n_bins, cad_mult), axis=1) if cad_mult > 1 else np.asarray(time_sec[:n_use], dtype=float)

    e_grid = resp["e_grid"]
    n_ch = len(RML_PROTON_CHANNELS)
    bg_cps = max(float(rad_cfg["bg_cps"]), 0.0)
    gde_eff = resp["gde_eff"]

    j_true_native = np.zeros((n_ch, n_use), dtype=float)
    c_exp_native = np.zeros((n_use, n_ch), dtype=float)
    pfu10_native = np.zeros(n_use, dtype=float)
    pfu100_native = np.zeros(n_use, dtype=float)

    m10 = e_grid >= 10.0
    m100 = e_grid >= 100.0
    m500 = e_grid >= 500.0

    # Precompute log-interpolation indices for evaluating j_true exactly at Bow-Tie E_eff (P1-P10)
    log_e_grid = np.log(e_grid)
    log_e_eff_diff = np.log(resp["e_eff"][:10])
    eff_hi_idx = np.clip(np.searchsorted(log_e_grid, log_e_eff_diff), 1, len(e_grid) - 1)
    eff_lo_idx = eff_hi_idx - 1
    eff_w_hi = (log_e_eff_diff - log_e_grid[eff_lo_idx]) / (log_e_grid[eff_hi_idx] - log_e_grid[eff_lo_idx])

    for s0 in range(0, n_use, batch_size):
        s1 = min(s0 + batch_size, n_use)
        j_tot, _ = evaluate_sep_gcr_flux_batch(time_sec[s0:s1], e_grid, ep_meta, cfg, idx_batch=slice(s0, s1))

        pfu10_native[s0:s1] = _trapz(j_tot[:, m10], e_grid[m10], axis=1)
        pfu100_native[s0:s1] = _trapz(j_tot[:, m100], e_grid[m100], axis=1)

        log_j = np.log(np.maximum(j_tot, 1e-30))
        j_at_eff = np.exp((1.0 - eff_w_hi)[None, :] * log_j[:, eff_lo_idx] + eff_w_hi[None, :] * log_j[:, eff_hi_idx])
        j_true_native[:10, s0:s1] = j_at_eff.T
        j_true_native[10, s0:s1] = _trapz(j_tot[:, m500], e_grid[m500], axis=1)

        r_exp = j_tot @ resp["fold_weights"].T + bg_cps
        c_exp_native[s0:s1] = r_exp * dt_base

    # Accumulate expected counts & average true fluxes over cadence_mult integration bins
    if cad_mult > 1:
        c_exp_bins = np.sum(c_exp_native.reshape(n_bins, cad_mult, n_ch), axis=1)
        j_true_ch = np.mean(j_true_native.reshape(n_ch, n_bins, cad_mult), axis=2)
        pfu10_true = np.mean(pfu10_native.reshape(n_bins, cad_mult), axis=1)
        pfu100_true = np.mean(pfu100_native.reshape(n_bins, cad_mult), axis=1)
    else:
        c_exp_bins = c_exp_native
        j_true_ch = j_true_native
        pfu10_true = pfu10_native
        pfu100_true = pfu100_native

    # Detector noise + shared dead-time + Bow-Tie inversion
    c_meas, c_out, dt_frac_ts = _rad_detector_and_invert(c_exp_bins, dt_acc, rad_cfg, rng)
    c_meas_ch = c_meas.T
    r_tot_cps = np.sum(c_meas, axis=1) / dt_acc

    c_net = np.maximum(c_out - bg_cps * dt_acc, 0.0)
    j_meas_ch = (c_net / (gde_eff[None, :] * dt_acc)).T
    dt_corr_fac = np.where(c_meas > 0.0, c_out / np.maximum(c_meas, 1.0), 1.0)
    j_sigma_ch = ((np.sqrt(np.maximum(c_meas, 1.0)) * dt_corr_fac) / (gde_eff[None, :] * dt_acc)).T

    # Reconstruct NOAA integral >10 MeV and >100 MeV via piecewise power-law integration of Bow-Tie points + P11
    def _integrate_pw_powerlaw(e_thresh):
        tot = j_meas_ch[10].copy()
        e_eff_d = resp["e_eff"][:10]
        log_ee = np.log(e_eff_d)
        for k in range(10):
            e1, e2 = RML_PROTON_CHANNELS[k][1], RML_PROTON_CHANNELS[k][2]
            if e1 < e_thresh - 1e-6:
                continue
            k_nb = k + 1 if k < 9 else k - 1
            jk = np.maximum(j_meas_ch[k], 0.0)
            jnb = np.maximum(j_meas_ch[k_nb], 0.0)
            valid = (jk > 0.0) & (jnb > 0.0)
            gam = np.where(
                valid,
                -np.log(np.where(valid, jnb / np.where(valid, jk, 1.0), 1.0)) / (log_ee[k_nb] - log_ee[k]),
                2.5,
            )
            gam = np.clip(gam, -1.0, 7.0)
            ee = e_eff_d[k]
            omg = 1.0 - gam
            near1 = np.abs(omg) < 1e-3
            safe_omg = np.where(near1, 1.0, omg)
            fac = np.where(
                near1,
                ee * np.log(e2 / e1),
                (ee ** gam) * (e2 ** safe_omg - e1 ** safe_omg) / safe_omg,
            )
            tot += jk * fac
        return tot

    pfu10_meas = _integrate_pw_powerlaw(10.0)
    pfu100_meas = _integrate_pw_powerlaw(100.0)

    return {
        "resp": resp,
        "time_h": t_eval / 3600.0,
        "dt_acc_s": dt_acc,
        "j_true_ch": j_true_ch,
        "j_meas_ch": j_meas_ch,
        "j_sigma_ch": j_sigma_ch,
        "c_meas_ch": c_meas_ch,
        "r_tot_cps": r_tot_cps,
        "dt_frac": dt_frac_ts,
        "pfu10_true": pfu10_true,
        "pfu10_meas": pfu10_meas,
        "pfu100_true": pfu100_true,
        "pfu100_meas": pfu100_meas,
    }

# =========================
# == 5. PLOTTING HELPERS ==
# =========================

def _sci_tex(val):
    """Formats a float in scientific notation for inline LaTeX."""
    mant, exp = f"{val:.2e}".split("e")
    return rf"{mant} \times 10^{{{int(exp)}}}"

def plot_timeseries(
    ax, x, y, title, ylabel, show_zero=False, is_log=False,
    cme_bounds=None, hcs_time=None, sheath_bounds=None, **kwargs
):
    plot_params = {"color": "black", "linewidth": 1.0}
    plot_params.update(kwargs)
    ax.plot(x, y, **plot_params)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(r"$\mathrm{Time}\,\,[\mathrm{h}]$")
    ax.set_xlim(0, max(x))
    if show_zero:
        ax.axhline(0, color="r", linestyle="--", zorder=0)
    if is_log:
        ax.set_yscale("log")

    has_transients = False
    if cme_bounds is not None and len(cme_bounds) == 2 and not np.isnan(cme_bounds[0]):
        ax.axvspan(cme_bounds[0], cme_bounds[1], color="red", alpha=0.15, label="CME (MC)")
        has_transients = True
    if hcs_time is not None and not np.isnan(hcs_time):
        ax.axvline(hcs_time, color="green", linestyle="--", linewidth=2, label="HCS crossing")
        has_transients = True
    if sheath_bounds is not None and len(sheath_bounds) == 2 and not np.isnan(sheath_bounds[0]):
        ax.axvspan(sheath_bounds[0], sheath_bounds[1], color="blue", alpha=0.15, label="Sheath")
        has_transients = True

    if has_transients or "label" in kwargs:
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), loc="upper right", fontsize="small", framealpha=0.8)

def plot_psd(ax, f, psd, ref53, ref1, title, ylabel, flg, f_break):
    ax.loglog(f, psd, color="black", linewidth=1.2)
    ax.loglog(f, ref53, "g--", linewidth=1.5, label=r"$f^{-5/3}$")
    if flg["wind_type"].lower() == "fast" or flg["include_shock"].lower() == "y":
        ax.loglog(f, ref1, "r--", linewidth=1.5, label=r"$f^{-1}$")
        ax.axvline(f_break, color="b", linestyle=":", label=r"$f_{\mathrm{break}}$")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(r"$\mathrm{Frequency}\,\,[\mathrm{Hz}]$")
    ax.legend(loc="lower left", fontsize="small")

def plot_flatness(ax, t_min, flat, t_break_min, title):
    valid = np.isfinite(flat)
    ax.semilogx(t_min[valid], flat[valid], "ko-", markersize=4, linewidth=1.0)
    ax.axhline(3.0, color="b", linestyle="--", label=r"Gaussian ($\mathcal{F}=3$)")
    ax.axvline(t_break_min, color="gray", linestyle=":", label=r"$T_{\mathrm{break}}$")
    ax.set_title(title)
    ax.set_ylabel(r"$\mathcal{F}(\tau)$")
    ax.set_xlabel(r"$\mathrm{Timescale}\,\,\tau\,\,[\mathrm{min}]$")
    ax.legend(loc="upper right", fontsize="small")

def plot_zeta_q(ax, q_vals, zeta_meas, zeta_th, title):
    ax.plot(q_vals, q_vals / 3.0, "k:", linewidth=1.2, label=r"K41 ($q/3$)")
    ax.plot(q_vals, zeta_th, "r--", linewidth=1.5, label="Analytical model")
    valid = np.isfinite(zeta_meas)
    ax.plot(q_vals[valid], zeta_meas[valid], "bo", markersize=5, label="Simulated (ESS)")
    ax.set_title(title)
    ax.set_xlabel(r"Moment order $q$")
    ax.set_ylabel(r"$\zeta_q$")
    ax.legend(loc="upper left", fontsize="small")

def plot_mag_compressibility(ax, f, mag_comp, title, mean_comp=None):
    ax.loglog(f, mag_comp, "k-", linewidth=1.1)
    mc = float(np.nanmean(mag_comp)) if mean_comp is None else float(mean_comp)
    ax.axhline(mc, color="r", linestyle="--", label=rf"Integrated $C_B = {mc:.3f}$")
    ax.set_ylim(1e-3, 1.3)
    ax.set_title(title)
    ax.set_ylabel(r"$C_{B}(f)$")
    ax.set_xlabel(r"$\mathrm{Frequency}\,\,[\mathrm{Hz}]$")
    ax.legend(loc="lower left", fontsize="small")

def plot_pla_counts_fig2(grid, c_meas_3d, title_prefix=""):
    """Polar-sector count distributions analogous to Figure 2 of Nicolaou et al. (2020)."""
    log10_e_edges = np.log10(grid["e_edges_ev"])
    theta_edges_rad = np.radians(grid["theta_edges_deg"])
    phi_edges_rad = np.radians(grid["phi_edges_deg"])

    c_sum_phi = np.sum(c_meas_3d, axis=2)
    c_sum_theta = np.sum(c_meas_3d, axis=1)

    log_c_phi = np.ma.masked_invalid(np.where(c_sum_phi > 0.0, np.log10(np.maximum(c_sum_phi, 1e-30)), np.nan))
    log_c_theta = np.ma.masked_invalid(np.where(c_sum_theta > 0.0, np.log10(np.maximum(c_sum_theta, 1e-30)), np.nan))

    r_max = max(4.6, float(np.ceil(log10_e_edges[-1] * 10.0) / 10.0))
    fov_t = float(np.max(np.abs(grid["theta_edges_deg"])))
    fov_p = float(np.max(np.abs(grid["phi_edges_deg"])))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), subplot_kw={"projection": "polar"})

    for ax, ang_edges, data, fov, ang_label, cb_label in [
        (ax1, theta_edges_rad, log_c_phi, fov_t, "elevation (deg)", r"$\log_{10}(C_m,\ \mathrm{summed\ over}\ \Phi)$"),
        (ax2, phi_edges_rad, log_c_theta, fov_p, "azimuth (deg)", r"$\log_{10}(C_m,\ \mathrm{summed\ over}\ \Theta)$"),
    ]:
        ax.set_theta_zero_location("E")
        ax.set_theta_direction(1)
        ax.set_thetamin(-fov)
        ax.set_thetamax(fov)
        ax.set_rorigin(0.0)
        ax.set_rlim(0.0, r_max)
        ax.set_rticks([0, 1, 2, 3, 4])
        ax.set_rlabel_position(-fov - 4.0)
        ax.grid(True, linestyle="--", alpha=0.5)

        vmax = float(np.nanmax(data)) if np.any(~data.mask) else 1.0
        pcm = ax.pcolormesh(ang_edges, log10_e_edges, data, cmap="viridis", shading="flat", vmin=0.0, vmax=max(vmax, 0.5))

        ticks_deg = np.arange(-20, 21, 10)
        ticks_deg = ticks_deg[np.abs(ticks_deg) <= fov + 0.1]
        ax.set_thetagrids(ticks_deg, labels=[rf"${int(d)}^\circ$" for d in ticks_deg])

        ax.text(
            np.radians(-fov - 10.0), 0.52 * r_max, r"$\log_{10}(\mathrm{energy,\ eV})$",
            rotation=-fov, ha="center", va="center", fontsize=10
        )
        ax.text(
            0.0, r_max * 1.13, ang_label,
            rotation=90, ha="center", va="center", fontsize=10
        )

        cb = fig.colorbar(pcm, ax=ax, orientation="horizontal", pad=0.12, fraction=0.055)
        cb.set_label(cb_label, fontsize=10)

    if title_prefix:
        fig.suptitle(title_prefix, fontsize=11, y=0.98)
    plt.tight_layout()
    return fig

def plot_pla_timeseries_comparison(
    time_h, y_true, y_meas, title, ylabel, is_log=False,
    cme_bounds=None, hcs_time=None, sheath_bounds=None, show_zero=False
):
    """Two-panel comparison: synthetic input vs PLA-measured series and derived/input ratio."""
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(10.5, 4.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )

    ax_top.plot(time_h, y_true, color="black", linewidth=1.1, label="Synthetic (input)", alpha=0.85)
    ax_top.plot(time_h, y_meas, color="tab:red", linewidth=0.9, label="PLA measured (moments)", alpha=0.75)
    ax_top.set_title(title)
    ax_top.set_ylabel(ylabel)
    if show_zero:
        ax_top.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
    if is_log:
        ax_top.set_yscale("log")

    # Bottom panel: ratio (for strictly positive quantities) or residual (for signed velocity components)
    if show_zero:
        diff = y_meas - y_true
        ax_bot.plot(time_h, diff, color="tab:blue", linewidth=0.85)
        ax_bot.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
        ax_bot.set_ylabel(r"$\mathrm{Meas} - \mathrm{Input}$")
    else:
        ratio = np.where(np.abs(y_true) > 1e-12, y_meas / y_true, np.nan)
        ax_bot.plot(time_h, ratio, color="tab:blue", linewidth=0.85)
        ax_bot.axhline(1.0, color="black", linestyle="--", linewidth=0.9)
        ax_bot.axhspan(0.8, 1.2, color="green", alpha=0.10, label=r"$\pm 20\%$ band")
        ax_bot.set_ylabel(r"$\mathrm{Meas}/\mathrm{Input}$")
        ax_bot.set_ylim(0.4, 1.6)
        ax_bot.legend(loc="upper right", fontsize="x-small")

    ax_bot.set_xlabel(r"$\mathrm{Time}\,\,[\mathrm{h}]$")
    ax_bot.set_xlim(0.0, max(time_h))

    for ax in (ax_top, ax_bot):
        if cme_bounds is not None and len(cme_bounds) == 2 and not np.isnan(cme_bounds[0]):
            ax.axvspan(cme_bounds[0], cme_bounds[1], color="red", alpha=0.12, label="CME (MC)")
        if sheath_bounds is not None and len(sheath_bounds) == 2 and not np.isnan(sheath_bounds[0]):
            ax.axvspan(sheath_bounds[0], sheath_bounds[1], color="blue", alpha=0.12, label="Sheath")
        if hcs_time is not None and not np.isnan(hcs_time):
            ax.axvline(hcs_time, color="green", linestyle="--", linewidth=1.5, label="HCS")

    handles, labels = ax_top.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax_top.legend(by_label.values(), by_label.keys(), loc="upper right", fontsize="small", framealpha=0.85)
    plt.tight_layout()
    return fig

def plot_mag_psd_diagnostic(b_true, b_obs_raw, b_meas, dt, mag_cfg, f_ac_hz=None, mask=None):
    """Trace PSD comparing true solar wind signal, raw OBS, cleaned MAG, and analytical noise floor."""
    f_t, p_tx = compute_psd_segment(b_true[:, 0], dt, mask=mask)
    _, p_ty = compute_psd_segment(b_true[:, 1], dt, mask=mask)
    _, p_tz = compute_psd_segment(b_true[:, 2], dt, mask=mask)
    p_true = p_tx + p_ty + p_tz

    f_r, p_rx = compute_psd_segment(b_obs_raw[:, 0], dt, mask=mask)
    _, p_ry = compute_psd_segment(b_obs_raw[:, 1], dt, mask=mask)
    _, p_rz = compute_psd_segment(b_obs_raw[:, 2], dt, mask=mask)
    p_raw = p_rx + p_ry + p_rz

    f_m, p_mx = compute_psd_segment(b_meas[:, 0], dt, mask=mask)
    _, p_my = compute_psd_segment(b_meas[:, 1], dt, mask=mask)
    _, p_mz = compute_psd_segment(b_meas[:, 2], dt, mask=mask)
    p_meas = p_mx + p_my + p_mz

    # 3-axis trace analytical noise floor PSD (3 * S_eta(f))
    p_noise_3ax = 3.0 * _fgm_noise_psd_target(
        f_t, mag_cfg["noise_floor_1hz_pt"], mag_cfg["noise_corner_hz"], mag_cfg["noise_alpha"]
    )
    # Reference Vigil vs SmallSat comparison curves
    p_vigil_ref = 3.0 * _fgm_noise_psd_target(f_t, 10.0, 0.05, 1.0)

    fig, (ax_psd, ax_snr) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    ax_psd.loglog(f_t, p_true, color="black", linewidth=1.1, alpha=0.85, label=r"Synthetic input $\mathbf{B}_{\mathrm{true}}$")
    ax_psd.loglog(f_r, p_raw, color="tab:orange", linewidth=0.9, alpha=0.70, label=r"OBS raw (SC + offset + noise)")
    ax_psd.loglog(f_m, p_meas, color="tab:blue", linewidth=1.0, alpha=0.80, label=r"MAG measured $\mathbf{B}_{\mathrm{meas}}$")
    ax_psd.loglog(f_t, p_noise_3ax, color="tab:red", linestyle="--", linewidth=1.6, label=r"3-axis FGM noise model $3S_\eta(f)$")
    if abs(mag_cfg["noise_floor_1hz_pt"] - 10.0) > 1e-3:
        ax_psd.loglog(f_t, p_vigil_ref, color="gray", linestyle=":", linewidth=1.3, label=r"Vigil ref. ($10\ \mathrm{pT/\sqrt{Hz}}$)")
    if f_ac_hz is not None and f_ac_hz > 0.0:
        ax_psd.axvline(f_ac_hz, color="purple", linestyle=":", alpha=0.65, label=r"SC AC tone $f_{\mathrm{AC}}$")
    ax_psd.set_title(r"Trace PSD vs Instrumental Noise Floor")
    ax_psd.set_xlabel(r"$\mathrm{Frequency}\,\,[\mathrm{Hz}]$")
    ax_psd.set_ylabel(r"$\mathrm{PSD}\,\,[\mathrm{nT}^2\,\mathrm{Hz}^{-1}]$")
    ax_psd.legend(loc="lower left", fontsize="x-small", framealpha=0.85)
    ax_psd.grid(True, which="both", linestyle=":", alpha=0.4)

    # Right panel: Signal-to-noise ratio (dB) comparing raw error and final residual PSD
    p_err_raw = np.maximum(
        sum(compute_psd_segment(b_obs_raw[:, k] - b_true[:, k], dt, mask=mask)[1] for k in range(3)),
        1e-30,
    )
    p_err_meas = np.maximum(
        sum(compute_psd_segment(b_meas[:, k] - b_true[:, k], dt, mask=mask)[1] for k in range(3)),
        1e-30,
    )
    snr_noise_db = 10.0 * np.log10(np.maximum(p_true, 1e-30) / np.maximum(p_noise_3ax, 1e-30))
    snr_raw_db = 10.0 * np.log10(np.maximum(p_true, 1e-30) / p_err_raw)
    snr_meas_db = 10.0 * np.log10(np.maximum(p_true, 1e-30) / p_err_meas)

    ax_snr.semilogx(f_t, snr_noise_db, color="tab:red", linestyle="--", linewidth=1.4, label=r"Intrinsic $\mathbf{B}_{\mathrm{true}} / 3S_\eta$")
    ax_snr.semilogx(f_t, snr_raw_db, color="tab:orange", linewidth=0.9, alpha=0.75, label=r"SNR: OBS raw")
    ax_snr.semilogx(f_t, snr_meas_db, color="tab:blue", linewidth=1.0, alpha=0.85, label=r"SNR: MAG measured")
    ax_snr.axhline(0.0, color="black", linestyle="-", linewidth=0.8)
    ax_snr.set_title(r"Spectral Signal-to-Noise Ratio (SNR)")
    ax_snr.set_xlabel(r"$\mathrm{Frequency}\,\,[\mathrm{Hz}]$")
    ax_snr.set_ylabel(r"$\mathrm{SNR}\,\,[\mathrm{dB}]$")
    ax_snr.legend(loc="best", fontsize="x-small", framealpha=0.85)
    ax_snr.grid(True, which="both", linestyle=":", alpha=0.4)

    plt.tight_layout()
    return fig

def plot_mag_gradiometry_diagnostic(time_h, mag_res):
    """Dual-sensor residual comparison: IBS error, OBS error, and cleaned error vector norm."""
    err_ibs = np.linalg.norm(mag_res["b_ibs_cal"] - mag_res["b_true"], axis=1)
    err_obs = np.linalg.norm(mag_res["b_obs_cal"] - mag_res["b_true"], axis=1)
    err_post = np.linalg.norm(mag_res["b_post_grad"] - mag_res["b_true"], axis=1)
    err_final = np.linalg.norm(mag_res["b_meas"] - mag_res["b_true"], axis=1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [2.0, 1.0]})

    ax1.plot(time_h, err_ibs, color="tab:gray", linewidth=0.8, alpha=0.65, label=rf"IBS cal. ($d={mag_res['d_ibs_m']:.2f}\ \mathrm{{m}}$)")
    ax1.plot(time_h, err_obs, color="tab:orange", linewidth=0.9, alpha=0.80, label=rf"OBS cal. ($d={mag_res['d_obs_m']:.2f}\ \mathrm{{m}}$)")
    ax1.plot(time_h, err_post, color="tab:green", linewidth=0.85, alpha=0.80, label="After gradiometry")
    ax1.plot(time_h, err_final, color="tab:blue", linewidth=1.0, alpha=0.90, label="Final MAG (incl. D-S offset)")
    ax1.axhline(0.5, color="black", linestyle="--", linewidth=0.9, label=r"$\pm 0.5\ \mathrm{nT}$ goal")
    ax1.axhline(1.0, color="tab:red", linestyle=":", linewidth=1.1, label=r"$\pm 1.0\ \mathrm{nT}$ req.")
    ax1.set_yscale("log")
    ax1.set_xlim(0.0, max(time_h))
    ax1.set_title(r"Vector Error Magnitude $|\mathbf{B}_{\mathrm{est}} - \mathbf{B}_{\mathrm{true}}|$")
    ax1.set_xlabel(r"$\mathrm{Time}\,\,[\mathrm{h}]$")
    ax1.set_ylabel(r"$|\Delta\mathbf{B}|\,\,[\mathrm{nT}]$")
    ax1.legend(loc="upper right", fontsize="x-small", ncol=2, framealpha=0.85)
    ax1.grid(True, which="both", linestyle=":", alpha=0.4)

    # Right panel: boom length dipole/quadrupole attenuation curve (normalized to d_ref = 1 m)
    d_grid = np.linspace(0.7, 10.0, 200)
    sc_dip_curve = (1.0 / d_grid) ** 3
    sc_quad_curve = (1.0 / d_grid) ** 4
    ax2.semilogy(d_grid, sc_dip_curve, "k-", linewidth=1.4, label=r"Dipole $(d_0/d)^3$")
    ax2.semilogy(d_grid, sc_quad_curve, "r--", linewidth=1.2, label=r"Quadrupole $(d_0/d)^4$")
    ax2.axvline(mag_res["d_ibs_m"], color="tab:gray", linestyle=":", linewidth=1.3, label=rf"IBS ({mag_res['d_ibs_m']:.2f} m)")
    ax2.axvline(mag_res["d_obs_m"], color="tab:blue", linestyle="-.", linewidth=1.4, label=rf"OBS ({mag_res['d_obs_m']:.2f} m)")
    ax2.axvline(7.0, color="tab:green", linestyle="--", alpha=0.5, linewidth=1.0, label="Vigil boom (7 m)")
    ax2.set_title(r"Geometric Attenuation vs Boom Length")
    ax2.set_xlabel(r"Distance from S/C center $d\,\,[\mathrm{m}]$")
    ax2.set_ylabel(r"Attenuation factor (ref. $1\ \mathrm{m}$)")
    ax2.legend(loc="upper right", fontsize="x-small", framealpha=0.85)
    ax2.grid(True, which="both", linestyle=":", alpha=0.4)

    plt.tight_layout()
    return fig

def plot_mag_timeseries_comparison(
    time_h, y_true, y_meas, title, ylabel,
    cme_bounds=None, hcs_time=None, sheath_bounds=None, show_zero=True
):
    """Two-panel magnetic field comparison: true vs measured and residual with Vigil +/-0.5/1.0 nT bands."""
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(10.5, 4.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )

    ax_top.plot(time_h, y_true, color="black", linewidth=1.1, label="Synthetic (input)", alpha=0.85)
    ax_top.plot(time_h, y_meas, color="tab:blue", linewidth=0.9, label="MAG measured", alpha=0.80)
    ax_top.set_title(title)
    ax_top.set_ylabel(ylabel)
    if show_zero:
        ax_top.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)

    diff = y_meas - y_true
    ax_bot.plot(time_h, diff, color="tab:red", linewidth=0.85, label="Residual")
    ax_bot.axhline(0.0, color="black", linestyle="--", linewidth=0.8)
    ax_bot.axhspan(-0.5, 0.5, color="green", alpha=0.14, label=r"$\pm 0.5\ \mathrm{nT}$")
    ax_bot.axhspan(-1.0, 1.0, color="gold", alpha=0.10, label=r"$\pm 1.0\ \mathrm{nT}$")
    ax_bot.set_ylabel(r"$\Delta B\,\,[\mathrm{nT}]$")
    ax_bot.set_xlabel(r"$\mathrm{Time}\,\,[\mathrm{h}]$")
    ax_bot.set_xlim(0.0, max(time_h))
    ax_bot.legend(loc="upper right", fontsize="x-small", ncol=3, framealpha=0.85)

    for ax in (ax_top, ax_bot):
        if cme_bounds is not None and len(cme_bounds) == 2 and not np.isnan(cme_bounds[0]):
            ax.axvspan(cme_bounds[0], cme_bounds[1], color="red", alpha=0.12, label="CME (MC)")
        if sheath_bounds is not None and len(sheath_bounds) == 2 and not np.isnan(sheath_bounds[0]):
            ax.axvspan(sheath_bounds[0], sheath_bounds[1], color="blue", alpha=0.12, label="Sheath")
        if hcs_time is not None and not np.isnan(hcs_time):
            ax.axvline(hcs_time, color="green", linestyle="--", linewidth=1.5, label="HCS")

    handles, labels = ax_top.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax_top.legend(by_label.values(), by_label.keys(), loc="upper right", fontsize="small", framealpha=0.85)
    plt.tight_layout()
    return fig

def plot_mag_turbulence_impact(b_true, b_true_mag, b_meas, b_meas_mag, dt, t_break, tau_steps, mask=None):
    """Compares Welch magnetic compressibility C_B(f) and flatness F(tau) of Bz (input vs MAG measured)."""
    f_ct, cb_t, cb_int_t = compute_welch_compressibility(b_true_mag, b_true[:, 0], b_true[:, 1], b_true[:, 2], dt, mask=mask)
    f_cm, cb_m, cb_int_m = compute_welch_compressibility(b_meas_mag, b_meas[:, 0], b_meas[:, 1], b_meas[:, 2], dt, mask=mask)

    flat_t, _, _ = compute_structure_functions_and_flatness(b_true[:, 2], dt, t_break, tau_steps, mask=mask)
    flat_m, _, _ = compute_structure_functions_and_flatness(b_meas[:, 2], dt, t_break, tau_steps, mask=mask)
    tau_min = tau_steps * (dt / 60.0)
    t_break_min = t_break / 60.0

    fig, (ax_cb, ax_fl) = plt.subplots(1, 2, figsize=(11.5, 4.2))

    ax_cb.loglog(f_ct, cb_t, color="black", linewidth=1.1, label=rf"Input ($C_B={cb_int_t:.3f}$)")
    ax_cb.loglog(f_cm, cb_m, color="tab:blue", linewidth=1.0, alpha=0.85, label=rf"MAG meas. ($C_B={cb_int_m:.3f}$)")
    ax_cb.axhline(cb_int_t, color="black", linestyle="--", linewidth=0.9, alpha=0.6)
    ax_cb.axhline(cb_int_m, color="tab:blue", linestyle=":", linewidth=1.1, alpha=0.8)
    ax_cb.set_ylim(1e-3, 1.3)
    ax_cb.set_title(r"Magnetic Compressibility $C_B(f)$ (Welch)")
    ax_cb.set_xlabel(r"$\mathrm{Frequency}\,\,[\mathrm{Hz}]$")
    ax_cb.set_ylabel(r"$C_B(f)$")
    ax_cb.legend(loc="lower left", fontsize="small")
    ax_cb.grid(True, which="both", linestyle=":", alpha=0.4)

    vt = np.isfinite(flat_t)
    vm = np.isfinite(flat_m)
    ax_fl.semilogx(tau_min[vt], flat_t[vt], "ko-", markersize=4, linewidth=1.1, label="Input $B_z$")
    ax_fl.semilogx(tau_min[vm], flat_m[vm], "s--", color="tab:blue", markersize=4, linewidth=1.0, label="MAG meas. $B_z$")
    ax_fl.axhline(3.0, color="gray", linestyle="--", linewidth=0.9, label=r"Gaussian ($\mathcal{F}=3$)")
    ax_fl.axvline(t_break_min, color="gray", linestyle=":", linewidth=1.0, label=r"$T_{\mathrm{break}}$")
    ax_fl.set_title(r"Scale-Dependent Flatness $\mathcal{F}(\tau)$ of $B_z$")
    ax_fl.set_xlabel(r"$\mathrm{Timescale}\,\,\tau\,\,[\mathrm{min}]$")
    ax_fl.set_ylabel(r"$\mathcal{F}(\tau)$")
    ax_fl.legend(loc="upper right", fontsize="small")
    ax_fl.grid(True, which="both", linestyle=":", alpha=0.4)

    plt.tight_layout()
    return fig, cb_int_t, cb_int_m, flat_t, flat_m



def plot_rml_response_and_bowtie(resp, ch_idx=2):
    """Plots the 11 RML-RAD channel response curves G_k(E) and the Bow-Tie diagram for channel ch_idx."""
    e_grid = resp["e_grid"]
    g_mat = resp["g_mat"]
    n_ch = len(RML_PROTON_CHANNELS)
    colors = cm.turbo(np.linspace(0.05, 0.95, n_ch))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    for k in range(n_ch):
        lbl = RML_PROTON_CHANNELS[k][0].split(":")[0]
        ls = "--" if RML_PROTON_CHANNELS[k][4] else "-"
        lw = 2.0 if k == ch_idx else 1.15
        ax1.loglog(e_grid, np.maximum(g_mat[k], 1e-6), color=colors[k], linestyle=ls, linewidth=lw, label=lbl)
    ax1.set_ylim(1e-4, max(float(np.max(g_mat)) * 2.5, 10.0))
    ax1.set_xlim(1.0, 20000.0)
    ax1.set_title(r"RML-RAD Channel Response Functions $G_k(E)$")
    ax1.set_xlabel(r"Proton Kinetic Energy $E\,\,[\mathrm{MeV}]$")
    ax1.set_ylabel(r"Geometric Factor $G_k(E)\,\,[\mathrm{cm}^2\,\mathrm{sr}]$")
    ax1.legend(loc="lower right", ncol=3, fontsize="x-small", framealpha=0.85)
    ax1.grid(True, which="both", linestyle=":", alpha=0.4)

    # Bow-Tie diagram for selected differential channel (P1..P10)
    k_bt = int(np.clip(ch_idx, 0, n_ch - 2))
    bt = resp["bowtie_data"][k_bt]
    gammas = bt["gammas"]
    e_s = bt["e_search"]
    curves = bt["curves"]
    cmap_bt = cm.coolwarm(np.linspace(0.0, 1.0, len(gammas)))
    for gi in range(len(gammas)):
        lbl = rf"$\gamma = {gammas[gi]:.1f}$" if gi in (0, len(gammas) // 2, len(gammas) - 1) else None
        ax2.loglog(e_s, curves[gi], color=cmap_bt[gi], linewidth=1.0, alpha=0.85, label=lbl)
    ax2.plot(
        resp["e_eff"][k_bt], resp["gde_eff"][k_bt], "ko", markersize=7,
        label=rf"$E_{{\mathrm{{eff}}}}={resp['e_eff'][k_bt]:.2f}\ \mathrm{{MeV}}$, $G\Delta E={resp['gde_eff'][k_bt]:.3g}$"
    )
    ax2.set_title(rf"Bow-Tie Calibration - {RML_PROTON_CHANNELS[k_bt][0]}")
    ax2.set_xlabel(r"Effective Energy $E\,\,[\mathrm{MeV}]$")
    ax2.set_ylabel(r"$(G\Delta E)(E;\gamma)\,\,[\mathrm{cm}^2\,\mathrm{sr}\,\mathrm{MeV}]$")
    ax2.legend(loc="best", fontsize="x-small", framealpha=0.9)
    ax2.grid(True, which="both", linestyle=":", alpha=0.4)

    plt.tight_layout()
    return fig


def plot_rml_snapshot_spectrum(snap_res, resp, title_prefix=""):
    """Plots instantaneous true differential proton spectrum vs RML-RAD measured points and SAPPHIRE envelope."""
    e_grid = snap_res["e_grid"]
    e_eff_diff = resp["e_eff"][:10]
    j_meas_diff = snap_res["j_meas"][:10]
    j_sig_diff = snap_res["j_sigma"][:10]

    # SAPPHIRE 1-in-10-year max & min (1e-5 lower) directional flux envelope from RML-RAD datasheet
    sap_max_dir = np.array([ch[3] / (4.0 * np.pi) for ch in RML_PROTON_CHANNELS[:10]])
    sap_min_dir = sap_max_dir * 1e-5

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.fill_between(
        e_eff_diff, sap_min_dir, sap_max_dir,
        color="gold", alpha=0.18, label="RML-RAD dynamic range (SAPPHIRE 1-in-10-yr)"
    )
    ax.loglog(e_grid, snap_res["j_gcr_curve"], "g--", linewidth=1.2, alpha=0.8, label="Modulated GCR component")
    ax.loglog(e_grid, snap_res["j_true_curve"], "k-", linewidth=1.6, label=r"Synthetic input $j_{\mathrm{true}}(E)$")

    pos = j_meas_diff > 0.0
    if np.any(pos):
        yerr_lo = np.minimum(j_sig_diff[pos], 0.92 * j_meas_diff[pos])
        yerr_hi = j_sig_diff[pos]
        ax.errorbar(
            e_eff_diff[pos], j_meas_diff[pos], yerr=[yerr_lo, yerr_hi],
            fmt="ro", markersize=5.5, capsize=3, linewidth=1.1,
            label=r"RML-RAD measured (P1-P10, $\pm 1\sigma$)",
        )
    ax.set_xlim(2.0, 2000.0)
    ymax = max(float(np.max(snap_res["j_true_curve"])) * 5.0, float(np.max(sap_max_dir)) * 1.5)
    ymin = min(float(np.min(sap_min_dir)) * 0.5, 1e-7)
    ax.set_ylim(max(ymin, 1e-8), ymax)
    ax.set_xlabel(r"Proton Kinetic Energy $E\,\,[\mathrm{MeV}]$")
    ax.set_ylabel(r"Differential Flux $j(E)\,\,[\mathrm{cm}^{-2}\,\mathrm{s}^{-1}\,\mathrm{sr}^{-1}\,\mathrm{MeV}^{-1}]$")
    ax.set_title(title_prefix if title_prefix else "Instantaneous Proton Energy Spectrum")
    ax.legend(loc="lower left", fontsize="small", framealpha=0.88)
    ax.grid(True, which="both", linestyle=":", alpha=0.4)
    plt.tight_layout()
    return fig


def plot_rml_dynamic_spectrogram(time_h, j_true_ch, j_meas_ch, cme_bounds=None, hcs_time=None, sheath_bounds=None):
    """Side-by-side 2D energy-time spectrograms for differential channels P1-P10 (input vs RML-RAD)."""
    e_edges = np.array([ch[1] for ch in RML_PROTON_CHANNELS[:10]] + [RML_PROTON_CHANNELS[9][2]])
    dt_h = float(time_h[1] - time_h[0]) if len(time_h) > 1 else 1.0 / 60.0
    t_edges = np.concatenate([[time_h[0] - 0.5 * dt_h], 0.5 * (time_h[:-1] + time_h[1:]), [time_h[-1] + 0.5 * dt_h]])

    log_true = np.log10(np.maximum(j_true_ch[:10], 1e-7))
    log_meas = np.ma.masked_where(j_meas_ch[:10] <= 0.0, np.log10(np.maximum(j_meas_ch[:10], 1e-7)))
    vmin = max(-6.5, float(np.percentile(log_true, 2)))
    vmax = max(vmin + 1.0, float(np.max(log_true)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.4), sharey=True)
    for ax, mat, ttl in [
        (ax1, log_true, "Synthetic Input (P1-P10)"),
        (ax2, log_meas, "RML-RAD Measured (P1-P10)"),
    ]:
        cmap = plt.get_cmap("inferno").copy()
        cmap.set_bad(color="#1a1a2e")
        pcm = ax.pcolormesh(t_edges, e_edges, mat, cmap=cmap, vmin=vmin, vmax=vmax, shading="flat")
        ax.set_yscale("log")
        ax.set_xlim(0.0, max(time_h))
        ax.set_xlabel(r"$\mathrm{Time}\,\,[\mathrm{h}]$")
        ax.set_title(ttl)
        if sheath_bounds is not None and not np.isnan(sheath_bounds[0]):
            ax.axvline(sheath_bounds[0], color="cyan", linestyle="--", linewidth=1.2, label="Shock")
        if cme_bounds is not None and not np.isnan(cme_bounds[0]):
            ax.axvline(cme_bounds[0], color="white", linestyle=":", linewidth=1.2, label="MC LE")
            ax.axvline(cme_bounds[1], color="white", linestyle=":", linewidth=1.2)
        if hcs_time is not None and not np.isnan(hcs_time):
            ax.axvline(hcs_time, color="lime", linestyle="--", linewidth=1.2, label="HCS")
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(dict(zip(labels, handles)).values(), dict(zip(labels, handles)).keys(), loc="upper right", fontsize="x-small")

    ax1.set_ylabel(r"Proton Energy $E\,\,[\mathrm{MeV}]$")
    cb = fig.colorbar(pcm, ax=[ax1, ax2], pad=0.02, fraction=0.03)
    cb.set_label(r"$\log_{10}(j)\,\,[\mathrm{cm}^{-2}\,\mathrm{s}^{-1}\,\mathrm{sr}^{-1}\,\mathrm{MeV}^{-1}]$")
    return fig


def plot_rml_multichannel_overview(time_h, j_true_ch, j_meas_ch=None, cme_bounds=None, hcs_time=None, sheath_bounds=None, title=""):
    """Multi-channel proton flux overview (P1-P10 differential + P11 >500 MeV)."""
    n_ch = len(RML_PROTON_CHANNELS)
    colors = cm.turbo(np.linspace(0.05, 0.95, n_ch))

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    for k in range(n_ch - 1):
        lbl = RML_PROTON_CHANNELS[k][0]
        if j_meas_ch is None:
            ax.semilogy(time_h, np.maximum(j_true_ch[k], 1e-8), color=colors[k], linewidth=1.1, label=lbl)
        else:
            ax.semilogy(time_h, np.maximum(j_true_ch[k], 1e-8), color=colors[k], linestyle="--", linewidth=0.85, alpha=0.55)
            m_pos = np.where(j_meas_ch[k] > 0.0, j_meas_ch[k], np.nan)
            ax.semilogy(time_h, m_pos, color=colors[k], linewidth=1.0, alpha=0.90, label=lbl)

    if cme_bounds is not None and not np.isnan(cme_bounds[0]):
        ax.axvspan(cme_bounds[0], cme_bounds[1], color="red", alpha=0.10, label="CME (MC)")
    if sheath_bounds is not None and not np.isnan(sheath_bounds[0]):
        ax.axvspan(sheath_bounds[0], sheath_bounds[1], color="blue", alpha=0.10, label="Sheath")
    if hcs_time is not None and not np.isnan(hcs_time):
        ax.axvline(hcs_time, color="green", linestyle="--", linewidth=1.5, label="HCS")

    ax.set_xlim(0.0, max(time_h))
    ax.set_xlabel(r"$\mathrm{Time}\,\,[\mathrm{h}]$")
    ax.set_ylabel(r"Differential Flux $j\,\,[\mathrm{cm}^{-2}\,\mathrm{s}^{-1}\,\mathrm{sr}^{-1}\,\mathrm{MeV}^{-1}]$")
    ax.set_title(title if title else "Proton Differential Fluxes (P1-P10; dashed = input, solid = measured)")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize="x-small", frameon=True)
    ax.grid(True, which="both", linestyle=":", alpha=0.4)
    plt.tight_layout()
    return fig


def plot_rml_gcr_forbush(time_h, j_true_p11, j_meas_p11, dt_acc_s, cme_bounds=None, hcs_time=None, sheath_bounds=None, title=""):
    """Compares relative GCR modulation dJ/J0 [%] on P11 (>500 MeV) at native cadence and 1-hour running mean."""
    n_base = max(5, min(len(time_h) // 12, int(round(3.0 * 3600.0 / max(dt_acc_s, 1.0)))))
    j0_t = max(float(np.median(j_true_p11[:n_base])), 1e-12)
    j0_m = max(float(np.median(j_meas_p11[:n_base])), 1e-12)

    mod_t = 100.0 * (j_true_p11 / j0_t - 1.0)
    mod_m = 100.0 * (j_meas_p11 / j0_m - 1.0)

    win_1h = max(1, int(round(3600.0 / max(dt_acc_s, 1.0))))
    if win_1h > 1 and len(mod_m) > win_1h:
        kernel = np.ones(win_1h) / win_1h
        mod_m_1h = np.convolve(mod_m, kernel, mode="same")
    else:
        mod_m_1h = mod_m.copy()

    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    ax.plot(time_h, mod_m, color="tab:blue", linewidth=0.55, alpha=0.35, label=rf"RML-RAD native ($\Delta t={dt_acc_s:.0f}\ \mathrm{{s}}$)")
    ax.plot(time_h, mod_m_1h, color="tab:blue", linewidth=1.4, label="RML-RAD 1-h running mean")
    ax.plot(time_h, mod_t, color="black", linewidth=1.4, label="Synthetic input (P11 >500 MeV)")
    ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)

    if cme_bounds is not None and not np.isnan(cme_bounds[0]):
        ax.axvspan(cme_bounds[0], cme_bounds[1], color="red", alpha=0.12, label="CME (MC)")
    if sheath_bounds is not None and not np.isnan(sheath_bounds[0]):
        ax.axvspan(sheath_bounds[0], sheath_bounds[1], color="blue", alpha=0.12, label="Sheath")
    if hcs_time is not None and not np.isnan(hcs_time):
        ax.axvline(hcs_time, color="green", linestyle="--", linewidth=1.5, label="HCS")

    ax.set_xlim(0.0, max(time_h))
    ax.set_xlabel(r"$\mathrm{Time}\,\,[\mathrm{h}]$")
    ax.set_ylabel(r"GCR Variation $\Delta J / J_0\,\,[\%]$")
    ax.set_title(title if title else r"GCR Modulation & Forbush Decrease (P11: $>500\ \mathrm{MeV}$)")
    ax.legend(loc="lower left", fontsize="small", framealpha=0.88)
    ax.grid(True, linestyle=":", alpha=0.4)
    plt.tight_layout()
    return fig, mod_t, mod_m_1h


def plot_rml_noaa_integral(time_h, pfu10_t, pfu10_m, pfu100_t, pfu100_m, cme_bounds=None, hcs_time=None, sheath_bounds=None):
    """Plots >10 MeV and >100 MeV integral proton fluxes [pfu] with NOAA S1-S5 storm thresholds."""
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    ax.semilogy(time_h, np.maximum(pfu10_t, 1e-3), color="black", linewidth=1.2, label=r"$>10\ \mathrm{MeV}$ input")
    ax.semilogy(time_h, np.maximum(pfu10_m, 1e-3), color="tab:red", linewidth=1.0, alpha=0.85, label=r"$>10\ \mathrm{MeV}$ RML-RAD")
    ax.semilogy(time_h, np.maximum(pfu100_t, 1e-3), color="dimgray", linestyle="--", linewidth=1.1, label=r"$>100\ \mathrm{MeV}$ input")
    ax.semilogy(time_h, np.maximum(pfu100_m, 1e-3), color="tab:blue", linestyle="--", linewidth=0.95, alpha=0.85, label=r"$>100\ \mathrm{MeV}$ RML-RAD")

    for lvl, lbl, col in [(10.0, "S1", "gold"), (100.0, "S2", "orange"), (1000.0, "S3", "darkorange"), (1e4, "S4", "red"), (1e5, "S5", "darkred")]:
        ax.axhline(lvl, color=col, linestyle=":", linewidth=0.9, alpha=0.8)
        ax.text(max(time_h) * 0.99, lvl * 1.15, lbl, color=col, fontsize=8, ha="right", fontweight="bold")

    if cme_bounds is not None and not np.isnan(cme_bounds[0]):
        ax.axvspan(cme_bounds[0], cme_bounds[1], color="red", alpha=0.10, label="CME (MC)")
    if sheath_bounds is not None and not np.isnan(sheath_bounds[0]):
        ax.axvspan(sheath_bounds[0], sheath_bounds[1], color="blue", alpha=0.10, label="Sheath")
    if hcs_time is not None and not np.isnan(hcs_time):
        ax.axvline(hcs_time, color="green", linestyle="--", linewidth=1.4, label="HCS")

    ax.set_xlim(0.0, max(time_h))
    ax.set_ylim(1e-2, max(float(np.max(pfu10_t)) * 5.0, 200.0))
    ax.set_xlabel(r"$\mathrm{Time}\,\,[\mathrm{h}]$")
    ax.set_ylabel(r"Integral Proton Flux $[\mathrm{pfu} = \mathrm{cm}^{-2}\,\mathrm{s}^{-1}\,\mathrm{sr}^{-1}]$")
    ax.set_title("Operational Space Weather Integral Proton Fluxes & NOAA S-Scale")
    ax.legend(loc="upper left", ncol=2, fontsize="x-small", framealpha=0.88)
    ax.grid(True, which="both", linestyle=":", alpha=0.35)
    plt.tight_layout()
    return fig


def plot_rml_countrate_deadtime(time_h, r_tot_cps, dt_frac, cme_bounds=None, sheath_bounds=None):
    """Two-panel plot of total RML-RAD count rate [cps] vs 50 kcps spec and dead-time fraction [%]."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 4.4), sharex=True, gridspec_kw={"height_ratios": [1.5, 1.0]})

    ax1.semilogy(time_h, np.maximum(r_tot_cps, 1e-2), color="tab:purple", linewidth=1.0, label="Total measured count rate (P1-P11)")
    ax1.axhline(50000.0, color="tab:red", linestyle="--", linewidth=1.2, label="RML-RAD spec: 50,000 cps (<10% DT)")
    ax1.set_ylabel(r"Count Rate $[\mathrm{cps}]$")
    ax1.set_title("RML-RAD Total Telescope Count Rate & Electronic Dead-Time Fraction")
    ax1.legend(loc="upper right", fontsize="small")
    ax1.grid(True, which="both", linestyle=":", alpha=0.4)

    ax2.plot(time_h, 100.0 * dt_frac, color="tab:red", linewidth=1.0, label="Dead-time loss [%]")
    ax2.axhline(10.0, color="black", linestyle="--", linewidth=1.0, label="10% spec threshold")
    ax2.set_ylabel("Dead Time [%]")
    ax2.set_xlabel(r"$\mathrm{Time}\,\,[\mathrm{h}]$")
    ax2.set_xlim(0.0, max(time_h))
    ax2.legend(loc="upper right", fontsize="small")
    ax2.grid(True, linestyle=":", alpha=0.4)

    for ax in (ax1, ax2):
        if cme_bounds is not None and not np.isnan(cme_bounds[0]):
            ax.axvspan(cme_bounds[0], cme_bounds[1], color="red", alpha=0.10)
        if sheath_bounds is not None and not np.isnan(sheath_bounds[0]):
            ax.axvspan(sheath_bounds[0], sheath_bounds[1], color="blue", alpha=0.10)

    plt.tight_layout()
    return fig


# ======================
# == 6. WEB FRONT-END ==
# ======================

def main():
    import streamlit as st

    st.set_page_config(page_title="SHIELD E2E Mission Performance Model", layout="wide")

    @st.cache_data
    def load_orbit_data():
        try:
            data = np.loadtxt("dro_7_constellation_orbits.txt", skiprows=1)
            if data.ndim == 1:
                data = data[None, :]
            return data, True
        except FileNotFoundError:
            row = [1.0]
            for r, lon in zip(DEFAULT_R_AU, DEFAULT_LON_DEG):
                row.extend([r, lon])
            return np.array([row]), False

    orbit_data, has_orbit_file = load_orbit_data()
    num_probes = (orbit_data.shape[1] - 1) // 2

    app_page = st.sidebar.radio("Navigation", ["Simulator", "Help & Documentation"])
    st.sidebar.markdown("---")

    if app_page == "Help & Documentation":
        st.title("Help & Documentation")
        st.markdown(r"""
        ### Multi-Scale Heliospheric, PLA, MAG & Radiation Monitor (RML-RAD) Simulator
        This application generates synthetic multi-point solar wind time series by coupling
        analytical large-scale heliospheric structures (Parker spiral, localized CIR compression,
        pressure-balanced HCS/HPS, and expanding 3D Lundquist CMEs with curved fronts) with a
        stationary multifractal turbulent cascade confined to the inertial range ($\tau \le T_{\mathrm{break}}$).

        **Heliospheric model summary:**
        - **Intermittency:** continuous stationary log-normal multiplicative cascade
          (parameter $\lambda^2$, default $\lambda^2 = 0.02 \Rightarrow \zeta_4 = 1.253$) or
          inertial-range-confined random-shifted binomial cascade ($p_{\mathrm{sim}}$, default $0.60$).
        - **Alfvénic coupling:** transverse velocity and magnetic fluctuations coupled in Alfvén units
          through the Alfvén ratio $r_A$, correlation $\rho_{vb}$, and polarity function $\Pi(t)$
          reversing across the HCS.
        - **Radial scaling:** WKB evolution for transverse modes ($\delta b_\perp \propto r^{-3/2}$,
          $\delta v_\perp \propto r^{-1/2}$) and multiplicative log-normal positive fields for $n$ and $T$.
        - **Multi-point advection:** radial advective correlation matrix
          $C_{ij} = \exp(-\Delta s_{\perp,ij}/\lambda_\perp - |\Delta t_{\mathrm{adv},ij}|/\tau_c)$
          applied via Cholesky mixing of the underlying Gaussian drivers.

        **Plasma Analyzer (PLA) transfer function (Nicolaou et al., 2020):**
        - **Forward model:** synthetic $(n, \mathbf{V}, T)$ define an isotropic proton Maxwellian VDF $f(\vec{u})$,
          converted into expected counts per $(E, \Theta, \Phi)$ pixel via
          $$C(E,\Theta,\Phi) = f(E,\Theta,\Phi)\, G_E\, E^2\, \Delta\tau\, \frac{2}{m_p^2} \equiv G_U\, f(U,\Theta,\Phi)\, U^4\, \Delta\tau,$$
          where $G_E = 2\,G_U$ ($\Delta E/E = 2\,\Delta U/U$).
        - **Counting statistics & saturation:** irreversible Poisson noise and optional non-paralyzable detector
          dead time $t_d$ (selectable order: Poisson $\to$ dead time, or dead time $\to$ Poisson as in Nicolaou et al., 2020).
        - **Inverse moments:** dead-time correction $C_{\mathrm{out}}$, inverse conversion to $f_{\mathrm{out}}(E,\Theta,\Phi)$,
          and numerical 3D integration over $(U, \Theta, \Phi)$ to recover the "measured" moments
          $(n_{\mathrm{meas}}, \mathbf{V}_{\mathrm{meas}}, T_{\mathrm{meas}})$ and test ground-segment CME DBM forecasting.

        **Dual-Sensor Fluxgate Magnetometer (MAG) transfer function (Vigil / Solar Orbiter heritage):**
        - **Forward sensor model (OBS & IBS):** for each triaxial fluxgate $s \in \{\mathrm{OBS}, \mathrm{IBS}\}$
          mounted along a boom of length $d_{\mathrm{OBS}}$ (default $7.0\ \mathrm{m}$, Vigil heritage; Eastwood et al., 2024):
          $$\mathbf{B}_{\mathrm{raw},s}(t) = \mathcal{Q}_{\Delta B,\, B_{\max}}\!\Big[\,\mathbf{M}_s\,\big((\mathcal{H}*\mathbf{B}_{\mathrm{true}})(t) + \mathbf{B}_{\mathrm{SC},s}(t)\big) + \mathbf{O}_{0,s} + \mathbf{O}_{\mathrm{drift},s}(t) + \boldsymbol{\eta}_{\mathrm{FGM},s}(t)\,\Big],$$
          where $\mathbf{M}_s = \mathbf{G}_s \mathbf{S}_s \mathbf{R}_s$ is the 12-parameter linear calibration matrix
          (3 gains, 3 non-orthogonality angles, 3 misalignment angles, plus 3 offsets $\mathbf{O}_{0,s}$),
          $\mathcal{H}$ is an optional 4th-order Butterworth anti-aliasing filter,
          $\mathbf{B}_{\mathrm{SC},s}(t) = (d_{\mathrm{ref}}/d_s)^3 \mathbf{B}_{\mathrm{dip}}(t) + (d_{\mathrm{ref}}/d_s)^4 \mathbf{B}_{\mathrm{quad}}(t)$
          models spacecraft DC dipole, heater/thruster switching steps, AC reaction-wheel tones (Horbury et al., 2020),
          and non-dipole quadrupole leakage, $\boldsymbol{\eta}_{\mathrm{FGM},s}$ is colored fluxgate noise with one-sided PSD
          $S_\eta(f) = a_0^2\,[1 + (f_c/f)^\alpha]$ ($a_0 \approx 10\ \mathrm{pT}/\sqrt{\mathrm{Hz}}$ at $1\ \mathrm{Hz}$ for science-grade FGMs),
          and $\mathcal{Q}_{\Delta B,\,B_{\max}}$ applies symmetric range saturation ($\pm 200\ \mathrm{nT}$ default) and ADC quantization ($\Delta B = 8\ \mathrm{pT}$ default).
        - **Inverse calibration & gradiometry:** applies the estimated static inverse matrix $\hat{\mathbf{M}}_s^{-1}(\mathbf{B}_{\mathrm{raw},s}-\hat{\mathbf{O}}_{0,s})$
          (with optional residual uncalibrated error) followed by either classical analytical dipole gradiometry (Ness et al., 1971):
          $$\mathbf{B}_{\mathrm{clean}} = \mathbf{B}_{\mathrm{OBS}} - \alpha(\mathbf{B}_{\mathrm{IBS}} - \mathbf{B}_{\mathrm{OBS}}), \qquad \alpha = \frac{(d_{\mathrm{IBS}}/d_{\mathrm{OBS}})^3}{1 - (d_{\mathrm{IBS}}/d_{\mathrm{OBS}})^3},$$
          or a maximum-variance AC principal-component gradiometer inspired by PiCoG (Constantinescu et al., 2020).
        - **In-flight zero-offset calibration:** optional Hedgecock (1975) / Leinweber et al. (2008) modulus-variance solver
          over quasi-Alfvénic sub-intervals ($\sigma_{|B|}/\sigma_{\mathbf{B}} \le \mathrm{threshold}$), minimizing
          $$\hat{\mathbf{O}} = \arg\min_{\mathbf{O}} \sum_i \mathrm{Var}\big(|\mathbf{M}_i - \mathbf{O}|\big),$$
          which eliminates the parallel compressibility bias of the classical Davis–Smith $|\mathbf{B}|^2$ estimator when $C_B > 0$.
        - **References:** Eastwood et al. (2024), *Space Weather*, 22, e2024SW003867; Horbury et al. (2020), *A&A*, 642, A9;
          Constantinescu et al. (2020), *GI*, 9, 451–469; Davis & Smith (1968), *EOS Trans. AGU*, 49, 257;
          Leinweber et al. (2008), *Meas. Sci. Technol.*, 19, 055104; Ness et al. (1971), *J. Geophys. Res.*, 76, 3564.

        **Energetic Particle Environment (GCR & SEP) and RML-RAD Transfer Function (REMRED Ltd):**
        - **GCR, Solar Polarity Drifts & Dual-Scale Spatial Coherence:** Force-Field approximation (Gleeson & Axford, 1968)
          applied to the Vos & Potgieter (2015) proton LIS with modulation potential $\phi$ [MV], radial gradient $g_r$,
          Jokipii solar magnetic polarity ($A>0$ depression vs $A<0$ drift enhancement at HCS crossings), and energy-dependent
          inter-spacecraft correlation blending plasma-convected low-energy fluctuations ($C_{ij}$, $\lambda_\perp=0.015\ \mathrm{au}$,
          lag $\Delta r/V$) with broadly coherent high-energy fluctuations ($C_{ij}^{\mathrm{HE}}$, $\lambda_{\perp,\mathrm{HE}}=0.25\ \mathrm{au}$,
          ballistic Parker-spiral lag).
        - **Transient Signatures, PAD/FoV, Reservoir, DSA & ForbMod FD:** quiet-time suprathermal proton tail ($3\text{–}16\ \mathrm{MeV}$);
          asymmetric reverse-wave CIR protons peaking behind the Stream Interface; and for CMEs, a gradual SEP event with
          East-West Parker-spiral connectivity (Lario et al., 2013), hard-to-soft Band spectral evolution ($\gamma_1(t), E_0(t)$),
          late-phase **SEP Reservoir** convergence across all nodes (Roelof et al., 1992), pitch-angle anisotropy (onset beaming +
          bidirectional counter-streaming inside closed MCs) integrated over the $60^\circ$ RML-RAD FoV cone along $\mathbf{B}_i(t)$,
          convected flux-tube dropouts (Mazur et al., 2000), an ESP shock peak with exact non-relativistic DSA spectral index
          $\gamma_{\mathrm{DSA}} = (r_c+2)/[2(r_c-1)]$ and physical $E_{\max}(V_{\mathrm{sh}}, B_0)$, an upstream GCR shock precursor,
          and a ForbMod-inspired cumulative magnetic-barrier two-step Forbush Decrease driven directly by the simulated $|\mathbf{B}_i(t)|$ and $|\mathbf{V}_i(t)|$.
        - **RML-RAD silicon telescope response (PRO2021-RR-PQA-DS-2001):** 11 quasi-logarithmic proton channels
          (10 differential bins from $3$ to $500\ \mathrm{MeV}$ plus 1 integral channel $>500\ \mathrm{MeV}$,
          $60^\circ$ half-angle FoV, $\pi\ \mathrm{sr}$ solid angle, $0\text{–}50{,}000\ \mathrm{cps}$ with $<10\%$
          dead time $\Rightarrow t_d \approx 2\ \mu\mathrm{s}$). Forward folding integrates
          $R_{\mathrm{exp},k}(t) = \int j_{\mathrm{true}}(E,t)\,G_k(E)\,dE + R_{\mathrm{bg}}$, applies irreversible
          Poisson counting statistics and shared non-paralyzable telescope dead time, and inverts counts back to
          measured fluxes using Bow-Tie effective calibration factors $(G\Delta E)_{\mathrm{eff},k}$
          (Van Allen et al., 1974; Raukunen et al., 2020) and operational NOAA S1-S5 storm metrics.
        """)
        st.stop()

    st.sidebar.title("Constellation dynamics")
    if has_orbit_file and len(orbit_data) > 1:
        sim_day = st.sidebar.slider("Mission day (orbit position)", 1, int(len(orbit_data)), 1)
    else:
        sim_day = 1
        st.sidebar.caption("Default 7-node ecliptic configuration")

    r_probes = [float(orbit_data[sim_day - 1, 1 + 2 * i]) for i in range(num_probes)]
    lon_probes = [float(orbit_data[sim_day - 1, 2 + 2 * i]) for i in range(num_probes)]

    st.sidebar.markdown("---")
    st.sidebar.title("MHD Parameters")

    include_shock = st.sidebar.radio(r"Include CIR (slow $\to$ fast)?", ["y", "n"], index=1, horizontal=True)
    wind_type = "Fast"
    if include_shock == "n":
        wind_type = st.sidebar.radio("Background solar wind type", ["Fast", "Slow"], horizontal=True)

    flux_rope = st.sidebar.radio("Include CME flux rope?", ["y", "n"], index=1, horizontal=True)
    include_hcs = st.sidebar.radio("Include HCS/HPS crossing?", ["y", "n"], index=1, horizontal=True)
    stationary_diag_only = st.sidebar.checkbox(
        "Compute turbulence metrics on stationary background only",
        value=True,
        help="Masks out CIR, HCS, and CME intervals before computing PSD, flatness, and scaling exponents.",
    )

    st.sidebar.markdown("---")

    with st.sidebar.expander("Simulation and turbulence cascade", expanded=False):
        n_points = st.selectbox(r"Time series length $N$", [2048, 4096, 8192, 16384, 32768], index=2)
        dt = st.number_input(r"Sampling time $\Delta t$ [$\mathrm{s}$]", value=60.0, min_value=1.0)
        t_break = st.number_input(r"Spectral break / integral scale $T_{\mathrm{break}}$ [$\mathrm{s}$]", value=3600.0, min_value=120.0)

        cascade_label = st.selectbox(
            "Intermittency cascade model",
            ["Continuous log-normal (Bacry-Muzy)", "Confined binomial cascade (random-shifted)"],
            index=0,
        )
        cascade_model = "lognormal" if "log-normal" in cascade_label else "p_model_confined"
        lambda2 = st.slider(
            r"Log-normal intermittency parameter $\lambda^2$",
            0.0, 0.12, 0.02, step=0.005,
            help=r"$\lambda^2 = 0$ gives a Gaussian field; $\lambda^2 = 0.02$ yields $\zeta_4 = 1.253$.",
        )
        p_param = st.slider(
            r"Binomial cascade parameter $p_{\mathrm{sim}}$",
            0.50, 0.80, 0.60, step=0.01,
            help=r"$p_{\mathrm{sim}} = 0.5$ gives a Gaussian field; $p_{\mathrm{sim}} = 0.60$ yields $\zeta_4 = 1.277$.",
        )

        enable_advective_corr = st.checkbox(r"Enable inter-node advective correlation ($C_{ij}$)", value=True)
        lambda_perp_au = st.number_input(r"Transverse correlation length $\lambda_\perp$ [$\mathrm{au}$]", value=0.015, format="%.4f", min_value=0.001)
        tau_c_hours = st.number_input(r"Decorrelation time $\tau_c$ [$\mathrm{h}$]", value=12.0, min_value=0.5)

        use_fixed_seed = st.radio("Use fixed master seed?", ["y", "n"], index=0, horizontal=True)
        fixed_seed_value = int(st.number_input("Master seed value", value=42, step=1)) if use_fixed_seed == "y" else 0

    with st.sidebar.expander(r"Background solar wind at $1\ \mathrm{au}$", expanded=False):
        v_fast_target = st.slider(r"Fast wind bulk speed $V_F$ [$\mathrm{km\,s}^{-1}$]", 500.0, 1000.0, 800.0, step=10.0)
        v_slow_target = st.slider(r"Slow wind bulk speed $V_S$ [$\mathrm{km\,s}^{-1}$]", 300.0, 500.0, 400.0, step=10.0)
        n_fast_target = st.number_input(r"Fast wind proton density $n_F$ [$\mathrm{cm}^{-3}$]", value=3.0, min_value=0.2)
        n_slow_target = st.number_input(r"Slow wind proton density $n_S$ [$\mathrm{cm}^{-3}$]", value=10.0, min_value=0.5)
        t_fast_target = st.number_input(r"Fast wind proton temperature $T_F$ [$\mathrm{K}$]", value=250000.0, min_value=1e4)
        t_slow_target = st.number_input(r"Slow wind proton temperature $T_S$ [$\mathrm{K}$]", value=50000.0, min_value=5e3)
        b0_mag = st.number_input(r"Mean magnetic field $|B_0|$ [$\mathrm{nT}$]", value=7.5, min_value=0.5)
        var_b_tot = st.number_input(r"Magnetic fluctuation variance $\sigma_B^2$ [$\mathrm{nT}^2$]", value=9.0, min_value=0.0)
        var_v_par = st.number_input(r"Parallel velocity variance $\sigma_{v,\parallel}^2$ [$\mathrm{km}^2\,\mathrm{s}^{-2}$]", value=120.0, min_value=0.0)
        var_n_tot = st.number_input(r"Density fluctuation variance $\sigma_n^2$ [$\mathrm{cm}^{-6}$]", value=1.0, min_value=0.0)
        var_t_tot = st.number_input(r"Temperature fluctuation variance $\sigma_T^2$ [$\mathrm{K}^2$]", value=4.0e8, format="%.1e", min_value=0.0)

        st.markdown("**Turbulence anisotropy and Alfvénicity**")
        alfven_ratio_fast = st.slider(r"Fast wind Alfvén ratio $r_A$", 0.1, 1.5, 0.85, step=0.05)
        alfven_ratio_slow = st.slider(r"Slow wind Alfvén ratio $r_A$", 0.1, 1.5, 0.50, step=0.05)
        corr_vb_fast = st.slider(r"Fast wind transverse correlation $\rho_{vb}$", 0.0, 1.0, 0.90, step=0.05)
        corr_vb_slow = st.slider(r"Slow wind transverse correlation $\rho_{vb}$", 0.0, 1.0, 0.30, step=0.05)
        mag_comp_fast = st.slider(r"Fast wind magnetic compressibility $C_B$", 0.0, 1.0, 0.10, step=0.05)
        mag_comp_slow = st.slider(r"Slow wind magnetic compressibility $C_B$", 0.0, 1.0, 0.80, step=0.05)

    with st.sidebar.expander(r"Corotating Interaction Region (CIR) at $1\ \mathrm{au}$", expanded=False):
        shock_width_pts = st.number_input(r"Velocity shear width $w_s$ [points]", value=360.0, min_value=10.0)
        cir_comp_width_pts = st.number_input(r"Compression width $w_{\mathrm{CIR}}$ [points]", value=360.0, min_value=10.0)
        compression_ratio_shock = st.number_input(r"Peak compression ratio $r_c$", value=2.5, min_value=1.0)
        si_tilt_deg = st.number_input(r"Stream interface tilt $\gamma_{\mathrm{tilt}}$ [$\mathrm{deg}$]", value=0.0)

    with st.sidebar.expander(r"Coronal Mass Ejection (CME) at $1\ \mathrm{au}$", expanded=False):
        fr_amp_max = st.number_input(r"Axial magnetic field $B_{\mathrm{MC},0}$ [$\mathrm{nT}$]", value=12.0, min_value=0.5)
        fr_dur_max_h = st.number_input(r"Central crossing duration $\Delta t_{\mathrm{MC}}$ [$\mathrm{h}$]", value=15.0, min_value=2.0)
        fr_expansion_speed = st.number_input(r"Radial expansion speed $V_{\mathrm{exp}}$ [$\mathrm{km\,s}^{-1}$]", value=40.0, min_value=0.0)
        fr_density_dip = st.slider(r"MC density fraction $n_{\mathrm{MC}}/n_0$", 0.1, 1.0, 0.5)
        fr_temp_dip = st.slider(r"MC temperature fraction $T_{\mathrm{MC}}/T_0$", 0.1, 1.0, 0.3)
        helicity = st.radio(r"Magnetic chirality $\mathcal{H}$", [1, -1], horizontal=True)

        st.markdown("**3D flux-rope orientation and curved front**")
        theta_fr_deg = st.slider(r"Axis inclination $\theta$ [$\mathrm{deg}$]", -90.0, 90.0, 0.0, step=5.0)
        phi_fr_deg = st.slider(r"Axis azimuth $\varphi$ [$\mathrm{deg}$]", 0.0, 360.0, 90.0, step=5.0)
        front_curvature = st.slider(r"Front curvature factor $\kappa_c$", 0.0, 1.5, 0.5, step=0.1)
        cme_v_jump_scale = st.number_input(r"Shock velocity jump scale $\Delta V_{\mathrm{sh}}$ [$\mathrm{km\,s}^{-1}$]", value=80.0, min_value=0.0)
        gap_shock_cme_hours = st.number_input(r"Sheath duration $\Delta t_{\mathrm{sh}}$ [$\mathrm{h}$]", value=3.0, min_value=0.5)
        shock_cme_width_pts = st.number_input(r"Shock transition width $w_{\mathrm{sh}}$ [points]", value=4.0, min_value=1.0)
        cme_shock_efficiency = st.slider("Shock driving efficiency", 0.0, 1.5, 0.6, step=0.1)

        st.markdown("**Sheath turbulence and MC quenching**")
        sheath_var_amp = st.number_input(r"Sheath variance amplification $\Gamma_{\mathrm{sheath}}$", value=4.0, min_value=1.0)
        sheath_lambda2 = st.slider(r"Sheath intermittency $\lambda^2_{\mathrm{sheath}}$", 0.0, 0.15, 0.05, step=0.005)
        sheath_p_param = st.slider(r"Sheath binomial parameter $p_{\mathrm{sim,sh}}$", 0.50, 0.80, 0.68, step=0.01)
        cme_sheath_t_scale = st.number_input("Sheath heating multiplier", value=1.3, min_value=1.0)
        mc_var_quench = st.slider(r"MC variance quenching $\eta_{\mathrm{quench}}$", 0.01, 1.0, 0.09, step=0.02)

        st.markdown("**CME impact geometry**")
        phi_cme_deg = st.number_input(r"CME longitude $\phi_{\mathrm{CME}}$ [$\mathrm{deg}$]", value=5.0)
        lambda_cme_deg = st.number_input(r"CME latitude $\lambda_{\mathrm{CME}}$ [$\mathrm{deg}$]", value=3.0)
        half_width_cme_deg = st.number_input(r"MC angular half-width $\omega_{\mathrm{MC}}$ [$\mathrm{deg}$]", value=30.0, min_value=5.0)
        shock_width_ratio = st.slider(r"Bow shock / MC width ratio $\omega_{\mathrm{sh}}/\omega_{\mathrm{MC}}$", 1.0, 2.5, 1.5, step=0.1)

    with st.sidebar.expander("Heliospheric Current and Plasma Sheet (HCS/HPS)", expanded=False):
        hcs_width_pts = st.number_input(r"HCS reversal width $w_{\mathrm{HCS}}$ [points]", value=30.0, min_value=2.0)
        hps_width_pts = st.number_input(r"HPS envelope width $w_{\mathrm{HPS}}$ [points]", value=60.0, min_value=5.0)
        hps_temp_dip = st.slider(
            r"HPS temperature drop $\Delta_{\mathrm{HPS}}$",
            0.1, 0.85, 0.5,
            help=r"Density peak is determined by total pressure balance $P_{\mathrm{tot}} = \mathrm{const}$.",
        )
        hcs_si_offset_h = st.number_input(r"HCS offset ahead of SI $\Delta t_{\mathrm{offset}}$ [$\mathrm{h}$]", value=6.0, min_value=0.0)
    with st.sidebar.expander("Energetic Particles (GCR & SEP)", expanded=False):
        st.markdown("**GCR, Solar Cycle Polarity & Dual-Scale Turbulence**")
        gcr_phi_mv = st.slider(r"Solar modulation potential $\phi$ [$\mathrm{MV}$]", 300.0, 1200.0, 600.0, step=50.0)
        solar_polarity = st.radio(
            r"Solar magnetic polarity (HCS drift sign)",
            ["A > 0", "A < 0"],
            index=0,
            horizontal=True,
            help="A > 0: GCR depression at HCS; A < 0: inward drift enhancement at HCS (Jokipii).",
        )
        gcr_rad_grad = st.number_input(r"GCR radial gradient [$\mathrm{\%/au}$]", value=3.0, min_value=0.0, max_value=15.0, step=0.5)
        gcr_scint_pct = st.slider(r"GCR scintillation RMS at $1\ \mathrm{GV}$ [%]", 0.0, 5.0, 1.2, step=0.2)
        quiet_supra_3mev = st.number_input(r"Quiet suprathermal tail at $3\ \mathrm{MeV}$", value=0.004, min_value=0.0, format="%.4f", step=0.001)
        sep_turb_sigma = st.slider(r"SEP multifractal spread $\sigma_{\ln j}$ (at $10\ \mathrm{MeV}$)", 0.0, 0.80, 0.28, step=0.02)
        ep_he_lambda_perp_au = st.number_input(
            r"High-E ($>100\ \mathrm{MeV}$) correlation length $\lambda_{\perp,\mathrm{HE}}$ [$\mathrm{au}$]",
            value=0.25, min_value=0.02, max_value=2.0, step=0.05, format="%.2f",
        )
        enable_dropouts = st.checkbox("Enable convected flux-tube dropouts", value=True)

        st.markdown("**Pitch-Angle Anisotropy (PAD) & $60^\circ$ FoV Pointing**")
        pad_label = st.selectbox(
            "RML-RAD FoV boresight pointing",
            [
                "Sunward Parker spiral (45 deg W)",
                "Sun-pointing (radial -x)",
                "Anti-sunward (+x)",
                "Isotropic (PAD disabled)",
            ],
            index=0,
        )
        pad_map = {
            "Sunward Parker spiral (45 deg W)": "parker_sunward",
            "Sun-pointing (radial -x)": "radial_sunward",
            "Anti-sunward (+x)": "anti_sunward",
            "Isotropic (PAD disabled)": "isotropic",
        }
        pad_boresight = pad_map[pad_label]
        pad_kappa_onset = st.slider(
            r"Onset beaming anisotropy $\kappa_1$", 0.0, 4.0, 2.5, step=0.25,
            disabled=(pad_boresight == "isotropic"),
        )
        pad_iso_h = st.number_input(
            r"PAD isotropization timescale $\tau_{\mathrm{iso}}$ [$\mathrm{h}$]",
            value=8.0, min_value=1.0, max_value=48.0, step=1.0,
            disabled=(pad_boresight == "isotropic"),
        )
        pad_kappa_mc_bi = st.slider(
            r"MC bidirectional beaming $\kappa_{\mathrm{bi}}$", 0.0, 4.0, 2.0, step=0.25,
            disabled=(pad_boresight == "isotropic"),
        )

        st.markdown("**HCS/HPS & CIR particle signatures**")
        hcs_gcr_mod_pct = st.slider(r"HCS GCR modulation at $1\ \mathrm{GV}$ [%]", 0.0, 10.0, 3.0, step=0.5)
        hps_supra_amp = st.number_input(r"HPS suprathermal peak at $3\ \mathrm{MeV}$", value=0.15, min_value=0.0, step=0.05)
        cir_fd_pct = st.slider(r"CIR recurrent Forbush Decrease at $1\ \mathrm{GV}$ [%]", 0.0, 15.0, 5.0, step=0.5)
        cir_sep_amp = st.number_input(r"CIR/SIR proton peak at $3\ \mathrm{MeV}$", value=1.5, min_value=0.0, step=0.5)

        st.markdown("**CME SEP, Reservoir, Hard-to-Soft, DSA ESP & ForbMod FD**")
        cme_sep_amp_10mev = st.number_input(
            r"SEP peak flux at $10\ \mathrm{MeV}$ [$\mathrm{cm}^{-2}\,\mathrm{s}^{-1}\,\mathrm{sr}^{-1}\,\mathrm{MeV}^{-1}$]",
            value=150.0, min_value=0.0, format="%.2f",
        )
        cme_sep_gamma1 = st.slider(r"Initial Band low-E index $\gamma_{1,0}$", 0.5, 3.0, 1.5, step=0.1)
        cme_sep_gamma2 = st.slider(r"Band high-E index $\gamma_2$", 2.0, 6.0, 3.8, step=0.1)
        cme_sep_e0_mev = st.number_input(r"Initial Band break energy $E_0$ [$\mathrm{MeV}$]", value=35.0, min_value=5.0, max_value=200.0, step=5.0)
        cme_hts_delta_g1 = st.slider(r"Hard-to-soft index softening $\Delta\gamma_1$", 0.0, 1.5, 0.45, step=0.05)
        cme_sep_conn_sigma = st.slider(r"Magnetic connection width $\sigma_{\mathrm{conn}}$ [$\mathrm{deg}$]", 10.0, 90.0, 35.0, step=5.0)
        enable_reservoir = st.checkbox("Enable late-phase SEP Reservoir convergence", value=True)
        cme_res_eq_h = st.number_input(
            r"Reservoir equilibration timescale $\tau_{\mathrm{res}}$ [$\mathrm{h}$]",
            value=18.0, min_value=4.0, max_value=72.0, step=2.0,
            disabled=not enable_reservoir,
        )
        cme_esp_amp_3mev = st.number_input(r"ESP shock peak at $3\ \mathrm{MeV}$ (exact DSA)", value=600.0, min_value=0.0, format="%.1f")
        cme_fd_precursor_pct = st.slider(r"GCR shock precursor at $1\ \mathrm{GV}$ [%]", 0.0, 6.0, 2.0, step=0.5)
        cme_fd_sheath_pct = st.slider(r"FD Step 1 (sheath barrier) at $1\ \mathrm{GV}$ [%]", 0.0, 20.0, 5.0, step=0.5)
        cme_fd_mc_pct = st.slider(r"FD Step 2 (MC barrier) at $1\ \mathrm{GV}$ [%]", 0.0, 25.0, 8.0, step=0.5)
        cme_fd_rec_h = st.number_input(r"FD recovery timescale [$\mathrm{h}$]", value=24.0, min_value=4.0, max_value=120.0, step=4.0)

    cfg = default_config(r_probes=r_probes, lon_probes=lon_probes)
    cfg["flags"].update({
        "include_shock": include_shock,
        "wind_type": wind_type,
        "flux_rope": flux_rope,
        "include_hcs": include_hcs,
        "stationary_diag_only": stationary_diag_only,
    })
    cfg["simulation"].update({
        "n_points": n_points,
        "dt": dt,
        "cascade_model": cascade_model,
        "lambda2": lambda2,
        "p_param": p_param,
        "t_break": t_break,
        "enable_advective_corr": enable_advective_corr,
        "lambda_perp_au": lambda_perp_au,
        "tau_c_hours": tau_c_hours,
        "use_fixed_seed": use_fixed_seed,
        "fixed_seed_value": fixed_seed_value,
    })
    cfg["background"].update({
        "v_fast_target": v_fast_target,
        "v_slow_target": v_slow_target,
        "n_fast_target": n_fast_target,
        "n_slow_target": n_slow_target,
        "t_fast_target": t_fast_target,
        "t_slow_target": t_slow_target,
        "b0_mag": b0_mag,
        "var_b_tot": var_b_tot,
        "var_v_par": var_v_par,
        "var_n_tot": var_n_tot,
        "var_t_tot": var_t_tot,
        "alfven_ratio_fast": alfven_ratio_fast,
        "alfven_ratio_slow": alfven_ratio_slow,
        "corr_vb_fast": corr_vb_fast,
        "corr_vb_slow": corr_vb_slow,
        "mag_comp_fast": mag_comp_fast,
        "mag_comp_slow": mag_comp_slow,
    })
    cfg["cir_shock"].update({
        "shock_width_pts": shock_width_pts,
        "cir_comp_width_pts": cir_comp_width_pts,
        "compression_ratio_shock": compression_ratio_shock,
        "si_tilt_deg": si_tilt_deg,
    })
    cfg["cme"].update({
        "fr_amp_max": fr_amp_max,
        "fr_dur_max_h": fr_dur_max_h,
        "fr_expansion_speed": fr_expansion_speed,
        "fr_density_dip": fr_density_dip,
        "fr_temp_dip": fr_temp_dip,
        "helicity": helicity,
        "theta_fr_deg": theta_fr_deg,
        "phi_fr_deg": phi_fr_deg,
        "front_curvature": front_curvature,
        "cme_v_jump_scale": cme_v_jump_scale,
        "gap_shock_cme_hours": gap_shock_cme_hours,
        "shock_cme_width_pts": shock_cme_width_pts,
        "cme_shock_efficiency": cme_shock_efficiency,
        "sheath_var_amp": sheath_var_amp,
        "sheath_lambda2": sheath_lambda2,
        "sheath_p_param": sheath_p_param,
        "cme_sheath_t_scale": cme_sheath_t_scale,
        "mc_var_quench": mc_var_quench,
        "phi_cme_deg": phi_cme_deg,
        "lambda_cme_deg": lambda_cme_deg,
        "half_width_cme_deg": half_width_cme_deg,
        "shock_width_ratio": shock_width_ratio,
    })
    cfg["hcs"].update({
        "hcs_width_pts": hcs_width_pts,
        "hps_width_pts": hps_width_pts,
        "hps_temp_dip": hps_temp_dip,
        "hcs_si_offset_h": hcs_si_offset_h,
    })
    cfg["energetic"].update({
        "gcr_phi_mv": gcr_phi_mv,
        "gcr_radial_grad_pct_au": gcr_rad_grad,
        "gcr_scint_pct": gcr_scint_pct,
        "solar_polarity": solar_polarity,
        "quiet_supra_3mev": quiet_supra_3mev,
        "sep_turb_sigma": sep_turb_sigma,
        "ep_he_lambda_perp_au": ep_he_lambda_perp_au,
        "enable_dropouts": enable_dropouts,
        "pad_boresight": pad_boresight,
        "pad_kappa_onset": pad_kappa_onset,
        "pad_iso_h": pad_iso_h,
        "pad_kappa_mc_bi": pad_kappa_mc_bi,
        "hcs_gcr_mod_pct": hcs_gcr_mod_pct,
        "hps_supra_amp": hps_supra_amp,
        "cir_fd_pct": cir_fd_pct,
        "cir_sep_amp": cir_sep_amp,
        "cme_sep_amp_10mev": cme_sep_amp_10mev,
        "cme_sep_gamma1": cme_sep_gamma1,
        "cme_sep_gamma2": cme_sep_gamma2,
        "cme_sep_e0_mev": cme_sep_e0_mev,
        "cme_hts_delta_g1": cme_hts_delta_g1,
        "cme_sep_conn_sigma_deg": cme_sep_conn_sigma,
        "enable_reservoir": enable_reservoir,
        "cme_res_eq_h": cme_res_eq_h,
        "cme_esp_amp_3mev": cme_esp_amp_3mev,
        "cme_fd_precursor_pct": cme_fd_precursor_pct,
        "cme_fd_sheath_pct": cme_fd_sheath_pct,
        "cme_fd_mc_pct": cme_fd_mc_pct,
        "cme_fd_rec_h": cme_fd_rec_h,
    })

    st.title("SHIELD E2E Mission Performance Model")
    st.markdown(
        r"Generates synthetic multi-point solar wind and energetic-particle (GCR & SEP) time series coupling "
        r"analytical large-scale heliospheric structures (Parker spiral, CIRs, HCS/HPS, expanding 3D Lundquist CMEs) "
        r"with inertial-range multifractal turbulence ($\tau \le T_{\mathrm{break}}$), and simulates in-situ "
        r"observations via a Top-Hat Electrostatic Plasma Analyzer (PLA), a Dual-Sensor Fluxgate Magnetometer "
        r"(MAG, Vigil / Solar Orbiter heritage), and an RML-RAD Silicon-Telescope Radiation Monitor (REMRED Ltd)."
    )
    st.markdown("---")

    if st.button("Run simulation", type="primary"):
        with st.spinner("Computing multi-point heliospheric background, turbulence, and transients..."):
            time_h, taus, used_seed, sim_data = run_simulation(cfg)
            st.session_state["sim_completed"] = True
            st.session_state["time_h"] = time_h
            st.session_state["taus"] = taus
            st.session_state["used_seed"] = used_seed
            st.session_state["sim_data"] = sim_data
            st.session_state["last_cfg"] = cfg
            # Clear cached PLA time series when a new heliospheric run is executed
            st.session_state.pop("pla_results", None)
            st.session_state.pop("mag_results", None)
            st.session_state.pop("rad_results", None)

    if st.session_state.get("sim_completed", False):
        st.success(rf"Simulation completed (master seed $= {st.session_state['used_seed']}$).")
        time_h = st.session_state["time_h"]
        taus = st.session_state["taus"]
        used_seed = st.session_state["used_seed"]
        sim_data = st.session_state["sim_data"]
        run_cfg = st.session_state["last_cfg"]
        t_break_min = run_cfg["simulation"]["t_break"] / 60.0
        f_break = 1.0 / run_cfg["simulation"]["t_break"]

        main_tab_helio, main_tab_pla, main_tab_mag, main_tab_rad = st.tabs([
            "1. Heliospheric Simulator (Synthetic Input)",
            "2. Plasma Analyzer (PLA Transfer Function & Measured Moments)",
            "3. Magnetometer (MAG Transfer Function & Measured Field)",
            "4. Radiation Monitor (RML-RAD Transfer Function & Measured Fluxes)",
        ])

        # ===================================
        # == TAB 1: HELIOSPHERIC SIMULATOR ==
        # ===================================

        with main_tab_helio:
            col_orb, col_corr = st.columns([1.2, 1.0])
            with col_orb:
                st.markdown("### Constellation geometry (ecliptic plane)")
                fig_orb, ax_orb = plt.subplots(figsize=(5.5, 5.5), subplot_kw={"projection": "polar"})
                ax_orb.set_theta_zero_location("E")
                ax_orb.set_theta_direction(1)
                ax_orb.plot(0, 0, "o", markersize=14, color="gold", label="Sun")
                th = np.linspace(0, 2 * np.pi, 200)
                ax_orb.plot(th, np.ones_like(th), "k--", alpha=0.3)
                ax_orb.plot(0, 1.0, "o", markersize=9, color="blue", label="Earth")

                # Key Region 1 (KR1)
                kr1_half_angle_deg = 68.0
                tan_kr1 = np.tan(np.radians(kr1_half_angle_deg))

                x1 = np.linspace(1.0, 0.0, 50)
                y1 = -tan_kr1 * (x1 - 1.0)
                y2 = np.linspace(tan_kr1, -tan_kr1, 50)
                x2 = np.zeros_like(y2)
                x3 = np.linspace(0.0, 1.0, 50)
                y3 = tan_kr1 * (x3 - 1.0)
                x_poly = np.concatenate([x1, x2, x3])
                y_poly = np.concatenate([y1, y2, y3])
                theta_poly = np.arctan2(y_poly, x_poly)
                r_poly = np.hypot(x_poly, y_poly)

                ax_orb.fill(theta_poly, r_poly, color="gold", alpha=0.2, label="Key Region 1", zorder=1)

                colors = cm.rainbow(np.linspace(0, 1, num_probes))
                for i in range(num_probes):
                    ax_orb.plot(
                        np.radians(lon_probes[i]), r_probes[i], marker="D", markersize=6,
                        color=colors[i], markeredgecolor="black", label=f"Node {i+1}"
                    )

                if run_cfg["flags"]["flux_rope"].lower() == "y":
                    phi_c = np.radians(run_cfg["cme"]["phi_cme_deg"])
                    hw_mc = np.radians(run_cfg["cme"]["half_width_cme_deg"])
                    hw_sh = hw_mc * run_cfg["cme"]["shock_width_ratio"]
                    r_f = max(r_probes) * 1.1
                    ang_sh = np.linspace(phi_c - hw_sh, phi_c + hw_sh, 100)
                    ang_mc = np.linspace(phi_c - hw_mc, phi_c + hw_mc, 100)
                    ax_orb.fill_between(ang_sh, 0, r_f, color="blue", alpha=0.12, label="Shock/Sheath")
                    ax_orb.fill_between(ang_mc, 0, r_f, color="red", alpha=0.22, label="CME (MC)")

                ax_orb.set_ylim(0, max(r_probes + [1.0]) * 1.35)
                ax_orb.set_yticks([0.5, 1.0, 1.5])
                ax_orb.set_yticklabels([r"$0.5\ \mathrm{au}$", r"$1.0\ \mathrm{au}$", r"$1.5\ \mathrm{au}$"])
                ax_orb.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, frameon=False, fontsize="x-small")
                fig_orb.subplots_adjust(bottom=0.22)
                st.pyplot(fig_orb)
                plt.close(fig_orb)

            with col_corr:
                st.markdown(r"### Inter-node advective correlation matrix $C_{ij}$")
                fig_c, ax_c = plt.subplots(figsize=(5.0, 4.6))
                im = ax_c.imshow(sim_data["corr_matrix"], vmin=0.0, vmax=1.0, cmap="viridis")
                ax_c.set_xticks(range(num_probes))
                ax_c.set_yticks(range(num_probes))
                ax_c.set_xticklabels([rf"$\mathrm{{N}}_{{{i+1}}}$" for i in range(num_probes)])
                ax_c.set_yticklabels([rf"$\mathrm{{N}}_{{{i+1}}}$" for i in range(num_probes)])
                ax_c.set_title(r"$C_{ij}=\exp(-\Delta s_\perp/\lambda_\perp - |\Delta t_{\mathrm{adv}}|/\tau_c)$")
                plt.colorbar(im, ax=ax_c, fraction=0.046, pad=0.04)
                st.pyplot(fig_c)
                plt.close(fig_c)

            st.markdown("---")
            st.markdown("### Quick-look Physical Metrics")
            tabs_list = [rf"Node {i+1} (${r_probes[i]:.2f}\ \mathrm{{au}}$, ${lon_probes[i]:.1f}^\circ$)" for i in range(num_probes)]
            probe_tabs = st.tabs(tabs_list)
            zeta4_th = float(sim_data["zeta_q_theory"][3])

            for i, tab in enumerate(probe_tabs):
                m = sim_data["metrics"][i]
                with tab:
                    c1, c2, c3, c4 = st.columns(4)
                    with c1:
                        st.metric(r"Mean proton beta $\langle\beta_p\rangle$", f"{m['mean_beta']:.3f}")
                        st.metric(r"Mean field $\langle |B| \rangle$ [$\mathrm{nT}$]", f"{m['mean_b']:.2f}")
                    with c2:
                        st.metric(r"Cross-helicity $\sigma_c$", f"{m['sigma_c']:+.3f}")
                        st.metric(r"Alfvén ratio $r_A$", f"{m['r_alfven_meas']:.3f}")
                    with c3:
                        st.metric(r"Mean speed $\langle |V| \rangle$ [$\mathrm{km\,s}^{-1}$]", f"{m['mean_v']:.1f}")
                        st.metric(r"Mean density $\langle n \rangle$ [$\mathrm{cm}^{-3}$]", f"{m['mean_n']:.2f}")
                    with c4:
                        st.metric(r"Compressibility $C_B$", f"{m['mean_comp']:.3f}")
                        st.metric(r"$\zeta_4$ (ESS / model)", f"{m['zeta_4_meas']:.2f} / {zeta4_th:.2f}")

                    if m["dbm_tt_hours"] > 0.0 and np.isfinite(m["dbm_tt_hours"]):
                        st.info(
                            rf"DBM forecast to $1\ \mathrm{{au}}$: "
                            rf"$v_0 = {m['dbm_v0']:.1f}\ \mathrm{{km\,s}}^{{-1}}$, "
                            rf"$w = {m['dbm_w']:.1f}\ \mathrm{{km\,s}}^{{-1}}$, "
                            rf"$\gamma = {_sci_tex(m['dbm_gamma'])}\ \mathrm{{km}}^{{-1}}$ "
                            rf"$\rightarrow$ Transit time $= {m['dbm_tt_hours']:.1f}\ \mathrm{{h}}$"
                        )

            st.markdown("---")
            st.markdown("### Simulation Output")
            probe_names = [f"Node {i+1} ({r_probes[i]:.2f} au, {lon_probes[i]:.1f}°)" for i in range(num_probes)] + ["All nodes"]
            selected_probe = st.selectbox("Select node:", probe_names, key="helio_probe_sel")

            tab_B, tab_V, tab_N, tab_T, tab_EP = st.tabs([
                r"Magnetic field ($\mathbf{B}$)",
                r"Velocity ($\mathbf{V}$)",
                r"Density ($n$)",
                r"Temperature ($T$)",
                r"Energetic Particles (SEP & GCR)",
            ])
            colors = cm.rainbow(np.linspace(0, 1, num_probes))

            with tab_B:
                if selected_probe == "All nodes":
                    fig0, axs0 = plt.subplots(2, 2, figsize=(10, 7.5))
                    for i in range(num_probes):
                        lbl = rf"$\mathrm{{N}}_{{{i+1}}}$"
                        plot_timeseries(axs0[0, 0], time_h, sim_data["bx"][i], r"$B_x$", r"$B_x\,\,[\mathrm{nT}]$", True, color=colors[i], label=lbl, alpha=0.8)
                        plot_timeseries(axs0[0, 1], time_h, sim_data["by"][i], r"$B_y$", r"$B_y\,\,[\mathrm{nT}]$", True, color=colors[i], label=lbl, alpha=0.8)
                        plot_timeseries(axs0[1, 0], time_h, sim_data["bz"][i], r"$B_z$", r"$B_z\,\,[\mathrm{nT}]$", True, color=colors[i], label=lbl, alpha=0.8)
                        plot_timeseries(axs0[1, 1], time_h, sim_data["b"][i], r"$|B|$", r"$|B|\,\,[\mathrm{nT}]$", False, color=colors[i], label=lbl, alpha=0.8)
                    plt.tight_layout()
                    st.pyplot(fig0)
                    plt.close(fig0)
                else:
                    p_idx = int(selected_probe.split(" ")[1]) - 1
                    fig0, axs0 = plt.subplots(2, 2, figsize=(10, 7.5))
                    cb, ht, sb = sim_data["cme_bounds"][p_idx], sim_data["hcs_time"][p_idx], sim_data["sheath_bounds"][p_idx]
                    plot_timeseries(axs0[0, 0], time_h, sim_data["bx"][p_idx], r"$B_x$", r"$B_x\,\,[\mathrm{nT}]$", True, cme_bounds=cb, hcs_time=ht, sheath_bounds=sb)
                    plot_timeseries(axs0[0, 1], time_h, sim_data["by"][p_idx], r"$B_y$", r"$B_y\,\,[\mathrm{nT}]$", True, cme_bounds=cb, hcs_time=ht, sheath_bounds=sb)
                    plot_timeseries(axs0[1, 0], time_h, sim_data["bz"][p_idx], r"$B_z$", r"$B_z\,\,[\mathrm{nT}]$", True, cme_bounds=cb, hcs_time=ht, sheath_bounds=sb)
                    plot_timeseries(axs0[1, 1], time_h, sim_data["b"][p_idx], r"$|B|$", r"$|B|\,\,[\mathrm{nT}]$", False, cme_bounds=cb, hcs_time=ht, sheath_bounds=sb)
                    plt.tight_layout()
                    st.pyplot(fig0)
                    plt.close(fig0)

                    fig1, axs1 = plt.subplots(2, 2, figsize=(10, 7.5))
                    f_p = sim_data["psd_freqs"][p_idx]
                    plot_psd(axs1[0, 0], f_p, sim_data["psd_dir_b"][p_idx], sim_data["y_ref_b_53"][p_idx], sim_data["y_ref_b_1"][p_idx], r"Trace PSD of $\mathbf{B}$", r"$\mathrm{PSD}\,\,[\mathrm{nT}^2\,\mathrm{Hz}^{-1}]$", run_cfg["flags"], f_break)
                    plot_mag_compressibility(
                        axs1[0, 1],
                        sim_data["comp_freqs"][p_idx],
                        sim_data["mag_comp"][p_idx],
                        r"Magnetic compressibility $C_B(f)$",
                        mean_comp=sim_data["metrics"][p_idx]["mean_comp"],
                    )
                    plot_flatness(axs1[1, 0], taus, sim_data["flatness_b"][p_idx], t_break_min, r"Flatness $\mathcal{F}(\tau)$ of $B_z$")
                    plot_zeta_q(axs1[1, 1], sim_data["q_values"], sim_data["zeta_q_b"][p_idx], sim_data["zeta_q_theory"], r"ESS scaling exponents $\zeta_q$ of $B_z$")
                    plt.tight_layout()
                    st.pyplot(fig1)
                    plt.close(fig1)

            with tab_V:
                if selected_probe == "All nodes":
                    fig2, axs2 = plt.subplots(2, 2, figsize=(10, 7.5))
                    for i in range(num_probes):
                        lbl = rf"$\mathrm{{N}}_{{{i+1}}}$"
                        plot_timeseries(axs2[0, 0], time_h, sim_data["vx"][i], r"$V_x$", r"$V_x\,\,[\mathrm{km\,s}^{-1}]$", False, color=colors[i], label=lbl, alpha=0.8)
                        plot_timeseries(axs2[0, 1], time_h, sim_data["vy"][i], r"$V_y$", r"$V_y\,\,[\mathrm{km\,s}^{-1}]$", True, color=colors[i], label=lbl, alpha=0.8)
                        plot_timeseries(axs2[1, 0], time_h, sim_data["vz"][i], r"$V_z$", r"$V_z\,\,[\mathrm{km\,s}^{-1}]$", True, color=colors[i], label=lbl, alpha=0.8)
                        plot_timeseries(axs2[1, 1], time_h, sim_data["v"][i], r"$|V|$", r"$|V|\,\,[\mathrm{km\,s}^{-1}]$", False, color=colors[i], label=lbl, alpha=0.8)
                    plt.tight_layout()
                    st.pyplot(fig2)
                    plt.close(fig2)
                else:
                    p_idx = int(selected_probe.split(" ")[1]) - 1
                    fig2, axs2 = plt.subplots(2, 2, figsize=(10, 7.5))
                    cb, ht, sb = sim_data["cme_bounds"][p_idx], sim_data["hcs_time"][p_idx], sim_data["sheath_bounds"][p_idx]
                    plot_timeseries(axs2[0, 0], time_h, sim_data["vx"][p_idx], r"$V_x$", r"$V_x\,\,[\mathrm{km\,s}^{-1}]$", False, cme_bounds=cb, hcs_time=ht, sheath_bounds=sb)
                    plot_timeseries(axs2[0, 1], time_h, sim_data["vy"][p_idx], r"$V_y$", r"$V_y\,\,[\mathrm{km\,s}^{-1}]$", True, cme_bounds=cb, hcs_time=ht, sheath_bounds=sb)
                    plot_timeseries(axs2[1, 0], time_h, sim_data["vz"][p_idx], r"$V_z$", r"$V_z\,\,[\mathrm{km\,s}^{-1}]$", True, cme_bounds=cb, hcs_time=ht, sheath_bounds=sb)
                    plot_timeseries(axs2[1, 1], time_h, sim_data["v"][p_idx], r"$|V|$", r"$|V|\,\,[\mathrm{km\,s}^{-1}]$", False, cme_bounds=cb, hcs_time=ht, sheath_bounds=sb)
                    plt.tight_layout()
                    st.pyplot(fig2)
                    plt.close(fig2)

                    fig3, axs3 = plt.subplots(1, 3, figsize=(12, 3.8))
                    f_p = sim_data["psd_freqs"][p_idx]
                    plot_psd(axs3[0], f_p, sim_data["psd_dir_v"][p_idx], sim_data["y_ref_v_53"][p_idx], sim_data["y_ref_v_1"][p_idx], r"Trace PSD of $\mathbf{V}$", r"$\mathrm{PSD}\,\,[\mathrm{km}^2\,\mathrm{s}^{-2}\,\mathrm{Hz}^{-1}]$", run_cfg["flags"], f_break)
                    plot_flatness(axs3[1], taus, sim_data["flatness_v"][p_idx], t_break_min, r"Flatness $\mathcal{F}(\tau)$ of $V_z$")
                    plot_zeta_q(axs3[2], sim_data["q_values"], sim_data["zeta_q_v"][p_idx], sim_data["zeta_q_theory"], r"ESS scaling exponents $\zeta_q$ of $V_z$")
                    plt.tight_layout()
                    st.pyplot(fig3)
                    plt.close(fig3)

            with tab_N:
                if selected_probe == "All nodes":
                    fig4, ax4 = plt.subplots(figsize=(8, 4))
                    for i in range(num_probes):
                        plot_timeseries(ax4, time_h, sim_data["n_density"][i], r"Proton density $n$ (all nodes)", r"$n\,\,[\mathrm{cm}^{-3}]$", color=colors[i], label=rf"$\mathrm{{N}}_{{{i+1}}}$", alpha=0.8)
                    plt.tight_layout()
                    st.pyplot(fig4)
                    plt.close(fig4)
                else:
                    p_idx = int(selected_probe.split(" ")[1]) - 1
                    fig4, axs4 = plt.subplots(1, 3, figsize=(12, 3.8))
                    cb, ht, sb = sim_data["cme_bounds"][p_idx], sim_data["hcs_time"][p_idx], sim_data["sheath_bounds"][p_idx]
                    plot_timeseries(axs4[0], time_h, sim_data["n_density"][p_idx], r"Proton density $n$", r"$n\,\,[\mathrm{cm}^{-3}]$", cme_bounds=cb, hcs_time=ht, sheath_bounds=sb)
                    f_p = sim_data["psd_freqs"][p_idx]
                    plot_psd(axs4[1], f_p, sim_data["psd_rho"][p_idx], sim_data["y_ref_rho_53"][p_idx], sim_data["y_ref_rho_1"][p_idx], r"PSD of $n$", r"$\mathrm{PSD}\,\,[\mathrm{cm}^{-6}\,\mathrm{Hz}^{-1}]$", run_cfg["flags"], f_break)
                    plot_flatness(axs4[2], taus, sim_data["flatness_rho"][p_idx], t_break_min, r"Flatness $\mathcal{F}(\tau)$ of $n$")
                    plt.tight_layout()
                    st.pyplot(fig4)
                    plt.close(fig4)

            with tab_T:
                if selected_probe == "All nodes":
                    fig5, ax5 = plt.subplots(figsize=(8, 4))
                    for i in range(num_probes):
                        plot_timeseries(ax5, time_h, sim_data["t_temperature"][i], r"Proton temperature $T$ (all nodes)", r"$T\,\,[\mathrm{K}]$", is_log=True, color=colors[i], label=rf"$\mathrm{{N}}_{{{i+1}}}$", alpha=0.8)
                    plt.tight_layout()
                    st.pyplot(fig5)
                    plt.close(fig5)
                else:
                    p_idx = int(selected_probe.split(" ")[1]) - 1
                    fig5, axs5 = plt.subplots(1, 3, figsize=(12, 3.8))
                    cb, ht, sb = sim_data["cme_bounds"][p_idx], sim_data["hcs_time"][p_idx], sim_data["sheath_bounds"][p_idx]
                    plot_timeseries(axs5[0], time_h, sim_data["t_temperature"][p_idx], r"Proton temperature $T$", r"$T\,\,[\mathrm{K}]$", is_log=True, cme_bounds=cb, hcs_time=ht, sheath_bounds=sb)
                    f_p = sim_data["psd_freqs"][p_idx]
                    plot_psd(axs5[1], f_p, sim_data["psd_t"][p_idx], sim_data["y_ref_t_53"][p_idx], sim_data["y_ref_t_1"][p_idx], r"PSD of $T$", r"$\mathrm{PSD}\,\,[\mathrm{K}^2\,\mathrm{Hz}^{-1}]$", run_cfg["flags"], f_break)
                    plot_flatness(axs5[2], taus, sim_data["flatness_t"][p_idx], t_break_min, r"Flatness $\mathcal{F}(\tau)$ of $T$")
                    plt.tight_layout()
                    st.pyplot(fig5)
                    plt.close(fig5)

            with tab_EP:
                if selected_probe == "All nodes":
                    fig_ep_all, (ax_ep1, ax_ep2) = plt.subplots(2, 1, figsize=(10.0, 6.8), sharex=True)
                    for i in range(num_probes):
                        lbl = rf"$\mathrm{{N}}_{{{i+1}}}$"
                        ax_ep1.semilogy(time_h, np.maximum(sim_data["sep_pfu10"][i], 1e-3), color=colors[i], linewidth=1.0, alpha=0.85, label=lbl)
                        j11 = sim_data["sep_flux_ch"][i][10]
                        j11_0 = max(float(np.median(j11[:max(5, len(j11)//12)])), 1e-12)
                        ax_ep2.plot(time_h, 100.0 * (j11 / j11_0 - 1.0), color=colors[i], linewidth=1.0, alpha=0.85, label=lbl)
                    ax_ep1.axhline(10.0, color="gold", linestyle=":", linewidth=1.0, label="NOAA S1 (10 pfu)")
                    ax_ep1.axhline(100.0, color="orange", linestyle=":", linewidth=1.0, label="NOAA S2 (100 pfu)")
                    ax_ep1.set_ylabel(r"$J(>10\ \mathrm{MeV})\,\,[\mathrm{pfu}]$")
                    ax_ep1.set_title("Integral Proton Flux (>10 MeV) - All Nodes")
                    ax_ep1.legend(loc="upper right", ncol=5, fontsize="x-small")
                    ax_ep1.grid(True, which="both", linestyle=":", alpha=0.35)

                    ax_ep2.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
                    ax_ep2.set_ylabel(r"GCR $\Delta J/J_0$ (>500 MeV) [%]")
                    ax_ep2.set_xlabel(r"$\mathrm{Time}\,\,[\mathrm{h}]$")
                    ax_ep2.set_xlim(0.0, max(time_h))
                    ax_ep2.set_title("GCR Modulation & Forbush Decrease (>500 MeV) - All Nodes")
                    ax_ep2.grid(True, linestyle=":", alpha=0.35)
                    plt.tight_layout()
                    st.pyplot(fig_ep_all)
                    plt.close(fig_ep_all)
                else:
                    p_idx = int(selected_probe.split(" ")[1]) - 1
                    cb, ht, sb = sim_data["cme_bounds"][p_idx], sim_data["hcs_time"][p_idx], sim_data["sheath_bounds"][p_idx]
                    ep_m = sim_data["ep_meta"][p_idx]
                    peak_10 = float(np.max(sim_data["sep_pfu10"][p_idx]))
                    peak_100 = float(np.max(sim_data["sep_pfu100"][p_idx]))
                    j11_p = sim_data["sep_flux_ch"][p_idx][10]
                    j11_0 = max(float(np.median(j11_p[:max(5, len(j11_p)//12)])), 1e-12)
                    fd_min_pct = float(np.min(100.0 * (j11_p / j11_0 - 1.0)))

                    ec1, ec2, ec3, ec4 = st.columns(4)
                    with ec1:
                        st.metric(r"Peak $J(>10\ \mathrm{MeV})$ [pfu]", f"{peak_10:.2f}")
                        st.caption(f"NOAA Storm Scale: {noaa_s_scale(peak_10)}")
                    with ec2:
                        st.metric(r"Peak $J(>100\ \mathrm{MeV})$ [pfu]", f"{peak_100:.2f}")
                    with ec3:
                        st.metric(r"Max GCR FD ($>500\ \mathrm{MeV}$)", f"{fd_min_pct:+.1f}%")
                    with ec4:
                        st.metric("Parker spiral length", f"{ep_m['l_spiral_au']:.2f} au")
                        if run_cfg["flags"]["flux_rope"].lower() == "y":
                            dsa_txt = (
                                rf" | $\gamma_{{\mathrm{{DSA}}}}={ep_m['gamma_dsa_esp']:.2f}$, $E_{{\max}}={ep_m['emax_esp_mev']:.0f}$ MeV"
                                if ep_m["hits_shock"] and np.isfinite(ep_m["gamma_dsa_esp"])
                                else " | No shock hit"
                            )
                            st.caption(rf"Conn. $w={ep_m['w_conn']:.2f}$" + dsa_txt)

                    fig_ep_mc = plot_rml_multichannel_overview(
                        time_h, sim_data["sep_flux_ch"][p_idx], j_meas_ch=None,
                        cme_bounds=cb, hcs_time=ht, sheath_bounds=sb,
                        title=rf"Node {p_idx+1}: Synthetic Proton Differential Fluxes (RML-RAD Bands P1-P10)",
                    )
                    st.pyplot(fig_ep_mc)
                    plt.close(fig_ep_mc)

                    fig_ep_fd, ax_ep_fd = plt.subplots(figsize=(10.5, 3.6))
                    plot_timeseries(
                        ax_ep_fd, time_h, 100.0 * (j11_p / j11_0 - 1.0),
                        rf"Node {p_idx+1}: Synthetic GCR Variation $\Delta J/J_0$ (P11: $>500\ \mathrm{{MeV}}$)",
                        r"$\Delta J / J_0\,\,[\%]$", show_zero=True,
                        cme_bounds=cb, hcs_time=ht, sheath_bounds=sb,
                    )
                    plt.tight_layout()
                    st.pyplot(fig_ep_fd)
                    plt.close(fig_ep_fd)

                    # Spectral & intermittency diagnostics for energetic protons (stationary background)
                    ep_dmask = sim_data["stationary_mask"][p_idx] if run_cfg["flags"].get("stationary_diag_only", True) else None
                    dt_ep = float(run_cfg["simulation"]["dt"])
                    gcr_pct_ts = 100.0 * (j11_p / j11_0 - 1.0)
                    p3_log_ts = np.log10(np.maximum(sim_data["sep_flux_ch"][p_idx][2], 1e-12))

                    f_gcr_p, psd_gcr_p = compute_psd_segment(gcr_pct_ts, dt_ep, mask=ep_dmask)
                    f_sep_p, psd_sep_p = compute_psd_segment(p3_log_ts, dt_ep, mask=ep_dmask)
                    tau_steps_ep = np.maximum(1, np.rint(taus * 60.0 / dt_ep).astype(int))
                    flat_gcr_p, _, _ = compute_structure_functions_and_flatness(
                        gcr_pct_ts, dt_ep, run_cfg["simulation"]["t_break"], tau_steps_ep, mask=ep_dmask
                    )

                    def _ep_refs(f_arr, p_arr):
                        ib = np.where(f_arr >= f_break)[0]
                        i0 = int(ib[0]) if len(ib) > 0 else max(1, len(f_arr) // 10)
                        i1 = min(i0 + 15, len(f_arr) - 1)
                        y53 = f_arr ** (-5.0 / 3.0)
                        y1 = f_arr ** (-1.0)
                        sc = np.mean(p_arr[i0:i1]) / np.mean(y53[i0:i1])
                        return y53 * sc, y1 * sc * (f_break ** (-2.0 / 3.0))

                    r53_g, r1_g = _ep_refs(f_gcr_p, psd_gcr_p)
                    r53_s, r1_s = _ep_refs(f_sep_p, psd_sep_p)

                    fig_ep_diag, axs_epd = plt.subplots(1, 3, figsize=(12.0, 3.8))
                    plot_psd(axs_epd[0], f_gcr_p, psd_gcr_p, r53_g, r1_g, r"PSD of GCR $\Delta J/J_0$ ($>500\ \mathrm{MeV}$)", r"$\mathrm{PSD}\,\,[\mathrm{\%^2\,Hz^{-1}}]$", run_cfg["flags"], f_break)
                    plot_psd(axs_epd[1], f_sep_p, psd_sep_p, r53_s, r1_s, r"PSD of $\log_{10} j$ (P3: $10\text{–}16\ \mathrm{MeV}$)", r"$\mathrm{PSD}\,\,[\mathrm{dex^2\,Hz^{-1}}]$", run_cfg["flags"], f_break)
                    plot_flatness(axs_epd[2], taus, flat_gcr_p, t_break_min, r"Flatness $\mathcal{F}(\tau)$ of GCR ($>500\ \mathrm{MeV}$)")
                    plt.tight_layout()
                    st.pyplot(fig_ep_diag)
                    plt.close(fig_ep_diag)

                    if run_cfg["energetic"].get("pad_boresight", "parker_sunward") != "isotropic":
                        theta_b_deg = np.degrees(np.arccos(np.clip(ep_m["cos_theta_b"], -1.0, 1.0)))
                        fig_pad_ang, ax_pa = plt.subplots(figsize=(10.5, 2.8))
                        plot_timeseries(
                            ax_pa, time_h, theta_b_deg,
                            rf"Node {p_idx+1}: Angle $\theta_B(t)$ between RML-RAD FoV Boresight and Sunward Local $\mathbf{{B}}_i(t)$",
                            r"$\theta_B\,\,[\mathrm{deg}]$", show_zero=False,
                            cme_bounds=cb, hcs_time=ht, sheath_bounds=sb,
                        )
                        ax_pa.axhline(60.0, color="tab:orange", linestyle="--", linewidth=1.0, label=r"$60^\circ$ FoV half-angle")
                        ax_pa.set_ylim(0.0, 180.0)
                        ax_pa.legend(loc="upper right", fontsize="x-small")
                        plt.tight_layout()
                        st.pyplot(fig_pad_ang)
                        plt.close(fig_pad_ang)

            st.markdown("---")
            st.markdown("### Export data")
            if selected_probe == "All nodes":
                st.info("Select a specific node above to export its time series.")
            else:
                p_idx = int(selected_probe.split(" ")[1]) - 1
                sim_b = st.checkbox(r"Magnetic field ($\mathbf{B}$)", value=True, key="exp_b")
                sim_v = st.checkbox(r"Velocity ($\mathbf{V}$)", value=True, key="exp_v")
                sim_n = st.checkbox(r"Density ($n$)", value=True, key="exp_n")
                sim_t = st.checkbox(r"Temperature ($T$)", value=True, key="exp_t")
                sim_ep = st.checkbox(r"Energetic protons (P1-P11 & >10 MeV pfu)", value=False, key="exp_ep")

                cols = [time_h]
                headers = ["Time [h]"]
                if sim_b:
                    cols.extend([sim_data["bx"][p_idx], sim_data["by"][p_idx], sim_data["bz"][p_idx], sim_data["b"][p_idx]])
                    headers.extend(["Bx [nT]", "By [nT]", "Bz [nT]", "|B| [nT]"])
                if sim_v:
                    cols.extend([sim_data["vx"][p_idx], sim_data["vy"][p_idx], sim_data["vz"][p_idx], sim_data["v"][p_idx]])
                    headers.extend(["Vx [km/s]", "Vy [km/s]", "Vz [km/s]", "|V| [km/s]"])
                if sim_n:
                    cols.append(sim_data["n_density"][p_idx])
                    headers.append("n [cm^-3]")
                if sim_t:
                    cols.append(sim_data["t_temperature"][p_idx])
                    headers.append("T [K]")
                if sim_ep:
                    for k_ep, (ch_lbl, _, _, _, is_int) in enumerate(RML_PROTON_CHANNELS):
                        cols.append(sim_data["sep_flux_ch"][p_idx][k_ep])
                        unit_str = "cm^-2 s^-1 sr^-1" if is_int else "cm^-2 s^-1 sr^-1 MeV^-1"
                        headers.append(f"{ch_lbl} [{unit_str}]")
                    cols.extend([sim_data["sep_pfu10"][p_idx], sim_data["sep_pfu100"][p_idx]])
                    headers.extend(["J(>10 MeV) [pfu]", "J(>100 MeV) [pfu]"])

                if len(cols) > 1:
                    out_arr = np.column_stack(cols)
                    legend = "\n".join(f" {k+1}: {name}" for k, name in enumerate(headers))
                    header_txt = (
                        f"Synthetic Heliospheric Model - Export\n"
                        f"Node: {p_idx+1} | r = {r_probes[p_idx]:.2f} au | lon = {lon_probes[p_idx]:.2f} deg\n"
                        f"Master seed: {used_seed}\n"
                        f"{'-'*50}\nColumns:\n{legend}"
                    )
                    buf = io.StringIO()
                    np.savetxt(buf, out_arr, fmt="%.6f", header=header_txt, comments="# ")
                    st.download_button(
                        label=f"Download txt ({out_arr.shape[1]} columns)",
                        data=buf.getvalue(),
                        file_name=f"Node_{p_idx+1}_{r_probes[p_idx]:.2f}au.txt",
                        mime="text/plain",
                    )

        # ====================================================
        # == TAB 2: PLASMA ANALYZER (PLA) TRANSFER FUNCTION ==
        # ====================================================

        with main_tab_pla:
            st.markdown("### Top-Hat Electrostatic Plasma Analyzer (PLA) Transfer Function")
            st.markdown(
                r"Models proton counts per $(E, \Theta, \Phi)$ pixel from an isotropic Maxwellian VDF "
                r"(Nicolaou et al., 2020) via $C(E,\Theta,\Phi) = \mathrm{VDF}(E,\Theta,\Phi)\,G_E\,E^2\,\Delta\tau\,2/m_p^2$, "
                r"applies irreversible Poisson counting statistics (and optional detector dead-time saturation), "
                r"and inverts the counts back into 'measured' velocity moments $(n_{\mathrm{meas}}, \mathbf{V}_{\mathrm{meas}}, T_{\mathrm{meas}})$."
            )

            single_node_names = [f"Node {i+1} ({r_probes[i]:.2f} au, {lon_probes[i]:.1f}°)" for i in range(num_probes)]
            pla_probe_sel = st.selectbox("Select node for PLA simulation:", single_node_names, key="pla_probe_sel")
            pla_idx = int(pla_probe_sel.split(" ")[1]) - 1

            with st.expander("Instrument configuration (Nicolaou et al., 2020 defaults)", expanded=True):
                c_p1, c_p2, c_p3 = st.columns(3)
                with c_p1:
                    pla_n_e = st.number_input(r"Energy steps $N_E$", value=64, min_value=16, max_value=128, step=8)
                    pla_e_min = st.number_input(r"$E_{\min}$ [$\mathrm{eV}$]", value=50.0, min_value=1.0)
                    pla_e_max = st.number_input(r"$E_{\max}$ [$\mathrm{eV}$]", value=36000.0, min_value=1000.0)
                with c_p2:
                    pla_n_theta = st.number_input(r"Elevation steps $N_\Theta$", value=16, min_value=4, max_value=64, step=2)
                    pla_n_phi = st.number_input(r"Azimuth sectors $N_\Phi$", value=9, min_value=3, max_value=36, step=1)
                    pla_fov = st.number_input(r"Angular FOV half-width [$\mathrm{deg}$]", value=22.5, min_value=5.0, max_value=45.0, step=2.5)
                with c_p3:
                    pla_g_u = st.number_input(
                        r"Geometric factor $G_U$ [$\mathrm{cm}^2\,\mathrm{sr}$]",
                        value=7.8e-6, format="%.2e", min_value=1e-9,
                        help=r"Defined with $\Delta U/U$ as in Nicolaou et al. (2020) Eq. (3). Equivalently $G_E = 2 G_U$ for $\Delta E/E$.",
                    )
                    pla_dtau = st.number_input(r"Acquisition time $\Delta\tau$ [$\mathrm{ms}$]", value=1.0, min_value=0.05, step=0.25)
                    pla_seed = int(st.number_input("PLA Poisson RNG seed", value=1234, step=1))

                c_d1, c_d2, c_d3 = st.columns([1.0, 1.0, 1.6])
                with c_d1:
                    pla_enable_dt = st.checkbox("Enable detector dead-time saturation", value=True)
                with c_d2:
                    pla_td = st.number_input(
                        r"Dead time $t_d$ [$\mathrm{s}$]",
                        value=1.0e-7, format="%.1e", min_value=0.0,
                        disabled=not pla_enable_dt,
                    )
                with c_d3:
                    order_label = st.radio(
                        "Noise & saturation order:",
                        [
                            "Poisson -> Dead-time (updated physical order)",
                            "Dead-time -> Poisson (Nicolaou et al., 2020)",
                        ],
                        index=0,
                        disabled=not pla_enable_dt,
                        horizontal=True,
                    )
                    pla_order = "poisson_then_deadtime" if "Poisson ->" in order_label else "deadtime_then_poisson"

            pla_cfg = {
                "n_e": int(pla_n_e),
                "e_min_ev": float(pla_e_min),
                "e_max_ev": float(pla_e_max),
                "n_theta": int(pla_n_theta),
                "fov_theta_deg": float(pla_fov),
                "n_phi": int(pla_n_phi),
                "fov_phi_deg": float(pla_fov),
                "g_factor_u_cm2_sr": float(pla_g_u),
                "dtau_ms": float(pla_dtau),
                "enable_deadtime": bool(pla_enable_dt),
                "dead_time_s": float(pla_td),
                "noise_order": pla_order,
                "pla_seed": pla_seed,
            }

            # --- Part A: Interactive Figure 2 Analog (Nicolaou et al., 2020) --- #
            st.markdown("---")
            st.markdown("### 2D Instrument Count Distributions")

            n_pts_ts = len(time_h)
            snap_idx = st.slider(
                "Select timestamp to inspect 3D count distribution (sample index):",
                0, n_pts_ts - 1, n_pts_ts // 2,
                key="pla_snap_idx",
            )
            t_snap_h = float(time_h[snap_idx])
            n_snap = float(sim_data["n_density"][pla_idx][snap_idx])
            vx_snap = float(sim_data["vx"][pla_idx][snap_idx])
            vy_snap = float(sim_data["vy"][pla_idx][snap_idx])
            vz_snap = float(sim_data["vz"][pla_idx][snap_idx])
            v_snap = float(sim_data["v"][pla_idx][snap_idx])
            t_snap_k = float(sim_data["t_temperature"][pla_idx][snap_idx])
            t_snap_ev = t_snap_k * K_B / Q_E

            pla_grid_snap = build_pla_grid(pla_cfg)
            snap_rng = np.random.default_rng(pla_seed + snap_idx)
            snap_res = simulate_pla_single_step(
                n_snap, vx_snap, vy_snap, vz_snap, t_snap_k, pla_cfg, grid=pla_grid_snap, rng=snap_rng
            )
            t_out_ev = snap_res["t_out_k"] * K_B / Q_E if np.isfinite(snap_res["t_out_k"]) else np.nan

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.metric(
                    r"Density $n$ [$\mathrm{cm}^{-3}$] (Meas / Input)",
                    f"{snap_res['n_out_cm3']:.2f} / {n_snap:.2f}",
                    delta=f"{100.0 * (snap_res['n_out_cm3'] - n_snap) / max(n_snap, 1e-12):+.2f}%",
                )
            with m2:
                st.metric(
                    r"Bulk speed $|V|$ [$\mathrm{km\,s}^{-1}$] (Meas / Input)",
                    f"{snap_res['v_out_kms']:.1f} / {v_snap:.1f}",
                    delta=f"{100.0 * (snap_res['v_out_kms'] - v_snap) / max(v_snap, 1e-12):+.2f}%",
                )
            with m3:
                st.metric(
                    r"Temperature $T$ [$\mathrm{eV}$] (Meas / Input)",
                    f"{t_out_ev:.2f} / {t_snap_ev:.2f}",
                    delta=f"{100.0 * (snap_res['t_out_k'] - t_snap_k) / max(t_snap_k, 1e-12):+.2f}%",
                )
            with m4:
                st.metric(r"Active pixels ($C_{\mathrm{out}} > 1$)", f"{snap_res['n_active_pixels']}")
                st.caption(f"Timestamp: t = {t_snap_h:.2f} h")

            fig_f2 = plot_pla_counts_fig2(
                pla_grid_snap,
                snap_res["c_meas_3d"],
                title_prefix=(
                    rf"Node {pla_idx+1} at $t = {t_snap_h:.2f}\ \mathrm{{h}}$ | "
                    rf"Input: $n={n_snap:.2f}\ \mathrm{{cm}}^{{-3}},\ |V|={v_snap:.1f}\ \mathrm{{km\,s}}^{{-1}},\ T={t_snap_ev:.1f}\ \mathrm{{eV}}$"
                ),
            )
            st.pyplot(fig_f2)
            plt.close(fig_f2)

            # --- Part B: Full Time-Series Transfer Function & Moment Recovery --- #
            st.markdown("---")
            st.markdown("### Full Time-Series Transfer Function (Synthetic Input vs PLA Measured Moments)")

            run_pla_btn = st.button(
                f"Run PLA transfer function on full time series (Node {pla_idx+1}, N = {n_pts_ts})",
                type="primary",
                key="run_pla_ts_btn",
            )

            pla_cache_key = (pla_idx, tuple(sorted(pla_cfg.items())))
            if run_pla_btn:
                with st.spinner("Forward-modeling VDF -> counts -> Poisson/dead-time -> moment inversion..."):
                    t0_pla = time.perf_counter()
                    pla_ts = run_pla_timeseries(
                        sim_data["n_density"][pla_idx],
                        sim_data["vx"][pla_idx],
                        sim_data["vy"][pla_idx],
                        sim_data["vz"][pla_idx],
                        sim_data["t_temperature"][pla_idx],
                        pla_cfg,
                    )
                    elapsed_pla = time.perf_counter() - t0_pla
                    st.session_state["pla_results"] = {
                        "key": pla_cache_key,
                        "node_idx": pla_idx,
                        "cfg": pla_cfg,
                        "data": pla_ts,
                        "elapsed": elapsed_pla,
                    }

            pla_state = st.session_state.get("pla_results", None)
            if pla_state is not None and pla_state["key"] == pla_cache_key:
                pla_ts = pla_state["data"]
                st.success(f"PLA transfer function completed in {pla_state['elapsed']:.2f} s.")

                n_in = sim_data["n_density"][pla_idx]
                v_in = sim_data["v"][pla_idx]
                vx_in = sim_data["vx"][pla_idx]
                vy_in = sim_data["vy"][pla_idx]
                vz_in = sim_data["vz"][pla_idx]
                t_in = sim_data["t_temperature"][pla_idx]

                n_m = pla_ts["n_meas"]
                v_m = pla_ts["v_meas"]
                vx_m = pla_ts["vx_meas"]
                vy_m = pla_ts["vy_meas"]
                vz_m = pla_ts["vz_meas"]
                t_m = pla_ts["t_meas"]

                def _err_stats(true_arr, meas_arr):
                    valid = np.isfinite(true_arr) & np.isfinite(meas_arr) & (true_arr > 0)
                    if not np.any(valid):
                        return np.nan, np.nan, np.nan
                    ratio = meas_arr[valid] / true_arr[valid]
                    mean_ratio = float(np.mean(ratio))
                    rel_rmse = float(np.sqrt(np.mean((ratio - 1.0) ** 2)) * 100.0)
                    within_20 = float(np.mean(np.abs(ratio - 1.0) <= 0.20) * 100.0)
                    return mean_ratio, rel_rmse, within_20

                rn, rmsen, w20n = _err_stats(n_in, n_m)
                rv, rmsev, w20v = _err_stats(v_in, v_m)
                rt, rmset, w20t = _err_stats(t_in, t_m)

                s1, s2, s3, s4 = st.columns(4)
                with s1:
                    st.metric(r"$\langle n_{\mathrm{meas}}/n_{\mathrm{in}} \rangle$", f"{rn:.4f}")
                    st.caption(f"Rel. RMSE: {rmsen:.2f}% | Within ±20%: {w20n:.1f}%")
                with s2:
                    st.metric(r"$\langle |V|_{\mathrm{meas}}/|V|_{\mathrm{in}} \rangle$", f"{rv:.4f}")
                    st.caption(f"Rel. RMSE: {rmsev:.2f}% | Within ±20%: {w20v:.1f}%")
                with s3:
                    st.metric(r"$\langle T_{\mathrm{meas}}/T_{\mathrm{in}} \rangle$", f"{rt:.4f}")
                    st.caption(f"Rel. RMSE: {rmset:.2f}% | Within ±20%: {w20t:.1f}%")
                with s4:
                    st.metric("Median active pixels", f"{int(np.median(pla_ts['n_active_pixels']))}")
                    sat_limit = (pla_cfg["dtau_ms"] * 1e-3) / max(pla_cfg["dead_time_s"], 1e-15) if pla_cfg["enable_deadtime"] and pla_cfg["dead_time_s"] > 0 else np.inf
                    st.caption(f"Peak pixel count: {np.max(pla_ts['max_counts']):.0f}" + (f" (sat: {sat_limit:.0f})" if np.isfinite(sat_limit) else ""))

                # Ground-segment DBM forecast comparison (CME transit time)
                m_true = sim_data["metrics"][pla_idx]
                cme_mask_i = sim_data["cme_mask"][pla_idx]
                if run_cfg["flags"]["flux_rope"].lower() == "y" and np.any(cme_mask_i):
                    v0_m, w_m, tt_m = compute_dbm_forecast(vx_m, cme_mask_i, r_probes[pla_idx], m_true["dbm_gamma"])
                    if np.isfinite(m_true["dbm_tt_hours"]) and m_true["dbm_tt_hours"] > 0.0 and np.isfinite(tt_m):
                        dt_err_min = (tt_m - m_true["dbm_tt_hours"]) * 60.0
                        st.info(
                            rf"**Ground-segment DBM CME forecast comparison (Node {pla_idx+1} $\to$ 1 au):**  "
                            "\n"
                            rf"- **Synthetic input:** $v_0 = {m_true['dbm_v0']:.1f}\ \mathrm{{km\,s}}^{{-1}}$, "
                            rf"$w = {m_true['dbm_w']:.1f}\ \mathrm{{km\,s}}^{{-1}}$ $\rightarrow$ "
                            rf"$t_{{\mathrm{{TT}}}} = {m_true['dbm_tt_hours']:.2f}\ \mathrm{{h}}$  "
                            "\n"
                            rf"- **PLA measured:** $v_0 = {v0_m:.1f}\ \mathrm{{km\,s}}^{{-1}}$, "
                            rf"$w = {w_m:.1f}\ \mathrm{{km\,s}}^{{-1}}$ $\rightarrow$ "
                            rf"$t_{{\mathrm{{TT}}}} = {tt_m:.2f}\ \mathrm{{h}}$ "
                            rf"($\Delta t_{{\mathrm{{TT}}}} = {dt_err_min:+.2f}\ \mathrm{{min}}$)"
                        )

                cb = sim_data["cme_bounds"][pla_idx]
                ht = sim_data["hcs_time"][pla_idx]
                sb = sim_data["sheath_bounds"][pla_idx]

                ptab_v, ptab_n, ptab_t, ptab_vcomp = st.tabs([
                    r"Bulk Speed ($|V|$)",
                    r"Proton Density ($n$)",
                    r"Proton Temperature ($T$)",
                    r"Velocity Components ($V_x, V_y, V_z$)",
                ])

                with ptab_v:
                    fig_pv = plot_pla_timeseries_comparison(
                        time_h, v_in, v_m,
                        rf"Node {pla_idx+1}: Bulk Speed $|V|$ — Synthetic Input vs PLA Measured",
                        r"$|V|\,\,[\mathrm{km\,s}^{-1}]$",
                        cme_bounds=cb, hcs_time=ht, sheath_bounds=sb,
                    )
                    st.pyplot(fig_pv)
                    plt.close(fig_pv)

                with ptab_n:
                    fig_pn = plot_pla_timeseries_comparison(
                        time_h, n_in, n_m,
                        rf"Node {pla_idx+1}: Proton Density $n$ — Synthetic Input vs PLA Measured",
                        r"$n\,\,[\mathrm{cm}^{-3}]$",
                        cme_bounds=cb, hcs_time=ht, sheath_bounds=sb,
                    )
                    st.pyplot(fig_pn)
                    plt.close(fig_pn)

                with ptab_t:
                    fig_pt = plot_pla_timeseries_comparison(
                        time_h, t_in, t_m,
                        rf"Node {pla_idx+1}: Proton Temperature $T$ — Synthetic Input vs PLA Measured",
                        r"$T\,\,[\mathrm{K}]$",
                        is_log=True,
                        cme_bounds=cb, hcs_time=ht, sheath_bounds=sb,
                    )
                    st.pyplot(fig_pt)
                    plt.close(fig_pt)

                with ptab_vcomp:
                    fig_vx = plot_pla_timeseries_comparison(
                        time_h, vx_in, vx_m, r"$V_x$ — Synthetic input vs PLA Measured",
                        r"$V_x\,\,[\mathrm{km\,s}^{-1}]$", show_zero=True,
                        cme_bounds=cb, hcs_time=ht, sheath_bounds=sb,
                    )
                    st.pyplot(fig_vx)
                    plt.close(fig_vx)

                    fig_vy = plot_pla_timeseries_comparison(
                        time_h, vy_in, vy_m, r"$V_y$ — Synthetic vs PLA Measured",
                        r"$V_y\,\,[\mathrm{km\,s}^{-1}]$", show_zero=True,
                        cme_bounds=cb, hcs_time=ht, sheath_bounds=sb,
                    )
                    st.pyplot(fig_vy)
                    plt.close(fig_vy)

                    fig_vz = plot_pla_timeseries_comparison(
                        time_h, vz_in, vz_m, r"$V_z$ — Synthetic vs PLA Measured",
                        r"$V_z\,\,[\mathrm{km\,s}^{-1}]$", show_zero=True,
                        cme_bounds=cb, hcs_time=ht, sheath_bounds=sb,
                    )
                    st.pyplot(fig_vz)
                    plt.close(fig_vz)

                # Export PLA measured vs synthetic time series
                st.markdown("#### Export PLA Measured Plasma Data")
                pla_cols = [
                    time_h, vx_in, vy_in, vz_in, v_in, n_in, t_in,
                    vx_m, vy_m, vz_m, v_m, n_m, t_m,
                ]
                pla_headers = [
                    "Time [h]",
                    "Vx_in [km/s]", "Vy_in [km/s]", "Vz_in [km/s]", "|V|_in [km/s]", "n_in [cm^-3]", "T_in [K]",
                    "Vx_meas [km/s]", "Vy_meas [km/s]", "Vz_meas [km/s]", "|V|_meas [km/s]", "n_meas [cm^-3]", "T_meas [K]",
                ]
                pla_arr = np.column_stack(pla_cols)
                pla_legend = "\n".join(f" {k+1}: {name}" for k, name in enumerate(pla_headers))
                pla_hdr = (
                    f"PLA Transfer Function Output (Synthetic Input vs Measured Moments)\n"
                    f"Node: {pla_idx+1} | r = {r_probes[pla_idx]:.2f} au | lon = {lon_probes[pla_idx]:.2f} deg\n"
                    f"G_U = {pla_cfg['g_factor_u_cm2_sr']:.2e} cm^2 sr | Dtau = {pla_cfg['dtau_ms']} ms | "
                    f"Dead-time = {pla_cfg['dead_time_s']:.1e} s ({'ON' if pla_cfg['enable_deadtime'] else 'OFF'}, {pla_cfg['noise_order']})\n"
                    f"{'-'*60}\nColumns:\n{pla_legend}"
                )
                pla_buf = io.StringIO()
                np.savetxt(pla_buf, pla_arr, fmt="%.6f", header=pla_hdr, comments="# ")
                st.download_button(
                    label="Download PLA input + measured txt (13 columns)",
                    data=pla_buf.getvalue(),
                    file_name=f"PLA_Node_{pla_idx+1}_{r_probes[pla_idx]:.2f}au.txt",
                    mime="text/plain",
                    key="download_pla_btn",
                )
            elif pla_state is not None:
                st.info("Instrument parameters or selected node changed. Click the button above to recompute the full PLA time series.")

        # =======================================================================
        # == TAB 3: MAGNETOMETER (MAG) TRANSFER FUNCTION (VIGIL/Solar Orbiter) ==
        # =======================================================================

        with main_tab_mag:
            st.markdown("### Dual-Sensor Fluxgate Magnetometer (MAG) Transfer Function (Vigil / Solar Orbiter Heritage)")
            st.markdown(
                r"Models outboard (OBS) and inboard (IBS) triaxial fluxgate sensors mounted along a boom "
                r"with a 12-parameter calibration matrix, colored $1/f$ + white noise, thermal offset drift, "
                r"spacecraft dipole/quadrupole disturbances (DC + switching steps + AC tone), ADC quantization/clipping, "
                r"dual-sensor gradiometry (Ness / PiCoG-like), and optional in-flight Davis–Smith / Leinweber offset calibration."
            )

            mag_node_names = [f"Node {i+1} ({r_probes[i]:.2f} au, {lon_probes[i]:.1f}°)" for i in range(num_probes)]
            mag_probe_sel = st.selectbox("Select node for MAG simulation:", mag_node_names, key="mag_probe_sel")
            mag_idx = int(mag_probe_sel.split(" ")[1]) - 1

            dt_sim = float(run_cfg["simulation"]["dt"])
            f_nyq_sim = 0.5 / dt_sim

            preset_name = st.selectbox(
                "Instrument preset:",
                ["Vigil / Solar Orbiter heritage (FGM)", "Low-SWaP SmallSat / AMR (trade-off)", "Custom"],
                index=0,
                key="mag_preset_sel",
            )
            preset_vals = MAG_PRESETS.get(preset_name, default_mag_config())

            with st.expander("Instrument, boom & noise configuration", expanded=True):
                cm1, cm2, cm3 = st.columns(3)
                with cm1:
                    mag_dual = st.checkbox("Dual-sensor configuration (OBS + IBS)", value=True, key="mag_dual")
                    mag_d_obs = st.number_input(
                        r"Outboard sensor distance $d_{\mathrm{OBS}}$ [$\mathrm{m}$]",
                        value=float(preset_vals["d_obs_m"]), min_value=0.5, max_value=20.0, step=0.25,
                        key=f"mag_d_obs_{preset_name}",
                    )
                    mag_d_ibs = st.number_input(
                        r"Inboard sensor distance $d_{\mathrm{IBS}}$ [$\mathrm{m}$]",
                        value=float(min(preset_vals["d_ibs_m"], mag_d_obs - 0.1)),
                        min_value=0.2, max_value=max(mag_d_obs - 0.05, 0.25), step=0.25,
                        disabled=not mag_dual,
                        key=f"mag_d_ibs_{preset_name}",
                    )
                with cm2:
                    mag_noise_pt = st.number_input(
                        r"Noise floor at $1\ \mathrm{Hz}$ [$\mathrm{pT}/\sqrt{\mathrm{Hz}}$]",
                        value=float(preset_vals["noise_floor_1hz_pt"]), min_value=0.0, step=10.0,
                        key=f"mag_noise_{preset_name}",
                    )
                    mag_fc = st.number_input(
                        r"$1/f$ corner frequency $f_c$ [$\mathrm{Hz}$]",
                        value=float(preset_vals["noise_corner_hz"]), min_value=0.0, format="%.3f",
                        key=f"mag_fc_{preset_name}",
                    )
                    mag_alpha = st.slider(
                        r"Flicker spectral index $\alpha$", 0.0, 2.0, float(preset_vals["noise_alpha"]), step=0.1,
                        key=f"mag_alpha_{preset_name}",
                    )
                with cm3:
                    mag_full_scale = st.number_input(
                        r"Full-scale range $\pm B_{\max}$ [$\mathrm{nT}$]",
                        value=float(preset_vals["full_scale_nt"]), min_value=1.0, max_value=65536.0, step=10.0,
                        key=f"mag_fs_{preset_name}",
                    )
                    mag_adc_pt = st.number_input(
                        r"ADC quantization step $\Delta B$ [$\mathrm{pT}$] (0 = off)",
                        value=float(preset_vals["adc_res_pt"]), min_value=0.0, step=2.0,
                        key=f"mag_adc_{preset_name}",
                    )
                    mag_seed = int(st.number_input("MAG RNG seed", value=2026, step=1, key="mag_seed"))

                cl1, cl2 = st.columns([1.0, 1.5])
                with cl1:
                    mag_enable_lpf = st.checkbox(
                        r"Enable anti-aliasing low-pass filter (Butterworth 4th order)", value=False, key="mag_lpf_en"
                    )
                with cl2:
                    mag_lpf_frac = st.slider(
                        rf"LPF cutoff fraction of $f_{{\mathrm{{Nyq}}}}$ ($f_{{\mathrm{{Nyq}}}}={f_nyq_sim:.2e}\ \mathrm{{Hz}}$)",
                        0.10, 0.95, 0.70, step=0.05, disabled=not mag_enable_lpf, key="mag_lpf_frac",
                    )

            with st.expander("Calibration errors (12-parameter model), offset drift & spacecraft disturbances", expanded=False):
                cc1, cc2, cc3 = st.columns(3)
                with cc1:
                    st.markdown("**Static sensor errors (OBS ref.)**")
                    mag_gain_pct = st.number_input(r"Gain error scale $\delta g$ [%]", value=0.50, min_value=0.0, step=0.1, key="mag_gain")
                    mag_mis_deg = st.number_input(r"Misalignment angle [$\mathrm{deg}$]", value=0.50, min_value=0.0, step=0.1, key="mag_mis")
                    mag_nonorth_deg = st.number_input(r"Non-orthogonality angle [$\mathrm{deg}$]", value=0.20, min_value=0.0, step=0.05, key="mag_nonorth")
                    mag_apply_cal = st.checkbox("Apply ground static calibration", value=True, key="mag_apply_cal")
                    mag_cal_res = st.slider(
                        "Uncalibrated static residual fraction", 0.0, 1.0, 0.25, step=0.05,
                        disabled=not mag_apply_cal,
                        help="0 = perfect static knowledge (only drift, SC residual, noise & ADC remain); 1 = uncalibrated.",
                        key="mag_cal_res",
                    )
                with cc2:
                    st.markdown("**Zero offsets & thermal drift**")
                    mag_ox = st.number_input(r"True offset $O_{0x}$ [$\mathrm{nT}$]", value=0.80, step=0.1, key="mag_ox")
                    mag_oy = st.number_input(r"True offset $O_{0y}$ [$\mathrm{nT}$]", value=-0.50, step=0.1, key="mag_oy")
                    mag_oz = st.number_input(r"True offset $O_{0z}$ [$\mathrm{nT}$]", value=0.40, step=0.1, key="mag_oz")
                    mag_drift_sin = st.number_input(r"Orbital sinusoidal drift [$\mathrm{nT}$]", value=0.20, min_value=0.0, step=0.05, key="mag_dsin")
                    mag_drift_rw = st.number_input(r"Random-walk drift RMS [$\mathrm{nT}$]", value=0.10, min_value=0.0, step=0.05, key="mag_drw")
                with cc3:
                    st.markdown(r"**Spacecraft field at $d_{\mathrm{ref}} = 1\ \mathrm{m}$**")
                    mag_sc_dc = st.number_input(r"DC dipole amplitude [$\mathrm{nT}$]", value=80.0, min_value=0.0, step=10.0, key="mag_sc_dc")
                    mag_sc_step = st.number_input(r"Heater/thruster step [$\mathrm{nT}$]", value=120.0, min_value=0.0, step=10.0, key="mag_sc_step")
                    mag_sc_ac = st.number_input(r"AC reaction-wheel tone [$\mathrm{nT}$]", value=60.0, min_value=0.0, step=10.0, key="mag_sc_ac")
                    mag_sc_ac_frac = st.slider(r"AC tone freq. / $f_{\mathrm{Nyq}}$", 0.05, 0.85, 0.25, step=0.05, key="mag_sc_acf")
                    mag_sc_quad = st.slider(r"Quadrupole fraction ($1/d^4$)", 0.0, 0.50, 0.08, step=0.02, key="mag_sc_quad")

            with st.expander("In-flight cleaning (gradiometry & Davis–Smith / Leinweber offset)", expanded=True):
                cg1, cg2, cg3 = st.columns([1.4, 1.0, 1.2])
                with cg1:
                    grad_label = st.radio(
                        "Dual-sensor gradiometry method:",
                        [
                            "Analytical dipole (Ness 1971)",
                            "PiCoG-like max-variance AC (Constantinescu 2020)",
                            "None (OBS only)",
                        ],
                        index=0,
                        disabled=not mag_dual,
                        key="mag_grad_sel",
                    )
                    if "Ness" in grad_label:
                        mag_grad_method = "dipole_ness"
                    elif "PiCoG" in grad_label:
                        mag_grad_method = "picog_ac"
                    else:
                        mag_grad_method = "none"
                with cg2:
                    mag_en_ds = st.checkbox("Enable Davis–Smith / Leinweber offset", value=True, key="mag_en_ds")
                    mag_ds_mask = st.checkbox(
                        "Mask transients (CIR/HCS/CME)", value=True, disabled=not mag_en_ds, key="mag_ds_mask"
                    )
                with cg3:
                    mag_ds_win = st.number_input(
                        r"D-S sub-interval length [$\mathrm{min}$]", value=60.0, min_value=10.0, max_value=360.0, step=10.0,
                        disabled=not mag_en_ds, key="mag_ds_win",
                    )
                    mag_ds_thr = st.slider(
                        r"Alfvénicity threshold $\sigma_{|B|}/\sigma_{\mathbf{B}}$", 0.10, 1.00, 0.35, step=0.05,
                        disabled=not mag_en_ds, key="mag_ds_thr",
                    )

            mag_cfg = {
                "dual_sensor": bool(mag_dual),
                "d_obs_m": float(mag_d_obs),
                "d_ibs_m": float(mag_d_ibs),
                "d_ref_m": 1.0,
                "enable_lpf": bool(mag_enable_lpf),
                "lpf_frac_nyq": float(mag_lpf_frac),
                "noise_floor_1hz_pt": float(mag_noise_pt),
                "noise_corner_hz": float(mag_fc),
                "noise_alpha": float(mag_alpha),
                "full_scale_nt": float(mag_full_scale),
                "adc_res_pt": float(mag_adc_pt),
                "gain_err_pct": float(mag_gain_pct),
                "misalign_deg": float(mag_mis_deg),
                "nonorth_deg": float(mag_nonorth_deg),
                "offset_x_nt": float(mag_ox),
                "offset_y_nt": float(mag_oy),
                "offset_z_nt": float(mag_oz),
                "drift_sin_nt": float(mag_drift_sin),
                "drift_rw_nt": float(mag_drift_rw),
                "apply_ground_cal": bool(mag_apply_cal),
                "cal_residual_frac": float(mag_cal_res),
                "sc_dc_nt": float(mag_sc_dc),
                "sc_step_nt": float(mag_sc_step),
                "sc_ac_nt": float(mag_sc_ac),
                "sc_ac_freq_frac_nyq": float(mag_sc_ac_frac),
                "sc_quad_frac": float(mag_sc_quad),
                "grad_method": mag_grad_method,
                "enable_ds_offset": bool(mag_en_ds),
                "ds_window_min": float(mag_ds_win),
                "ds_alfven_thr": float(mag_ds_thr),
                "ds_mask_transients": bool(mag_ds_mask),
                "mag_seed": mag_seed,
            }

            run_mag_btn = st.button(
                f"Run MAG transfer function on full time series (Node {mag_idx+1}, N = {len(time_h)})",
                type="primary",
                key="run_mag_ts_btn",
            )

            mag_cache_key = (mag_idx, tuple(sorted(mag_cfg.items())))
            if run_mag_btn:
                with st.spinner("Running dual-sensor MAG forward model, gradiometry & in-flight offset calibration..."):
                    t0_mag = time.perf_counter()
                    mag_res = run_mag_timeseries(
                        sim_data["bx"][mag_idx],
                        sim_data["by"][mag_idx],
                        sim_data["bz"][mag_idx],
                        dt_sim,
                        mag_cfg,
                        stationary_mask=sim_data["stationary_mask"][mag_idx],
                    )
                    elapsed_mag = time.perf_counter() - t0_mag
                    st.session_state["mag_results"] = {
                        "key": mag_cache_key,
                        "node_idx": mag_idx,
                        "cfg": mag_cfg,
                        "data": mag_res,
                        "elapsed": elapsed_mag,
                    }

            mag_state = st.session_state.get("mag_results", None)
            if mag_state is not None and mag_state["key"] == mag_cache_key:
                mag_res = mag_state["data"]
                st.success(f"MAG transfer function completed in {mag_state['elapsed']:.2f} s.")

                b_true = mag_res["b_true"]
                b_meas = mag_res["b_meas"]
                b_obs_cal = mag_res["b_obs_cal"]
                b_obs_raw = mag_res["b_obs_raw"]
                b_true_mag = mag_res["b_true_mag"]
                b_meas_mag = mag_res["b_meas_mag"]

                err_vec_final = b_meas - b_true
                err_vec_obs = b_obs_cal - b_true
                err_norm_final = np.linalg.norm(err_vec_final, axis=1)
                err_norm_obs = np.linalg.norm(err_vec_obs, axis=1)

                rmse_obs = float(np.sqrt(np.mean(err_norm_obs ** 2)))
                rmse_final = float(np.sqrt(np.mean(err_norm_final ** 2)))
                supp_db = 20.0 * np.log10(max(rmse_obs, 1e-12) / max(rmse_final, 1e-12)) if rmse_final > 0 else 0.0
                within_05 = float(np.mean(np.all(np.abs(err_vec_final) <= 0.5, axis=1)) * 100.0)
                within_10 = float(np.mean(np.all(np.abs(err_vec_final) <= 1.0, axis=1)) * 100.0)

                k1, k2, k3, k4 = st.columns(4)
                with k1:
                    st.metric(r"Vector RMSE $|\Delta\mathbf{B}|$ [$\mathrm{nT}$]", f"{rmse_final:.4f}")
                    st.caption(f"OBS cal. RMSE: {rmse_obs:.4f} nT ({supp_db:+.1f} dB)")
                with k2:
                    st.metric(r"Within $\pm 0.5\ \mathrm{nT}$ (all 3 axes)", f"{within_05:.1f}%")
                    st.caption(rf"Within $\pm 1.0\ \mathrm{{nT}}$: {within_10:.1f}%")
                with k3:
                    st.metric("OBS / IBS clipped samples", f"{mag_res['sat_obs_count']} / {mag_res['sat_ibs_count']}")
                    g_info = mag_res["grad_info"]
                    if np.isfinite(g_info["alpha_dipole"]):
                        st.caption(rf"$\alpha_{{\mathrm{{dip}}}} = {g_info['alpha_dipole']:.3f}$ (noise $\times {g_info['noise_amp_factor']:.2f}$)")
                    else:
                        st.caption("Single-sensor mode")
                with k4:
                    ds_i = mag_res["ds_info"]
                    if ds_i["status"] == "ok":
                        o_est = mag_res["ds_offset_est"]
                        st.metric("D-S Alfvénic windows", f"{ds_i['n_used']} / {ds_i['n_total']}")
                        st.caption(rf"$\hat{{\mathbf{{O}}}}_{{\mathrm{{DS}}}} = ({o_est[0]:+.2f}, {o_est[1]:+.2f}, {o_est[2]:+.2f})\ \mathrm{{nT}}$")
                    else:
                        st.metric("D-S offset status", ds_i["status"].replace("_", " "))
                        st.caption(f"Alfvénic windows: {ds_i['n_used']} / {ds_i['n_total']}")

                # Space Weather metrics: Bz_min (CME) and HCS crossing timing
                sw_msgs = []
                cb = sim_data["cme_bounds"][mag_idx]
                ht = sim_data["hcs_time"][mag_idx]
                sb = sim_data["sheath_bounds"][mag_idx]

                if run_cfg["flags"]["flux_rope"].lower() == "y" and np.any(sim_data["cme_mask"][mag_idx]):
                    cmask = sim_data["cme_mask"][mag_idx]
                    bz_min_t = float(np.min(b_true[cmask, 2]))
                    bz_min_m = float(np.min(b_meas[cmask, 2]))
                    sw_msgs.append(
                        rf"**CME $B_{{z,\min}}$:** input $= {bz_min_t:+.2f}\ \mathrm{{nT}}$, "
                        rf"measured $= {bz_min_m:+.2f}\ \mathrm{{nT}}$ ($\Delta B_{{z,\min}} = {bz_min_m - bz_min_t:+.3f}\ \mathrm{{nT}}$)"
                    )

                if run_cfg["flags"]["include_hcs"].lower() == "y" and np.isfinite(ht):
                    win_hcs = np.abs(time_h - ht) <= 3.0
                    if np.sum(win_hcs) > 5:
                        zx_t = np.where(np.diff(np.sign(b_true[win_hcs, 0])))[0]
                        zx_m = np.where(np.diff(np.sign(b_meas[win_hcs, 0])))[0]
                        t_win_h = time_h[win_hcs]
                        if len(zx_t) > 0 and len(zx_m) > 0:
                            t_hcs_t = float(t_win_h[zx_t[0]])
                            t_hcs_m = float(t_win_h[zx_m[0]])
                            sw_msgs.append(
                                rf"**HCS $B_x=0$ crossing:** input $= {t_hcs_t:.2f}\ \mathrm{{h}}$, "
                                rf"measured $= {t_hcs_m:.2f}\ \mathrm{{h}}$ ($\Delta t = {(t_hcs_m - t_hcs_t)*60.0:+.1f}\ \mathrm{{min}}$)"
                            )

                if sw_msgs:
                    st.info(" | ".join(sw_msgs))

                if mag_res["grad_info"]["method"] == "picog_ac":
                    pa = mag_res["grad_info"]["picog_alphas"]
                    st.caption(
                        rf"PiCoG-like principal-axis AC gains: $\alpha_1 = {pa[0]:.3f}$, $\alpha_2 = {pa[1]:.3f}$, $\alpha_3 = {pa[2]:.3f}$ "
                        rf"(note: constant DC dipole offsets are handled by the Davis–Smith / Leinweber step)."
                    )

                # --- Diagnostic 1: Trace PSD vs Noise Floor & SNR --- #
                st.markdown("---")
                st.markdown("### 1. Spectral Response: Signal vs Noise Floor & SNR")
                diag_mask_mag = sim_data["stationary_mask"][mag_idx] if run_cfg["flags"].get("stationary_diag_only", True) else None
                fig_mpsd = plot_mag_psd_diagnostic(
                    b_true, b_obs_raw, b_meas, dt_sim, mag_cfg,
                    f_ac_hz=mag_res["f_ac_hz"], mask=diag_mask_mag,
                )
                st.pyplot(fig_mpsd)
                plt.close(fig_mpsd)

                # --- Diagnostic 2: Dual-Sensor Gradiometry & Boom Trade-off --- #
                st.markdown("### 2. Dual-Sensor Gradiometry & Boom Length Attenuation")
                fig_mgrad = plot_mag_gradiometry_diagnostic(time_h, mag_res)
                st.pyplot(fig_mgrad)
                plt.close(fig_mgrad)

                # --- Diagnostic 3: Measured Time Series vs Synthetic Input --- #
                st.markdown("### 3. Measured Magnetic Field vs Synthetic Input")
                mtab_x, mtab_y, mtab_z, mtab_mag, mtab_turb = st.tabs([
                    r"$B_x$", r"$B_y$", r"$B_z$", r"$|B|$", r"Turbulence Impact ($C_B$ & Flatness)"
                ])
                with mtab_x:
                    fig_mx = plot_mag_timeseries_comparison(
                        time_h, b_true[:, 0], b_meas[:, 0],
                        rf"Node {mag_idx+1}: $B_x$ — Synthetic Input vs MAG Measured",
                        r"$B_x\,\,[\mathrm{nT}]$", cme_bounds=cb, hcs_time=ht, sheath_bounds=sb,
                    )
                    st.pyplot(fig_mx)
                    plt.close(fig_mx)
                with mtab_y:
                    fig_my = plot_mag_timeseries_comparison(
                        time_h, b_true[:, 1], b_meas[:, 1],
                        rf"Node {mag_idx+1}: $B_y$ — Synthetic Input vs MAG Measured",
                        r"$B_y\,\,[\mathrm{nT}]$", cme_bounds=cb, hcs_time=ht, sheath_bounds=sb,
                    )
                    st.pyplot(fig_my)
                    plt.close(fig_my)
                with mtab_z:
                    fig_mz = plot_mag_timeseries_comparison(
                        time_h, b_true[:, 2], b_meas[:, 2],
                        rf"Node {mag_idx+1}: $B_z$ — Synthetic Input vs MAG Measured",
                        r"$B_z\,\,[\mathrm{nT}]$", cme_bounds=cb, hcs_time=ht, sheath_bounds=sb,
                    )
                    st.pyplot(fig_mz)
                    plt.close(fig_mz)
                with mtab_mag:
                    fig_mm = plot_mag_timeseries_comparison(
                        time_h, b_true_mag, b_meas_mag,
                        rf"Node {mag_idx+1}: $|B|$ — Synthetic Input vs MAG Measured",
                        r"$|B|\,\,[\mathrm{nT}]$", show_zero=False, cme_bounds=cb, hcs_time=ht, sheath_bounds=sb,
                    )
                    st.pyplot(fig_mm)
                    plt.close(fig_mm)
                with mtab_turb:
                    tau_steps_mag = np.maximum(1, np.rint(taus * 60.0 / dt_sim).astype(int))
                    fig_mt, cb_t_v, cb_m_v, fl_t_v, fl_m_v = plot_mag_turbulence_impact(
                        b_true, b_true_mag, b_meas, b_meas_mag,
                        dt_sim, run_cfg["simulation"]["t_break"], tau_steps_mag, mask=diag_mask_mag,
                    )
                    st.pyplot(fig_mt)
                    plt.close(fig_mt)
                    f1_t = fl_t_v[0] if len(fl_t_v) > 0 and np.isfinite(fl_t_v[0]) else np.nan
                    f1_m = fl_m_v[0] if len(fl_m_v) > 0 and np.isfinite(fl_m_v[0]) else np.nan
                    st.caption(
                        rf"Integrated $C_B$: input $= {cb_t_v:.3f}$ vs measured $= {cb_m_v:.3f}$ | "
                        rf"Smallest-scale flatness $\mathcal{{F}}(\Delta t)$: input $= {f1_t:.2f}$ vs measured $= {f1_m:.2f}$."
                    )

                # Export MAG data
                st.markdown("#### Export MAG Measured Magnetic Field Data")
                mag_cols = [
                    time_h,
                    b_true[:, 0], b_true[:, 1], b_true[:, 2], b_true_mag,
                    b_obs_cal[:, 0], b_obs_cal[:, 1], b_obs_cal[:, 2], mag_res["b_obs_cal_mag"],
                    b_meas[:, 0], b_meas[:, 1], b_meas[:, 2], b_meas_mag,
                ]
                mag_headers = [
                    "Time [h]",
                    "Bx_in [nT]", "By_in [nT]", "Bz_in [nT]", "|B|_in [nT]",
                    "Bx_OBS_cal [nT]", "By_OBS_cal [nT]", "Bz_OBS_cal [nT]", "|B|_OBS_cal [nT]",
                    "Bx_meas [nT]", "By_meas [nT]", "Bz_meas [nT]", "|B|_meas [nT]",
                ]
                mag_arr = np.column_stack(mag_cols)
                mag_legend = "\n".join(f" {k+1}: {name}" for k, name in enumerate(mag_headers))
                mag_hdr = (
                    f"MAG Transfer Function Output (Vigil / Solar Orbiter Dual-Sensor)\n"
                    f"Node: {mag_idx+1} | r = {r_probes[mag_idx]:.2f} au | lon = {lon_probes[mag_idx]:.2f} deg\n"
                    f"Dual-sensor: {mag_cfg['dual_sensor']} | d_OBS = {mag_cfg['d_obs_m']} m | d_IBS = {mag_cfg['d_ibs_m']} m | "
                    f"Grad: {mag_cfg['grad_method']} | D-S offset: {mag_cfg['enable_ds_offset']}\n"
                    f"Noise@1Hz = {mag_cfg['noise_floor_1hz_pt']} pT/sqrt(Hz) | ADC = {mag_cfg['adc_res_pt']} pT | Range = +/-{mag_cfg['full_scale_nt']} nT\n"
                    f"{'-'*60}\nColumns:\n{mag_legend}"
                )
                mag_buf = io.StringIO()
                np.savetxt(mag_buf, mag_arr, fmt="%.6f", header=mag_hdr, comments="# ")
                st.download_button(
                    label="Download MAG input + OBS + measured txt (13 columns)",
                    data=mag_buf.getvalue(),
                    file_name=f"MAG_Node_{mag_idx+1}_{r_probes[mag_idx]:.2f}au.txt",
                    mime="text/plain",
                    key="download_mag_btn",
                )
            elif mag_state is not None:
                st.info("Instrument parameters or selected node changed. Click the button above to recompute the full MAG time series.")


        # ====================================================================
        # == TAB 4: RADIATION MONITOR (RML-RAD, REMRED Ltd) TRANSFER ENGINE ==
        # ====================================================================

        with main_tab_rad:
            st.markdown("### RML-RAD Silicon-Telescope Radiation Monitor (REMRED Ltd) Transfer Function")
            st.markdown(
                r"Models proton observations across the 11 RML-RAD quasi-logarithmic proton channels "
                r"($3\text{–}500\ \mathrm{MeV}$ in 10 differential bins + 1 integral channel $>500\ \mathrm{MeV}$, "
                r"$60^\circ$ FoV half-angle, $\pi\ \mathrm{sr}$, $0\text{–}50{,}000\ \mathrm{cps}$ with $<10\%$ dead time). "
                r"Folds the continuous synthetic spectrum $j_{\mathrm{true}}(E, t)$ through channel response curves $G_k(E)$, "
                r"applies irreversible Poisson counting noise and shared detector dead time, and recovers measured fluxes "
                r"via Bow-Tie effective calibration factors $(G\Delta E)_{\mathrm{eff},k}$."
            )

            rad_node_names = [f"Node {i+1} ({r_probes[i]:.2f} au, {lon_probes[i]:.1f}°)" for i in range(num_probes)]
            rad_probe_sel = st.selectbox("Select node for RML-RAD simulation:", rad_node_names, key="rad_probe_sel")
            rad_idx = int(rad_probe_sel.split(" ")[1]) - 1
            dt_sim_rad = float(run_cfg["simulation"]["dt"])
            time_sec_rad = time_h * 3600.0

            rad_preset_name = st.selectbox(
                "RML-RAD instrument preset:",
                list(RML_RAD_PRESETS.keys()) + ["Custom"],
                index=0,
                key="rad_preset_sel",
            )
            rp_vals = RML_RAD_PRESETS.get(rad_preset_name, default_rad_config())

            with st.expander("RML-RAD instrument configuration (PRO2021-RR-PQA-DS-2001 defaults)", expanded=True):
                cr1, cr2, cr3 = st.columns(3)
                with cr1:
                    rad_g_le = st.number_input(
                        r"Low-E telescope $G_{\mathrm{LE}}$ [$\mathrm{cm}^2\,\mathrm{sr}$]",
                        value=float(rp_vals["g_le_cm2_sr"]), min_value=0.005, max_value=5.0, step=0.02, format="%.3f",
                        key=f"rad_gle_{rad_preset_name}",
                    )
                    rad_g_he = st.number_input(
                        r"High-E stack $G_{\mathrm{HE}}$ [$\mathrm{cm}^2\,\mathrm{sr}$]",
                        value=float(rp_vals["g_he_cm2_sr"]), min_value=0.1, max_value=20.0, step=0.5, format="%.2f",
                        key=f"rad_ghe_{rad_preset_name}",
                    )
                    rad_bg_cps = st.number_input(
                        r"Instrumental background rate $R_{\mathrm{bg}}$ [$\mathrm{cps/ch}$]",
                        value=float(rp_vals["bg_cps"]), min_value=0.0, max_value=10.0, step=0.01, format="%.3f",
                        key=f"rad_bg_{rad_preset_name}",
                    )
                with cr2:
                    rad_eres_pct = st.slider(
                        r"Silicon $\Delta E/E$ energy resolution $\sigma_E/E$ [%]",
                        2.0, 20.0, float(rp_vals["e_res_pct"]), step=1.0,
                        key=f"rad_eres_{rad_preset_name}",
                    )
                    rad_leak_pct = st.slider(
                        r"Out-of-band side-penetration leakage [%]",
                        0.0, 2.0, float(rp_vals["leak_pct"]), step=0.05,
                        key=f"rad_leak_{rad_preset_name}",
                    )
                    rad_cad_mult = st.selectbox(
                        rf"Spectral cadence ($\times \Delta t = {dt_sim_rad:.0f}\ \mathrm{{s}}$; spec 10-600 s)",
                        [1, 2, 5, 10],
                        index=0,
                        format_func=lambda m: f"{m * dt_sim_rad:.0f} s ({m}x)",
                        key="rad_cad_mult",
                    )
                with cr3:
                    rad_en_dt = st.checkbox("Enable shared telescope dead-time saturation", value=True, key="rad_en_dt")
                    rad_td_us = st.number_input(
                        r"Electronic dead time $t_d$ [$\mu\mathrm{s}$]",
                        value=float(rp_vals["dead_time_us"]), min_value=0.0, max_value=50.0, step=0.5,
                        disabled=not rad_en_dt,
                        key=f"rad_td_{rad_preset_name}",
                    )
                    rad_seed = int(st.number_input("RML-RAD Poisson RNG seed", value=2027, step=1, key="rad_seed"))

                rad_order_label = st.radio(
                    "Counting noise & dead-time order:",
                    [
                        "Poisson -> Dead-time (updated physical order)",
                        "Dead-time -> Poisson (classic model)",
                    ],
                    index=0,
                    disabled=not rad_en_dt,
                    horizontal=True,
                    key="rad_order_sel",
                )
                rad_order = "poisson_then_deadtime" if "Poisson ->" in rad_order_label else "deadtime_then_poisson"

            rad_cfg = {
                "g_le_cm2_sr": float(rad_g_le),
                "g_he_cm2_sr": float(rad_g_he),
                "e_res_pct": float(rad_eres_pct),
                "leak_pct": float(rad_leak_pct),
                "enable_deadtime": bool(rad_en_dt),
                "dead_time_us": float(rad_td_us),
                "noise_order": rad_order,
                "bg_cps": float(rad_bg_cps),
                "cadence_mult": int(rad_cad_mult),
                "rad_seed": rad_seed,
            }

            rad_resp = build_rml_rad_response(rad_cfg)

            # --- Part A: Response Matrix G_k(E) & Bow-Tie Calibration --- #
            st.markdown("---")
            st.markdown("### 1. Channel Response Matrix $G_k(E)$ & Bow-Tie Calibration")

            bt_ch_names = [ch[0] for ch in RML_PROTON_CHANNELS[:10]]
            bt_sel = st.selectbox("Select differential channel for Bow-Tie inspection:", bt_ch_names, index=2, key="rad_bt_ch")
            bt_idx = bt_ch_names.index(bt_sel)

            fig_rbt = plot_rml_response_and_bowtie(rad_resp, ch_idx=bt_idx)
            st.pyplot(fig_rbt)
            plt.close(fig_rbt)

            # --- Part B: Interactive Instantaneous Spectrum --- #
            st.markdown("---")
            st.markdown("### 2. Instantaneous Proton Spectrum (Synthetic Input vs RML-RAD Measured)")

            n_pts_rad = len(time_h)
            rad_snap_idx = st.slider(
                "Select timestamp to inspect proton energy spectrum (sample index):",
                0, n_pts_rad - 1, n_pts_rad // 2,
                key="rad_snap_idx",
            )
            t_snap_rad_s = float(time_sec_rad[rad_snap_idx])
            t_snap_rad_h = float(time_h[rad_snap_idx])
            dt_acc_snap = dt_sim_rad * int(rad_cad_mult)
            snap_rad_rng = np.random.default_rng(rad_seed + rad_snap_idx)
            rad_snap = simulate_rml_rad_single_step(
                t_snap_rad_s, sim_data["ep_meta"][rad_idx], run_cfg, rad_cfg,
                resp=rad_resp, dt_acc_s=dt_acc_snap, rng=snap_rad_rng,
            )

            rm1, rm2, rm3, rm4 = st.columns(4)
            with rm1:
                st.metric("Timestamp", f"{t_snap_rad_h:.2f} h")
                st.caption(f"Integration: {dt_acc_snap:.0f} s")
            with rm2:
                st.metric("Total count rate", f"{rad_snap['r_tot_cps']:.1f} cps")
                st.caption("RML-RAD spec: <50,000 cps")
            with rm3:
                st.metric("Dead-time loss", f"{100.0 * rad_snap['dt_frac']:.2f}%")
                st.caption("RML-RAD spec: <10%")
            with rm4:
                st.metric(r"P11 ($>500\ \mathrm{MeV}$) [pfu]", f"{rad_snap['j_meas'][10]:.3f}")
                st.caption(f"Input: {rad_snap['j_true_at_eff'][10]:.3f} pfu")

            fig_rspec = plot_rml_snapshot_spectrum(
                rad_snap, rad_resp,
                title_prefix=rf"Node {rad_idx+1} at $t = {t_snap_rad_h:.2f}\ \mathrm{{h}}$ ($\Delta t = {dt_acc_snap:.0f}\ \mathrm{{s}}$)",
            )
            st.pyplot(fig_rspec)
            plt.close(fig_rspec)

            # --- Part C: Full Time-Series Transfer Function --- #
            st.markdown("---")
            st.markdown("### 3. Full Time-Series Transfer Function (Synthetic Input vs RML-RAD Measured)")

            run_rad_btn = st.button(
                f"Run RML-RAD transfer function on full time series (Node {rad_idx+1}, N = {n_pts_rad // int(rad_cad_mult)})",
                type="primary",
                key="run_rad_ts_btn",
            )

            rad_cache_key = (rad_idx, tuple(sorted(rad_cfg.items())))
            if run_rad_btn:
                with st.spinner("Folding proton spectra through RML-RAD G_k(E), Poisson noise, dead-time & Bow-Tie inversion..."):
                    t0_rad = time.perf_counter()
                    rad_ts = run_rml_rad_timeseries(
                        time_sec_rad, sim_data["ep_meta"][rad_idx], run_cfg, rad_cfg
                    )
                    elapsed_rad = time.perf_counter() - t0_rad
                    st.session_state["rad_results"] = {
                        "key": rad_cache_key,
                        "node_idx": rad_idx,
                        "cfg": rad_cfg,
                        "data": rad_ts,
                        "elapsed": elapsed_rad,
                    }

            rad_state = st.session_state.get("rad_results", None)
            if rad_state is not None and rad_state["key"] == rad_cache_key:
                rad_ts = rad_state["data"]
                st.success(f"RML-RAD transfer function completed in {rad_state['elapsed']:.2f} s.")

                t_rad_h = rad_ts["time_h"]
                j_t = rad_ts["j_true_ch"]
                j_m = rad_ts["j_meas_ch"]
                pfu10_t = rad_ts["pfu10_true"]
                pfu10_m = rad_ts["pfu10_meas"]
                pfu100_t = rad_ts["pfu100_true"]
                pfu100_m = rad_ts["pfu100_meas"]

                peak_cps = float(np.max(rad_ts["r_tot_cps"]))
                peak_dt_pct = float(100.0 * np.max(rad_ts["dt_frac"]))
                pk10_t = float(np.max(pfu10_t))
                pk10_m = float(np.max(pfu10_m))

                # Summary metrics
                rk1, rk2, rk3, rk4 = st.columns(4)
                with rk1:
                    st.metric("Peak count rate", f"{peak_cps:,.1f} cps")
                    st.caption(f"Peak dead-time: {peak_dt_pct:.2f}% (spec <10% @ 50k)")
                with rk2:
                    st.metric(r"Peak $>10\ \mathrm{MeV}$ (Meas / In)", f"{pk10_m:.1f} / {pk10_t:.1f} pfu")
                    st.caption(f"NOAA scale: {noaa_s_scale(pk10_m)} vs {noaa_s_scale(pk10_t)}")
                with rk3:
                    # Relative RMSE on >10 MeV integral flux where signal is significant (>0.1 pfu)
                    m_sig = pfu10_t > 0.1
                    if np.any(m_sig):
                        rmse_10 = float(np.sqrt(np.mean((pfu10_m[m_sig] / pfu10_t[m_sig] - 1.0) ** 2)) * 100.0)
                    else:
                        rmse_10 = np.nan
                    st.metric(r"$>10\ \mathrm{MeV}$ Rel. RMSE", f"{rmse_10:.2f}%" if np.isfinite(rmse_10) else "N/A")
                    st.caption(f"Peak >100 MeV: {np.max(pfu100_m):.2f} / {np.max(pfu100_t):.2f} pfu")
                with rk4:
                    # Check S1 (10 pfu) alert crossing timing error
                    idx_s1_t = np.where(pfu10_t >= 10.0)[0]
                    idx_s1_m = np.where(pfu10_m >= 10.0)[0]
                    if len(idx_s1_t) > 0 and len(idx_s1_m) > 0:
                        dt_s1_min = float((t_rad_h[idx_s1_m[0]] - t_rad_h[idx_s1_t[0]]) * 60.0)
                        st.metric("NOAA S1 alert timing error", f"{dt_s1_min:+.1f} min")
                        st.caption(f"S1 onset: {t_rad_h[idx_s1_m[0]]:.2f} h (in: {t_rad_h[idx_s1_t[0]]:.2f} h)")
                    else:
                        st.metric("NOAA S1 threshold", "Not exceeded")
                        st.caption("Quiet / sub-S1 regime")

                cb = sim_data["cme_bounds"][rad_idx]
                ht = sim_data["hcs_time"][rad_idx]
                sb = sim_data["sheath_bounds"][rad_idx]

                rtab_spec, rtab_mc, rtab_gcr, rtab_noaa, rtab_cnt = st.tabs([
                    "2D Dynamic Spectrogram",
                    "Multi-Channel & Single-Channel Fluxes",
                    "GCR & Forbush Decrease (>500 MeV)",
                    "NOAA Integral Fluxes (>10 & >100 MeV)",
                    "Count Rate & Dead Time",
                ])

                with rtab_spec:
                    fig_rsg = plot_rml_dynamic_spectrogram(
                        t_rad_h, j_t, j_m, cme_bounds=cb, hcs_time=ht, sheath_bounds=sb
                    )
                    st.pyplot(fig_rsg)
                    plt.close(fig_rsg)

                with rtab_mc:
                    fig_rmc = plot_rml_multichannel_overview(
                        t_rad_h, j_t, j_meas_ch=j_m, cme_bounds=cb, hcs_time=ht, sheath_bounds=sb,
                        title=rf"Node {rad_idx+1}: Proton Differential Fluxes (P1-P10; dashed = input, solid = RML-RAD)",
                    )
                    st.pyplot(fig_rmc)
                    plt.close(fig_rmc)

                    ch_names_all = [ch[0] for ch in RML_PROTON_CHANNELS]
                    ch_sel_cmp = st.selectbox("Inspect individual channel comparison:", ch_names_all, index=2, key="rad_ch_cmp")
                    k_cmp = ch_names_all.index(ch_sel_cmp)
                    ylbl_k = r"$J\,\,[\mathrm{cm}^{-2}\,\mathrm{s}^{-1}\,\mathrm{sr}^{-1}]$" if RML_PROTON_CHANNELS[k_cmp][4] else r"$j\,\,[\mathrm{cm}^{-2}\,\mathrm{s}^{-1}\,\mathrm{sr}^{-1}\,\mathrm{MeV}^{-1}]$"
                    fig_rch = plot_pla_timeseries_comparison(
                        t_rad_h, j_t[k_cmp], np.where(j_m[k_cmp] > 0.0, j_m[k_cmp], np.nan),
                        rf"Node {rad_idx+1}: {ch_sel_cmp} - Synthetic Input vs RML-RAD Measured",
                        ylbl_k, is_log=True, cme_bounds=cb, hcs_time=ht, sheath_bounds=sb,
                    )
                    st.pyplot(fig_rch)
                    plt.close(fig_rch)

                with rtab_gcr:
                    fig_rfd, mod_t_fd, mod_m_1h = plot_rml_gcr_forbush(
                        t_rad_h, j_t[10], j_m[10], rad_ts["dt_acc_s"],
                        cme_bounds=cb, hcs_time=ht, sheath_bounds=sb,
                        title=rf"Node {rad_idx+1}: GCR Modulation & Forbush Decrease (P11: $>500\ \mathrm{{MeV}}$)",
                    )
                    st.pyplot(fig_rfd)
                    plt.close(fig_rfd)
                    st.caption(
                        rf"Peak GCR depression (P11 $>500\ \mathrm{{MeV}}$): input $= {np.min(mod_t_fd):+.2f}\%$ vs "
                        rf"RML-RAD 1-h mean $= {np.min(mod_m_1h):+.2f}\%$."
                    )

                with rtab_noaa:
                    fig_rno = plot_rml_noaa_integral(
                        t_rad_h, pfu10_t, pfu10_m, pfu100_t, pfu100_m,
                        cme_bounds=cb, hcs_time=ht, sheath_bounds=sb,
                    )
                    st.pyplot(fig_rno)
                    plt.close(fig_rno)

                with rtab_cnt:
                    fig_rcnt = plot_rml_countrate_deadtime(
                        t_rad_h, rad_ts["r_tot_cps"], rad_ts["dt_frac"],
                        cme_bounds=cb, sheath_bounds=sb,
                    )
                    st.pyplot(fig_rcnt)
                    plt.close(fig_rcnt)

                # Export RML-RAD data
                st.markdown("#### Export RML-RAD Measured Energetic Proton Data")
                rad_cols = [t_rad_h]
                rad_headers = ["Time [h]"]
                for k_e, (ch_lbl, _, _, _, is_int) in enumerate(RML_PROTON_CHANNELS):
                    u_str = "pfu" if is_int else "cm^-2 s^-1 sr^-1 MeV^-1"
                    rad_cols.append(j_t[k_e])
                    rad_headers.append(f"{ch_lbl}_in [{u_str}]")
                for k_e, (ch_lbl, _, _, _, is_int) in enumerate(RML_PROTON_CHANNELS):
                    u_str = "pfu" if is_int else "cm^-2 s^-1 sr^-1 MeV^-1"
                    rad_cols.append(j_m[k_e])
                    rad_headers.append(f"{ch_lbl}_meas [{u_str}]")
                rad_cols.extend([pfu10_t, pfu10_m, pfu100_t, pfu100_m, rad_ts["r_tot_cps"], 100.0 * rad_ts["dt_frac"]])
                rad_headers.extend([
                    "J(>10MeV)_in [pfu]", "J(>10MeV)_meas [pfu]",
                    "J(>100MeV)_in [pfu]", "J(>100MeV)_meas [pfu]",
                    "Total_Count_Rate [cps]", "Dead_Time [%]",
                ])
                rad_arr = np.column_stack(rad_cols)
                rad_legend = "\n".join(f" {k+1}: {name}" for k, name in enumerate(rad_headers))
                rad_hdr = (
                    f"RML-RAD Transfer Function Output (REMRED Ltd 11 Proton Channels)\n"
                    f"Node: {rad_idx+1} | r = {r_probes[rad_idx]:.2f} au | lon = {lon_probes[rad_idx]:.2f} deg\n"
                    f"G_LE = {rad_cfg['g_le_cm2_sr']} cm^2 sr | G_HE = {rad_cfg['g_he_cm2_sr']} cm^2 sr | "
                    f"Dead-time = {rad_cfg['dead_time_us']} us ({'ON' if rad_cfg['enable_deadtime'] else 'OFF'}, {rad_cfg['noise_order']}) | "
                    f"Cadence = {rad_ts['dt_acc_s']:.0f} s\n"
                    f"{'-'*60}\nColumns:\n{rad_legend}"
                )
                rad_buf = io.StringIO()
                np.savetxt(rad_buf, rad_arr, fmt="%.6e", header=rad_hdr, comments="# ")
                st.download_button(
                    label=f"Download RML-RAD input + measured txt ({rad_arr.shape[1]} columns)",
                    data=rad_buf.getvalue(),
                    file_name=f"RML_RAD_Node_{rad_idx+1}_{r_probes[rad_idx]:.2f}au.txt",
                    mime="text/plain",
                    key="download_rad_btn",
                )
            elif rad_state is not None:
                st.info("Instrument parameters or selected node changed. Click the button above to recompute the full RML-RAD time series.")

if __name__ == "__main__":
    main()
