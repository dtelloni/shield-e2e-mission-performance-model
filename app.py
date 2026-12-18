import io
import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import scipy.special as sp
import scipy.signal as signal
from scipy.optimize import fsolve

# Physical constants (SI and heliospheric units)
MU_0 = 4.0 * np.pi * 1e-7          # Vacuum permeability [H m^-1]
K_B = 1.380649e-23                 # Boltzmann constant [J K^-1]
M_P = 1.67262192369e-27            # Proton mass [kg]
Q_E = 1.602176634e-19              # Elementary charge [C = J eV^-1]
AU_TO_KM = 1.495978707e8           # Astronomical unit [km]
OMEGA_SUN_SYN = 2.665e-6           # Synodic solar rotation rate [rad s^-1]

# Unit conversion factors: B [nT] / sqrt(n [cm^-3]) -> v_A [km s^-1], and proton beta
ALFVEN_CONV = 1e-12 / np.sqrt(MU_0 * M_P * 1e6)
BETA_CONV = (2.0 * MU_0 * K_B * 1e6) / 1e-18

# Default 9-node ecliptic constellation used when no external orbit file is present
DEFAULT_R_AU = [1.12, 1.10, 1.03, 0.93, 0.85, 0.85, 0.93, 1.03, 1.10]
DEFAULT_LON_DEG = [0.00, 350.82, 344.62, 344.71, 353.34, 6.66, 15.29, 15.38, 9.18]


# ===================================
# == 1. TURBULENCE & MATH ROUTINES ==
# ===================================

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

    if has_cme:
        cme_cfg = cfg["cme"]
        sheath_ip = float(
            cme_cfg["sheath_lambda2"] if cascade_model == "lognormal" else cme_cfg["sheath_p_param"]
        )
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

            beta_0_i = BETA_CONV * (n_profile_i * t_profile_i) / (b0_mag_i ** 2 + 1e-12)
            t_hps_factor = np.maximum(1.0 - delta_hps * hps_gauss, 0.05)

            t_profile_i = t_profile_i * t_hps_factor
            n_profile_i = n_profile_i * (1.0 / t_hps_factor) * (
                1.0 + (1.0 - pi_hcs_i ** 2) / np.maximum(beta_0_i, 1e-6)
            )

            zero_x = np.where(np.diff(np.sign(pi_hcs_i)))[0]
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

        # Transverse velocity fluctuations coupled in Alfven units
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
        out_lists["metrics"].append(metrics_i)

    ragged_keys = {
        "psd_freqs", "comp_freqs", "psd_com_b", "psd_dir_b", "psd_dir_v", "psd_rho", "psd_t",
        "mag_comp", "y_ref_b_53", "y_ref_b_1", "y_ref_v_53", "y_ref_v_1",
        "y_ref_rho_53", "y_ref_rho_1", "y_ref_t_53", "y_ref_t_1", "metrics",
    }
    sim_data = {
        k: (out_lists[k] if k in ragged_keys else np.array(out_lists[k]))
        for k in keys_list
    }
    sim_data["corr_matrix"] = corr_matrix
    sim_data["delta_t_adv_sec"] = delta_t_adv_sec
    sim_data["delta_t_corot_sec"] = delta_t_corot_sec
    sim_data["q_values"] = q_values
    sim_data["zeta_q_theory"] = zeta_q_theory

    return time_hours, tau_minutes, master_seed, sim_data


# ===============================================
# == 2B. PLASMA ANALYZER (PLA) TRANSFER ENGINE ==
# ===============================================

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

    # Elevation (Theta) and Azimuth (Phi) grids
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


# ===========================================================
# == 2C. DUAL-SENSOR MAGNETOMETER (MAG) TRANSFER ENGINE    ==
# ===========================================================

MAG_PRESETS = {
    "Vigil MAG Baseline (7 m boom, FGM 10 pT/sqrt(Hz))": {
        "boom_len_m": 7.0,
        "ibs_frac": 0.70,
        "asd_1hz_pt": 10.0,
        "f_corner_hz": 0.10,
        "flicker_alpha": 1.0,
        "range_nt": 256.0,
        "adc_res_pt": 8.0,
        "enable_lpf": True,
        "lpf_cutoff_frac": 0.85,
        "gain_err_pct": 0.20,
        "align_err_deg": 0.25,
        "offset_err_nt": 0.30,
        "drift_amp_nt": 0.15,
        "sc_dc_1m_nt": 60.0,
        "sc_ac_1m_nt": 40.0,
        "quad_mismatch_pct": 5.0,
        "gradiometer_mode": "Geometric dipole (Ness et al., 1971)",
        "enable_leinweber": True,
    },
    "SHIELD SmallSat FGM (2 m boom, FGM 15 pT/sqrt(Hz))": {
        "boom_len_m": 2.0,
        "ibs_frac": 0.60,
        "asd_1hz_pt": 15.0,
        "f_corner_hz": 0.15,
        "flicker_alpha": 1.0,
        "range_nt": 256.0,
        "adc_res_pt": 10.0,
        "enable_lpf": True,
        "lpf_cutoff_frac": 0.85,
        "gain_err_pct": 0.40,
        "align_err_deg": 0.50,
        "offset_err_nt": 0.40,
        "drift_amp_nt": 0.25,
        "sc_dc_1m_nt": 45.0,
        "sc_ac_1m_nt": 35.0,
        "quad_mismatch_pct": 10.0,
        "gradiometer_mode": "Adaptive variance-min (PiCoG-style)",
        "enable_leinweber": True,
    },
    "SHIELD Low-SWaP Mini-MAG / AMR (1.5 m boom, 200 pT/sqrt(Hz))": {
        "boom_len_m": 1.5,
        "ibs_frac": 0.55,
        "asd_1hz_pt": 200.0,
        "f_corner_hz": 0.30,
        "flicker_alpha": 1.2,
        "range_nt": 200.0,
        "adc_res_pt": 50.0,
        "enable_lpf": True,
        "lpf_cutoff_frac": 0.80,
        "gain_err_pct": 1.00,
        "align_err_deg": 1.00,
        "offset_err_nt": 0.80,
        "drift_amp_nt": 0.50,
        "sc_dc_1m_nt": 40.0,
        "sc_ac_1m_nt": 30.0,
        "quad_mismatch_pct": 15.0,
        "gradiometer_mode": "Adaptive variance-min (PiCoG-style)",
        "enable_leinweber": True,
    },
}


def _euler_rotation_matrix(rx_deg, ry_deg, rz_deg):
    """Small/arbitrary 3D Euler rotation matrix R_z(rz) @ R_y(ry) @ R_x(rx)."""
    ax, ay, az = np.radians([rx_deg, ry_deg, rz_deg])
    cx, sx = np.cos(ax), np.sin(ax)
    cy, sy = np.cos(ay), np.sin(ay)
    cz, sz = np.cos(az), np.sin(az)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def _sensor_matrix(gains, rot_deg, nonorth_deg):
    """Builds 3x3 fluxgate sensitivity matrix M = diag(gains) @ U(nonorth) @ R(rot)."""
    e12, e13, e23 = np.radians(nonorth_deg)
    u_mat = np.array([
        [1.0, np.sin(e12), np.sin(e13)],
        [0.0, np.cos(e12), np.sin(e23)],
        [0.0, 0.0, np.sqrt(max(1.0 - np.sin(e13) ** 2 - np.sin(e23) ** 2, 1e-6))],
    ])
    row_norms = np.linalg.norm(u_mat, axis=1, keepdims=True)
    u_mat = u_mat / np.maximum(row_norms, 1e-12)
    r_mat = _euler_rotation_matrix(rot_deg[0], rot_deg[1], rot_deg[2])
    return np.diag(gains) @ u_mat @ r_mat


def _fgm_noise_psd_model(freqs_hz, asd_1hz_pt, f_corner_hz, alpha):
    """One-sided per-axis fluxgate noise PSD S_eta(f) [nT^2 Hz^-1] (white + 1/f^alpha)."""
    freqs = np.asarray(freqs_hz, dtype=float)
    asd_1hz_nt = float(asd_1hz_pt) * 1e-3
    if asd_1hz_nt <= 0.0:
        return np.zeros_like(freqs)
    fc = max(float(f_corner_hz), 0.0)
    alp = max(float(alpha), 0.0)
    s0 = (asd_1hz_nt ** 2) / (1.0 + (fc / 1.0) ** alp) if fc > 0.0 else (asd_1hz_nt ** 2)
    out = np.zeros_like(freqs)
    pos = freqs > 0.0
    if fc > 0.0:
        out[pos] = s0 * (1.0 + (fc / freqs[pos]) ** alp)
    else:
        out[pos] = s0
    return out


def _generate_fgm_noise_3axis(n_points, dt, asd_1hz_pt, f_corner_hz, alpha, rng):
    """Synthesizes 3 independent axes of stationary white + 1/f^alpha fluxgate noise [nT]."""
    if float(asd_1hz_pt) <= 0.0:
        return np.zeros((3, n_points), dtype=float)

    min_buf = max(2 * n_points, 1024)
    n_buf = 1 << (min_buf - 1).bit_length()
    rfreqs = np.fft.rfftfreq(n_buf, d=dt)
    s_f = _fgm_noise_psd_model(rfreqs, asd_1hz_pt, f_corner_hz, alpha)

    amp = np.sqrt(n_buf * s_f / (2.0 * dt))
    amp[0] = 0.0
    amp[-1] = np.sqrt(n_buf * s_f[-1] / dt)

    start = (n_buf - n_points) // 2
    out = np.empty((3, n_points), dtype=float)
    n_rf = len(rfreqs)
    for k in range(3):
        z = (rng.standard_normal(n_rf) + 1j * rng.standard_normal(n_rf)) / np.sqrt(2.0)
        z[0] = 0.0
        z[-1] = rng.standard_normal()
        buf = np.fft.irfft(z * amp, n=n_buf)
        out[k] = buf[start : start + n_points]
    return out


def _build_spacecraft_disturbance(time_sec, dt, sc_dc_1m_nt, sc_ac_1m_nt, rng):
    """Builds a realistic 3-axis spacecraft magnetic disturbance at d_0 = 1 m [nT]."""
    n_pts = len(time_sec)
    t_tot = max(float(time_sec[-1]), dt)

    # Static DC spacecraft dipole vector at 1 m
    dc_dir = rng.standard_normal(3)
    dc_dir = dc_dir / max(np.linalg.norm(dc_dir), 1e-12)
    b_dc_1m = float(sc_dc_1m_nt) * dc_dir[:, None] * np.ones((1, n_pts))

    # Time-varying AC disturbances at 1 m (heater steps + reaction-wheel tones + thruster pulses)
    if float(sc_ac_1m_nt) <= 0.0:
        return b_dc_1m, np.zeros((3, n_pts), dtype=float), np.zeros((3, n_pts), dtype=float)

    b_ac_raw = np.zeros((3, n_pts), dtype=float)
    f_nyq = 0.5 / dt
    f_rw1 = 0.14 * f_nyq
    f_rw2 = 0.43 * f_nyq

    # 1) Heater / solar-array switching steps (piecewise square transitions)
    n_switches = 5
    sw_idx = np.sort(rng.integers(max(1, n_pts // 12), max(2, 11 * n_pts // 12), size=n_switches))
    for k in range(3):
        step_sig = np.zeros(n_pts, dtype=float)
        state = 0.0
        prev = 0
        for idx in sw_idx:
            step_sig[prev:idx] = state
            state = float(rng.choice([-1.0, 0.0, 1.0]))
            prev = idx
        step_sig[prev:] = state
        # 2) Reaction-wheel / data-bus narrowband tones
        ph1 = rng.uniform(0.0, 2.0 * np.pi)
        ph2 = rng.uniform(0.0, 2.0 * np.pi)
        tones = 0.55 * np.sin(2.0 * np.pi * f_rw1 * time_sec + ph1) + 0.35 * np.sin(2.0 * np.pi * f_rw2 * time_sec + ph2)
        # 3) Occasional thruster / actuator transient spikes
        spikes = np.zeros(n_pts, dtype=float)
        n_sp = 6
        sp_centers = rng.integers(max(1, n_pts // 15), max(2, 14 * n_pts // 15), size=n_sp)
        for sc_c in sp_centers:
            amp_sp = rng.choice([-1.0, 1.0]) * rng.uniform(0.6, 1.2)
            w_sp = max(2.0, 0.002 * n_pts)
            spikes += amp_sp * np.exp(-0.5 * ((np.arange(n_pts) - sc_c) / w_sp) ** 2)
        b_ac_raw[k] = 0.70 * step_sig + 0.45 * tones + 0.35 * spikes

    # Normalize AC RMS magnitude at 1 m to sc_ac_1m_nt
    ac_rms = float(np.sqrt(np.mean(np.sum(b_ac_raw ** 2, axis=0))))
    b_ac_1m = b_ac_raw * (float(sc_ac_1m_nt) / max(ac_rms, 1e-12))

    # Independent near-field / non-dipolar quadrupole component (same RMS at 1 m)
    q_dir = rng.standard_normal(3)
    q_dir = q_dir / max(np.linalg.norm(q_dir), 1e-12)
    b_quad_1m = (
        0.5 * float(sc_dc_1m_nt) * q_dir[:, None] * np.ones((1, n_pts))
        + 0.5 * float(sc_ac_1m_nt) * np.vstack([
            np.sin(2.0 * np.pi * (0.27 * f_nyq) * time_sec + rng.uniform(0, 2 * np.pi)),
            np.cos(2.0 * np.pi * (0.27 * f_nyq) * time_sec + rng.uniform(0, 2 * np.pi)),
            np.sin(2.0 * np.pi * (2.0 / t_tot) * time_sec + rng.uniform(0, 2 * np.pi)),
        ])
    )
    return b_dc_1m, b_ac_1m, b_quad_1m


def _build_thermal_drift(time_sec, drift_amp_nt, rng):
    """Generates slow thermal zero-offset drift (orbital sinusoid + smooth random walk) [nT]."""
    n_pts = len(time_sec)
    if float(drift_amp_nt) <= 0.0:
        return np.zeros((3, n_pts), dtype=float)
    t_tot = max(float(time_sec[-1]), 1.0)
    out = np.empty((3, n_pts), dtype=float)
    for k in range(3):
        rw = np.cumsum(rng.standard_normal(n_pts))
        rw = rw - np.mean(rw)
        rw_std = float(np.std(rw))
        if rw_std > 0.0:
            rw = rw / rw_std
        phase = rng.uniform(0.0, 2.0 * np.pi)
        cyc = np.sin(2.0 * np.pi * (1.25 / t_tot) * time_sec + phase)
        comb = 0.65 * cyc + 0.35 * rw
        comb = comb - np.mean(comb)
        peak = float(np.max(np.abs(comb)))
        out[k] = comb * (float(drift_amp_nt) / max(peak, 1e-12))
    return out


def _estimate_offset_leinweber(b_3xn, dt):
    """
    In-flight zero-offset estimation via Davis-Smith (1968) / Leinweber et al. (2008).
    Solves 2 * Cov(B, B) * O = Cov(B, |B|^2) across sliding windows and takes the robust median
    over low-compressibility (Alfvenic), well-conditioned windows.
    """
    n_pts = b_3xn.shape[1]
    win_pts = max(32, min(180, n_pts // 16))
    step_pts = max(16, win_pts // 2)

    alfvenic_ests = []
    fallback_ests = []

    for s0 in range(0, n_pts - win_pts + 1, step_pts):
        bw = b_3xn[:, s0 : s0 + win_pts]
        if not np.all(np.isfinite(bw)):
            continue
        db = bw - np.mean(bw, axis=1, keepdims=True)
        c_bb = (db @ db.T) / win_pts
        eigs = np.linalg.eigvalsh(c_bb)
        tr_c = float(np.sum(eigs))
        if tr_c < 0.05 or eigs[0] <= 0.0 or (eigs[0] / max(eigs[2], 1e-12)) < 0.02:
            continue

        b_sq = np.sum(bw ** 2, axis=0)
        db_sq = b_sq - np.mean(b_sq)
        c_b_bsq = (db @ db_sq) / win_pts
        try:
            o_est = 0.5 * np.linalg.solve(c_bb, c_b_bsq)
        except np.linalg.LinAlgError:
            continue
        if not np.all(np.isfinite(o_est)):
            continue

        b_mag_w = np.sqrt(b_sq)
        comp_w = float(np.var(b_mag_w) / max(tr_c, 1e-12))
        fallback_ests.append((comp_w, o_est))
        if comp_w < 0.35:
            alfvenic_ests.append(o_est)

    if len(alfvenic_ests) >= 3:
        o_med = np.median(np.vstack(alfvenic_ests), axis=0)
        return o_med, len(alfvenic_ests), "Alfvenic windows"
    elif len(fallback_ests) >= 1:
        fallback_ests.sort(key=lambda item: item[0])
        keep = max(1, len(fallback_ests) // 2)
        o_med = np.median(np.vstack([x[1] for x in fallback_ests[:keep]]), axis=0)
        return o_med, keep, "Fallback (compressible wind)"
    else:
        return np.zeros(3, dtype=float), 0, "Insufficient rotational variance"


def run_mag_transfer(bx, by, bz, dt, mag_cfg, stationary_mask=None):
    """
    Full Dual-Sensor Fluxgate Magnetometer (Vigil/SHIELD) forward & inverse transfer model:
    - Forward (OBS & IBS): anti-aliasing LPF -> +1/d^3 spacecraft DC/AC interference ->
      true sensitivity matrix G*A -> +static offset & thermal drift -> +white/1/f^alpha FGM noise ->
      range clipping & ADC quantization.
    - Inverse: imperfect ground calibration -> optional dual-sensor gradiometry (Ness / PiCoG) ->
      optional Davis-Smith/Leinweber in-flight zero-offset calibration.
    """
    n_pts = len(bx)
    time_sec = np.arange(n_pts, dtype=float) * dt
    b_true = np.vstack([bx, by, bz]).astype(float)

    rng = np.random.default_rng(int(mag_cfg.get("mag_seed", 2026)))

    # 1. Optional digital anti-aliasing low-pass filter (Horbury et al., 2020)
    if bool(mag_cfg["enable_lpf"]) and n_pts >= 32:
        wn = float(np.clip(mag_cfg["lpf_cutoff_frac"], 0.05, 0.95))
        sos = signal.butter(4, wn, btype="low", output="sos")
        b_filt = np.vstack([signal.sosfiltfilt(sos, b_true[k]) for k in range(3)])
    else:
        b_filt = b_true.copy()

    # 2. Boom geometry & spacecraft magnetic interference (1/d^3 dipole decay)
    d_obs = max(float(mag_cfg["boom_len_m"]), 0.3)
    ibs_frac = float(np.clip(mag_cfg["ibs_frac"], 0.20, 0.90))
    d_ibs = d_obs * ibs_frac

    b_dc_1m, b_ac_1m, b_quad_1m = _build_spacecraft_disturbance(
        time_sec, dt, mag_cfg["sc_dc_1m_nt"], mag_cfg["sc_ac_1m_nt"], rng
    )
    scale_obs = (1.0 / d_obs) ** 3
    scale_ibs = (1.0 / d_ibs) ** 3
    quad_eps = float(mag_cfg["quad_mismatch_pct"]) / 100.0

    b_sc_obs = scale_obs * (b_dc_1m + b_ac_1m)
    b_sc_ibs = scale_ibs * (b_dc_1m + b_ac_1m + quad_eps * b_quad_1m)

    # 3. True vs Ground-Calibrated 12-parameter fluxgate models (OBS & IBS)
    gain_sig = float(mag_cfg["gain_err_pct"]) / 100.0
    align_sig = float(mag_cfg["align_err_deg"])
    off_sig = float(mag_cfg["offset_err_nt"])

    def _make_sensor_cal_pair():
        g_cal = 1.0 + rng.normal(0.0, 0.015, size=3)
        rot_cal = rng.normal(0.0, 1.0, size=3)
        nonorth_cal = rng.normal(0.0, 0.3, size=3)
        o_cal = rng.normal(0.0, 8.0, size=3)

        # True parameters differ from ground-calibrated parameters by residual uncertainties
        g_true = g_cal * (1.0 + rng.normal(0.0, gain_sig, size=3))
        rot_true = rot_cal + rng.normal(0.0, align_sig, size=3)
        nonorth_true = nonorth_cal + rng.normal(0.0, 0.5 * align_sig, size=3)
        o_true = o_cal + rng.normal(0.0, off_sig, size=3)

        m_cal = _sensor_matrix(g_cal, rot_cal, nonorth_cal)
        m_true = _sensor_matrix(g_true, rot_true, nonorth_true)
        return m_true, m_cal, o_true, o_cal

    m_true_obs, m_cal_obs, o_true_obs, o_cal_obs = _make_sensor_cal_pair()
    m_true_ibs, m_cal_ibs, o_true_ibs, o_cal_ibs = _make_sensor_cal_pair()

    # 4. Thermal offset drifts & intrinsic white + 1/f^alpha fluxgate noise
    drift_obs = _build_thermal_drift(time_sec, mag_cfg["drift_amp_nt"], rng)
    drift_ibs = _build_thermal_drift(time_sec, 1.2 * float(mag_cfg["drift_amp_nt"]), rng)

    eta_obs = _generate_fgm_noise_3axis(
        n_pts, dt, mag_cfg["asd_1hz_pt"], mag_cfg["f_corner_hz"], mag_cfg["flicker_alpha"], rng
    )
    eta_ibs = _generate_fgm_noise_3axis(
        n_pts, dt, mag_cfg["asd_1hz_pt"], mag_cfg["f_corner_hz"], mag_cfg["flicker_alpha"], rng
    )

    # 5. Forward sensor outputs + ADC saturation & quantization
    b_analog_obs = m_true_obs @ (b_filt + b_sc_obs) + o_true_obs[:, None] + drift_obs + eta_obs
    b_analog_ibs = m_true_ibs @ (b_filt + b_sc_ibs) + o_true_ibs[:, None] + drift_ibs + eta_ibs

    b_range = max(float(mag_cfg["range_nt"]), 10.0)
    adc_step_nt = float(mag_cfg["adc_res_pt"]) * 1e-3

    n_clipped_obs = int(np.sum(np.abs(b_analog_obs) > b_range))
    b_raw_obs = np.clip(b_analog_obs, -b_range, b_range)
    b_raw_ibs = np.clip(b_analog_ibs, -b_range, b_range)

    if adc_step_nt > 0.0:
        b_raw_obs = np.round(b_raw_obs / adc_step_nt) * adc_step_nt
        b_raw_ibs = np.round(b_raw_ibs / adc_step_nt) * adc_step_nt

    # 6. Ground calibration inversion (imperfect M_cal^-1 and static O_cal)
    inv_m_cal_obs = np.linalg.inv(m_cal_obs)
    inv_m_cal_ibs = np.linalg.inv(m_cal_ibs)

    b_obs_cal = inv_m_cal_obs @ (b_raw_obs - o_cal_obs[:, None])
    b_ibs_cal = inv_m_cal_ibs @ (b_raw_ibs - o_cal_ibs[:, None])

    # 7. Dual-sensor gradiometric spacecraft-field cleaning
    gamma_dip = (d_obs / d_ibs) ** 3  # > 1
    alpha_geom = 1.0 / (gamma_dip - 1.0)
    grad_mode = mag_cfg["gradiometer_mode"]
    delta_b = b_ibs_cal - b_obs_cal

    if "Geometric" in grad_mode:
        alpha_used = np.full(3, alpha_geom, dtype=float)
        b_clean = b_obs_cal - alpha_geom * delta_b
    elif "Adaptive" in grad_mode:
        # PiCoG-style variance minimization on demeaned signals (robust to non-dipolar near-field)
        alpha_used = np.zeros(3, dtype=float)
        b_clean = b_obs_cal.copy()
        for k in range(3):
            obs_ac = b_obs_cal[k] - np.mean(b_obs_cal[k])
            db_ac = delta_b[k] - np.mean(delta_b[k])
            var_db = float(np.var(db_ac))
            if var_db > 1e-10:
                cov_val = float(np.mean(obs_ac * db_ac))
                a_k = float(np.clip(cov_val / var_db, 0.0, 3.0 * alpha_geom))
            else:
                a_k = 0.0
            alpha_used[k] = a_k
            # Apply adaptive coupling to AC disturbance, plus geometric dipole DC estimate
            b_clean[k] = b_obs_cal[k] - a_k * db_ac - alpha_geom * float(np.mean(delta_b[k]))
    else:
        alpha_used = np.zeros(3, dtype=float)
        b_clean = b_obs_cal.copy()

    # 8. Optional in-flight zero-offset estimation (Davis-Smith / Leinweber)
    true_res_offset_pre = np.mean(b_clean - b_true, axis=1)
    if bool(mag_cfg["enable_leinweber"]):
        o_est_lw, n_lw_win, lw_status = _estimate_offset_leinweber(b_clean, dt)
        b_meas = b_clean - o_est_lw[:, None]
    else:
        o_est_lw = np.zeros(3, dtype=float)
        n_lw_win = 0
        lw_status = "Disabled"
        b_meas = b_clean.copy()

    # Noise amplification factor of the gradiometer
    a_eff = float(np.mean(alpha_used))
    grad_noise_var_factor = (1.0 + a_eff) ** 2 + a_eff ** 2

    b_meas_mag = np.linalg.norm(b_meas, axis=0)
    b_obs_cal_mag = np.linalg.norm(b_obs_cal, axis=0)
    b_ibs_cal_mag = np.linalg.norm(b_ibs_cal, axis=0)

    # 9. Spectral & turbulence diagnostics on measured vs synthetic field
    f_psd_meas, psd_bx_m = compute_psd_segment(b_meas[0], dt, mask=stationary_mask)
    _, psd_by_m = compute_psd_segment(b_meas[1], dt, mask=stationary_mask)
    _, psd_bz_m = compute_psd_segment(b_meas[2], dt, mask=stationary_mask)
    psd_tr_meas = psd_bx_m + psd_by_m + psd_bz_m

    _, psd_bx_obs = compute_psd_segment(b_obs_cal[0], dt, mask=stationary_mask)
    _, psd_by_obs = compute_psd_segment(b_obs_cal[1], dt, mask=stationary_mask)
    _, psd_bz_obs = compute_psd_segment(b_obs_cal[2], dt, mask=stationary_mask)
    psd_tr_obs_cal = psd_bx_obs + psd_by_obs + psd_bz_obs

    psd_noise_1sensor_tr = 3.0 * _fgm_noise_psd_model(
        f_psd_meas, mag_cfg["asd_1hz_pt"], mag_cfg["f_corner_hz"], mag_cfg["flicker_alpha"]
    )
    psd_noise_grad_tr = psd_noise_1sensor_tr * grad_noise_var_factor

    f_comp_m, cb_spec_m, cb_int_m = compute_welch_compressibility(
        b_meas_mag, b_meas[0], b_meas[1], b_meas[2], dt, mask=stationary_mask
    )

    return {
        "b_meas": b_meas,
        "b_meas_mag": b_meas_mag,
        "b_obs_cal": b_obs_cal,
        "b_obs_cal_mag": b_obs_cal_mag,
        "b_ibs_cal": b_ibs_cal,
        "b_ibs_cal_mag": b_ibs_cal_mag,
        "b_raw_obs": b_raw_obs,
        "b_raw_ibs": b_raw_ibs,
        "b_sc_obs": b_sc_obs,
        "b_sc_ibs": b_sc_ibs,
        "d_obs_m": d_obs,
        "d_ibs_m": d_ibs,
        "gamma_dip": gamma_dip,
        "alpha_geom": alpha_geom,
        "alpha_used": alpha_used,
        "grad_noise_var_factor": grad_noise_var_factor,
        "n_clipped_obs": n_clipped_obs,
        "true_res_offset_pre": true_res_offset_pre,
        "o_est_lw": o_est_lw,
        "n_lw_win": n_lw_win,
        "lw_status": lw_status,
        "psd_freqs": f_psd_meas,
        "psd_tr_meas": psd_tr_meas,
        "psd_tr_obs_cal": psd_tr_obs_cal,
        "psd_noise_1sensor_tr": psd_noise_1sensor_tr,
        "psd_noise_grad_tr": psd_noise_grad_tr,
        "comp_freqs": f_comp_m,
        "cb_spec_meas": cb_spec_m,
        "cb_int_meas": cb_int_m,
    }


# =========================
# == 3. PLOTTING HELPERS ==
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

    c_sum_phi = np.sum(c_meas_3d, axis=2)    # shape (n_e, n_theta)
    c_sum_theta = np.sum(c_meas_3d, axis=1)  # shape (n_e, n_phi)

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


def plot_mag_instrument_diagnostics(
    time_h, b_true_comp, comp_label, mag_res, f_psd_true, psd_tr_true, f_break, flg
):
    """
    Two-panel instrument diagnostic (MAG analog of PLA Figure 2):
    Left: Trace PSD of synthetic signal, OBS (pre-gradiometer), final MAG measured, and FGM noise floor.
    Right: Dual-sensor boom cleaning (IBS vs OBS vs Cleaned/Measured vs Synthetic).
    """
    fig, (ax_psd, ax_boom) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # Left: PSD & Noise Floor
    ax_psd.loglog(f_psd_true, psd_tr_true, color="black", linewidth=1.2, alpha=0.85, label=r"Synthetic $\mathbf{B}_{\mathrm{true}}$")
    ax_psd.loglog(mag_res["psd_freqs"], mag_res["psd_tr_obs_cal"], color="tab:orange", linewidth=0.9, alpha=0.70, label=r"OBS calibrated (pre-clean)")
    ax_psd.loglog(mag_res["psd_freqs"], mag_res["psd_tr_meas"], color="tab:red", linewidth=1.0, alpha=0.85, label=r"MAG measured $\mathbf{B}_{\mathrm{meas}}$")

    if np.any(mag_res["psd_noise_1sensor_tr"] > 0.0):
        ax_psd.loglog(
            mag_res["psd_freqs"], mag_res["psd_noise_1sensor_tr"],
            color="tab:blue", linestyle="--", linewidth=1.6, label=r"FGM noise floor (1 sensor)"
        )
        if mag_res["grad_noise_var_factor"] > 1.05:
            ax_psd.loglog(
                mag_res["psd_freqs"], mag_res["psd_noise_grad_tr"],
                color="tab:purple", linestyle=":", linewidth=1.6,
                label=rf"Gradiometer floor ($\times {mag_res['grad_noise_var_factor']:.1f}$)"
            )
    if flg["wind_type"].lower() == "fast" or flg["include_shock"].lower() == "y":
        ax_psd.axvline(f_break, color="gray", linestyle=":", alpha=0.7, label=r"$f_{\mathrm{break}}$")

    ax_psd.set_title(r"Trace PSD vs Fluxgate Noise Floor ($1/f^\alpha$ + white)")
    ax_psd.set_xlabel(r"$\mathrm{Frequency}\,\,[\mathrm{Hz}]$")
    ax_psd.set_ylabel(r"$\mathrm{PSD}\,\,[\mathrm{nT}^2\,\mathrm{Hz}^{-1}]$")
    ax_psd.legend(loc="lower left", fontsize="x-small", framealpha=0.85)
    ax_psd.grid(True, which="both", alpha=0.25)

    # Right: Dual-Sensor Boom Cleaning (IBS vs OBS vs Measured vs Synthetic)
    comp_map = {"Bx": 0, "By": 1, "Bz": 2}
    if comp_label in comp_map:
        c_i = comp_map[comp_label]
        y_ibs = mag_res["b_ibs_cal"][c_i]
        y_obs = mag_res["b_obs_cal"][c_i]
        y_meas = mag_res["b_meas"][c_i]
        ylbl = rf"${comp_label}\,\,[\mathrm{{nT}}]$"
    else:
        y_ibs = mag_res["b_ibs_cal_mag"]
        y_obs = mag_res["b_obs_cal_mag"]
        y_meas = mag_res["b_meas_mag"]
        ylbl = r"$|B|\,\,[\mathrm{nT}]$"

    ax_boom.plot(time_h, y_ibs, color="tab:green", linewidth=0.75, alpha=0.55, label=rf"IBS ($d={mag_res['d_ibs_m']:.2f}\ \mathrm{{m}}$)")
    ax_boom.plot(time_h, y_obs, color="tab:orange", linewidth=0.85, alpha=0.75, label=rf"OBS ($d={mag_res['d_obs_m']:.2f}\ \mathrm{{m}}$)")
    ax_boom.plot(time_h, b_true_comp, color="black", linewidth=1.1, alpha=0.85, label="Synthetic (input)")
    ax_boom.plot(time_h, y_meas, color="tab:red", linewidth=0.95, alpha=0.85, label="MAG measured (cleaned)")
    ax_boom.set_title(
        rf"Dual-Sensor Boom Cleaning ({comp_label}) | Dipole ratio $\gamma = {mag_res['gamma_dip']:.2f}$"
    )
    ax_boom.set_xlabel(r"$\mathrm{Time}\,\,[\mathrm{h}]$")
    ax_boom.set_ylabel(ylbl)
    ax_boom.set_xlim(0.0, max(time_h))
    ax_boom.legend(loc="upper right", fontsize="x-small", framealpha=0.85)
    ax_boom.grid(True, alpha=0.25)

    plt.tight_layout()
    return fig


def plot_mag_timeseries_comparison(
    time_h, y_true, y_meas, y_obs_cal, title, ylabel, show_zero=False,
    show_obs_overlay=False, cme_bounds=None, hcs_time=None, sheath_bounds=None
):
    """Two-panel comparison: synthetic input vs MAG measured field, and residual with Vigil accuracy bands."""
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(10.5, 4.7), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )

    if show_obs_overlay and y_obs_cal is not None:
        ax_top.plot(time_h, y_obs_cal, color="tab:orange", linewidth=0.75, alpha=0.55, label="OBS pre-clean")
    ax_top.plot(time_h, y_true, color="black", linewidth=1.1, alpha=0.85, label="Synthetic (input)")
    ax_top.plot(time_h, y_meas, color="tab:red", linewidth=0.9, alpha=0.80, label="MAG measured")
    ax_top.set_title(title)
    ax_top.set_ylabel(ylabel)
    if show_zero:
        ax_top.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)

    diff = y_meas - y_true
    ax_bot.plot(time_h, diff, color="tab:blue", linewidth=0.85)
    ax_bot.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
    ax_bot.axhspan(-1.0, 1.0, color="gold", alpha=0.14, label=r"Vigil req. ($\pm 1.0\ \mathrm{nT}$)")
    ax_bot.axhspan(-0.5, 0.5, color="green", alpha=0.16, label=r"Vigil goal ($\pm 0.5\ \mathrm{nT}$)")
    ax_bot.set_ylabel(r"$\Delta B\,\,[\mathrm{nT}]$")
    ax_bot.set_xlabel(r"$\mathrm{Time}\,\,[\mathrm{h}]$")
    ax_bot.set_xlim(0.0, max(time_h))
    max_err = float(np.nanmax(np.abs(diff))) if np.any(np.isfinite(diff)) else 1.0
    lim = max(1.3, min(1.25 * max_err, max(2.0, 1.2 * max_err)))
    ax_bot.set_ylim(-lim, lim)
    ax_bot.legend(loc="upper right", fontsize="x-small", ncol=2)

    for ax in (ax_top, ax_bot):
        if cme_bounds is not None and len(cme_bounds) == 2 and not np.isnan(cme_bounds[0]):
            ax.axvspan(cme_bounds[0], cme_bounds[1], color="red", alpha=0.12, label="CME (
