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
    uz_3d = u_ms[:, None, None] * sin_t[None, :, None]

    # Phase-space volume element d^3u = U^2 dU' cos(Theta) dTheta' dPhi' [m^3 s^-3]
    d3u_3d = (
        (u_ms ** 2 * du_ms)[:, None, None]
        * (cos_t * dtheta_rad)[None, :, None]
        * dphi_rad[None, None, :]
    )

    # Forward conversion factor: C(E, Theta, Phi) = VDF * G_E * E^2 *
