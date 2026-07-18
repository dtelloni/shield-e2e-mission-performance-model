import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import time
import io
import scipy.special as sp
import scipy.signal as signal
from scipy.optimize import fsolve
from waveletFunctions import wavelet

st.set_page_config(page_title="SHIELD E2E Constellation Model", layout="wide")

# ===============================
# == 1. MATHEMATICAL FUNCTIONS ==
# ===============================

def apply_sensor_transfer_function(data, dt, cutoff_hz, noise_sigma, adc_bits, full_scale_range, seed):
    nyquist = 0.5 / dt
    if 0 < cutoff_hz < nyquist:
        b, a = signal.butter(4, cutoff_hz / nyquist, btype='low')
        data_filtered = signal.filtfilt(b, a, data)
    else:
        data_filtered = np.copy(data)

    rng = np.random.RandomState(seed)
    data_noisy = data_filtered + rng.normal(0, noise_sigma, len(data))
    q_step = (2 * full_scale_range) / (2**adc_bits)
    data_clipped = np.clip(data_noisy, -full_scale_range, full_scale_range)
    data_acquired = np.round(data_clipped / q_step) * q_step
    return data_acquired

def generate_sep_profile(t_array, dt, t_launch_h, t_shock_h, delay_hours, f_bg, f_prompt, f_esp, decay_hours):
    time_h = t_array * dt / 3600.0
    flux = np.ones_like(t_array) * f_bg

    if t_launch_h > 0:
        t_arrival_h = t_launch_h + delay_hours
        for i, t in enumerate(time_h):
            if t >= t_arrival_h:
                flux[i] += f_prompt * np.exp(-(t - t_arrival_h) / decay_hours)

        if t_shock_h > 0 and f_esp > 0:
            esp_width_h = 2.0
            flux += f_esp * np.exp(-np.abs(time_h - t_shock_h) / esp_width_h)
    return flux

def apply_epd_hardware(ideal_flux, dt, geometric_factor, dead_time_sec, seed):
    rng = np.random.RandomState(seed)
    expected_counts = ideal_flux * geometric_factor * dt
    expected_counts = np.clip(expected_counts, a_min=0, a_max=None)
    measured_counts = rng.poisson(expected_counts)
    true_rate = measured_counts / dt
    obs_rate = true_rate * np.exp(-true_rate * dead_time_sec)
    return obs_rate / geometric_factor

def generate_p_model(n_points, p, seed):
    rng = np.random.RandomState(seed)
    cascade = np.ones(n_points)
    n_steps = int(np.log2(n_points))
    for i in range(n_steps):
        n_segments = 2**i
        segment_len = n_points // n_segments
        for j in range(n_segments):
            if rng.rand() > 0.5:
                m1, m2 = 2.0 * p, 2.0 * (1.0 - p)
            else:
                m1, m2 = 2.0 * (1.0 - p), 2.0 * p
            start_idx = j * segment_len
            mid_idx = start_idx + segment_len // 2
            end_idx = start_idx + segment_len
            cascade[start_idx:mid_idx] *= m1
            cascade[mid_idx:end_idx] *= m2
    return cascade

def shape_component(n_points, dt, f_break, p_param, variance, seed, pos_freqs, has_break):
    cascade_measure = generate_p_model(n_points, p_param, seed)
    rng = np.random.RandomState(seed)
    gaussian_noise = rng.randn(n_points)
    intermittent_noise = gaussian_noise * np.sqrt(cascade_measure)
    p_f = np.zeros(n_points)
    if has_break == 1:
        idx_inj = np.where(pos_freqs < f_break)[0]
        idx_inr = np.where(pos_freqs >= f_break)[0]
        if len(idx_inj) > 0: p_f[idx_inj] = pos_freqs[idx_inj]**(-1.0)
        if len(idx_inr) > 0: p_f[idx_inr] = (f_break**(-1.0)) * (pos_freqs[idx_inr]/f_break)**(-5.0/3.0)
    else:
        p_f[1:] = pos_freqs[1:]**(-5.0/3.0)
    fft_noise = np.fft.fft(intermittent_noise)
    fft_shaped = fft_noise * np.sqrt(p_f)
    fft_shaped[0] = 0.0
    comp_time = np.real(np.fft.ifft(fft_shaped))
    comp_time = comp_time * (np.sqrt(variance) / np.std(comp_time))
    return comp_time - np.mean(comp_time)

# =======================
# == 2. DATA LOADING & UI
# =======================

@st.cache_data
def load_orbit_data():
    try:
        return np.loadtxt("constellation_orbits.txt", skiprows=1)
    except FileNotFoundError:
        st.error("Error: constellation_orbits.txt non trovato! Generalo prima di avviare l'app.")
        st.stop()

orbit_data = load_orbit_data()

app_page = st.sidebar.radio("📌 Navigation", ["Simulator", "Help & Documentation"])
st.sidebar.markdown("---")

if app_page == "Help & Documentation":
    st.title("📖 Help & Documentation")
    st.info("Documentation for the constellation model goes here...")
    st.stop()

st.sidebar.title("🪐 Constellation Dynamics")
sim_day = st.sidebar.slider("Mission Day (Orbit position)", 0, int(len(orbit_data)-1), 0, help="Selects the exact geometry of the 6-probe constellation for this run")
r_probes = [orbit_data[sim_day, 1 + 2*i] for i in range(6)]
lon_probes = [orbit_data[sim_day, 2 + 2*i] for i in range(6)]

st.sidebar.markdown("---")
st.sidebar.title("🌀 MHD Parameters")

include_shock = st.sidebar.radio("Include CIR shock?", ['y', 'n'], horizontal=True)
wind_type = 'f' if include_shock == 'y' else st.sidebar.radio("Background solar wind type", ['Fast', 'Slow'], horizontal=True)
flux_rope = st.sidebar.radio("Include CME flux rope?", ['y', 'n'], horizontal=True)
include_hcs = st.sidebar.radio("Include HCS crossing?", ['y', 'n'], horizontal=True)

st.sidebar.markdown("---")

with st.sidebar.expander("⚙️ Simulation setup", expanded=False):
    n_points = st.selectbox("Time series # points", [2048, 4096, 8192, 16384, 32768], index=2)
    dt = st.number_input("Sampling time [s]", value=60.0)
    p_param = st.slider("Intermittency level (p-model)", 0.5, 0.9, 0.72, step=0.01)
    t_break = st.number_input("Spectral break [s]", value=3600.0)
    use_fixed_seed = st.radio("Use fixed master seed?", ['y', 'n'], index=1, horizontal=True)
    fixed_seed_value = st.number_input("Master seed value", value=0, step=1) if use_fixed_seed == 'y' else 0

with st.sidebar.expander("💨 Background solar wind (@ 1 au)", expanded=False):
    v_fast_target = st.slider("Fast wind bulk speed [km/s]", 500.0, 1000.0, 800.0, step=10.0)
    v_slow_target = st.slider("Slow wind bulk speed [km/s]", 300.0, 500.0, 400.0, step=10.0)
    n_fast_target = st.number_input("Fast wind density [cm⁻³]", value=3.0)
    n_slow_target = st.number_input("Slow wind density [cm⁻³]", value=10.0)
    t_fast_target = st.number_input("Fast wind temp [K]", value=250000.0)
    t_slow_target = st.number_input("Slow wind temp [K]", value=50000.0)
    b0_mag = st.number_input("Mean magnetic field [nT]", value=7.5)
    var_b_tot = st.number_input("Var B total [nT²]", value=9.0)
    var_v_tot = st.number_input("Var V total [(km/s)²]", value=600.0)
    var_n_tot = st.number_input("Var density [cm⁻⁶]", value=1.0)
    var_t_tot = st.number_input("Var temp [K²]", value=4.0e8, format="%.1e")
    
    r_fast = st.slider("Fast wind Alfvénicity", 0.0, 1.0, 0.9)
    r_slow = st.slider("Slow wind Alfvénicity", 0.0, 1.0, 0.3)
    mag_comp_fast = st.slider("Fast wind mag comp", 0.0, 1.0, 0.1)
    mag_comp_slow = st.slider("Slow wind mag comp", 0.0, 1.0, 0.8)

with st.sidebar.expander("⚡ Corotating Interaction Region (CIR)", expanded=False):
    shock_width_pts = st.number_input("Stream transition width [# points]", value=360.0)
    compression_ratio_shock = st.number_input("CIR shock compression ratio", value=2.5)

with st.sidebar.expander("💥 Coronal Mass Ejection (CME)", expanded=False):
    fr_amp_max = st.number_input("Max B field at 1 au [nT]", value=15.0)
    fr_dur_max_h = st.number_input("Max duration at 1 au [h]", value=15.0)
    fr_expansion_speed = st.number_input("Expansion speed [km/s]", value=40.0)
    cme_v_apex = st.number_input("CME Apex initial speed [km/s]", value=1200.0)
    
    st.markdown("**CME impact geometry**")
    lambda_cme_deg = st.number_input("CME longitude [deg]", value=5.0)
    phi_cme_deg = st.number_input("CME latitude [deg]", value=0.0)
    half_width_cme_deg = st.number_input("CME width [deg]", value=30.0)
    flattening_n = st.slider("Shock flattening factor (n)", 1.0, 4.0, 2.0, help="Controls how much the shock front decelerates at the flanks. v_init = v_apex * cos^n(alpha)")

    st.markdown("**Internal properties**")
    theta_fr_deg, phi_fr_deg = st.number_input("Tilt (theta) [deg]", value=90.0), st.number_input("Azimuth (phi) [deg]", value=90.0)
    fr_density_dip, fr_temp_dip = 0.4, 0.1
    cme_shock_efficiency = 0.6
    cme_sheath_n_scale, cme_sheath_t_scale, cme_sheath_t_fluct_scale = 2.0, 2.5, 50000.0
    cme_sheath_v_par_scale, cme_sheath_v_perp_scale = 40.0, 20.0
    gap_shock_cme_hours, shock_cme_width_pts = 3.0, 2.0

with st.sidebar.expander("〰️ Heliospheric Current Sheet (HCS)", expanded=False):
    hcs_width_pts = st.number_input("HCS transition width [# points]", value=30.0)
    hps_density_peak = st.number_input("HPS density peak [cm⁻³]", value=15.0)
    hps_temp_dip = st.slider("HPS temperature dip (fraction)", 0.1, 0.9, 0.5)

with st.sidebar.expander("☄️ Solar Energetic Particle (SEP)", expanded=False):
    epd_he_beta = st.number_input("HE speed [frac c]", value=0.30, step=0.05)
    epd_he_bg, epd_he_peak = 0.1, 1e3
    epd_le_beta = st.number_input("LE speed [frac c]", value=0.05, step=0.01)
    epd_le_bg, epd_le_peak, epd_le_esp = 1.0, 1e4, 5e3
    epd_turb = 0.4

with st.sidebar.expander("🎛️ Instruments & Telemetry", expanded=False):
    mag_adc, mag_noise, mag_cutoff, mag_fsr = 16, 0.015, 2.0, 200.0
    swa_adc, swa_cutoff, swa_noise_v, swa_noise_n, swa_noise_t = 12, 0.5, 2.0, 0.5, 10000.0
    swa_fsr_v, swa_fsr_n, swa_fsr_t = 2000.0, 200.0, 2.0e6
    epd_gf, epd_deadtime = 1.5, 10.0
    nan_percentage, num_holes, hole_width_pts = 2.0, 3, 100

cfg = {
    'simulation': {'n_points': n_points, 'dt': dt, 'p_param': p_param, 't_break': t_break, 'use_fixed_seed': use_fixed_seed, 'fixed_seed_value': fixed_seed_value},
    'probes': {'r_au': r_probes, 'lambda_deg': lon_probes, 'phi_deg': [0.0]*6},
    'flags': {'include_shock': include_shock, 'wind_type': wind_type, 'flux_rope': flux_rope, 'include_hcs': include_hcs},
    'background': {
        'v_fast_target': v_fast_target, 'v_slow_target': v_slow_target, 'n_fast_target': n_fast_target, 'n_slow_target': n_slow_target,
        'var_n_tot': var_n_tot, 'r_fast': r_fast, 'r_slow': r_slow, 't_fast_target': t_fast_target, 't_slow_target': t_slow_target,
        'var_t_tot': var_t_tot, 'mag_comp_fast': mag_comp_fast, 'mag_comp_slow': mag_comp_slow, 'var_b_tot': var_b_tot, 'var_v_tot': var_v_tot,
        'b0_mag': b0_mag, 'omega_sun': 2.7e-6
    },
    'cir_shock': {'shock_width_pts': shock_width_pts, 'compression_ratio_shock': compression_ratio_shock},
    'cme': {
        'fr_amp_max': fr_amp_max, 'fr_dur_max_h': fr_dur_max_h, 'fr_expansion_speed': fr_expansion_speed, 'cme_v_apex': cme_v_apex,
        'cme_sheath_v_perp_scale': cme_sheath_v_perp_scale, 'cme_sheath_v_par_scale': cme_sheath_v_par_scale,
        'fr_density_dip': fr_density_dip, 'cme_sheath_n_scale': cme_sheath_n_scale, 'fr_temp_dip': fr_temp_dip,
        'cme_sheath_t_scale': cme_sheath_t_scale, 'cme_sheath_t_fluct_scale': cme_sheath_t_fluct_scale,
        'lambda_cme_deg': lambda_cme_deg, 'phi_cme_deg': phi_cme_deg, 'half_width_cme_deg': half_width_cme_deg, 'flattening_n': flattening_n,
        'theta_fr_deg': theta_fr_deg, 'phi_fr_deg': phi_fr_deg, 'gap_shock_cme_hours': gap_shock_cme_hours, 'shock_cme_width_pts': shock_cme_width_pts,
        'cme_shock_efficiency': cme_shock_efficiency, 'asymmetry_factor': 1.0
    },
    'hcs': {'hcs_width_pts': hcs_width_pts, 'hps_density_peak': hps_density_peak, 'hps_temp_dip': hps_temp_dip},
    'epd': {'he_beta': epd_he_beta, 'he_bg': epd_he_bg, 'he_peak': epd_he_peak, 'le_beta': epd_le_beta, 'le_bg': epd_le_bg, 'le_peak': epd_le_peak, 'le_esp': epd_le_esp, 'turb_variance': epd_turb},
    'instruments': {'mag_adc': mag_adc, 'mag_noise': mag_noise, 'mag_cutoff': mag_cutoff, 'mag_fsr': mag_fsr, 'swa_adc': swa_adc, 'swa_cutoff': swa_cutoff, 'swa_noise_v': swa_noise_v, 'swa_noise_n': swa_noise_n, 'swa_noise_t': swa_noise_t, 'swa_fsr_v': swa_fsr_v, 'swa_fsr_n': swa_fsr_n, 'swa_fsr_t': swa_fsr_t, 'epd_gf': epd_gf, 'epd_deadtime': epd_deadtime},
    'telemetry': {'nan_percentage': nan_percentage, 'num_holes': num_holes, 'hole_width_pts': hole_width_pts}
}

# =============================
# == 3. COMPUTATIONAL ENGINE ==
# =============================

def esegui_simulazione(cfg):
    sim = cfg['simulation']
    bg = cfg['background']
    flg = cfg['flags']
    prbs = cfg['probes']
    
    n_points = sim['n_points']
    dt = sim['dt']
    p_param = sim['p_param']
    f_break = 1.0 / sim['t_break']
    
    n_half = n_points // 2
    freqs = np.fft.fftfreq(n_points, d=dt)
    pos_freqs = np.abs(freqs)
    pos_freqs[0] = pos_freqs[1]
    
    t_array = np.arange(n_points)
    time_hours = t_array * dt / 3600.0

    master_seed = int(sim['fixed_seed_value']) if sim['use_fixed_seed'] == 'y' else int(time.time())
    
    # ----------------------------------------------------
    # PRE-COMPUTE CME KINEMATICS & FIRST-HIT (ANCHOR) LOGIC
    # ----------------------------------------------------
    num_probes = 6
    cme_ToA = np.full(num_probes, np.nan)
    cme_impact_dist = np.full(num_probes, np.nan)
    v_init_probes = np.full(num_probes, np.nan)
    
    c_km_s = 299792.458
    au_to_km = 1.495978707e8
    omega_sun_deg_s = np.degrees(bg['omega_sun'])

    if flg['flux_rope'].lower() == 'y':
        cme_cfg = cfg['cme']
        l_cme = np.radians(cme_cfg['lambda_cme_deg'])
        p_cme = np.radians(cme_cfg['phi_cme_deg'])
        hw_cme = np.radians(cme_cfg['half_width_cme_deg'])
        v_apex = cme_cfg['cme_v_apex']
        w_bg_guess = bg['v_slow_target'] # Approx background wind for drag
        gamma_guess = 1e-7 # Mean drag
        
        def dbm_root(t, dist, v0, w, gamma):
            delta_v = v0 - w
            if delta_v == 0: return (w * t) - dist
            drag_term = np.sign(delta_v) * (1.0 / gamma) * np.log(1.0 + gamma * np.abs(delta_v) * t)
            return (w * t + drag_term) - dist

        for i in range(num_probes):
            l_p = np.radians(prbs['lambda_deg'][i])
            p_p = np.radians(prbs['phi_deg'][i])
            r_p_km = prbs['r_au'][i] * au_to_km
            
            cos_alpha = np.sin(p_p)*np.sin(p_cme) + np.cos(p_p)*np.cos(p_cme)*np.cos(l_p - l_cme)
            alpha = np.arccos(np.clip(cos_alpha, -1.0, 1.0))
            
            if alpha < hw_cme:
                # Geometric flattening
                v_init = v_apex * (np.cos(alpha)**cme_cfg['flattening_n'])
                v_init_probes[i] = v_init
                cme_impact_dist[i] = alpha / hw_cme
                
                t_guess = r_p_km / v_init
                try:
                    tt_seconds = fsolve(dbm_root, t_guess, args=(r_p_km, v_init, w_bg_guess, gamma_guess))[0]
                    cme_ToA[i] = tt_seconds
                except:
                    cme_ToA[i] = np.nan
                    
    # Find Anchor Probe (First Hit)
    valid_hits = np.where(~np.isnan(cme_ToA))[0]
    if len(valid_hits) > 0:
        anchor_idx = valid_hits[np.argmin(cme_ToA[valid_hits])]
        toa_anchor = cme_ToA[anchor_idx]
        anchor_center_time_sec = (n_points * dt) / 2.0
        cme_launch_time_sec = anchor_center_time_sec - toa_anchor
    else:
        anchor_idx = -1
        toa_anchor = 0
        cme_launch_time_sec = -1

    # Base CIR Time (at 1 AU, 0 deg)
    rng_shock = np.random.RandomState(master_seed + 1)
    base_cir_idx = int(n_points * 0.1) + int(rng_shock.rand() * (n_points - 2 * int(n_points * 0.1)))
    base_cir_time = base_cir_idx * dt
    
    # Base HCS Time (at 1 AU, 0 deg)
    rng_hcs = np.random.RandomState(master_seed + 2)
    base_hcs_idx = int(n_points * 0.1) + int(rng_hcs.rand() * (n_points - 2 * int(n_points * 0.1)))
    base_hcs_time = base_hcs_idx * dt

    # Data structures to return
    constellation_data = {}

    # ----------------------------------------------------
    # MAIN SIMULATION LOOP OVER THE 6 PROBES
    # ----------------------------------------------------
    for i in range(num_probes):
        probe_seed = master_seed + (i * 100)
        r_au = prbs['r_au'][i]
        lam_deg = prbs['lambda_deg'][i]
        
        # Corotation/Radial delays relative to 1 AU
        delay_rad_sec = ((r_au - 1.0) * au_to_km) / bg['v_slow_target']
        delay_corot_sec = (np.radians(lam_deg) / bg['omega_sun'])
        total_delay = delay_rad_sec + delay_corot_sec
        
        # 1. Background Structure (Shifted)
        v_fast = np.zeros(n_points)
        cir_idx_local = -1
        
        if flg['include_shock'].lower() == 'y':
            cir_time_local = base_cir_time + total_delay
            cir_idx_local = int(cir_time_local / dt)
            v_fast = 0.5 * (1.0 + np.tanh((t_array - (cir_time_local/dt)) / cfg['cir_shock']['shock_width_pts']))
        else:
            v_fast[:] = 1.0 if flg['wind_type'].lower() == 'fast' else 0.0

        v_slow = 1.0 - v_fast
        v_sw_profile = bg['v_slow_target'] * v_slow + bg['v_fast_target'] * v_fast
        
        # Spatial Scaling factors
        scale_r2 = (1.0 / r_au)**2
        scale_r1 = (1.0 / r_au)
        
        r_profile = bg['r_slow'] * v_slow + bg['r_fast'] * v_fast
        mag_comp_profile = bg['mag_comp_slow'] * v_slow + bg['mag_comp_fast'] * v_fast
        n_profile = (bg['n_slow_target'] * v_slow + bg['n_fast_target'] * v_fast) * scale_r2
        t_profile = (bg['t_slow_target'] * v_slow + bg['t_fast_target'] * v_fast) * scale_r1

        # 2. Local Independent Turbulence
        var_b_tot_scaled = bg['var_b_tot'] * scale_r2
        
        var_b_par_f = mag_comp_fast * var_b_tot_scaled
        var_b_perp_f = (1.0 - mag_comp_fast) * var_b_tot_scaled / 2.0
        db_par_f = shape_component(n_points, dt, f_break, p_param, var_b_par_f, probe_seed + 3, pos_freqs, 1)
        db_perp1_f = shape_component(n_points, dt, f_break, p_param, var_b_perp_f, probe_seed + 4, pos_freqs, 1)
        db_perp2_f = shape_component(n_points, dt, f_break, p_param, var_b_perp_f, probe_seed + 5, pos_freqs, 1)
        dn_par_f = shape_component(n_points, dt, f_break, p_param, var_b_par_f, probe_seed + 6, pos_freqs, 1)
        dn_perp1_f = shape_component(n_points, dt, f_break, p_param, var_b_perp_f, probe_seed + 7, pos_freqs, 1)
        dn_perp2_f = shape_component(n_points, dt, f_break, p_param, var_b_perp_f, probe_seed + 8, pos_freqs, 1)

        var_b_par_s = mag_comp_slow * var_b_tot_scaled
        var_b_perp_s = (1.0 - mag_comp_slow) * var_b_tot_scaled / 2.0
        db_par_s = shape_component(n_points, dt, f_break, p_param, var_b_par_s, probe_seed + 9, pos_freqs, 0)
        db_perp1_s = shape_component(n_points, dt, f_break, p_param, var_b_perp_s, probe_seed + 10, pos_freqs, 0)
        db_perp2_s = shape_component(n_points, dt, f_break, p_param, var_b_perp_s, probe_seed + 11, pos_freqs, 0)
        dn_par_s = shape_component(n_points, dt, f_break, p_param, var_b_par_s, probe_seed + 12, pos_freqs, 0)
        dn_perp1_s = shape_component(n_points, dt, f_break, p_param, var_b_perp_s, probe_seed + 13, pos_freqs, 0)
        dn_perp2_s = shape_component(n_points, dt, f_break, p_param, var_b_perp_s, probe_seed + 14, pos_freqs, 0)

        db_par = db_par_f * np.sqrt(v_fast) + db_par_s * np.sqrt(v_slow)
        db_perp1 = db_perp1_f * np.sqrt(v_fast) + db_perp1_s * np.sqrt(v_slow)
        db_perp2 = db_perp2_f * np.sqrt(v_fast) + db_perp2_s * np.sqrt(v_slow)

        dn_par = dn_par_f * np.sqrt(v_fast) + dn_par_s * np.sqrt(v_slow)
        dn_perp1 = dn_perp1_f * np.sqrt(v_fast) + dn_perp1_s * np.sqrt(v_slow)
        dn_perp2 = dn_perp2_f * np.sqrt(v_fast) + dn_perp2_s * np.sqrt(v_slow)

        d_rho_f = shape_component(n_points, dt, f_break, p_param, bg['var_n_tot']*scale_r2, probe_seed + 15, pos_freqs, 1)
        d_rho_s = shape_component(n_points, dt, f_break, p_param, bg['var_n_tot']*scale_r2, probe_seed + 16, pos_freqs, 0)
        d_rho_fluct = d_rho_f * np.sqrt(v_fast) + d_rho_s * np.sqrt(v_slow)

        d_t_f = shape_component(n_points, dt, f_break, p_param, bg['var_t_tot']*scale_r1, probe_seed + 17, pos_freqs, 1)
        d_t_s = shape_component(n_points, dt, f_break, p_param, bg['var_t_tot']*scale_r1, probe_seed + 18, pos_freqs, 0)
        d_t_fluct = d_t_f * np.sqrt(v_fast) + d_t_s * np.sqrt(v_slow)

        scale_v_turb = np.sqrt(bg['var_v_tot'] / var_b_tot_scaled)
        dv_par = scale_v_turb * (r_profile * db_par + np.sqrt(1.0 - r_profile**2) * dn_par)
        dv_perp1 = scale_v_turb * (r_profile * db_perp1 + np.sqrt(1.0 - r_profile**2) * dn_perp1)
        dv_perp2 = scale_v_turb * (r_profile * db_perp2 + np.sqrt(1.0 - r_profile**2) * dn_perp2)

        # Parker Spiral
        psi = np.arctan((bg['omega_sun'] * r_au * au_to_km) / v_sw_profile)
        b0_x = (bg['b0_mag'] * scale_r2) * np.cos(psi)
        b0_y = (bg['b0_mag'] * scale_r1) * np.sin(psi)
        b0_z = np.zeros(n_points)
        b0_mag_local = np.sqrt(b0_x**2 + b0_y**2)

        u_par_x, u_par_y = np.cos(psi), np.sin(psi)
        u_p1_x, u_p1_y = -np.sin(psi), np.cos(psi)

        bx_tmp = b0_x + db_perp1 * u_p1_x
        by_tmp = b0_y + db_perp1 * u_p1_y
        bz_tmp = b0_z + db_perp2 * 1.0

        b_tmp_mag = np.sqrt(bx_tmp**2 + by_tmp**2 + bz_tmp**2)
        b_target = b0_mag_local + db_par

        bx = bx_tmp * (b_target / b_tmp_mag)
        by = by_tmp * (b_target / b_tmp_mag)
        bz = bz_tmp * (b_target / b_tmp_mag)

        vx = v_sw_profile + dv_par * u_par_x + dv_perp1 * u_p1_x
        vy = dv_par * u_par_y + dv_perp1 * u_p1_y
        vz = dv_perp2

        if flg['include_shock'].lower() == 'y':
            cr_shock = cfg['cir_shock']['compression_ratio_shock']
            shock_profile = 1.0 * v_slow + cr_shock * v_fast
            by *= shock_profile
            bz *= shock_profile
            n_profile *= shock_profile
            t_profile *= shock_profile

        # 3. Dynamic CME Injection
        cme_mask = np.zeros(n_points, dtype=bool)
        epd_shock_time_h = -1
        cme_bounds_h = None
        
        if flg['flux_rope'].lower() == 'y' and not np.isnan(cme_ToA[i]):
            cme_cfg = cfg['cme']
            local_cme_center_sec = cme_launch_time_sec + cme_ToA[i] + (cme_cfg['fr_dur_max_h'] * 3600.0 * r_au / 2.0)
            
            # Scales
            r_cme_dur_h = cme_cfg['fr_dur_max_h'] * r_au / 2.0
            impact = cme_impact_dist[i]
            
            if impact < 1.0:
                rope_half_dur = np.sqrt(r_cme_dur_h**2 - (impact*r_cme_dur_h)**2)
                fr_dur_h_local = rope_half_dur * 2.0
                fr_amp_local = (cme_cfg['fr_amp_max'] * scale_r2) * (1.0 - impact**2)
                
                tau_fr = (t_array*dt - local_cme_center_sec) / (fr_dur_h_local * 3600.0 / 2.0 + 1e-10)
                idx_fr = np.where(np.abs(tau_fr) <= 1.0)[0]
                
                if len(idx_fr) > 0:
                    cme_mask[idx_fr] = True
                    cme_bounds_h = (time_hours[idx_fr[0]], time_hours[idx_fr[-1]])
                    decay = np.exp(-cme_cfg['asymmetry_factor'] * (tau_fr[idx_fr] + 1.0) / 2.0)
                    alpha_r = 2.4048 * np.abs(tau_fr[idx_fr])
                    
                    b_axial = fr_amp_local * sp.j0(alpha_r) * decay
                    b_poloidal = fr_amp_local * sp.j1(alpha_r) * np.sign(tau_fr[idx_fr]) * decay
                    
                    theta_fr, phi_fr = np.radians(cme_cfg['theta_fr_deg']), np.radians(cme_cfg['phi_fr_deg'])
                    n_x, n_y, n_z = np.cos(theta_fr), np.sin(theta_fr), 0.0
                    p1_x, p1_y, p1_z = -np.sin(theta_fr), np.cos(theta_fr), 0.0
                    p2_x, p2_y, p2_z = 0.0, 0.0, 1.0
                    
                    pol_p1 = b_poloidal * np.cos(phi_fr)
                    pol_p2 = b_poloidal * np.sin(phi_fr)
                    
                    bx[idx_fr] += b_axial*n_x + pol_p1*p1_x + pol_p2*p2_x
                    by[idx_fr] += b_axial*n_y + pol_p1*p1_y + pol_p2*p2_y
                    bz[idx_fr] += b_axial*n_z + pol_p1*p1_z + pol_p2*p2_z
                    
                    vx[idx_fr] -= cme_cfg['fr_expansion_speed'] * tau_fr[idx_fr]
                    
                    n_profile[idx_fr] *= cme_cfg['fr_density_dip']
                    t_profile[idx_fr] *= cme_cfg['fr_temp_dip']
                    
                cme_start_sec = local_cme_center_sec - (fr_dur_h_local * 3600.0 / 2.0)
                shock_time_sec = cme_start_sec - (cme_cfg['gap_shock_cme_hours'] * 3600.0)
                epd_shock_time_h = shock_time_sec / 3600.0
                
                cr_shock_cme = np.clip(1.2 + ((fr_amp_local / np.mean(b0_mag_local)) * cme_cfg['cme_shock_efficiency']), a_min=None, a_max=3.5)
                shock_profile = 1.0 + (cr_shock_cme - 1.0) * (0.5 * (1.0 + np.tanh((t_array - (shock_time_sec/dt)) / cme_cfg['shock_cme_width_pts'])))
                
                by *= shock_profile
                bz *= shock_profile
                vx += ((cr_shock_cme - 1.0) * 80.0) * (0.5 * (1.0 + np.tanh((t_array - (shock_time_sec/dt)) / cme_cfg['shock_cme_width_pts'])))
                
        # 4. Local HCS Crossing
        hcs_time_h = None
        if flg['include_hcs'].lower() == 'y':
            hcs_time_local = base_hcs_time + total_delay
            hcs_idx_local = int(hcs_time_local / dt)
            if 0 < hcs_idx_local < n_points:
                hcs_time_h = time_hours[hcs_idx_local]
                hcs_profile = -1.0 * np.tanh((t_array - hcs_idx_local) / cfg['hcs']['hcs_width_pts'])
                bx *= hcs_profile
                by *= hcs_profile
                hps_exp = np.exp(-((t_array - hcs_idx_local) / (cfg['hcs']['hcs_width_pts'] * 1.5))**2)
                n_profile += (cfg['hcs']['hps_density_peak'] * scale_r2) * hps_exp
                t_profile -= (t_profile * (1.0 - cfg['hcs']['hps_temp_dip'])) * hps_exp

        n_density = np.clip(n_profile + d_rho_fluct, a_min=0.1, a_max=None)
        t_temperature = np.clip(t_profile + d_t_fluct, a_min=1000.0, a_max=None)
        b = np.sqrt(bx**2 + by**2 + bz**2)
        v = np.sqrt(vx**2 + vy**2 + vz**2)

        # 5. Particle Physics (SEP) with Parker Spiral Length
        epd_cfg = cfg['epd']
        L_parker_km = r_au * au_to_km * np.sqrt(1.0 + (bg['omega_sun'] * r_au * au_to_km / bg['v_slow_target'])**2)
        
        he_delay_hours = (L_parker_km / (epd_cfg['he_beta'] * c_km_s)) / 3600.0
        le_delay_hours = (L_parker_km / (epd_cfg['le_beta'] * c_km_s)) / 3600.0
        
        # Magnetic Connection Amplitude
        if cme_launch_time_sec > 0:
            l_cme_rad = np.radians(cfg['cme']['lambda_cme_deg'])
            lam_conn_rad = np.radians(lam_deg) + (bg['omega_sun'] * r_au * au_to_km / bg['v_slow_target'])
            conn_delta = lam_conn_rad - l_cme_rad
            conn_factor = np.exp(-(conn_delta**2) / (2.0 * np.radians(30.0)**2))
        else:
            conn_factor = 0.0

        f_prompt_he = epd_cfg['he_peak'] * conn_factor
        f_prompt_le = epd_cfg['le_peak'] * conn_factor
        
        flux_he_ideal = generate_sep_profile(t_array, dt, cme_launch_time_sec/3600.0, epd_shock_time_h, he_delay_hours, epd_cfg['he_bg'], f_prompt_he, 0.0, 10.0)
        flux_le_ideal = generate_sep_profile(t_array, dt, cme_launch_time_sec/3600.0, epd_shock_time_h, le_delay_hours, epd_cfg['le_bg'], f_prompt_le, epd_cfg['le_esp'], 15.0)

        # Turb modulation
        sep_turb_he = shape_component(n_points, dt, f_break, p_param, epd_cfg['turb_variance'], probe_seed + 40, pos_freqs, 1)
        flux_he_ideal *= np.exp(sep_turb_he)

        # 6. Instrument Limits
        inst = cfg['instruments']
        bx_acq = apply_sensor_transfer_function(bx, dt, inst['mag_cutoff'], inst['mag_noise'], inst['mag_adc'], inst['mag_fsr'], probe_seed + 29)
        by_acq = apply_sensor_transfer_function(by, dt, inst['mag_cutoff'], inst['mag_noise'], inst['mag_adc'], inst['mag_fsr'], probe_seed + 30)
        bz_acq = apply_sensor_transfer_function(bz, dt, inst['mag_cutoff'], inst['mag_noise'], inst['mag_adc'], inst['mag_fsr'], probe_seed + 31)
        b_acq = np.sqrt(bx_acq**2 + by_acq**2 + bz_acq**2)
        
        flux_he_acq = apply_epd_hardware(flux_he_ideal, dt, inst['epd_gf'], inst['epd_deadtime'], probe_seed + 38)
        
        # Save Probe Data
        constellation_data[f"P{i}"] = {
            'bx': bx_acq, 'by': by_acq, 'bz': bz_acq, 'b': b_acq,
            'v': v, 'n': n_density, 't': t_temperature,
            'f_he': flux_he_acq, 'cme_b': cme_bounds_h, 'hcs_t': hcs_time_h
        }
        
    return constellation_data, time_hours, r_probes, lon_probes, master_seed, anchor_idx

# ======================
# == 6. WEB FRONT-END ==
# ======================

st.title("🛰 SHIELD E2E Constellation Mission Model")
st.markdown("Multipoint dynamic Space Weather simulator. Data from 6 probes propagating along a non-Keplerian Earth orbit.")
st.markdown("---")

if st.button("Run constellation simulation", type="primary"):
    with st.spinner('Propagating Solar Wind, CIRs and CMEs across the constellation...'):
        c_data, t_h, r_p, l_p, m_seed, anchor_idx = esegui_simulazione(cfg)
        
        st.success('Simulazione multi-sonda completata!')
        
        colors = ['tab:red', 'tab:blue', 'tab:green', 'tab:orange', 'tab:purple', 'tab:cyan']
        
        if anchor_idx != -1:
            st.info(f"📍 **First-Hit Probe:** Probe {anchor_idx+1} intercetta la CME per prima. L'evento è ancorato al centro della sua serie temporale.")
            
        fig_B, axs_B = plt.subplots(2, 2, figsize=(12, 8))
        fig_B.suptitle(f"Constellation Magnetic Field (Day {sim_day})")
        for i in range(6):
            axs_B[0,0].plot(t_h, c_data[f"P{i}"]['bx'], color=colors[i], label=f"Probe {i+1}", linewidth=1)
            axs_B[0,1].plot(t_h, c_data[f"P{i}"]['by'], color=colors[i], linewidth=1)
            axs_B[1,0].plot(t_h, c_data[f"P{i}"]['bz'], color=colors[i], linewidth=1)
            axs_B[1,1].plot(t_h, c_data[f"P{i}"]['b'], color=colors[i], linewidth=1)
        axs_B[0,0].set_ylabel("Bx [nT]"); axs_B[0,1].set_ylabel("By [nT]")
        axs_B[1,0].set_ylabel("Bz [nT]"); axs_B[1,1].set_ylabel("|B| [nT]")
        axs_B[0,0].legend()
        
        fig_Pl, axs_Pl = plt.subplots(1, 3, figsize=(15, 4))
        fig_Pl.suptitle("Constellation Solar Wind Plasma")
        for i in range(6):
            axs_Pl[0].plot(t_h, c_data[f"P{i}"]['v'], color=colors[i], label=f"P{i+1}")
            axs_Pl[1].plot(t_h, c_data[f"P{i}"]['n'], color=colors[i])
            axs_Pl[2].plot(t_h, c_data[f"P{i}"]['t'], color=colors[i])
        axs_Pl[0].set_ylabel("Speed [km/s]"); axs_Pl[1].set_ylabel("Density [cm-3]")
        axs_Pl[2].set_ylabel("Temperature [K]"); axs_Pl[2].set_yscale('log')
        axs_Pl[0].legend()
        
        fig_SEP, ax_SEP = plt.subplots(figsize=(10, 4))
        fig_SEP.suptitle("Constellation SEP Flux (>50 MeV)")
        for i in range(6):
            ax_SEP.plot(t_h, c_data[f"P{i}"]['f_he'], color=colors[i], label=f"Probe {i+1}")
        ax_SEP.set_yscale('log'); ax_SEP.set_ylabel("Flux"); ax_SEP.legend()

        fig_orb, ax_orb = plt.subplots(figsize=(6, 6), subplot_kw={'projection': 'polar'})
        ax_orb.set_theta_zero_location('E')
        ax_orb.plot(0, 0, 'yo', markersize=15, label='Sun')
        
        # Earth is at 1 AU, 0 deg
        ax_orb.plot(0, 1.0, 'go', markersize=8, label='Earth')
        
        for i in range(6):
            ax_orb.plot(np.radians(l_p[i]), r_p[i], marker='o', color=colors[i], markersize=6, label=f"P{i+1}")
            
        if cfg['flags']['flux_rope'] == 'y':
            l_cme = np.radians(cfg['cme']['lambda_cme_deg'])
            hw = np.radians(cfg['cme']['half_width_cme_deg'])
            th_cme = np.linspace(l_cme - hw, l_cme + hw, 50)
            ax_orb.fill_between(th_cme, 0, 1.3, color='red', alpha=0.2)
            ax_orb.plot([l_cme, l_cme], [0, 1.3], 'r--', label='CME Axis')

        ax_orb.set_ylim(0, 1.3)
        ax_orb.legend(loc='lower center', bbox_to_anchor=(0.5, -0.2), ncol=4)

        tab1, tab2, tab3 = st.tabs(["Magnetic Field", "Plasma & SEP", "Orbit Geometry"])
        with tab1: st.pyplot(fig_B)
        with tab2: st.pyplot(fig_Pl); st.pyplot(fig_SEP)
        with tab3: st.pyplot(fig_orb)
