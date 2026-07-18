import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import time
import io
import scipy.special as sp
import scipy.signal as signal
from scipy.optimize import fsolve
from waveletFunctions import wavelet

st.set_page_config(page_title="SHIELD E2E Constellation Performance Model", layout="wide")

# ===============================
# == 1. MATHEMATICAL FUNCTIONS ==
# ===============================

def apply_sensor_transfer_function(data, dt, cutoff_hz, noise_sigma, adc_bits, full_scale_range, seed):
    """Physical and acquisition limits of the sensor"""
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
    """Physical flux profile of a Solar Energetic Particle (SEP) event for a given energy channel"""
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
    """Hardware limits of the particle detector (Poisson noise and dead time)"""
    rng = np.random.RandomState(seed)
    expected_counts = ideal_flux * geometric_factor * dt
    expected_counts = np.clip(expected_counts, a_min=0, a_max=None)
    measured_counts = rng.poisson(expected_counts)
    
    true_rate = measured_counts / dt
    obs_rate = true_rate * np.exp(-true_rate * dead_time_sec)
    return obs_rate / geometric_factor

def generate_p_model(n_points, p, seed):
    """Intermittency function (p-model)"""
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
    """Spectral shaping function"""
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
        st.error("Error: constellation_orbits.txt not found! Please generate it before running the app.")
        st.stop()

orbit_data = load_orbit_data()

# Navigation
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

# Main switches
include_shock = st.sidebar.radio("Include CIR shock (slow -> fast)?", ['y', 'n'], horizontal=True, help="Simulates a Corotating Interaction Region (CIR)")
wind_type = 'f'
if include_shock == 'n':
    wind_type = st.sidebar.radio("Background solar wind type", ['Fast', 'Slow'], horizontal=True)

flux_rope = st.sidebar.radio("Include CME flux rope?", ['y', 'n'], horizontal=True, help="Injects a Coronal Mass Ejection (CME) modeled as a magnetic flux rope")
include_hcs = st.sidebar.radio("Include HCS crossing?", ['y', 'n'], horizontal=True, help="Simulates the crossing of the Heliospheric Current Sheet (HCS)")

st.sidebar.markdown("---")

# Expanders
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
    n_fast_target = st.number_input("Fast wind plasma density [cm⁻³]", value=3.0)
    n_slow_target = st.number_input("Slow wind plasma density [cm⁻³]", value=10.0)
    t_fast_target = st.number_input("Fast wind plasma temperature [K]", value=250000.0)
    t_slow_target = st.number_input("Slow wind plasma temperature [K]", value=50000.0)
    b0_mag = st.number_input("Mean magnetic field [nT]", value=7.5)
    var_b_tot = st.number_input("Total variance of magnetic field [nT²]", value=9.0)
    var_v_tot = st.number_input("Total variance of velocity field [(km/s)²]", value=600.0)
    var_n_tot = st.number_input("Variance of plasma density [cm⁻⁶]", value=1.0)
    var_t_tot = st.number_input("Variance of plasma temperature [K²]", value=4.0e8, format="%.1e")
    
    st.markdown("**Turbulence properties**")
    r_fast = st.slider("Fast wind Alfvénicity", 0.0, 1.0, 0.9, step=0.05)
    r_slow = st.slider("Slow wind Alfvénicity", 0.0, 1.0, 0.3, step=0.05)
    mag_comp_fast = st.slider("Fast wind magnetic compressibility", 0.0, 1.0, 0.1, step=0.05)
    mag_comp_slow = st.slider("Slow wind magnetic compressibility", 0.0, 1.0, 0.8, step=0.05)

with st.sidebar.expander("⚡ Corotating Interaction Region (CIR)", expanded=False):
    shock_width_pts = st.number_input("Stream transition width [# points]", value=360.0)
    compression_ratio_shock = st.number_input("CIR shock compression ratio", value=2.5)

with st.sidebar.expander("💥 Coronal Mass Ejection (CME)", expanded=False):
    fr_amp_max = st.number_input("Max B field at 1 au [nT]", value=15.0)
    fr_dur_max_h = st.number_input("Max duration at 1 au [h]", value=15.0)
    fr_expansion_speed = st.number_input("Radial expansion speed [km/s]", value=40.0)
    cme_v_apex = st.number_input("CME Apex initial speed [km/s]", value=1200.0)
    
    st.markdown("**Internal properties & shock**")
    fr_density_dip = st.slider("CME density drop (fraction)", 0.1, 1.0, 0.4)
    fr_temp_dip = st.slider("CME temperature drop (fraction)", 0.05, 1.0, 0.1)
    theta_fr_deg = st.number_input("Flux rope tilt angle (theta) [deg]", value=90.0)
    phi_fr_deg = st.number_input("Flux rope azimuthal angle (phi) [deg]", value=90.0)
    asymmetry_factor = st.number_input("Magnetic asymmetry factor", value=0.0)
    gap_shock_cme_hours = st.number_input("Time gap between shock and CME [h]", value=3.0)
    shock_cme_width_pts = st.number_input("CME shock transition width [# points]", value=2.0)
    cme_shock_efficiency = st.slider("CME shock driving efficiency", 0.0, 1.5, 0.6, step=0.1)

    st.markdown("**CME sheath region**")
    cme_sheath_n_scale = st.number_input("Sheath density fluctuation scale", value=2.0)
    cme_sheath_t_scale = st.number_input("Sheath bulk heating factor", value=2.5)
    cme_sheath_t_fluct_scale = st.number_input("Sheath thermal fluctuation amplitude [K]", value=50000.0)
    cme_sheath_v_par_scale = st.number_input("Sheath parallel velocity turbulence [km/s]", value=40.0)
    cme_sheath_v_perp_scale = st.number_input("Sheath transverse velocity turbulence [km/s]", value=20.0)

    st.markdown("**CME impact geometry**")
    lambda_cme_deg = st.number_input("CME longitude [deg]", value=5.0)
    phi_cme_deg = st.number_input("CME latitude [deg]", value=3.0)
    half_width_cme_deg = st.number_input("CME width [deg]", value=30.0)
    flattening_n = st.slider("Shock flattening factor (n)", 1.0, 4.0, 2.0)

with st.sidebar.expander("〰️ Heliospheric Current Sheet (HCS)", expanded=False):
    hcs_width_pts = st.number_input("HCS transition width [# points]", value=30.0)
    hps_density_peak = st.number_input("HPS density peak [cm⁻³]", value=15.0)
    hps_temp_dip = st.slider("HPS temperature dip (fraction)", 0.1, 0.9, 0.5)

with st.sidebar.expander("☄️ Solar Energetic Particle (SEP)", expanded=False):
    st.markdown("**Particle propagation**")
    epd_turb = st.slider("SEP turbulence variance", 0.0, 2.0, 0.4, step=0.1)

    st.markdown("**High Energy (HE) channel (e.g., >50 MeV)**")
    epd_he_beta = st.number_input("HE speed [frac c]", value=0.30, step=0.05)
    epd_he_bg = st.number_input("HE background flux", value=0.1)
    epd_he_peak = st.number_input("HE prompt peak flux", value=1e3, format="%.1e")

    st.markdown("**Low Energy (LE) channel (e.g., >10 MeV)**")
    epd_le_beta = st.number_input("LE speed [frac c]", value=0.05, step=0.01)
    epd_le_bg = st.number_input("LE background flux", value=1.0)
    epd_le_peak = st.number_input("LE prompt peak flux", value=1e4, format="%.1e")
    epd_le_esp = st.number_input("LE SEP peak flux (at shock)", value=5e3, format="%.1e")

with st.sidebar.expander("🎛️ Instruments specifications", expanded=False):
    st.markdown("**Magnetometer**")
    mag_adc = st.slider("ADC resolution (Mag) [bits]", 8, 24, 16, step=2)
    mag_noise = st.number_input("Noise magnetic field [nT]", value=0.015, format="%.3f")
    mag_cutoff = st.number_input("Cutoff freq (Mag) [Hz]", value=2.0)
    mag_fsr = st.number_input("Full scale range [nT]", value=200.0)

    st.markdown("**Solar wind plasma sensor**")
    swa_adc = st.slider("ADC resolution (Plasma) [bits]", 8, 24, 12, step=2)
    swa_cutoff = st.number_input("Cutoff freq (Plasma) [Hz]", value=0.5)
    swa_noise_v = st.number_input("Noise velocity [km/s]", value=2.0)
    swa_noise_n = st.number_input("Density noise [cm⁻³]", value=0.5)
    swa_noise_t = st.number_input("Temperature noise [K]", value=10000.0)
    swa_fsr_v = st.number_input("FSR (velocity) [km/s]", value=2000.0)
    swa_fsr_n = st.number_input("FSR (density) [cm⁻³]", value=200.0)
    swa_fsr_t = st.number_input("FSR (temperature) [K]", value=2.0e6, format="%.1e")

    st.markdown("**Energetic particle detector**")
    epd_gf = st.number_input("Geometric factor [cm² sr]", value=1.5)
    epd_deadtime = st.number_input("Dead time [μs]", value=10.0) * 1e-6

with st.sidebar.expander("📡 Telemetry & downlink gaps", expanded=False):
    nan_percentage = st.slider("Random telemetry losses [%]", 0.0, 20.0, 2.0, step=0.5)
    num_holes = st.number_input("Number of continuous data gaps", min_value=0, max_value=50, value=3)
    hole_width_pts = st.number_input("Width of continuous gaps [# points]", min_value=10, max_value=1000, value=100)

# Configuration Dictionary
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
        'cme_shock_efficiency': cme_shock_efficiency, 'asymmetry_factor': asymmetry_factor
    },
    'hcs': {'hcs_width_pts': hcs_width_pts, 'hps_density_peak': hps_density_peak, 'hps_temp_dip': hps_temp_dip},
    'epd': {'he_beta': epd_he_beta, 'he_bg': epd_he_bg, 'he_peak': epd_he_peak, 'le_beta': epd_le_beta, 'le_bg': epd_le_bg, 'le_peak': epd_le_peak, 'le_esp': epd_le_esp, 'turb_variance': epd_turb},
    'instruments': {'mag_adc': mag_adc, 'mag_noise': mag_noise, 'mag_cutoff': mag_cutoff, 'mag_fsr': mag_fsr, 'swa_adc': swa_adc, 'swa_cutoff': swa_cutoff, 'swa_noise_v': swa_noise_v, 'swa_noise_n': swa_noise_n, 'swa_noise_t': swa_noise_t, 'swa_fsr_v': swa_fsr_v, 'swa_fsr_n': swa_fsr_n, 'swa_fsr_t': swa_fsr_t, 'epd_gf': epd_gf, 'epd_deadtime': epd_deadtime},
    'telemetry': {'nan_percentage': nan_percentage, 'num_holes': num_holes, 'hole_width_pts': hole_width_pts}
}

# =============================
# == 3. COMPUTATIONAL ENGINE ==
# =============================

def run_simulation(cfg):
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
    
    # Pre-compute CME Kinematics
    num_probes = 6
    cme_ToA = np.full(num_probes, np.nan)
    cme_impact_dist = np.full(num_probes, np.nan)
    v_init_probes = np.full(num_probes, np.nan)
    
    c_km_s = 299792.458
    au_to_km = 1.495978707e8

    if flg['flux_rope'].lower() == 'y':
        cme_cfg = cfg['cme']
        l_cme = np.radians(cme_cfg['lambda_cme_deg'])
        p_cme = np.radians(cme_cfg['phi_cme_deg'])
        hw_cme = np.radians(cme_cfg['half_width_cme_deg'])
        v_apex = cme_cfg['cme_v_apex']
        w_bg_guess = bg['v_slow_target'] 
        gamma_guess = 1e-7 
        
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
                v_init = v_apex * (np.cos(alpha)**cme_cfg['flattening_n'])
                v_init_probes[i] = v_init
                cme_impact_dist[i] = alpha / hw_cme
                t_guess = r_p_km / v_init
                try:
                    tt_seconds = fsolve(dbm_root, t_guess, args=(r_p_km, v_init, w_bg_guess, gamma_guess))[0]
                    cme_ToA[i] = tt_seconds
                except:
                    cme_ToA[i] = np.nan
                    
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

    rng_shock = np.random.RandomState(master_seed + 1)
    base_cir_idx = int(n_points * 0.1) + int(rng_shock.rand() * (n_points - 2 * int(n_points * 0.1)))
    base_cir_time = base_cir_idx * dt
    
    rng_hcs = np.random.RandomState(master_seed + 2)
    base_hcs_idx = int(n_points * 0.1) + int(rng_hcs.rand() * (n_points - 2 * int(n_points * 0.1)))
    base_hcs_time = base_hcs_idx * dt

    constellation_data = {}
    metrics_list = []

    def interpolate_gaps(arr, mask):
        valid_idx = np.where(~mask)[0]
        if len(valid_idx) == 0: return arr
        interp_arr = np.copy(arr)
        missing_idx = np.where(mask)[0]
        interp_arr[mask] = np.interp(missing_idx, valid_idx, arr[valid_idx])
        return interp_arr

    norm_fft = lambda x: np.fft.fft(x - np.mean(x)) / n_points

    n_tau = 12
    tau = 2**np.arange(n_tau)
    tau_minutes = tau * (dt / 60.0)

    # ----------------------------------------------------
    # MAIN SIMULATION LOOP OVER THE 6 PROBES
    # ----------------------------------------------------
    for i in range(num_probes):
        probe_seed = master_seed + (i * 100)
        r_au = prbs['r_au'][i]
        lam_deg = prbs['lambda_deg'][i]
        
        delay_rad_sec = ((r_au - 1.0) * au_to_km) / bg['v_slow_target']
        delay_corot_sec = (np.radians(lam_deg) / bg['omega_sun'])
        total_delay = delay_rad_sec + delay_corot_sec
        
        # 1. Background Structure
        v_fast = np.zeros(n_points)
        if flg['include_shock'].lower() == 'y':
            cir_time_local = base_cir_time + total_delay
            v_fast = 0.5 * (1.0 + np.tanh((t_array - (cir_time_local/dt)) / cfg['cir_shock']['shock_width_pts']))
        else:
            v_fast[:] = 1.0 if flg['wind_type'].lower() == 'fast' else 0.0

        v_slow = 1.0 - v_fast
        v_sw_profile = bg['v_slow_target'] * v_slow + bg['v_fast_target'] * v_fast
        
        scale_r2 = (1.0 / r_au)**2
        scale_r1 = (1.0 / r_au)
        
        r_profile = bg['r_slow'] * v_slow + bg['r_fast'] * v_fast
        mag_comp_profile = bg['mag_comp_slow'] * v_slow + bg['mag_comp_fast'] * v_fast
        n_profile = (bg['n_slow_target'] * v_slow + bg['n_fast_target'] * v_fast) * scale_r2
        t_profile = (bg['t_slow_target'] * v_slow + bg['t_fast_target'] * v_fast) * scale_r1

        # 2. Turbulence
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

        # 3. CME Injection
        cme_mask = np.zeros(n_points, dtype=bool)
        epd_shock_time_h = -1
        cme_bounds_h = None
        sheath_bounds_h = None
        
        if flg['flux_rope'].lower() == 'y' and not np.isnan(cme_ToA[i]):
            cme_cfg = cfg['cme']
            local_cme_center_sec = cme_launch_time_sec + cme_ToA[i] + (cme_cfg['fr_dur_max_h'] * 3600.0 * r_au / 2.0)
            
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
                shock_profile_cme = 1.0 + (cr_shock_cme - 1.0) * (0.5 * (1.0 + np.tanh((t_array - (shock_time_sec/dt)) / cme_cfg['shock_cme_width_pts'])))
                
                by *= shock_profile_cme
                bz *= shock_profile_cme
                vx += ((cr_shock_cme - 1.0) * 80.0) * (0.5 * (1.0 + np.tanh((t_array - (shock_time_sec/dt)) / cme_cfg['shock_cme_width_pts'])))

                # Sheath turbulence
                shock_cme_idx = int(shock_time_sec / dt)
                cme_start_idx = int(cme_start_sec / dt)
                if shock_cme_idx > 0 and cme_start_idx > shock_cme_idx:
                    sheath_len = cme_start_idx - shock_cme_idx
                    sheath_idx = shock_cme_idx + np.arange(sheath_len)
                    if len(sheath_idx) > 0:
                        sheath_bounds_h = (time_hours[sheath_idx[0]], time_hours[sheath_idx[-1]])
                        sheath_turbulence = 1.0 + (cr_shock_cme - 1.0) * 0.4
                        noise_amp = (cr_shock_cme - 1.0) * 0.3
                        bx[sheath_idx] *= (1.0 + np.random.RandomState(probe_seed + 19).randn(sheath_len) * (noise_amp / 2.0))
                        by[sheath_idx] *= sheath_turbulence * (1.0 + np.random.RandomState(probe_seed + 20).randn(sheath_len) * noise_amp)
                        bz[sheath_idx] *= sheath_turbulence * (1.0 + np.random.RandomState(probe_seed + 21).randn(sheath_len) * noise_amp)
                        vx[sheath_idx] += np.random.RandomState(probe_seed + 22).randn(sheath_len) * noise_amp * cme_cfg['cme_sheath_v_par_scale']
                        vy[sheath_idx] += np.random.RandomState(probe_seed + 23).randn(sheath_len) * noise_amp * cme_cfg['cme_sheath_v_perp_scale']
                        vz[sheath_idx] += np.random.RandomState(probe_seed + 24).randn(sheath_len) * noise_amp * cme_cfg['cme_sheath_v_perp_scale']
                        n_profile[sheath_idx] *= shock_profile_cme[sheath_idx]
                        d_rho_fluct[sheath_idx] += np.random.RandomState(probe_seed + 25).randn(sheath_len) * noise_amp * cme_cfg['cme_sheath_n_scale']
                        t_profile[sheath_idx] *= shock_profile_cme[sheath_idx] * cme_cfg['cme_sheath_t_scale']
                        d_t_fluct[sheath_idx] += np.random.RandomState(probe_seed + 26).randn(sheath_len) * noise_amp * cme_cfg['cme_sheath_t_fluct_scale']
                
        # 4. HCS Crossing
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

        # 5. Particle Physics (SEP)
        epd_cfg = cfg['epd']
        L_parker_km = r_au * au_to_km * np.sqrt(1.0 + (bg['omega_sun'] * r_au * au_to_km / bg['v_slow_target'])**2)
        
        he_delay_hours = (L_parker_km / (epd_cfg['he_beta'] * c_km_s)) / 3600.0
        le_delay_hours = (L_parker_km / (epd_cfg['le_beta'] * c_km_s)) / 3600.0
        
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

        sep_turb_he = shape_component(n_points, dt, f_break, p_param, epd_cfg['turb_variance'], probe_seed + 40, pos_freqs, 1)
        sep_turb_le = shape_component(n_points, dt, f_break, p_param, epd_cfg['turb_variance'], probe_seed + 41, pos_freqs, 1)
        flux_he_ideal *= np.exp(sep_turb_he)
        flux_le_ideal *= np.exp(sep_turb_le)

        # 6. Instrument Acquisition
        inst = cfg['instruments']
        bx_acq = apply_sensor_transfer_function(bx, dt, inst['mag_cutoff'], inst['mag_noise'], inst['mag_adc'], inst['mag_fsr'], probe_seed + 29)
        by_acq = apply_sensor_transfer_function(by, dt, inst['mag_cutoff'], inst['mag_noise'], inst['mag_adc'], inst['mag_fsr'], probe_seed + 30)
        bz_acq = apply_sensor_transfer_function(bz, dt, inst['mag_cutoff'], inst['mag_noise'], inst['mag_adc'], inst['mag_fsr'], probe_seed + 31)
        b_acq = np.sqrt(bx_acq**2 + by_acq**2 + bz_acq**2)
        
        vx_acq = apply_sensor_transfer_function(vx, dt, inst['swa_cutoff'], inst['swa_noise_v'], inst['swa_adc'], inst['swa_fsr_v'], probe_seed + 32)
        vy_acq = apply_sensor_transfer_function(vy, dt, inst['swa_cutoff'], inst['swa_noise_v'], inst['swa_adc'], inst['swa_fsr_v'], probe_seed + 33)
        vz_acq = apply_sensor_transfer_function(vz, dt, inst['swa_cutoff'], inst['swa_noise_v'], inst['swa_adc'], inst['swa_fsr_v'], probe_seed + 34)
        v_acq = np.sqrt(vx_acq**2 + vy_acq**2 + vz_acq**2)
        
        n_acq = np.clip(apply_sensor_transfer_function(n_density, dt, inst['swa_cutoff'], inst['swa_noise_n'], inst['swa_adc'], inst['swa_fsr_n'], probe_seed + 35), a_min=0.1, a_max=None)
        t_acq = np.clip(apply_sensor_transfer_function(t_temperature, dt, inst['swa_cutoff'], inst['swa_noise_t'], inst['swa_adc'], inst['swa_fsr_t'], probe_seed + 36), a_min=1000.0, a_max=None)

        flux_he_acq = apply_epd_hardware(flux_he_ideal, dt, inst['epd_gf'], inst['epd_deadtime'], probe_seed + 38)
        flux_le_acq = apply_epd_hardware(flux_le_ideal, dt, inst['epd_gf'], inst['epd_deadtime'], probe_seed + 39)

        # 7. Telemetry Gaps & Interpolation
        gap_mask = np.zeros(n_points, dtype=bool)
        rng_gaps = np.random.RandomState(probe_seed + 27)

        num_nans = int((cfg['telemetry']['nan_percentage'] / 100.0) * n_points)
        nan_indices = rng_gaps.choice(n_points, num_nans, replace=False)
        gap_mask[nan_indices] = True
        for _ in range(cfg['telemetry']['num_holes']):
            hole_start = rng_gaps.randint(0, max(1, n_points - cfg['telemetry']['hole_width_pts']))
            gap_mask[hole_start : hole_start + cfg['telemetry']['hole_width_pts']] = True

        bx_dl, by_dl, bz_dl, b_dl = np.where(gap_mask, np.nan, bx_acq), np.where(gap_mask, np.nan, by_acq), np.where(gap_mask, np.nan, bz_acq), np.where(gap_mask, np.nan, b_acq)
        vx_dl, vy_dl, vz_dl, v_dl = np.where(gap_mask, np.nan, vx_acq), np.where(gap_mask, np.nan, vy_acq), np.where(gap_mask, np.nan, vz_acq), np.where(gap_mask, np.nan, v_acq)
        n_dl, t_dl = np.where(gap_mask, np.nan, n_acq), np.where(gap_mask, np.nan, t_acq)
        f_he_dl, f_le_dl = np.where(gap_mask, np.nan, flux_he_acq), np.where(gap_mask, np.nan, flux_le_acq)

        bx_int, by_int, bz_int = interpolate_gaps(bx_dl, gap_mask), interpolate_gaps(by_dl, gap_mask), interpolate_gaps(bz_dl, gap_mask)
        vx_int, vy_int, vz_int = interpolate_gaps(vx_dl, gap_mask), interpolate_gaps(vy_dl, gap_mask), interpolate_gaps(vz_dl, gap_mask)
        n_int, t_int = interpolate_gaps(n_dl, gap_mask), interpolate_gaps(t_dl, gap_mask)
        b_int = np.sqrt(bx_int**2 + by_int**2 + bz_int**2)
        v_int = np.sqrt(vx_int**2 + vy_int**2 + vz_int**2)

        # 8. PSD & Flatness
        fft_bx, fft_by, fft_bz = norm_fft(bx_int), norm_fft(by_int), norm_fft(bz_int)
        fft_vx, fft_vy, fft_vz = norm_fft(vx_int), norm_fft(vy_int), norm_fft(vz_int)
        fft_b_mag, fft_rho, fft_t = norm_fft(b_int), norm_fft(n_int), norm_fft(t_int)

        psd_com_b = (np.abs(fft_b_mag[1:n_half])**2) * 2.0 * dt * n_points
        psd_dir_b = (np.abs(fft_bx[1:n_half])**2 + np.abs(fft_by[1:n_half])**2 + np.abs(fft_bz[1:n_half])**2) * 2.0 * dt * n_points
        psd_dir_v = (np.abs(fft_vx[1:n_half])**2 + np.abs(fft_vy[1:n_half])**2 + np.abs(fft_vz[1:n_half])**2) * 2.0 * dt * n_points
        psd_rho = (np.abs(fft_rho[1:n_half])**2) * 2.0 * dt * n_points
        psd_t = (np.abs(fft_t[1:n_half])**2) * 2.0 * dt * n_points

        mag_comp = psd_com_b / psd_dir_b

        flat_b, flat_v, flat_rho, flat_t = np.zeros(n_tau), np.zeros(n_tau), np.zeros(n_tau), np.zeros(n_tau)
        for k in range(n_tau):
            tk = int(tau[k])
            flat_b[k] = np.mean(np.abs(b_int[tk:] - b_int[:-tk])**4) / (np.mean(np.abs(b_int[tk:] - b_int[:-tk])**2)**2)
            flat_v[k] = np.mean(np.abs(v_int[tk:] - v_int[:-tk])**4) / (np.mean(np.abs(v_int[tk:] - v_int[:-tk])**2)**2)
            flat_rho[k] = np.mean(np.abs(n_int[tk:] - n_int[:-tk])**4) / (np.mean(np.abs(n_int[tk:] - n_int[:-tk])**2)**2)
            flat_t[k] = np.mean(np.abs(t_int[tk:] - t_int[:-tk])**4) / (np.mean(np.abs(t_int[tk:] - t_int[:-tk])**2)**2)

        # Collect metrics
        beta_p = 3.4689e-5 * (n_density * t_temperature) / (b**2 + 1e-5)
        metrics_list.append({
            'beta': float(np.mean(beta_p)), 'b': float(np.mean(b)), 'v': float(np.mean(v)),
            'n': float(np.mean(n_density)), 't': float(np.mean(t_temperature)), 'comp': float(np.mean(mag_comp))
        })

        # Save Probe Data
        constellation_data[f"P{i}"] = {
            'bx': bx, 'by': by, 'bz': bz, 'b': b, 'vx': vx, 'vy': vy, 'vz': vz, 'v': v, 'n': n_density, 't': t_temperature,
            'bx_acq': bx_acq, 'by_acq': by_acq, 'bz_acq': bz_acq, 'b_acq': b_acq, 'vx_acq': vx_acq, 'vy_acq': vy_acq, 'vz_acq': vz_acq, 'v_acq': v_acq, 'n_acq': n_acq, 't_acq': t_acq,
            'bx_dl': bx_dl, 'by_dl': by_dl, 'bz_dl': bz_dl, 'b_dl': b_dl, 'vx_dl': vx_dl, 'vy_dl': vy_dl, 'vz_dl': vz_dl, 'v_dl': v_dl, 'n_dl': n_dl, 't_dl': t_dl,
            'f_he': flux_he_ideal, 'f_le': flux_le_ideal, 'f_he_acq': flux_he_acq, 'f_le_acq': flux_le_acq, 'f_he_dl': f_he_dl, 'f_le_dl': f_le_dl,
            'psd_b': psd_dir_b, 'psd_v': psd_dir_v, 'psd_n': psd_rho, 'psd_t': psd_t, 'mag_comp': mag_comp,
            'flat_b': flat_b, 'flat_v': flat_v, 'flat_n': flat_rho, 'flat_t': flat_t,
            'by_int': by_int, 'bz_int': bz_int,
            'cme_b': cme_bounds_h, 'sheath_b': sheath_bounds_h, 'hcs_t': hcs_time_h, 'shock_t': epd_shock_time_h
        }

    # 9. Magnetic Helicity (Anchor Probe Only to save performance)
    target_probe = anchor_idx if anchor_idx != -1 else 0
    by_interp = constellation_data[f"P{target_probe}"]['by_int']
    bz_interp = constellation_data[f"P{target_probe}"]['bz_int']
    v_mean_target = np.mean(constellation_data[f"P{target_probe}"]['v']) * 1e3
    
    small_scale_h, large_scale_h, dj, pad, mother, sec_per_hour = 4.0, 64.0, 0.125, 1, 'PAUL', 3600.0
    s0, s1 = small_scale_h * sec_per_hour, large_scale_h * sec_per_hour
    J = int(np.log2(s1 / s0) / dj)

    wave_by, period, scale, coi = wavelet(by_interp, dt, pad, dj, s0, J, mother)
    wave_bz, _, _, _ = wavelet(bz_interp, dt, pad, dj, s0, J, mother)
    wave_by *= np.sqrt(2.0 * dt)
    wave_bz *= np.sqrt(2.0 * dt)
    hm = 2.0 * np.imag(wave_bz * np.conj(wave_by))
    
    scale_mat = np.tile(scale, (n_points, 1)).T
    hm = hm * scale_mat * v_mean_target / (2.0 * np.pi)
    gws_hm = np.sum(np.abs(hm), axis=1) / n_points
    hm = hm / gws_hm[:, None]

    scale_h = scale / sec_per_hour
    where_scale = np.where((scale_h >= small_scale_h) & (scale_h <= large_scale_h))[0]
    scale_avg_hm = np.zeros(n_points)
    for i in range(n_points):
        scale_avg_hm[i] = np.trapezoid(hm[where_scale, i], scale_h[where_scale]) / (large_scale_h - small_scale_h)

    # 10. Drag-Based Model (DBM) Forecast
    dbm_results = []
    for i in range(num_probes):
        if flg['flux_rope'].lower() == 'y' and constellation_data[f"P{i}"]['cme_b'] is not None:
            v0_cme = np.nanmax(constellation_data[f"P{i}"]['v']) 
            w_bg = np.mean(constellation_data[f"P{i}"]['v']) 
            gamma = 1.0e-7 
            r0_km = prbs['r_au'][i] * au_to_km
            r_target_km = 1.0 * au_to_km
            dist_to_go = r_target_km - r0_km
            
            def dbm_root_fc(t):
                delta_v = v0_cme - w_bg
                drag_term = np.sign(delta_v) * (1.0 / gamma) * np.log(1.0 + gamma * np.abs(delta_v) * t)
                return (w_bg * t + drag_term) - dist_to_go
                
            if dist_to_go > 0:
                t_guess = dist_to_go / v0_cme
                try:
                    tt_hours = fsolve(dbm_root_fc, t_guess)[0] / 3600.0
                except:
                    tt_hours = np.nan
            else:
                tt_hours = 0.0
            dbm_results.append({'v0': v0_cme, 'w': w_bg, 'gamma': gamma, 'tt': tt_hours})
        else:
            dbm_results.append({'v0': np.nan, 'w': np.nan, 'gamma': np.nan, 'tt': np.nan})

    avg_metrics = {k: np.mean([m[k] for m in metrics_list]) for k in metrics_list[0].keys()}
    
    return constellation_data, time_hours, r_probes, lon_probes, master_seed, anchor_idx, avg_metrics, hm, scale_avg_hm, scale_h, dbm_results, pos_freqs, tau_minutes

# ======================
# == 6. WEB FRONT-END ==
# ======================

st.title("🛰 SHIELD E2E Constellation Mission Model")
st.markdown("""
This *End-to-End* Multi-Spacecraft simulator generates high-resolution synthetic time series of the solar wind and main heliospheric transients across a 6-probe constellation. It provides complete data acquisition, telemetry downlink, and Space Weather predictive tools.
""")
st.markdown("---")
st.write("Use the sidebar to configure the constellation geometry, transients, and solar wind properties.")

if st.button("Run constellation simulation", type="primary"):
    with st.spinner('Propagating MHD turbulent cascade and solar wind transients across 6 probes...'):
        c_data, t_h, r_p, l_p, m_seed, anchor_idx, metrics, hm, scale_avg_hm, scale_h, dbm_results, freqs_plot, tau_mins = run_simulation(cfg)
        st.success('Constellation simulation successfully completed!')

        if anchor_idx != -1:
            st.info(f"📍 **First-Hit Probe:** Probe {anchor_idx+1} intercepts the CME first. The event is anchored to the center of its time series.")

        # Quick-look
        st.markdown("### 📊 Constellation Average Physical Parameters")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric(label="Mean plasma beta ⟨β⟩", value=f"{metrics['beta']:.3f}")
        col2.metric(label="Mean magnetic field ⟨|B|⟩", value=f"{metrics['b']:.2f} nT")
        col3.metric(label="Mean solar wind speed ⟨|V|⟩", value=f"{metrics['v']:.1f} km/s")
        col4.metric(label="Mean plasma density ⟨n⟩", value=f"{metrics['n']:.2f} cm⁻³")
        st.markdown("---")

        colors = ['tab:red', 'tab:blue', 'tab:green', 'tab:orange', 'tab:purple', 'tab:cyan']
        
        def plot_constellation(ax, key_dict, ylabel, is_log=False):
            for i in range(6):
                ax.plot(t_h, c_data[f"P{i}"][key_dict], color=colors[i], label=f"Probe {i+1}", linewidth=1)
            ax.set_ylabel(ylabel)
            ax.set_xlabel(r'$Time\,\,[h]$')
            if is_log: ax.set_yscale('log')
            ax.set_xlim(0, max(t_h))
            
        def plot_psd_constellation(ax, key_dict, ylabel):
            for i in range(6):
                ax.loglog(freqs_plot[1:len(freqs_plot)//2], c_data[f"P{i}"][key_dict], color=colors[i], linewidth=1, alpha=0.8)
            ax.set_ylabel(ylabel)
            ax.set_xlabel(r'$Frequency\,\,[Hz]$')
            
        def plot_flat_constellation(ax, key_dict, ylabel):
            for i in range(6):
                ax.semilogx(tau_mins, c_data[f"P{i}"][key_dict], color=colors[i], marker='o', markersize=4, label=f"P{i+1}")
            ax.axhline(3.0, color='k', linestyle='--')
            ax.set_ylabel(ylabel)
            ax.set_xlabel(r'$Time scale$ [min]')

        tab_main_1, tab_main_2, tab_main_3, tab_main_4 = st.tabs(["**(1) Simulated data**", "**(2) Acquired data**", "**(3) Downlink to Earth**", "**(4) Ground segment**"])

        with tab_main_1:
            tab_CME, tab_B, tab_V, tab_Density, tab_Temp, tab_EPD = st.tabs(["Orbit geometry", "Magnetic field", "Solar wind velocity", "Density", "Temperature", "Particle"])
            
            with tab_B:
                fig, axs = plt.subplots(2, 2, figsize=(10, 8))
                plot_constellation(axs[0,0], 'bx', 'Bx [nT]'); axs[0,0].legend(loc='upper right', fontsize='x-small')
                plot_constellation(axs[0,1], 'by', 'By [nT]')
                plot_constellation(axs[1,0], 'bz', 'Bz [nT]')
                plot_constellation(axs[1,1], 'b', '|B| [nT]')
                st.pyplot(fig); st.caption("Simulated ideal magnetic field for the entire constellation.")
                
                fig2, axs2 = plt.subplots(1, 3, figsize=(15, 4))
                plot_psd_constellation(axs2[0], 'psd_b', 'PSD B [nT^2/Hz]')
                for i in range(6): axs2[1].loglog(freqs_plot[1:len(freqs_plot)//2], c_data[f"P{i}"]['mag_comp'], color=colors[i], alpha=0.5)
                axs2[1].set_ylabel("Magnetic Compressibility")
                plot_flat_constellation(axs2[2], 'flat_b', 'Flatness B')
                st.pyplot(fig2)

            with tab_V:
                fig, axs = plt.subplots(2, 2, figsize=(10, 8))
                plot_constellation(axs[0,0], 'vx', 'Vx [km/s]'); axs[0,0].legend(loc='upper right', fontsize='x-small')
                plot_constellation(axs[0,1], 'vy', 'Vy [km/s]')
                plot_constellation(axs[1,0], 'vz', 'Vz [km/s]')
                plot_constellation(axs[1,1], 'v', '|V| [km/s]')
                st.pyplot(fig)
                
                fig2, axs2 = plt.subplots(1, 2, figsize=(12, 4))
                plot_psd_constellation(axs2[0], 'psd_v', 'PSD V [(km/s)^2/Hz]')
                plot_flat_constellation(axs2[1], 'flat_v', 'Flatness V')
                st.pyplot(fig2)

            with tab_Density:
                fig, axs = plt.subplots(1, 3, figsize=(15, 4))
                plot_constellation(axs[0], 'n', 'Density [cm^-3]')
                plot_psd_constellation(axs[1], 'psd_n', 'PSD n [cm^-6/Hz]')
                plot_flat_constellation(axs[2], 'flat_n', 'Flatness n')
                st.pyplot(fig)

            with tab_Temp:
                fig, axs = plt.subplots(1, 3, figsize=(15, 4))
                plot_constellation(axs[0], 't', 'Temperature [K]', is_log=True)
                plot_psd_constellation(axs[1], 'psd_t', 'PSD T [K^2/Hz]')
                plot_flat_constellation(axs[2], 'flat_t', 'Flatness T')
                st.pyplot(fig)

            with tab_EPD:
                fig, axs = plt.subplots(2, 1, figsize=(12, 8))
                plot_constellation(axs[0], 'f_he', 'HE Flux (>50 MeV)', is_log=True)
                plot_constellation(axs[1], 'f_le', 'LE Flux (>10 MeV)', is_log=True)
                st.pyplot(fig)

            with tab_CME:
                col_fig, _ = st.columns([2, 1])
                with col_fig:
                    fig_orb, ax_orb = plt.subplots(figsize=(6, 6), subplot_kw={'projection': 'polar'})
                    ax_orb.set_theta_zero_location('E')
                    ax_orb.plot(0, 0, 'yo', markersize=15, label='Sun')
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
                    st.pyplot(fig_orb)

        with tab_main_2:
            tab_B_acq, tab_V_acq, tab_Density_acq, tab_Temp_acq, tab_EPD_acq = st.tabs(["Magnetic field", "Solar wind velocity", "Density", "Temperature", "Particle"])
            with tab_B_acq:
                fig, axs = plt.subplots(2, 2, figsize=(10, 8))
                plot_constellation(axs[0,0], 'bx_acq', 'Bx [nT]'); axs[0,0].legend(loc='upper right', fontsize='x-small')
                plot_constellation(axs[0,1], 'by_acq', 'By [nT]')
                plot_constellation(axs[1,0], 'bz_acq', 'Bz [nT]')
                plot_constellation(axs[1,1], 'b_acq', '|B| [nT]')
                st.pyplot(fig)
            with tab_V_acq:
                fig, axs = plt.subplots(2, 2, figsize=(10, 8))
                plot_constellation(axs[0,0], 'vx_acq', 'Vx [km/s]')
                plot_constellation(axs[0,1], 'vy_acq', 'Vy [km/s]')
                plot_constellation(axs[1,0], 'vz_acq', 'Vz [km/s]')
                plot_constellation(axs[1,1], 'v_acq', '|V| [km/s]')
                st.pyplot(fig)
            with tab_Density_acq:
                fig, ax = plt.subplots(figsize=(12, 4))
                plot_constellation(ax, 'n_acq', 'Acq Density [cm^-3]')
                st.pyplot(fig)
            with tab_Temp_acq:
                fig, ax = plt.subplots(figsize=(12, 4))
                plot_constellation(ax, 't_acq', 'Acq Temperature [K]', is_log=True)
                st.pyplot(fig)
            with tab_EPD_acq:
                fig, ax = plt.subplots(figsize=(12, 4))
                plot_constellation(ax, 'f_he_acq', 'Acq HE Flux', is_log=True)
                st.pyplot(fig)

        with tab_main_3:
            tab_B_dl, tab_V_dl, tab_Density_Temp_dl, tab_EPD_dl = st.tabs(["Magnetic field", "Solar wind velocity", "Density & temperature", "Particle"])
            with tab_B_dl:
                fig, axs = plt.subplots(2, 2, figsize=(10, 8))
                plot_constellation(axs[0,0], 'bx_dl', 'Bx [nT]'); axs[0,0].legend(loc='upper right', fontsize='x-small')
                plot_constellation(axs[0,1], 'by_dl', 'By [nT]')
                plot_constellation(axs[1,0], 'bz_dl', 'Bz [nT]')
                plot_constellation(axs[1,1], 'b_dl', '|B| [nT]')
                st.pyplot(fig)
            with tab_V_dl:
                fig, axs = plt.subplots(2, 2, figsize=(10, 8))
                plot_constellation(axs[0,0], 'vx_dl', 'Vx [km/s]')
                plot_constellation(axs[0,1], 'vy_dl', 'Vy [km/s]')
                plot_constellation(axs[1,0], 'vz_dl', 'Vz [km/s]')
                plot_constellation(axs[1,1], 'v_dl', '|V| [km/s]')
                st.pyplot(fig)
            with tab_Density_Temp_dl:
                fig, axs = plt.subplots(1, 2, figsize=(12, 4))
                plot_constellation(axs[0], 'n_dl', 'Density [cm^-3]')
                plot_constellation(axs[1], 't_dl', 'Temperature [K]', is_log=True)
                st.pyplot(fig)
            with tab_EPD_dl:
                fig, ax = plt.subplots(figsize=(12, 4))
                plot_constellation(ax, 'f_he_dl', 'HE Flux DL', is_log=True)
                st.pyplot(fig)

        with tab_main_4:
            tab_cme_det, tab_DBM_TT_pred = st.tabs(["CME detection (Anchor Probe)", "DBM-based prediction of CME transit time"])
            
            with tab_cme_det:
                # Add this line to define target_probe in the global scope!
                target_probe = anchor_idx if anchor_idx != -1 else 0 
                
                st.write(f"Magnetic helicity-based detection at Target Probe {target_probe + 1}")
                log_scales_h = np.log2(scale_h)
                levels = 50
                max_hm = np.nanmax(np.abs(hm))
                contour_levels = np.linspace(-max_hm, max_hm, levels)

                fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(10, 8), gridspec_kw={'height_ratios': [2, 1]})
                cf = ax_top.contourf(t_h, log_scales_h, hm, levels=contour_levels, cmap='RdBu_r', vmin=-max_hm, vmax=max_hm)
                ax_top.set_ylim(np.log2(64.0), np.log2(4.0))
                ax_top.set_yticks(np.log2([4, 8, 16, 32, 64]))
                ax_top.set_yticklabels([4, 8, 16, 32, 64])
                ax_top.set_ylabel(r'$Scale\,\,[h]$')
                ax_top.set_title(r'$Magnetic\,\,helicity\,\,spectrogram$')
                ax_top.set_xlim(min(t_h), max(t_h))
                cbar = fig.colorbar(cf, ax=ax_top, location='top', pad=0.08)
                cbar.set_label(r'$H_{m}\,\,[nT^{2}\,\,s\,\,Hz^{-8/3}]$')

                ax_bot.plot(t_h, scale_avg_hm, 'k-')
                ax_bot.axhline(0, color='r', linestyle='--')
                ax_bot.set_xlim(min(t_h), max(t_h))
                ax_bot.set_xlabel(r'$Time\,\,[h]$')
                ax_bot.set_ylabel('Scale-avg $H_m$')
                st.pyplot(fig)

            with tab_DBM_TT_pred:
                st.markdown("### 🏎️ Drag-Based Model (DBM) Forecast to 1 AU")
                for i, d in enumerate(dbm_results):
                    if not np.isnan(d['tt']) and d['tt'] > 0:
                        st.write(f"**Probe {i+1} Prediction:**")
                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric(label="Initial velocity", value=f"{d['v0']:.1f} km/s")
                        c2.metric(label="BG speed", value=f"{d['w']:.1f} km/s")
                        c3.metric(label="Drag (γ)", value=f"{d['gamma']:.2e} km⁻¹")
                        c4.metric(label="Transit time", value=f"{d['tt']:.1f} h", delta=f"{d['tt']/24.0:.1f} days", delta_color="off")
                    else:
                        st.info(f"💡 No CME impact predicted for Probe {i+1} or Earth is reached.")
                        
        # Download Data preparation
        out_arrays = [t_h]
        headers = ["Time_[h]"]
        
        for i in range(num_probes):
            pr_cols = [c_data[f"P{i}"]['bx'], c_data[f"P{i}"]['by'], c_data[f"P{i}"]['bz'], c_data[f"P{i}"]['b'],
                       c_data[f"P{i}"]['vx'], c_data[f"P{i}"]['vy'], c_data[f"P{i}"]['vz'], c_data[f"P{i}"]['v'],
                       c_data[f"P{i}"]['n'], c_data[f"P{i}"]['t'], c_data[f"P{i}"]['f_he'], c_data[f"P{i}"]['f_le']]
            pr_heads = [f"P{i+1}_Bx_[nT]", f"P{i+1}_By_[nT]", f"P{i+1}_Bz_[nT]", f"P{i+1}_B_[nT]",
                        f"P{i+1}_Vx_[km/s]", f"P{i+1}_Vy_[km/s]", f"P{i+1}_Vz_[km/s]", f"P{i+1}_V_[km/s]",
                        f"P{i+1}_Density_[cm^-3]", f"P{i+1}_Temp_[K]", f"P{i+1}_EPD_HE", f"P{i+1}_EPD_LE"]
            out_arrays.extend(pr_cols)
            headers.extend(pr_heads)

        out_data = np.column_stack(out_arrays)
        full_header = " ".join(headers)
        
        buffer = io.StringIO()
        np.savetxt(buffer, out_data, fmt="%.6f", header=full_header, comments="# ")

        st.download_button(
            label="💾 Download complete constellation data set (txt)",
            data=buffer.getvalue(),
            file_name=f"shield_constellation_{m_seed}.txt",
            mime="text/plain"
        )
