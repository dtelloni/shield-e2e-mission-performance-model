import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import time
import io
import scipy.special as sp
import scipy.signal as signal
from scipy.optimize import fsolve
from waveletFunctions import wavelet

st.set_page_config(page_title="SHIELD E2E Mission Performance Model", layout="wide")

# ==============
# == 1. LOGIN ==
# ==============

def check_password():

     def password_entered():
         username = "dtelloni"
         password = "_E2E_Slrrbtr_"

         if st.session_state["username"] == username and st.session_state["password"] == password:
             st.session_state["password_correct"] = True

             del st.session_state["password"]
             del st.session_state["username"]
         else:
             st.session_state["password_correct"] = False

     if "password_correct" not in st.session_state:
         st.title("🔒 Restricted access")
         st.text_input("Username", key="username")
         st.text_input("Password", type="password", key="password")
         st.button("Log in", on_click=password_entered)
         return False

     elif not st.session_state["password_correct"]:
         st.title("🔒 Restricted access")
         st.text_input("Username", key="username")
         st.text_input("Password", type="password", key="password")
         st.button("Accedi", on_click=password_entered)
         st.error("⛔️ Incorrect username or password")
         return False

     else:
         return True

if not check_password():
     st.stop()

# ===============================
# == 2. MATHEMATICAL FUNCTIONS ==
# ===============================

def apply_sensor_transfer_function(data, dt, cutoff_hz, noise_sigma, adc_bits, full_scale_range, seed):
    """Physical and acquisition limits of the sensor"""
    # 1. Low-pass filter (bandwidth limitation)
    nyquist = 0.5 / dt
    if 0 < cutoff_hz < nyquist:
        b, a = signal.butter(4, cutoff_hz / nyquist, btype='low')
        data_filtered = signal.filtfilt(b, a, data)
    else:
        data_filtered = np.copy(data)

    # 2. Electronic noise (white noise)
    rng = np.random.RandomState(seed)
    data_noisy = data_filtered + rng.normal(0, noise_sigma, len(data))

    # 3. Analog-to-Digital Converter (ADS) quantization
    q_step = (2 * full_scale_range) / (2**adc_bits)

    # 4. Saturation at the sensor physical limits (phased digitization)
    data_clipped = np.clip(data_noisy, -full_scale_range, full_scale_range)
    data_acquired = np.round(data_clipped / q_step) * q_step

    return data_acquired

def generate_sep_profile(t_array, dt, cme_launch_idx, shock_idx, delay_hours, f_bg, f_prompt, f_sep, decay_hours, sep_width_upstream, sep_width_downstream):
    """Physical flux profile of a Solar Energetic Particle (SEP) event for a given energy channel"""
    flux = np.ones_like(t_array) * f_bg

    time_h = t_array * dt / 3600.0
    t_launch_h = cme_launch_idx * dt / 3600.0
    t_arrival_h = t_launch_h + delay_hours

    mask_sep = time_h >= t_arrival_h

    if np.any(mask_sep):
        t_since_arrival = time_h[mask_sep] - t_arrival_h

    # 1. Prompt Peak (flare acceleration)
    # Fast rise and exponential decay
    if np.any(mask_sep):
        t_since_arrival = time_h[mask_sep] - t_arrival_h
        flux[mask_sep] += f_prompt * np.exp(-t_since_arrival / decay_hours)

    # 2. SEP peak (local shock acceleration)
    if shock_idx > 0:
        t_shock_h = shock_idx * dt / 3600.0
        t_diff = time_h - t_shock_h

        flux += f_sep * np.where(t_diff < 0, np.exp(t_diff / sep_width_upstream), np.exp(-t_diff / sep_width_downstream))

    return flux

def apply_epd_hardware(real_flux, dt, geometric_factor, dead_time_sec, seed):
    """Hardware limits of the particle detector (Poisson noise and dead time)"""
    rng = np.random.RandomState(seed)

    # 1. Real flux -> Expected counts
    expected_counts = real_flux * geometric_factor * dt

    # 2. Detection quantum noise (Poisson distribution)
    expected_counts = np.clip(expected_counts, a_min=0, a_max=None)
    measured_counts = rng.poisson(expected_counts)

    # 3. Dead-time saturation (Paralyzable model)
    true_rate = measured_counts / dt
    obs_rate = true_rate * np.exp(-true_rate * dead_time_sec)

    # 4. Conversion to measured flux
    acquired_flux = obs_rate / geometric_factor

    return acquired_flux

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

    # Theoretical spectrum
    p_f = np.zeros(n_points)
    if has_break == 1:
        idx_inj = np.where(pos_freqs < f_break)[0]
        idx_inr = np.where(pos_freqs >= f_break)[0]
        if len(idx_inj) > 0:
            p_f[idx_inj] = pos_freqs[idx_inj]**(-1.0)
        if len(idx_inr) > 0:
            p_f[idx_inr] = (f_break**(-1.0)) * (pos_freqs[idx_inr]/f_break)**(-5.0/3.0)
    else:
        p_f[1:] = pos_freqs[1:]**(-5.0/3.0)

    fft_noise = np.fft.fft(intermittent_noise)
    fft_shaped = fft_noise * np.sqrt(p_f)
    fft_shaped[0] = 0.0

    comp_time = np.real(np.fft.ifft(fft_shaped))
    comp_time = comp_time * (np.sqrt(variance) / np.std(comp_time))

    return comp_time - np.mean(comp_time)

def interpolate_gaps(arr, mask):
    """Linear interpolation for recovering time gaps and NaNs"""
    valid_idx = np.where(~mask)[0]
    if len(valid_idx) == 0: return arr
    interp_arr = np.copy(arr)
    missing_idx = np.where(mask)[0]
    interp_arr[mask] = np.interp(missing_idx, valid_idx, arr[valid_idx])

    return interp_arr

def calculate_magnetic_helicity(by_signal, bz_signal, dt_sec, v_sw_avg_km_s, small_scale_h=4.0, large_scale_h=64.0):
    """Compute the magnetic helicity spectrogram and its average across the scales (requires the waveletFunctions.py library)"""
    # Wavelet parameters
    dj = 0.125
    pad = 1
    mother = 'PAUL'
    sec_per_hour = 3600.0

    s0 = small_scale_h * sec_per_hour
    s1 = large_scale_h * sec_per_hour
    J = int(np.log2(s1 / s0) / dj)

    n_pts = len(by_signal)

    # 1. Wavelet transform calculation
    wave_by, period, scale, coi = wavelet(by_signal, dt_sec, pad, dj, s0, J, mother)
    wave_bz, period, scale, coi = wavelet(bz_signal, dt_sec, pad, dj, s0, J, mother)

    wave_by *= np.sqrt(2.0 * dt_sec)
    wave_bz *= np.sqrt(2.0 * dt_sec)

    # 2. Magnetic helicity spectrogram
    hm = 2.0 * np.imag(wave_bz * np.conj(wave_by))

    v_sw_avg_m_s = v_sw_avg_km_s * 1e3
    scale_mat = np.tile(scale, (n_pts, 1)).T
    hm = hm * scale_mat * v_sw_avg_m_s / (2.0 * np.pi)

    # 3. Compensation
    gws_hm = np.sum(np.abs(hm), axis=1) / n_pts
    gws_hm = np.clip(gws_hm, a_min=1e-15, a_max=None)
    hm = hm / gws_hm[:, None]

    # 4. Scale-averaged magnetic helicity
    scale_h = scale / sec_per_hour
    where_scale = np.where((scale_h >= small_scale_h) & (scale_h <= large_scale_h))[0]

    scale_avg_hm = np.zeros(n_pts)
    if len(where_scale) > 0:
        for i in range(n_pts):
            dummy = hm[where_scale, i]

            try:
                scale_avg_hm[i] = np.trapezoid(dummy, scale_h[where_scale]) / (large_scale_h - small_scale_h)
            except AttributeError:
                scale_avg_hm[i] = np.trapz(dummy, scale_h[where_scale]) / (large_scale_h - small_scale_h)

    return hm, scale_avg_hm, scale_h

def calculate_probe_metrics(dt, n_points, b, bz, vx, vz, v, n_density, t_temperature, magnetic_compressibility, cme_mask, r_au, flux_rope, gamma):
    """Physical metrics for each SHIELD probe, including the DBM for the prediction of the transit time to Earth (1 au)"""
    # 1. Plasma beta
    beta_profile = 3.4689e-5 * (n_density * t_temperature) / (b**2 + 1e-5)

    # 2. Alfvénicity
    width_hr = 1.0
    width = int(width_hr * 3600.0 / dt) + 1
    vaz = 21.81 * bz / np.sqrt(n_density)

    r_series = np.zeros(n_points - width + 1)

    for i in range(n_points - width + 1):
        window_x = vz[i : i + width]
        window_y = vaz[i : i + width]

        with np.errstate(invalid='ignore'):
            corr = np.corrcoef(window_x, window_y)[0, 1]
            r_series[i] = corr if not np.isnan(corr) else 0.0

    r_measured = np.mean(r_series)

    # 3. DBM transit time prediction
    if flux_rope.lower() == 'y' and np.any(cme_mask):
        v0_cme = np.mean(vx[cme_mask])
        w_bg = np.mean(vx[~cme_mask])

        r0_km = r_au * 1.496e8
        r_target_km = 1.0 * 1.496e8
        dist_to_go = r_target_km - r0_km

        def dbm_root(t):
            delta_v = v0_cme - w_bg
            drag_term = np.sign(delta_v) * (1.0 / gamma) * np.log(1.0 + gamma * np.abs(delta_v) * t)
            return (w_bg * t + drag_term) - dist_to_go

        if dist_to_go > 0:
            t_guess = dist_to_go / v0_cme
            try:
                tt_seconds = fsolve(dbm_root, t_guess)[0]
                tt_hours = tt_seconds / 3600.0
            except:
                tt_hours = np.nan
        else:
            # If the probe is already at >= 1.0 au, no forecast is returned
            tt_hours = 0.0
    else:
        v0_cme, w_bg, gamma, tt_hours = np.nan, np.nan, np.nan, np.nan

    # Metrics
    metrics_dict = {
        'mean_beta': float(np.mean(beta_profile)),
        'r_measured': float(r_measured),
        'mean_b': float(np.mean(b)),
        'max_b': float(np.max(b)),
        'mean_v': float(np.mean(v)),
        'mean_n': float(np.mean(n_density)),
        'mean_t': float(np.mean(t_temperature)),
        'mean_comp': float(np.mean(magnetic_compressibility)) if magnetic_compressibility is not None else np.nan,
        'dbm_v0': float(v0_cme),
        'dbm_w': float(w_bg),
        'dbm_gamma': float(gamma),
        'dbm_tt_hours': float(tt_hours)
    }

    return metrics_dict

def cme_direction_estimate(time_h, helicity_data, r_probes, lon_probes):
    """Estimate of the CME propagation direction (in degrees) using the delay between the peaks of magnetic helicity on multiple SHIELD probes"""
    valid_probes_idx = list(range(len(r_probes)))

    # At least 3 probes (not aligned) are needed to solve the system in 2D
    if len(valid_probes_idx) < 3:
        return None, None

    t_peaks = []
    x_valid = []
    y_valid = []

    for i in valid_probes_idx:
        # 1. Magnetic elicity peaks
        idx_peak = np.argmax(np.abs(helicity_data[i]))
        t_peaks.append(time_h[idx_peak])

        # 2. Conversion to Cartesian coordinates
        lon_rad = np.radians(lon_probes[i])
        x_valid.append(r_probes[i] * np.cos(lon_rad))
        y_valid.append(r_probes[i] * np.sin(lon_rad))

    t_peaks = np.array(t_peaks)
    x_valid = np.array(x_valid)
    y_valid = np.array(y_valid)

    # 3. Setting up the linear system
    dx = x_valid[1:] - x_valid[0]
    dy = y_valid[1:] - y_valid[0]
    dt = t_peaks[1:] - t_peaks[0]

    A = np.column_stack((dx, dy))

    # 4. Least squares minimization
    S, _, rank, _ = np.linalg.lstsq(A, dt, rcond=None)
    Sx, Sy = S[0], S[1]

    # 4. Estimated CME axis
    phi_est_rad = np.arctan2(Sy, Sx)
    phi_est_deg = np.degrees(phi_est_rad) % 360

    return t_peaks, phi_est_deg

# =======================
# == 3. USER INTERFACE ==
# =======================

# Orbital data Loading
@st.cache_data
def load_orbit_data():
    try:
        return np.loadtxt("shield_9_constellation_orbits.txt", skiprows=1)
    except FileNotFoundError:
        st.error("Error: SHIELD constellation orbit file not found!")
        st.stop()

orbit_data = load_orbit_data()

# Number of probes
num_columns = orbit_data.shape[1]
num_probes = (num_columns - 1) // 2

# Navigation
app_page = st.sidebar.radio("📌 Navigation", ["Simulator", "Help & Documentation"])
st.sidebar.markdown("---")

# Help page
if app_page == "Help & Documentation":
    st.title("📖 Help & Documentation")
    st.info("Documentation goes here...")
    st.stop()

# Main switches (flags)
st.sidebar.title("🛰 Constellation dynamics")
sim_day = st.sidebar.slider("Mission day (orbit position)", 1, int(len(orbit_data)), 1, help=f"Selects the exact orbital geometry of the {num_probes}-probe constellation for this run")
r_probes = [orbit_data[sim_day - 1, 1 + 2*i] for i in range(num_probes)]
lon_probes = [orbit_data[sim_day - 1, 2 + 2*i] for i in range(num_probes)]

st.sidebar.markdown("---")

st.sidebar.title("🌀 MHD Parameters")
st.sidebar.markdown("---")

# Main switches (flags)
include_shock = st.sidebar.radio("Include CIR shock (slow -> fast)?", ['y', 'n'], horizontal=True, help="Simulates a Corotating Interaction Region (CIR) created by the impact of a fast solar wind stream interacting with a slow one")
wind_type = 'f'
if include_shock == 'n':
    wind_type = st.sidebar.radio("Background solar wind type", ['Fast', 'Slow'], horizontal=True, help="Selects the background solar wind type (fast, tenuous, and Alfvénic, or slow, dense, and more compressible)")

flux_rope = st.sidebar.radio("Include CME flux rope?", ['y', 'n'], horizontal=True, help="Injects a Coronal Mass Ejection (CME) modeled as a magnetic flux rope into the time series")
include_hcs = st.sidebar.radio("Include HCS crossing?", ['y', 'n'], horizontal=True, help="Simulates the crossing of the Heliospheric Current Sheet (HCS), resulting in a magnetic polarity inversion and density enhancement")

st.sidebar.markdown("---")

# Expander: global and simulation parameters
with st.sidebar.expander("⚙️ Simulation setup", expanded=False):
    n_points = st.selectbox("Time series # points", [2048, 4096, 8192, 16384, 32768], index=2, help="Total number of simulation points (must be a power of 2 to optimize the FFT algorithm)")
    dt = st.number_input("Sampling time [s]", value=60.0, help="Temporal resolution (sampling time) of the simulated data in seconds")
    p_param = st.slider("Intermittency level (p-model)", 0.5, 0.9, 0.72, step=0.01, help="Intermittency model parameter: values close to 1 indicate highly intermittent turbulence, while 0.5 indicates no intermittency")
    t_break = st.number_input("Spectral break [s]", value=3600.0, help="Time scale separating the injection region from the inertial range")

    use_fixed_seed = st.radio("Use fixed master seed?", ['y', 'n'], index=1, horizontal=True, help="Fixes the random number generator to reproduce the exact same time series in subsequent runs")
    fixed_seed_value = 0
    if use_fixed_seed == 'y':
        fixed_seed_value = st.number_input("Master seed value", value=0, step=1, help="Integer value of the master seed")

# Expander: background solar wind
with st.sidebar.expander("💨 Background solar wind @ 1 au", expanded=False):
    v_fast_target = st.slider("Fast wind bulk speed [km/s]", 500.0, 1000.0, 800.0, step=10.0, help="Average bulk speed of the fast solar wind stream")
    v_slow_target = st.slider("Slow wind bulk speed [km/s]", 300.0, 500.0, 400.0, step=10.0, help="Average bulk speed of the slow solar wind stream")
    n_fast_target = st.number_input("Fast wind plasma density [cm⁻³]", value=3.0, help="Average proton density in the fast solar wind stream")
    n_slow_target = st.number_input("Slow wind plasma density [cm⁻³]", value=10.0, help="Average proton density in the slow solar wind stream")
    t_fast_target = st.number_input("Fast wind plasma temperature [K]", value=250000.0, help="Average plasma temperature in the fast solar wind stream")
    t_slow_target = st.number_input("Slow wind plasma temperature [K]", value=50000.0, help="Average plasma temperature in the slow solar wind stream")
    b0_mag = st.number_input("Mean magnetic field [nT]", value=7.5, help="Average intensity of the background Interplanetary Magnetic Field (IMF)")
    var_b_tot = st.number_input("Total variance of magnetic field fluctuations [nT²]", value=9.0, help="Total energy of the turbulent magnetic field fluctuations")
    var_v_tot = st.number_input("Total variance of velocity field fluctuations [(km/s)²]", value=600.0, help="Total energy of the turbulent velocity field fluctuations")
    var_n_tot = st.number_input("Variance of plasma density fluctuations [cm⁻⁶]", value=1.0, help="Variance of the proton density fluctuations")
    var_t_tot = st.number_input("Variance of plasma temperature fluctuations [K²]", value=4.0e8, format="%.1e", help="Variance of the plasma temperature fluctuations")

    st.markdown("**Turbulence properties**")
    r_fast = st.slider("Fast wind Alfvénicity", 0.0, 1.0, 0.9, step=0.05, help="Correlation degree between velocity and magnetic field fluctuations in the fast solar wind stream (1 = pure Alfvén modes)")
    r_slow = st.slider("Slow wind Alfvénicity", 0.0, 1.0, 0.3, step=0.05, help="Correlation degree between velocity and magnetic field fluctuations in the slow solar wind stream (0 = pure compressive modes)")
    mag_comp_fast = st.slider("Fast wind magnetic compressibility", 0.0, 1.0, 0.1, step=0.05, help="Magnetic compressibility in the fast solar wind stream (low values indicate primarily 2D turbulence)")
    mag_comp_slow = st.slider("Slow wind magnetic compressibility", 0.0, 1.0, 0.8, step=0.05, help="Magnetic compressibility in the slow solar wind stream (values close to 1 indicate primarily slab turbulence)")

# Expander: CIR shock dynamics
with st.sidebar.expander("⚡ Corotating Interaction Region (CIR) @ 1 au", expanded=False):
    shock_width_pts = st.number_input("Stream transition width [# points]", value=360.0, help="Extent in points of the velocity transition from slow to fast wind")
    compression_ratio_shock = st.number_input("CIR shock compression ratio", value=2.5, help="Amplification factor for density and magnetic field across the CIR shock wave")

# Expander: CME dynamics
with st.sidebar.expander("💥 Coronal Mass Ejection (CME) @ 1 au", expanded=False):
    fr_amp_max = st.number_input("Maximum amplitude of the CME magnetic field [nT]", value=5.0, help="Magnetic field strength at the center of the CME")
    fr_dur_max_h = st.number_input("CME maximum duration [h]", value=15.0, help="Total transit duration if the CME is crossed perfectly along its center")
    fr_expansion_speed = st.number_input("CME radial expansion speed [km/s]", value=40.0, help="Internal expansion speed of the CME (generates the classic sawtooth profile)")
    fr_density_dip = st.slider("CME density drop (fraction)", 0.1, 1.0, 0.4, help="Fraction of plasma density dip inside the CME (typically more tenuous than the surrounding wind)")
    fr_temp_dip = st.slider("CME temperature drop (fraction)", 0.05, 1.0, 0.1, help="Fraction of plasma temperature dip inside the CME (which expands and cools)")

    st.markdown("**Internal flux rope & shock parameters**")
    theta_fr_deg = st.number_input("Flux rope tilt angle (theta) [deg]", value=90.0, help="Tilt of the CME flux rope cylinder axis (90° = axis in the YZ plane perpendicular to the radial direction)")
    phi_fr_deg = st.number_input("Flux rope azimuthal angle (phi) [deg]", value=90.0, help="Azimuthal orientation of the CME flux rope axis")
    asymmetry_factor = st.number_input("Flux rope magnetic asymmetry factor", value=0.0, help="Simulates the asymmetric compression on the CME front (0 = ideal symmetric model, >1 = stronger field at the leading edge)")
    cme_v_jump_scale = st.number_input("CME shock velocity jump scale [km/s]", value=80.0, help="Magnitude of the radial velocity jump at the CME-driven shock wave")
    gap_shock_cme_hours = st.number_input("Time gap between shock and CME [h]", value=3.0, help="Time gap between the CME-driven shock wave passage and the entry into the CME flux rope")
    shock_cme_width_pts = st.number_input("CME shock transition width [# points]", value=2.0, help="Steepness of the CME-driven shock transition in data points")
    cme_shock_efficiency = st.slider("CME shock driving efficiency", 0.0, 1.5, 0.6, step=0.1, help="Factor linking the CME magnetic strength to the compression ratio of the preceding shock")

    st.markdown("**CME sheath region**")
    cme_sheath_n_scale = st.number_input("Sheath density fluctuation scale", value=2.0, help="Amplification factor of density fluctuations in the CME turbulent sheath")
    cme_sheath_t_scale = st.number_input("Sheath bulk heating factor", value=2.5, help="Multiplicative factor for the average heating of the compressed plasma in the CME turbulent sheath")
    cme_sheath_t_fluct_scale = st.number_input("Sheath thermal fluctuation amplitude [K]", value=50000.0, help="Amplitude of the thermal noise added in the CME sheath region")
    cme_sheath_v_par_scale = st.number_input("Sheath parallel velocity turbulence [km/s]", value=40.0, help="Level of longitudinal kinematic noise added to the CME sheath")
    cme_sheath_v_perp_scale = st.number_input("Sheath transverse velocity turbulence [km/s]", value=20.0, help="Level of transverse kinematic noise (flow deflections) added to the CME sheath")

    st.markdown("**CME impact geometry**")
    phi_cme_deg = st.number_input("CME longitude (w/r the Sun-Earth direction) [deg]", value=5.0, help="Longitudinal propagation direction of the CME in the ecliptic plane")
    lambda_cme_deg = st.number_input("CME latitude (elevation w/r the ecliptic plane) [deg]", value=3.0, help="Latitudinal propagation direction of the CME (elevation from the ecliptic plane)")
    half_width_cme_deg = st.number_input("CME width [deg]", value=30.0, help="Angular half-width of the CME (used to calculate the impact parameter with the spacecraft)")

# Expander: HCS dynamics
with st.sidebar.expander("〰️ Heliospheric Current Sheet (HCS) @ 1 au", expanded=False):
    hcs_width_pts = st.number_input("HCS transition width [# points]", value=30.0, help="Number of points over which the magnetic field rotation and polarity inversion occur")
    hps_density_peak = st.number_input("Heliospheric Plasma Sheet (HPS) density peak [cm⁻³]", value=15.0, help="Maximum plasma density peak that typically characteristic of HPS")
    hps_temp_dip = st.slider("HPS temperature dip (fraction)", 0.1, 0.9, 0.5, help="Temperature reduction at the center of the HPS corresponding to the density increase (for pressure balance)")

# Expander: SEP profile
with st.sidebar.expander("☄️ Solar Energetic Particle (SEP)", expanded=False):
    st.markdown("**Particle propagation**")
    epd_turb = st.slider("SEP turbulence variance", 0.0, 2.0, 0.4, step=0.1, help="Level of log-normal turbulent modulation (pitch-angle scattering) applied to the physical flux")

    st.markdown("**High Energy (HE) channel (e.g., >50 MeV)**")
    epd_he_beta = st.number_input("HE particle speed [fraction of c]", value=0.30, step=0.05, help="High-energy particle speed as a fraction of the speed of light")
    epd_he_bg = st.number_input("HE background flux", value=0.1, step=0.01, help="Baseline flux for high-energy particles")
    epd_he_peak = st.number_input("HE prompt peak flux", value=1e3, step=1e2, format="%.1e", help="Maximum intensity of the highly energetic prompt peak")
    epd_he_decay = st.number_input("HE prompt peak decay time [h]", value=10.0, step=1.0, help="Exponential decay time for the high-energy peak")

    st.markdown("**Low Energy (LE) channel (e.g., >10 MeV)**")
    epd_le_beta = st.number_input("LE particle speed [fraction of c]", value=0.05, step=0.01, help="Low-energy particle speed as a fraction of the speed of light")
    epd_le_bg = st.number_input("LE background flux", value=1.0, step=0.1, help="Baseline flux for low-energy particles")
    epd_le_peak = st.number_input("LE prompt peak flux", value=1e4, step=1e3, format="%.1e", help="Maximum intensity of the low-energy prompt peak")
    epd_le_sep = st.number_input("LE SEP peak flux (at shock)", value=5e3, step=1e2, format="%.1e", help="Local flux peak accelerated by the CME-driven shock wave")
    epd_le_decay = st.number_input("LE prompt peak decay time [h]", value=15.0, step=1.0, help="Exponential decay time for the low-energy prompt peak")
    epd_le_sep_rise = st.number_input("LE SEP peak rise time [h]", value=1.5, step=0.1, min_value=0.1, help="Exponential rise time for the Local flux peak accelerated by the CME-driven shock wave")
    epd_le_sep_decay = st.number_input("LE SEP peak decay time [h]", value=4.0, step=0.1, min_value=0.1, help="Exponential decay time for the Local flux peak accelerated by the CME-driven shock wave")

# Expander: instruments specifications
with st.sidebar.expander("🎛️ Instruments specifications", expanded=False):
    st.markdown("**Magnetometer**")
    mag_adc = st.slider("ADC resolution [bits]", 8, 24, 16, step=2, help="Analog-to-digital converter resolution (e.g., 16-bit)")
    mag_noise = st.number_input("Noise magnetic field [nT]", value=0.015, format="%.3f", help="Intrinsic noise level of the electronics (1-sigma)")
    mag_cutoff = st.number_input("Cutoff frequency [Hz]", value=2.0, help="Cutoff frequency of the low-pass anti-aliasing filter")
    mag_fsr = st.number_input("Full scale range [nT]", value=200.0, help="Full scale of the sensor (maximum measurable range in +/-)")

    st.markdown("**Solar wind plasma sensor**")
    swa_adc = st.slider("ADC resolution [bits]", 8, 24, 12, step=2, help="Analog-to-digital converter resolution (e.g., 16-bit)")
    swa_cutoff = st.number_input("Cutoff frequency [Hz]", value=0.5, help="Cutoff frequency of the low-pass anti-aliasing filter")
    swa_noise_v = st.number_input("Noise velocity [km/s]", value=2.0, help="Intrinsic noise level of the electronics (1-sigma)")
    swa_noise_n = st.number_input("Density noise [cm⁻³]", value=0.5, help="Intrinsic noise level of the electronics (1-sigma)")
    swa_noise_t = st.number_input("Temperature noise [K]", value=10000.0, help="Intrinsic noise level of the electronics (1-sigma)")
    swa_fsr_v = st.number_input("Full scale range (velocity) [km/s]", value=2000.0, help="Full scale of the sensor (maximum measurable range in +/-)")
    swa_fsr_n = st.number_input("Full scale range (density) [cm⁻³]", value=200.0, help="Full scale of the sensor (maximum measurable range in +/-)")
    swa_fsr_t = st.number_input("Full scale range (temperature) [K]", value=2.0e6, format="%.1e", help="Full scale of the sensor (maximum measurable range in +/-)")

    st.markdown("**Energetic particle detector**")
    epd_gf = st.number_input("Geometric factor [cm² sr]", value=1.5, help="Geometric factor that converts the physical flux into counts per second")
    epd_deadtime = st.number_input("Dead time [μs]", value=10.0, help="Electronics dead time (causes saturation at high flux levels)") * 1e-6

# Expander: Telemetry gaps
with st.sidebar.expander("📡 Telemetry & downlink gaps", expanded=False):
    nan_percentage = st.slider("Random telemetry losses [%]", 0.0, 20.0, 2.0, step=0.5, help="Percentage of individually lost data packets converted to NaN in the downlink")
    num_holes = st.number_input("Number of continuous data gaps", min_value=0, max_value=50, value=3, help="Number of prolonged telemetry blackouts (continuous gaps) inserted randomly")
    hole_width_pts = st.number_input("Width of continuous gaps [# points]", min_value=10, max_value=1000, value=100, help="Length in number of points of each signal telemetry blackout")

# Dynamic Dictionary
cfg = {
    'probe': {'r_au': r_probes, 'phi_probe_deg': lon_probes, 'lambda_probe_deg': [0.0] * num_probes},
    'flags': {'include_shock': include_shock, 'wind_type': wind_type, 'flux_rope': flux_rope, 'include_hcs': include_hcs},
	'simulation': {'n_points': n_points, 'dt': dt, 'p_param': p_param, 't_break': t_break, 'use_fixed_seed': use_fixed_seed, 'fixed_seed_value': fixed_seed_value},
    'background': {
        'v_fast_target': v_fast_target, 'v_slow_target': v_slow_target, 'n_fast_target': n_fast_target, 'n_slow_target': n_slow_target, 't_fast_target': t_fast_target, 't_slow_target': t_slow_target,
        'b0_mag': b0_mag, 'var_b_tot': var_b_tot, 'var_v_tot': var_v_tot, 'var_n_tot': var_n_tot, 'var_t_tot': var_t_tot,
        'r_fast': r_fast, 'r_slow': r_slow, 'mag_comp_fast': mag_comp_fast, 'mag_comp_slow': mag_comp_slow, 'omega_sun': 2.7e-6
    },
    'cir_shock': {'shock_width_pts': shock_width_pts, 'compression_ratio_shock': compression_ratio_shock},
    'cme': {
        'fr_amp_max': fr_amp_max, 'fr_dur_max_h': fr_dur_max_h, 'fr_expansion_speed': fr_expansion_speed, 'fr_density_dip': fr_density_dip, 'fr_temp_dip': fr_temp_dip,
        'theta_fr_deg': theta_fr_deg, 'phi_fr_deg': phi_fr_deg, 'asymmetry_factor': asymmetry_factor,
        'cme_v_jump_scale': cme_v_jump_scale, 'gap_shock_cme_hours': gap_shock_cme_hours, 'shock_cme_width_pts': shock_cme_width_pts, 'cme_shock_efficiency': cme_shock_efficiency,
        'cme_sheath_n_scale': cme_sheath_n_scale, 'cme_sheath_t_scale': cme_sheath_t_scale, 'cme_sheath_t_fluct_scale': cme_sheath_t_fluct_scale, 'cme_sheath_v_par_scale': cme_sheath_v_par_scale, 'cme_sheath_v_perp_scale': cme_sheath_v_perp_scale,
        'lambda_cme_deg': lambda_cme_deg, 'phi_cme_deg': phi_cme_deg, 'half_width_cme_deg': half_width_cme_deg
    },
    'hcs': {'hcs_width_pts': hcs_width_pts, 'hps_density_peak': hps_density_peak, 'hps_temp_dip': hps_temp_dip},
    'epd': {
        'turb_variance': epd_turb,
        'he_beta': epd_he_beta, 'he_bg': epd_he_bg, 'he_peak': epd_he_peak, 'he_decay': epd_he_decay,
        'le_beta': epd_le_beta, 'le_bg': epd_le_bg, 'le_peak': epd_le_peak, 'le_sep': epd_le_sep, 'le_decay': epd_le_decay, 'epd_le_sep_rise': epd_le_sep_rise, 'epd_le_sep_decay': epd_le_sep_decay
    },
    'instruments': {
        'mag_adc': mag_adc, 'mag_noise': mag_noise, 'mag_cutoff': mag_cutoff, 'mag_fsr': mag_fsr,
        'swa_adc': swa_adc, 'swa_cutoff': swa_cutoff, 'swa_noise_v': swa_noise_v, 'swa_noise_n': swa_noise_n, 'swa_noise_t': swa_noise_t, 'swa_fsr_v': swa_fsr_v, 'swa_fsr_n': swa_fsr_n, 'swa_fsr_t': swa_fsr_t,
        'epd_gf': epd_gf, 'epd_deadtime': epd_deadtime
    },
    'telemetry': {'nan_percentage': nan_percentage, 'num_holes': num_holes, 'hole_width_pts': hole_width_pts}
}

# =============================
# == 4. COMPUTATIONAL ENGINE ==
# =============================

def run_simulation(cfg):
    sim = cfg['simulation']
    bg = cfg['background']
    flg = cfg['flags']
    prb = cfg['probe']

    n_points = sim['n_points']
    dt = sim['dt']
    p_param = sim['p_param']
    f_break = 1.0 / sim['t_break']

    r_probes = prb['r_au']
    lon_probes = prb['phi_probe_deg']
    lat_probes = prb['lambda_probe_deg']
    num_probes = len(r_probes)

    n_tau = max(1, int(np.log2(n_points)) - 1)
    tau = 2**np.arange(n_tau)
    tau_minutes = tau * (dt / 60.0)

    n_half = n_points // 2
    freqs = np.fft.fftfreq(n_points, d=dt)
    pos_freqs = np.abs(freqs)
    pos_freqs[0] = pos_freqs[1]

    plot_freqs = pos_freqs[1:n_half]
    idx_break = np.where(plot_freqs >= f_break)[0][0] if len(np.where(plot_freqs >= f_break)[0]) > 0 else 10
    window_end = min(idx_break + 10, n_half - 3)
    y_ref_53 = plot_freqs**(-5.0/3.0)
    y_ref_1 = plot_freqs**(-1.0)

    norm_fft = lambda x: np.fft.fft(x - np.mean(x)) / n_points

    au_to_km = 1.495978707e8
    t_array = np.arange(n_points)
    time_hours = t_array * dt / 3600.0
    time_sec = t_array * dt

    if sim['use_fixed_seed'] == 'y':
        master_seed = int(sim['fixed_seed_value'])
    else:
        master_seed = int(time.time())

    cme_mask_probes = []
    cme_bounds_probes = []
    hcs_time_probes = []
    sheath_bounds_probes = []
    epd_shock_idx_probes = []
    vx_probes = []
    vy_probes = []
    vz_probes = []
    v_sw_probes = []
    n_density_probes = []
    t_temperature_probes = []
    bx_probes = []
    by_probes = []
    bz_probes = []
    b_probes = []
    flux_he_probes = []
    flux_le_probes = []
    vx_acq_probes = []
    vy_acq_probes = []
    vz_acq_probes = []
    v_sw_acq_probes = []
    n_density_acq_probes = []
    t_temperature_acq_probes = []
    bx_acq_probes = []
    by_acq_probes = []
    bz_acq_probes = []
    b_acq_probes = []
    flux_he_acq_probes = []
    flux_le_acq_probes = []
    vx_dl_probes = []
    vy_dl_probes = []
    vz_dl_probes = []
    v_sw_dl_probes = []
    n_density_dl_probes = []
    t_temperature_dl_probes = []
    bx_dl_probes = []
    by_dl_probes = []
    bz_dl_probes = []
    b_dl_probes = []
    flux_he_dl_probes = []
    flux_le_dl_probes = []
    vx_interp_probes = []
    vy_interp_probes = []
    vz_interp_probes = []
    v_sw_interp_probes = []
    n_density_interp_probes = []
    t_temperature_interp_probes = []
    bx_interp_probes = []
    by_interp_probes = []
    bz_interp_probes = []
    b_interp_probes = []

    psd_com_b_probes = []
    psd_dir_b_probes = []
    psd_dir_v_probes = []
    psd_rho_probes = []
    psd_t_probes = []
    mag_comp_probes = []
    flatness_b_probes = []
    flatness_v_probes = []
    flatness_rho_probes = []
    flatness_t_probes = []
    psd_com_b_dl_probes = []
    psd_dir_b_dl_probes = []
    psd_dir_v_dl_probes = []
    psd_rho_dl_probes = []
    psd_t_dl_probes = []
    mag_comp_dl_probes = []
    flatness_b_dl_probes = []
    flatness_v_dl_probes = []
    flatness_rho_dl_probes = []
    flatness_t_dl_probes = []

    y_ref_b_53_probes = []
    y_ref_b_1_probes = []
    y_ref_v_53_probes = []
    y_ref_v_1_probes = []
    y_ref_rho_53_probes = []
    y_ref_rho_1_probes = []
    y_ref_t_53_probes = []
    y_ref_t_1_probes = []
    y_ref_b_53_dl_probes = []
    y_ref_b_1_dl_probes = []
    y_ref_v_53_dl_probes = []
    y_ref_v_1_dl_probes = []
    y_ref_rho_53_dl_probes = []
    y_ref_rho_1_dl_probes = []
    y_ref_t_53_dl_probes = []
    y_ref_t_1_dl_probes = []

    hm_probes = []
    scale_avg_hm_probes = []
    hm_dl_probes = []
    scale_avg_hm_dl_probes = []
    scale_h_wavelet = None

    metrics_list_probes = []

    # Large-scale background solar wind at 1 au
    v_fast = np.zeros(n_points)
    shock_idx = -1

    # --- DYNAMIC CENTERING OF MACROSCOPIC TRANSIENTS ---
    v_avg_est = (bg['v_slow_target'] + bg['v_fast_target']) / 2.0
    delays_est = []
    for i in range(num_probes):
        dR_km = (1.0 - r_probes[i]) * au_to_km
        dt_R = dR_km / v_avg_est
        # Mappatura della longitudine nel range [-180, 180]
        lon_wrapped_est = (lon_probes[i] + 180) % 360 - 180
        dt_L = np.radians(lon_wrapped_est) / bg['omega_sun']
        delays_est.append(dt_R - dt_L)
    mid_delay = (np.max(delays_est) + np.min(delays_est)) / 2.0
    # ---------------------------------------------------

    if flg['include_shock'].lower() == 'y':
        shock_time_sec = (n_points * dt) / 2.0 - mid_delay
        shock_idx = shock_time_sec / dt
        v_fast = 0.5 * (1.0 + np.tanh((t_array - shock_idx) / cfg['cir_shock']['shock_width_pts']))
    else:
        v_fast[:] = 1.0 if flg['wind_type'].lower() == 'fast' else 0.0

    v_slow = 1.0 - v_fast

    v_sw_profile = bg['v_slow_target'] * v_slow + bg['v_fast_target'] * v_fast
    r_profile = bg['r_slow'] * v_slow + bg['r_fast'] * v_fast
    mag_comp_profile = bg['mag_comp_slow'] * v_slow + bg['mag_comp_fast'] * v_fast
    n_profile = bg['n_slow_target'] * v_slow + bg['n_fast_target'] * v_fast
    t_profile = bg['t_slow_target'] * v_slow + bg['t_fast_target'] * v_fast

    # Fast solar wind properties
    var_b_par_f = bg['mag_comp_fast'] * bg['var_b_tot']
    var_b_perp_f = (1.0 - bg['mag_comp_fast']) * bg['var_b_tot'] / 2.0

    # Slow solar wind properties
    var_b_par_s = bg['mag_comp_slow'] * bg['var_b_tot']
    var_b_perp_s = (1.0 - bg['mag_comp_slow']) * bg['var_b_tot'] / 2.0

    scale_v = np.sqrt(bg['var_v_tot'] / bg['var_b_tot'])

    # HCS/HPS at 1 au
    hcs_profile = np.ones(n_points)
    hcs_idx = -1

    if flg['include_hcs'].lower() == 'y':
        hcs_cfg = cfg['hcs']
        hcs_time_sec = (n_points * dt) / 2.0 - mid_delay
        hcs_idx = hcs_time_sec / dt
        hcs_time_h = hcs_idx * dt / 3600.0

        hcs_profile = -1.0 * np.tanh((t_array - hcs_idx) / hcs_cfg['hcs_width_pts'])

        hps_exp = np.exp(-((t_array - hcs_idx) / (hcs_cfg['hcs_width_pts'] * 1.5))**2)
        n_profile += hcs_cfg['hps_density_peak'] * hps_exp
        t_profile -= (t_profile * (1.0 - hcs_cfg['hps_temp_dip'])) * hps_exp

    # Setup of the CME at 1 au and the Drag-Based Model (DBM) kinematics
    t_center_1au_sec = (n_points * dt) / 2.0 # CME exactly in the middle of the simulated time series at 1 au

    if flg['flux_rope'].lower() == 'y':
        cme_cfg = cfg['cme']
        rng_drag = np.random.RandomState(master_seed + 3)

        # Background solar wind bulk speed at 1 au in the middle of the time series
        idx_center = int(n_points / 2)
        fr_dur_max_pts = int((cme_cfg['fr_dur_max_h'] * 3600.0) / dt)
        half_window = fr_dur_max_pts // 2

        idx_start = max(0, idx_center - half_window)
        idx_end = min(n_points, idx_center + half_window)

        w_bg_1au = np.mean(v_sw_profile[idx_start:idx_end])

        # CME magnetic field strength and shock at 1 au
        cme_strength_1au = cme_cfg['fr_amp_max'] / bg['b0_mag']
        cr_shock_cme_1au = np.clip(1.2 + (cme_strength_1au * cme_cfg['cme_shock_efficiency']), a_min=None, a_max=3.5)

        # CME and CME-driven shock arrival times at 1 au
        cme_start_sec_1au = t_center_1au_sec - (cme_cfg['fr_dur_max_h'] * 3600.0 / 2.0)
        shock_cme_sec_1au = cme_start_sec_1au - (cme_cfg['gap_shock_cme_hours'] * 3600.0)

        # Analytical derivation of the CME propagation speed
        v_jump_1au = (cr_shock_cme_1au - 1.0) * cme_cfg['cme_v_jump_scale']
        v0_cme = w_bg_1au + v_jump_1au

        # Flare onset time
        t_transit_1au_sec = (1.0 * au_to_km) / v0_cme
        cme_launch_sec_global = shock_cme_sec_1au - t_transit_1au_sec
        cme_launch_idx_global = int(cme_launch_sec_global / dt)

        # Statistical drag parameters from the literature
        mean_drag_fast, std_drag_fast = 1.39e-7, 0.45e-7
        mean_drag_slow, std_drag_slow = 0.67e-7, 0.12e-7

        if flg['include_shock'].lower() == 'y':
            gamma = rng_drag.normal((mean_drag_fast + mean_drag_slow) / 2.0, (std_drag_fast + std_drag_slow) / 2.0)
        else:
            if flg['wind_type'].lower() == 'fast':
                gamma = rng_drag.normal(mean_drag_fast, std_drag_fast)
            else:
                gamma = rng_drag.normal(mean_drag_slow, std_drag_slow)
    else:
        v0_cme, w_bg_1au, gamma = np.nan, np.nan, np.nan
        cme_launch_idx_global = -1

    # Back-projection of the large-scale background solar wind at 1 au on the SHIELD probes
    for i in range(num_probes):
        cme_mask_i = np.zeros(n_points, dtype=bool)
        cme_bounds_h_i = None
        hcs_time_h_i = None
        sheath_bounds_h_i = None
        epd_shock_idx_i = -1

        r_au_i = r_probes[i]
        lon_rad_i = np.radians(lon_probes[i])

        # 1. Radial shift (usiamo la media per prevenire shock-folding)
        delta_r_km = (1.0 - r_au_i) * au_to_km
        shift_rad_sec = delta_r_km / v_avg_est

        # 2. Co-rotating (longitudinal) shift con wrap-around [-180, 180]
        lon_wrapped_i = (lon_probes[i] + 180) % 360 - 180
        shift_lon_sec = np.radians(lon_wrapped_i) / bg['omega_sun']

        # Exact linear mapping of the local probe time to the 1 AU reference frame
        probe_time_sec = time_sec - shift_rad_sec + shift_lon_sec

        # --- EXACT ANALYTICAL EVALUATION ---
        if flg['include_shock'].lower() == 'y':
            v_fast_i = 0.5 * (1.0 + np.tanh((probe_time_sec / dt - shock_idx) / cfg['cir_shock']['shock_width_pts']))
        else:
            v_fast_i = np.ones(n_points) if flg['wind_type'].lower() == 'fast' else np.zeros(n_points)
        
        v_slow_i = 1.0 - v_fast_i

        v_sw_profile_i = bg['v_slow_target'] * v_slow_i + bg['v_fast_target'] * v_fast_i
        r_profile_i = bg['r_slow'] * v_slow_i + bg['r_fast'] * v_fast_i
        mag_comp_profile_i = bg['mag_comp_slow'] * v_slow_i + bg['mag_comp_fast'] * v_fast_i
        n_profile_i = bg['n_slow_target'] * v_slow_i + bg['n_fast_target'] * v_fast_i
        t_profile_i = bg['t_slow_target'] * v_slow_i + bg['t_fast_target'] * v_fast_i

        if flg['include_hcs'].lower() == 'y':
            hcs_cfg = cfg['hcs']
            hps_exp_i = np.exp(-((probe_time_sec / dt - hcs_idx) / (hcs_cfg['hcs_width_pts'] * 1.5))**2)
            n_profile_i += hcs_cfg['hps_density_peak'] * hps_exp_i
            t_profile_i -= (t_profile_i * (1.0 - hcs_cfg['hps_temp_dip'])) * hps_exp_i
        # -----------------------------------

        base_seed_i = master_seed + (i * 100)

        # Fast solar wind turbulence at the SHIELD probes
        db_par_f_i = shape_component(n_points, dt, f_break, p_param, var_b_par_f, base_seed_i + 4, pos_freqs, 1)
        db_perp1_f_i = shape_component(n_points, dt, f_break, p_param, var_b_perp_f, base_seed_i + 5, pos_freqs, 1)
        db_perp2_f_i = shape_component(n_points, dt, f_break, p_param, var_b_perp_f, base_seed_i + 6, pos_freqs, 1)
        dn_par_f_i = shape_component(n_points, dt, f_break, p_param, var_b_par_f, base_seed_i + 7, pos_freqs, 1)
        dn_perp1_f_i = shape_component(n_points, dt, f_break, p_param, var_b_perp_f, base_seed_i + 8, pos_freqs, 1)
        dn_perp2_f_i = shape_component(n_points, dt, f_break, p_param, var_b_perp_f, base_seed_i + 9, pos_freqs, 1)

        # Slow solar wind turbulence at the SHIELD probes
        db_par_s_i = shape_component(n_points, dt, f_break, p_param, var_b_par_s, base_seed_i + 10, pos_freqs, 0)
        db_perp1_s_i = shape_component(n_points, dt, f_break, p_param, var_b_perp_s, base_seed_i + 11, pos_freqs, 0)
        db_perp2_s_i = shape_component(n_points, dt, f_break, p_param, var_b_perp_s, base_seed_i + 12, pos_freqs, 0)
        dn_par_s_i = shape_component(n_points, dt, f_break, p_param, var_b_par_s, base_seed_i + 13, pos_freqs, 0)
        dn_perp1_s_i = shape_component(n_points, dt, f_break, p_param, var_b_perp_s, base_seed_i + 14, pos_freqs, 0)
        dn_perp2_s_i = shape_component(n_points, dt, f_break, p_param, var_b_perp_s, base_seed_i + 15, pos_freqs, 0)

        # Mixing fast/slow solar wind turbulence at the SHIELD probes
        db_par_i = db_par_f_i * np.sqrt(v_fast_i) + db_par_s_i * np.sqrt(v_slow_i)
        db_perp1_i = db_perp1_f_i * np.sqrt(v_fast_i) + db_perp1_s_i * np.sqrt(v_slow_i)
        db_perp2_i = db_perp2_f_i * np.sqrt(v_fast_i) + db_perp2_s_i * np.sqrt(v_slow_i)

        dn_par_i = dn_par_f_i * np.sqrt(v_fast_i) + dn_par_s_i * np.sqrt(v_slow_i)
        dn_perp1_i = dn_perp1_f_i * np.sqrt(v_fast_i) + dn_perp1_s_i * np.sqrt(v_slow_i)
        dn_perp2_i = dn_perp2_f_i * np.sqrt(v_fast_i) + dn_perp2_s_i * np.sqrt(v_slow_i)

        d_rho_f_i = shape_component(n_points, dt, f_break, p_param, bg['var_n_tot'], base_seed_i + 16, pos_freqs, 1)
        d_rho_s_i = shape_component(n_points, dt, f_break, p_param, bg['var_n_tot'], base_seed_i + 17, pos_freqs, 0)
        d_rho_fluct_i = d_rho_f_i * np.sqrt(v_fast_i) + d_rho_s_i * np.sqrt(v_slow_i)

        d_t_f_i = shape_component(n_points, dt, f_break, p_param, bg['var_t_tot'], base_seed_i + 18, pos_freqs, 1)
        d_t_s_i = shape_component(n_points, dt, f_break, p_param, bg['var_t_tot'], base_seed_i + 19, pos_freqs, 0)
        d_t_fluct_i = d_t_f_i * np.sqrt(v_fast_i) + d_t_s_i * np.sqrt(v_slow_i)

        dv_par_i = scale_v * (r_profile_i * db_par_i + np.sqrt(1.0 - r_profile_i**2) * dn_par_i)
        dv_perp1_i = scale_v * (r_profile_i * db_perp1_i + np.sqrt(1.0 - r_profile_i**2) * dn_perp1_i)
        dv_perp2_i = scale_v * (r_profile_i * db_perp2_i + np.sqrt(1.0 - r_profile_i**2) * dn_perp2_i)

        # Scaling factors
        scale_r2_i = (1.0 / r_au_i)**2
        scale_r1_i = (1.0 / r_au_i)
        scale_t_i = (1.0 / r_au_i)**0.8

        # Parker's spiral angle at the SHIELD probes
        r_km_i = r_au_i * au_to_km
        psi_i = np.arctan((bg['omega_sun'] * r_km_i) / v_sw_profile_i)

        b0_x_i = bg['b0_mag'] * np.cos(psi_i) * scale_r2_i
        b0_y_i = bg['b0_mag'] * np.sin(psi_i) * scale_r1_i
        b0_z_i = np.zeros(n_points)

        u_par_x_i, u_par_y_i = np.cos(psi_i), np.sin(psi_i)
        u_p1_x_i, u_p1_y_i = -np.sin(psi_i), np.cos(psi_i)

        # Large-scale background solar wind and turbulence scaling
        n_profile_i *= scale_r2_i
        t_profile_i *= scale_t_i

        db_par_i *= scale_r2_i
        db_perp1_i *= scale_r1_i
        db_perp2_i *= scale_r1_i
        d_rho_fluct_i *= scale_r2_i
        d_t_fluct_i *= scale_t_i

        bx_tmp_i = b0_x_i + db_perp1_i * u_p1_x_i
        by_tmp_i = b0_y_i + db_perp1_i * u_p1_y_i
        bz_tmp_i = b0_z_i + db_perp2_i * 1.0

        b_tmp_mag_i = np.sqrt(bx_tmp_i**2 + by_tmp_i**2 + bz_tmp_i**2)
        b_target_i = np.sqrt(b0_x_i**2 + b0_y_i**2 + b0_z_i**2) + db_par_i

        bx_i = bx_tmp_i * (b_target_i / b_tmp_mag_i)
        by_i = by_tmp_i * (b_target_i / b_tmp_mag_i)
        bz_i = bz_tmp_i * (b_target_i / b_tmp_mag_i)

        vx_i = v_sw_profile_i + dv_par_i * u_par_x_i + dv_perp1_i * u_p1_x_i
        vy_i = dv_par_i * u_par_y_i + dv_perp1_i * u_p1_y_i
        vz_i = dv_perp2_i

        # Time shift of the 1 au CIR shock profile on the SHIELD probes
        if flg['include_shock'].lower() == 'y':
            cr_shock = cfg['cir_shock']['compression_ratio_shock']
            shock_profile_i = 1.0 * v_slow_i + cr_shock * v_fast_i

            by_i *= shock_profile_i
            bz_i *= shock_profile_i
            n_profile_i *= shock_profile_i
            t_profile_i *= shock_profile_i

        # Time shift of the 1 au HCS/HPS crossing profile on the SHIELD probes
        if flg['include_hcs'].lower() == 'y':
            hcs_profile_i = -1.0 * np.tanh((probe_time_sec / dt - hcs_idx) / cfg['hcs']['hcs_width_pts'])
            
            bx_i *= hcs_profile_i
            by_i *= hcs_profile_i

            zero_crossings = np.where(np.diff(np.sign(hcs_profile_i)))[0]
            if len(zero_crossings) > 0:
                hcs_time_h_i = time_hours[zero_crossings[0]]

        # DBM time propagation and CME generation on the SHIELD probes
        if flg['flux_rope'].lower() == 'y':
            r_target_km = r_au_i * au_to_km
            r_1au_km = 1.0 * au_to_km
            delta_r_cme_km = r_target_km - r_1au_km

            # Integrated analytical equation of the DBM
            def dbm_root(t):
                delta_v = v0_cme - w_bg_1au
                drag_term = np.sign(delta_v) * (1.0 / gamma) * np.log(1.0 + gamma * np.abs(delta_v) * t)
                return (w_bg_1au * t + drag_term) - np.abs(delta_r_cme_km)

            if np.abs(delta_r_cme_km) > 1000.0:
                t_guess = np.abs(delta_r_cme_km) / v0_cme
                try:
                    dt_flight_sec = fsolve(dbm_root, t_guess)[0]
                    shift_cme_sec = dt_flight_sec if delta_r_cme_km > 0 else -dt_flight_sec
                except:
                    shift_cme_sec = delta_r_cme_km / v0_cme
            else:
                shift_cme_sec = 0.0

            t_center_sec_i = t_center_1au_sec + shift_cme_sec

            # CME radial expansion on the SHIELD probes
            r_cme_1au = cme_cfg['fr_dur_max_h'] / 2.0
            r_cme_i = r_cme_1au * r_au_i
            fr_amp_max_i = cme_cfg['fr_amp_max'] * (1.0 / r_au_i)**1.5

            lambda_probe_i = np.radians(lat_probes[i])
            phi_probe_i = np.radians(lon_probes[i])
            lambda_cme = np.radians(cme_cfg['lambda_cme_deg'])
            phi_cme = np.radians(cme_cfg['phi_cme_deg'])

            cos_delta_i = np.sin(lambda_probe_i)*np.sin(lambda_cme) + np.cos(lambda_probe_i)*np.cos(lambda_cme)*np.cos(phi_probe_i - phi_cme)
            delta_angle_i = np.arccos(np.clip(cos_delta_i, -1.0, 1.0))
            half_width_cme = np.radians(cme_cfg['half_width_cme_deg'])

            impact_dist_i = (delta_angle_i / half_width_cme) * r_cme_i

            if impact_dist_i < r_cme_i:
                rope_half_i = np.sqrt(r_cme_i**2 - impact_dist_i**2)
                fr_dur_h_i = rope_half_i * 2.0
                fr_amp_i = fr_amp_max_i * (1.0 - (impact_dist_i/r_cme_i)**2)
            else:
                fr_dur_h_i = 0.0
                fr_amp_i = 0.0

            # --- 1. DEFINIZIONE DEI TEMPI DELLA CME ---
            cme_start_sec_i = t_center_sec_i - (fr_dur_h_i * 3600.0 / 2.0)
            cme_end_sec_i = t_center_sec_i + (fr_dur_h_i * 3600.0 / 2.0)
            cme_start_idx_i = int(cme_start_sec_i / dt)
            cme_end_idx_i = int(cme_end_sec_i / dt)
            
            gap_sec_i = (cme_cfg['gap_shock_cme_hours'] * 3600.0) * r_au_i
            shock_cme_time_sec_i = cme_start_sec_i - gap_sec_i
            shock_cme_idx_i = int(shock_cme_time_sec_i / dt)
            epd_shock_idx_i = shock_cme_idx_i

            # --- 2. OPERATORI TOPOLOGICI GLOBALI C^\infty ---
            # Sheath (da shock_cme_idx_i a cme_start_idx_i)
            fade_sheath = max(10.0, cme_cfg['shock_cme_width_pts'] * 2.0)
            Xi_sheath = 0.5 * (np.tanh((t_array - shock_cme_idx_i) / cme_cfg['shock_cme_width_pts']) - 
                               np.tanh((t_array - cme_start_idx_i) / fade_sheath))
            
            # Magnetic Cloud (da cme_start_idx_i a cme_end_idx_i)
            fade_mc = max(10.0, (fr_dur_h_i * 3600.0 / dt) * 0.05)
            Xi_mc = 0.5 * (np.tanh((t_array - cme_start_idx_i) / fade_mc) - 
                           np.tanh((t_array - cme_end_idx_i) / fade_mc))

            # --- 3. TERMODINAMICA CONTINUA (Niente gradini!) ---
            b_bg_local_i = np.sqrt(b0_x_i**2 + b0_y_i**2 + b0_z_i**2) + 1e-5
            shock_lateral_decay = np.exp(-0.5 * (impact_dist_i / r_cme_i)**2)
            cme_strength_i = (fr_amp_max_i * shock_lateral_decay) / np.mean(b_bg_local_i)
            cr_shock_cme_i = np.clip(1.2 + (cme_strength_i * cme_cfg['cme_shock_efficiency']), a_min=None, a_max=3.5)

            # Densità e Temp: salgono docilmente con la sheath, scendono nella MC
            n_profile_i *= (1.0 + (cr_shock_cme_i - 1.0) * Xi_sheath)
            n_profile_i *= (1.0 - Xi_mc * (1.0 - cme_cfg['fr_density_dip']))

            t_profile_i *= (1.0 + (cr_shock_cme_i * cme_cfg['cme_sheath_t_scale'] - 1.0) * Xi_sheath)
            t_profile_i *= (1.0 - Xi_mc * (1.0 - cme_cfg['fr_temp_dip']))

            # Quenching della turbolenza bilanciato (manteniamo 50% di rumore per realismo)
            eta_quench = 0.5
            quenching_mask = 1.0 - Xi_mc * (1.0 - eta_quench)
            d_rho_fluct_i *= quenching_mask
            d_t_fluct_i *= quenching_mask

            # CME-driven shock sul background
            shock_cme_profile_i = 1.0 + (cr_shock_cme_i - 1.0) * 0.5 * (1.0 + np.tanh((t_array - shock_cme_idx_i) / cme_cfg['shock_cme_width_pts']))
            by_i *= shock_cme_profile_i
            bz_i *= shock_cme_profile_i

            v_jump_i = (cr_shock_cme_i - 1.0) * cme_cfg['cme_v_jump_scale']
            vx_i += v_jump_i * (0.5 * (1.0 + np.tanh((t_array - shock_cme_idx_i) / cme_cfg['shock_cme_width_pts'])))

            # --- 4. GENERAZIONE FLUX ROPE ---
            theta_fr = np.radians(cme_cfg['theta_fr_deg'])
            phi_fr = np.radians(cme_cfg['phi_fr_deg'])

            tau_fr_i = (t_array*dt - t_center_sec_i) / (fr_dur_h_i * 3600.0 / 2.0 + 1e-10)
            idx_fr_i = np.where(np.abs(tau_fr_i) <= 1.5)[0]

            if len(idx_fr_i) > 0 and fr_dur_h_i > 0:
                cme_mask_i[idx_fr_i] = True
                cme_bounds_h_i = (cme_start_sec_i / 3600.0, cme_end_sec_i / 3600.0)

                decay_profile_i = np.exp(-cme_cfg['asymmetry_factor'] * (tau_fr_i[idx_fr_i] + 1.0) / 2.0)
                alpha_r_i = 2.4048 * np.abs(tau_fr_i[idx_fr_i])
                b_axial_i = fr_amp_i * sp.j0(alpha_r_i) * decay_profile_i
                b_poloidal_i = np.where(np.abs(tau_fr_i[idx_fr_i]) <= 1.0, 
                                        fr_amp_i * sp.j1(alpha_r_i) * np.sign(tau_fr_i[idx_fr_i]) * decay_profile_i, 
                                        0.0)

                n_x, n_y, n_z = np.cos(theta_fr), np.sin(theta_fr), 0.0
                p1_x, p1_y, p1_z = -np.sin(theta_fr), np.cos(theta_fr), 0.0
                p2_x, p2_y, p2_z = 0.0, 0.0, 1.0

                pol_p1_i = b_poloidal_i * np.cos(phi_fr)
                pol_p2_i = b_poloidal_i * np.sin(phi_fr)

                # Prepariamo i campi analitici della CME su tutto il dominio
                b_mc_x = np.zeros(n_points)
                b_mc_y = np.zeros(n_points)
                b_mc_z = np.zeros(n_points)

                b_mc_x[idx_fr_i] = b_axial_i*n_x + pol_p1_i*p1_x + pol_p2_i*p2_x
                b_mc_y[idx_fr_i] = b_axial_i*n_y + pol_p1_i*p1_y + pol_p2_i*p2_y
                b_mc_z[idx_fr_i] = b_axial_i*n_z + pol_p1_i*p1_z + pol_p2_i*p2_z

                # --- FILTRAGGIO DC/AC E QUENCHING INTELLIGENTE ---
                # Estraiamo la media esatta (DC) del background
                mean_bx = b0_x_i
                mean_by = b0_y_i * shock_cme_profile_i
                mean_bz = b0_z_i * shock_cme_profile_i

                # Isoliamo il puro rumore turbolento (AC)
                fluct_x = bx_i - mean_bx
                fluct_y = by_i - mean_by
                fluct_z = bz_i - mean_bz

                # Operatore di Quenching: smorza SOLO le fluttuazioni ad alta frequenza al 15%
                eta_quench_b = 0.15
                quenching_mask_b = 1.0 - Xi_mc * (1.0 - eta_quench_b)

                # Ricostruzione fisica esatta:
                # 1. Il campo medio passa dolcemente dalla Spirale di Parker (mean) al Flux Rope puro (b_mc)
                # 2. Il rumore turbolento (fluct) viene stritolato dalla maschera di quenching
                bx_i = mean_bx * (1.0 - Xi_mc) + b_mc_x * Xi_mc + fluct_x * quenching_mask_b
                by_i = mean_by * (1.0 - Xi_mc) + b_mc_y * Xi_mc + fluct_y * quenching_mask_b
                bz_i = mean_bz * (1.0 - Xi_mc) + b_mc_z * Xi_mc + fluct_z * quenching_mask_b
                # -------------------------------------------------

                vx_i[idx_fr_i] -= (cme_cfg['fr_expansion_speed'] * tau_fr_i[idx_fr_i]) * Xi_mc[idx_fr_i]

                if impact_dist_i > 0.0:
                    impact_azimuth_i = np.arctan2(lambda_probe_i - lambda_cme, phi_probe_i - phi_cme)
                    v_transverse_i = cme_cfg['fr_expansion_speed'] * (impact_dist_i / r_cme_i)
                    vy_i[idx_fr_i] += (v_transverse_i * np.cos(impact_azimuth_i)) * Xi_mc[idx_fr_i]
                    vz_i[idx_fr_i] += (v_transverse_i * np.sin(impact_azimuth_i)) * Xi_mc[idx_fr_i]

            # --- 5. RUMORE SHEATH ---
            if shock_cme_idx_i > 0 and cme_start_idx_i > shock_cme_idx_i:
                sheath_len_i = cme_start_idx_i - shock_cme_idx_i
                sheath_idx_i = shock_cme_idx_i + np.arange(sheath_len_i)

                if len(sheath_idx_i) > 0:
                    sheath_bounds_h_i = (time_hours[sheath_idx_i[0]], time_hours[sheath_idx_i[-1]])
                    sheath_turbulence_i = 1.0 + (cr_shock_cme_i - 1.0) * 0.4
                    noise_amp_i = (cr_shock_cme_i - 1.0) * 0.3

                    bx_i[sheath_idx_i] *= (1.0 + np.random.RandomState(base_seed_i + 20).randn(sheath_len_i) * (noise_amp_i / 2.0))
                    by_i[sheath_idx_i] *= sheath_turbulence_i * (1.0 + np.random.RandomState(base_seed_i + 21).randn(sheath_len_i) * noise_amp_i)
                    bz_i[sheath_idx_i] *= sheath_turbulence_i * (1.0 + np.random.RandomState(base_seed_i + 22).randn(sheath_len_i) * noise_amp_i)

                    vx_i[sheath_idx_i] += np.random.RandomState(base_seed_i + 23).randn(sheath_len_i) * noise_amp_i * cme_cfg['cme_sheath_v_par_scale']
                    vy_i[sheath_idx_i] += np.random.RandomState(base_seed_i + 24).randn(sheath_len_i) * noise_amp_i * cme_cfg['cme_sheath_v_perp_scale']
                    vz_i[sheath_idx_i] += np.random.RandomState(base_seed_i + 25).randn(sheath_len_i) * noise_amp_i * cme_cfg['cme_sheath_v_perp_scale']

                    d_rho_fluct_i[sheath_idx_i] += np.random.RandomState(base_seed_i + 26).randn(sheath_len_i) * noise_amp_i * cme_cfg['cme_sheath_n_scale']
                    d_t_fluct_i[sheath_idx_i] += np.random.RandomState(base_seed_i + 27).randn(sheath_len_i) * noise_amp_i * float(cme_cfg['cme_sheath_t_fluct_scale'])

        # Solar wind plasma and magnetic field times series at the SHIELD probes
        n_density_i = np.clip(n_profile_i + d_rho_fluct_i, a_min=0.1, a_max=None)
        t_temperature_i = np.clip(t_profile_i + d_t_fluct_i, a_min=1000.0, a_max=None)

        # Solar Energetic Particles (SEPs) on the SHIELD probes
        epd_cfg = cfg['epd']
        c_km_s = 299792.458

        if cfg['flags']['flux_rope'].lower() == 'y':
            # 1. Path length (Parker's spiral)
            v_mean_i = np.mean(v_sw_profile_i)
            a_i = bg['omega_sun'] / v_mean_i
            r_km_i = r_au_i * au_to_km
            path_length_km_i = 0.5 * r_km_i * np.sqrt(1.0 + (a_i * r_km_i)**2) + (0.5 / a_i) * np.arcsinh(a_i * r_km_i)

            # 2. SEP travel times
            he_delay_hours_i = (path_length_km_i / (epd_cfg['he_beta'] * c_km_s)) / 3600.0
            le_delay_hours_i = (path_length_km_i / (epd_cfg['le_beta'] * c_km_s)) / 3600.0

            # 3. Radial flux attenuation
            he_peak_local_i = epd_cfg['he_peak'] * scale_r2_i
            le_peak_local_i = epd_cfg['le_peak'] * scale_r2_i

            # SEP peak at the shock front on the SHIELD probes
            le_sep_local_i = epd_cfg['le_sep'] * scale_r2_i * ((cr_shock_cme_i - 1.0) / 2.0)

            # 4. Real flux
            flux_he_real_i = generate_sep_profile(t_array, dt, cme_launch_idx_global, epd_shock_idx_i, he_delay_hours_i, epd_cfg['he_bg'], he_peak_local_i, 0.0, epd_cfg['he_decay'], epd_cfg['epd_le_sep_rise'], epd_cfg['epd_le_sep_decay'])
            flux_le_real_i = generate_sep_profile(t_array, dt, cme_launch_idx_global, epd_shock_idx_i, le_delay_hours_i, epd_cfg['le_bg'], le_peak_local_i, le_sep_local_i, epd_cfg['le_decay'], epd_cfg['epd_le_sep_rise'], epd_cfg['epd_le_sep_decay'])

            # 5. Turbulent flux modulation
            sep_turb_he_i = shape_component(n_points, dt, f_break, p_param, epd_cfg['turb_variance'], base_seed_i + 28, pos_freqs, 1)
            sep_turb_le_i = shape_component(n_points, dt, f_break, p_param, epd_cfg['turb_variance'], base_seed_i + 29, pos_freqs, 1)

            flux_he_i = flux_he_real_i * np.exp(sep_turb_he_i)
            flux_le_i = flux_le_real_i * np.exp(sep_turb_le_i)
        else:
            flux_he_i = np.ones(n_points) * epd_cfg['he_bg']
            flux_le_i = np.ones(n_points) * epd_cfg['le_bg']

        # Sensor acquisition (transfer functions)
        inst = cfg['instruments']

        # Magnetometer sensor
        bx_acq_i = apply_sensor_transfer_function(bx_i, dt, inst['mag_cutoff'], inst['mag_noise'], inst['mag_adc'], inst['mag_fsr'], base_seed_i + 30)
        by_acq_i = apply_sensor_transfer_function(by_i, dt, inst['mag_cutoff'], inst['mag_noise'], inst['mag_adc'], inst['mag_fsr'], base_seed_i + 31)
        bz_acq_i = apply_sensor_transfer_function(bz_i, dt, inst['mag_cutoff'], inst['mag_noise'], inst['mag_adc'], inst['mag_fsr'], base_seed_i + 32)

        # Solar wind plasma sensor
        vx_acq_i = apply_sensor_transfer_function(vx_i, dt, inst['swa_cutoff'], inst['swa_noise_v'], inst['swa_adc'], inst['swa_fsr_v'], base_seed_i + 33)
        vy_acq_i = apply_sensor_transfer_function(vy_i, dt, inst['swa_cutoff'], inst['swa_noise_v'], inst['swa_adc'], inst['swa_fsr_v'], base_seed_i + 34)
        vz_acq_i = apply_sensor_transfer_function(vz_i, dt, inst['swa_cutoff'], inst['swa_noise_v'], inst['swa_adc'], inst['swa_fsr_v'], base_seed_i + 35)

        n_acq_i = apply_sensor_transfer_function(n_density_i, dt, inst['swa_cutoff'], inst['swa_noise_n'], inst['swa_adc'], inst['swa_fsr_n'], base_seed_i + 36)
        n_acq_i = np.clip(n_acq_i, a_min=0.1, a_max=None)

        t_acq_i = apply_sensor_transfer_function(t_temperature_i, dt, inst['swa_cutoff'], inst['swa_noise_t'], inst['swa_adc'], inst['swa_fsr_t'], base_seed_i + 37)
        t_acq_i = np.clip(t_acq_i, a_min=1000.0, a_max=None)

        # Energetic particle detector
        flux_he_acq_i = apply_epd_hardware(flux_he_i, dt, inst['epd_gf'], inst['epd_deadtime'], base_seed_i + 38)
        flux_le_acq_i = apply_epd_hardware(flux_le_i, dt, inst['epd_gf'], inst['epd_deadtime'], base_seed_i + 39)

        # Telemetry gaps & downling simulation
        gap_mask_i = np.zeros(n_points, dtype=bool)
        rng_gaps_i = np.random.RandomState(base_seed_i + 40)

        # 1. Random NaNs
        num_nans = int((cfg['telemetry']['nan_percentage'] / 100.0) * n_points)
        nan_indices_i = rng_gaps_i.choice(n_points, num_nans, replace=False)
        gap_mask_i[nan_indices_i] = True

        # 2. Continuous gaps
        for _ in range(cfg['telemetry']['num_holes']):
            hole_start_i = rng_gaps_i.randint(0, max(1, n_points - cfg['telemetry']['hole_width_pts']))
            gap_mask_i[hole_start_i : hole_start_i + cfg['telemetry']['hole_width_pts']] = True

        # Creating "Downlink" time series by inserting NaN values
        vx_dl_i = np.where(gap_mask_i, np.nan, vx_acq_i)
        vy_dl_i = np.where(gap_mask_i, np.nan, vy_acq_i)
        vz_dl_i = np.where(gap_mask_i, np.nan, vz_acq_i)
        n_dl_i = np.where(gap_mask_i, np.nan, n_acq_i)
        t_dl_i = np.where(gap_mask_i, np.nan, t_acq_i)
        bx_dl_i = np.where(gap_mask_i, np.nan, bx_acq_i)
        by_dl_i = np.where(gap_mask_i, np.nan, by_acq_i)
        bz_dl_i = np.where(gap_mask_i, np.nan, bz_acq_i)
        flux_he_dl_i = np.where(gap_mask_i, np.nan, flux_he_acq_i)
        flux_le_dl_i = np.where(gap_mask_i, np.nan, flux_le_acq_i)

        # Linear interpolation for recovering time gaps and NaNs
        vx_interp_i = interpolate_gaps(vx_dl_i, gap_mask_i)
        vy_interp_i = interpolate_gaps(vy_dl_i, gap_mask_i)
        vz_interp_i = interpolate_gaps(vz_dl_i, gap_mask_i)
        v_interp_i = interpolate_gaps(np.sqrt(vx_dl_i**2 + vy_dl_i**2 + vz_dl_i**2), gap_mask_i)
        n_interp_i = interpolate_gaps(n_dl_i, gap_mask_i)
        t_interp_i = interpolate_gaps(t_dl_i, gap_mask_i)
        bx_interp_i = interpolate_gaps(bx_dl_i, gap_mask_i)
        by_interp_i = interpolate_gaps(by_dl_i, gap_mask_i)
        bz_interp_i = interpolate_gaps(bz_dl_i, gap_mask_i)
        b_interp_i = interpolate_gaps(np.sqrt(bx_dl_i**2 + by_dl_i**2 + bz_dl_i**2), gap_mask_i)

        # Power Spectral Density (PSD)
        fft_b_i = norm_fft(np.sqrt(bx_i**2 + by_i**2 + bz_i**2))
        fft_bx_i = norm_fft(bx_i)
        fft_by_i = norm_fft(by_i)
        fft_bz_i = norm_fft(bz_i)
        fft_vx_i = norm_fft(vx_i)
        fft_vy_i = norm_fft(vy_i)
        fft_vz_i = norm_fft(vz_i)
        fft_rho_i = norm_fft(n_density_i)
        fft_t_i = norm_fft(t_temperature_i)

        psd_com_b_i = (np.abs(fft_b_i[1:n_half])**2) * 2.0 * dt * n_points
        psd_dir_b_i = (np.abs(fft_bx_i[1:n_half])**2 + np.abs(fft_by_i[1:n_half])**2 + np.abs(fft_bz_i[1:n_half])**2) * 2.0 * dt * n_points
        psd_dir_v_i = (np.abs(fft_vx_i[1:n_half])**2 + np.abs(fft_vy_i[1:n_half])**2 + np.abs(fft_vz_i[1:n_half])**2) * 2.0 * dt * n_points
        psd_rho_i = (np.abs(fft_rho_i[1:n_half])**2) * 2.0 * dt * n_points
        psd_t_i = (np.abs(fft_t_i[1:n_half])**2) * 2.0 * dt * n_points

        scale_b_i = np.mean(psd_dir_b_i[idx_break:window_end]) / np.mean(y_ref_53[idx_break:window_end])
        y_ref_b_53_i = y_ref_53 * scale_b_i
        y_ref_b_1_i = y_ref_1 * scale_b_i * (f_break**(-2.0/3.0))

        scale_v_i = np.mean(psd_dir_v_i[idx_break:window_end]) / np.mean(y_ref_53[idx_break:window_end])
        y_ref_v_53_i = y_ref_53 * scale_v_i
        y_ref_v_1_i = y_ref_1 * scale_v_i * (f_break**(-2.0/3.0))

        scale_rho_i = np.mean(psd_rho_i[idx_break:window_end]) / np.mean(y_ref_53[idx_break:window_end])
        y_ref_rho_53_i = y_ref_53 * scale_rho_i
        y_ref_rho_1_i = y_ref_1 * scale_rho_i * (f_break**(-2.0/3.0))

        scale_t_i = np.mean(psd_t_i[idx_break:window_end]) / np.mean(y_ref_53[idx_break:window_end])
        y_ref_t_53_i = y_ref_53 * scale_t_i
        y_ref_t_1_i = y_ref_1 * scale_t_i * (f_break**(-2.0/3.0))

        magnetic_compressibility_i = psd_com_b_i / psd_dir_b_i

        fft_b_dl_i = norm_fft(b_interp_i)
        fft_bx_dl_i = norm_fft(bx_interp_i)
        fft_by_dl_i = norm_fft(by_interp_i)
        fft_bz_dl_i = norm_fft(bz_interp_i)
        fft_vx_dl_i = norm_fft(vx_interp_i)
        fft_vy_dl_i = norm_fft(vy_interp_i)
        fft_vz_dl_i = norm_fft(vz_interp_i)
        fft_rho_dl_i = norm_fft(n_interp_i)
        fft_t_dl_i = norm_fft(t_interp_i)

        psd_com_b_dl_i = (np.abs(fft_b_dl_i[1:n_half])**2) * 2.0 * dt * n_points
        psd_dir_b_dl_i = (np.abs(fft_bx_dl_i[1:n_half])**2 + np.abs(fft_by_dl_i[1:n_half])**2 + np.abs(fft_bz_dl_i[1:n_half])**2) * 2.0 * dt * n_points
        psd_dir_v_dl_i = (np.abs(fft_vx_dl_i[1:n_half])**2 + np.abs(fft_vy_dl_i[1:n_half])**2 + np.abs(fft_vz_dl_i[1:n_half])**2) * 2.0 * dt * n_points
        psd_rho_dl_i = (np.abs(fft_rho_dl_i[1:n_half])**2) * 2.0 * dt * n_points
        psd_t_dl_i = (np.abs(fft_t_dl_i[1:n_half])**2) * 2.0 * dt * n_points

        scale_b_dl_i = np.mean(psd_dir_b_dl_i[idx_break:window_end]) / np.mean(y_ref_53[idx_break:window_end])
        y_ref_b_53_dl_i = y_ref_53 * scale_b_dl_i
        y_ref_b_1_dl_i = y_ref_1 * scale_b_dl_i * (f_break**(-2.0/3.0))

        scale_v_dl_i = np.mean(psd_dir_v_dl_i[idx_break:window_end]) / np.mean(y_ref_53[idx_break:window_end])
        y_ref_v_53_dl_i = y_ref_53 * scale_v_dl_i
        y_ref_v_1_dl_i = y_ref_1 * scale_v_dl_i * (f_break**(-2.0/3.0))

        scale_rho_dl_i = np.mean(psd_rho_dl_i[idx_break:window_end]) / np.mean(y_ref_53[idx_break:window_end])
        y_ref_rho_53_dl_i = y_ref_53 * scale_rho_dl_i
        y_ref_rho_1_dl_i = y_ref_1 * scale_rho_dl_i * (f_break**(-2.0/3.0))

        scale_t_dl_i = np.mean(psd_t_dl_i[idx_break:window_end]) / np.mean(y_ref_53[idx_break:window_end])
        y_ref_t_53_dl_i = y_ref_53 * scale_t_dl_i
        y_ref_t_1_dl_i = y_ref_1 * scale_t_dl_i * (f_break**(-2.0/3.0))

        magnetic_compressibility_dl_i = psd_com_b_dl_i / psd_dir_b_dl_i

        # Flatness (intermittency)
        flatness_b_i = np.zeros(n_tau)
        flatness_v_i = np.zeros(n_tau)
        flatness_rho_i = np.zeros(n_tau)
        flatness_t_i = np.zeros(n_tau)

        flatness_b_dl_i = np.zeros(n_tau)
        flatness_v_dl_i = np.zeros(n_tau)
        flatness_rho_dl_i = np.zeros(n_tau)
        flatness_t_dl_i = np.zeros(n_tau)

        for k in range(n_tau):
            tk = int(tau[k])

            db_i = np.sqrt(bx_i**2 + by_i**2 + bz_i**2)[tk:] - np.sqrt(bx_i**2 + by_i**2 + bz_i**2)[:-tk]
            dv_i = np.sqrt(vx_i**2 + vy_i**2 + vz_i**2)[tk:] - np.sqrt(vx_i**2 + vy_i**2 + vz_i**2)[:-tk]
            d_rho_i = n_density_i[tk:] - n_density_i[:-tk]
            d_t_i = t_temperature_i[tk:] - t_temperature_i[:-tk]

            db_dl_i = b_interp_i[tk:] - b_interp_i[:-tk]
            dv_dl_i = v_interp_i[tk:] - v_interp_i[:-tk]
            d_rho_dl_i = n_interp_i[tk:] - n_interp_i[:-tk]
            d_t_dl_i = t_interp_i[tk:] - t_interp_i[:-tk]

            flatness_b_i[k] = np.mean(np.abs(db_i)**4) / (np.mean(np.abs(db_i)**2)**2) if np.mean(np.abs(db_i)**2) > 0 else np.nan
            flatness_v_i[k] = np.mean(np.abs(dv_i)**4) / (np.mean(np.abs(dv_i)**2)**2) if np.mean(np.abs(dv_i)**2) > 0 else np.nan
            flatness_rho_i[k] = np.mean(np.abs(d_rho_i)**4) / (np.mean(np.abs(d_rho_i)**2)**2) if np.mean(np.abs(d_rho_i)**2) > 0 else np.nan
            flatness_t_i[k] = np.mean(np.abs(d_t_i)**4) / (np.mean(np.abs(d_t_i)**2)**2) if np.mean(np.abs(d_t_i)**2) > 0 else np.nan

            flatness_b_dl_i[k] = np.mean(np.abs(db_dl_i)**4) / (np.mean(np.abs(db_dl_i)**2)**2) if np.mean(np.abs(db_dl_i)**2) > 0 else np.nan
            flatness_v_dl_i[k] = np.mean(np.abs(dv_dl_i)**4) / (np.mean(np.abs(dv_dl_i)**2)**2) if np.mean(np.abs(dv_dl_i)**2) > 0 else np.nan
            flatness_rho_dl_i[k] = np.mean(np.abs(d_rho_dl_i)**4) / (np.mean(np.abs(d_rho_dl_i)**2)**2) if np.mean(np.abs(d_rho_dl_i)**2) > 0 else np.nan
            flatness_t_dl_i[k] = np.mean(np.abs(d_t_dl_i)**4) / (np.mean(np.abs(d_t_dl_i)**2)**2) if np.mean(np.abs(d_t_dl_i)**2) > 0 else np.nan

        # Magnetic helicity spectrogram
        v_sw_avg_i = np.mean(np.sqrt(vx_i**2 + vy_i**2 + vz_i**2))
        hm_i, scale_avg_hm_i, scale_h_wavelet = calculate_magnetic_helicity(by_i, bz_i, dt, v_sw_avg_i)

        v_sw_avg_dl_i = np.nanmean(v_interp_i)
        hm_dl_i, scale_avg_hm_dl_i, _ = calculate_magnetic_helicity(by_interp_i, bz_interp_i, dt, v_sw_avg_dl_i)

        # Physical metrics
        metrics_i = calculate_probe_metrics(dt, n_points, np.sqrt(bx_i**2 + by_i**2 + bz_i**2), bz_i, vx_interp_i, vz_i, np.sqrt(vx_i**2 + vy_i**2 + vz_i**2), n_density_i, t_temperature_i, magnetic_compressibility_i, cme_mask_i, r_au_i, flg['flux_rope'], gamma)

        # Saving time series
        cme_mask_probes.append(cme_mask_i)
        cme_bounds_probes.append(cme_bounds_h_i)
        hcs_time_probes.append(hcs_time_h_i)
        sheath_bounds_probes.append(sheath_bounds_h_i)
        epd_shock_idx_probes.append(epd_shock_idx_i)

        vx_probes.append(vx_i)
        vy_probes.append(vy_i)
        vz_probes.append(vz_i)
        v_sw_probes.append(np.sqrt(vx_i**2 + vy_i**2 + vz_i**2))
        n_density_probes.append(n_density_i)
        t_temperature_probes.append(t_temperature_i)
        bx_probes.append(bx_i)
        by_probes.append(by_i)
        bz_probes.append(bz_i)
        b_probes.append(np.sqrt(bx_i**2 + by_i**2 + bz_i**2))
        flux_he_probes.append(flux_he_i)
        flux_le_probes.append(flux_le_i)
        vx_acq_probes.append(vx_acq_i)
        vy_acq_probes.append(vy_acq_i)
        vz_acq_probes.append(vz_acq_i)
        v_sw_acq_probes.append(np.sqrt(vx_acq_i**2 + vy_acq_i**2 + vz_acq_i**2))
        n_density_acq_probes.append(n_acq_i)
        t_temperature_acq_probes.append(t_acq_i)
        bx_acq_probes.append(bx_acq_i)
        by_acq_probes.append(by_acq_i)
        bz_acq_probes.append(bz_acq_i)
        b_acq_probes.append(np.sqrt(bx_acq_i**2 + by_acq_i**2 + bz_acq_i**2))
        flux_he_acq_probes.append(flux_he_acq_i)
        flux_le_acq_probes.append(flux_le_acq_i)
        vx_dl_probes.append(vx_dl_i)
        vy_dl_probes.append(vy_dl_i)
        vz_dl_probes.append(vz_dl_i)
        v_sw_dl_probes.append(np.sqrt(vx_dl_i**2 + vy_dl_i**2 + vz_dl_i**2))
        n_density_dl_probes.append(n_dl_i)
        t_temperature_dl_probes.append(t_dl_i)
        bx_dl_probes.append(bx_dl_i)
        by_dl_probes.append(by_dl_i)
        bz_dl_probes.append(bz_dl_i)
        b_dl_probes.append(np.sqrt(bx_dl_i**2 + by_dl_i**2 + bz_dl_i**2))
        flux_he_dl_probes.append(flux_he_dl_i)
        flux_le_dl_probes.append(flux_le_dl_i)
        vx_interp_probes.append(vx_interp_i)
        vy_interp_probes.append(vy_interp_i)
        vz_interp_probes.append(vz_interp_i)
        v_sw_interp_probes.append(v_interp_i)
        n_density_interp_probes.append(n_interp_i)
        t_temperature_interp_probes.append(t_interp_i)
        bx_interp_probes.append(bx_interp_i)
        by_interp_probes.append(by_interp_i)
        bz_interp_probes.append(bz_interp_i)
        b_interp_probes.append(b_interp_i)

        psd_com_b_probes.append(psd_com_b_i)
        psd_dir_b_probes.append(psd_dir_b_i)
        psd_dir_v_probes.append(psd_dir_v_i)
        psd_rho_probes.append(psd_rho_i)
        psd_t_probes.append(psd_t_i)
        mag_comp_probes.append(magnetic_compressibility_i)
        flatness_b_probes.append(flatness_b_i)
        flatness_v_probes.append(flatness_v_i)
        flatness_rho_probes.append(flatness_rho_i)
        flatness_t_probes.append(flatness_t_i)
        psd_com_b_dl_probes.append(psd_com_b_dl_i)
        psd_dir_b_dl_probes.append(psd_dir_b_dl_i)
        psd_dir_v_dl_probes.append(psd_dir_v_dl_i)
        psd_rho_dl_probes.append(psd_rho_dl_i)
        psd_t_dl_probes.append(psd_t_dl_i)
        mag_comp_dl_probes.append(magnetic_compressibility_dl_i)
        flatness_b_dl_probes.append(flatness_b_dl_i)
        flatness_v_dl_probes.append(flatness_v_dl_i)
        flatness_rho_dl_probes.append(flatness_rho_dl_i)
        flatness_t_dl_probes.append(flatness_t_dl_i)

        y_ref_b_53_probes.append(y_ref_b_53_i)
        y_ref_b_1_probes.append(y_ref_b_1_i)
        y_ref_v_53_probes.append(y_ref_v_53_i)
        y_ref_v_1_probes.append(y_ref_v_1_i)
        y_ref_rho_53_probes.append(y_ref_rho_53_i)
        y_ref_rho_1_probes.append(y_ref_rho_1_i)
        y_ref_t_53_probes.append(y_ref_t_53_i)
        y_ref_t_1_probes.append(y_ref_t_1_i)
        y_ref_b_53_dl_probes.append(y_ref_b_53_dl_i)
        y_ref_b_1_dl_probes.append(y_ref_b_1_dl_i)
        y_ref_v_53_dl_probes.append(y_ref_v_53_dl_i)
        y_ref_v_1_dl_probes.append(y_ref_v_1_dl_i)
        y_ref_rho_53_dl_probes.append(y_ref_rho_53_dl_i)
        y_ref_rho_1_dl_probes.append(y_ref_rho_1_dl_i)
        y_ref_t_53_dl_probes.append(y_ref_t_53_dl_i)
        y_ref_t_1_dl_probes.append(y_ref_t_1_dl_i)

        hm_probes.append(hm_i)
        scale_avg_hm_probes.append(scale_avg_hm_i)
        hm_dl_probes.append(hm_dl_i)
        scale_avg_hm_dl_probes.append(scale_avg_hm_dl_i)

        metrics_list_probes.append(metrics_i)

    sim_data = {
        'cme_mask': np.array(cme_mask_probes),
        'cme_bounds': np.array(cme_bounds_probes),
        'hcs_time': np.array(hcs_time_probes),
        'sheath_bounds': np.array(sheath_bounds_probes),
        'epd_shock_idx': np.array(epd_shock_idx_probes),

        'bx': np.array(bx_probes), 'by': np.array(by_probes), 'bz': np.array(bz_probes), 'b': np.array(b_probes),
        'vx': np.array(vx_probes), 'vy': np.array(vy_probes), 'vz': np.array(vz_probes), 'v': np.array(v_sw_probes),
        'n_density': np.array(n_density_probes),
        't_temperature': np.array(t_temperature_probes),
        'flux_he': np.array(flux_he_probes), 'flux_le': np.array(flux_le_probes),

        'bx_acq': np.array(bx_acq_probes), 'by_acq': np.array(by_acq_probes), 'bz_acq': np.array(bz_acq_probes), 'b_acq': np.array(b_acq_probes),
        'vx_acq': np.array(vx_acq_probes), 'vy_acq': np.array(vy_acq_probes), 'vz_acq': np.array(vz_acq_probes), 'v_acq': np.array(v_sw_acq_probes),
        'n_density_acq': np.array(n_density_acq_probes),
        't_temperature_acq': np.array(t_temperature_acq_probes),
        'flux_he_acq': np.array(flux_he_acq_probes), 'flux_le_acq': np.array(flux_le_acq_probes),

        'bx_dl': np.array(bx_dl_probes), 'by_dl': np.array(by_dl_probes), 'bz_dl': np.array(bz_dl_probes), 'b_dl': np.array(b_dl_probes),
        'vx_dl': np.array(vx_dl_probes), 'vy_dl': np.array(vy_dl_probes), 'vz_dl': np.array(vz_dl_probes), 'v_dl': np.array(v_sw_dl_probes),
        'n_density_dl': np.array(n_density_dl_probes),
        't_temperature_dl': np.array(t_temperature_dl_probes),
        'flux_he_dl': np.array(flux_he_dl_probes), 'flux_le_dl': np.array(flux_le_dl_probes),

        'bx_interp': np.array(bx_interp_probes), 'by_interp': np.array(by_interp_probes), 'bz_interp': np.array(bz_interp_probes), 'b_interp': np.array(b_interp_probes),
        'vx_interp': np.array(vx_interp_probes), 'vy_interp': np.array(vy_interp_probes), 'vz_interp': np.array(vz_interp_probes), 'v_interp': np.array(v_sw_interp_probes),
        'n_density_interp': np.array(n_density_interp_probes),
        't_temperature_interp': np.array(t_temperature_interp_probes),

        'psd_com_b': np.array(psd_com_b_probes),
        'psd_dir_b': np.array(psd_dir_b_probes),
        'psd_dir_v': np.array(psd_dir_v_probes),
        'psd_rho': np.array(psd_rho_probes),
        'psd_t': np.array(psd_t_probes),
        'mag_comp': np.array(mag_comp_probes),

        'psd_com_b_dl': np.array(psd_com_b_dl_probes),
        'psd_dir_b_dl': np.array(psd_dir_b_dl_probes),
        'psd_dir_v_dl': np.array(psd_dir_v_dl_probes),
        'psd_rho_dl': np.array(psd_rho_dl_probes),
        'psd_t_dl': np.array(psd_t_dl_probes),
        'mag_comp_dl': np.array(mag_comp_dl_probes),

        'flatness_b': np.array(flatness_b_probes),
        'flatness_v': np.array(flatness_v_probes),
        'flatness_rho': np.array(flatness_rho_probes),
        'flatness_t': np.array(flatness_t_probes),

        'flatness_b_dl': np.array(flatness_b_dl_probes),
        'flatness_v_dl': np.array(flatness_v_dl_probes),
        'flatness_rho_dl': np.array(flatness_rho_dl_probes),
        'flatness_t_dl': np.array(flatness_t_dl_probes),

        'y_ref_b_53': np.array(y_ref_b_53_probes), 'y_ref_b_1': np.array(y_ref_b_1_probes),
        'y_ref_v_53': np.array(y_ref_v_53_probes), 'y_ref_v_1': np.array(y_ref_v_1_probes),
        'y_ref_rho_53': np.array(y_ref_rho_53_probes), 'y_ref_rho_1': np.array(y_ref_rho_1_probes),
        'y_ref_t_53': np.array(y_ref_t_53_probes), 'y_ref_t_1': np.array(y_ref_t_1_probes),

        'y_ref_b_53_dl': np.array(y_ref_b_53_dl_probes), 'y_ref_b_1_dl': np.array(y_ref_b_1_dl_probes),
        'y_ref_v_53_dl': np.array(y_ref_v_53_dl_probes), 'y_ref_v_1_dl': np.array(y_ref_v_1_dl_probes),
        'y_ref_rho_53_dl': np.array(y_ref_rho_53_dl_probes), 'y_ref_rho_1_dl': np.array(y_ref_rho_1_dl_probes),
        'y_ref_t_53_dl': np.array(y_ref_t_53_dl_probes), 'y_ref_t_1_dl': np.array(y_ref_t_1_dl_probes),

        'hm': np.array(hm_probes), 'scale_avg_hm': np.array(scale_avg_hm_probes),
        'hm_dl': np.array(hm_dl_probes), 'scale_avg_hm_dl': np.array(scale_avg_hm_dl_probes),

        'metrics': np.array(metrics_list_probes)
    }

    return time_hours, plot_freqs, tau_minutes, scale_h_wavelet, master_seed, sim_data

# Plot definition
def plot_timeseries(ax, x, y, title, ylabel, show_zero=False, is_log=False, cme_bounds=None, hcs_time=None, sheath_bounds=None, **kwargs):
    plot_params = {'color': 'black', 'linewidth': 1}
    plot_params.update(kwargs)
    ax.plot(x, y, **plot_params)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(r'$Time\,\,[h]$')
    ax.set_xlim(0, max(x))
    if show_zero: ax.axhline(0, color='r', linestyle='--', zorder=0)
    if is_log: ax.set_yscale('log')

    has_transients = False
    if cme_bounds is not None and len(cme_bounds) == 2 and not np.isnan(cme_bounds[0]):
        ax.axvspan(cme_bounds[0], cme_bounds[1], color='red', alpha=0.15, label='CME')
        has_transients = True
    if hcs_time is not None and not np.isnan(hcs_time):
        ax.axvline(hcs_time, color='green', linestyle='--', linewidth=2, label='HCS crossing')
        has_transients = True
    if sheath_bounds is not None and len(sheath_bounds) == 2 and not np.isnan(sheath_bounds[0]):
        ax.axvspan(sheath_bounds[0], sheath_bounds[1], color='blue', alpha=0.15, label='Sheath region')
        has_transients = True

    if has_transients or 'label' in kwargs:
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), loc='upper right', fontsize='small', framealpha=0.8)

def plot_psd(ax, f, psd, ref53, ref1, title, ylabel, flg, f_break):
    ax.loglog(f, psd, color='black', linewidth=1.5)
    ax.loglog(f, ref53, 'g--', linewidth=1.5)
    idx_53 = int(len(f) * 0.8)
    ax.text(f[idx_53], ref53[idx_53] * 2.5, r'$f^{-5/3}$', color='green', fontsize=12, fontweight='bold')
    if flg['wind_type'].lower() == 'fast' or flg['include_shock'].lower() == 'y':
        ax.loglog(f, ref1, 'r--', linewidth=1.5)
        ax.axvline(f_break, color='b', linestyle=':')
        idx_break = np.where(f >= f_break)[0]
        idx_1 = int(idx_break[0] * 0.5) if len(idx_break) > 0 else int(len(f) * 0.1)
        ax.text(f[idx_1], ref1[idx_1] * 2.5, r'$f^{-1}$', color='red', fontsize=12, fontweight='bold')
        ax.text(f_break * 1.15, 0.9, r'$f_{break}$', color='blue', fontsize=12, fontweight='bold', transform=ax.get_xaxis_transform())
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(r'$Frequency\,\,[Hz]$')

def plot_flatness(ax, t, flat, title):
    ax.semilogx(t, flat, 'ko', markersize=4)
    ax.axhline(3.0, color='b', linestyle='--')
    ax.text(min(t)*1.2, 3.3, 'Gaussian threshold (=3)', color='b')
    ax.set_title(title)
    ax.set_ylabel(r'$\mathcal{F}(\tau)$')
    ax.set_xlabel(r'$Time scale\,\,\tau$ [min]')

def plot_mag_compressibility(ax, f, mag_comp, title):
    ax.loglog(f, mag_comp, 'k-')
    mean_comp = np.mean(mag_comp)
    ax.axhline(mean_comp, color='r', linestyle='--')
    ax.text(min(f)*1.5, mean_comp*1.5, f'Average={mean_comp:.3f}', color='r')
    ax.set_title(title)
    ax.set_ylabel(r'$C_{B}$')
    ax.set_xlabel(r'$Frequency\,\,[Hz]$')

def plot_epd(ax, x, f_he, f_le, title, cme_bounds=None, shock_idx=None, **kwargs):
    color = kwargs.pop('color', 'black')
    base_label = kwargs.pop('label', '')
    alpha = kwargs.pop('alpha', 1.0)
    label_he = f"{base_label} HE channel (>50 MeV)" if base_label else 'HE channel (>50 MeV)'
    label_le = f"{base_label} LE channel (>10 MeV)" if base_label else 'LE channel (>10 MeV)'
    ax.plot(x, f_he, color=color, linewidth=1.5, label=label_he, alpha=alpha, **kwargs)
    ax.plot(x, f_le, color=color, linewidth=0.5, label=label_le, alpha=alpha, **kwargs)
    ax.set_yscale('log')
    ax.set_title(title)
    ax.set_ylabel(r'$Flux\,\,[counts\,\,cm^{-2}\,\,sr^{-1}\,\,s^{-1}]$')
    ax.set_xlabel(r'$Time\,\,[h]$')
    ax.set_xlim(0, max(x))

    if cme_bounds is not None and len(cme_bounds) == 2 and not np.isnan(cme_bounds[0]):
        ax.axvspan(cme_bounds[0], cme_bounds[1], color='red', alpha=0.15, label='CME')
    if shock_idx is not None and shock_idx > 0:
        ax.axvline(x[shock_idx], color='orange', linestyle='--', linewidth=2, label='CME shock')

    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ncol = 2 if base_label else 1
    ax.legend(by_label.values(), by_label.keys(), loc='lower left', fontsize='small', framealpha=0.8, ncol=ncol)

def plot_helicity_spectrogram(time_h, scale_h, hm_2d, scale_avg_hm, small_scale_h, large_scale_h, cme_bounds=None, title=r'$Magnetic\,\,helicity\,\,spectrogram$'):
    log_scales_h = np.log2(scale_h)

    levels = 50
    max_hm = np.nanmax(np.abs(hm_2d))
    contour_levels = np.linspace(-max_hm, max_hm, levels)

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(10, 8), gridspec_kw={'height_ratios': [2, 1]})

    # Top panel
    cf = ax_top.contourf(time_h, log_scales_h, hm_2d, levels=contour_levels, cmap='RdBu_r', vmin=-max_hm, vmax=max_hm)
    ax_top.set_ylim(np.log2(large_scale_h), np.log2(small_scale_h))

    y_ticks_val = [4, 8, 16, 32, 64]
    ax_top.set_yticks(np.log2(y_ticks_val))
    ax_top.set_yticklabels(y_ticks_val)

    ax_top.set_ylabel(r'$Scale\,\,[h]$')
    ax_top.set_title(title)
    ax_top.set_xlim(min(time_h), max(time_h))

    cbar = fig.colorbar(cf, ax=ax_top, location='top', pad=0.08)
    cbar.set_label(r'$H_{m}\,\,[nT^{2}\,\,s\,\,Hz^{-8/3}]$')

    # CME bounds
    if cme_bounds is not None and len(cme_bounds) == 2 and not np.isnan(cme_bounds[0]):
        t_start, t_end = cme_bounds
        ax_top.axvline(t_start, color='k', linestyle='--', linewidth=2)
        ax_top.axvline(t_end, color='k', linestyle='--', linewidth=2)
        ax_bot.axvline(t_start, color='k', linestyle='--', linewidth=2)
        ax_bot.axvline(t_end, color='k', linestyle='--', linewidth=2)

    # Bottom panel
    ax_bot.plot(time_h, scale_avg_hm, 'k-')
    ax_bot.axhline(0, color='r', linestyle='--')
    ax_bot.set_xlim(min(time_h), max(time_h))
    ax_bot.set_xlabel(r'$Time\,\,[h]$')
    ax_bot.set_ylabel(f'$Scale-avg\,\,H_m$\n{int(small_scale_h)}$-${int(large_scale_h)} $h$')

    return fig

# ======================
# == 5. WEB FRONT-END ==
# ======================

st.title("🛰 SHIELD E2E Mission Performance Model")
st.markdown("""
This *End-to-End* simulator generates high-resolution synthetic time series of the solar wind and main heliospheric transients, such as Coronal Mass Ejections (CMEs), Corotating Interaction Regions (CIRs), Heliospheric Current Sheet (HCS) crossings. It is designed to test the multi-spacecraft SHIELD data acquisition chain, validate instrument requirements, and provide a testing environment for predictive *Space Weather* algorithms.
""")
st.markdown("---")
st.write("Use the sidebar to configure the transients and solar wind plasma properties")

if st.button("Run simulation", type="primary"):
    with st.spinner('Computing MHD turbulent cascade and solar wind transients...'):
        time_h, freqs, taus, scale_h, used_seed, sim_data = run_simulation(cfg)

        # Saving to session_state
        st.session_state['sim_completed'] = True
        st.session_state['time_h'] = time_h
        st.session_state['freqs'] = freqs
        st.session_state['taus'] = taus
        st.session_state['scale_h'] = scale_h
        st.session_state['used_seed'] = used_seed
        st.session_state['sim_data'] = sim_data

if st.session_state.get('sim_completed', False):

    st.success('Simulation successfully completed!')

    time_h = st.session_state['time_h']
    freqs = st.session_state['freqs']
    taus = st.session_state['taus']
    scale_h = st.session_state['scale_h']
    used_seed = st.session_state['used_seed']
    sim_data = st.session_state['sim_data']

    # Multi-spacecraft orbital diagram
    st.markdown("### 🪐 SHIELD constellation overview")
    st.markdown("**2D diagram of the CME impact on the SHIELD constellation in the ecliptic plane**")

    fig_orb, ax_orb = plt.subplots(figsize=(6, 6), subplot_kw={'projection': 'polar'})
    ax_orb.set_theta_zero_location('E')
    ax_orb.set_theta_direction(1) # Counterclockwise

    # Sun and Earth's orbit (reference)
    ax_orb.plot(0, 0, 'yo', markersize=15, color='yellow', label='Sun')
    theta_orbit = np.linspace(0, 2*np.pi, 200)
    ax_orb.plot(theta_orbit, np.ones_like(theta_orbit)*1.0, 'k--', alpha=0.3)
    ax_orb.plot(0, 1.0, 'go', markersize=10, color='blue', label='Earth')

    # Key Region 1 (KR1)
    x1 = np.linspace(1.0, 0.0, 50)
    y1 = -np.sqrt(3) * (x1 - 1.0)
    y2 = np.linspace(np.sqrt(3), -np.sqrt(3), 50)
    x2 = np.zeros_like(y2)
    x3 = np.linspace(0.0, 1.0, 50)
    y3 = np.sqrt(3) * (x3 - 1.0)
    x_poly = np.concatenate([x1, x2, x3])
    y_poly = np.concatenate([y1, y2, y3])
    theta_poly = np.arctan2(y_poly, x_poly)
    r_poly = np.hypot(x_poly, y_poly)

    ax_orb.fill(theta_poly, r_poly, color='gold', alpha=0.2, label='Key Region 1', zorder=1)

    # Individual probes in the SHIELD constellation
    colors = cm.rainbow(np.linspace(0, 1, num_probes))
    for i in range(num_probes):
        c = colors[i % len(colors)]
        ax_orb.plot(np.radians(lon_probes[i]), r_probes[i], marker='D', markersize=5, color=c, markeredgecolor='black', label=f"Probe {i+1}")

    # CME (if present)
    if cfg['flags']['flux_rope'].lower() == 'y':
        phi_cme = np.radians(cfg['cme']['phi_cme_deg'])
        half_width_cme = np.radians(cfg['cme']['half_width_cme_deg'])

        max_r = max(r_probes) if r_probes else 1.0
        r_cme_front = max_r * 1.10

        cme = np.linspace(phi_cme - half_width_cme, phi_cme + half_width_cme, 100)
        ax_orb.fill_between(cme, 0, np.ones_like(cme) * r_cme_front, color='red', alpha=0.25, label='CME')
        ax_orb.plot([phi_cme, phi_cme], [0, r_cme_front], 'r-', linewidth=1.5, label='CME axis (true)')

        # Estimated CME direction
        valid_probes = [i for i in range(num_probes) if sim_data['metrics'][i]['dbm_tt_hours'] > 0]

        if len(valid_probes) >= 3:
            t_peaks, phi_est = cme_direction_estimate(time_h, sim_data['scale_avg_hm'], r_probes, lon_probes)
            ax_orb.plot([np.radians(phi_est), np.radians(phi_est)], [0, r_cme_front], 'b--', linewidth=1.5, label='CME axis (estimated)')

    ax_orb.set_ylim(0, max(r_probes + [1.0]) * 1.4)
    ax_orb.set_yticks([0.5, 1.0, 1.5])
    ax_orb.set_yticklabels(['0.5 au', '1.0 au', '1.5 au'])
    ax_orb.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=4, frameon=False)
    fig_orb.subplots_adjust(bottom=0.25)

    st.pyplot(fig_orb, use_container_width=True)
    st.caption(f"Schematic representation of the impact geometry of the simulated Coronal Mass Ejection (CME) with SHIELD")

    st.markdown("---")

    # Physical metrics panel (quick-look)
    st.markdown("### 📊 Quick-look Physical Parameters of the Run")

    # One tab for each SHIELD probe in the constellation
    tabs_list = [f"🛰 Probe {i+1} ({r_probes[i]:.2f} au, {lon_probes[i]:.2f}°)" for i in range(num_probes)]
    probe_tabs = st.tabs(tabs_list)

    for i, tab in enumerate(probe_tabs):
        # Metrics for all the SHIELD probes
        m = sim_data['metrics'][i]

        with tab:
            st.markdown(f"**Metrics for Probe {i+1} at distance {r_probes[i]:.2f} au and longitude {lon_probes[i]:.2f}°**")
            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric(label="Mean plasma beta ⟨β⟩", value=f"{m['mean_beta']:.3f}")
                st.metric(label="Mean magnetic field intensity ⟨|B|⟩", value=f"{m['mean_b']:.2f} nT")
            with col2:
                st.metric(label="Mean Alfvénicity", value=f"{m['r_measured']:.3f}")
                st.metric(label="Magnetic field intensity peak", value=f"{m['max_b']:.2f} nT")
            with col3:
                st.metric(label="Mean solar wind bulk speed ⟨|V|⟩", value=f"{m['mean_v']:.1f} km/s")
                st.metric(label="Mean solar wind plasma density ⟨n⟩", value=f"{m['mean_n']:.2f} cm⁻³")
            with col4:
                st.metric(label="Average magnetic compressibility", value=f"{m['mean_comp']:.3f}")

                t_parts = f"{m['mean_t']:.1e}".split('e')
                t_base = t_parts[0]
                t_exp = str(int(t_parts[1])).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
                st.metric(label="Mean solar wind plasma temperature ⟨T⟩", value=f"{t_base} × 10{t_exp} K")

            st.markdown("---")

            # DBM transit time prediction for SHIELD probes at <= 1.0 au
            if m['dbm_tt_hours'] > 0 and not np.isnan(m['dbm_tt_hours']):
                st.markdown("### 🏎️ Drag-Based Model (DBM) Forecast (to 1 au)")
                st.markdown(f"**Kinematic propagation of the CME from the SHIELD probe to Earth calculated solving the non-linear aerodynamic drag equation**")

                c1, c2, c3, c4 = st.columns(4)
                c1.metric(label="Local CME initial velocity ($v_{0}$)", value=f"{m['dbm_v0']:.1f} km/s")
                c2.metric(label="Local background solar wind speed ($w$)", value=f"{m['dbm_w']:.1f} km/s")
                c3.metric(label="Drag parameter ($\gamma$)", value=f"{m['dbm_gamma']:.2e} km⁻¹")

                tt_days = m['dbm_tt_hours'] / 24.0
                c4.metric(label="Predicted transit time to 1 au", value=f"{m['dbm_tt_hours']:.1f} h", delta=f"{tt_days:.1f} days", delta_color="off")
            elif m['dbm_tt_hours'] == 0.0:
                st.info("💡 Probe at or beyond 1 au. DBM forecast towards Earth not applicable")
            else:
                st.info("💡 No CME was detected crossing this probe in the current run")

            st.markdown("---")

    st.markdown("### 📈 Simulation output")
    probe_names = [f"Probe {i+1} ({r_probes[i]:.2f} au, {lon_probes[i]:.2f}°)" for i in range(num_probes)] + ["All probes"]
    selected_probe = st.selectbox("Select the probe:", probe_names)

    tab_main_1, tab_main_2, tab_main_3, tab_main_4 = st.tabs(["**(1) Simulated data**", "**(2) Acquired data**", "**(3) Downlink to Earth**", "**(4) Ground segment**"])

    with tab_main_1:
        tab_B, tab_V, tab_N, tab_T, tab_SEP = st.tabs(["Magnetic field", "Solar wind velocity", "Density", "Temperature", "Particle"])

        with tab_B:
            if selected_probe == "All probes":
                colors = cm.rainbow(np.linspace(0, 1, num_probes))

                # Time series
                fig0, axs0 = plt.subplots(2, 2, figsize=(10, 8))
                fig0.suptitle('Magnetic field (all SHIELD probes)')

                for i in range(num_probes):
                    c = colors[i]
                    lbl = f"Probe {i+1}"

                    plot_timeseries(axs0[0,0], time_h, sim_data['bx'][i], r'$B_{x}$', r'$B_{x}\,\,[nT]$', show_zero=True, color=c, label=lbl, alpha=0.8)
                    plot_timeseries(axs0[0,1], time_h, sim_data['by'][i], r'$B_{y}$', r'$B_{y}\,\,[nT]$', show_zero=True, color=c, label=lbl, alpha=0.8)
                    plot_timeseries(axs0[1,0], time_h, sim_data['bz'][i], r'$B_{z}$', r'$B_{z}\,\,[nT]$', show_zero=True, color=c, label=lbl, alpha=0.8)
                    plot_timeseries(axs0[1,1], time_h, sim_data['b'][i],  r'$|B|$',   r'$|B|\,\,[nT]$',   show_zero=False, color=c, label=lbl, alpha=0.8)

                plt.tight_layout()
                st.pyplot(fig0)
                st.caption(rf"Simulated magnetic field vector $\mathbf{{B}}$ time series")

                st.markdown("---")
            else:
                p_idx = int(selected_probe.split(" ")[1]) - 1

                # Time series
                fig0, axs0 = plt.subplots(2, 2, figsize=(10, 8))
                fig0.suptitle(f'Magnetic field at {r_probes[p_idx]:.2f} au')

                plot_timeseries(axs0[0,0], time_h, sim_data['bx'][p_idx], r'$B_{x}$', r'$B_{x}\,\,[nT]$', show_zero=True, cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])
                plot_timeseries(axs0[0,1], time_h, sim_data['by'][p_idx], r'$B_{y}$', r'$B_{y}\,\,[nT]$', show_zero=True, cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])
                plot_timeseries(axs0[1,0], time_h, sim_data['bz'][p_idx], r'$B_{z}$', r'$B_{z}\,\,[nT]$', show_zero=True, cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])
                plot_timeseries(axs0[1,1], time_h, sim_data['b'][p_idx], r'$|B|$', r'$|B|\,\,[nT]$', cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])

                plt.tight_layout()
                st.pyplot(fig0)
                st.caption(rf"Simulated magnetic field vector $\mathbf{{B}}$ time series")

                st.markdown("---")

                # Spectral analysis
                fig01, axs01 = plt.subplots(2, 2, figsize=(6, 6))
                # fig01.suptitle(f'Power Spectral Density (PSD), flatness & magnetic compressibility of B at {r_probes[p_idx]:.2f} au')

                plot_psd(axs01[0,0], freqs, sim_data['psd_dir_b'][p_idx], sim_data['y_ref_b_53'][p_idx], sim_data['y_ref_b_1'][p_idx], r'$PSD$', r'$PSD\,\,[nT^{2} Hz^{-1}]$', cfg['flags'], 1.0 / cfg['simulation']['t_break'])
                plot_flatness(axs01[1,0], taus, sim_data['flatness_b'][p_idx], r'$Flatness$')
                plot_mag_compressibility(axs01[0,1], freqs, sim_data['mag_comp'][p_idx], r'$Magnetic\,\,compressibility$')

                axs01[1,1].axis('off')

                plt.tight_layout()
                st.pyplot(fig01)
                st.caption(rf"Power Spectral Density (PSD), flatness, and magnetic compressibility spectrum of the simulated magnetic field vector $\mathbf{{B}}$ time series")

                st.markdown("---")

        with tab_V:
            if selected_probe == "All probes":
                colors = cm.rainbow(np.linspace(0, 1, num_probes))

                # Time series
                fig02, axs02 = plt.subplots(3, 1, figsize=(6, 9))

                for i in range(num_probes):
                    c = colors[i]
                    lbl = f"Node {i+1}"

                    plot_timeseries(axs02[0], time_h, sim_data['bx'][i], r'$Magnetic\,\,field\,\,x-component$', r'$B_{x}\,\,[nT]$', show_zero=True, color=c, label=lbl, alpha=0.8)
                    plot_timeseries(axs02[1], time_h, sim_data['by'][i], r'$Magnetic\,\,field\,\,y-component$', r'$B_{y}\,\,[nT]$', show_zero=True, color=c, label=lbl, alpha=0.8)
                    plot_timeseries(axs02[2], time_h, sim_data['b'][i], r'$Magnetic\,\,field\,\,magnitude$', r'$|B|\,\,[nT]$', show_zero=False, color=c, label=lbl, alpha=0.8)
#                    plot_timeseries(axs02[1], time_h, sim_data['n_density'][i], r'$Proton\,\,density$', r'$\rho\,\,[cm^{-3}]$', show_zero=False, color=c, label=lbl, alpha=0.8)
#                    plot_timeseries(axs02[2], time_h, sim_data['t_temperature'][i], r'$Proton\,\,temperature$', r'$T\,\,[K]$', show_zero=False, color=c, label=lbl, alpha=0.8)
#                    axs02[1,1].axis('off')

                plt.tight_layout()
                st.pyplot(fig02)
                st.caption(rf"Simulated solar wind velocity vector $\mathbf{{V}}$ time series")

                st.markdown("---")

                fig02b, axs02b = plt.subplots(2, 1, figsize=(6, 6))

                for i in range(num_probes):
                    c = colors[i]
                    lbl = f"Node {i+1}"

                    plot_timeseries(axs02b[0], time_h, sim_data['n_density'][i], r'$Proton\,\,density$', r'$\rho\,\,[cm^{-3}]$', show_zero=False, color=c, label=lbl, alpha=0.8)
                    plot_timeseries(axs02b[1], time_h, sim_data['t_temperature'][i], r'$Proton\,\,temperature$', r'$T\,\,[K]$', show_zero=False, color=c, label=lbl, alpha=0.8)
#                    axs02[1,1].axis('off')

                plt.tight_layout()
                st.pyplot(fig02b)
                st.caption(rf"Simulated solar wind velocity vector $\mathbf{{V}}$ time series")

                st.markdown("---")

            else:
                p_idx = int(selected_probe.split(" ")[1]) - 1

                # Time series
                fig02, axs02 = plt.subplots(3, 1, figsize=(6, 9))
                # fig02.suptitle(f'Solar wind plasma velocity at {r_probes[p_idx]:.2f} au')

                plot_timeseries(axs02[0], time_h, sim_data['bx'][p_idx], r'$Magnetic\,\,field\,\,x-component$', r'$B_{x}\,\,[nT]$', show_zero=True, cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])
                plot_timeseries(axs02[1], time_h, sim_data['by'][p_idx], r'$Magnetic\,\,field\,\,y-component$', r'$B_{y}\,\,[nT]$', show_zero=True, cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])
                plot_timeseries(axs02[2], time_h, sim_data['bz'][p_idx], r'$Magnetic\,\,field\,\,z-component$', r'$B_{z}\,\,[nT]$', show_zero=True, cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])

                plt.tight_layout()
                st.pyplot(fig02)
                st.caption(rf"Simulated solar wind velocity vector $\mathbf{{V}}$ time series")

                st.markdown("---")

                fig02c, axs02c = plt.subplots(1, 1, figsize=(6, 3))

                plot_timeseries(axs02c, time_h, sim_data['b'][p_idx], r'$Magnetic\,\,field\,\,magnitude$', r'$|B|\,\,[nT]$', cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])
                plt.tight_layout()
                st.pyplot(fig02c)
                st.caption(rf"Simulated solar wind velocity vector $\mathbf{{V}}$ time series")

                st.markdown("---")

                fig02d, axs02d = plt.subplots(3, 1, figsize=(6, 9))

                plot_timeseries(axs02d[0], time_h, sim_data['vx'][p_idx], r'$Velocity\,\,vector\,\,x-component$', r'$V_{x}\,\,[km s^{-1}]$', show_zero=False, cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])
                plot_timeseries(axs02d[1], time_h, sim_data['vy'][p_idx], r'$Velocity\,\,vector\,\,y-component$', r'$V_{y}\,\,[km s^{-1}]$', show_zero=True, cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])
                plot_timeseries(axs02d[2], time_h, sim_data['vz'][p_idx], r'$Velocity\,\,vector\,\,z-component$', r'$V_{z}\,\,[km s^{-1}]$', show_zero=True, cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])

                plt.tight_layout()
                st.pyplot(fig02d)
                st.caption(rf"Simulated solar wind velocity vector $\mathbf{{V}}$ time series")

                st.markdown("---")

                fig02e, axs02e = plt.subplots(3, 1, figsize=(6, 9))

                plot_timeseries(axs02e[0], time_h, sim_data['v'][p_idx], r'$Solar\,\,wind\,\,speed$', r'$V\,\,[km s^{-1}]$', show_zero=False, cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])
                plot_timeseries(axs02e[1], time_h, sim_data['n_density'][p_idx], r'$Proton\,\,density$', r'$\rho\,\,[cm^{-3}]$', show_zero=False, cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])
                plot_timeseries(axs02e[2], time_h, sim_data['t_temperature'][p_idx], r'$Proton\,\,temperature$', r'$T\,\,[K]$', cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])

                plt.tight_layout()
                st.pyplot(fig02e)
                st.caption(rf"Simulated solar wind velocity vector $\mathbf{{V}}$ time series")

                st.markdown("---")

                # Spectral analysis
                fig03, axs03 = plt.subplots(2, 2, figsize=(10, 8))
                fig03.suptitle(f'Power Spectral Density (PSD) & flatness of V at {r_probes[p_idx]:.2f} au')

                plot_psd(axs03[0,0], freqs, sim_data['psd_dir_v'][p_idx], sim_data['y_ref_v_53'][p_idx], sim_data['y_ref_v_1'][p_idx], r'$PSD$', r'$PSD\,\,[km^{2} s^{-2} Hz^{-1}]$', cfg['flags'], 1.0 / cfg['simulation']['t_break'])
                plot_flatness(axs03[0,1], taus, sim_data['flatness_v'][p_idx], r'$Flatness$')
                axs03[1,0].axis('off'); axs03[1,1].axis('off')

                plt.tight_layout()
                st.pyplot(fig03)
                st.caption(rf"Power Spectral Density (PSD) and flatness of the simulated solar wind velocity vector $\mathbf{{V}}$ time series")

                st.markdown("---")

        with tab_N:
            if selected_probe == "All probes":
                colors = cm.rainbow(np.linspace(0, 1, num_probes))

                # Time series
                fig04, axs04 = plt.subplots(1, 2, figsize=(10, 4))
                fig04.suptitle('Solar wind plasma density (all SHIELD probes)')

                for i in range(num_probes):
                    c = colors[i]
                    lbl = f"Probe {i+1}"

                    plot_timeseries(axs04[0], time_h, sim_data['n_density'][i], r'$Density$', r'$Density\,\,[cm^{-3}]$', show_zero=False, color=c, label=lbl, alpha=0.8)

                axs04[1].axis('off')

                plt.tight_layout()
                st.pyplot(fig04)
                st.caption(rf"Simulated solar wind plasma density $\rho$ time series")

                st.markdown("---")
            else:
                p_idx = int(selected_probe.split(" ")[1]) - 1
                
                # Time series
                fig04, axs04 = plt.subplots(1, 2, figsize=(10, 4))
                fig04.suptitle(f'Solar wind plasma density at {r_probes[p_idx]:.2f} au')

                plot_timeseries(axs04[0], time_h, sim_data['n_density'][p_idx], r'$Density$', r'$Density\,\,[cm^{-3}]$', cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])

                axs04[1].axis('off')

                plt.tight_layout()
                st.pyplot(fig04)
                st.caption(rf"Simulated solar wind plasma density $\rho$ time series")

                st.markdown("---")

                # Spectral analysis
                fig05, axs05 = plt.subplots(1, 2, figsize=(10, 4))
                fig05.suptitle(f'Power Spectral Density (PSD) & flatness of $\\rho$ at {r_probes[p_idx]:.2f} au')

                plot_psd(axs05[0], freqs, sim_data['psd_rho'][p_idx], sim_data['y_ref_rho_53'][p_idx], sim_data['y_ref_rho_1'][p_idx], r'$PSD$', r'$PSD\,\,[cm^{-6} Hz^{-1}]$', cfg['flags'], 1.0 / cfg['simulation']['t_break'])
                plot_flatness(axs05[1], taus, sim_data['flatness_rho'][p_idx], r'$Flatness$')

                plt.tight_layout()
                st.pyplot(fig05)
                st.caption(rf"Power Spectral Density (PSD) and flatness of the simulated solar wind plasma density $\rho$ time series")

                st.markdown("---")

        with tab_T:
            if selected_probe == "All probes":
                colors = cm.rainbow(np.linspace(0, 1, num_probes))

                # Time series
                fig06, axs06 = plt.subplots(1, 2, figsize=(10, 4))
                fig06.suptitle('Solar wind plasma temperature (all SHIELD probes)')

                for i in range(num_probes):
                    c = colors[i]
                    lbl = f"Probe {i+1}"

                    plot_timeseries(axs06[0], time_h, sim_data['t_temperature'][i], r'$Temperature$', r'$Temperature\,\,[K]$', is_log=True, color=c, label=lbl, alpha=0.8)

                axs06[1].axis('off')

                plt.tight_layout()
                st.pyplot(fig06)
                st.caption(rf"Simulated solar wind plasma temperature $T$ time series")

                st.markdown("---")
            else:
                p_idx = int(selected_probe.split(" ")[1]) - 1
                
                # Time series
                fig06, axs06 = plt.subplots(1, 2, figsize=(10, 4))
                fig06.suptitle(f'Solar wind plasma temperature at {r_probes[p_idx]:.2f} au')

                plot_timeseries(axs06[0], time_h, sim_data['t_temperature'][p_idx], r'$Temperature$', r'$Temperature\,\,[K]$', is_log=True, cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])

                axs06[1].axis('off')

                plt.tight_layout()
                st.pyplot(fig06)
                st.caption(rf"Simulated solar wind plasma temperature $T$ time series")

                st.markdown("---")

                # Spectral analysis
                fig07, axs07 = plt.subplots(1, 2, figsize=(10, 4))
                fig07.suptitle(f'Power Spectral Density (PSD) & flatness of T at {r_probes[p_idx]:.2f} au')

                plot_psd(axs07[0], freqs, sim_data['psd_t'][p_idx], sim_data['y_ref_t_53'][p_idx], sim_data['y_ref_t_1'][p_idx], r'$PSD$', r'$PSD\,\,[K^{2} Hz^{-1}]$', cfg['flags'], 1.0 / cfg['simulation']['t_break'])
                plot_flatness(axs07[1], taus, sim_data['flatness_t'][p_idx], r'$Flatness$')

                plt.tight_layout()
                st.pyplot(fig07)
                st.caption(rf"Power Spectral Density (PSD) and flatness of the simulated solar wind plasma temperature $T$ time series")

                st.markdown("---")

        with tab_SEP:
            if selected_probe == "All probes":
                colors = cm.rainbow(np.linspace(0, 1, num_probes))

                # Time series
                fig08, axs08 = plt.subplots(figsize=(10, 4))

                for i in range(num_probes):
                    c = colors[i]
                    lbl = f"Probe {i+1}"

                    plot_epd(axs08, time_h, sim_data['flux_he'][i], sim_data['flux_le'][i], 'SEP event flux (all SHIELD probes)', cme_bounds=None, shock_idx=None, color=c, label=lbl, alpha=0.8)

                plt.tight_layout()
                st.pyplot(fig08)
                st.caption("Simulated Solar Energetic Particle (SEP) flux time series")

                st.markdown("---")
            else:
                p_idx = int(selected_probe.split(" ")[1]) - 1

                # Time series
                fig08, axs08 = plt.subplots(figsize=(10, 4))

                plot_epd(axs08, time_h, sim_data['flux_he'][p_idx], sim_data['flux_le'][p_idx], f'SEP event flux at {r_probes[p_idx]:.2f} au', cme_bounds=sim_data['cme_bounds'][p_idx], shock_idx=sim_data['epd_shock_idx'][p_idx])

                plt.tight_layout()
                st.pyplot(fig08)
                st.caption("Simulated Solar Energetic Particle (SEP) flux time series")

                st.markdown("---")

    with tab_main_2:
        tab_B_acq, tab_V_acq, tab_N_acq, tab_T_acq, tab_SEP_acq = st.tabs(["Magnetic field", "Solar wind velocity", "Density", "Temperature", "Particle"])

        with tab_B_acq:
            if selected_probe == "All probes":
                colors = cm.rainbow(np.linspace(0, 1, num_probes))

                # Time series
                fig09, axs09 = plt.subplots(2, 2, figsize=(10, 8))
                fig09.suptitle('Aqcuired magnetic field (all SHIELD probes)')

                for i in range(num_probes):
                    c = colors[i]
                    lbl = f"Probe {i+1}"

                    plot_timeseries(axs09[0,0], time_h, sim_data['bx_acq'][i], r'$B_{x}$', r'$B_{x}\,\,[nT]$', show_zero=True, color=c, label=lbl, alpha=0.8)
                    plot_timeseries(axs09[0,1], time_h, sim_data['by_acq'][i], r'$B_{y}$', r'$B_{y}\,\,[nT]$', show_zero=True, color=c, label=lbl, alpha=0.8)
                    plot_timeseries(axs09[1,0], time_h, sim_data['bz_acq'][i], r'$B_{z}$', r'$B_{z}\,\,[nT]$', show_zero=True, color=c, label=lbl, alpha=0.8)
                    plot_timeseries(axs09[1,1], time_h, sim_data['b_acq'][i],  r'$|B|$',   r'$|B|\,\,[nT]$',   show_zero=False, color=c, label=lbl, alpha=0.8)

                plt.tight_layout()
                st.pyplot(fig09)
                st.caption(rf"Acquired magnetic field vector $\mathbf{{B}}$ time series")

                st.markdown("---")
            else:
                p_idx = int(selected_probe.split(" ")[1]) - 1

                # Time series
                fig09, axs09 = plt.subplots(2, 2, figsize=(10, 8))
                fig09.suptitle(f'Aqcuired magnetic field at {r_probes[p_idx]:.2f} au')

                plot_timeseries(axs09[0,0], time_h, sim_data['bx_acq'][p_idx], r'$B_{x}$', r'$B_{x}\,\,[nT]$', show_zero=True, cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])
                plot_timeseries(axs09[0,1], time_h, sim_data['by_acq'][p_idx], r'$B_{y}$', r'$B_{y}\,\,[nT]$', show_zero=True, cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])
                plot_timeseries(axs09[1,0], time_h, sim_data['bz_acq'][p_idx], r'$B_{z}$', r'$B_{z}\,\,[nT]$', show_zero=True, cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])
                plot_timeseries(axs09[1,1], time_h, sim_data['b_acq'][p_idx], r'$|B|$', r'$|B|\,\,[nT]$', cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])

                plt.tight_layout()
                st.pyplot(fig09)
                st.caption(rf"Acquired magnetic field vector $\mathbf{{B}}$ time series")

        with tab_V_acq:
            if selected_probe == "All probes":
                colors = cm.rainbow(np.linspace(0, 1, num_probes))

                # Time series
                fig10, axs10 = plt.subplots(2, 2, figsize=(10, 8))
                fig10.suptitle('Acquired solar wind plasma velocity (all SHIELD probes)')

                for i in range(num_probes):
                    c = colors[i]
                    lbl = f"Probe {i+1}"

                    plot_timeseries(axs10[0,0], time_h, sim_data['vx_acq'][i], r'$V_{x}$', r'$V_{x}\,\,[km s^{-1}]$', show_zero=False, color=c, label=lbl, alpha=0.8)
                    plot_timeseries(axs10[0,1], time_h, sim_data['vy_acq'][i], r'$V_{y}$', r'$V_{y}\,\,[km s^{-1}]$', show_zero=True, color=c, label=lbl, alpha=0.8)
                    plot_timeseries(axs10[1,0], time_h, sim_data['vz_acq'][i], r'$V_{z}$', r'$V_{z}\,\,[km s^{-1}]$', show_zero=True, color=c, label=lbl, alpha=0.8)
                    plot_timeseries(axs10[1,1], time_h, sim_data['v_acq'][i],  r'$|V|$',   r'$|V|\,\,[km s^{-1}]$',   show_zero=False, color=c, label=lbl, alpha=0.8)

                plt.tight_layout()
                st.pyplot(fig10)
                st.caption(rf"Acquired solar wind velocity vector $\mathbf{{V}}$ time series")

                st.markdown("---")
            else:
                p_idx = int(selected_probe.split(" ")[1]) - 1

                # Time series
                fig10, axs10 = plt.subplots(2, 2, figsize=(10, 8))
                fig10.suptitle(f'Acquired solar wind plasma velocity at {r_probes[p_idx]:.2f} au')

                plot_timeseries(axs10[0,0], time_h, sim_data['vx_acq'][p_idx], r'$V_{x}$', r'$V_{x}\,\,[km s^{-1}]$', cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])
                plot_timeseries(axs10[0,1], time_h, sim_data['vy_acq'][p_idx], r'$V_{y}$', r'$V_{y}\,\,[km s^{-1}]$', show_zero=True, cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])
                plot_timeseries(axs10[1,0], time_h, sim_data['vz_acq'][p_idx], r'$V_{z}$', r'$V_{z}\,\,[km s^{-1}]$', show_zero=True, cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])
                plot_timeseries(axs10[1,1], time_h, sim_data['v_acq'][p_idx], r'$|V|$', r'$|V|\,\,[km s^{-1}]$', cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])

                plt.tight_layout()
                st.pyplot(fig10)
                st.caption(rf"Acquired solar wind velocity vector $\mathbf{{V}}$ time series")

                st.markdown("---")

        with tab_N_acq:
            if selected_probe == "All probes":
                colors = cm.rainbow(np.linspace(0, 1, num_probes))

                # Time series
                fig11, axs11 = plt.subplots(1, 2, figsize=(10, 4))
                fig11.suptitle('Acquired solar wind plasma density (all SHIELD probes)')

                for i in range(num_probes):
                    c = colors[i]
                    lbl = f"Probe {i+1}"

                    plot_timeseries(axs11[0], time_h, sim_data['n_density_acq'][i], r'$Density$', r'$Density\,\,[cm^{-3}]$', show_zero=False, color=c, label=lbl, alpha=0.8)

                axs11[1].axis('off')

                plt.tight_layout()
                st.pyplot(fig11)
                st.caption(rf"Acquired solar wind plasma density $\rho$ time series")

                st.markdown("---")
            else:
                p_idx = int(selected_probe.split(" ")[1]) - 1
                
                # Time series
                fig11, axs11 = plt.subplots(1, 2, figsize=(10, 4))
                fig11.suptitle(f'Acquired solar wind plasma density at {r_probes[p_idx]:.2f} au')

                plot_timeseries(axs11[0], time_h, sim_data['n_density_acq'][p_idx], r'$Density$', r'$Density\,\,[cm^{-3}]$', cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])

                axs11[1].axis('off')

                plt.tight_layout()
                st.pyplot(fig11)
                st.caption(rf"Acquired solar wind plasma density $\rho$ time series")

                st.markdown("---")

        with tab_T_acq:
            if selected_probe == "All probes":
                colors = cm.rainbow(np.linspace(0, 1, num_probes))

                # Time series
                fig12, axs12 = plt.subplots(1, 2, figsize=(10, 4))
                fig12.suptitle('Acquired solar wind plasma temperature (all SHIELD probes)')

                for i in range(num_probes):
                    c = colors[i]
                    lbl = f"Probe {i+1}"

                    plot_timeseries(axs12[0], time_h, sim_data['t_temperature_acq'][i], r'$Temperature$', r'$Temperature\,\,[K]$', is_log=True, color=c, label=lbl, alpha=0.8)

                axs12[1].axis('off')

                plt.tight_layout()
                st.pyplot(fig12)
                st.caption(rf"Acquired solar wind plasma temperature $T$ time series")

                st.markdown("---")
            else:
                p_idx = int(selected_probe.split(" ")[1]) - 1
                
                # Time series
                fig12, axs12 = plt.subplots(1, 2, figsize=(10, 4))
                fig12.suptitle(f'Acquired solar wind plasma temperature at {r_probes[p_idx]:.2f} au')

                plot_timeseries(axs12[0], time_h, sim_data['t_temperature_acq'][p_idx], r'$Temperature$', r'$Temperature\,\,[K]$', is_log=True, cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])

                axs12[1].axis('off')

                plt.tight_layout()
                st.pyplot(fig12)
                st.caption(rf"Acquired solar wind plasma temperature $T$ time series")

                st.markdown("---")

        with tab_SEP_acq:
            if selected_probe == "All probes":
                colors = cm.rainbow(np.linspace(0, 1, num_probes))

                # Time series
                fig13, axs13 = plt.subplots(figsize=(10, 4))

                for i in range(num_probes):
                    c = colors[i]
                    lbl = f"Probe {i+1}"

                    plot_epd(axs13, time_h, sim_data['flux_he_acq'][i], sim_data['flux_le_acq'][i], 'Acquired SEP event flux (all SHIELD probes)', cme_bounds=None, shock_idx=None, color=c, label=lbl, alpha=0.8)

                plt.tight_layout()
                st.pyplot(fig13)
                st.caption("Acquired Solar Energetic Particle (SEP) flux time series")

                st.markdown("---")
            else:
                p_idx = int(selected_probe.split(" ")[1]) - 1

                # Time series
                fig13, axs13 = plt.subplots(figsize=(10, 4))

                plot_epd(axs13, time_h, sim_data['flux_he_acq'][p_idx], sim_data['flux_le_acq'][p_idx], f'Acquired SEP event flux at {r_probes[p_idx]:.2f} au', cme_bounds=sim_data['cme_bounds'][p_idx], shock_idx=sim_data['epd_shock_idx'][p_idx])

                plt.tight_layout()
                st.pyplot(fig13)
                st.caption("Acquired Solar Energetic Particle (SEP) flux time series")

                st.markdown("---")

    with tab_main_3:
        tab_B_dl, tab_V_dl, tab_N_dl, tab_T_dl, tab_SEP_dl = st.tabs(["Magnetic field", "Solar wind velocity", "Density", "Temperature", "Particle"])
 
        with tab_B_dl:
            if selected_probe == "All probes":
                colors = cm.rainbow(np.linspace(0, 1, num_probes))

                # Time series
                fig14, axs14 = plt.subplots(2, 2, figsize=(10, 8))
                fig14.suptitle('Downlinked magnetic field (all SHIELD probes)')

                for i in range(num_probes):
                    c = colors[i]
                    lbl = f"Probe {i+1}"

                    plot_timeseries(axs14[0,0], time_h, sim_data['bx_dl'][i], r'$B_{x}$', r'$B_{x}\,\,[nT]$', show_zero=True, color=c, label=lbl, alpha=0.8)
                    plot_timeseries(axs14[0,1], time_h, sim_data['by_dl'][i], r'$B_{y}$', r'$B_{y}\,\,[nT]$', show_zero=True, color=c, label=lbl, alpha=0.8)
                    plot_timeseries(axs14[1,0], time_h, sim_data['bz_dl'][i], r'$B_{z}$', r'$B_{z}\,\,[nT]$', show_zero=True, color=c, label=lbl, alpha=0.8)
                    plot_timeseries(axs14[1,1], time_h, sim_data['b_dl'][i],  r'$|B|$',   r'$|B|\,\,[nT]$',   show_zero=False, color=c, label=lbl, alpha=0.8)

                plt.tight_layout()
                st.pyplot(fig14)
                st.caption(rf"Downlinked magnetic field vector $\mathbf{{B}}$ time series")

                st.markdown("---")
            else:
                p_idx = int(selected_probe.split(" ")[1]) - 1

                # Time series
                fig14, axs14 = plt.subplots(2, 2, figsize=(10, 8))
                fig14.suptitle(f'Downlinked magnetic field at {r_probes[p_idx]:.2f} au')

                plot_timeseries(axs14[0,0], time_h, sim_data['bx_dl'][p_idx], r'$B_{x}$', r'$B_{x}\,\,[nT]$', show_zero=True, cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])
                plot_timeseries(axs14[0,1], time_h, sim_data['by_dl'][p_idx], r'$B_{y}$', r'$B_{y}\,\,[nT]$', show_zero=True, cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])
                plot_timeseries(axs14[1,0], time_h, sim_data['bz_dl'][p_idx], r'$B_{z}$', r'$B_{z}\,\,[nT]$', show_zero=True, cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])
                plot_timeseries(axs14[1,1], time_h, sim_data['b_dl'][p_idx], r'$|B|$', r'$|B|\,\,[nT]$', cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])

                plt.tight_layout()
                st.pyplot(fig14)
                st.caption(rf"Downlinked magnetic field vector $\mathbf{{B}}$ time series")

                st.markdown("---")

                # Spectral analysis
                fig15, axs15 = plt.subplots(2, 2, figsize=(10, 8))
                fig15.suptitle(f'Power Spectral Density (PSD), flatness & magnetic compressibility of downlinked B at {r_probes[p_idx]:.2f} au')

                plot_psd(axs15[0,0], freqs, sim_data['psd_dir_b_dl'][p_idx], sim_data['y_ref_b_53_dl'][p_idx], sim_data['y_ref_b_1_dl'][p_idx], r'$PSD$', r'$PSD\,\,[nT^{2} Hz^{-1}]$', cfg['flags'], 1.0 / cfg['simulation']['t_break'])
                plot_flatness(axs15[1,0], taus, sim_data['flatness_b_dl'][p_idx], r'$Flatness$')
                plot_mag_compressibility(axs15[0,1], freqs, sim_data['mag_comp_dl'][p_idx], r'$Magnetic\,\,compressibility$')

                axs15[1,1].axis('off')

                plt.tight_layout()
                st.pyplot(fig15)
                st.caption(rf"Power Spectral Density (PSD), flatness, and magnetic compressibility spectrum of the downlinked magnetic field vector $\mathbf{{B}}$ time series")

                st.markdown("---")

        with tab_V_dl:
            if selected_probe == "All probes":
                colors = cm.rainbow(np.linspace(0, 1, num_probes))

                # Time series
                fig16, axs16 = plt.subplots(2, 2, figsize=(10, 8))
                fig16.suptitle('Downlinked solar wind plasma velocity (all SHIELD probes)')

                for i in range(num_probes):
                    c = colors[i]
                    lbl = f"Probe {i+1}"

                    plot_timeseries(axs16[0,0], time_h, sim_data['vx_dl'][i], r'$V_{x}$', r'$V_{x}\,\,[km s^{-1}]$', show_zero=False, color=c, label=lbl, alpha=0.8)
                    plot_timeseries(axs16[0,1], time_h, sim_data['vy_dl'][i], r'$V_{y}$', r'$V_{y}\,\,[km s^{-1}]$', show_zero=True, color=c, label=lbl, alpha=0.8)
                    plot_timeseries(axs16[1,0], time_h, sim_data['vz_dl'][i], r'$V_{z}$', r'$V_{z}\,\,[km s^{-1}]$', show_zero=True, color=c, label=lbl, alpha=0.8)
                    plot_timeseries(axs16[1,1], time_h, sim_data['v_dl'][i],  r'$|V|$',   r'$|V|\,\,[km s^{-1}]$',   show_zero=False, color=c, label=lbl, alpha=0.8)

                plt.tight_layout()
                st.pyplot(fig16)
                st.caption(rf"Downlinked solar wind velocity vector $\mathbf{{V}}$ time series")

                st.markdown("---")
            else:
                p_idx = int(selected_probe.split(" ")[1]) - 1

                # Time series
                fig16, axs16 = plt.subplots(2, 2, figsize=(10, 8))
                fig16.suptitle(f'Downlinked solar wind plasma velocity at {r_probes[p_idx]:.2f} au')

                plot_timeseries(axs16[0,0], time_h, sim_data['vx_dl'][p_idx], r'$V_{x}$', r'$V_{x}\,\,[km s^{-1}]$', cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])
                plot_timeseries(axs16[0,1], time_h, sim_data['vy_dl'][p_idx], r'$V_{y}$', r'$V_{y}\,\,[km s^{-1}]$', show_zero=True, cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])
                plot_timeseries(axs16[1,0], time_h, sim_data['vz_dl'][p_idx], r'$V_{z}$', r'$V_{z}\,\,[km s^{-1}]$', show_zero=True, cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])
                plot_timeseries(axs16[1,1], time_h, sim_data['v_dl'][p_idx], r'$|V|$', r'$|V|\,\,[km s^{-1}]$', cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])

                plt.tight_layout()
                st.pyplot(fig16)
                st.caption(rf"Downlinked solar wind velocity vector $\mathbf{{V}}$ time series")

                st.markdown("---")

                # Spectral analysis
                fig17, axs17 = plt.subplots(2, 2, figsize=(10, 8))
                fig17.suptitle(f'Power Spectral Density (PSD) & flatness of downlinked V at {r_probes[p_idx]:.2f} au')

                plot_psd(axs17[0,0], freqs, sim_data['psd_dir_v_dl'][p_idx], sim_data['y_ref_v_53_dl'][p_idx], sim_data['y_ref_v_1_dl'][p_idx], r'$PSD$', r'$PSD\,\,[km^{2} s^{-2} Hz^{-1}]$', cfg['flags'], 1.0 / cfg['simulation']['t_break'])
                plot_flatness(axs17[0,1], taus, sim_data['flatness_v_dl'][p_idx], r'$Flatness$')
                axs17[1,0].axis('off'); axs17[1,1].axis('off')

                plt.tight_layout()
                st.pyplot(fig17)
                st.caption(rf"Power Spectral Density (PSD) and flatness of the downlinked solar wind velocity vector $\mathbf{{V}}$ time series")

                st.markdown("---")

        with tab_N_dl:
            if selected_probe == "All probes":
                colors = cm.rainbow(np.linspace(0, 1, num_probes))

                # Time series
                fig18, axs18 = plt.subplots(1, 2, figsize=(10, 4))
                fig18.suptitle('Downlinked solar wind plasma density (all SHIELD probes)')

                for i in range(num_probes):
                    c = colors[i]
                    lbl = f"Probe {i+1}"

                    plot_timeseries(axs18[0], time_h, sim_data['n_density_dl'][i], r'$Density$', r'$Density\,\,[cm^{-3}]$', show_zero=False, color=c, label=lbl, alpha=0.8)

                axs18[1].axis('off')

                plt.tight_layout()
                st.pyplot(fig18)
                st.caption(rf"Downlinked solar wind plasma density $\rho$ time series")

                st.markdown("---")
            else:
                p_idx = int(selected_probe.split(" ")[1]) - 1
                
                # Time series
                fig18, axs18 = plt.subplots(1, 2, figsize=(10, 4))
                fig18.suptitle(f'Downlinked solar wind plasma density at {r_probes[p_idx]:.2f} au')

                plot_timeseries(axs18[0], time_h, sim_data['n_density_dl'][p_idx], r'$Density$', r'$Density\,\,[cm^{-3}]$', cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])

                axs18[1].axis('off')

                plt.tight_layout()
                st.pyplot(fig18)
                st.caption(rf"Downlinked solar wind plasma density $\rho$ time series")

                st.markdown("---")

                # Spectral analysis
                fig19, axs19 = plt.subplots(1, 2, figsize=(10, 4))
                fig19.suptitle(f'Power Spectral Density (PSD) & flatness of downlinked $\\rho$ at {r_probes[p_idx]:.2f} au')

                plot_psd(axs19[0], freqs, sim_data['psd_rho_dl'][p_idx], sim_data['y_ref_rho_53_dl'][p_idx], sim_data['y_ref_rho_1_dl'][p_idx], r'$PSD$', r'$PSD\,\,[cm^{-6} Hz^{-1}]$', cfg['flags'], 1.0 / cfg['simulation']['t_break'])
                plot_flatness(axs19[1], taus, sim_data['flatness_rho_dl'][p_idx], r'$Flatness$')

                plt.tight_layout()
                st.pyplot(fig19)
                st.caption(rf"Power Spectral Density (PSD) and flatness of the downlinked solar wind plasma density $\rho$ time series")

                st.markdown("---")

        with tab_T_dl:
            if selected_probe == "All probes":
                colors = cm.rainbow(np.linspace(0, 1, num_probes))

                # Time series
                fig20, axs20 = plt.subplots(1, 2, figsize=(10, 4))
                fig20.suptitle('Downlinked solar wind plasma temperature (all SHIELD probes)')

                for i in range(num_probes):
                    c = colors[i]
                    lbl = f"Probe {i+1}"

                    plot_timeseries(axs20[0], time_h, sim_data['t_temperature_dl'][i], r'$Temperature$', r'$Temperature\,\,[K]$', is_log=True, color=c, label=lbl, alpha=0.8)

                axs20[1].axis('off')

                plt.tight_layout()
                st.pyplot(fig20)
                st.caption(rf"Downlinked solar wind plasma temperature $T$ time series")

                st.markdown("---")
            else:
                p_idx = int(selected_probe.split(" ")[1]) - 1
                
                # Time series
                fig20, axs20 = plt.subplots(1, 2, figsize=(10, 4))
                fig20.suptitle(f'Downlinked solar wind plasma temperature at {r_probes[p_idx]:.2f} au')

                plot_timeseries(axs20[0], time_h, sim_data['t_temperature_dl'][p_idx], r'$Temperature$', r'$Temperature\,\,[K]$', is_log=True, cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])

                axs20[1].axis('off')

                plt.tight_layout()
                st.pyplot(fig20)
                st.caption(rf"Downlinked solar wind plasma temperature $T$ time series")

                st.markdown("---")

                # Spectral analysis
                fig21, axs21 = plt.subplots(1, 2, figsize=(10, 4))
                fig21.suptitle(f'Power Spectral Density (PSD) & flatness of downlinked T at {r_probes[p_idx]:.2f} au')

                plot_psd(axs21[0], freqs, sim_data['psd_t_dl'][p_idx], sim_data['y_ref_t_53_dl'][p_idx], sim_data['y_ref_t_1_dl'][p_idx], r'$PSD$', r'$PSD\,\,[K^{2} Hz^{-1}]$', cfg['flags'], 1.0 / cfg['simulation']['t_break'])
                plot_flatness(axs21[1], taus, sim_data['flatness_t_dl'][p_idx], r'$Flatness$')

                plt.tight_layout()
                st.pyplot(fig21)
                st.caption(rf"Power Spectral Density (PSD) and flatness of the downlinked solar wind plasma temperature $T$ time series")

                st.markdown("---")

        with tab_SEP_dl:
            if selected_probe == "All probes":
                colors = cm.rainbow(np.linspace(0, 1, num_probes))

                # Time series
                fig22, axs22 = plt.subplots(figsize=(10, 4))

                for i in range(num_probes):
                    c = colors[i]
                    lbl = f"Probe {i+1}"

                    plot_epd(axs22, time_h, sim_data['flux_he_dl'][i], sim_data['flux_le_dl'][i], 'Downlinked SEP event flux (all SHIELD probes)', cme_bounds=None, shock_idx=None, color=c, label=lbl, alpha=0.8)

                plt.tight_layout()
                st.pyplot(fig22)
                st.caption("Downlinked Solar Energetic Particle (SEP) flux time series")

                st.markdown("---")
            else:
                p_idx = int(selected_probe.split(" ")[1]) - 1

                # Time series
                fig22, axs22 = plt.subplots(figsize=(10, 4))

                plot_epd(axs22, time_h, sim_data['flux_he_dl'][p_idx], sim_data['flux_le_dl'][p_idx], f'Downlinked SEP event flux at {r_probes[p_idx]:.2f} au', cme_bounds=sim_data['cme_bounds'][p_idx], shock_idx=sim_data['epd_shock_idx'][p_idx])

                plt.tight_layout()
                st.pyplot(fig22)
                st.caption("Downlinked Solar Energetic Particle (SEP) flux time series")

                st.markdown("---")

    with tab_main_4:
        tab_cme_det, tab_cme_dir, tab_AI_TT_pred, tab_AI_DST_pred = st.tabs(["CME detection", "CME direction estimation", "AI-based prediction of CME transit time", "AI-based prediction of CME geo-effectiveness"])

        with tab_cme_det:
            if selected_probe != "All probes":
                p_idx = int(selected_probe.split(" ")[1]) - 1

                # Magnetic helicity contour
                fig_hm = plot_helicity_spectrogram(
                    time_h = time_h,
                    scale_h = scale_h,
                    hm_2d = sim_data['hm_dl'][p_idx],
                    scale_avg_hm = sim_data['scale_avg_hm_dl'][p_idx],
                    small_scale_h = 4.0,
                    large_scale_h = 64.0,
                    cme_bounds = sim_data['cme_bounds'][p_idx],
                    title = f'Magnetic helicity spectrogram at {r_probes[p_idx]:.2f} au'
                )

                st.pyplot(fig_hm)
                st.caption(f"Magnetic helicity-based detection at SHIELD of the simulated Coronal Mass Ejection (CME)")
                st.markdown("---")

        with tab_cme_dir:
            st.markdown("### 🎯 CME Direction Estimation (Timing Analysis)")
            st.markdown("**Estimation of the CME propagation angle using the scaled-averaged magnetic helicity peaks across the SHIELD constellatio**")

            valid_probes = [i for i in range(num_probes) if sim_data['metrics'][i]['dbm_tt_hours'] > 0]

            if len(valid_probes) >= 3:
                t_peaks, phi_est = cme_direction_estimate(time_h, sim_data['scale_avg_hm_dl'], r_probes, lon_probes)

                phi_true = cfg['cme']['phi_cme_deg'] % 360
                angular_error = min(abs(phi_true - phi_est), 360 - abs(phi_true - phi_est))

                col1, col2, col3 = st.columns(3)
                col1.metric("True propagation CME longitude", f"{phi_true:.1f}°")
                col2.metric("Estimated propagation CME longitude", f"{phi_est:.1f}°")
                col3.metric("Estimation error", f"{angular_error:.1f}°", delta_color="inverse")

                st.info(f"💡 The calculation was performed triangulating the magnetic helicity peaks from {len(valid_probes)} probes")
            else:
                st.warning("💡 Not enough probes (at least 3) hit by the CME to perform triangulation")

            st.markdown("---")

    # Data download
    st.markdown("### 💾 Export data")
    st.markdown(f'**Select the datasets and variables to download for Probe {p_idx+1} ({r_probes[p_idx]:.2f} au, {lon_probes[p_idx]:.2f}°):**')

    col1, col2, col3 = st.columns(3)

    with col1:
        export_sim = st.checkbox("**(1) Simulated data**", value=True, key="exp_sim")
        if export_sim:
            sim_b = st.checkbox("Magnetic field", key="sim_b")
            sim_v = st.checkbox("Solar wind velocity", key="sim_v")
            sim_n = st.checkbox("Density", key="sim_n")
            sim_t = st.checkbox("Temperature", key="sim_t")
            sim_sep = st.checkbox("Particle", key="sim_sep")

    with col2:
        export_acq = st.checkbox("**(2) Acquired data**", value=True, key="exp_acq")
        if export_acq:
            acq_b = st.checkbox("Magnetic field", key="acq_b")
            acq_v = st.checkbox("Solar wind velocity", key="acq_v")
            acq_n = st.checkbox("Density", key="acq_n")
            acq_t = st.checkbox("Temperature", key="acq_t")
            acq_sep = st.checkbox("Particle", key="acq_sep")

    with col3:
        export_dl = st.checkbox("**(3) Downlink to Earth**", value=True, key="exp_dl")
        if export_dl:
            dl_b = st.checkbox("Magnetic field", key="dl_b")
            dl_v = st.checkbox("Solar wind velocity", key="dl_v")
            dl_n = st.checkbox("Density", key="dl_n")
            dl_t = st.checkbox("Temperature", key="dl_t")
            dl_sep = st.checkbox("Particle", key="dl_sep")

    if not (export_sim or export_acq or export_dl):
        st.warning("⚠️ Select at least one dataset and variable to download")
    else:
        data_columns = [time_h]
        header_names = ["Time [h]"]

        p_idx = int(selected_probe.split(" ")[1]) - 1

        if export_sim:
            if sim_b:
                data_columns.extend([sim_data['bx'][p_idx], sim_data['by'][p_idx], sim_data['bz'][p_idx], sim_data['b'][p_idx]])
                header_names.extend(["Bx (simulated) [nT]", "By (simulated) [nT]", "Bz (simulated) [nT]", "B (simulated) [nT]"])

            if sim_v:
                data_columns.extend([sim_data['vx'][p_idx], sim_data['vy'][p_idx], sim_data['vz'][p_idx], sim_data['v'][p_idx]])
                header_names.extend(["Vx (simulated) [km/s]", "Vy (simulated) [km/s]", "Vz (simulated) [km/s]", "V (simulated) [km/s]"])

            if sim_n:
                data_columns.extend([sim_data['n_density'][p_idx]])
                header_names.extend(["n (simulated) [1/cm3]"])

            if sim_t:
                data_columns.extend([sim_data['t_temperature'][p_idx]])
                header_names.extend(["T (simulated) [K]"])

            if sim_sep:
                data_columns.extend([sim_data['flux_he'][p_idx], sim_data['flux_le'][p_idx]])
                header_names.extend(["Flux HE channel (simulated) [counts/cm2/s/sr]", "Flux LE channel (simulated) [counts/cm2/s/sr]"])

        if export_acq:
            if acq_b:
                data_columns.extend([sim_data['bx_acq'][p_idx], sim_data['by_acq'][p_idx], sim_data['bz_acq'][p_idx], sim_data['b_acq'][p_idx]])
                header_names.extend(["Bx (acquired) [nT]", "By (acquired) [nT]", "Bz (acquired) [nT]", "B (acquired) [nT]"])

            if acq_v:
                data_columns.extend([sim_data['vx_acq'][p_idx], sim_data['vy_acq'][p_idx], sim_data['vz_acq'][p_idx], sim_data['v_acq'][p_idx]])
                header_names.extend(["Vx (acquired) [km/s]", "Vy (acquired) [km/s]", "Vz (acquired) [km/s]", "V (acquired) [km/s]"])

            if acq_n:
                data_columns.extend([sim_data['n_density_acq'][p_idx]])
                header_names.extend(["n (acquired) [1/cm3]"])

            if acq_t:
                data_columns.extend([sim_data['t_temperature_acq'][p_idx]])
                header_names.extend(["T (acquired) [K]"])

            if acq_sep:
                data_columns.extend([sim_data['flux_he_acq'][p_idx], sim_data['flux_le_acq'][p_idx]])
                header_names.extend(["Flux HE channel (acquired) [counts/cm2/s/sr]", "Flux LE channel (acquired) [counts/cm2/s/sr]"])

        if export_dl:
            if dl_b:
                data_columns.extend([sim_data['bx_dl'][p_idx], sim_data['by_dl'][p_idx], sim_data['bz_dl'][p_idx], sim_data['b_dl'][p_idx]])
                header_names.extend(["Bx (downlinked) [nT]", "By (downlinked) [nT]", "Bz (downlinked) [nT]", "B (downlinked) [nT]"])

            if dl_v:
                data_columns.extend([sim_data['vx_dl'][p_idx], sim_data['vy_dl'][p_idx], sim_data['vz_dl'][p_idx], sim_data['v_dl'][p_idx]])
                header_names.extend(["Vx (downlinked) [km/s]", "Vy (downlinked) [km/s]", "Vz (downlinked) [km/s]", "V (downlinked) [km/s]"])

            if dl_n:
                data_columns.extend([sim_data['n_density_dl'][p_idx]])
                header_names.extend(["n (downlinked) [1/cm3]"])

            if dl_t:
                data_columns.extend([sim_data['t_temperature_dl'][p_idx]])
                header_names.extend(["T (downlinked) [K]"])

            if dl_sep:
                data_columns.extend([sim_data['flux_he_dl'][p_idx], sim_data['flux_le_dl'][p_idx]])
                header_names.extend(["Flux HE channel (downlinked) [counts/cm2/s/sr]", "Flux LE channel (downlinked) [counts/cm2/s/sr]"])

        if len(data_columns) == 1:
            st.warning("⚠️ Check at least one variable")
        else:
            out_data = np.column_stack(data_columns)

            columns_legend = "\n".join([f" {i+1}: {name}" for i, name in enumerate(header_names)])
            
            full_header = (
                f"SHIELD Mission - Time series export\n"
                f"Probe: {p_idx + 1} | Heliocentric distance: {r_probes[p_idx]:.2f} au | Heliographic longitute: {lon_probes[i]:.2f}°\n"
                f"Random seed: {used_seed}\n"
                f"{'-' * 50}\n"
                f"Columns:\n"
                f"{columns_legend}"
            )

            buffer = io.StringIO()
            np.savetxt(buffer, out_data, fmt="%.6f", header=full_header, comments="# ")

            st.download_button(
                label=f"💾 Download txt file ({out_data.shape[1]} columns)",
                data=buffer.getvalue(),
                file_name=f"shield_data_P{p_idx + 1}_{r_probes[p_idx]:.2f}au.txt",
                mime="text/plain"
            )
