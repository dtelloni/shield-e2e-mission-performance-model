import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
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

def generate_sep_profile(t_array, dt, cme_launch_idx, shock_idx, delay_hours, f_bg, f_prompt, f_esp, decay_hours):
    """Physical flux profile of a Solar Energetic Particle (SEP) event for a given energy channel"""
    time_h = t_array * dt / 3600.0
    flux = np.ones_like(t_array) * f_bg

    if cme_launch_idx > 0:
        t_launch_h = cme_launch_idx * dt / 3600.0
        t_arrival_h = t_launch_h + delay_hours

        # 1. Prompt Peak (flare acceleration)
        # Fast rise and exponential decay
        for i, t in enumerate(time_h):
            if t >= t_arrival_h:
                flux[i] += f_prompt * np.exp(-(t - t_arrival_h) / decay_hours)

        # 2. SEP peak (local shock acceleration)
        if shock_idx > 0:
            t_shock_h = shock_idx * dt / 3600.0
			# Typical width of the SEP peak
            esp_width_h = 2.0
            flux += f_esp * np.exp(-np.abs(time_h - t_shock_h) / esp_width_h)

    return flux

def apply_epd_hardware(ideal_flux, dt, geometric_factor, dead_time_sec, seed):
    """Hardware limits of the particle detector (Poisson noise and dead time)"""
    rng = np.random.RandomState(seed)

    # 1. Ideal flux -> Expected counts
    expected_counts = ideal_flux * geometric_factor * dt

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

# =======================
# == 3. USER INTERFACE ==
# =======================

# Orbital data Loading
@st.cache_data
def load_orbit_data():
    try:
        return np.loadtxt("constellation_orbits.txt", skiprows=1)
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

st.sidebar.title("🪐 Constellation dynamics")
sim_day = st.sidebar.slider("Mission day (orbit position)", 0, int(len(orbit_data)-1), 0, help=f"Selects the exact orbital geometry of the {num_probes}-probe constellation for this run")
r_probes = [orbit_data[sim_day, 1 + 2*i] for i in range(num_probes)]
lon_probes = [orbit_data[sim_day, 2 + 2*i] for i in range(num_probes)]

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

# Expander: spacecraft orbital parameters
with st.sidebar.expander("🛰 SHIELD orbital parameters", expanded=False):
    r_au = st.number_input("Probe distance from Sun [au]", value=0.84, step=0.01, help="Heliocentric distance of the probe from the Sun in Astronomical Units")
    phi_probe_deg = st.number_input("Probe longitude [deg]", value=0.0, help="Heliographic longitude of the probe in the ecliptic plane")
    lambda_probe_deg = st.number_input("Probe latitude [deg]", value=0.0, help="Heliographic latitude of the probe with respect to the Sun-Earth axis")

# Expander: background solar wind
with st.sidebar.expander("💨 Background solar wind", expanded=False):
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
with st.sidebar.expander("⚡ Corotating Interaction Region (CIR)", expanded=False):
    shock_width_pts = st.number_input("Stream transition width [# points]", value=360.0, help="Extent in points of the velocity transition from slow to fast wind")
    compression_ratio_shock = st.number_input("CIR shock compression ratio", value=2.5, help="Amplification factor for density and magnetic field across the CIR shock wave")

# Expander: CME dynamics
with st.sidebar.expander("💥 Coronal Mass Ejection (CME)", expanded=False):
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
    lambda_cme_deg = st.number_input("CME longitude (w/r the ecliptic plane) [deg]", value=5.0, help="Longitudinal propagation direction of the CME with respect to the ecliptic plane")
    phi_cme_deg = st.number_input("CME latitude (w/r the Sun-Earth direction) [deg]", value=3.0, help="Latitudinal propagation direction of the CME with respect to the Sun-Earth axis")
    half_width_cme_deg = st.number_input("CME width [deg]", value=30.0, help="Angular half-width of the CME (used to calculate the impact parameter with the spacecraft)")

# Expander: HCS dynamics
with st.sidebar.expander("〰️ Heliospheric Current Sheet (HCS)", expanded=False):
    hcs_width_pts = st.number_input("HCS transition width [# points]", value=30.0, help="Number of points over which the magnetic field rotation and polarity inversion occur")
    hps_density_peak = st.number_input("Heliospheric Plasma Sheet (HPS) density peak [cm⁻³]", value=15.0, help="Maximum plasma density peak that typically characteristic of HPS")
    hps_temp_dip = st.slider("HPS temperature dip (fraction)", 0.1, 0.9, 0.5, help="Temperature reduction at the center of the HPS corresponding to the density increase (for pressure balance)")

# Expander: SEP profile
with st.sidebar.expander("☄️ Solar Energetic Particle (SEP)", expanded=False):
    st.markdown("**Particle propagation**")
    epd_turb = st.slider("SEP turbulence variance", 0.0, 2.0, 0.4, step=0.1, help="Level of log-normal turbulent modulation (pitch-angle scattering) applied to the physical flux")

    st.markdown("**High Energy (HE) channel (e.g., >50 MeV)**")
    epd_he_beta = st.number_input("HE particle speed [fraction of c]", value=0.30, step=0.05, help="High-energy particle speed as a fraction of the speed of light")
    epd_he_bg = st.number_input("HE background flux", value=0.1, help="Baseline flux for high-energy particles")
    epd_he_peak = st.number_input("HE prompt peak flux", value=1e3, format="%.1e", help="Maximum intensity of the highly energetic prompt peak")

    st.markdown("**Low Energy (LE) channel (e.g., >10 MeV)**")
    epd_le_beta = st.number_input("LE particle speed [fraction of c]", value=0.05, step=0.01, help="Low-energy particle speed as a fraction of the speed of light")
    epd_le_bg = st.number_input("LE background flux", value=1.0, help="Baseline flux for low-energy particles")
    epd_le_peak = st.number_input("LE prompt peak flux", value=1e4, format="%.1e", help="Maximum intensity of the low-energy prompt peak")
    epd_le_esp = st.number_input("LE SEP peak flux (at shock)", value=5e3, format="%.1e", help="Local flux peak accelerated by the CME-driven shock wave")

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
    'flags': {'include_shock': include_shock, 'wind_type': wind_type, 'flux_rope': flux_rope, 'include_hcs': include_hcs},
	'simulation': {'n_points': n_points, 'dt': dt, 'p_param': p_param, 't_break': t_break, 'use_fixed_seed': use_fixed_seed, 'fixed_seed_value': fixed_seed_value},
    'probe': {'r_au': r_au, 'phi_probe_deg': phi_probe_deg, 'lambda_probe_deg': lambda_probe_deg},
    'background': {
        'v_fast_target': v_fast_target, 'v_slow_target': v_slow_target, 'n_fast_target': n_fast_target, 'n_slow_target': n_slow_target, 't_fast_target': t_fast_target, 't_slow_target': t_slow_target,
        'b0_mag': b0_mag, 'var_b_tot': var_b_tot, 'var_v_tot': var_v_tot, 'var_n_tot': var_n_tot, 'var_t_tot': var_t_tot,
        'r_fast': r_fast, 'r_slow': r_slow, 'mag_comp_fast': mag_comp_fast, 'mag_comp_slow': mag_comp_slow, 'omega_sun': 2.7e-6
    },
    'cir_shock': {'shock_width_pts': shock_width_pts, 'compression_ratio_shock': compression_ratio_shock},
    'cme': {
        'fr_amp_max': fr_amp_max, 'fr_dur_max_h': fr_dur_max_h, 'fr_expansion_speed': fr_expansion_speed, 'fr_density_dip': fr_density_dip, 'fr_temp_dip': fr_temp_dip,
        'cme_v_jump_scale': cme_v_jump_scale,
        'cme_sheath_v_perp_scale': cme_sheath_v_perp_scale, 'cme_sheath_v_par_scale': cme_sheath_v_par_scale,
        'cme_sheath_n_scale': cme_sheath_n_scale,
        'cme_sheath_t_scale': cme_sheath_t_scale, 'cme_sheath_t_fluct_scale': cme_sheath_t_fluct_scale,
        'lambda_cme_deg': lambda_cme_deg, 'phi_cme_deg': phi_cme_deg,
        'half_width_cme_deg': half_width_cme_deg, 'theta_fr_deg': theta_fr_deg, 'phi_fr_deg': phi_fr_deg, 'asymmetry_factor': asymmetry_factor,
        'gap_shock_cme_hours': gap_shock_cme_hours, 'shock_cme_width_pts': shock_cme_width_pts,
        'cme_shock_efficiency': cme_shock_efficiency
    },
    'hcs': {'hcs_width_pts': hcs_width_pts, 'hps_density_peak': hps_density_peak, 'hps_temp_dip': hps_temp_dip},
    'epd': {
        'he_beta': epd_he_beta, 'he_bg': epd_he_bg, 'he_peak': epd_he_peak,
        'le_beta': epd_le_beta, 'le_bg': epd_le_bg, 'le_peak': epd_le_peak, 'le_esp': epd_le_esp, 'turb_variance': epd_turb
    },
    'instruments': {
        'mag_adc': mag_adc, 'mag_noise': mag_noise, 'mag_cutoff': mag_cutoff, 'mag_fsr': mag_fsr,
        'swa_adc': swa_adc, 'swa_cutoff': swa_cutoff,
        'swa_noise_v': swa_noise_v, 'swa_noise_n': swa_noise_n, 'swa_noise_t': swa_noise_t,
        'swa_fsr_v': swa_fsr_v, 'swa_fsr_n': swa_fsr_n, 'swa_fsr_t': swa_fsr_t,
		'epd_gf': epd_gf, 'epd_deadtime': epd_deadtime
    },
    'telemetry': {'nan_percentage': nan_percentage, 'num_holes': num_holes, 'hole_width_pts': hole_width_pts}
}

# =============================
# == 3. COMPUTATIONAL ENGINE ==
# =============================

def esegui_simulazione(cfg):
    sim = cfg['simulation']
    bg = cfg['background']
    flg = cfg['flags']
    prb = cfg['probe']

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

    cme_bounds_h = None
    hcs_time_h = None
    sheath_bounds_h = None
    cme_launch_idx = -1  # <--- AGGIUNGI QUESTA
    epd_shock_idx = -1   # <--- AGGIUNGI QUESTA

    if sim['use_fixed_seed'] == 'y':
        master_seed = int(sim['fixed_seed_value'])
    else:
        master_seed = int(time.time())

    # Large-scale Dynamics and Slow/Fast Wind Splicing
    v_fast = np.zeros(n_points)
    shock_idx = -1

    if flg['include_shock'].lower() == 'y':
        rng_shock = np.random.RandomState(master_seed + 1)
        margin_shock = int(n_points * 0.1)
        shock_idx = margin_shock + int(rng_shock.rand() * (n_points - 2 * margin_shock))

        v_fast = 0.5 * (1.0 + np.tanh((t_array - shock_idx) / cfg['cir_shock']['shock_width_pts']))
    else:
        v_fast[:] = 1.0 if flg['wind_type'].lower() == 'fast' else 0.0

    v_slow = 1.0 - v_fast

    v_sw_profile = bg['v_slow_target'] * v_slow + bg['v_fast_target'] * v_fast
    r_profile = bg['r_slow'] * v_slow + bg['r_fast'] * v_fast
    mag_comp_profile = bg['mag_comp_slow'] * v_slow + bg['mag_comp_fast'] * v_fast
    n_profile = bg['n_slow_target'] * v_slow + bg['n_fast_target'] * v_fast
    t_profile = bg['t_slow_target'] * v_slow + bg['t_fast_target'] * v_fast

    # Fast Solar Wind Turbulence
    var_b_par_f = bg['mag_comp_fast'] * bg['var_b_tot']
    var_b_perp_f = (1.0 - bg['mag_comp_fast']) * bg['var_b_tot'] / 2.0
    db_par_f = shape_component(n_points, dt, f_break, p_param, var_b_par_f, master_seed + 3, pos_freqs, 1)
    db_perp1_f = shape_component(n_points, dt, f_break, p_param, var_b_perp_f, master_seed + 4, pos_freqs, 1)
    db_perp2_f = shape_component(n_points, dt, f_break, p_param, var_b_perp_f, master_seed + 5, pos_freqs, 1)
    dn_par_f = shape_component(n_points, dt, f_break, p_param, var_b_par_f, master_seed + 6, pos_freqs, 1)
    dn_perp1_f = shape_component(n_points, dt, f_break, p_param, var_b_perp_f, master_seed + 7, pos_freqs, 1)
    dn_perp2_f = shape_component(n_points, dt, f_break, p_param, var_b_perp_f, master_seed + 8, pos_freqs, 1)

    # Slow Solar Wind Turbulence
    var_b_par_s = bg['mag_comp_slow'] * bg['var_b_tot']
    var_b_perp_s = (1.0 - bg['mag_comp_slow']) * bg['var_b_tot'] / 2.0
    db_par_s = shape_component(n_points, dt, f_break, p_param, var_b_par_s, master_seed + 9, pos_freqs, 0)
    db_perp1_s = shape_component(n_points, dt, f_break, p_param, var_b_perp_s, master_seed + 10, pos_freqs, 0)
    db_perp2_s = shape_component(n_points, dt, f_break, p_param, var_b_perp_s, master_seed + 11, pos_freqs, 0)
    dn_par_s = shape_component(n_points, dt, f_break, p_param, var_b_par_s, master_seed + 12, pos_freqs, 0)
    dn_perp1_s = shape_component(n_points, dt, f_break, p_param, var_b_perp_s, master_seed + 13, pos_freqs, 0)
    dn_perp2_s = shape_component(n_points, dt, f_break, p_param, var_b_perp_s, master_seed + 14, pos_freqs, 0)

    db_par = db_par_f * np.sqrt(v_fast) + db_par_s * np.sqrt(v_slow)
    db_perp1 = db_perp1_f * np.sqrt(v_fast) + db_perp1_s * np.sqrt(v_slow)
    db_perp2 = db_perp2_f * np.sqrt(v_fast) + db_perp2_s * np.sqrt(v_slow)

    dn_par = dn_par_f * np.sqrt(v_fast) + dn_par_s * np.sqrt(v_slow)
    dn_perp1 = dn_perp1_f * np.sqrt(v_fast) + dn_perp1_s * np.sqrt(v_slow)
    dn_perp2 = dn_perp2_f * np.sqrt(v_fast) + dn_perp2_s * np.sqrt(v_slow)

    d_rho_f = shape_component(n_points, dt, f_break, p_param, bg['var_n_tot'], master_seed + 15, pos_freqs, 1)
    d_rho_s = shape_component(n_points, dt, f_break, p_param, bg['var_n_tot'], master_seed + 16, pos_freqs, 0)
    d_rho_fluct = d_rho_f * np.sqrt(v_fast) + d_rho_s * np.sqrt(v_slow)

    d_t_f = shape_component(n_points, dt, f_break, p_param, bg['var_t_tot'], master_seed + 17, pos_freqs, 1)
    d_t_s = shape_component(n_points, dt, f_break, p_param, bg['var_t_tot'], master_seed + 18, pos_freqs, 0)
    d_t_fluct = d_t_f * np.sqrt(v_fast) + d_t_s * np.sqrt(v_slow)

    scale_v = np.sqrt(bg['var_v_tot'] / bg['var_b_tot'])
    dv_par = scale_v * (r_profile * db_par + np.sqrt(1.0 - r_profile**2) * dn_par)
    dv_perp1 = scale_v * (r_profile * db_perp1 + np.sqrt(1.0 - r_profile**2) * dn_perp1)
    dv_perp2 = scale_v * (r_profile * db_perp2 + np.sqrt(1.0 - r_profile**2) * dn_perp2)

    r_km = prb['r_au'] * 1.496e8
    psi = np.arctan((bg['omega_sun'] * r_km) / v_sw_profile)

    b0_x = bg['b0_mag'] * np.cos(psi)
    b0_y = bg['b0_mag'] * np.sin(psi)
    b0_z = np.zeros(n_points)

    u_par_x, u_par_y = np.cos(psi), np.sin(psi)
    u_p1_x, u_p1_y = -np.sin(psi), np.cos(psi)

    bx_tmp = b0_x + db_perp1 * u_p1_x
    by_tmp = b0_y + db_perp1 * u_p1_y
    bz_tmp = b0_z + db_perp2 * 1.0

    b_tmp_mag = np.sqrt(bx_tmp**2 + by_tmp**2 + bz_tmp**2)
    b_target = bg['b0_mag'] + db_par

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

    if flg['flux_rope'].lower() == 'y':
        cme_mask = np.zeros(n_points, dtype=bool)
        cme_cfg = cfg['cme']
        fr_center_h = (n_points * dt / 3600.0) / 2.0
        r_cme = cme_cfg['fr_dur_max_h'] / 2.0

        lambda_probe = np.radians(prb['lambda_probe_deg'])
        phi_probe = np.radians(prb['phi_probe_deg'])
        lambda_cme = np.radians(cme_cfg['lambda_cme_deg'])
        phi_cme = np.radians(cme_cfg['phi_cme_deg'])

        cos_delta = np.sin(phi_probe)*np.sin(phi_cme) + np.cos(phi_probe)*np.cos(phi_cme)*np.cos(lambda_probe - lambda_cme)
        delta_angle = np.arccos(cos_delta)
        half_width_cme = np.radians(cme_cfg['half_width_cme_deg'])
        impact_dist = (delta_angle / half_width_cme) * r_cme

        if impact_dist < r_cme:
            rope_half = np.sqrt(r_cme**2 - impact_dist**2)
            fr_dur_h = rope_half * 2.0
            fr_amp = cme_cfg['fr_amp_max'] * (1.0 - (impact_dist/r_cme)**2)
        else:
            fr_dur_h = 0.0
            fr_amp = 0.0

        theta_fr = np.radians(cme_cfg['theta_fr_deg'])
        phi_fr = np.radians(cme_cfg['phi_fr_deg'])

        t_center_sec = fr_center_h * 3600.0
        tau_fr = (t_array*dt - t_center_sec) / (fr_dur_h * 3600.0 / 2.0 + 1e-10)

        idx_fr = np.where(np.abs(tau_fr) <= 1.0)[0]
        b_fr_x, b_fr_y, b_fr_z = np.zeros(n_points), np.zeros(n_points), np.zeros(n_points)

        if len(idx_fr) > 0:
            cme_mask[idx_fr] = True
            cme_bounds_h = (time_hours[idx_fr[0]], time_hours[idx_fr[-1]])
            decay_profile = np.exp(-cme_cfg['asymmetry_factor'] * (tau_fr[idx_fr] + 1.0) / 2.0)
            alpha_r = 2.4048 * np.abs(tau_fr[idx_fr])
            b_axial = fr_amp * sp.j0(alpha_r) * decay_profile
            b_poloidal = fr_amp * sp.j1(alpha_r) * np.sign(tau_fr[idx_fr]) * decay_profile

            n_x, n_y, n_z = np.cos(theta_fr), np.sin(theta_fr), 0.0
            p1_x, p1_y, p1_z = -np.sin(theta_fr), np.cos(theta_fr), 0.0
            p2_x, p2_y, p2_z = 0.0, 0.0, 1.0

            pol_p1 = b_poloidal * np.cos(phi_fr)
            pol_p2 = b_poloidal * np.sin(phi_fr)

            b_fr_x[idx_fr] = b_axial*n_x + pol_p1*p1_x + pol_p2*p2_x
            b_fr_y[idx_fr] = b_axial*n_y + pol_p1*p1_y + pol_p2*p2_y
            b_fr_z[idx_fr] = b_axial*n_z + pol_p1*p1_z + pol_p2*p2_z

            vx[idx_fr] -= cme_cfg['fr_expansion_speed'] * tau_fr[idx_fr]

            if impact_dist > 0.0:
                impact_azimuth = np.arctan2(phi_probe - phi_cme, lambda_probe - lambda_cme)
                v_transverse = cme_cfg['fr_expansion_speed'] * (impact_dist / r_cme)
                vy[idx_fr] += v_transverse * np.cos(impact_azimuth)
                vz[idx_fr] += v_transverse * np.sin(impact_azimuth)

            n_profile[idx_fr] *= cme_cfg['fr_density_dip']
            t_profile[idx_fr] *= cme_cfg['fr_temp_dip']

        bx += b_fr_x
        by += b_fr_y
        bz += b_fr_z

        cme_start_sec = t_center_sec - (fr_dur_h * 3600.0 / 2.0)
        shock_cme_time_sec = cme_start_sec - (cme_cfg['gap_shock_cme_hours'] * 3600.0)
        shock_cme_idx = int(shock_cme_time_sec / dt)
        
        epd_shock_idx = shock_cme_idx
        cme_launch_idx = max(0, epd_shock_idx - int(40.0 * 3600.0 / dt))

        cme_strength = cme_cfg['fr_amp_max'] / bg['b0_mag']
        cr_shock_cme = np.clip(1.2 + (cme_strength * cme_cfg['cme_shock_efficiency']), a_min=None, a_max=3.5)

        shock_cme_profile = 1.0 + (cr_shock_cme - 1.0) * (0.5 * (1.0 + np.tanh((t_array - shock_cme_idx) / cme_cfg['shock_cme_width_pts'])))
        by *= shock_cme_profile
        bz *= shock_cme_profile

        v_jump = (cr_shock_cme - 1.0) * cme_cfg['cme_v_jump_scale']
        vx += v_jump * (0.5 * (1.0 + np.tanh((t_array - shock_cme_idx) / cme_cfg['shock_cme_width_pts'])))

        cme_start_idx = int(cme_start_sec / dt)

        if shock_cme_idx > 0 and cme_start_idx > shock_cme_idx:
            sheath_len = cme_start_idx - shock_cme_idx
            sheath_idx = shock_cme_idx + np.arange(sheath_len)

            if len(sheath_idx) > 0:
                sheath_bounds_h = (time_hours[sheath_idx[0]], time_hours[sheath_idx[-1]])

            sheath_turbulence = 1.0 + (cr_shock_cme - 1.0) * 0.4
            noise_amp = (cr_shock_cme - 1.0) * 0.3

            bx[sheath_idx] *= (1.0 + np.random.RandomState(master_seed + 19).randn(sheath_len) * (noise_amp / 2.0))
            by[sheath_idx] *= sheath_turbulence * (1.0 + np.random.RandomState(master_seed + 20).randn(sheath_len) * noise_amp)
            bz[sheath_idx] *= sheath_turbulence * (1.0 + np.random.RandomState(master_seed + 21).randn(sheath_len) * noise_amp)

            vx[sheath_idx] += np.random.RandomState(master_seed + 22).randn(sheath_len) * noise_amp * cme_cfg['cme_sheath_v_par_scale']
            vy[sheath_idx] += np.random.RandomState(master_seed + 23).randn(sheath_len) * noise_amp * cme_cfg['cme_sheath_v_perp_scale']
            vz[sheath_idx] += np.random.RandomState(master_seed + 24).randn(sheath_len) * noise_amp * cme_cfg['cme_sheath_v_perp_scale']

            n_profile[sheath_idx] *= shock_cme_profile[sheath_idx]
            d_rho_fluct[sheath_idx] += np.random.RandomState(master_seed + 25).randn(sheath_len) * noise_amp * cme_cfg['cme_sheath_n_scale']

            t_profile[sheath_idx] *= shock_cme_profile[sheath_idx] * cme_cfg['cme_sheath_t_scale']
            d_t_fluct[sheath_idx] += np.random.RandomState(master_seed + 26).randn(sheath_len) * noise_amp * float(cme_cfg['cme_sheath_t_fluct_scale'])

    if flg['include_hcs'].lower() == 'y':
        hcs_cfg = cfg['hcs']
        rng_hcs = np.random.RandomState(master_seed + 2)
        margin_hcs = int(n_points * 0.1)
        hcs_idx = margin_hcs + int(rng_hcs.rand() * (n_points - 2 * margin_hcs))
        hcs_time_h = time_hours[hcs_idx]

        hcs_profile = -1.0 * np.tanh((t_array - hcs_idx) / hcs_cfg['hcs_width_pts'])
        bx *= hcs_profile
        by *= hcs_profile

        hps_exp = np.exp(-((t_array - hcs_idx) / (hcs_cfg['hcs_width_pts'] * 1.5))**2)
        n_profile += hcs_cfg['hps_density_peak'] * hps_exp
        t_profile -= (t_profile * (1.0 - hcs_cfg['hps_temp_dip'])) * hps_exp

    n_density = np.clip(n_profile + d_rho_fluct, a_min=0.1, a_max=None)
    t_temperature = np.clip(t_profile + d_t_fluct, a_min=1000.0, a_max=None)
    b = np.sqrt(bx**2 + by**2 + bz**2)
    v = np.sqrt(vx**2 + vy**2 + vz**2)

    # Sensor acquisition (transfer functions)
    inst = cfg['instruments']

    # Magnetometer sensor
    bx_acq = apply_sensor_transfer_function(bx, dt, inst['mag_cutoff'], inst['mag_noise'], inst['mag_adc'], inst['mag_fsr'], master_seed + 29)
    by_acq = apply_sensor_transfer_function(by, dt, inst['mag_cutoff'], inst['mag_noise'], inst['mag_adc'], inst['mag_fsr'], master_seed + 30)
    bz_acq = apply_sensor_transfer_function(bz, dt, inst['mag_cutoff'], inst['mag_noise'], inst['mag_adc'], inst['mag_fsr'], master_seed + 31)
    b_acq = np.sqrt(bx_acq**2 + by_acq**2 + bz_acq**2)

    # Solar wind plasma sensor
    vx_acq = apply_sensor_transfer_function(vx, dt, inst['swa_cutoff'], inst['swa_noise_v'], inst['swa_adc'], inst['swa_fsr_v'], master_seed + 32)
    vy_acq = apply_sensor_transfer_function(vy, dt, inst['swa_cutoff'], inst['swa_noise_v'], inst['swa_adc'], inst['swa_fsr_v'], master_seed + 33)
    vz_acq = apply_sensor_transfer_function(vz, dt, inst['swa_cutoff'], inst['swa_noise_v'], inst['swa_adc'], inst['swa_fsr_v'], master_seed + 34)
    v_acq = np.sqrt(vx_acq**2 + vy_acq**2 + vz_acq**2)

    n_acq = apply_sensor_transfer_function(n_density, dt, inst['swa_cutoff'], inst['swa_noise_n'], inst['swa_adc'], inst['swa_fsr_n'], master_seed + 35)
    n_acq = np.clip(n_acq, a_min=0.1, a_max=None)

    t_acq = apply_sensor_transfer_function(t_temperature, dt, inst['swa_cutoff'], inst['swa_noise_t'], inst['swa_adc'], inst['swa_fsr_t'], master_seed + 36)
    t_acq = np.clip(t_acq, a_min=1000.0, a_max=None)

	# ===================================================
    # == EPD ACQUISITION & PHYSICS                     ==
    # ===================================================
    epd_cfg = cfg['epd']
    
    # Calcolo cinematico del tempo di volo
    c_km_s = 299792.458  # Velocità della luce in km/s
    au_to_km = 1.495978707e8
    dist_km = prb['r_au'] * au_to_km
    
    # t = d / v (convertito in ore)
    he_delay_hours = (dist_km / (epd_cfg['he_beta'] * c_km_s)) / 3600.0
    le_delay_hours = (dist_km / (epd_cfg['le_beta'] * c_km_s)) / 3600.0
    
    # 1. Fisica Ideale (Madre Natura)
    flux_he_ideal = generate_sep_profile(t_array, dt, cme_launch_idx, epd_shock_idx, he_delay_hours, epd_cfg['he_bg'], epd_cfg['he_peak'], 0.0, 10.0)
    flux_le_ideal = generate_sep_profile(t_array, dt, cme_launch_idx, epd_shock_idx, le_delay_hours, epd_cfg['le_bg'], epd_cfg['le_peak'], epd_cfg['le_esp'], 15.0)

    # --- Modulazione Turbolenta del Flusso ---
    sep_turb_he = shape_component(n_points, dt, f_break, p_param, epd_cfg['turb_variance'], master_seed + 40, pos_freqs, 1)
    sep_turb_le = shape_component(n_points, dt, f_break, p_param, epd_cfg['turb_variance'], master_seed + 41, pos_freqs, 1)
    
    flux_he_ideal *= np.exp(sep_turb_he)
    flux_le_ideal *= np.exp(sep_turb_le)
    # -----------------------------------------

    # 2. Degrado Strumento (Poisson + Dead Time)
    flux_he_acq = apply_epd_hardware(flux_he_ideal, dt, inst['epd_gf'], inst['epd_deadtime'], master_seed + 38)
    flux_le_acq = apply_epd_hardware(flux_le_ideal, dt, inst['epd_gf'], inst['epd_deadtime'], master_seed + 39)

    # Telemetry gaps & downling simulation
    gap_mask = np.zeros(n_points, dtype=bool)
    rng_gaps = np.random.RandomState(master_seed + 27)

    # 1. Random NaNs
    num_nans = int((cfg['telemetry']['nan_percentage'] / 100.0) * n_points)
    nan_indices = rng_gaps.choice(n_points, num_nans, replace=False)
    gap_mask[nan_indices] = True

    # 2. Continuous gaps
    for _ in range(cfg['telemetry']['num_holes']):
        hole_start = rng_gaps.randint(0, max(1, n_points - cfg['telemetry']['hole_width_pts']))
        gap_mask[hole_start : hole_start + cfg['telemetry']['hole_width_pts']] = True

    # Creating "Downlink" time series by inserting NaN values
    bx_dl = np.where(gap_mask, np.nan, bx_acq)
    by_dl = np.where(gap_mask, np.nan, by_acq)
    bz_dl = np.where(gap_mask, np.nan, bz_acq)
    b_dl = np.where(gap_mask, np.nan, b_acq)
    vx_dl = np.where(gap_mask, np.nan, vx_acq)
    vy_dl = np.where(gap_mask, np.nan, vy_acq)
    vz_dl = np.where(gap_mask, np.nan, vz_acq)
    v_dl = np.where(gap_mask, np.nan, v_acq)
    n_dl = np.where(gap_mask, np.nan, n_acq)
    t_dl = np.where(gap_mask, np.nan, t_acq)

    flux_he_dl = np.where(gap_mask, np.nan, flux_he_acq)  # <--- AGGIUNGI QUESTA
    flux_le_dl = np.where(gap_mask, np.nan, flux_le_acq)  # <--- AGGIUNGI QUESTA

    # Linear interpolation for recovering time gaps and NaNs
    def interpolate_gaps(arr, mask):
        valid_idx = np.where(~mask)[0]
        if len(valid_idx) == 0: return arr
        interp_arr = np.copy(arr)
        missing_idx = np.where(mask)[0]
        interp_arr[mask] = np.interp(missing_idx, valid_idx, arr[valid_idx])
        return interp_arr

    bx_interp = interpolate_gaps(bx_dl, gap_mask)
    by_interp = interpolate_gaps(by_dl, gap_mask)
    bz_interp = interpolate_gaps(bz_dl, gap_mask)
    b_interp = interpolate_gaps(b_dl, gap_mask)
    vx_interp = interpolate_gaps(vx_dl, gap_mask)
    vy_interp = interpolate_gaps(vy_dl, gap_mask)
    vz_interp = interpolate_gaps(vz_dl, gap_mask)
    v_interp = interpolate_gaps(v_dl, gap_mask)
    n_interp = interpolate_gaps(n_dl, gap_mask)
    t_interp = interpolate_gaps(t_dl, gap_mask)

    norm_fft = lambda x: np.fft.fft(x - np.mean(x)) / n_points

    fft_b_mag = norm_fft(b)
    fft_bx = norm_fft(bx)
    fft_by = norm_fft(by)
    fft_bz = norm_fft(bz)
    fft_vx = norm_fft(vx)
    fft_vy = norm_fft(vy)
    fft_vz = norm_fft(vz)
    fft_rho = norm_fft(n_density)
    fft_t = norm_fft(t_temperature)

    psd_com_b = (np.abs(fft_b_mag[1:n_half])**2) * 2.0 * dt * n_points
    psd_dir_b = (np.abs(fft_bx[1:n_half])**2 + np.abs(fft_by[1:n_half])**2 + np.abs(fft_bz[1:n_half])**2) * 2.0 * dt * n_points
    psd_dir_v = (np.abs(fft_vx[1:n_half])**2 + np.abs(fft_vy[1:n_half])**2 + np.abs(fft_vz[1:n_half])**2) * 2.0 * dt * n_points
    psd_rho = (np.abs(fft_rho[1:n_half])**2) * 2.0 * dt * n_points
    psd_t = (np.abs(fft_t[1:n_half])**2) * 2.0 * dt * n_points

    magnetic_compressibility = psd_com_b / psd_dir_b
    plot_freqs = pos_freqs[1:n_half]

    idx_break = np.where(plot_freqs >= f_break)[0][0] if len(np.where(plot_freqs >= f_break)[0]) > 0 else 10
    window_end = min(idx_break + 10, n_half - 3)

    y_ref_53 = plot_freqs**(-5.0/3.0)
    y_ref_1 = plot_freqs**(-1.0)

    scale_b = np.mean(psd_dir_b[idx_break:window_end]) / np.mean(y_ref_53[idx_break:window_end])
    y_ref_b_53 = y_ref_53 * scale_b
    y_ref_b_1 = y_ref_1 * scale_b * (f_break**(-2.0/3.0))

    scale_v = np.mean(psd_dir_v[idx_break:window_end]) / np.mean(y_ref_53[idx_break:window_end])
    y_ref_v_53 = y_ref_53 * scale_v
    y_ref_v_1 = y_ref_1 * scale_v * (f_break**(-2.0/3.0))

    scale_rho = np.mean(psd_rho[idx_break:window_end]) / np.mean(y_ref_53[idx_break:window_end])
    y_ref_rho_53 = y_ref_53 * scale_rho
    y_ref_rho_1 = y_ref_1 * scale_rho * (f_break**(-2.0/3.0))

    scale_t = np.mean(psd_t[idx_break:window_end]) / np.mean(y_ref_53[idx_break:window_end])
    y_ref_t_53 = y_ref_53 * scale_t
    y_ref_t_1 = y_ref_1 * scale_t * (f_break**(-2.0/3.0))

    n_tau = 12
    tau = 2**np.arange(n_tau)
    flatness_b, flatness_v, flatness_rho, flatness_t = np.zeros(n_tau), np.zeros(n_tau), np.zeros(n_tau), np.zeros(n_tau)

    for k in range(n_tau):
        tk = int(tau[k])
        db = b[tk:] - b[:-tk]
        dv = v[tk:] - v[:-tk]
        drho = n_density[tk:] - n_density[:-tk]
        dtemp = t_temperature[tk:] - t_temperature[:-tk]

        flatness_b[k] = np.mean(np.abs(db)**4) / (np.mean(np.abs(db)**2)**2)
        flatness_v[k] = np.mean(np.abs(dv)**4) / (np.mean(np.abs(dv)**2)**2)
        flatness_rho[k] = np.mean(np.abs(drho)**4) / (np.mean(np.abs(drho)**2)**2)
        flatness_t[k] = np.mean(np.abs(dtemp)**4) / (np.mean(np.abs(dtemp)**2)**2)

    tau_minutes = tau * (dt / 60.0)

    fft_b_mag_acq = norm_fft(b_interp)
    fft_bx_acq = norm_fft(bx_interp)
    fft_by_acq = norm_fft(by_interp)
    fft_bz_acq = norm_fft(bz_interp)
    fft_vx_acq = norm_fft(vx_interp)
    fft_vy_acq = norm_fft(vy_interp)
    fft_vz_acq = norm_fft(vz_interp)
    fft_rho_acq = norm_fft(n_interp)
    fft_t_acq = norm_fft(t_interp)

    psd_com_b_acq = (np.abs(fft_b_mag_acq[1:n_half])**2) * 2.0 * dt * n_points
    psd_dir_b_acq = (np.abs(fft_bx_acq[1:n_half])**2 + np.abs(fft_by_acq[1:n_half])**2 + np.abs(fft_bz_acq[1:n_half])**2) * 2.0 * dt * n_points
    psd_dir_v_acq = (np.abs(fft_vx_acq[1:n_half])**2 + np.abs(fft_vy_acq[1:n_half])**2 + np.abs(fft_vz_acq[1:n_half])**2) * 2.0 * dt * n_points
    psd_rho_acq = (np.abs(fft_rho_acq[1:n_half])**2) * 2.0 * dt * n_points
    psd_t_acq = (np.abs(fft_t_acq[1:n_half])**2) * 2.0 * dt * n_points

    magnetic_compressibility_acq = psd_com_b_acq / psd_dir_b_acq

    flatness_b_acq, flatness_v_acq, flatness_rho_acq, flatness_t_acq = np.zeros(n_tau), np.zeros(n_tau), np.zeros(n_tau), np.zeros(n_tau)

    for k in range(n_tau):
        tk = int(tau[k])
        db_acq = b_interp[tk:] - b_interp[:-tk]
        dv_acq = v_interp[tk:] - v_interp[:-tk]
        drho_acq = n_interp[tk:] - n_interp[:-tk]
        dtemp_acq = t_interp[tk:] - t_interp[:-tk]

        flatness_b_acq[k] = np.mean(np.abs(db_acq)**4) / (np.mean(np.abs(db_acq)**2)**2)
        flatness_v_acq[k] = np.mean(np.abs(dv_acq)**4) / (np.mean(np.abs(dv_acq)**2)**2)
        flatness_rho_acq[k] = np.mean(np.abs(drho_acq)**4) / (np.mean(np.abs(drho_acq)**2)**2)
        flatness_t_acq[k] = np.mean(np.abs(dtemp_acq)**4) / (np.mean(np.abs(dtemp_acq)**2)**2)

    # Plot definition
    def plot_timeseries(ax, x, y, title, ylabel, show_zero=False, is_log=False, cme_bounds=None, hcs_time=None, sheath_bounds=None):
        ax.plot(x, y, color='black', linewidth=1)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel(r'$Time\,\,[h]$')
        ax.set_xlim(0, max(x))
        if show_zero: ax.axhline(0, color='r', linestyle='--')
        if is_log: ax.set_yscale('log')

        has_labels = False
        if cme_bounds is not None:
            ax.axvspan(cme_bounds[0], cme_bounds[1], color='red', alpha=0.15, label='CME')
            has_labels = True
        if hcs_time is not None:
            ax.axvline(hcs_time, color='green', linestyle='--', linewidth=2, label='HCS crossing')
            has_labels = True
        if sheath_bounds is not None:
            ax.axvspan(sheath_bounds[0], sheath_bounds[1], color='blue', alpha=0.15, label='Sheath region')
            has_labels = True
        if has_labels:
            ax.legend(loc='upper right', fontsize='x-small', framealpha=0.8)

    def plot_psd(ax, f, psd, ref53, ref1, title, ylabel):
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
        ax.set_ylabel(r'$Flatness$')
        ax.set_xlabel(r'$Time scale$ [min]')

    fig0, axs0 = plt.subplots(2, 2, figsize=(10, 8))
    fig0.suptitle('Magnetic field at 0.84 au')
    plot_timeseries(axs0[0,0], time_hours, bx, r'$B_{x}$', r'$B_{x}\,\,[nT]$', show_zero=True, cme_bounds=cme_bounds_h, hcs_time=hcs_time_h, sheath_bounds=sheath_bounds_h)
    plot_timeseries(axs0[0,1], time_hours, by, r'$B_{y}$', r'$B_{y}\,\,[nT]$', show_zero=True, cme_bounds=cme_bounds_h, hcs_time=hcs_time_h, sheath_bounds=sheath_bounds_h)
    plot_timeseries(axs0[1,0], time_hours, bz, r'$B_{z}$', r'$B_{z}\,\,[nT]$', show_zero=True, cme_bounds=cme_bounds_h, hcs_time=hcs_time_h, sheath_bounds=sheath_bounds_h)
    plot_timeseries(axs0[1,1], time_hours, b, r'$|B|$', r'$|B|\,\,[nT]$', cme_bounds=cme_bounds_h, hcs_time=hcs_time_h, sheath_bounds=sheath_bounds_h)
    plt.tight_layout()

    fig1, axs1 = plt.subplots(2, 2, figsize=(10, 8))
    fig1.suptitle('Power Spectral Density (PSD), magnetic compressibility and flatness of B')
    plot_psd(axs1[0,0], plot_freqs, psd_dir_b, y_ref_b_53, y_ref_b_1, r'$PSD$', r'$PSD\,\,[nT^{2} Hz^{-1}]$')
    axs1[0,1].loglog(plot_freqs, magnetic_compressibility, 'k-')
    mean_comp = np.mean(mag_comp_profile)
    axs1[0,1].axhline(mean_comp, color='r', linestyle='--')
    axs1[0,1].text(min(plot_freqs)*1.5, mean_comp*1.5, f'Average={mean_comp:.2f}', color='r')
    axs1[0,1].set_title(r'$Magnetic\,\,compressibility$')
    plot_flatness(axs1[1,0], tau_minutes, flatness_b, r'$Flatness$')
    axs1[1,1].axis('off')
    plt.tight_layout()

    fig2, axs2 = plt.subplots(2, 2, figsize=(10, 8))
    fig2.suptitle('Solar wind plasma velocity at 0.84 au')
    plot_timeseries(axs2[0,0], time_hours, vx, r'$V_{x}$', r'$V_{x}\,\,[km/s]$', cme_bounds=cme_bounds_h, hcs_time=hcs_time_h, sheath_bounds=sheath_bounds_h)
    plot_timeseries(axs2[0,1], time_hours, vy, r'$V_{y}$', r'$V_{y}\,\,[km/s]$', show_zero=True, cme_bounds=cme_bounds_h, hcs_time=hcs_time_h, sheath_bounds=sheath_bounds_h)
    plot_timeseries(axs2[1,0], time_hours, vz, r'$V_{z}$', r'$V_{z}\,\,[km/s]$', show_zero=True, cme_bounds=cme_bounds_h, hcs_time=hcs_time_h, sheath_bounds=sheath_bounds_h)
    plot_timeseries(axs2[1,1], time_hours, v, r'$|V|$', r'$|V|\,\,[km/s]$', cme_bounds=cme_bounds_h, hcs_time=hcs_time_h, sheath_bounds=sheath_bounds_h)
    plt.tight_layout()

    fig3, axs3 = plt.subplots(2, 2, figsize=(10, 8))
    fig3.suptitle('Power Spectral Density (PSD) and flatness of V')
    plot_psd(axs3[0,0], plot_freqs, psd_dir_v, y_ref_v_53, y_ref_v_1, r'$PSD$', r'$PSD\,\,[(km/s)^{2} Hz^{-1}]$')
    plot_flatness(axs3[1,0], tau_minutes, flatness_v, r'$Flatness$')
    axs3[0,1].axis('off'); axs3[1,1].axis('off')
    plt.tight_layout()

    fig4, axs4 = plt.subplots(2, 2, figsize=(10, 8))
    fig4.suptitle('Solar wind plasma density at 0.84 au')
    plot_timeseries(axs4[0,0], time_hours, n_density, r'$Density$', r'$Density\,\,[cm^{-3}]$', cme_bounds=cme_bounds_h, hcs_time=hcs_time_h, sheath_bounds=sheath_bounds_h)
    plot_psd(axs4[0,1], plot_freqs, psd_rho, y_ref_rho_53, y_ref_rho_1, r'$PSD$', r'$PSD\,\,[cm^{-6} Hz^{-1}]$')
    plot_flatness(axs4[1,0], tau_minutes, flatness_rho, r'$Flatness$')
    axs4[1,1].axis('off')
    plt.tight_layout()

    fig5, axs5 = plt.subplots(2, 2, figsize=(10, 8))
    fig5.suptitle('Solar wind plasma temperature at 0.84 au')
    plot_timeseries(axs5[0,0], time_hours, t_temperature, r'$Temperature$', r'$Temperature\,\,[K]$', is_log=True, cme_bounds=cme_bounds_h, hcs_time=hcs_time_h, sheath_bounds=sheath_bounds_h)
    plot_psd(axs5[0,1], plot_freqs, psd_t, y_ref_t_53, y_ref_t_1, r'$PSD$', r'$PSD\,\,[K^{2} Hz^{-1}]$')
    plot_flatness(axs5[1,0], tau_minutes, flatness_t, r'$Flatness$')
    axs5[1,1].axis('off')
    plt.tight_layout()

    fig6, ax6 = plt.subplots(figsize=(6, 6), subplot_kw={'projection': 'polar'})

    r_probe = prb['r_au']
    lambda_probe = np.radians(prb['lambda_probe_deg']) if 'cme_cfg' in locals() else 0.0
    theta_orbit = np.linspace(0, 2*np.pi, 200)

    ax6.set_theta_zero_location('E')
    ax6.set_theta_direction(1)
    ax6.plot(0, 0, 'yo', markersize=10, markeredgecolor='orange', markeredgewidth=2, label='Sun')
    ax6.plot(theta_orbit, np.ones_like(theta_orbit)*r_probe, 'k--', alpha=0.3)
    ax6.plot(lambda_probe, r_probe, 'bo', markersize=10, label=f'SHIELD ({r_probe} au)')

    if flg['flux_rope'].lower() == 'y':
        cme_cfg = cfg['cme']
        lambda_cme = np.radians(cme_cfg['lambda_cme_deg'])
        half_width = np.radians(cme_cfg['half_width_cme_deg'])

        r_cme_front = r_probe * 1.10
        r_shock_front = r_probe * 1.25

        theta_cme = np.linspace(lambda_cme - half_width, lambda_cme + half_width, 100)
        ax6.fill_between(theta_cme, 0, np.ones_like(theta_cme) * r_cme_front, color='red', alpha=0.25, label='CME')

        ax6.plot([lambda_cme, lambda_cme], [0, r_cme_front], 'r-', linewidth=1.5, label='CME Axis')

        theta_shock = np.linspace(lambda_cme - half_width, lambda_cme + half_width, 100)
        ax6.plot(theta_shock, np.ones_like(theta_shock) * r_shock_front, 'r--', linewidth=2, label='Shock front')

    ax6.set_ylim(0, r_probe * 1.4)
    ax6.set_yticks([0.5, 1.0])
    ax6.set_yticklabels(['0.5 au', '1.0 au'])
    ax6.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)
    fig6.subplots_adjust(bottom=0.25)
    fig6.suptitle('2D diagram of the CME impact on the ecliptic plane')
    plt.tight_layout()

    # Magnetic Helicity
    small_scale_h = 4.0
    large_scale_h = 64.0
    dj = 0.125
    pad = 1
    mother = 'PAUL'
    sec_per_hour = 3600.0

    s0 = small_scale_h * sec_per_hour
    s1 = large_scale_h * sec_per_hour
    J = int(np.log2(s1 / s0) / dj)

    wave_by, period, scale, coi = wavelet(by_interp, dt, pad, dj, s0, J, mother)
    wave_bz, period, scale, coi = wavelet(bz_interp, dt, pad, dj, s0, J, mother)

    wave_by *= np.sqrt(2.0 * dt)
    wave_bz *= np.sqrt(2.0 * dt)

    hm = 2.0 * np.imag(wave_bz * np.conj(wave_by))

    scale_mat = np.tile(scale, (n_points, 1)).T
    v_sw_avg = np.mean(v) * 1e3
    hm = hm * scale_mat * v_sw_avg / (2.0 * np.pi)

    gws_hm = np.sum(np.abs(hm), axis=1) / n_points
    hm = hm / gws_hm[:, None]

    scale_h = scale / sec_per_hour

    where_scale = np.where((scale_h >= small_scale_h) & (scale_h <= large_scale_h))[0]
    scale_avg_hm = np.zeros(n_points)

    for i in range(n_points):
        dummy = hm[where_scale, i]
        scale_avg_hm[i] = np.trapezoid(dummy, scale_h[where_scale]) / (large_scale_h - small_scale_h)

    log_scales_h = np.log2(scale_h)

    levels = 50
    max_hm = np.nanmax(np.abs(hm))
    contour_levels = np.linspace(-max_hm, max_hm, levels)

    fig7, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(10, 8), gridspec_kw={'height_ratios': [2, 1]})
    cf = ax_top.contourf(time_hours, log_scales_h, hm, levels=contour_levels, cmap='RdBu_r', vmin=-max_hm, vmax=max_hm)
    ax_top.set_ylim(np.log2(large_scale_h), np.log2(small_scale_h))

    y_ticks_val = [4, 8, 16, 32, 64]
    ax_top.set_yticks(np.log2(y_ticks_val))
    ax_top.set_yticklabels(y_ticks_val)

    ax_top.set_ylabel(r'$Scale\,\,[h]$')
    ax_top.set_title(r'$Magnetic\,\,helicity\,\,spectrogram$')
    ax_top.set_xlim(min(time_hours), max(time_hours))

    cbar = fig7.colorbar(cf, ax=ax_top, location='top', pad=0.08)
    cbar.set_label(r'$H_{m}\,\,[nT^{2}\,\,s\,\,Hz^{-8/3}]$')

    if flg['flux_rope'].lower() == 'y':
        fr_center_h = (n_points * dt / 3600.0) / 2.0
        r_cme = cfg['cme']['fr_dur_max_h'] / 2.0
        lambda_probe = np.radians(cfg['probe']['lambda_probe_deg'])
        phi_probe = np.radians(cfg['probe']['phi_probe_deg'])
        lambda_cme = np.radians(cfg['cme']['lambda_cme_deg'])
        phi_cme = np.radians(cfg['cme']['phi_cme_deg'])
        cos_delta = np.sin(phi_probe)*np.sin(phi_cme) + np.cos(phi_probe)*np.cos(phi_cme)*np.cos(lambda_probe - lambda_cme)
        impact_dist = (np.arccos(cos_delta) / np.radians(cfg['cme']['half_width_cme_deg'])) * r_cme

        if impact_dist < r_cme:
            rope_half = np.sqrt(r_cme**2 - impact_dist**2)
            t_start = fr_center_h - rope_half
            t_end = fr_center_h + rope_half

            ax_top.axvline(t_start, color='k', linestyle='--', linewidth=2)
            ax_top.axvline(t_end, color='k', linestyle='--', linewidth=2)
            ax_bot.axvline(t_start, color='k', linestyle='--', linewidth=2)
            ax_bot.axvline(t_end, color='k', linestyle='--', linewidth=2)

    ax_bot.plot(time_hours, scale_avg_hm, 'k-')
    ax_bot.axhline(0, color='r', linestyle='--')
    ax_bot.set_xlim(min(time_hours), max(time_hours))
    ax_bot.set_xlabel(r'$Time\,\,[h]$')
    ax_bot.set_ylabel(f'$Scale-avg\,\,H_m$\n{int(small_scale_h)}$-${int(large_scale_h)} $h$')

    plt.tight_layout()

    fig8, axs8 = plt.subplots(2, 2, figsize=(10, 8))
    fig8.suptitle('Downlink magnetic field (with telemetry gaps)')
    plot_timeseries(axs8[0,0], time_hours, bx_dl, r'$B_{x}$', r'$B_{x}\,\,[nT]$', True)
    plot_timeseries(axs8[0,1], time_hours, by_dl, r'$B_{y}$', r'$B_{y}\,\,[nT]$', True)
    plot_timeseries(axs8[1,0], time_hours, bz_dl, r'$B_{z}$', r'$B_{z}\,\,[nT]$', True)
    plot_timeseries(axs8[1,1], time_hours, b_dl, r'$|B|$', r'$|B|\,\,[nT]$')
    plt.tight_layout()

    fig9, axs9 = plt.subplots(2, 2, figsize=(10, 8))
    fig9.suptitle('Downlink solar wind plasma velocity (with telemetry gaps)')
    plot_timeseries(axs9[0,0], time_hours, vx_dl, r'$V_{x}$', r'$V_{x}\,\,[km/s]$')
    plot_timeseries(axs9[0,1], time_hours, vy_dl, r'$V_{y}$', r'$V_{y}\,\,[km/s]$', True)
    plot_timeseries(axs9[1,0], time_hours, vz_dl, r'$V_{z}$', r'$V_{z}\,\,[km/s]$', True)
    plot_timeseries(axs9[1,1], time_hours, v_dl, r'$|V|$', r'$|V|\,\,[km/s]$')
    plt.tight_layout()

    fig10, axs10 = plt.subplots(2, 2, figsize=(10, 8))
    fig4.suptitle('Downlink solar wind plasma density and temperature (with telemetry gaps)')
    plot_timeseries(axs10[0,0], time_hours, n_dl, r'$Density$', r'$Density\,\,[cm^{-3}]$')
    plot_timeseries(axs10[0,1], time_hours, t_dl, r'$Temperature$', r'$Temperature\,\,[K]$', is_log=True)
    axs10[1,0].axis('off')
    axs10[1,1].axis('off')
    plt.tight_layout()

    fig11, axs11 = plt.subplots(2, 2, figsize=(10, 8))
    fig11.suptitle('Acquired magnetic field at 0.84 au')
    plot_timeseries(axs11[0,0], time_hours, bx_acq, r'$B_{x}$', r'$B_{x}\,\,[nT]$', show_zero=True, cme_bounds=cme_bounds_h, hcs_time=hcs_time_h, sheath_bounds=sheath_bounds_h)
    plot_timeseries(axs11[0,1], time_hours, by_acq, r'$B_{y}$', r'$B_{y}\,\,[nT]$', show_zero=True, cme_bounds=cme_bounds_h, hcs_time=hcs_time_h, sheath_bounds=sheath_bounds_h)
    plot_timeseries(axs11[1,0], time_hours, bz_acq, r'$B_{z}$', r'$B_{z}\,\,[nT]$', show_zero=True, cme_bounds=cme_bounds_h, hcs_time=hcs_time_h, sheath_bounds=sheath_bounds_h)
    plot_timeseries(axs11[1,1], time_hours, b_acq, r'$|B|$', r'$|B|\,\,[nT]$', cme_bounds=cme_bounds_h, hcs_time=hcs_time_h, sheath_bounds=sheath_bounds_h)
    plt.tight_layout()

    fig12, axs12 = plt.subplots(2, 2, figsize=(10, 8))
    fig12.suptitle('Power Spectral Density (PSD), magnetic compressibility and flatness of acquired B')
    plot_psd(axs12[0,0], plot_freqs, psd_dir_b_acq, y_ref_b_53, y_ref_b_1, r'$PSD$', r'$PSD\,\,[nT^{2} Hz^{-1}]$')
    axs12[0,1].loglog(plot_freqs, magnetic_compressibility_acq, 'k-')
    mean_comp = np.mean(mag_comp_profile)
    axs12[0,1].axhline(mean_comp, color='r', linestyle='--')
    axs12[0,1].text(min(plot_freqs)*1.5, mean_comp*1.5, f'Average={mean_comp:.2f}', color='r')
    axs12[0,1].set_title(r'$Magnetic\,\,compressibility$')
    plot_flatness(axs12[1,0], tau_minutes, flatness_b_acq, r'$Flatness$')
    axs12[1,1].axis('off')
    plt.tight_layout()

    fig13, axs13 = plt.subplots(2, 2, figsize=(10, 8))
    fig13.suptitle('Acquired solar wind plasma velocity at 0.84 au')
    plot_timeseries(axs13[0,0], time_hours, vx_acq, r'$V_{x}$', r'$V_{x}\,\,[km/s]$', cme_bounds=cme_bounds_h, hcs_time=hcs_time_h, sheath_bounds=sheath_bounds_h)
    plot_timeseries(axs13[0,1], time_hours, vy_acq, r'$V_{y}$', r'$V_{y}\,\,[km/s]$', show_zero=True, cme_bounds=cme_bounds_h, hcs_time=hcs_time_h, sheath_bounds=sheath_bounds_h)
    plot_timeseries(axs13[1,0], time_hours, vz_acq, r'$V_{z}$', r'$V_{z}\,\,[km/s]$', show_zero=True, cme_bounds=cme_bounds_h, hcs_time=hcs_time_h, sheath_bounds=sheath_bounds_h)
    plot_timeseries(axs13[1,1], time_hours, v_acq, r'$|V|$', r'$|V|\,\,[km/s]$', cme_bounds=cme_bounds_h, hcs_time=hcs_time_h, sheath_bounds=sheath_bounds_h)
    plt.tight_layout()

    fig14, axs14 = plt.subplots(2, 2, figsize=(10, 8))
    fig14.suptitle('Power Spectral Density (PSD) and flatness of acquired V')
    plot_psd(axs14[0,0], plot_freqs, psd_dir_v_acq, y_ref_v_53, y_ref_v_1, r'$PSD$', r'$PSD\,\,[(km/s)^{2} Hz^{-1}]$')
    plot_flatness(axs14[1,0], tau_minutes, flatness_v_acq, r'$Flatness$')
    axs14[0,1].axis('off'); axs14[1,1].axis('off')
    plt.tight_layout()

    fig15, axs15 = plt.subplots(2, 2, figsize=(10, 8))
    fig15.suptitle('Acquired solar wind plasma density at 0.84 au')
    plot_timeseries(axs15[0,0], time_hours, n_acq, r'$Density$', r'$Density\,\,[cm^{-3}]$', cme_bounds=cme_bounds_h, hcs_time=hcs_time_h, sheath_bounds=sheath_bounds_h)
    plot_psd(axs15[0,1], plot_freqs, psd_rho_acq, y_ref_rho_53, y_ref_rho_1, r'$PSD$', r'$PSD\,\,[cm^{-6} Hz^{-1}]$')
    plot_flatness(axs15[1,0], tau_minutes, flatness_rho_acq, r'$Flatness$')
    axs15[1,1].axis('off')
    plt.tight_layout()

    fig16, axs16 = plt.subplots(2, 2, figsize=(10, 8))
    fig16.suptitle('Acquired solar wind plasma temperature at 0.84 au')
    plot_timeseries(axs16[0,0], time_hours, t_acq, r'$Temperature$', r'$Temperature\,\,[K]$', is_log=True, cme_bounds=cme_bounds_h, hcs_time=hcs_time_h, sheath_bounds=sheath_bounds_h)
    plot_psd(axs16[0,1], plot_freqs, psd_t_acq, y_ref_t_53, y_ref_t_1, r'$PSD$', r'$PSD\,\,[K^{2} Hz^{-1}]$')
    plot_flatness(axs16[1,0], tau_minutes, flatness_t_acq, r'$Flatness$')
    axs16[1,1].axis('off')
    plt.tight_layout()

    def plot_epd(ax, x, f_he, f_le, title, cme_bounds, shock_idx):
        ax.plot(x, f_he, 'r-', linewidth=1.5, label='HE Channel (>50 MeV)')
        ax.plot(x, f_le, 'b-', linewidth=1.5, label='LE Channel (>10 MeV)')
        ax.set_yscale('log')
        ax.set_title(title)
        ax.set_ylabel(r'$Flux\,\,[counts/(cm^2 sr s)]$')
        ax.set_xlabel(r'$Time\,\,[h]$')
        ax.set_xlim(0, max(x))
        if cme_bounds is not None:
            ax.axvspan(cme_bounds[0], cme_bounds[1], color='red', alpha=0.15, label='CME')
        if shock_idx > 0:
            ax.axvline(x[shock_idx], color='orange', linestyle='--', linewidth=2, label='CME Shock')
        ax.legend(loc='upper right', fontsize='x-small', framealpha=0.8)

    # Figura 18: Ideal
    fig18, ax18 = plt.subplots(figsize=(12, 4))
    plot_epd(ax18, time_hours, flux_he_ideal, flux_le_ideal, 'Ideal SEP Event Flux (Mother Nature)', cme_bounds_h, epd_shock_idx)
    plt.tight_layout()

    # Figura 19: Acquired
    fig19, ax19 = plt.subplots(figsize=(12, 4))
    plot_epd(ax19, time_hours, flux_he_acq, flux_le_acq, 'Acquired SEP Flux (Poisson Noise & Dead Time limit)', cme_bounds_h, epd_shock_idx)
    plt.tight_layout()

    # Figura 20: Downlink
    fig20, ax20 = plt.subplots(figsize=(12, 4))
    plot_epd(ax20, time_hours, flux_he_dl, flux_le_dl, 'Downlink SEP Flux (Telemetry Gaps)', cme_bounds_h, epd_shock_idx)
    plt.tight_layout()

    # ===========================================
    # == 4. DRAG-BASED MODEL (DBM) CALCULATION ==
    # ===========================================

    if flg['flux_rope'].lower() == 'y' and np.any(cme_mask):
        v0_cme = np.mean(vx[cme_mask])
        w_bg = np.mean(vx[~cme_mask])

        rng_drag = np.random.RandomState(master_seed + 28)
        mean_drag_fast = 1.39e-7
        mean_drag_slow = 0.67e-7
        std_drag_fast = 0.45e-7
        std_drag_slow = 0.12e-7

        if flg['include_shock'].lower() == 'y':
            gamma = rng_drag.normal((mean_drag_fast + mean_drag_slow) / 2.0, (std_drag_fast + std_drag_slow) / 2.0)
        else:
            if flg['wind_type'].lower() == 'fast':
                gamma = rng_drag.normal(mean_drag_fast, std_drag_fast)
            else:
                gamma = rng_drag.normal(mean_drag_slow, std_drag_slow)

        r0_km = prb['r_au'] * 1.496e8
        r_target_km = 1.0 * 1.496e8
        dist_to_go = r_target_km - r0_km

        # Integrated analytical equation of the DBM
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
            tt_hours = 0.0
    else:
        v0_cme, w_bg, gamma, tt_hours = np.nan, np.nan, np.nan, np.nan

    # ===================================================
    # == 5. REAL-TIME PHYSICAL DIAGNOSTIC CALCULATIONS ==
    # ===================================================

    # Plasma beta
    beta_profile = 3.4689e-5 * (n_density * t_temperature) / (b**2 + 1e-5)

    # Alfvénicity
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

    metrics_dict = {
        'mean_beta': float(np.mean(beta_profile)),
        'median_beta': float(np.median(beta_profile)),
        'r_measured': float(r_measured),
        'mean_b': float(np.mean(b)),
        'max_b': float(np.max(b)),
        'mean_v': float(np.mean(v)),
        'mean_n': float(np.mean(n_density)),
        'mean_t': float(np.mean(t_temperature)),
        'mean_comp': float(np.mean(magnetic_compressibility)),
        'dbm_v0': float(v0_cme),
        'dbm_w': float(w_bg),
        'dbm_gamma': float(gamma),
        'dbm_tt_hours': float(tt_hours)
    }

    # Data extraction for download
    output_data = np.column_stack((time_hours, bx, by, bz, b, vx, vy, vz, v, n_density, t_temperature, flux_he_ideal, flux_le_ideal, bx_acq, by_acq, bz_acq, b_acq, vx_acq, vy_acq, vz_acq, v_acq, n_acq, t_acq, flux_he_acq, flux_le_acq))

    return fig0, fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10, fig11, fig12, fig13, fig14, fig15, fig16, fig18, fig19, fig20, output_data, master_seed, metrics_dict

# ======================
# == 6. WEB FRONT-END ==
# ======================

st.title("🛰 SHIELD E2E Mission Performance Model")
st.markdown("""
This *End-to-End* simulator generates high-resolution synthetic time series of the solar wind and main heliospheric transients, such as Coronal Mass Ejections (CMEs), Corotating Interaction Regions (CIRs), Heliospheric Current Sheet (HCS) crossings. It is designed to test the SHIELD data acquisition chain, validate instrument requirements, and provide a testing environment for predictive *Space Weather* algorithms.
""")
st.markdown("---")
st.write("Use the sidebar to configure the transients and solar wind plasma properties")

if st.button("Run simulation", type="primary"):
    with st.spinner('Computing MHD turbulent cascade and solar wind transients...'):
        f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f18, f19, f20, out_data, used_seed, metrics = esegui_simulazione(cfg)

        st.success('Simulation successfully completed!')

        # Physical metrics panel (quick-look)
        st.markdown("### 📊 Quick-look Physical Parameters of the Run")

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric(label="Mean plasma beta ⟨β⟩", value=f"{metrics['mean_beta']:.3f}")
            st.metric(label="Mean magnetic field intensity ⟨|B|⟩", value=f"{metrics['mean_b']:.2f} nT")
        with col2:
            st.metric(label="Mean Alfvénicity", value=f"{metrics['r_measured']:.3f}")
            st.metric(label="Magnetic field intensity peak", value=f"{metrics['max_b']:.2f} nT")
        with col3:
            st.metric(label="Mean solar wind bulk speed ⟨|V|⟩", value=f"{metrics['mean_v']:.1f} km/s")
            st.metric(label="Mean solar wind plasma density ⟨n⟩", value=f"{metrics['mean_n']:.2f} cm⁻³")
        with col4:
            st.metric(label="Average magnetic compressibility", value=f"{metrics['mean_comp']:.3f}")

            t_parts = f"{metrics['mean_t']:.1e}".split('e')
            t_base = t_parts[0]
            t_exp = str(int(t_parts[1]))
            t_exp_uni = t_exp.translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))

            st.metric(label="Mean solar wind plasma temperature ⟨T⟩", value=f"{t_base} × 10{t_exp_uni} K")

        st.markdown("---")

        tab_main_1, tab_main_2, tab_main_3, tab_main_4 = st.tabs(["**(1) Simulated data**", "**(2) Acquired data**", "**(3) Downlink to Earth**", "**(4) Ground segment**"])

        with tab_main_1:
            tab_CME, tab_B, tab_V, tab_Density, tab_Temp, tab_EPD = st.tabs(["CME geometry", "Magnetic field", "Solar wind velocity", "Density", "Temperature", "Particle"])

            with tab_B:
                st.pyplot(f0)
                st.caption(rf"Simulated magnetic field vector $\mathbf{{B}}$ time series")
                st.pyplot(f1)
                st.caption(rf"Power Spectral Density (PSD), magnetic compressibility spectrum, and flatness of the simulated magnetic field vector $\mathbf{{B}}$ time series")
            with tab_V:
                st.pyplot(f2)
                st.caption(rf"Simulated solar wind velocity vector $\mathbf{{V}}$ time series")
                st.pyplot(f3)
                st.caption(rf"Power Spectral Density (PSD) and flatness of the simulated solar wind velocity vector $\mathbf{{V}}$ time series")
            with tab_Density:
                st.pyplot(f4)
                st.caption(rf"Simulated solar wind plasma density $\rho$ time series and corresponding Power Spectral Density (PSD) and flatness")
            with tab_Temp:
                st.pyplot(f5)
                st.caption(rf"Simulated solar wind plasma temperature $T$ time series and corresponding Power Spectral Density (PSD) and flatness")
            with tab_EPD: # Ricorda di definire tab_EPD nella lista st.tabs!
                st.pyplot(f18)
                st.caption("Ideal Solar Energetic Particle (SEP) flux exhibiting velocity dispersion.")
            with tab_CME:
                col_fig, col_empty = st.columns([2, 1])
                with col_fig:
                    st.pyplot(f6)
                    st.caption(f"Schematic representation of the impact geometry of the simulated Coronal Mass Ejection (CME) with SHIELD")

        with tab_main_2:
            tab_B_acq, tab_V_acq, tab_Density_acq, tab_Temp_acq, tab_EPD_acq = st.tabs(["Magnetic field", "Solar wind velocity", "Density", "Temperature", "Particle"])

            with tab_B_acq:
                st.pyplot(f11)
                st.caption(rf"Acquired magnetic field vector $\mathbf{{B}}$ time series")
                st.pyplot(f12)
                st.caption(rf"Power Spectral Density (PSD), magnetic compressibility spectrum, and flatness of the acquired magnetic field vector $\mathbf{{B}}$ time series")
            with tab_V_acq:
                st.pyplot(f13)
                st.caption(rf"Acquired solar wind velocity vector $\mathbf{{V}}$ time series")
                st.pyplot(f14)
                st.caption(rf"Power Spectral Density (PSD) and flatness of the acquired solar wind velocity vector $\mathbf{{V}}$ time series")
            with tab_Density_acq:
                st.pyplot(f15)
                st.caption(rf"Acquired solar wind plasma density $\rho$ time series and corresponding Power Spectral Density (PSD) and flatness")
            with tab_Temp_acq:
                st.pyplot(f16)
                st.caption(rf"Acquired solar wind plasma temperature $T$ time series and corresponding Power Spectral Density (PSD) and flatness")
            with tab_EPD_acq: # Ricorda di definire tab_EPD_acq nella lista st.tabs!
                st.pyplot(f19)
                st.caption("Acquired SEP flux showing Poisson counting statistics and dead-time saturation at the peak.")

        with tab_main_3:
            tab_B_dl, tab_V_dl, tab_Density_Temp_dl, tab_EPD_dl = st.tabs(["Magnetic field", "Solar wind velocity", "Density & temperature", "Particle"])
            with tab_B_dl:
                st.pyplot(f8)
                st.caption(rf"Simulated magnetic field vector $\mathbf{{B}}$ time series downlinked to Earth")
            with tab_V_dl:
                st.pyplot(f9)
                st.caption(rf"Simulated solar wind velocity vector $\mathbf{{V}}$ time series downlinked to Earth")
            with tab_Density_Temp_dl:
                st.pyplot(f10)
                st.caption(rf"Simulated solar wind plasma density $\rho$ and temperature $T$ time series downlinked to Earth")
            with tab_EPD_dl: # Ricorda di definire tab_EPD_dl nella lista st.tabs!
                st.pyplot(f20)
                st.caption("Downlink SEP flux with telemetry gaps.")

        with tab_main_4:
            tab_cme_det, tab_DBM_TT_pred, tab_AI_TT_pred, tab_AI_DST_pred = st.tabs(["CME detection", "DBM-based prediction of CME transit time", "AI-based prediction of CME transit time", "AI-based prediction of CME geo-effectiveness"])
            with tab_cme_det:
                st.pyplot(f7)
                st.caption(f"Magnetic helicity-based detection at SHIELD of the simulated Coronal Mass Ejection (CME)")

            with tab_DBM_TT_pred:
                if metrics['dbm_tt_hours'] > 0 and not np.isnan(metrics['dbm_tt_hours']):
                    st.markdown("### 🏎️ Drag-Based Model (DBM) Forecast")
                    st.write("Kinematic propagation of the CME from the SHIELD probe to Earth calculated solving the non-linear aerodynamic drag equation")

                    st.markdown("---")
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric(label="CME initial velocity ($v_{0}$)", value=f"{metrics['dbm_v0']:.1f} km/s")
                    c2.metric(label="Background solar wind speed ($w$)", value=f"{metrics['dbm_w']:.1f} km/s")
                    c3.metric(label="Drag parameter ($\gamma$)", value=f"{metrics['dbm_gamma']:.2e} km⁻¹")

                    tt_days = metrics['dbm_tt_hours'] / 24.0
                    c4.metric(label="DBM-based predicted transit rime", value=f"{metrics['dbm_tt_hours']:.1f} h", delta=f"{tt_days:.1f} days", delta_color="off")
                else:
                    st.info("💡 No CME was simulated in the current run")

        # Creating the button to download the txt file
        buffer = io.StringIO()
        full_header = "Time_[h] Bx_[nT] By_[nT] Bz_[nT] B_mag_[nT] Vx_[km/s] Vy_[km/s] Vz_[km/s] V_mag_[km/s] Density_[cm^-3] Temp_[K] EPD_HE_[flux] EPD_LE_[flux] Acquired_Bx_[nT] Acquired_By_[nT] Acquired_Bz_[nT] Acquired_B_mag_[nT] Acquired_Vx_[km/s] Acquired_Vy_[km/s] Acquired_Vz_[km/s] Acquired_V_mag_[km/s] Acquired_Density_[cm^-3] Acquired_Temp_[K] Acquired_EPD_HE_[flux] Acquired_EPD_LE_[flux]"

        np.savetxt(buffer, out_data, fmt="%.6f", header=full_header, comments="# ")

        st.download_button(
            label="💾 Download complete simulated data set (as txt file)",
            data=buffer.getvalue(),
            file_name=f"shield_timeseries_{used_seed}.txt",
            mime="text/plain"
        )
