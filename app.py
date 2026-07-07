import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import time
import io

# Configurazione della pagina web (deve essere la prima istruzione Streamlit)
st.set_page_config(page_title="SHIELD E-2-E Mission Performance Model", layout="wide")

# ====================================================================
# 1. FUNZIONI MATEMATICHE (Copia e incolla qui dal tuo simulator.py)
# ====================================================================

def generate_p_model(n_points, p, seed):
    """Funzione dell'intermittenza (p-model)"""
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
    """Funzione di spectral shaping per una singola componente"""
    cascade_measure = generate_p_model(n_points, p_param, seed)
    rng = np.random.RandomState(seed)
    gaussian_noise = rng.randn(n_points)
    intermittent_noise = gaussian_noise * np.sqrt(cascade_measure)
    
    # Spettro teorico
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
        
    # Python numpy FFT (non normalizza in avanti, a differenza di IDL)
    fft_noise = np.fft.fft(intermittent_noise)
    fft_shaped = fft_noise * np.sqrt(p_f)
    fft_shaped[0] = 0.0
    
    comp_time = np.real(np.fft.ifft(fft_shaped))
    comp_time = comp_time * (np.sqrt(variance) / np.std(comp_time))
    return comp_time - np.mean(comp_time)

# ====================================================================
# 2. INTERFACCIA UTENTE (Sidebar dei Parametri)
# ====================================================================
st.sidebar.title("🔭 Parametri MHD")
st.sidebar.markdown("---")

# Interruttori Principali (Flags)
include_shock = st.sidebar.radio("Include CIR Shock (Slow->Fast)?", ['y', 'n'], horizontal=True)
wind_type = 'f'
if include_shock == 'n':
    wind_type = st.sidebar.radio("Tipo di vento background", ['f', 's'], horizontal=True)

flux_rope = st.sidebar.radio("Include CME Flux Rope?", ['y', 'n'], horizontal=True)
include_hcs = st.sidebar.radio("Include HCS Crossing?", ['y', 'n'], horizontal=True)

st.sidebar.markdown("---")

# Espansore: Parametri Globali e di Simulazione
with st.sidebar.expander("⚙️ Setup Simulazione", expanded=False):
    n_points = st.selectbox("Punti (n_points)", [2048, 4096, 8192, 16384], index=2)
    dt = st.number_input("Campionamento (dt) [s]", value=60.0)
    p_param = st.slider("Intermittenza (p_param)", 0.5, 0.9, 0.72, step=0.01)
    t_break = st.number_input("Break Spettrale (t_break) [s]", value=3600.0)

# Espansore: Background Vento Solare
with st.sidebar.expander("💨 Vento Solare Base", expanded=False):
    v_fast_target = st.slider("Velocità Vento Veloce [km/s]", 500.0, 1000.0, 800.0, step=10.0)
    v_slow_target = st.slider("Velocità Vento Lento [km/s]", 300.0, 500.0, 400.0, step=10.0)
    n_fast_target = st.number_input("Densità Vento Veloce [cm^-3]", value=3.0)
    n_slow_target = st.number_input("Densità Vento Lento [cm^-3]", value=10.0)
    t_fast_target = st.number_input("Temp. Vento Veloce [K]", value=250000.0)
    t_slow_target = st.number_input("Temp. Vento Lento [K]", value=50000.0)
    b0_mag = st.number_input("Campo Magnetico Medio B0 [nT]", value=7.5)
    var_b_tot = st.number_input("Varianza Campo B [nT^2]", value=9.0)
    var_v_tot = st.number_input("Varianza Velocità [(km/s)^2]", value=600.0)
    var_n_tot = st.number_input("Varianza Densità", value=1.0)
    var_t_tot = st.number_input("Varianza Temperatura [K^2]", value=4.0e8, format="%.1e")

# Espansore: Dinamica CIR Shock
with st.sidebar.expander("⚡ CIR Shock", expanded=False):
    shock_width_pts = st.number_input("Larghezza Transizione [minuti]", value=120.0)
    compression_ratio_shock = st.number_input("Rapporto Compressione CIR", value=2.5)

# Espansore: Dinamica CME
with st.sidebar.expander("💥 Coronal Mass Ejection", expanded=False):
    fr_amp_max = st.number_input("Ampiezza Max B Flux Rope [nT]", value=5.0)
    fr_dur_max_h = st.number_input("Durata Max CME [h]", value=15.0)
    fr_expansion_speed = st.number_input("Velocità Espansione Radiale [km/s]", value=40.0)
    fr_density_dip = st.slider("Dip Densità CME (frazione)", 0.1, 1.0, 0.4)
    fr_temp_dip = st.slider("Dip Temp. CME (frazione)", 0.05, 1.0, 0.1)
    
    st.markdown("**Sheath Region**")
    cme_sheath_n_scale = st.number_input("Scala Turbolenza Densità Sheath", value=2.0)
    cme_sheath_t_scale = st.number_input("Riscaldamento Bulk Sheath", value=2.5)
    cme_sheath_t_fluct_scale = st.number_input("Ampiezza Turbolenza Termica Sheath [K]", value=50000.0)
    cme_sheath_v_par_scale = st.number_input("Scala Turbolenza V_par Sheath", value=40.0)
    cme_sheath_v_perp_scale = st.number_input("Scala Turbolenza V_perp Sheath", value=20.0)
    
    st.markdown("**Geometria Impatto**")
    lambda_cme_deg = st.number_input("Longitudine CME [deg]", value=5.0)
    phi_cme_deg = st.number_input("Latitudine CME [deg]", value=3.0)
    half_width_cme_deg = st.number_input("Apertura CME [deg]", value=30.0)

# Espansore: Dinamica HCS
with st.sidebar.expander("🌊 Heliospheric Current Sheet", expanded=False):
    hcs_width_pts = st.number_input("Ampiezza Transizione HCS [minuti]", value=30.0)
    hps_density_peak = st.number_input("Picco Densità HPS [cm^-3]", value=15.0)
    hps_temp_dip = st.slider("Dip Temp. HPS (frazione)", 0.1, 0.9, 0.5)

# Dizionario Dinamico (aggiornato in tempo reale dalla UI)
cfg = {
    'simulation': {'n_points': n_points, 'dt': dt, 'p_param': p_param, 't_break': t_break},
    'flags': {'include_shock': include_shock, 'wind_type': wind_type, 'flux_rope': flux_rope, 'include_hcs': include_hcs},
    'background': {
        'v_fast_target': v_fast_target, 'v_slow_target': v_slow_target, 'n_fast_target': n_fast_target, 'n_slow_target': n_slow_target,
        'var_n_tot': var_n_tot, 'r_fast': 0.9, 'r_slow': 0.3, 't_fast_target': t_fast_target, 't_slow_target': t_slow_target,
        'var_t_tot': var_t_tot, 'mag_comp_fast': 0.1, 'mag_comp_slow': 0.8, 'var_b_tot': var_b_tot, 'var_v_tot': var_v_tot,
        'b0_mag': b0_mag, 'r_au': 0.84, 'omega_sun': 2.7e-6
    },
    'cir_shock': {'shock_width_pts': shock_width_pts, 'compression_ratio_shock': compression_ratio_shock},
    'cme': {
        'fr_amp_max': fr_amp_max, 'fr_dur_max_h': fr_dur_max_h, 'fr_expansion_speed': fr_expansion_speed, 'cme_v_jump_scale': 80.0,
        'cme_sheath_v_perp_scale': cme_sheath_v_perp_scale, 'cme_sheath_v_par_scale': cme_sheath_v_par_scale, 'fr_density_dip': fr_density_dip, 
        'cme_sheath_n_scale': cme_sheath_n_scale, 'fr_temp_dip': fr_temp_dip, 'cme_sheath_t_scale': cme_sheath_t_scale, 'cme_sheath_t_fluct_scale': cme_sheath_t_fluct_scale,
        'lambda_probe_deg': 0.0, 'phi_probe_deg': 0.0, 'lambda_cme_deg': lambda_cme_deg, 'phi_cme_deg': phi_cme_deg,
        'half_width_cme_deg': half_width_cme_deg, 'theta_fr_deg': 30.0, 'phi_fr_deg': 45.0, 'asymmetry_factor': 1.5,
        'gap_shock_cme_hours': 3.0, 'shock_cme_width_pts': 2.0
    },
    'hcs': {'hcs_width_pts': hcs_width_pts, 'hps_density_peak': hps_density_peak, 'hps_temp_dip': hps_temp_dip}
}

# ====================================================================
# 3. IL MOTORE DI CALCOLO
# ====================================================================
def esegui_simulazione(cfg):
    # [INCOLLA QUI TUTTO IL CORPO DELLA TUA VECCHIA FUNZIONE run_simulation()]
    sim = cfg['simulation']
    bg = cfg['background']
    flg = cfg['flags']
    
    n_points = sim['n_points']
    dt = sim['dt']
    p_param = sim['p_param']
    f_break = 1.0 / sim['t_break']
    
    # Costruzione asse frequenze usando il generatore nativo di NumPy
    n_half = n_points // 2
    freqs = np.fft.fftfreq(n_points, d=dt)
    pos_freqs = np.abs(freqs)
    pos_freqs[0] = pos_freqs[1]
    
    t_array = np.arange(n_points)
    time_hours = t_array * dt / 3600.0

    # --- Generazione del Master Seed Dinamico ---
    master_seed = int(time.time())
    print(f"Master Seed di questa esecuzione: {master_seed}")

    # ================================================================
    # Macrodinamica e Splicing Vento Lento/Veloce
    # ================================================================
    v_fast = np.zeros(n_points)
    shock_idx = -1
    
    if flg['include_shock'].lower() == 'y':
        rng_shock = np.random.RandomState(master_seed + 1)
        margin_shock = int(n_points * 0.1)
        shock_idx = margin_shock + int(rng_shock.rand() * (n_points - 2 * margin_shock))
        print(f"CIR shock generated at t = {shock_idx*dt/3600.0:.1f} hours")
        
        v_fast = 0.5 * (1.0 + np.tanh((t_array - shock_idx) / cfg['cir_shock']['shock_width_pts']))
    else:
        v_fast[:] = 1.0 if flg['wind_type'].lower() == 'f' else 0.0
        
    v_slow = 1.0 - v_fast
    
    # Profili target macroscopici
    v_sw_profile = bg['v_slow_target'] * v_slow + bg['v_fast_target'] * v_fast
    r_profile = bg['r_slow'] * v_slow + bg['r_fast'] * v_fast
    mag_comp_profile = bg['mag_comp_slow'] * v_slow + bg['mag_comp_fast'] * v_fast
    n_profile = bg['n_slow_target'] * v_slow + bg['n_fast_target'] * v_fast
    t_profile = bg['t_slow_target'] * v_slow + bg['t_fast_target'] * v_fast
    
    # Turbolenza Veloce
    var_b_par_f = bg['mag_comp_fast'] * bg['var_b_tot']
    var_b_perp_f = (1.0 - bg['mag_comp_fast']) * bg['var_b_tot'] / 2.0
    db_par_f = shape_component(n_points, dt, f_break, p_param, var_b_par_f, master_seed + 3, pos_freqs, 1)
    db_perp1_f = shape_component(n_points, dt, f_break, p_param, var_b_perp_f, master_seed + 4, pos_freqs, 1)
    db_perp2_f = shape_component(n_points, dt, f_break, p_param, var_b_perp_f, master_seed + 5, pos_freqs, 1)
    dn_par_f = shape_component(n_points, dt, f_break, p_param, var_b_par_f, master_seed + 6, pos_freqs, 1)
    dn_perp1_f = shape_component(n_points, dt, f_break, p_param, var_b_perp_f, master_seed + 7, pos_freqs, 1)
    dn_perp2_f = shape_component(n_points, dt, f_break, p_param, var_b_perp_f, master_seed + 8, pos_freqs, 1)
    
    # Turbolenza Lenta
    var_b_par_s = bg['mag_comp_slow'] * bg['var_b_tot']
    var_b_perp_s = (1.0 - bg['mag_comp_slow']) * bg['var_b_tot'] / 2.0
    db_par_s = shape_component(n_points, dt, f_break, p_param, var_b_par_s, master_seed + 9, pos_freqs, 0)
    db_perp1_s = shape_component(n_points, dt, f_break, p_param, var_b_perp_s, master_seed + 10, pos_freqs, 0)
    db_perp2_s = shape_component(n_points, dt, f_break, p_param, var_b_perp_s, master_seed + 11, pos_freqs, 0)
    dn_par_s = shape_component(n_points, dt, f_break, p_param, var_b_par_s, master_seed + 12, pos_freqs, 0)
    dn_perp1_s = shape_component(n_points, dt, f_break, p_param, var_b_perp_s, master_seed + 13, pos_freqs, 0)
    dn_perp2_s = shape_component(n_points, dt, f_break, p_param, var_b_perp_s, master_seed + 14, pos_freqs, 0)
    
    # Constant-power splicing
    db_par = db_par_f * np.sqrt(v_fast) + db_par_s * np.sqrt(v_slow)
    db_perp1 = db_perp1_f * np.sqrt(v_fast) + db_perp1_s * np.sqrt(v_slow)
    db_perp2 = db_perp2_f * np.sqrt(v_fast) + db_perp2_s * np.sqrt(v_slow)
    
    dn_par = dn_par_f * np.sqrt(v_fast) + dn_par_s * np.sqrt(v_slow)
    dn_perp1 = dn_perp1_f * np.sqrt(v_fast) + dn_perp1_s * np.sqrt(v_slow)
    dn_perp2 = dn_perp2_f * np.sqrt(v_fast) + dn_perp2_s * np.sqrt(v_slow)
    
    # Turbolenza termica e densità (scalari)
    d_rho_f = shape_component(n_points, dt, f_break, p_param, bg['var_n_tot'], master_seed + 15, pos_freqs, 1)
    d_rho_s = shape_component(n_points, dt, f_break, p_param, bg['var_n_tot'], master_seed + 16, pos_freqs, 0)
    d_rho_fluct = d_rho_f * np.sqrt(v_fast) + d_rho_s * np.sqrt(v_slow)
    
    d_t_f = shape_component(n_points, dt, f_break, p_param, bg['var_t_tot'], master_seed + 17, pos_freqs, 1)
    d_t_s = shape_component(n_points, dt, f_break, p_param, bg['var_t_tot'], master_seed + 18, pos_freqs, 0)
    d_t_fluct = d_t_f * np.sqrt(v_fast) + d_t_s * np.sqrt(v_slow)
    
    # Vettore velocità (combinazione lineare per Alfvénicità)
    scale_v = np.sqrt(bg['var_v_tot'] / bg['var_b_tot'])
    dv_par = scale_v * (r_profile * db_par + np.sqrt(1.0 - r_profile**2) * dn_par)
    dv_perp1 = scale_v * (r_profile * db_perp1 + np.sqrt(1.0 - r_profile**2) * dn_perp1)
    dv_perp2 = scale_v * (r_profile * db_perp2 + np.sqrt(1.0 - r_profile**2) * dn_perp2)
    
    # Spirale di Parker
    r_km = bg['r_au'] * 1.496e8
    psi = np.arctan((bg['omega_sun'] * r_km) / v_sw_profile)
    
    b0_x = bg['b0_mag'] * np.cos(psi)
    b0_y = bg['b0_mag'] * np.sin(psi)
    b0_z = np.zeros(n_points)
    
    u_par_x, u_par_y = np.cos(psi), np.sin(psi)
    u_p1_x, u_p1_y = -np.sin(psi), np.cos(psi)
    
    # Assemblaggio B
    bx_tmp = b0_x + db_perp1 * u_p1_x
    by_tmp = b0_y + db_perp1 * u_p1_y
    bz_tmp = b0_z + db_perp2 * 1.0
    
    b_tmp_mag = np.sqrt(bx_tmp**2 + by_tmp**2 + bz_tmp**2)
    b_target = bg['b0_mag'] + db_par
    
    bx = bx_tmp * (b_target / b_tmp_mag)
    by = by_tmp * (b_target / b_tmp_mag)
    bz = bz_tmp * (b_target / b_tmp_mag)
    
    # Assemblaggio V
    vx = v_sw_profile + dv_par * u_par_x + dv_perp1 * u_p1_x
    vy = dv_par * u_par_y + dv_perp1 * u_p1_y
    vz = dv_perp2
    
    # ================================================================
    # CIR Shock
    # ================================================================
    if flg['include_shock'].lower() == 'y':
        cr_shock = cfg['cir_shock']['compression_ratio_shock']
        shock_profile = 1.0 * v_slow + cr_shock * v_fast
        
        by *= shock_profile
        bz *= shock_profile
        n_profile *= shock_profile
        t_profile *= shock_profile

    # ================================================================
    # Coronal Mass Ejection (CME)
    # ================================================================
    if flg['flux_rope'].lower() == 'y':
        cme_cfg = cfg['cme']
        fr_center_h = (n_points * dt / 3600.0) / 2.0
        r_cme = cme_cfg['fr_dur_max_h'] / 2.0
        
        lambda_probe = np.radians(cme_cfg['lambda_probe_deg'])
        phi_probe = np.radians(cme_cfg['phi_probe_deg'])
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
        tau_fr = (t_array*dt - t_center_sec) / (fr_dur_h * 3600.0 / 2.0 + 1e-10) # avoid div0
        
        idx_fr = np.where(np.abs(tau_fr) <= 1.0)[0]
        b_fr_x, b_fr_y, b_fr_z = np.zeros(n_points), np.zeros(n_points), np.zeros(n_points)
        
        if len(idx_fr) > 0:
            decay_profile = np.exp(-cme_cfg['asymmetry_factor'] * (tau_fr[idx_fr] + 1.0) / 2.0)
            b_axial = fr_amp * np.cos(tau_fr[idx_fr] * np.pi / 2.0) * decay_profile
            b_poloidal = fr_amp * np.sin(tau_fr[idx_fr] * np.pi / 2.0) * decay_profile
            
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
        
        # CME Shock & Sheath
        cme_start_sec = t_center_sec - (fr_dur_h * 3600.0 / 2.0)
        shock_cme_time_sec = cme_start_sec - (cme_cfg['gap_shock_cme_hours'] * 3600.0)
        shock_cme_idx = int(shock_cme_time_sec / dt)
        
        cme_strength = cme_cfg['fr_amp_max'] / bg['b0_mag']
        cr_shock_cme = np.clip(1.2 + (cme_strength * 0.6), a_min=None, a_max=3.5)
        
        shock_cme_profile = 1.0 + (cr_shock_cme - 1.0) * (0.5 * (1.0 + np.tanh((t_array - shock_cme_idx) / cme_cfg['shock_cme_width_pts'])))
        
        by *= shock_cme_profile
        bz *= shock_cme_profile
        
        v_jump = (cr_shock_cme - 1.0) * cme_cfg['cme_v_jump_scale']
        vx += v_jump * (0.5 * (1.0 + np.tanh((t_array - shock_cme_idx) / cme_cfg['shock_cme_width_pts'])))
        
        cme_start_idx = int(cme_start_sec / dt)
        
        if shock_cme_idx > 0 and cme_start_idx > shock_cme_idx:
            sheath_len = cme_start_idx - shock_cme_idx
            sheath_idx = shock_cme_idx + np.arange(sheath_len)
            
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

    # ================================================================
    # Heliospheric Current Sheet (HCS)
    # ================================================================
    if flg['include_hcs'].lower() == 'y':
        hcs_cfg = cfg['hcs']
        rng_hcs = np.random.RandomState(master_seed + 2)
        margin_hcs = int(n_points * 0.1)
        hcs_idx = margin_hcs + int(rng_hcs.rand() * (n_points - 2 * margin_hcs))
        
        hcs_profile = -1.0 * np.tanh((t_array - hcs_idx) / hcs_cfg['hcs_width_pts'])
        bx *= hcs_profile
        by *= hcs_profile
        
        hps_exp = np.exp(-((t_array - hcs_idx) / (hcs_cfg['hcs_width_pts'] * 1.5))**2)
        n_profile += hcs_cfg['hps_density_peak'] * hps_exp
        t_profile -= (t_profile * (1.0 - hcs_cfg['hps_temp_dip'])) * hps_exp
        
        print(f"HCS crossing generated at t = {hcs_idx*dt/3600.0:.1f} hours")

    # Finalizzazione
    n_density = n_profile + d_rho_fluct
    t_temperature = t_profile + d_t_fluct
    b = np.sqrt(bx**2 + by**2 + bz**2)
    v = np.sqrt(vx**2 + vy**2 + vz**2)

    # ================================================================
    # Spectral & Statistical Analysis
    # ================================================================
    # La FFT in Python è moltiplicata per N rispetto a quella in IDL. 
    # Dividiamo per n_points per ottenere PSD con i medesimi valori assoluti del tuo codice.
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
    
    # Calcolo PSD (Windowing / Normalization IDL style)
    psd_com_b = (np.abs(fft_b_mag[1:n_half])**2) * 2.0 * dt * n_points
    psd_dir_b = (np.abs(fft_bx[1:n_half])**2 + np.abs(fft_by[1:n_half])**2 + np.abs(fft_bz[1:n_half])**2) * 2.0 * dt * n_points
    psd_dir_v = (np.abs(fft_vx[1:n_half])**2 + np.abs(fft_vy[1:n_half])**2 + np.abs(fft_vz[1:n_half])**2) * 2.0 * dt * n_points
    psd_rho = (np.abs(fft_rho[1:n_half])**2) * 2.0 * dt * n_points
    psd_t = (np.abs(fft_t[1:n_half])**2) * 2.0 * dt * n_points
    
    magnetic_compressibility = psd_com_b / psd_dir_b
    plot_freqs = pos_freqs[1:n_half]
    
    idx_break = np.where(plot_freqs >= f_break)[0][0] if len(np.where(plot_freqs >= f_break)[0]) > 0 else 10
    window_end = min(idx_break + 10, n_half - 3)
    
    # Riferimenti teorici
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

    # Flatness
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

    # ================================================================
    # Plotting (Matplotlib riproduce la struttura IDL)
    # ================================================================
    def plot_timeseries(ax, x, y, title, ylabel, show_zero=False, is_log=False):
        ax.plot(x, y, color='black', linewidth=1)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel('Time [h]')
        ax.set_xlim(0, max(x))
        if show_zero: ax.axhline(0, color='r', linestyle='--')
        if is_log: ax.set_yscale('log')
            
    def plot_psd(ax, f, psd, ref53, ref1, title, ylabel):
        ax.loglog(f, psd, color='black', linewidth=1.5)
        ax.loglog(f, ref53, 'g--', linewidth=1.5)
        if flg['wind_type'] == 'f' or flg['include_shock'] == 'y':
            ax.loglog(f, ref1, 'r--', linewidth=1.5)
            ax.axvline(f_break, color='b', linestyle='-')
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel('Frequency [Hz]')
        
    def plot_flatness(ax, t, flat, title):
        ax.semilogx(t, flat, 'ko', markersize=4)
        ax.axhline(3.0, color='b', linestyle='--')
        ax.text(min(t)*1.2, 3.3, 'Gaussian threshold (= 3)', color='b')
        ax.set_title(title)
        ax.set_ylabel('Flatness')
        ax.set_xlabel('Time scale [min]')

    # Win 0: B field
    fig0, axs0 = plt.subplots(2, 2, figsize=(10, 8))
    fig0.suptitle('Turbulent magnetic field at 0.84 au')
    plot_timeseries(axs0[0,0], time_hours, bx, 'Bx', 'B_x [nT]', True)
    plot_timeseries(axs0[0,1], time_hours, by, 'By', 'B_y [nT]', True)
    plot_timeseries(axs0[1,0], time_hours, bz, 'Bz', 'B_z [nT]', True)
    plot_timeseries(axs0[1,1], time_hours, b, '|B|', 'B [nT]')
    plt.tight_layout()

    # Win 1: B Stats
    fig1, axs1 = plt.subplots(2, 2, figsize=(10, 8))
    fig1.suptitle('PSD, magnetic compressibility and flatness of B')
    plot_psd(axs1[0,0], plot_freqs, psd_dir_b, y_ref_b_53, y_ref_b_1, 'PSD B', r'PSD $[nT^2 Hz^{-1}]$')
    
    axs1[0,1].loglog(plot_freqs, magnetic_compressibility, 'k-')
    mean_comp = np.mean(mag_comp_profile)
    axs1[0,1].axhline(mean_comp, color='r', linestyle='--')
    axs1[0,1].text(min(plot_freqs)*1.5, mean_comp*1.5, f'Mean comp = {mean_comp:.2f}', color='r')
    axs1[0,1].set_title('Magnetic Compressibility')
    
    plot_flatness(axs1[1,0], tau_minutes, flatness_b, 'Flatness of B')
    axs1[1,1].axis('off')
    plt.tight_layout()

    # Win 2: V field
    fig2, axs2 = plt.subplots(2, 2, figsize=(10, 8))
    fig2.suptitle('Solar wind plasma velocity at 0.84 au')
    plot_timeseries(axs2[0,0], time_hours, vx, 'Vx', 'V_x [km/s]')
    plot_timeseries(axs2[0,1], time_hours, vy, 'Vy', 'V_y [km/s]', True)
    plot_timeseries(axs2[1,0], time_hours, vz, 'Vz', 'V_z [km/s]', True)
    plot_timeseries(axs2[1,1], time_hours, v, '|V|', 'V [km/s]')
    plt.tight_layout()

    # Win 3: V Stats
    fig3, axs3 = plt.subplots(2, 2, figsize=(10, 8))
    fig3.suptitle('PSD and flatness of V')
    plot_psd(axs3[0,0], plot_freqs, psd_dir_v, y_ref_v_53, y_ref_v_1, 'PSD V', r'PSD $[(km/s)^2 Hz^{-1}]$')
    plot_flatness(axs3[1,0], tau_minutes, flatness_v, 'Flatness of V')
    axs3[0,1].axis('off'); axs3[1,1].axis('off')
    plt.tight_layout()

    # Win 4: Density
    fig4, axs4 = plt.subplots(2, 2, figsize=(10, 8))
    fig4.suptitle('Turbulent solar wind plasma density at 0.84 au')
    plot_timeseries(axs4[0,0], time_hours, n_density, 'Density', r'Density $[cm^{-3}]$')
    plot_psd(axs4[0,1], plot_freqs, psd_rho, y_ref_rho_53, y_ref_rho_1, 'PSD Density', r'PSD $[cm^{-6} Hz^{-1}]$')
    plot_flatness(axs4[1,0], tau_minutes, flatness_rho, 'Flatness of Density')
    axs4[1,1].axis('off')
    plt.tight_layout()

    # Win 5: Temperature
    fig5, axs5 = plt.subplots(2, 2, figsize=(10, 8))
    fig5.suptitle('Turbulent solar wind plasma temperature at 0.84 au')
    plot_timeseries(axs5[0,0], time_hours, t_temperature, 'Temperature', 'Temperature [K]', is_log=True)
    plot_psd(axs5[0,1], plot_freqs, psd_t, y_ref_t_53, y_ref_t_1, 'PSD Temperature', r'PSD $[K^2 Hz^{-1}]$')
    plot_flatness(axs5[1,0], tau_minutes, flatness_t, 'Flatness of Temperature')
    axs5[1,1].axis('off')
    plt.tight_layout()
    
    # Estrazione Dati per il Download (sostituisce np.savetxt)
    output_data = np.column_stack((time_hours, bx))
    
    # Restituiamo le figure e i dati al frontend
    return fig0, fig1, fig2, fig3, fig4, fig5, output_data, master_seed

# ====================================================================
# 4. IL FRONTEND WEB
# ====================================================================
st.title("🔭 SHIELD: Simulatore Fenomenologico Vento Solare 1D-MHD")
st.write("Usa la barra laterale per configurare i transienti e le proprietà del plasma.")

if st.button("Lancia Simulazione Monte Carlo", type="primary"):
    with st.spinner('Risoluzione cascata turbolenta e transienti in corso...'):
        f0, f1, f2, f3, f4, f5, out_data, used_seed = esegui_simulazione(cfg)
        
        st.success(f"Simulazione completata con successo! (Master Seed: {used_seed})")
        
        # Sostituisce i vecchi "Window" di IDL con le colonne e le tab di Streamlit
        tab_B, tab_V, tab_Density, tab_Temp = st.tabs(["Campo Magnetico", "Velocità", "Densità", "Temperatura"])
        
        with tab_B:
            st.pyplot(f0)
            st.pyplot(f1)
        with tab_V:
            st.pyplot(f2)
            st.pyplot(f3)
        with tab_Density:
            st.pyplot(f4)
        with tab_Temp:
            st.pyplot(f5)

        # Creazione del bottone per il download del TXT in memoria
        buffer = io.StringIO()
        np.savetxt(buffer, out_data, fmt="%.6f", header="Time_[h] Bx_[nT]", comments="# ")
        st.download_button(
            label="💾 Scarica Serie Temporale Bx (TXT)",
            data=buffer.getvalue(),
            file_name=f"bx_timeseries_seed_{used_seed}.txt",
            mime="text/plain"
        )
