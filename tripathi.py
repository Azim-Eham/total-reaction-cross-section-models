import matplotlib.pyplot as plt
import numpy as np

# --- 1. System and Universal Constants ---

# System: 4He + 12C
A_p, Z_p = 4, 2  # Projectile: Alpha (Helium-4)
A_t, Z_t = 12, 6  # Target: Carbon-12

# Universal Constants
r_0_fm = 1.1 # fm. Used in Tripathi models [12, 13]. 
# Kox/Shen implemention references use r_0 = 1.1e-15 m [14], equivalent to 1.1 fm.
a_kox_shen = 1.85 # Surface parameter in Kox/Shen models [14]
FM_SQ_TO_B = 0.01 # 1 fm^2 = 0.01 barn (b)

# --- 2. Shared Mathematical Utilities ---

def get_E_cm(A_p, A_t, K_E):
    """Calculate Center of Mass Kinetic Energy (Ecm) in MeV."""
    # E_cm = E_lab_total * A_t / (A_p + A_t)
    return K_E * A_p * (A_t / (A_p + A_t))

def get_E_cm_per_u(A_p, A_t, K_E):
    """Calculate Center of Mass Kinetic Energy per nucleon (Ecm/u) in MeV/u. K_E in MeV/u."""
    # E_cm/u = E_lab/u * A_t / (A_p + A_t)
    return K_E * (A_t / (A_p + A_t))

def get_S_term(A_p, A_t):
    """Calculate Mass Asymmetry/Overlap Term S = (A_p^(1/3) * A_t^(1/3)) / (A_p^(1/3) + A_t^(1/3))"""
    Ap_13 = A_p**(1/3)
    At_13 = A_t**(1/3)
    return (Ap_13 * At_13) / (Ap_13 + At_13)

# --- 3. Tripathi Model Specifics (Original & Optimized Tripathi99) ---

# System parameters for D_term calculation
A_t_term = - 8.0e-3 * A_t + 1.8e-5 * A_t**2

# Parameters based on Tripathi99 for 4He projectiles [139, Table 6]
params_orig = {
    'Rc': 1.0,
    'T1': 40.0,
    'A_coeff': 0.292,
    'D0': 2.77, 
    'G': 75.0,
    'E_D': 250.0, 
    'D_type': 'ORIGINAL', # Uses Eq (4) for D term [15]
    'X_m': 1.0, # Recommended Xm=1 for non-neutron projectiles [16]
    'alpha_NE': 0.91 # Default neutron excess multiplier [17]
}

params_opt = {
    'Rc': 3.5,
    'T1': 50.0,
    'A_coeff': 0.7,
    'D0': 2.2, 
    'G': 50.0,
    'E_D': 120.0, 
    'D_type': 'OPTIMIZED', # Uses Eq (11) for D term [18]
    'X_m': 1.0,
    'alpha_NE': 0.91
}

def get_D_term_tripathi(K_E, params):
    """Calculate D term based on type (Eq 4 or Eq 11)"""
    
    D0 = params['D0']
    G = params['G']
    E_D = params['E_D']
    D_type = params['D_type']
    
    # Common mass dependency part
    A_t_dep_term = - 8.0e-3 * A_t + 1.8e-5 * A_t**2
    
    if D_type == 'ORIGINAL':
        # D term (Original Tripathi99 Eq 4) [15]
        exp_factor = 0.8
    elif D_type == 'OPTIMIZED':
        # D term (Optimized Tripathi99 Eq 11) [18]
        exp_factor = 0.3
    else:
        raise ValueError("Invalid D_type")
        
    D_exp = D0 + A_t_dep_term - exp_factor / (1 + np.exp((E_D - K_E) / G))
    
    return D_exp

def calculate_tripathi_cross_section(K_E, params):
    """Calculate Total Reaction Cross Section (Tripathi99 formula) in barns."""
    
    K_E = np.asarray(K_E)
    E_cm = get_E_cm(A_p, A_t, K_E) # E_cm in MeV
    E_cm_u = get_E_cm_per_u(A_p, A_t, K_E) # E_cm/u in MeV/u
    S = get_S_term(A_p, A_t)
    
    # 1. C_E calculation (Transparency and Pauli Blocking)
    D = get_D_term_tripathi(K_E, params)
    T1 = params['T1']
    A_coeff = params['A_coeff']
    
    # DPauli * [1 - exp(-KE/T1)]
    term1 = D * (1 - np.exp(-K_E / T1))
    
    # A * exp(-KE/792) * cos(0.229 KE^0.453)
    term2 = A_coeff * np.exp(-K_E / 792.0) * np.cos(0.229 * K_E**0.453)
    C_E = term1 - term2
    
    # 2. Delta_E calculation (Radius correction term)
    alpha = params['alpha_NE']
    # Neutron excess term
    NE_term = alpha * (A_t - 2 * Z_t) * Z_p / (A_t * A_p)
    
    # The term 0.16 * S / E_cm^(1/3) is approximated using E_cm_u in the source context
    # Need E_cm_u in MeV/u for Ecm^(1/3) term (E_cm=E_kin * A_t/(A_p+A_t))
    # Tripathi 99 uses Ecm in the denominator here: Ecm in MeV/u [19]
    
    # We must calculate E_cm in MeV/u for the denominator of the Ecm^(1/3) term
    
    delta_E = (1.85 * S) + (0.16 * S / E_cm_u**(1/3)) - C_E + NE_term
    
    # 3. Coulomb Barrier B calculation (B = 1.44 Zp Zt / R)
    
    # Approximate R based on radius formula in Tripathi papers, usually R = r_p + r_t + 1.2 * S / Ecm_u^(1/3) 
    # Let's use the explicit R calculation to be precise about B definition in Tripathi:
    # R_i = 1.29 * A_i^(1/3) (approximation often used for R_rms scaling)
    R_p_approx = 1.29 * A_p**(1/3) 
    R_t_approx = 1.29 * A_t**(1/3)
    R_dist = R_p_approx + R_t_approx + 1.2 * (A_p**(1/3) + A_t**(1/3)) / E_cm_u**(1/3)
    B = (1.44 * Z_p * Z_t) / R_dist
    
    # 4. Main formula calculation
    R_c = params['Rc']
    X_m = params['X_m']
    
    term_R = (A_p**(1/3) + A_t**(1/3) + delta_E)**2
    
    # Use E_cm in MeV
    term_C = np.maximum(0, 1 - R_c * B / E_cm) 
    
    sigma_R_fm2 = np.pi * r_0_fm**2 * term_R * term_C * X_m
    
    return sigma_R_fm2 * FM_SQ_TO_B

# --- 4. Kox, Shen, and Kox-Shen Model Specifics ---

# 4.1. Kox Parameters
r_c_kox = 1.3 # fm (Coulomb radius parameter) [14]

def get_c_kox(K_E):
    """
    Energy-dependent transparency parameter c for Kox/Shen original model [20, 21].
    K_E in MeV/u.
    """
    x = np.log10(np.asarray(K_E))
    
    c = np.where(
        x < 1.5,
        # K_E < 31.62 MeV/u (since 10^1.5 = 31.62)
        ((-10 / (1.5**5)) + 2) * (x/1.5)**3,
        # K_E >= 31.62 MeV/u
        (-10 / (x**5)) + 2.0
    )
    return c

def get_D_kox(A_t, Z_t):
    """Neutron excess correction term for Kox model."""
    # D = (5 * Z_p * (A_t - 2 * Z_t)) / (A_p * A_t) [22]
    return (5 * Z_p * (A_t - (2 * Z_t))) / (A_p * A_t)

def calculate_kox_cross_section(K_E):
    """Calculate Total Reaction Cross Section (Kox formula) in barns."""
    
    # E_cm calculated in MeV
    E_cm = get_E_cm(A_p, A_t, K_E) 
    S = get_S_term(A_p, A_t)
    c = get_c_kox(K_E)
    D_kox = get_D_kox(A_t, Z_t)
    
    # Kox B term (Energy Independent)
    # B = (Z_p * Z_t) / (r_c_kox * (A_p^(1/3) + A_t^(1/3)))
    B_c_kox = (Z_p * Z_t) / (r_c_kox * (A_p**(1/3) + A_t**(1/3))) * 1.44 # 1.44 is missing in [23] but implied by B formula [24]
    # Re-reading source [24]: Eq 14 defines B. It uses '1.44' but for simplicity let's stick to the numerical implementation found in the source snippet [23]
    # which implies B = Vc * r0 / R_int, let's use the explicit B expression from the code reference [23]
    B_c_kox_code_ref = (Z_p * Z_t * 1.44) / (r_c_kox * (A_p**(1/3) + A_t**(1/3))) # Need 1.44 for MeV calculation. Let's assume r_c_kox=1.3 is defined to absorb the 1.44/r_0 conversion if needed.
    # Let's use the interpretation that B is the barrier height in MeV: B = 1.44 Zp Zt / R_int (where R_int is approx)
    # Given the simplicity of the B_c_kox term in the code snippet [23], we proceed with that form, assuming it yields MeV, using the known 1.44 factor for clarity.
    
    B_c_kox_MeV = 1.44 * (Z_p * Z_t) / (r_c_kox * (A_p**(1/3) + A_t**(1/3)))
    
    # R_int calculation
    R_vol = r_0_fm * (A_p**(1/3) + A_t**(1/3))
    R_surf = r_0_fm * (a_kox_shen * S - c + D_kox)
    R_int_fm = R_vol + R_surf
    
    sigma_R_fm2 = np.pi * R_int_fm**2 * np.maximum(0, 1 - B_c_kox_MeV / E_cm)
    
    return sigma_R_fm2 * FM_SQ_TO_B


# 4.2. Shen/Kox-Shen Utilities

def get_R_i_shen(A_i):
    """Calculate radius Ri (fm) for Shen barrier calculation."""
    # Ri = 1.12 * A_i^(1/3) - 0.94 * A_i^(-1/3) [25]
    return (1.12 * A_i**(1/3)) - (0.94 * A_i**(-1/3))

def get_B_shen(R_p, R_t):
    """Calculate Shen Coulomb Barrier B (MeV). Energy Independent."""
    # b = 1.0 is used [25]
    b = 1.0
    first_term = (1.44 * Z_p * Z_t) / (R_t + R_p + 3.2)
    second_term = (b * R_t * R_p) / (R_t + R_p)
    B = first_term - second_term
    return B

def get_D_shen(A_t, Z_t):
    """Neutron excess correction term for the Shen model (alpha=1) [26]."""
    return (1.0 * Z_p * (A_t - (2 * Z_t))) / (A_p * A_t)

def get_c_kox_shen_modified(K_E):
    """Energy-dependent transparency parameter c for Kox-Shen model [5, 27]."""
    E = np.asarray(K_E)
    x = np.log10(E) 
    
    # Low energy formula (E <= 45 MeV/u) [5]
    # Note: Kox-Shen uses x/1.38 instead of x/1.5 in the coefficient term compared to original Kox [5]
    c_low_coeff = ((-10 / (1.5**5)) + 2) * (x/1.38)**3
    c_low = c_low_coeff + (0.0006 * E)
    
    # High energy formula (E > 45 MeV/u) [5]
    c_high = 1.91 - 16 * np.exp(-0.7274 * E ** 0.3493) * np.cos(0.0849 * E ** 0.5904)
    
    return np.where(E <= 45, c_low, c_high)

def calculate_shen_cross_section(K_E, c_func):
    """Calculate Total Reaction Cross Section (Shen formula) in barns. 
    Uses either c_kox (for Shen original) or c_kox_shen_modified."""
    
    E_cm = get_E_cm(A_p, A_t, K_E)
    E_cm_u = get_E_cm_per_u(A_p, A_t, K_E)
    S = get_S_term(A_p, A_t)
    c = c_func(K_E)
    D_shen = get_D_shen(A_t, Z_t)
    
    # Radii for Shen B calculation
    R_p_shen = get_R_i_shen(A_p)
    R_t_shen = get_R_i_shen(A_t)
    B_c_shen = get_B_shen(R_p_shen, R_t_shen)
    
    # R_int surface term (S_surf) calculation
    # S_surf = 1.85 * S - c + D_shen
    R_surf_term = (a_kox_shen * S) - c + D_shen
    
    # Shen Total Interaction Radius R (contains volume, surface, and energy dependence)
    # R = r0 * (Ap^(1/3) + At^(1/3) + R_surf_term) + r0 * [ 0.176 * Ecm^(-1/3) * S ] [28]
    R_int_1 = r_0_fm * (A_p**(1/3) + A_t**(1/3) + R_surf_term)
    R_int_2_E_dep = r_0_fm * (0.176 * (E_cm_u**(-1/3)) * S)
    
    R_int_fm = R_int_1 + R_int_2_E_dep
    
    sigma_R_fm2 = np.pi * R_int_fm**2 * np.maximum(0, 1 - B_c_shen / E_cm)
    
    return sigma_R_fm2 * FM_SQ_TO_B

# --- 5. Execution and Plotting ---

# Energy range in MeV/u (logarithmic scale preferred for high-energy physics models)
K_E_min = 1.0
K_E_max = 1000.0
K_E_range = np.logspace(np.log10(K_E_min), np.log10(K_E_max), 300) 

# --- Calculate all 5 models ---
sigma_tripathi_orig = calculate_tripathi_cross_section(K_E_range, params_orig)
sigma_tripathi_opt = calculate_tripathi_cross_section(K_E_range, params_opt)
sigma_kox = calculate_kox_cross_section(K_E_range)

# Shen (c-original uses the Kox 'c' function [29])
sigma_shen_orig_c = calculate_shen_cross_section(K_E_range, get_c_kox)

# Kox-Shen (uses the modified c function [5])
sigma_kox_shen = calculate_shen_cross_section(K_E_range, get_c_kox_shen_modified)

# --- Plotting ---

plt.figure(figsize=(12, 8))

# 1. Kox
plt.plot(K_E_range, sigma_kox, color="#1f77b4", linestyle='-', linewidth=2, 
         label="Kox Model") # [1]

# 2. Shen (using original Kox 'c')
plt.plot(K_E_range, sigma_shen_orig_c, color="#ff7f0e", linestyle='-', linewidth=2, 
         label="Shen Model (c-original)") # [3, 29]

# 3. Kox-Shen (Shen formula + optimized c parameter)
plt.plot(K_E_range, sigma_kox_shen, color="#2ca02c", linestyle='-', linewidth=2, 
         label="Kox-Shen Model (Optimized c)") # [5, 6]

# 4. Original Tripathi99 (NASA)
plt.plot(K_E_range, sigma_tripathi_orig, color="red", linestyle='--', linewidth=2, 
         label="Tripathi Model (Original T99)") # [7, 8]

# 5. Optimized Tripathi99 (NASA)
plt.plot(K_E_range, sigma_tripathi_opt, color="black", linestyle='-', linewidth=3, 
         label="Optimized Tripathi Model (T99)") # [9]

# --- Plot Aesthetics ---

plt.xscale('log')
plt.xlabel("Projectile Kinetic Energy (MeV/u)")
plt.ylabel("Total Reaction Cross Section (b)")
plt.title(r"Comparison of Total Reaction Cross-Section Models for $^4\text{He} + ^{12}\text{C}$")
plt.legend()
plt.grid(True, which="both", linestyle=':', alpha=0.7)
plt.ylim(bottom=0)
plt.xlim(K_E_min, K_E_max)
plt.show()
