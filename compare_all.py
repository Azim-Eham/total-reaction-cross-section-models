import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# ------------------------------
# User Excel file (update path if needed)
# ------------------------------
file_name = r"D:\Azim Eham\Rashed Sir\Cross section\Total reaction cross-section database Whole_All.xlsx"
df = pd.read_excel(file_name)

# Convert experimental cross section from mb to b (1 b = 1000 mb)
df["Cross section (b)"] = df["Cross section (mb)"] / 1000.0

# ------------------------------
# Reactions to analyze
# ------------------------------
reactions = [
    (3, 2, "He", 12, 6, "C")
]

# ------------------------------
# Constants (use fm for radii, convert to barns at the end)
# ------------------------------
r_0_fm = 1.1              # fm
a_kox_shen = 1.85         # surface parameter 'a'
FM_SQ_TO_B = 0.01         # 1 fm^2 = 0.01 barn
r_c_kox = 1.3             # fm (Coulomb radius parameter used in Kox B formula)
EPS_E = 1e-8              # small number to avoid divide-by-zero

# --- Tripathi params for 4He projectiles ---
params_tripathi_orig = {
    'Rc': 1.0,
    'T1': 40.0,
    'A_coeff': 0.292,
    'D0': 2.77,
    'G': 75.0,
    'E_D': 250.0,
    'D_type': 'ORIGINAL',  # uses p = 0.8
    'X_m': 1.0,
    'alpha_NE': 0.91
}
params_tripathi_opt = {
    'Rc': 3.5,
    'T1': 50.0,
    'A_coeff': 0.7,
    'D0': 2.2,
    'G': 50.0,
    'E_D': 120.0,
    'D_type': 'OPTIMIZED',  # uses p = 0.3
    'X_m': 1.0,
    'alpha_NE': 0.91
}

# ------------------------------
# Shared utility functions
# ------------------------------
def get_E_cm_from_E_kin(A_p, A_t, K_E_mev_per_u):
    """
    K_E_mev_per_u: projectile kinetic energy in MeV per nucleon (MeV/u)
    Returns E_cm in MeV (center-of-mass kinetic energy).
    """
    K_E = np.asarray(K_E_mev_per_u)
    E_lab_total = A_p * K_E   # MeV (total lab kinetic energy of projectile)
    return (A_t / (A_p + A_t)) * E_lab_total

def get_E_cm_per_u(A_p, A_t, K_E_mev_per_u):
    """Return E_cm per nucleon (MeV/u)."""
    return K_E_mev_per_u * (A_t / (A_p + A_t))

def get_S_term(A_p, A_t):
    Ap_13 = A_p ** (1/3)
    At_13 = A_t ** (1/3)
    return (Ap_13 * At_13) / (Ap_13 + At_13)


# ------------------------------
# CORRECTED Tripathi model functions
# ------------------------------
def get_D_term_tripathi(K_E, A_t, params):
    """
    CORRECTED Tripathi D term:
    D = D0 - 8.0e-3*AT + 1.8e-5*AT^2 - p / (1 + exp((E_D - E)/G))
    where p = 0.8 for ORIGINAL, p = 0.3 for OPTIMIZED
    K_E in MeV/u
    """
    D0 = params['D0']
    G = params['G']
    E_D = params['E_D']

    if params['D_type'] == 'ORIGINAL':
        p = 0.8
    elif params['D_type'] == 'OPTIMIZED':
        p = 0.3
    else:
        raise ValueError("Invalid D_type in Tripathi params")

    A_t_dep_term = -8.0e-3 * A_t + 1.8e-5 * A_t**2
    
    # CORRECTED: p is in the numerator, not as an exponent
    D_exp = D0 + A_t_dep_term - p / (1.0 + np.exp((E_D - K_E) / G))
    return D_exp

def calculate_tripathi_sigma_b(A_p, Z_p, A_t, Z_t, K_E_range, params):
    """
    Returns sigma (barns) for Tripathi model for K_E_range (MeV/u).
    Uses fm units for radii and converts fm^2 -> barns at end.
    """
    K_E = np.asarray(K_E_range)
    E_cm = get_E_cm_from_E_kin(A_p, A_t, K_E)        # MeV
    E_cm_u = get_E_cm_per_u(A_p, A_t, K_E)           # MeV/u
    S = get_S_term(A_p, A_t)

    # 1) D term (CORRECTED implementation)
    D = get_D_term_tripathi(K_E, A_t, params)

    T1 = params['T1']
    A_coeff = params['A_coeff']

    # CE (transparency/Pauli)
    term1 = D * (1.0 - np.exp(-K_E / T1))
    term2 = A_coeff * np.exp(-K_E / 792.0) * np.cos(0.229 * K_E**0.453)
    C_E = term1 - term2

    # Neutron excess term (alpha_NE multiplier)
    alpha_NE = params['alpha_NE']
    NE_term = alpha_NE * (A_t - 2 * Z_t) * Z_p / (A_t * A_p)

    # delta_E (Tripathi): energy dependent radius correction term (units: fm)
    safe_Ecm_u = np.maximum(E_cm_u, EPS_E)
    delta_E = (1.85 * S) + (0.16 * S / (safe_Ecm_u**(1/3))) - C_E + NE_term

    # Interaction radius R_int (in fm)
    R_int = r_0_fm * (A_p**(1/3) + A_t**(1/3) + delta_E)

    # Coulomb barrier B: B = 1.44 Zp Zt / R_int (MeV)
    safe_R_int = np.maximum(R_int, 1e-6)
    B = (1.44 * Z_p * Z_t) / safe_R_int

    # Main sigma formula (fm^2)
    Rc = params['Rc']
    X_m = params.get('X_m', 1.0)
    term_C = np.maximum(0.0, 1.0 - Rc * B / np.maximum(E_cm, EPS_E))
    sigma_fm2 = np.pi * (r_0_fm**2) * (A_p**(1/3) + A_t**(1/3) + delta_E)**2 * term_C * X_m

    # convert fm^2 to barns
    return sigma_fm2 * FM_SQ_TO_B


# ------------------------------
# Kox model (unchanged)
# ------------------------------
def get_D_kox(A_p, A_t, Z_p, Z_t):
    return (5 * Z_p * (A_t - (2 * Z_t))) / (A_p * A_t)

def get_c_kox_original(K_E):
    x = np.log10(np.asarray(K_E))
    return np.where(
        x < 1.5,
        ((-10 / (1.5**5)) + 2) * (x/1.5)**3,
        (-10 / (x**5)) + 2.0
    )

def calculate_kox_sigma_b(A_p, Z_p, A_t, Z_t, K_E_range):
    K_E = np.asarray(K_E_range)
    E_cm = get_E_cm_from_E_kin(A_p, A_t, K_E)
    S = get_S_term(A_p, A_t)
    c = get_c_kox_original(K_E)
    D_kox = get_D_kox(A_p, A_t, Z_p, Z_t)

    # B for Kox (MeV)
    B_c_kox_MeV =  (Z_p * Z_t) / (r_c_kox * (A_p**(1/3) + A_t**(1/3)))

    # R_int as fm: volume + surface
    R_vol = r_0_fm * (A_p**(1/3) + A_t**(1/3))
    R_surf = r_0_fm * ((a_kox_shen * S) - c + D_kox)
    R_int_fm = R_vol + R_surf

    term_C = np.maximum(0, 1 - B_c_kox_MeV / E_cm)           
    sigma_fm2 = np.pi * (R_int_fm**2) * term_C

    return sigma_fm2 * FM_SQ_TO_B


# ------------------------------
# CORRECTED Shen & Kox-Shen model functions
# ------------------------------
def get_R_i_shen(A_i):
    return (1.12 * A_i**(1/3)) - (0.94 * A_i**(-1/3))

def get_B_shen(A_p, Z_p, A_t, Z_t):
    R_p = get_R_i_shen(A_p)
    R_t = get_R_i_shen(A_t)
    b = 1.0
    first_term = (1.44 * Z_p * Z_t) / (R_t + R_p + 3.2)
    second_term = (b * R_t * R_p) / (R_t + R_p)
    return first_term - second_term

def get_neutron_excess_shen(A_p, A_t, Z_p, Z_t):
    """Neutron excess term for Shen (alpha=1 fm already included)"""
    return (1.0 * Z_p * (A_t - (2 * Z_t))) / (A_p * A_t)

def get_c_kox_shen(K_E):
    """CORRECTED: Kox-Shen transparency parameter with x/1.38 (not x/1.5)"""
    E = np.asarray(K_E)
    x = np.log10(E)
    
    # CORRECTED: Uses x/1.38 instead of x/1.5
    c_low = (((-10 / (1.5**5)) + 2) * (x/1.38)**3) + (0.0006 * E)
    c_high = 1.91 - 16 * np.exp(-0.7274 * E ** 0.3493) * np.cos(0.0849 * (E ** 0.5904))
    return np.where(E <= 45, c_low, c_high)

def calculate_shen_sigma_b(A_p, Z_p, A_t, Z_t, K_E_range, c_func):
    """
    CORRECTED Shen model calculation.
    Neutron excess and energy terms are NOT multiplied by r_0.
    """
    K_E = np.asarray(K_E_range)
    E_cm = get_E_cm_from_E_kin(A_p, A_t, K_E)
    E_cm_u = get_E_cm_per_u(A_p, A_t, K_E)
    S = get_S_term(A_p, A_t)
    c = c_func(K_E)
    neutron_excess = get_neutron_excess_shen(A_p, A_t, Z_p, Z_t)

    # Shen B (MeV)
    B_c_shen = get_B_shen(A_p, Z_p, A_t, Z_t)

    # CORRECTED: R_surf term WITHOUT neutron excess
    R_surf_term = (a_kox_shen * S) - c
    
    # CORRECTED: Three separate terms
    # R = r0*[Ap^(1/3) + At^(1/3) + 1.85*S - C'(KE)] + α*(AT-2ZT)*ZP/(AP*AT) + β*ECM^(-1/3)*S
    R_int_volume_surface = r_0_fm * (A_p**(1/3) + A_t**(1/3) + R_surf_term)
    R_int_neutron = neutron_excess  # Already in fm (α=1 fm)
    
    # CORRECTED: Energy term NOT multiplied by r_0 (β already has fm units)
    safe_Ecm_u = np.maximum(E_cm_u, EPS_E)
    R_int_energy = 0.176 * (safe_Ecm_u**(-1/3)) * S
    
    R_int_fm = R_int_volume_surface + R_int_neutron + R_int_energy

    term_C = np.maximum(0.0, 1.0 - B_c_shen / np.maximum(E_cm, EPS_E))
    sigma_fm2 = np.pi * (R_int_fm**2) * term_C

    return sigma_fm2 * FM_SQ_TO_B


# ------------------------------
# Main plotting loop
# ------------------------------
for A_p, Z_p, proj, A_t, Z_t, targ in reactions:
    plt.figure(figsize=(10, 5))

    # Filter experimental data
    subset = df[
        (df["Projectile chemical formula"] == proj) &
        (df["Projectile mass number"] == A_p) &
        (df["Projectile atomic number"] == Z_p) &
        (df["Target chemical formula"] == targ) &
        (df["Target mass number"] == A_t) &
        (df["Target atomic number"] == Z_t) &
        (df["Cross section type"] == "reaction")
    ]

    if subset.empty:
        print(f"No experimental data found for {A_p}{proj} + {A_t}{targ}")
        plt.close()
        continue

    # Energy range from 1 MeV/u up to 1.5x max experimental energy
    maxE = subset["Projectile kinetic energy (MeV/u)"].max()
    K_E_range = np.linspace(0, maxE * 50, 5000)

    # Calculate model cross sections (barns)
    sigma_kox_b = calculate_kox_sigma_b(A_p, Z_p, A_t, Z_t, K_E_range)
    sigma_shen_orig_c_b = calculate_shen_sigma_b(A_p, Z_p, A_t, Z_t, K_E_range, get_c_kox_original)
    sigma_shen_kox_shen_c_b = calculate_shen_sigma_b(A_p, Z_p, A_t, Z_t, K_E_range, get_c_kox_shen)

    # Tripathi original & optimized
    sigma_tripathi_orig_b = calculate_tripathi_sigma_b(A_p, Z_p, A_t, Z_t, K_E_range, params_tripathi_orig)
    sigma_tripathi_opt_b = calculate_tripathi_sigma_b(A_p, Z_p, A_t, Z_t, K_E_range, params_tripathi_opt)

    # Plot experimental data
    plt.scatter(
        subset["Projectile kinetic energy (MeV/u)"],
        subset["Cross section (b)"],
        label=f"Exp data: {A_p}{proj}+{A_t}{targ}", alpha=0.7, s=50
    )

    # Plot models
    plt.plot(K_E_range, sigma_kox_b, color="red", linestyle="--", linewidth=2, label=f"Kox")
    plt.plot(K_E_range, sigma_shen_orig_c_b, color="blue", linestyle="-", linewidth=1.8, label=f"Shen (c-original)")
    plt.plot(K_E_range, sigma_shen_kox_shen_c_b, color="green", linestyle="-.", linewidth=1.8, label=f"Kox-Shen")
    plt.plot(K_E_range, sigma_tripathi_orig_b, color="magenta", linestyle="--", linewidth=1.6, label=f"Tripathi orig")
    plt.plot(K_E_range, sigma_tripathi_opt_b, color="black", linestyle="-", linewidth=2.0, label=f"Tripathi opt")

    plt.xscale("log")
    plt.xlabel("Projectile kinetic energy (MeV/u)", fontsize=12)
    plt.ylabel("Cross section (b)", fontsize=12)
    plt.title(f"Total Reaction Cross Sections: {A_p}{proj} + {A_t}{targ}", fontsize=14)
    plt.legend(fontsize=9)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.ylim(bottom=0)
    plt.tight_layout()
    plt.show()