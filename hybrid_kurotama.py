import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# --- Constants ---
# All units are typically in MeV, fm, or dimensionless unless specified otherwise
R0_FM = 1.1  # fm, nucleon radius for Tripathi models [13-16]
D_FERMI = 1.0  # MeV/u, parameter for Fermi functions in Hybrid Kurotama [previous turns]
ALPHA_NEUTRON_EXCESS = 0.91 # Multiplication factor for neutron excess parameter [previous turns]

# Atomic Mass Unit in MeV/c^2 (approximate) - not directly from sources but standard physics constant
U_AMU_MEV = 931.494

# --- Helper Functions ---

def get_e_cm(A_p, A_t, K_E_per_nucleon):
    return (K_E_per_nucleon * A_p * A_t) / (A_p + A_t)

def get_nuclear_radius(A_i, Z_i, r0=R0_FM, method='Wilson'):
    if method == 'Wilson':
        rrms_i = 0.84 * (A_i**(1/3)) + 0.55
        ri = 1.29 * rrms_i
    return ri

def get_coulomb_barrier(A_p, Z_p, A_t, Z_t, K_E_per_nucleon):
    r_p = get_nuclear_radius(A_p, Z_p, method='Wilson')
    r_t = get_nuclear_radius(A_t, Z_t, method='Wilson')
    
    B_coulomb = (1.44 * Z_p * Z_t) / (r_p + r_t)
    return B_coulomb

def get_mass_asymmetry_term_S(A_p, A_t):
    """
    Calculate the mass asymmetry term S for Tripathi deltaE.
    """
    return (A_p**(1/3) * A_t**(1/3)) / (A_p**(1/3) + A_t**(1/3))

def get_transparency_pauli_blocking_CE(E_proj_per_nucleon, A_t, projectile_Z):
    D = 2.05 
    T1 = 40  

    if projectile_Z == 1: # Proton projectile
        if A_t == 3: # 1H + 3He
            T1 = 58; D = 1.70 # From Tripathi99 Table 1 [21-23]
        elif A_t == 4: # 1H + 4He
            T1 = 40; D = 2.05 # From Tripathi99 Table 1 [21-23]
        elif A_t == 6: # 1H + 6Li
            T1 = 40; D = 2.05 # From Tripathi99 Table 1 [21-23]
        elif A_t == 7: # 1H + 7Li
            T1 = 37; D = 2.15 # From Tripathi99 Table 1 [21-23]
        elif A_t > 7: # 1H + (AT > 7)
            T1 = 40; D = 2.05 # From Tripathi99 Table 1 [21-23]
    elif projectile_Z == 2 and A_t == 4: # 2H + 4He
        T1 = 23; D = 1.65 + 0.22 / (1 + np.exp((500 - E_proj_per_nucleon) / 200)) # From Tripathi99 Table 1 [21-24]
    elif projectile_Z == 2: # Deuteron projectile (for general 2H targets, other than 4He)
        pass

    if projectile_Z == 2 and A_t > 4: # Assuming 4He projectile, and target A > 4 (Tripathi96 context)
        D = 2.2 - 8.0e-3 * A_t + 1.8e-5 * A_t**2 - 0.3 / (1 + np.exp((120 - E_proj_per_nucleon) / 50)) # From [20]

    # Energy in MeV/u in the formula is 'E' [previous turns]
    E = E_proj_per_nucleon # Use E_proj_per_nucleon as E in the CE formula

    term1 = D * (1 + np.exp(-E / T1))
    
    # Avoid division by zero or negative energy issues for the cosine term
    # Replace the if-statement with np.where
    cos_term_val = np.where(
    E > 0,
    np.cos(0.229 * (E**0.453)) * np.exp(-E / 792),
    0.0
    )
    
    CE = term1 - 0.292 * cos_term_val
    
    return CE

def get_neutron_excess_term(A_p, Z_p, A_t, Z_t):
    """
    Calculate the neutron excess parameter term.
    alpha * (AT - 2ZT)Zp / (AT*Ap) [previous turns]
    """
    N_t = A_t - Z_t
    return ALPHA_NEUTRON_EXCESS * (N_t - Z_t) * Z_p / (A_t * A_p)

def calculate_tripathi96(K_E_per_nucleon, A_p, Z_p, A_t, Z_t):
    # Ensure K_E_per_nucleon is an array for element-wise operations
    if not isinstance(K_E_per_nucleon, np.ndarray):
        K_E_per_nucleon = np.array([K_E_per_nucleon])

    r0 = R0_FM # fm
    
    B = get_coulomb_barrier(A_p, Z_p, A_t, Z_t, K_E_per_nucleon) 

    Ecm = get_e_cm(A_p, A_t, K_E_per_nucleon)

    # δE term
    S = get_mass_asymmetry_term_S(A_p, A_t)
    CE = get_transparency_pauli_blocking_CE(K_E_per_nucleon, A_t, Z_p)
    neutron_excess_term = get_neutron_excess_term(A_p, Z_p, A_t, Z_t)
    
    # Full deltaE formula [previous turns]
    deltaE = 1.85 * S + (0.16 * S / (Ecm**(1/3))) - CE + neutron_excess_term
    deltaE = np.where(Ecm > 0.1, 1.85 * S + (0.16 * S / (Ecm**(1/3))) - CE + neutron_excess_term, 1.85 * S - CE + neutron_excess_term)

    # Multiplication factor f
    f = 1.0
    if A_p == 1 and A_t == 4 and Z_p == 1 and Z_t == 2: # 1H + 4He
        f = 27.0 # [13-16]
    elif A_p == 1 and A_t == 12 and Z_p == 1 and Z_t == 6: # 1H + 12C
        f = 3.5 # [13-16]

    # Calculate interaction radius term R_int_sq_term = (Ap^(1/3) + AT^(1/3) + δE)²
    interaction_radius_term_sq = (A_p**(1/3) + A_t**(1/3) + deltaE)**2

    # Calculate the cross section in fm^2
    sigma_fm2 = np.pi * r0**2 * interaction_radius_term_sq * (1 - B / Ecm) * f
    
    # Low-energy check: Set cross-section to zero if E_cm is below the barrier or if negative
    sigma_fm2 = np.where(Ecm <= B, 0.0, sigma_fm2)
    sigma_fm2 = np.maximum(0.0, sigma_fm2) # Ensure non-negative cross sections

    sigma_b = sigma_fm2 / 100
    
    return sigma_b


def calculate_tripathi99(K_E_per_nucleon, A_p, Z_p, A_t, Z_t):
    if not isinstance(K_E_per_nucleon, np.ndarray):
        K_E_per_nucleon = np.array([K_E_per_nucleon])

    r0 = R0_FM # fm
    
    # B is the Coulomb barrier.
    B = get_coulomb_barrier(A_p, Z_p, A_t, Z_t, K_E_per_nucleon)

    Ecm = get_e_cm(A_p, A_t, K_E_per_nucleon)

    # δE term
    S = get_mass_asymmetry_term_S(A_p, A_t)
    CE = get_transparency_pauli_blocking_CE(K_E_per_nucleon, A_t, Z_p)
    neutron_excess_term = get_neutron_excess_term(A_p, Z_p, A_t, Z_t)
    
    deltaE = np.where(Ecm > 0.1, 1.85 * S + (0.16 * S / (Ecm**(1/3))) - CE + neutron_excess_term, 1.85 * S - CE + neutron_excess_term)

    Rc = 1.0 # Default based on general form, but can be system-dependent.

    # Xm: Optical model multiplier. For most projectile ions except neutrons, Xm = 1 in PHITS [2, 27-29].
    Xm = 1.0 # Default value based on PHITS implementation for non-neutrons [2, 27-29]
    
    # Calculate interaction radius term R_int_sq_term = (Ap^(1/3) + AT^(1/3) + δE)²
    interaction_radius_term_sq = (A_p**(1/3) + A_t**(1/3) + deltaE)**2

    # Calculate the cross section in fm^2
    sigma_fm2 = np.pi * r0**2 * interaction_radius_term_sq * (1 - Rc * B / Ecm) * Xm
    
    # Low-energy check: Set cross-section to zero if E_cm is below the barrier or if negative
    sigma_fm2 = np.where(Ecm <= (Rc * B), 0.0, sigma_fm2) # Use Rc*B for barrier
    sigma_fm2 = np.maximum(0.0, sigma_fm2) # Ensure non-negative cross sections

    sigma_b = sigma_fm2 / 100
    
    return sigma_b

def calculate_hybrid_kurotama(K_E_per_nucleon, A_p, Z_p, A_t, Z_t):
    # Ensure K_E_per_nucleon is an array for element-wise operations
    if not isinstance(K_E_per_nucleon, np.ndarray):
        K_E_per_nucleon = np.array([K_E_per_nucleon])

    # Determine Ecut [previous turns]
    if (A_p == 4 and Z_p == 2) or (A_t == 4 and Z_t == 2): # if 4He is projectile or target
        Ecut = 400.0 # MeV/u
    else:
        Ecut = 115.0 # MeV/u

    # Fermi functions [previous turns]
    fcut1 = 1 / (1 + np.exp((K_E_per_nucleon - Ecut) / D_FERMI))
    fcut2 = 1 / (1 + np.exp((-K_E_per_nucleon + Ecut) / D_FERMI))

    if (A_p <= 4) or (A_t <= 4):
        sigma_tripathi_func = calculate_tripathi99
    else:
        sigma_tripathi_func = calculate_tripathi96
    
    sigma_tripathi_at_E = sigma_tripathi_func(K_E_per_nucleon, A_p, Z_p, A_t, Z_t)

    geometric_radius_p = 1.2 * (A_p**(1/3)) # fm - assumed constant geometric radius factor
    geometric_radius_t = 1.2 * (A_t**(1/3)) # fm - assumed constant geometric radius factor
    
    # Calculate the Black Sphere term at energy E
    sigma_bs_at_E = np.pi * (geometric_radius_p + geometric_radius_t)**2 / 100 # Convert fm^2 to barns

    sigma_tripathi_at_Ecut = sigma_tripathi_func(np.array([Ecut]), A_p, Z_p, A_t, Z_t)
    
    # Avoid division by zero if sigma_tripathi_at_Ecut is zero
    renormalization_factor = np.where(sigma_tripathi_at_Ecut > 1e-10, 
                                     sigma_bs_at_E / sigma_tripathi_at_Ecut,
                                     0.0)
    
    # Hybrid Kurotama formula
    sigma_hk = fcut1 * sigma_bs_at_E + fcut2 * sigma_tripathi_at_E * renormalization_factor
    
    return sigma_hk

# --- Main Plotting Script ---

def plot_reaction_cross_section(A_p, Z_p, proj_symbol, A_t, Z_t, targ_symbol, df_exp):
    """
    Plots the calculated Hybrid Kurotama cross section and experimental data.
    """
    plt.figure(figsize=(10, 6))

    # Filter experimental data
    subset = df_exp[
        (df_exp["Projectile chemical formula"] == proj_symbol) &
        (df_exp["Projectile mass number"] == A_p) &
        (df_exp["Projectile atomic number"] == Z_p) &
        (df_exp["Target chemical formula"] == targ_symbol) &
        (df_exp["Target mass number"] == A_t) &
        (df_exp["Target atomic number"] == Z_t) &
        (df_exp["Cross section type"] == "reaction")
    ]

    # Plot experimental data if available
    if not subset.empty:
        plt.scatter(
            subset["Projectile kinetic energy (MeV/u)"],
            subset["Cross section (b)"],
            label=f"Exp data: {A_p}{proj_symbol}+{A_t}{targ_symbol}",
            alpha=0.7,
            color='green'
        )
    else:
        print(f"No experimental data found for {A_p}{proj_symbol}+{A_t}{targ_symbol} in the provided file.")

    K_E_range = np.logspace(np.log10(1), np.log10(10000), 500) # From 1 MeV/u to 10 GeV/u approx

    # Calculate Hybrid Kurotama cross sections
    sigma_hk_model = calculate_hybrid_kurotama(K_E_range, A_p, Z_p, A_t, Z_t)

    if (A_p <= 4) or (A_t <= 4):
        sigma_tripathi_model = calculate_tripathi99(K_E_range, A_p, Z_p, A_t, Z_t)
        tripathi_label = "Tripathi99 model"
    else:
        sigma_tripathi_model = calculate_tripathi96(K_E_range, A_p, Z_p, A_t, Z_t)
        tripathi_label = "Tripathi96 model"

    plt.plot(
        K_E_range, sigma_hk_model, color="red", linestyle="-", linewidth=2,
        label=f"Hybrid Kurotama model: {A_p}{proj_symbol}+{A_t}{targ_symbol}"
    )
    plt.plot(
        K_E_range, sigma_tripathi_model, color="blue", linestyle="--", linewidth=1.5,
        label=f"{tripathi_label}: {A_p}{proj_symbol}+{A_t}{targ_symbol}"
    )

    plt.xscale("log")
    plt.yscale("log") # Cross sections often plotted on log scale [35-42]
    plt.xlabel("Projectile kinetic energy (MeV/u)")
    plt.ylabel("Cross section (b)")
    plt.title(f"Total Reaction Cross Sections: {A_p}{proj_symbol}+{A_t}{targ_symbol} (Exp vs Hybrid Kurotama)")
    plt.legend()
    plt.grid(True)
    plt.show()


try:
    file_name = r"D:\Azim Eham\Rashed Sir\Cross section\Total reaction cross-section database Whole_All.xlsx"
    df_experimental_data = pd.read_excel(file_name)
    # Convert experimental cross section from mb to b (1 b = 1000 mb) [10, 43-48]
    df_experimental_data["Cross section (b)"] = df_experimental_data["Cross section (mb)"] / 1000
except FileNotFoundError:
    print(f"Error: Experimental data file not found at {file_name}")
    print("Please update 'file_name' with the correct path to your Excel file.")
    df_experimental_data = pd.DataFrame() # Create an empty DataFrame to allow script to run


reactions_to_plot = [
    (20, 10, "Ne", 12, 6, "C"),
    (8, 5, "B", 12, 6, "C"),
    (8, 5, "B", 9, 4, "Be"),
    (8, 5, "B", 27, 13, "Al"),
    (7, 4, "Be", 12, 6, "C"),
    (7, 4, "Be", 9, 4, "Be"),
    (7, 4, "Be", 27, 13, "Al"),
    (3, 2, "He", 12, 6, "C"),
    (3, 2, "He", 9, 4, "Be"),
    (3, 2, "He", 16, 8, "O"),
    (3, 2, "He", 58, 28, "Ni"),
    (3, 2, "He", 60, 28, "Ni"),
    (3, 2, "He", 116, 50, "Sn"),
    (3, 2, "He", 120, 50, "Sn"),
    (3, 2, "He", 207, 82, "Pb"),
    (2, 1, "H", 12, 6, "C"),
    (2, 1, "H", 9, 4, "Be"),
    (2, 1, "H", 16, 8, "O"),
    (2, 1, "H", 40, 20, "Ca"),
    (2, 1, "H", 60, 28, "Ni"),
    (2, 1, "H", 58, 28, "Ni"),
    (2, 1, "H", 116, 50, "Sn"),
    (2, 1, "H", 120, 50, "Sn"),
    (2, 1, "H", 207, 82, "Pb"),
]

# 3. Loop through reactions and generate plots
for A_p, Z_p, proj_symbol, A_t, Z_t, targ_symbol in reactions_to_plot:
    if not df_experimental_data.empty:
        plot_reaction_cross_section(A_p, Z_p, proj_symbol, A_t, Z_t, targ_symbol, df_experimental_data)
    else:
        print(f"Skipping plot for {A_p}{proj_symbol}+{A_t}{targ_symbol} due to missing experimental data file.")
