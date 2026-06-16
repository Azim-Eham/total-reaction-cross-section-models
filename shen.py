import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# --- Read the Excel file ---
file_name = r"D:\Azim Eham\Rashed Sir\Cross section\Total reaction cross-section database Whole_All.xlsx"
df = pd.read_excel(file_name)

# Convert experimental cross section from mb to b (1 b = 1000 mb)
df["Cross section (b)"] = df["Cross section (mb)"] / 1000

# --- Reactions to analyze ---
# (A_p, Z_p, "Projectile", A_t, Z_t, "Target")
reactions = [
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

# --- Shen Model Functions ---

def get_shen_coulomb_barrier(A_p, Z_p, A_t, Z_t):
    """
    Calculates the Coulomb barrier B (in MeV) for the Shen model.
    This formula uses specific radii calculations for the target (T) and projectile (p).
    B = 1.44 * Z_p * Z_t / (R_T + R_p + 3.2 - (b * R_T * R_p / (R_T + R_p)))
    where Ri = 1.12 * A_i^(1/3) - 0.94 * A_i^(-1/3) and b = 1.
    """
    # Calculate radii for projectile (p) and target (T) as per equation (10)
    R_p = (1.12 * (A_p**(1/3))) - (0.94 * (A_p**(-1/3)))
    R_t = (1.12 * (A_t**(1/3))) - (0.94 * (A_t**(-1/3)))
    
    b = 1.0
    
    # Calculate B using equation (9)
    first_term = (1.44 * Z_p * Z_t) / (R_t + R_p + 3.2)
    second_term = (b * R_t * R_p) / (R_t + R_p)
    B = first_term - second_term
    return B

def get_E_cm_from_E_kin(A_p, A_t, K_E):
    """
    Convert lab energy per nucleon (MeV/u) to total c.m. energy (MeV).
    This function uses the approximate formula from the source.
    """
    E_lab_total = A_p * np.asarray(K_E)
    return (A_t / (A_p + A_t)) * E_lab_total

def get_D_shen(A_p, A_t, Z_p, Z_t):
    """
    Neutron excess correction term for the Shen model.
    The source notes that for the Shen model, the multiplication factor alpha
    is changed from 5 (in Kox) to 1.
    """
    # Using alpha = 1 as recommended for Shen model
    return ((1 * Z_p * (A_t - (2 * Z_t))) / (A_p * A_t))

def get_c(K_E):
    """
    Energy-dependent transparency parameter c.
    The source states that the same functional form for c used in Geant4 for Kox
    was also used for the Shen implementation [7, 8].
    """
    x = np.log10(np.asarray(K_E))  # log10(Ekin), Ekin in MeV/u
    return np.where(
        x < 1.5,
        ((-10 / (1.5**5)) + 2) * (x/1.5)**3,
        (-10 / (x**5)) + 2.0
    )

# --- Main Loop to Plot Reactions ---
for A_p, Z_p, proj, A_t, Z_t, targ in reactions:
    plt.figure(figsize=(10, 5))

    # --- Filter Experimental Data ---
    subset = df[
        (df["Projectile chemical formula"] == proj) &
        (df["Projectile mass number"] == A_p) &
        (df["Projectile atomic number"] == Z_p) &
        (df["Target chemical formula"] == targ) &
        (df["Target mass number"] == A_t) &
        (df["Target atomic number"] == Z_t) &
        (df["Cross section type"] == "reaction") # Include mass-changing cross sections [16]
    ]

    if subset.empty:
        print(f"No experimental data found for {A_p}{proj} + {A_t}{targ}")
        continue

    # --- Generate Energy Range for Model Calculation ---
    K_E_range = np.linspace(
        1, # Start from a small non-zero value to avoid division by zero
        subset["Projectile kinetic energy (MeV/u)"].max() * 1.5,
        200
    )
    
    # --- Shen Model Calculation ---
    # Constants
    r_0 = 1.1e-15 # meters [17]
    a = 1.85      # Kox/Shen surface parameter

    # 1. Calculate energy-independent terms
    B_c = get_shen_coulomb_barrier(A_p, Z_p, A_t, Z_t)
    D = get_D_shen(A_p, A_t, Z_p, Z_t)

    # 2. Calculate energy-dependent terms
    c = get_c(K_E_range)
    E_cm = get_E_cm_from_E_kin(A_p, A_t, K_E_range)

    # 3. Calculate interaction radius R_int
    # The source notes for Kox that D should also be multiplied by r_0 [17].
    # This is critical for units to be consistent, as we discussed.
    R_surf_term = (a * (A_p**(1/3) * A_t**(1/3)) / (A_p**(1/3) + A_t**(1/3))) - c + D
    R_int = r_0 * (A_p**(1/3) + A_t**(1/3) + R_surf_term)
    R_shen = R_int + ((0.176 * (E_cm**(-1/3) * ((A_p**(1/3) * A_t**(1/3)) / (A_p**(1/3) + A_t**(1/3))))) * r_0)
    # 4. Calculate total reaction cross-section using Shen's formula structure [6]
    # np.maximum(0, ...) applies the low-energy check [6]
    sigma = np.pi * R_shen**2 * np.maximum(0, 1 - B_c / E_cm)

    # Convert from m^2 to barns (b)
    sigma_b = sigma / 1e-28

    # --- Plotting ---
    plt.scatter(
        subset["Projectile kinetic energy (MeV/u)"],
        subset["Cross section (b)"],
        label=f"Exp data: {A_p}{proj}+{A_t}{targ}", alpha=0.7
    )

    plt.plot(
        K_E_range, sigma_b, color="green", linestyle="--", linewidth=2,
        label=f"Shen model: {A_p}{proj}+{A_t}{targ}"
    )

    plt.xscale("log")
    plt.xlabel("Projectile kinetic energy (MeV/u)")
    plt.ylabel("Cross section (b)")
    plt.title("Total Reaction Cross Sections: Experiment vs Shen Model")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.ylim(bottom=0)
    plt.show()