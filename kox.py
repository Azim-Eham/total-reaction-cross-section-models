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
]

# --- Constants ---
r_c = 1.3     # fm (Coulomb radius parameter)
r_0 = 1.1e-15     # m (nuclear radius parameter)
e2 = 1.44     # MeV·m (Coulomb constant, converted from MeV·fm)
a = 1.85          # Kox surface parameter

for A_p, Z_p, proj, A_t, Z_t, targ in reactions:

    plt.figure(figsize=(10, 5))
    # Subset experimental data
    subset = df[
        (df["Projectile chemical formula"] == proj) &
        (df["Projectile mass number"] == A_p) &
        (df["Projectile atomic number"] == Z_p) &
        (df["Target chemical formula"] == targ) &
        (df["Target mass number"] == A_t) &
        (df["Target atomic number"] == Z_t) &
        (df["Cross section type"]== "reaction")
    ]
    
    if subset.empty:
        print(f"No data found for {A_p}{proj} + {A_t}{targ}")
        continue
    K_E = np.linspace(
        0,
        subset["Projectile kinetic energy (MeV/u)"].max() * 1.5,
        100
    )


B_c = (Z_p * Z_t)/(r_c * (A_p**(1/3) + A_t**(1/3)))
def get_E_cm_from_E_kin(A_p, A_t, K_E):
    """Convert lab energy per nucleon to c.m. energy (MeV)"""
    E_lab_total = A_p * np.asarray(K_E)  # total lab energy of projectile
    return (A_t / (A_p + A_t)) * E_lab_total

# def get_D(A_p, A_t, Z_p, Z_t, K_E):
#     """Neutron excess correction term"""
#     return np.where(
#         np.asarray(K_E) > 200,
#         0,
#         ((5 * Z_p * (A_t -Z_t)) / A_p)
#     )

def get_D(A_p, A_t, Z_p, Z_t, K_E):
    """Neutron excess correction term"""
    return ((5 * Z_p * (A_t - (2 * Z_t))) / (A_p * A_t))

def get_c(K_E):
    """Energy-dependent transparency parameter c"""
    x = np.log10(np.asarray(K_E))  # log10(Ekin), Ekin in MeV/u
    return np.where(
        x < 1.5,
        ((-10 / (1.5**5)) + 2) * (x/1.5)**3,
        (-10 / (x**5)) + 2.0
    )
E_cm = get_E_cm_from_E_kin(A_p, A_t, K_E)
c = get_c(K_E)
D = get_D(A_p, A_t, Z_p, Z_t, K_E)
R_vol = r_0 * (A_p**(1/3) + A_t**(1/3))
R_surf = r_0 * (a * (A_p**(1/3) * A_t**(1/3)) / (A_p**(1/3) + A_t**(1/3)) - c) + (D * r_0)
R_int = R_vol + R_surf

sigma = np.pi * R_int**2 * np.maximum(0, 1 - B_c / E_cm) 
sigma_b = sigma / 1e-28

plt.scatter(
        subset["Projectile kinetic energy (MeV/u)"], 
        subset["Cross section (b)"],
        label=f"Exp data: {A_p}{proj}+{A_t}{targ}", alpha=0.7)
    
plt.plot(
        K_E, sigma_b, color="red", linestyle="--", linewidth=2,
        label=f"Kox model: {A_p}{proj}+{A_t}{targ}"
    )

plt.xscale("log")
plt.xlabel("Projectile kinetic energy (MeV/u)")
plt.ylabel("Cross section (b)")
plt.title("Total Reaction Cross Sections: Experiment vs Kox Model")
plt.legend()
plt.show()
