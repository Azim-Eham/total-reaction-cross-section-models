# Total Reaction Cross Section Project

This project implements and compares various theoretical models for calculating total reaction cross sections of nuclear reactions, validated against experimental data.

## Overview

The total reaction cross section (σ_R) is a fundamental quantity in nuclear physics that describes the probability of a nuclear reaction occurring. This project provides Python implementations of several established models and compares their predictions with experimental measurements.

## Models Implemented

### 1. Kox Model (`kox.py`)
- Implements the Kox parameterization for total reaction cross sections
- Uses energy-dependent transparency parameter and neutron excess corrections
- Constants: r₀ = 1.1 fm, r_c = 1.3 fm, a = 1.85

### 2. Shen Model (`shen.py`)
- Based on the Shen parameterization with modified radii formulas
- Uses specific Coulomb barrier calculation with radius parameters
- Modified neutron excess term (α = 1 instead of 5 in Kox)

### 3. Kox-Shen Model (`kox_shen.py`)
- Hybrid approach combining Kox transparency parameter with Shen formalism
- Energy-dependent corrections for low and high energy regimes
- Improved Coulomb barrier calculation

### 4. Tripathi Unified Model (`tripathi.py`)
- Comprehensive implementation of all models in a single script
- Includes both Original and Optimized Tripathi99 parameters
- Kox, Shen, and Kox-Shen models included
- Generates comparison plot for 4He + 12C reaction system
- Features Wilson nuclear radius parameterization
- Detailed parameter tables from Tripathi99

### 5. Hybrid Kurotama Model (`hybrid_kurotama.py`)
- Combines Tripathi96 and Tripathi99 models with black sphere approximation
- Uses Fermi functions for energy-dependent transitions
- Includes Wilson nuclear radius parameterization
- Supports multiple projectile-target systems

### 6. Model Comparison (`compare_all.py`)
- Compares all models (Kox, Shen, Kox-Shen, Tripathi original & optimized)
- Generates comparative plots for specific reaction systems
- Includes experimental data overlay

## Features

- **Multiple Model Support**: Implements 6 different theoretical approaches
- **Experimental Data Integration**: Reads from Excel database for validation
- **Comprehensive Plotting**: Generates publication-quality comparison plots
- **Flexible Input**: Supports various projectile-target combinations
- **Unit Conversion**: Handles mb to barn conversions automatically

## Requirements

```
matplotlib
pandas
numpy
openpyxl  # For Excel file reading
```

## Installation

```bash
pip install matplotlib pandas numpy openpyxl
```

## Data Structure

The experimental data is stored in `Total reaction cross-section database Whole_All.xlsx` with the following columns:

- Projectile chemical formula (e.g., "He", "H", "Ne")
- Projectile mass number (A_p)
- Projectile atomic number (Z_p)
- Target chemical formula (e.g., "C", "Be", "Pb")
- Target mass number (A_t)
- Target atomic number (Z_t)
- Projectile kinetic energy (MeV/u)
- Cross section (mb)
- Cross section type ("reaction")

## Usage

### Running Individual Models

```bash
# Run Kox model
python kox.py

# Run Shen model
python shen.py

# Run Kox-Shen model
python kox_shen.py

# Run Tripathi unified model (all models comparison)
python tripathi.py

# Run Hybrid Kurotama model
python hybrid_kurotama.py

# Compare all models with experimental data
python compare_all.py
```

### Modifying Reactions

Each script contains a `reactions` list that defines the projectile-target systems to analyze. To add or modify reactions:

```python
reactions = [
    (A_p, Z_p, "ProjectileSymbol", A_t, Z_t, "TargetSymbol"),
    # Example:
    (3, 2, "He", 12, 6, "C"),  # 3He + 12C
    (2, 1, "H", 207, 82, "Pb"),  # 2H + 207Pb
]
```

## Key Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| r₀ | 1.1 fm | Nuclear radius parameter |
| r_c | 1.3 fm | Coulomb radius parameter |
| a | 1.85 | Surface parameter |
| α_NE | 0.91 | Neutron excess factor |
| FM_SQ_TO_B | 0.01 | fm² to barns conversion |

## Physics Background

### Cross Section Calculation

The general form for total reaction cross section is:

σ_R = π × R_int² × (1 - B/E_cm)

Where:
- R_int = interaction radius
- B = Coulomb barrier
- E_cm = center-of-mass energy

### Energy Conversion

Lab energy per nucleon to center-of-mass energy:

E_cm = (A_t / (A_p + A_t)) × A_p × K_E

Where K_E is the projectile kinetic energy in MeV/u.

### Transparency Parameter

The energy-dependent transparency parameter c(K_E) accounts for:
- Low-energy regime: c ∝ (log₁₀(K_E))³
- High-energy regime: c ∝ 1/(log₁₀(K_E))⁵

## Output

Each script generates matplotlib plots showing:
- Experimental data points (scatter plot)
- Model predictions (line plots)
- Logarithmic energy scale
- Cross section in barns

## References

1. Kox, S. et al. "Global anomaly in the total reaction cross sections for 12C-induced reactions." *Physical Review C* 35.4 (1987): 1701.
2. Shen, W. et al. "Parameterization of the total reaction cross section for heavy-ion collisions." *Physical Review C* 52.1 (1995): 264.
3. Tripathi, R.K. et al. "Universal parameterization for absorption cross sections." *Nuclear Instruments and Methods in Physics Research B* 117 (1996): 347-350.
4. Tripathi, R.K. et al. "Accurate universal parameterization for absorption cross sections." *Nuclear Instruments and Methods in Physics Research B* 155 (1999): 70-73.
5. Wilson, J.W. et al. "Heavy fragment reaction cross sections." *NASA Technical Paper* 3243 (1992).

## License

This project is for academic and research purposes.

## Authors

- Azim Eham
- Under supervision of Dr. Quazi Muhammad Rashed-Nizam

