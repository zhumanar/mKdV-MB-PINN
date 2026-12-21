# Exact Localized Waves and PINN-Based Parameter Discovery for the Focusing Complex mKdV–Maxwell–Bloch System

**Author:** K. R. Yesmakhanova  
**Affiliation:** Department of Mathematical and Computer Modeling, L.N. Gumilyov Eurasian National University, Astana 010008, Kazakhstan  

---

## Overview

This repository contains the supplementary computational scripts, high-precision analytical verification routines, trained Physics-Informed Neural Network (PINN) checkpoints, and figure-generation code accompanying the manuscript *"Exact localized waves and PINN-based parameter discovery for the focusing complex mKdV–Maxwell–Bloch system"*.

## Repository Structure

```text
├── figures/                  # Generated publication figures (Figure 1 – Figure 7)
├── supplementary/            # Analytical verification, PINN training, and plotting scripts
│   ├── exact_fields.py       # Exact Darboux, confluent double-pole, breather, and rational solutions
│   ├── verify_exact.py       # 45-digit mpmath residual checks for PDEs and material invariants
│   ├── verify_formula_equivalence.py # Equivalence checks between closed-form and matrix expressions
│   ├── verify_rogue.wl       # Wolfram Language symbolic verification of the rational solution
│   ├── train_pinn.py         # PINN training script (Adam + L-BFGS) for detuning identification
│   ├── check_pinn.py         # Diagnostic evaluation on held-out grids and residuals
│   ├── make_figures.py       # Reproduces all 7 figures in the manuscript
│   ├── pinn_*.pt             # Saved PyTorch checkpoints (0%, 1%, and 3% noise levels)
│   ├── pinn_*.json           # Machine-readable training histories, errors, and diagnostics
│   ├── exact_validation.json # High-precision numerical verification outputs
│   └── requirements.txt      # Python dependencies
└── README.md
```

## Installation & Usage

1. **Create and activate a virtual environment:**
   ```bash
   cd supplementary
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Verify exact analytical solutions (45-digit precision):**
   ```bash
   python verify_exact.py
   ```

3. **Reproduce PINN training (optional, pre-trained `.pt` checkpoints are included):**
   ```bash
   python train_pinn.py
   ```

4. **Generate all manuscript figures:**
   ```bash
   python make_figures.py
   ```
