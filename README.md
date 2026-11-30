# Differentiable Divergent-Beam Transport and Fluence Fitting

This repository contains a research prototype for divergent-beam transport on BEV coordinate to PVCS(Patient Volume Coordinate System), its discrete adjoint followed by forward and backward investigation, and constrained fluence fitting. The work is organized as a sequence of numerical modeling and verification studies. It is **not** a commissioned dose engine and its dose outputs are not calibrated in Gy.

## Project map

- [`Geometry/`](Geometry/Geometry%20Settings.md): BEV/patient coordinate maps, synthetic phantom utilities, anatomical axis convention, and geometry figures.
- [`TMR Transport/`](TMR%20Transport/Methods.md): a TMR-table-driven forward surrogate, water and layered-phantom studies, and BEV/radial sampling comparisons.
- [`Discrete Adjoint/`](Discrete%20Adjoint/Methods.md): implementation of the transpose of the discretized forward operator and comparisons against autograd and explicit sparse matrices.
- [`Fluence Fitting/`](Fluence%20Fitting/README.md): nonnegative full-grid fluence fitting, including full-batch SGD with or without momontum and projected FISTA experiments.
- [`Figures/`](Figures): verifiction results and dose distributions.
- [`Manuscript_Outline.md`](Manuscript_Outline.md): manuscript outline, current evidence, limitations, and writing plan.

## Main Geometry setup

The primary transport examples use a 256³ patient grid at 1 mm spacing, an 850 mm source-to-axis distance, and a 64×64 BEV grid with 5 mm transverse spacing over ±160 mm. Transport uses density sampling, cumulative water-equivalent depth, a piecewise-linear lookup in a supplied 6X response table, and resampling to patient-grid centers. A multi-layer phantom is synthetic and FCBB-inspired; its layer values are Codex choices rather than measured tissue parameters.

The discrete operator is written (B_h=R_hT_h), where (T_h) performs BEV/radial transport and (R_h) resamples to the patient grid. The discrete adjoint applies (B_h^T=T_h^TR_h^T). Current optimization demonstrations use three synthetic coplanar beams at 0°, 120°, and 240° in the LR–SI plane; these are not a clinically selected beam arrangement.

## Current evidence and important limits

- Forward BEV/resampling outputs have been compared against an independently evaluated direct formula for the **same surrogate**. The reported relative volume-weighted L2 differences include 3.8697% for cone fluence in water and 15.9472% for the radially modulated case. These are discretization comparisons, not validation against measured dose.
- For constant and smooth signed patient sensitivity fields, manual transpose, PyTorch autograd, and explicit sparse-matrix transpose agree to floating-point precision on the full grid. The documented relative L2 differences are approximately (10^{-16}).
- A three-beam projected-FISTA example reduced the objective from 108.6564 to 1.49644 in 250 iterations. The target mean reached 4.4889 for a 4.5 relative-surrogate prescription; non-target RMS decreased from 3.2202 to 0.3737. These results are conditional on the stated synthetic geometry, objective weights, and surrogate scale.
- The response table's provenance and measurement/export conventions have not all been independently confirmed. No absolute dose calibration, lateral-scatter convolution, clinical anatomy, or independent physical-dose validation is included.

See [`Manuscript_Outline.md`](Manuscript_Outline.md) for the detailed methods/results outline and claims that still need confirmation.

## Reproduction

Use Python with NumPy, SciPy, Matplotlib, and PyTorch installed. The exact environment/version record is not yet frozen; a pinned environment file is a planned reproducibility task.

```bash
cd "TMR Transport"
python run_transport.py

cd "../Discrete Adjoint"
python run_adjoint.py --bev-size 64

cd "../Fluence Fitting"
python run_fluence_fitting.py --beam-setup coplanar3 --initial-fluence uniform \
  --fluence-amplitude 2 --target-dose 4.5 --alpha-non-target 20 \
  --iterations 250 --optimizer fista
```

The TMR transport run requires the lab-supplied binary table files in `TMR Transport/data/`. They are intentionally excluded from this public repository pending confirmation that redistribution is permitted. See [`TMR Transport/data/README.md`](TMR%20Transport/data/README.md). Generated arrays (`.npz`) are also excluded because they are large derived artifacts; reports, selected figures, and CSV/JSON summaries remain available where included.

## Status

This is an active research codebase. Values and figures should be interpreted together with the assumptions in the corresponding methods and results reports. The manuscript outline distinguishes completed evidence from proposed follow-up work.
