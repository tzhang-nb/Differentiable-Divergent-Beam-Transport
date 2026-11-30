# Differentiable Divergent-Beam Transport and Fluence Fitting

This repository contains a research prototype for mapping beam-eye-view (BEV) coordinates into a patient-volume coordinate system (PVCS), investigating the forward model and its discrete adjoint, and performing constrained fluence fitting. It is **not** a commissioned dose engine or treatment-planning system: the dose-like outputs are relative surrogate values, are not calibrated in Gy, and have not been validated against independent measured dose.

## Research background

Intensity-modulated radiotherapy (IMRT) planning adjusts the fluence delivered by each beam so that the resulting three-dimensional dose better matches a prescription in the target while limiting dose elsewhere. This creates a repeated forward-modeling problem: for a candidate set of beam fluences, calculate the patient dose, measure its mismatch with the planning objective, and update the fluences. Gradient-based optimization can make these updates efficiently, but it depends on computing derivatives of the discrete dose calculation with respect to the BEV fluence coefficients. IMRT optimization and broad-beam dose-calculation methods provide the broader context for this work ([Bortfeld, 2006](https://doi.org/10.1088/0031-9155/51/13/R21); [Lu, 2010](https://doi.org/10.1088/0031-9155/55/23/002)).

For a divergent beam, BEV coordinates and patient coordinates are related by finite-source geometry, so transport and resampling must account for how rays spread through the patient grid. A backward operation used to compute fluence sensitivities should be the exact discrete transpose of the implemented forward operator; a separately approximated continuous backprojection need not produce the same gradient. This repository therefore builds a TMR-based BEV-to-patient-grid dose surrogate, checks its manual discrete transpose against automatic differentiation and an explicitly assembled matrix, and then uses the verified operator in an initial constrained multi-beam fluence-fitting study. The current studies emphasize numerical consistency and optimization behavior on synthetic phantoms, rather than clinical dose accuracy.

## Project map

- [`Geometry/`](Geometry/Geometry%20Settings.md): patient/BEV coordinate maps, phantom and mask definitions, geometry checks, and figures.
- [`TMR Transport/`](TMR%20Transport/Methods.md): TMR-table-driven forward model, water and layered-slab calculations, and BEV/radial sampling studies.
- [`Discrete Adjoint/`](Discrete%20Adjoint/Methods.md): manual transpose of the discrete forward operator, compared with PyTorch autograd and an explicit sparse matrix.
- [`Fluence Fitting/`](Fluence%20Fitting/README.md): full-grid nonnegative fluence fitting, including full-batch SGD with or without momentum and projected-FISTA experiments.
- [`Figures/`](Figures): geometry diagrams, verification results, and dose distributions.
- [`Manuscript_Outline.md`](Manuscript_Outline.md): manuscript structure, recorded evidence, limitations, and remaining citation checks.

## Main geometry setup

### Patient coordinate system and beam geometry

The project uses a Cartesian patient-volume coordinate system (PVCS) with isocenter at the origin:

| Patient direction | Project axis | Positive direction |
|---|---|---|
| Left–right (LR) | `x` | Patient left |
| Anterior–posterior (AP) | `y` | Posterior |
| Superior–inferior (SI) | `z` | Superior, toward the head |

Thus, the AP axis is `y`, LR axis is `x`, and SI axis is `z`. These are the project's anatomical axis conventions; they do not by themselves specify clinical gantry angles. Patient arrays are stored in `[z, y, x]` order, while coordinate vectors are expressed as `(x, y, z)`.

The main patient volume is a 256 mm cube with 1 mm isotropic spacing: 256³ voxel centers spanning physical edges [-128, 128) mm. The standard single-beam reference setup uses SAD = 850 mm and a reference plane at isocenter. The primary BEV sampling has 64 × 64 transverse cell centers over `u, v ∈ [-160, 160] mm` (5 mm spacing), and 350 radial centers over 700–1050 mm (1 mm spacing). The transverse/radial sampling values are numerical choices for this study, not clinical prescriptions.

For the three-beam fitting demonstration, three synthetic coplanar beam axes are rotated about the AP (`y`) axis at 0°, 120°, and 240°, so the axes lie in the LR–SI (`x`–`z`) plane. This equal-angle geometry is an algorithmic example, not a standard clinical beam arrangement.

### Two primary phantom configurations

Both primary phantoms use the same 256 mm cube, 1 mm patient-grid spacing, and SAD = 850 mm:

1. **Homogeneous water phantom:** relative density is 1 throughout the volume.
2. **Layered slab phantom:** material layers are stacked along `z` and extend across the full transverse `x`–`y` cross-section. The sequence is A–M–B–M–L–M–B–A–B–M–A, with Codex-selected illustrative water-relative coefficients of 0.95 (adipose-like A), 1.00 (muscle-like M), 1.60 (bone-like B), and 0.30 (lung-like L). Layer thicknesses are recorded in [`layers.csv`](TMR%20Transport/results/lab_6x/layers.csv). These labels and coefficients are synthetic test settings, not calibrated tissue compositions or patient CT values. A smaller 100 mm water/slab fixture is retained for lightweight analytic checks.

### Target and OAR-like masks

The geometry module defines 3D spherical Boolean masks by testing voxel-center coordinates `(x, y, z)` in the PVCS:

- **Illustrative target:** $x^2+y^2+(z-15)^2\le15^2$ mm² (center (0, 0, 15) mm, radius 15 mm).
- **Illustrative avoidance/OAR-like region:** $(x-25)^2+y^2+(z-5)^2\le8^2$ mm² (center (25, 0, 5) mm, radius 8 mm).

These masks are geometric labels only. They do not change phantom density and are not clinical contours. The present fluence-fitting objective assigns the target its target prescription and treats all voxels outside the target—including the avoidance sphere—as non-target voxels; the avoidance mask does **not** yet have its own separate OAR weight or dose constraint.

### Which phantom is used in each study?

| Study | Phantom/input | What is evaluated |
|---|---|---|
| Forward transport | Both homogeneous water and layered slab | TMR-based dose surrogate, compared with a direct evaluation of the same surrogate |
| BEV sampling study | Water phantom; cone and radially modulated fluence inputs | Effect of transverse BEV resolution on dose/profile differences |
| Primary discrete-transpose verification | Full 256³ homogeneous water; cone input; BEV 64² | Manual `B_h^T y` versus autograd and explicit sparse-matrix transpose, for constant and smooth signed sensitivity fields `y` |
| Supplementary transpose checks | Small water and slab fixtures | Matrix assembly and derivative checks |
| Fluence fitting | Full 256³ homogeneous water; three synthetic coplanar beams | Joint nonnegative optimization of three BEV fluence maps against the summed dose |

The optimization and primary full-grid transpose verification are therefore water-phantom experiments. The layered phantom is used in forward-transport tests, not in those two main experiments.

## Forward model, transpose, and optimization

The discrete transport model is

$$
D_h = B_h f = R_hT_hf,
\qquad
B_h^T=T_h^TR_h^T.
$$

$T_h$ performs BEV/radial transport using density-dependent water-equivalent depth and a piecewise-linear lookup in the supplied 6X response table. $R_h$ resamples the transported field to patient-grid centers. The hand-coded transpose reverses these discrete operations: scatter-add through $R_h^T$, then accumulate radial contributions through $T_h^T$.

### BEV sampling-rate research

The project varied BEV transverse sampling while holding the patient grid, source geometry, TMR input, and other numerical choices fixed. Two different fluence inputs were studied: a smooth cone-shaped field and a radially modulated field. The metrics below compare the resampled model with direct evaluation of the **same surrogate**, not with independent physical dose.

For whole-volume dose comparisons on the 256³ grid, the reported relative volume-weighted L2 differences were:

| Fluence input | BEV grid | Transverse spacing | Relative L2 difference |
|---|---:|---:|---:|
| Cone | 16 × 16 | 20 mm | 8.14% |
| Cone | 32 × 32 | 10 mm | 5.51% |
| Cone | 64 × 64 | 5 mm | 3.87% |
| Radially modulated | 16 × 16 | 20 mm | 73.47% |
| Radially modulated | 32 × 32 | 10 mm | 43.17% |
| Radially modulated | 64 × 64 | 5 mm | 15.95% |

A second study sampled depth-dose and lateral profiles at 64², 128², and 256² BEV centers (5, 2.50, and 1.25 mm spacing). For the cone input, depth-profile relative L2 difference fell from 1.98% to 0.10%, while lateral-profile difference fell from 2.79% to 1.64%. For the radially modulated input, depth-profile difference fell from 26.76% to 0.54%, while lateral-profile difference fell from 17.80% to 6.42%. The profile results include the hard aperture edge and should not be confused with whole-volume errors. Detailed settings and data are in [`TRANSPORT_REPORT.md`](TMR%20Transport/results/lab_6x/TRANSPORT_REPORT.md) and the [profile-refinement report](TMR%20Transport/results/lab_6x/profile_BEV%20refinement/README.md).

### Discrete-transpose verification

On the full water phantom, the patient field has 16,777,216 samples and the BEV fluence map has 4,096 coefficients; the explicit operator therefore has shape 16,777,216 × 4,096. For both a constant field and a smooth signed nonuniform field `y`, the manual transpose agrees with PyTorch autograd and explicit sparse-matrix multiplication to floating-point precision (relative L2 differences around 10⁻¹⁶). This verifies numerical consistency of the discrete transpose for the tested cases; it is not a physical-dose validation.

### Fluence fitting

The current three-beam projected-FISTA example uses a uniform initial fluence amplitude of 2, a 4.50 relative-surrogate target prescription, α_T = 60, α_N = 20, and 250 iterations. The objective decreased from 108.66 to 1.50; target mean dose reached 4.49 and non-target RMS decreased from 3.22 to 0.37. Fluence is constrained to be nonnegative. These values describe an illustrative optimization on homogeneous water, not a calibrated clinical plan. Run details and figures are in [`Fluence Fitting/README.md`](Fluence%20Fitting/README.md).

## Reproduction

Use Python with NumPy, SciPy, Matplotlib, and PyTorch installed. The exact environment/version record is not yet frozen.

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

The TMR transport run requires the lab-supplied binary response-table files in `TMR Transport/data/`. They are excluded from this public repository pending confirmation that redistribution is permitted; see [`TMR Transport/data/README.md`](TMR%20Transport/data/README.md). Generated `.npz` arrays are excluded because of their size; reports, selected figures, and CSV/JSON summaries are included where available.

## References

1. Bortfeld T. IMRT: a review and preview. *Physics in Medicine & Biology*. 2006;51(13):R363–R379. [https://doi.org/10.1088/0031-9155/51/13/R21](https://doi.org/10.1088/0031-9155/51/13/R21)
2. Lu W. A non-voxel-based broad-beam (NVBB) framework for IMRT treatment planning. *Physics in Medicine & Biology*. 2010;55(23):7175–7210. [https://doi.org/10.1088/0031-9155/55/23/002](https://doi.org/10.1088/0031-9155/55/23/002)
3. Podgorsak EB, editor. *Radiation Oncology Physics: A Handbook for Teachers and Students*. Vienna: International Atomic Energy Agency; 2005. STI/PUB/1196. [IAEA handbook](https://www-pub.iaea.org/MTCD/Publications/PDF/Pub1196_web.pdf)
4. Baydin AG, Pearlmutter BA, Radul AA, Siskind JM. Automatic differentiation in machine learning: a survey. *Journal of Machine Learning Research*. 2018;18(153):1–43. [JMLR article](https://www.jmlr.org/papers/v18/17-468.html)
5. Dong Y, Hansen PC, Hochstenbach ME, Riis NAB. Fixing nonconvergence of algebraic iterative reconstruction with an unmatched backprojector. 2019. [arXiv:1902.04282](https://arxiv.org/abs/1902.04282)
6. Boyd S, Vandenberghe L. *Convex Optimization*. Cambridge University Press; 2004. [Free book](https://web.stanford.edu/~boyd/cvxbook/)
7. PyTorch contributors. [`torch.nn.functional.grid_sample`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.grid_sample.html). Official documentation.
8. PyTorch contributors. [Gradcheck mechanics](https://docs.pytorch.org/docs/stable/notes/gradcheck.html). Official documentation.
9. Lu W, Chen M. Fluence-convolution broad-beam (FCBB) dose calculation. *Physics in Medicine & Biology*. 2010;55(23):7211–7229. [https://doi.org/10.1088/0031-9155/55/23/003](https://doi.org/10.1088/0031-9155/55/23/003)

These references are the sources listed in the project brief. NVBB and FCBB provide methodological background; the project implements a narrower TMR-based surrogate and does not claim to reproduce the full clinical algorithms or their published accuracy.
