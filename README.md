# Differentiable Divergent-Beam Transport and Fluence Optimization

This repository contains a research prototype which formulates dose and parameter derivatives using continuous fields and beam's-eye-view (BEV) coordinates, then samples those fields into a patient volume coordinate system (PVCS) for computation, investigating the forward model and its discrete adjoint, and performing constrained fluence fitting. It is **not** a commissioned dose engine or TPS: the dose calculations are relative surrogate values, are not calibrated in Gy, and have not been validated against measured dose.

## Background 

Intensity-modulated radiotherapy (IMRT) planning adjusts the fluence delivered by each beam so that the resulting three-dimensional dose better matches a prescription in the target while limiting dose elsewhere. This creates a repeated forward-modeling problem: for a candidate set of beam fluences, calculate the patient dose, measure its mismatch with the planning objective, and update the fluences. Gradient-based optimization can make these updates efficiently, but it depends on computing derivatives of the discrete dose calculation with respect to the BEV fluence coefficients. IMRT optimization and broad-beam dose-calculation methods provide the broader context for this work ([Bortfeld, 2006](https://doi.org/10.1088/0031-9155/51/13/R21); [Lu, 2010](https://doi.org/10.1088/0031-9155/55/23/002)).

For a divergent beam, BEV coordinates and patient coordinates are related by finite-source geometry, so transport and resampling must account for how rays spread through the patient grid. A backward operation used to compute fluence sensitivities should be the exact discrete transpose of the implemented forward operator; a separately approximated continuous backprojection need not produce the same gradient. This repository therefore builds a TMR-based BEV-to-patient-grid dose surrogate, checks its manual discrete transpose against automatic differentiation and an explicitly assembled matrix, and then uses the verified operator in an initial constrained multi-beam fluence-fitting study. The current studies emphasize numerical consistency and optimization behavior on synthetic phantoms, rather than clinical dose accuracy.

## Project outline

- [`Geometry/`](Geometry/Geometry%20Settings.md): patient/BEV coordinate maps, phantom and mask definitions, geometry checks, and figures.
- [`TMR Transport/`](TMR%20Transport/Methods.md): TMR-driven forward model, water and layered-slab calculations, and BEV/radial sampling studies.
- [`Discrete Adjoint/`](Discrete%20Adjoint/Methods.md): manual transpose of the discrete forward operator, compared with PyTorch autograd and an explicit constructed matrix.
- [`Fluence Fitting/`](Fluence%20Fitting/README.md): full-grid nonnegative fluence optimization, including full-batch SGD with or without momentum and projected-FISTA experiments.
- [`Figures/`](Figures): geometry diagrams, verification results, and fluence fitting.
- [`Manuscript_Outline.md`](Manuscript_Outline.md): manuscript structure in markdown file.
- [`Manuscript.pdf`](Manuscript.pdf):manuscript final form.

## Main geometry settings

### Patient coordinate system and beam geometry

The project uses a Cartesian PVCS with isocenter at the origin:

| Patient direction | Project axis | Positive direction |
|---|---|---|
| Left–right (LR) | `x` | Patient left |
| Anterior–posterior (AP) | `y` | Posterior |
| Superior–inferior (SI) | `z` | Superior, toward the head |

Thus, the AP axis is `y`, LR axis is `x`, and SI axis is `z`. These are the project's anatomical axis conventions referenced by definition of Patient-based coordinate system in Eclipse. Patient arrays are stored in `[z, y, x]` order, while coordinate vectors are expressed as `(x, y, z)`.

The main patient volume is a 256 mm cube with 1 mm isotropic spacing: 256³ voxel centers spanning physical edges [-128, 128) mm. The standard single-beam reference setup uses SAD = 850 mm and a reference plane at isocenter. The primary BEV sampling has 64 × 64 transverse cell centers over `u, v ∈ [-160, 160] mm` (5 mm spacing), and 350 radial centers over 700–1050 mm (1 mm spacing). The transverse/radial sampling values are numerical choices for this study, not clinical prescriptions.

The fluence-fitting demonstration now uses four synthetic anatomical directions: AP, PA, left lateral, and right lateral. Their sources follow the project axes (`+x` = left, `+y` = posterior); these are illustrative source directions rather than clinical gantry-angle instructions.

### Two primary phantom configurations

Both primary phantoms use the same 256 mm cube, 1 mm PVCS spacing, and SAD = 850 mm:

1. **Homogeneous water phantom:** relative density is 1 throughout the volume.
2. **Layered slab phantom:** material layers are stacked along `z` and extend across the full transverse `x`–`y` cross-section. The sequence is A–M–B–M–L–M–B–A–B–M–A, with Codex-selected illustrative water-relative coefficients of 0.95 (adipose-like A), 1.00 (muscle-like M), 1.60 (bone-like B), and 0.30 (lung-like L). Layer thicknesses are recorded in [`layers.csv`](TMR%20Transport/results/lab_6x/layers.csv). These labels and coefficients are synthetic test settings, not calibrated tissue compositions or patient CT values. A smaller 100 mm water/slab fixture is retained for lightweight analytic checks.

### Target and OAR representation

The phantom carries one `uint8` structure-label volume with the same `[z,y,x]` dimensions as its density: 0 = normal tissue, 1 = target, and 2 = OAR. Boolean masks are derived from these labels, so the representation can extend to more structures without a separate binary volume for each. The default geometry masks remain synthetic spheres; fluence fitting uses a reproducible randomly lobulated target to demonstrate arbitrary target shape. The current objective treats all patient voxels outside the target as non-target; in current test the OAR label has no separate penalty because it's not considered.

### Which phantom is used in each study?

| Study | Phantom/Fluence input | What is evaluated |
|---|---|---|
| Forward transport | Water phantom and layered slab phantom | TMR-based dose surrogate, compared with a direct evaluation of the same surrogate |
| BEV sampling study | Water phantom; cone and radially modulated fluence inputs | Effect of transverse BEV resolution on dose/profile differences |
| Primary discrete-transpose verification | Water phantom; cone input; BEV 64² | Manual `B_h^T y` versus autograd and explicit sparse-matrix transpose, for constant and smooth signed sensitivity fields `y` |
| Supplementary transpose checks | Small water and slab fixtures | Matrix assembly and derivative checks |
| Fluence optimization | Water phantom; four AP/PA/lateral beams; target projected to each BEV plane | Joint optimization of target-supported BEV fluence maps against summed dose |

The optimization and primary full-grid transpose verification are therefore water-phantom experiments. The layered phantom is used in forward-transport tests, not in those two main experiments.

## Forward model, transpose, and dose optimization

The discrete transport model is

$$
D_h = B_h f = R_hT_hf,
\qquad
B_h^T=T_h^TR_h^T.
$$

$T_h$ performs BEV/radial transport using density-dependent water-equivalent depth and a piecewise-linear lookup in the supplied 6X response table. $R_h$ resamples the transported field to patient-grid centers. The hand-coded transpose reverses these discrete operations: scatter-add through $R_h^T$, then accumulate radial contributions through $T_h^T$.

### BEV sampling size research

The project varied BEV transverse sampling while holding the patient grid, source geometry, TMR input, and other numerical choices fixed. Two different fluence inputs were studied: a smooth cone-shaped field and a radially modulated field.

A second study sampled depth-dose and lateral profiles at 64², 128², and 256² BEV centers (5, 2.50, and 1.25 mm). For the cone input, depth-profile relative L2 difference fell from 1.98% to 0.10%, while lateral-profile difference fell from 2.79% to 1.64%. For the radially modulated input, depth-profile difference fell from 26.76% to 0.54%, while lateral-profile difference fell from 17.80% to 6.42%. The profile results include the hard aperture edge and should not be confused with whole-volume errors. Detailed settings and data are in [`TRANSPORT_REPORT.md`](TMR%20Transport/results/lab_6x/TRANSPORT_REPORT.md) and the [profile-refinement report](TMR%20Transport/results/lab_6x/profile_BEV%20refinement/README.md).

### Discrete-transpose verification

On the full water phantom, the patient field has 16,777,216 samples and the BEV fluence map has 4,096 coefficients; the explicit operator therefore has shape 16,777,216 × 4,096. For both a constant field and a smooth signed nonuniform field `y`, the manual transpose agrees with PyTorch autograd and explicit sparse-matrix multiplication to floating-point precision (relative L2 differences around 10⁻¹⁶). This verifies numerical consistency of the discrete transpose for the tested cases.

### Fluence optimization

The current four-field(AP,LR) fluence fitting example compares different optimizers, i.e. projected FISTA, full-batch SGD without momentum, and full-batch SGD with momentum. Since the target dose conformity is not optimal for the 4 beams case, the 8 beams configuration is also included associated with its comparsion with 4 beams configuration. Objective definition, target-mask projection, beam geometry settings, and results are documented in [`Fluence Fitting/README.md`](Fluence%20Fitting/README.md).

## Reproduction

Use Python with NumPy, SciPy, Matplotlib, and PyTorch installed. 

```bash
cd "TMR Transport"
python run_transport.py

cd "../Discrete Adjoint"
python run_adjoint.py --bev-size 64

cd "../Fluence Fitting"
python run_fluence_fitting.py --beam-setup four_field_box \
  --initial-fluence target_projection --fluence-amplitude 1 \
  --target-shape random_lobulated --target-seed 20261204 \
  --target-dose 10 --alpha-non-target 20 --iterations 250 --optimizer fista
```

The TMR transport run uses the included response-table files in [`TMR Transport/data/`](TMR%20Transport/data/README.md). The table interpretation and calibration limitations are documented there. Generated `.npz` arrays are excluded because of their size; reports, selected figures, and CSV/JSON summaries are included where available.

#### Feedback from Dr Lu:
(1) Define LF, AP, SI on the patient coordinate system for beam selection.(Done)\
(2) The fluence map should not be a large square constant field, the field shape should be defined by projecting the target to each BEV plane. (Done)\
(3）For generosity, you may not simply define the target as a sphere, try to make it more general.(Done)
(4) Reset the amplitude of fluence map and prescription dose of target for simplicity otherwise you need to explain its clinical meaning.(Done)\
(5) Rerun the optimization, try to form a manuscript.(Done)
#### Feedback from Dr Gu:
The dose distribution is not optimal now, revisit the optimizer selection and objective function.
Possible solution:\
(1) Increase the BEV sampling size\
(2) To create subfields in the fluence map\
(3) Use more beams from multiple angles, the angle can also be a optimization varible. Assume we have a candidate set of angles, optimize fluence of each combinations, and then find the optimal solution.

$$
f^\ast(\boldsymbol{\theta})
=\arg\min_{f\in\mathcal{F}(\boldsymbol{\theta})}
F_{\alpha}\left(B(\boldsymbol{\theta})f\right),
\qquad
\boldsymbol{\theta}^\ast
=\arg\min_{\boldsymbol{\theta}\in\Theta}
F_{\alpha}\left(B(\boldsymbol{\theta})f^\ast(\boldsymbol{\theta})\right).
$$

(4) Change my objective function, add penalty terms for rings outside the target. The current non-target dose term averages over the entire non-target region, so it does not give special emphasis to dose near the target boundary. Two rings can be defined outside the target: $R_1$, a thin ring immediately adjacent to the target, and $R_2$, a second ring farther away. Penalize dose above a separate upper limit in each ring:

$$
F(f)=
\frac{\alpha_T}{2|T|}\lVert D_T-d_p\rVert_2^2
+\frac{\alpha_N}{2|N|}\lVert D_N\rVert_2^2
+\sum_j\frac{\beta_j}{2|R_j|}
\left\lVert\max(D_{R_j}-d_j,0)\right\rVert_2^2
+\frac{\lambda}{2}\lVert Gf\rVert_2^2,
\qquad D=B_hf,\quad f\geq0
$$

Ring structures and dose-fall off objectives are common auxiliary ideas in radiotherapy inverse planning. Also you can see the coronal and saggital views are conformal than the axial view both in 4 beam and 8 beam case. Use Paddick conformity index（CI）to evaluate might be a good idea. I have invesigated the margin method(or ring structure), turns out that visually the conformity is better, but the D95, mean dose, Paddick index are lower.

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
