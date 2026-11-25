# Manuscript Outline

## Working title

**A Discretized Divergent-Beam Transport Model with a Verified Adjoint for Full-Grid Fluence Fitting**

## Manuscript status and central claim

This is a manuscript plan based on the work currently in the project. Its defensible contribution is an implementation and numerical verification study: a BEV-to-patient-grid divergent-beam dose surrogate, its discrete transpose, and a first constrained fluence-fitting demonstration. The present evidence does **not** establish clinical dose accuracy or clinical treatment-plan quality.

## Abstract (draft structure)

1. **Background:** Fluence optimization requires repeated forward dose calculations and reliable gradients with respect to beamlet fluence.
2. **Objective:** Implement a discretized divergent-beam transport surrogate and verify its discrete adjoint before using it in fluence fitting.
3. **Methods:** Describe finite-SAD BEV geometry, density-dependent water-equivalent depth, response-table lookup, BEV transport/resampling, $B_h=R_hT_h$, and $B_h^T=T_h^TR_h^T$. Compare a manual transpose with automatic differentiation and an explicitly assembled sparse operator. Then fit three nonnegative beam fluence maps on a synthetic water phantom using a weighted dose objective and projected FISTA.
4. **Results:** Report same-surrogate forward discretization errors, full-grid adjoint agreement, and the three-beam optimization metrics with exact configurations.
5. **Conclusion:** The results support numerical consistency of the implemented discrete forward/adjoint pair and demonstrate feasibility of a prototype optimization loop; additional physical validation is required.

**Abstract values to report only after final data review:** cone/water forward relative volume-weighted L2 difference 3.8697%; radial-map/water 15.9472%; full-grid adjoint method differences from the report; projected-FISTA objective and dose metrics below. Explicitly label outputs as relative-dose surrogate units.

## Keywords

Divergent-beam transport; BEV discretization; discrete adjoint; automatic differentiation; fluence map optimization; projected FISTA; radiotherapy dose surrogate.

## 1. Introduction

### 1.1 Motivation

- Fluence fitting repeatedly evaluates a forward map from beamlet amplitudes to patient-grid dose.
- The gradient must correspond to the **discretized implementation** used in the forward calculation.
- A separable transport-and-resampling structure can make the forward and adjoint operators easier to inspect and verify.

### 1.2 Scope

- Focus on finite-source divergent-beam geometry, discrete sampling, transpose correctness, and a prototype optimization example.
- Position the model as a research surrogate, distinct from a complete clinical dose engine.
- Explain relation to FCBB-style pencil-beam transport and NVBB-style divergent-beam geometry only after citations and exact terminology are checked against the source papers.

### 1.3 Contributions (proposed wording)

1. A documented BEV-to-patient-grid forward transport implementation with explicit sampling conventions.
2. A manual discrete adjoint $B_h^T=T_h^TR_h^T$, verified independently against autograd and an explicit sparse matrix.
3. A full-grid, nonnegative multi-beam fluence-fitting demonstration using a weighted dose objective.
4. A transparent account of discretization error and model limitations.

## 2. Methods

### 2.1 Geometry and coordinate systems

- Patient coordinates: $+x$ toward patient left, $+y$ posterior, $+z$ superior; confirm whether the dataset/plot convention is LPS, RAS, or a project-local Cartesian convention before publication.
- BEV coordinates $(u,v)$, finite SAD $s$, source $S$, and central-axis basis.
- Ray parameterization and inverse map; distinguish source distance, geometric path length, and water-equivalent depth.
- Current fitting geometry: homogeneous 256³ water phantom, 1 mm spacing, SAD 850 mm; three synthetic coplanar beam rotations about $y$ at 0°, 120°, 240°.
- State explicitly that this angular arrangement is an algorithmic demonstration and not a standard clinical AP/LR beam prescription.

### 2.2 Forward transport surrogate

Describe the implemented chain:

$$
\rho_{\mathrm{rel}}(\mathbf r)
\longrightarrow \widehat r(u,v,r)
\longrightarrow c_{\mathrm{TMR}}(\widehat r)
\longrightarrow q(u,v,r)
\longrightarrow T_h
\longrightarrow R_h
\longrightarrow D_h.
$$

- Density is sampled on the patient grid and integrated along rays to estimate water-equivalent depth.
- The response table is decoded as 300 little-endian float32 samples, interpreted at 2 mm spacing from 0 to 598 mm, then linearly interpolated. State that conventions remain pending laboratory confirmation.
- Document fluence-map definitions, finite aperture, transverse and radial sampling, interpolation convention, and boundary handling from `TMR Transport/Methods.md`.
- Write $D_h=R_hT_hf$, with $T_h$ for radial/BEV transport and $R_h$ for patient-grid resampling.
- Layered phantom: label as synthetic and FCBB-inspired; list layer thicknesses and coefficients only from `layers.csv`, not as clinical tissue data.
- Clarify omitted effects: no lateral fluence convolution / full scatter kernel, no absolute calibration to Gy, no independent measurement validation.

### 2.3 Discretization and forward reference comparison

- Compare BEV/radial-resampled output against an independently evaluated direct patient-center formula for the same surrogate.
- Define relative volume-weighted L2 error exactly as implemented; reproduce the equation from the script/report and state the volume weights and support mask.
- Explain why this tests sampling/resampling approximation rather than physical dose accuracy.
- Refinement studies vary one resolution at a time: BEV 16/32/64 and radial step 7/3.5/1 mm for selected maps.

### 2.4 Discrete adjoint

Define the actual finite-dimensional map:

$$
B_h = R_hT_h, \qquad B_h^T=T_h^TR_h^T.
$$

For a patient-grid sensitivity vector $y$,

$$
g=B_h^Ty= T_h^TR_h^Ty.
$$

- $R_h^T$: scatter-add patient sensitivities through interpolation weights to BEV/radial samples.
- $T_h^T$: accumulate radial contributions back to beamlet fluence coefficients.
- Compare three calculations: manual transpose, PyTorch autograd vector-Jacobian product, explicit sparse-matrix transpose.
- State both prescribed test fields: (i) constant $y_i=1$; (ii) smooth signed nonuniform field as specified in the report. They are derivative probes, not dose targets and not optimization loss functions.
- Full grid: $256^3=16{,}777{,}216$ patient samples and $64^2=4{,}096$ beamlets; $B_h\in\mathbb R^{16{,}777{,}216\times4{,}096}$. Explicit matrix is sparse/block assembled; dense storage would be impractical.
- Define relative L2 discrepancy $\|g_1-g_2\|_2/\|g_2\|_2$ and dot-product tests.

### 2.5 Fluence fitting

Use the documented weighted objective; verify exact regularization term and parameter values against the current fitting script before final manuscript:

$$
\min_{f\ge0} F(f),\qquad
F(f)=\tfrac12(B_hf-d^*)^T W(B_hf-d^*)
+\tfrac{\lambda}{2}\|Gf\|_2^2.
$$

- Hard nonnegativity is imposed by projection/clamping after optimizer steps.
- State the target and non-target voxel prescriptions, mask definitions, weights, and whether $\lambda=0$ in the reported run. Current 3-beam FISTA result lists $\alpha_T=60$, $\alpha_N=20$, $\lambda=0$, target prescription 4.5 relative units, and 250 iterations.
- Initialization: uniform open-field fluence amplitude 2 on each 64×64 BEV map, within the ±100 mm aperture.
- Method: projected FISTA with quadratic backtracking and restart; provide pseudocode and exact stopping rule / backtracking details from implementation.
- Compare against full-batch SGD and momentum only as matched controls if the manuscript includes them; clearly report differing optimization runs and do not infer general optimizer superiority from one setup.
- Metrics: objective, target mean/minimum/percentile doses, non-target RMS, iteration count, and fluence constraints.
- Beam setup is synthetic coplanar 0°/120°/240° about patient $y$, not four AP/LR clinical fields.

## 3. Computational experiments

### 3.1 Implementation and reproducibility

- Record OS, Python, NumPy, SciPy, PyTorch versions, CPU/GPU, precision, random seeds, runtime, and memory after environment is frozen.
- Link scripts and give commands from the repository root.
- Identify lab input source, checksum, license/redistribution permissions, metadata, and preprocessing. Do not publish the binary table until its redistribution status is confirmed.

### 3.2 Experiments

1. Geometry and analytic path/depth checks.
2. Forward water and synthetic layered phantom outputs, compared with same-surrogate direct reference.
3. BEV/radial sampling refinement.
4. Full-grid discrete-adjoint verification with constant and signed nonuniform $y$.
5. Three-beam water-phantom fluence fit and selected optimizer controls.

## 4. Results (draft outline)

### 4.1 Forward approximation

Report the current table of errors from `TMR Transport/results/lab_6x/TRANSPORT_REPORT.md`:

| Case | Max absolute difference | Relative volume-weighted L2 difference |
|---|---:|---:|
| Cone, water | 0.206862 | 3.8697% |
| Radially modulated, water | 1.00798 | 15.9472% |
| Cone, layered slab | 0.20724 | 3.8797% |
| Radially modulated, layered slab | 1.00366 | 15.9525% |

Interpretation: these numbers compare two numerical paths for the same response-table surrogate. Avoid calling them dose errors against ground truth.

### 4.2 Sampling refinement

Insert the BEV and radial refinement tables and figures from the TMR results report. Discuss map-dependent convergence and the observed stronger sensitivity of the radially modulated map to BEV resolution.

### 4.3 Adjoint verification

Use the full-grid report values:

| Sensitivity field | Manual vs autograd relative L2 | Manual vs explicit matrix relative L2 |
|---|---:|---:|
| Constant | (1.344538\times10^{-16}) | (4.125485\times10^{-16}) |
| Smooth signed nonuniform | (1.354583\times10^{-16}) | (4.250875\times10^{-16}) |

Also report autograd/matrix errors, norm-scaled dot residuals, and forward matrix check from the same report. State tolerances and clarify that agreement verifies discrete implementation consistency.

### 4.4 Fluence optimization

For the baseline three-beam projected-FISTA run (250 iterations):

- Objective: 108.6564 initially, 1.49644 finally.
- Target mean: 4.09431 initially, 4.48891 finally; target minimum 4.13790; target 10th percentile 4.42914.
- Non-target RMS: 3.22020 initially, 0.37371 finally.
- Prescription: 4.5 relative surrogate units; fluence constrained $f\ge0$; no fluence regularization in this run.

Report these as optimization outcomes under the stated objective and surrogate. The prescribed mean is not a voxelwise or $D_{95}$ constraint; the current target minimum is below 4.5.

## 5. Discussion

### 5.1 What the verification establishes

- Independent implementations of the **same discrete adjoint** agree to near machine precision for the tested inputs.
- Forward resampling accuracy depends on BEV map smoothness and sampling resolution.
- The optimization example demonstrates that the differentiable discrete model can support full-grid fluence updates.

### 5.2 What it does not establish

- Does not establish clinical dose accuracy, absolute dose in Gy, deliverability, robustness, or patient-specific safety.
- The direct reference is not independent physical ground truth.
- The TMR data conventions and provenance require confirmation.
- Synthetic water/layered phantoms and illustrative masks are not patient data or a clinical plan.
- The toy beam arrangement is not a standard clinical beam selection.

### 5.3 Limitations and next studies

- Independently validate against measured data or a validated dose engine.
- Confirm TMR/TPR export metadata, normalization and measurement geometry.
- Add lateral scatter / kernel effects and clinically meaningful dose calibration as supported by the model.
- Study target coverage constraints (e.g. a carefully defined $D_{95}$ requirement), OAR objectives, apertures tied to target size, and clinically meaningful beam-angle selection.
- Include fluence smoothness regularization only with a specified discrete gradient $G$, units, and a scale-selection study for $\lambda$.
- Compare optimizers and step sizes using matched objectives, identical initialization, stopping criteria, and resource accounting.

## 6. Conclusion (proposed)

The implemented divergent-beam surrogate has a numerically verified discrete transpose and supports a first full-grid constrained fluence-fitting demonstration. Current results show internal numerical consistency and optimization feasibility under synthetic assumptions. Physical and clinical validity remain open and require independent calibration and validation.

## Figures and tables to prepare

1. **Figure 1:** Coordinate systems, finite-SAD rays, phantom and BEV aperture; use updated anatomical-axis figure and state schematic dimensions.
2. **Figure 2:** Forward pipeline and operators $T_h$, $R_h$, $B_h$.
3. **Figure 3:** Forward surrogate vs direct same-model profiles and representative dose slices.
4. **Figure 4:** BEV/radial sampling refinement curves.
5. **Figure 5:** Manual/autograd/explicit-matrix adjoint maps and absolute-difference panels for both $y$ tests.
6. **Figure 6:** Three-beam geometry, initial/final fluence, dose distribution, and objective convergence.
7. **Table 1:** Geometry, grid, response-table, and interpolation settings.
8. **Table 2:** Forward comparison and refinement errors.
9. **Table 3:** Adjoint verification errors and dot residuals.
10. **Table 4:** Optimization settings and initial/final dose/objective metrics.

## References and citation audit

Add complete citations/DOIs for the FCBB and NVBB papers and the source of the laboratory response table. Verify that every paper-specific statement and formula is supported by the cited source. Cite PyTorch/autograd and FISTA sources only where needed. The project repository currently contains incomplete bibliographic metadata; do not finalize the manuscript bibliography until those sources are checked.

## Author decisions before submission

- Confirm authorship, affiliations, target journal/conference, and preferred spelling of model terminology.
- Confirm permission and citation requirements for the laboratory table.
- Freeze reproducible software versions and decide a license for code and figures.
- Decide whether the paper's main contribution is adjoint verification, forward discretization, or optimization, then adjust the title and abstract emphasis.
