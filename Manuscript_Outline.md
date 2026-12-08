# Manuscript Outline


**A Discretized Divergent-Beam Transport Model with a Verified Adjoint for Full-Grid Fluence Fitting**


## Abstract

1. **Background:** Fluence optimization requires repeated forward dose calculations and reliable gradients with respect to beamlet fluence.
2. **Objective:** Implement a discretized divergent-beam transport surrogate and verify its discrete adjoint before using it in fluence fitting.
3. **Methods:** Describe finite-SAD (divergent-beam) BEV geometry, density-dependent water-equivalent depth, response-table lookup, BEV transport/resampling, $B_h=R_hT_h$, and $B_h^T=T_h^TR_h^T$. Compare a manual transpose with automatic differentiation and an explicitly assembled sparse operator; study the effects of BEV and radial sampling. Then fit nonnegative fluence maps for four synthetic beam directions on a water phantom, using a general 3D target mask, beam-specific BEV projections, and a weighted dose objective.
4. **Results:** Report surrogate forward discretization errors, full-grid adjoint agreement, and the multi-beam optimization with exact configurations.
5. **Conclusion:** The results support numerical consistency of the implemented discrete forward/adjoint pair and demonstrate feasibility of a prototype optimization loop; additional physical validation is required.


## Keywords

Divergent-beam transport; BEV discretization; discrete adjoint; automatic differentiation; fluence map optimization.

## 1. Introduction

### 1.1 Motivation

- Fluence fitting repeatedly evaluates a forward map from beamlet amplitudes to patient-grid dose.
- The gradient must correspond to the discretized implementation used in the forward calculation.
- A separable transport-and-resampling structure can make the forward and adjoint operators easier to inspect and verify.

### 1.2 Scope

- Focus on divergent-beam geometry, discrete sampling, transpose correctness, and a prototype optimization example.
- Position the model as a research surrogate, distinct from a complete clinical dose engine.
- Explain relation to FCBB-style pencil-beam transport and NVBB-style divergent-beam geometry.

### 1.3 Contributions

1. A documented BEV-to-patient-grid forward transport implementation with explicit sampling conventions.
2. A manual discrete adjoint $B_h^T=T_h^TR_h^T$, verified independently against autograd and an explicit sparse matrix.
3. A full-grid, nonnegative multi-beam fluence-fitting demonstration using a weighted dose objective.
4. A transparent account of discretization error and model limitations.

## 2. Methods

### 2.1 Geometry and coordinate systems

- Patient coordinates: $+x$ toward patient left, $+y$ posterior, $+z$ superior; confirm whether the dataset/plot convention is LPS, RAS, or a project-local Cartesian convention before publication.
- BEV coordinates $(u,v)$, finite SAD $s$, source $S$, and central-axis basis.
- Ray parameterization and inverse map; distinguish source distance, geometric path length, and water-equivalent depth.
- Current fitting geometry: homogeneous 256³ water phantom, 1 mm spacing, SAD 850 mm; four synthetic AP, PA, left-lateral, and right-lateral fields.
- State explicitly that these directions are a project-local geometric demonstration, not a standard clinical beam prescription or a machine gantry-angle plan.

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
- Refinement studies vary one resolution at a time: BEV 16/32/64 and radial step 7/3.50/1 mm for selected maps.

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

Represent structures with a shared `uint8` label volume aligned with the phantom density grid: 0 for normal tissue, 1 for target, and 2 for the illustrative avoidance region. Derive the Boolean target mask $T$ from label 1. The optimization accepts this 3D mask as input and does not require a spherical target or fixed target location. For the current reproducible example, use an ellipsoidal core centered at $(0,0,15)$ mm with radii $(9,8,7)$ mm and eight randomly placed 4–6 mm lobes, generated with seed 20261204. The resulting mask is held fixed during optimization. It is a synthetic illustration, not a CT segmentation.

For each of four beam directions, transform target-voxel centers into that beam's BEV coordinates and bin the projected points onto a $128\times128$ grid. The resulting beam-specific support mask defines the allowed bixels. Initialize fluence to 1 inside the projected support and 0 outside. After each update, project fluence onto the feasible set $f\ge0$ and zero fluence outside support. The optimization variables are the fluence coefficients, not the target mask.

The dose prescription is 10 relative surrogate units in $T$ and 0 in the remaining phantom voxels $N=\Omega\setminus T$. Use the region-normalized objective:

$$
\min_{f\geq 0} F(f),\qquad
F(f)=\frac{1}{2}(B_h f-d^{\ast})^{T}W(B_h f-d^{\ast}),
$$

- Define $W_{ii}=\alpha_T/|T|$ for $i\in T$ and $W_{ii}=\alpha_N/|N|$ for $i\in N$. The current run uses $\alpha_T=3$, $\alpha_N=1$, and no active fluence regularization ($\lambda=0$). The avoidance label is included in $N$ and has no separate OAR penalty.
- Run projected FISTA with quadratic backtracking and restart, full-batch SGD with learning rate 0.10, and full-batch SGD with momentum 0.90 and learning rate 0.10. Use 100 as the maximum iteration count; report the actual optimizer configuration and do not infer general optimizer superiority from this one setup.
- Report objective, target mean/minimum/percentile dose, non-target RMS, iteration count, fluence-map resolution, and fluence constraints. These dose values are relative surrogate units, not Gy.

## 3. Computational experiments

### 3.1 Implementation and reproducibility

- Record NumPy, SciPy, PyTorch versions, CPU, precision, random seeds, runtime, and memory after environment is frozen.
- Identify lab input source, checksum, license/redistribution permissions, metadata, and preprocessing.

### 3.2 Experiments

1. Geometry and analytic path/depth checks.
2. Forward water and synthetic layered phantom outputs, compared with same-surrogate direct reference.
3. BEV/radial sampling refinement.
4. Full-grid discrete-adjoint verification with constant and signed nonuniform $y$.
5. Four-beam water-phantom fluence fit using a reproducible irregular 3D target mask, plus FISTA and SGD optimizer comparisons.

## 4. Results

### 4.1 Forward approximation

Report the current table of errors from `TMR Transport/results/lab_6x/TRANSPORT_REPORT.md`:

| Case | Max absolute difference | Relative volume-weighted L2 difference |
|---|---:|---:|
| Cone, water | 0.21 | 3.87% |
| Radially modulated, water | 1.01 | 15.95% |
| Cone, layered slab | 0.21 | 3.88% |
| Radially modulated, layered slab | 1.00 | 15.95% |

Interpretation: these numbers compare two numerical paths for the same response-table surrogate. 

### 4.2 Sampling refinement

Insert the BEV and radial refinement tables and figures from the TMR results report. Discuss map-dependent convergence and the observed stronger sensitivity of the radially modulated map to BEV resolution.

### 4.3 Adjoint verification

Use the full-grid report values:

| Sensitivity field | Manual vs autograd relative L2 | Manual vs explicit matrix relative L2 |
|---|---:|---:|
| Constant | $1.34\times10^{-16}$ | $4.13\times10^{-16}$ |
| Smooth signed nonuniform | $1.35\times10^{-16}$ | $4.25\times10^{-16}$ |

Also report autograd/matrix errors, norm-scaled dot residuals, and forward matrix check from the same report. State tolerances and clarify that agreement verifies discrete implementation consistency.

### 4.4 Fluence optimization

For the four-beam experiment (128 × 128 BEV maps, 100 iterations, target prescription 10, $\alpha_T=3$, $\alpha_N=1$), report:

| Optimizer | Objective, initial → final | Target mean | Target minimum | Non-target RMS |
|---|---:|---:|---:|---:|
| Projected FISTA | 75.78 → 0.26 | 10.00 | 8.21 | 0.54 |
| SGD, no momentum | 75.78 → 8.40 | 7.89 | 4.20 | 0.39 |
| SGD, momentum 0.90 | 75.78 → 0.47 | 9.93 | 7.35 | 0.52 |

FISTA and SGD with momentum approach the target mean within 100 iterations; plain SGD remains below prescription at the same learning rate. All three target minima remain below 10 because the objective does not impose a voxelwise or $D_{95}$ coverage constraint. The 60/20 and 3/1 weight pairs have the same relative ratio; the latter scales the data-fit objective and gradient by 1/20 when regularization is zero, so absolute objective values should not be compared across those weight scales without accounting for this factor.

## 5. Discussion

### 5.1 What the verification establishes

- Independent implementations of the **same discrete adjoint** agree to near machine precision for the tested inputs.
- Forward resampling accuracy depends on BEV map smoothness and sampling resolution.
- The optimization example demonstrates that the differentiable discrete model can support full-grid fluence updates.


### 5.2 Limitations and next studies

- Independently validate against measured data or a validated dose engine.
- Confirm TMR/TPR export metadata, normalization and measurement geometry.
- Add lateral scatter / kernel effects and clinically meaningful dose calibration as supported by the model.
- Study target coverage constraints (e.g. a carefully defined $D_{95}$ requirement), OAR objectives, apertures tied to target size, and clinically meaningful beam-angle selection.
- Include fluence smoothness regularization only with a specified discrete gradient $G$, units, and a scale-selection study for $\lambda$.
- Compare optimizers and step sizes using matched objectives, identical initialization, stopping criteria, and resource accounting.

## 6. Conclusion 

The implemented divergent-beam surrogate has a numerically verified discrete transpose and supports a first full-grid constrained fluence-fitting demonstration. Current results show internal numerical consistency and optimization feasibility under synthetic assumptions. Physical and clinical validity remain open and require independent calibration and validation.

## Figures 

1. **Figure 1:** Coordinate systems, finite-SAD rays, phantom and BEV aperture; use updated anatomical-axis figure and state schematic dimensions.
2. **Figure 2:** Forward pipeline and operators $T_h$, $R_h$, $B_h$.
3. **Figure 3:** Forward surrogate vs direct same-model profiles and representative dose slices.
4. **Figure 4:** BEV/radial sampling refinement curves.
5. **Figure 5:** Manual/autograd/explicit-matrix adjoint maps and absolute-difference panels for both $y$ tests.
6. **Figure 6:** Four-beam geometry, randomized target mask and its BEV projections, initial/final fluence, dose distribution, and the FISTA/SGD objective-convergence comparison.
7. **Table 1:** Geometry, grid, response-table, and interpolation settings.
8. **Table 2:** Forward comparison and refinement errors.
9. **Table 3:** Adjoint verification errors and dot residuals.
10. **Table 4:** Optimization settings and initial/final dose/objective metrics.

## References
