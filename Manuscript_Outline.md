
## Discretized Divergent-Beam Transport Model with Verified Adjoint for Fluence Fitting


## Abstract

1. **Background:** Fluence optimization requires repeated forward dose calculations and reliable gradients with respect to beamlet fluence.
2. **Purpose:** Implement a discretized divergent-beam transport surrogate and verify its discrete adjoint, then use it in fluence fitting.
3. **Methods:** Describe finite-SAD (divergent-beam) BEV geometry, density-dependent water-equivalent depth, Tissue Maximum Ratio(TMR) table lookup, BEV transport/resampling, $B_h=R_hT_h$, and $B_h^T=T_h^TR_h^T$. Compare a manual transpose with automatic differentiation and an explicitly assembled sparse operator; study the effects of BEV and radial sampling. Then fit nonnegative fluence maps for four synthetic beam directions on a water phantom, using a general 3D target mask, beam-specific BEV projections, and a weighted dose objective with different optimizers.
4. **Results:** Report surrogate forward discretization errors, full-grid adjoint agreement, and the multi-beam optimization with exact configurations.
5. **Conclusion:** The results support numerical consistency of the implemented discrete forward/adjoint pair and demonstrate feasibility of a prototype optimization loop; since all results are in relative units, additional physical calibration is required.


## Keywords

Divergent-beam transport; BEV Discretization; Discrete Adjoint; Automatic Differentiation; Fluence Map Optimization.

## 1. Introduction

Inverse treatment planning seeks beam parameters whose delivered dose best satisfies prescribed target and normal-tissue objectives. In fluence-map optimization, the decision variables are the intensities assigned to beam elements, and each candidate fluence map must be mapped to dose throughout the patient volume. This makes repeated dose evaluation and its derivative central computational components of the optimization loop. Beamlet-based methods commonly express this relationship through dose-influence data, while other approaches seek to reduce the cost of storing or repeatedly evaluating those data [1, 2]. The usefulness of an optimization result therefore depends not only on the optimizer, but also on whether the forward dose model and the gradient used to update fluence are mutually consistent.

For external-beam photon transport, beam-eye-view (BEV) coordinates provide a natural way to describe fluence across a field while accounting for the divergence of rays from a finite source. Prior work has used BEV formulations with radiological depth and divergence corrections. In particular, the fluence-convolution broad-beam (FCBB) method combines a BEV fluence operation with ray tracing, while the non-voxel-based broad-beam (NVBB) framework develops a continuous formulation for direct treatment-parameter optimization [3, 4]. These methods motivate the present use of a divergent BEV-to-patient mapping. Tissue-maximum ratio (TMR) is an established depth-dose quantity used in photon-beam dose and monitor-unit calculations [6, 7]. In this work, a laboratory-provided 6X TMR table supplies the depth response, which is interpolated at the radiological depth calculated along each divergent ray. These references establish the dosimetric context for using TMR; they do not validate the provenance, normalization, or measurement conditions of the laboratory table used here. The response-table interpretation and sampling conventions are documented in Methods; because its normalization and measurement metadata have not yet been independently confirmed, the resulting dose is treated as a relative-unit research surrogate rather than an absolute dose in Gy. The implementation also omits the lateral-scatter convolution and the full physical dose model of NVBB.

Differentiable dose models introduce a second numerical requirement: the derivative must correspond to the discrete forward computation that is actually run. Sampling, interpolation, and boundary rules are part of that computation, so differentiating an idealized continuous expression alone does not guarantee the correct gradient for the implemented grid model. Reverse-mode automatic differentiation provides one route to sensitivities through a computational graph [5], while a manually constructed transpose makes the discrete operator structure explicit. Comparing these calculations, and checking them against an independently assembled sparse representation, provides a direct test of implementation consistency before gradients are used for fluence fitting.

This study develops and evaluates a finite-SAD, BEV-based discrete transport surrogate with an explicit decomposition into transport and resampling operators. The scripts and results can be reproducible with https://github.com/tzhang-nb/Differentiable-Divergent-Beam-Transport. It examines how BEV and radial sampling affect agreement with a direct evaluation of the same surrogate, and verifies the manual discrete adjoint against both automatic differentiation and an explicit sparse-matrix transpose. Finally, it demonstrates nonnegative, multi-beam fluence fitting on a homogeneous water phantom using a supplied three-dimensional synthetic target mask and beam-specific BEV supports. The target mask is treated as an input to the optimization; for generosity, the example does not assume a fixed target geometry in the fitting method. The optimization experiment is intended to demonstrate the numerical pipeline, not clinical planning performance. Together, these studies assess discrete forward/adjoint consistency, sampling behavior, and feasibility of a prototype fitting loop, while leaving physical validation against measurements or an independently validated dose engine for future work.

## 2. Methods

### 2.1 Geometry settings

#### 2.1.1 Patient and beam coordinates

The finite-source beam geometry and BEV coordinate construction are adapted from the non-voxel-based broad-beam (NVBB) framework [4]. In this implementation, the synthetic phantom uses a project-local Cartesian convention: $+x$ points toward patient left, $+y$ toward posterior, and $+z$ toward superior. These anatomical signs are consistent with the corresponding DICOM LPS directions, but the phantom is generated directly on this grid; no patient DICOM image affine or registration is applied. Physical point coordinates are stored in $(x,y,z)$ order, whereas voxel arrays use $[z,y,x]$ indexing. The phantom is a $256\,\mathrm{mm}$ cube centered at the origin, sampled on a $256\times256\times256$ grid with $1\,\mathrm{mm}$ isotropic voxels. Its density is homogeneous water with relative density one. The isocenter is at the origin.

Each beam is represented by an orthonormal basis $(\mathbf e_u,\mathbf e_v,\mathbf e_s)$, where $\mathbf e_s$ points from the source toward the isocenter and $\mathbf e_u,\mathbf e_v$ span the beam-eye-view (BEV) plane. The source-to-axis distance is $s=850\,\mathrm{mm}$, and the source is

$$
\mathbf S=-s\mathbf e_s,\qquad\text{(1)}
$$

The four fields used in the fitting demonstration are defined by their source sides and central-axis directions in the project coordinate frame: AP enters from the anterior side ($y<0$) along $+y$; PA enters from the posterior side ($y>0$) along $-y$; the left-lateral field enters from patient left ($x>0$) along $-x$; and the right-lateral field enters from patient right ($x<0$) along $+x$. Each central axis intersects the isocenter. These names describe the synthetic geometry only; the fields are not prescribed clinical beam angles and are not machine gantry-angle settings.

#### 2.1.2 BEV ray mapping and depth coordinates

The BEV reference plane passes through the isocenter and is perpendicular to $\mathbf e_s$. Coordinates $(u,v)$, in millimetres, specify the intersection of a divergent ray with that plane. The source-to-reference-plane distance for an off-axis ray is

$$
r_0(u,v)=\sqrt{s^2+u^2+v^2},\qquad
\mathbf n(u,v)=\frac{s\mathbf e_s+u\mathbf e_u+v\mathbf e_v}{r_0(u,v)},\qquad\text{(2)}
$$

where $\mathbf n$ is the unit ray direction. A point at source distance $r>0$ along this ray is

$$
\mathbf P(u,v,r)=\mathbf S+r\mathbf n(u,v),\qquad\text{(3)}
$$

Thus $r$ is Euclidean distance from the source, not depth measured from the phantom surface. Conversely, for a patient point $\mathbf P$, let $\mathbf w=\mathbf P-\mathbf S$. Its BEV coordinates and source distance are

$$
u=s\frac{\mathbf w\cdot\mathbf e_u}{\mathbf w\cdot\mathbf e_s},\qquad
v=s\frac{\mathbf w\cdot\mathbf e_v}{\mathbf w\cdot\mathbf e_s},\qquad
r=\|\mathbf w\|_2,\qquad\text{(4)}
$$

provided the point is in front of the source plane ($\mathbf w\cdot\mathbf e_s>0$). This inverse map is a coordinate transformation used for sampling and target projection; it is not the transpose or adjoint of the dose operator.

The ray-box intersection gives the source distances $r_{\mathrm{entry}}$ and $r_{\mathrm{exit}}$ where the ray enters and leaves the phantom. Geometric path length inside the phantom is $r_{\mathrm{exit}}-r_{\mathrm{entry}}$. For a relative-density field $\rho_{\mathrm{rel}}$, water-equivalent depth at a point on the ray is instead

$$
\widehat r(u,v,r)=\int_{r_{\mathrm{entry}}}^{\min(r,r_{\mathrm{exit}})}
\rho_{\mathrm{rel}}\left(\mathbf P(u,v,t)\right)\,\mathrm{d}t,\qquad\text{(5)}
$$

with zero accumulated depth before entry or for a ray that misses the phantom. In the homogeneous-water fitting phantom, $\rho_{\mathrm{rel}}=1$, so water-equivalent depth equals the in-phantom geometric path length. This distinction matters in density-varying phantoms, where the two quantities differ. The BEV grid used for fluence fitting spans $u,v\in[-160,160]\mathrm{mm}$ with $128\times128$ pixel-centered samples per beam; the radial transport grid is specified separately in Section 2.2.

### 2.2 Forward transport surrogate

For each beam, the forward calculation maps a BEV fluence map to a relative dose field on the patient grid. It has two stages: a ray-wise transport stage on the BEV/radial grid, followed by interpolation from that grid to patient-voxel centers. Geometry and density are fixed during fluence fitting, so the ray paths, radiological depths, and transport coefficients can be precomputed.

At a BEV coordinate $(u,v)$ and source distance $r$, the volume element is related to the BEV/radial coordinates by the divergent-ray Jacobian. The model uses its reciprocal as a geometric-divergence factor:

$$
J(u,v,r)=\frac{s r^2}{r_0(u,v)^3},\qquad
a(u,v,r)=\frac{1}{J(u,v,r)}=\frac{r_0(u,v)^3}{s r^2}.\qquad\text{(6)}
$$

On the central axis, this factor reduces to $(s/r)^2$. It accounts for geometric divergence in the project’s transport surrogate; it is not by itself a calibrated dose-per-monitor-unit model.

The depth-response function $c_{\mathrm{TMR}}$ uses the laboratory-provided table identified as 6X TMR. TMR is an established depth-dose quantity in photon-beam dosimetry and monitor-unit calculations [6, 7]. The binary image contains 300 little-endian float32 values. Using the header’s x-start and 0.20 cm spacing as depth coordinates gives nodes $d_i=0,2,\ldots,598$ mm. The original values are retained without smoothing, fitting, peak normalization, or replacement of the stored zero. Between neighboring nodes, the response is evaluated by piecewise-linear interpolation:

$$
c_{\mathrm{TMR}}(d)=c_i+\frac{d-d_i}{d_{i+1}-d_i}(c_{i+1}-c_i),\qquad d_i\le d\le d_{i+1}.\qquad\text{(7)}
$$

The sampled table maximum is 1.04 at 18 mm. Queries outside the tabulated interval raise an error; the implementation does not clip or extrapolate. Interpreting the header coordinates as water-equivalent depth, the little-endian byte order, and the table as 6X TMR are explicit assumptions pending confirmation of the laboratory export metadata. Consequently, the table response and resulting dose remain on a relative scale, with no absolute calibration to Gy.

For each ray $j$ and radial sample $k$, the transport coefficient is the product of the geometric factor, tabulated depth response, and phantom support indicator. The BEV fluence value is held constant along that ray, giving

$$
q_{kj}=\mathbf{1}_{\Omega}(P_{kj})a_{kj}c_{\mathrm{TMR}}(\widehat r_{kj}),\qquad
(T_h f)_{kj}=q_{kj}f_j.\qquad\text{(8)}
$$

Here, $\mathbf{1}_{\Omega}$ is one inside the physical phantom box and zero outside. The depth $\widehat r_{kj}$ is accumulated from the actual ray entry to the radial sample using the relative-density field. Density is trilinearly reconstructed from voxel-center samples; border values are extended to the physical box boundary and density is zero outside. Integration uses midpoint quadrature with subinterval lengths no greater than 0.50 mm. The homogeneous-water phantom therefore has water-equivalent depth equal to geometric path length, while density-varying phantoms use the accumulated relative density.

The transported field has array order `[radial, v, u]`, the input fluence has order `[v, u]`, and patient dose is stored as `[z, y, x]`. The second stage maps each patient-grid center to its BEV coordinates and source distance, then trilinearly samples the transported field. Sampling uses trilinear interpolation with `align_corners=False`, zero extension, and an explicit finite BEV-support mask. Thus, for one beam, the implemented discrete forward map is

$$
D_h=R_h(T_hf)=B_hf,\qquad B_h:=R_hT_h.\qquad\text{(9)}
$$

For multiple beams, the patient-grid dose fields from the individual beams are summed. The main transport-accuracy study uses a 64 × 64 BEV grid spanning $u,v\in[-160,160]$ mm and radial edges from 700 to 1050 mm, with 1-mm radial spacing. The four-field fluence-fitting experiment uses 128 × 128 BEV maps over the same transverse bounds and radial edges from 600 to 1150 mm, also at 1-mm spacing, so the divergent rays cover the phantom for all four directions. These are project-selected discretization settings; their numerical effects are assessed separately in Section 2.3. The surrogate omits lateral-scatter convolution and other components of a complete clinical dose engine.

### 2.3 Discretization and forward reference comparison

- Compare BEV/radial-resampled output against an independently evaluated direct patient-center formula for the same surrogate.
- Define relative volume-weighted L2 error exactly as implemented; reproduce the equation from the script/report and state the volume weights and support mask.
- Explain why this tests sampling/resampling approximation rather than physical dose accuracy.
- Refinement studies vary one resolution at a time: BEV 16/32/64 and radial step 7/3.50/1 mm for selected maps.

### 2.4 Discrete adjoint

Define the actual finite-dimensional map:

$$
B_h = R_hT_h, \qquad B_h^T=T_h^TR_h^T.\qquad\text{(10)}
$$

For a patient-grid sensitivity vector $y$,

$$
g=B_h^Ty= T_h^TR_h^Ty.\qquad\text{(11)}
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
F(f)=\frac{1}{2}(B_h f-d^{\ast})^{T}W(B_h f-d^{\ast}),\qquad\text{(12)}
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

1. Oelfke, U., and Bortfeld, T. “Inverse planning for photon and proton beams.” *Medical Dosimetry* 26, no. 2 (2001): 113–124. https://doi.org/10.1016/S0958-3947(01)00057-7.
2. Jeleń, U., Söhn, M., and Alber, M. “A finite size pencil beam for IMRT dose optimization.” *Physics in Medicine & Biology* 50, no. 8 (2005): 1747–1766. https://doi.org/10.1088/0031-9155/50/8/009.
3. Lu, W., and Chen, M. “Fluence-convolution broad-beam (FCBB) dose calculation.” *Physics in Medicine & Biology* 55, no. 23 (2010): 7211–7229. https://doi.org/10.1088/0031-9155/55/23/003.
4. Lu, W. “A non-voxel-based broad-beam (NVBB) framework for IMRT treatment planning.” *Physics in Medicine & Biology* 55, no. 23 (2010): 7175–7210. https://doi.org/10.1088/0031-9155/55/23/002.
5. Giles, M. B. “An extended collection of matrix derivative results for forward and reverse mode automatic differentiation.” Oxford University Computing Laboratory, Numerical Analysis Group Report NA-08/01 (2008). https://people.maths.ox.ac.uk/gilesm/files/NA-08-01.pdf.
6. Gibbons, J. P., Antolak, J. A., Followill, D. S., et al. “Monitor unit calculations for external photon and electron beams: Report of the AAPM Therapy Physics Committee Task Group No. 71.” *Medical Physics* 41, no. 3 (2014): 031501. https://doi.org/10.1118/1.4864244.
7. Khan, F. M., Sewchand, W., Lee, J., and Williamson, J. F. “Revision of tissue-maximum ratio and scatter-maximum ratio concepts for cobalt 60 and higher energy x-ray beams.” *Medical Physics* 7, no. 3 (1980): 230–237. https://doi.org/10.1118/1.594648.
