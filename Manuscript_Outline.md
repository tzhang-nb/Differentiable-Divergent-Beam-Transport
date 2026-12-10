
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

For each beam, the forward calculation maps a BEV fluence map to a relative dose field on the patient grid. It has two stages: （1）a ray-wise transport stage on the BEV/radial grid, （2）interpolation from that grid to patient-voxel centers. Geometry and density are fixed during fluence fitting, so the ray paths, radiological depths, and transport coefficients can be precomputed. At a BEV coordinate $(u,v)$ and source distance $r$, the volume element is related to the BEV/radial coordinates by the divergent-ray Jacobian. The model uses its reciprocal as a geometric-divergence factor:

$$
J(u,v,r)=\frac{s r^2}{r_0(u,v)^3},\qquad
a(u,v,r)=\frac{1}{J(u,v,r)}=\frac{r_0(u,v)^3}{s r^2},\qquad\text{(6)}
$$

On the central axis, this factor reduces to $(s/r)^2$. It accounts for geometric divergence in the project’s transport surrogate; it is not by itself a calibrated dose-per-monitor-unit model. The depth-response function $c_{\mathrm{TMR}}$ uses the laboratory-provided table identified as 6X TMR. TMR is an established depth-dose quantity in photon-beam dosimetry and monitor-unit calculations [6, 7]. Between neighboring nodes, the response is evaluated by piecewise-linear interpolation. For each ray $j$ and radial sample $k$, the transport coefficient is the product of the geometric factor, tabulated depth response, and phantom support indicator. The BEV fluence value is held constant along that ray, giving

$$
q_{kj}=\mathbf{1}_{\Omega}(P_{kj})a_{kj}c_{\mathrm{TMR}}(\widehat r_{kj}),\qquad
(T_h f)_{kj}=q_{kj}f_j,\qquad\text{(7)}
$$

In Equation (7), the phantom-support indicator equals one inside the physical phantom box and zero outside. At each radial sample, water-equivalent depth is accumulated from the actual ray entry using the relative-density field. Density is trilinearly reconstructed from voxel-center samples; border values are extended to the physical box boundary and density is zero outside. Integration uses midpoint quadrature with subinterval lengths no greater than 0.50 mm. In the homogeneous-water phantom, water-equivalent depth equals geometric path length; in density-varying phantoms, it reflects the accumulated relative density. The second stage maps each patient-grid center to its BEV coordinates and source distance, then trilinearly samples the transported field. Sampling uses trilinear interpolation, zero extension, and an explicit finite BEV-support mask. Thus, for one beam, the implemented discrete forward map is

$$
D_h=R_h(T_hf)=B_hf,\qquad B_h=R_hT_h,\qquad\text{(8)}
$$

For multiple beams, the patient-grid dose fields from the individual beams are summed. The main transport-accuracy study uses a 64 × 64 BEV grid spanning $u,v\in[-160,160]$ mm and radial edges from 700 to 1050 mm, with 1 mm radial spacing. The multi-field fluence-fitting experiment uses 128 × 128 BEV maps over the same transverse bounds and radial edges from 600 to 1150 mm, also at 1 mm spacing, so the divergent rays cover the phantom for all beam directions.

### 2.3 Discretization and forward reference comparison

The BEV/radial transport result was compared with a direct evaluation of the same response-table surrogate at the centers of the patient grid. The direct path maps each patient point back to its BEV coordinates and source distance, evaluates the analytic test fluence there, and uses an independently computed water-equivalent depth. It therefore bypasses sampling the fluence on the finite BEV grid, radial accumulation, and BEV-to-patient resampling. For the water phantom, depth follows the clipped geometric path; for the synthetic layered phantom, the reference integrates the declared reconstructed density profile. Both paths use the same laboratory-table interpolant and geometric-divergence factor. The direct calculation is a numerical reference for the implemented surrogate, not an independent dose engine or measured dose.

At each patient-grid point, the direct reference is

$$
D_{\mathrm{ref}}(P)=a(u,v,r)c_{\mathrm{TMR}}(\widehat r(P))f(u,v),\qquad (u,v,r)=\mathrm{BEV}(P).\qquad\text{(10)}
$$

Two fixed BEV inputs were used in the transport study: a cone-shaped radial profile and a cosine-squared radially modulated profile. Both have a square aperture with half-width 100 mm; values outside it are zero. The cone is a project-defined smooth profile inspired by the published example, while the cosine-squared profile follows the stated radial form:

$$
\begin{aligned}
f_{\mathrm{cone}}(u,v)&=\max\left(1-\frac{\sqrt{u^2+v^2}}{100\sqrt{2}},0\right),\\
f_{\mathrm{mod}}(u,v)&=\cos^2\left(\frac{\pi\sqrt{u^2+v^2}}{20}\right),\qquad |u|,|v|\le100\;\mathrm{mm}.
\end{aligned}\qquad\text{(11)}
$$

The transport and reference fields were compared over the common 256 × 256 × 256 patient grid, with the same phantom and finite BEV support. We report the maximum absolute difference and the relative L2 difference. Since the patient grid is uniformly sampled, including the voxel-volume factor in both squared norms cancels:

$$
E_{\max}=\max_i|D_{h,i}-D_{\mathrm{ref},i}|,\qquad
E_{\mathrm{rel}}=\frac{\|D_h-D_{\mathrm{ref}}\|_2}{\|D_{\mathrm{ref}}\|_2}
=\sqrt{\frac{\sum_i\Delta V|D_{h,i}-D_{\mathrm{ref},i}|^2}{\sum_i\Delta V|D_{\mathrm{ref},i}|^2}}.\qquad\text{(12)}
$$

To quantify sampling sensitivity, BEV resolution was varied over 16 × 16, 32 × 32, and 64 × 64 while radial spacing remained 1 mm. Radial spacing was separately varied over 7 mm, 3.50 mm, and 1 mm while the BEV grid remained 64 × 64. The patient grid, phantom, beam, and analytic fluence input were held fixed in each refinement series. These full-volume tests were run for both inputs in homogeneous water; the 64 × 64, 1-mm configuration was also compared in the synthetic layered phantom. A separate direct-model sampling study evaluated only the central-axis depth curve and the lateral curve at the isocenter plane on 256^3, 512^3, and 1024^3 patient grids. The 1024^3 samples served as the finest-grid comparison; no full 3D dose volumes were allocated for that curve-only study. Detailed errors and curves are reported in `TMR Transport/results/lab_6x/TRANSPORT_REPORT.md` and `TMR Transport/results/lab_6x/Continous forward model resolution/REPORT.md`.

### 2.4 Discrete adjoint

The discrete forward operator is the composition of transport and resampling. Its Euclidean array transpose reverses the order of those stages:

$$
B_h=R_hT_h,\qquad B_h^T=T_h^TR_h^T.\qquad\text{(13)}
$$

For a patient-grid sensitivity field `y`, the fluence-space vector-Jacobian product is

$$
g_{\mathrm{manual}}=B_h^Ty=T_h^TR_h^Ty.\qquad\text{(14)}
$$

The resampling transpose, `R_h^T`, scatters each patient sensitivity to the same up to eight BEV/radial neighbors and with the same trilinear weights used by the forward gather. Repeated contributions are accumulated. Neighbors beyond zero padding are discarded without renormalizing the remaining interpolation weights, and points outside the half-open physical BEV support contribute zero. The transport transpose, `T_h^T`, multiplies these accumulated values by the precomputed ray coefficient and sums over radial samples for each BEV fluence coefficient. No additional radial-step, BEV-area, or patient-volume factor is inserted into this ordinary Euclidean array transpose; those factors are already distinct from the raw discrete transpose.

For the uniform grids, the corresponding volume-to-area weighted adjoint is also evaluated. It converts the Euclidean transpose using the ratio of patient voxel volume to BEV cell area:

$$
B_h^{\dagger}=M_f^{-1}B_h^TM_D=\frac{\Delta x\,\Delta y\,\Delta z}{\Delta u\,\Delta v}B_h^T=\frac{\Delta V}{\Delta A}B_h^T.\qquad\text{(15)}
$$

The primary comparison used the full water phantom with 256 × 256 × 256 patient samples at 1-mm spacing, a 64 × 64 BEV grid with 5-mm transverse spacing, 350 radial samples at 1-mm spacing, SAD 850 mm, and the existing cone fluence input. All calculations used CPU float64 and the laboratory-provided response table. Two patient-grid sensitivity probes were prescribed independently of any dose objective: a constant field equal to one, and a smooth signed field defined by `sin(2πx/Lx) + 0.50 cos(2πy/Ly) − 0.30 sin(2πz/Lz)`, evaluated at every patient-grid center. For each probe, the manual transpose was compared with (i) PyTorch autograd’s vector-Jacobian product of the scalar pairing between forward dose and the probe field and (ii) an explicitly assembled sparse matrix transpose. The scalar pairing was only a way to request the autograd derivative; it was not a fluence-fitting loss.

The full forward matrix has 16,777,216 patient rows and 4,096 fluence columns. Rather than allocate a dense matrix, which would require 512 GiB in float64, the implementation explicitly constructs sparse row blocks. Each patient row includes its interpolation weights multiplied by the corresponding ray coefficient; duplicate fluence columns are coalesced. Sparse products are then used to check both the forward output and the transpose result. Every patient row and fluence coefficient is included.

For any two fluence-space gradients, agreement is summarized by their relative L2 difference. The forward dot-product identity is checked with a norm-scaled residual:

$$
E_{ab}=\frac{\|g_a-g_b\|_2}{\|g_b\|_2},\qquad
\eta_{\mathrm{dot}}=\frac{|\langle B_hf,y\rangle-\langle f,B_h^Ty\rangle|}{\|B_hf\|_2\,\|y\|_2+\|f\|_2\,\|B_h^Ty\|_2}.\qquad\text{(16)}
$$

The full-grid comparison requires three-way relative L2 differences below 1 × 10⁻¹⁰ and norm-scaled dot residuals below 1 × 10⁻¹². The sparse-matrix forward result is also compared with the direct forward output. Supplementary 8 × 8 × 8 fixtures test unrotated water, water rotated by 23°, a density slab, and limited BEV support; they add component-wise dot identities and an objective-gradient central finite-difference check. These supplementary checks use a relative L2 tolerance of 5 × 10⁻¹² and a norm-scaled finite-difference tolerance of 1 × 10⁻⁸ at step 1 × 10⁻⁴. The figures, per-probe errors, matrix checks, and supplementary fixture results are stored in `Discrete Adjoint/results/cone_water_bev64/` and `Discrete Adjoint/results/tiny/`.

### 2.5 Fluence fitting

The fluence-fitting demonstration uses the homogeneous-water phantom described in Section 2.1. Its anatomy is represented by a `uint8` structure-label volume aligned voxel-for-voxel with the density volume: label 0 denotes normal tissue, label 1 the target, and label 2 the illustrative avoidance region. The Boolean target mask is derived from label 1; all voxels outside it form the non-target set, including the illustrative avoidance region. The optimization receives this three-dimensional mask as input and does not prescribe a particular target location or shape. In the reported example, the mask is a reproducible synthetic lobulated target: an ellipsoidal core centered at (0, 0, 15) mm with radii (9, 8, 7) mm and eight randomly placed spherical lobes of radius 4–6 mm, generated with seed 20261204. The mask remains fixed throughout optimization; it is a synthetic test structure rather than a CT segmentation.

Four synthetic fields are used: AP, PA, left lateral, and right lateral. For each field, target-voxel centers are transformed into that beam's BEV coordinates and binned onto a 128 × 128 grid spanning −160 mm to 160 mm in each transverse direction. This projection defines a beam-specific bixel support: the four supports contain 75, 74, 67, and 63 bixels, respectively. Each map is initialized to fluence amplitude 1 on its projected support and 0 elsewhere. The decision variables are the fluence values, while the target mask and projected supports are fixed. After every optimization update, fluence is projected onto the nonnegative orthant and set to zero outside the corresponding beam support.

The prescribed dose is 10 relative surrogate units in target voxels and zero in non-target voxels. Let the combined patient-grid dose be the sum of the four beam contributions, and let S denote the stacked beam-specific projected supports. The feasible fluence is nonnegative and zero outside S. Define the diagonal region-normalized weight matrix as follows:

$$
\min_{f\geq 0,\;f_j=0\ (j\notin\mathcal S)} F(f),\qquad
F(f)=\frac{1}{2}(B_h f-d^{\ast})^{T}W(B_h f-d^{\ast}),\qquad\text{(17)}
$$

The diagonal entries are

$$
W_{ii}=\begin{cases}
\alpha_T/|T|,&i\in T,\\
\alpha_N/|N|,&i\in N,
\end{cases}
\qquad\text{(18)}
$$

where the reported experiment uses αT = 3 and αN = 1. This normalization makes the target and non-target terms region means before applying their respective weights. The avoidance label is included in the non-target set and has no separate organ-at-risk penalty. No fluence-smoothness penalty is active in this experiment (λ = 0).

The same full-grid objective and initialization are used to compare three projected optimizers over 100 iterations: FISTA with quadratic upper-bound backtracking and restart; full-batch stochastic gradient descent (SGD) with learning rate 0.10 and no momentum; and full-batch SGD with learning rate 0.10, momentum 0.90, and dampening 0. Projection onto nonnegative fluence and the beam-specific support is applied after each update. The fluence maps have 2.5 mm nominal BEV bixel spacing. Dose values are relative surrogate units and are not calibrated to Gy. Optimizer outcomes for this configuration are reported in Section 3.4; run settings, summaries, and figures are saved in the corresponding [FISTA](Fluence%20Fitting/results/Constant%20Fluence%20Map_4%20Beam/FISTA/), [SGD without momentum](Fluence%20Fitting/results/Constant%20Fluence%20Map_4%20Beam/SGD%20no%20momentum%20lr0.1/), and [SGD with momentum](Fluence%20Fitting/results/Constant%20Fluence%20Map_4%20Beam/SGD%20momentum0.9%20lr0.1/) result directories. This is a numerical fitting demonstration, not a clinically calibrated treatment plan.


## 3. Results

### 3.1 Forward approximation

Report the current table of errors from `TMR Transport/results/lab_6x/TRANSPORT_REPORT.md`:

| Case | Max absolute difference | Relative volume-weighted L2 difference |
|---|---:|---:|
| Cone, water | 0.21 | 3.87% |
| Radially modulated, water | 1.01 | 15.95% |
| Cone, layered slab | 0.21 | 3.88% |
| Radially modulated, layered slab | 1.00 | 15.95% |

Interpretation: these numbers compare two numerical paths for the same response-table surrogate. 

### 3.2 Sampling refinement

Insert the BEV and radial refinement tables and figures from the TMR results report. Discuss map-dependent convergence and the observed stronger sensitivity of the radially modulated map to BEV resolution.

### 3.3 Adjoint verification

Use the full-grid report values:

| Sensitivity field | Manual vs autograd relative L2 | Manual vs explicit matrix relative L2 |
|---|---:|---:|
| Constant | $1.34\times10^{-16}$ | $4.13\times10^{-16}$ |
| Smooth signed nonuniform | $1.35\times10^{-16}$ | $4.25\times10^{-16}$ |

Also report autograd/matrix errors, norm-scaled dot residuals, and forward matrix check from the same report. State tolerances and clarify that agreement verifies discrete implementation consistency.

### 3.4 Fluence optimization

For the four-beam experiment (128 × 128 BEV maps, 100 iterations, target prescription 10, $\alpha_T=3$, $\alpha_N=1$), report:

| Optimizer | Objective, initial → final | Target mean | Target minimum | Non-target RMS |
|---|---:|---:|---:|---:|
| Projected FISTA | 75.78 → 0.26 | 10.00 | 8.21 | 0.54 |
| SGD, no momentum | 75.78 → 8.40 | 7.89 | 4.20 | 0.39 |
| SGD, momentum 0.90 | 75.78 → 0.47 | 9.93 | 7.35 | 0.52 |

FISTA and SGD with momentum approach the target mean within 100 iterations; plain SGD remains below prescription at the same learning rate. All three target minima remain below 10 because the objective does not impose a voxelwise or $D_{95}$ coverage constraint. The 60/20 and 3/1 weight pairs have the same relative ratio; the latter scales the data-fit objective and gradient by 1/20 when regularization is zero, so absolute objective values should not be compared across those weight scales without accounting for this factor.

## 4. Discussion

### 4.1 What the verification establishes

- Independent implementations of the **same discrete adjoint** agree to near machine precision for the tested inputs.
- Forward resampling accuracy depends on BEV map smoothness and sampling resolution.
- The optimization example demonstrates that the differentiable discrete model can support full-grid fluence updates.


### 4.2 Limitations and next studies

- Independently validate against measured data or a validated dose engine.
- Confirm TMR/TPR export metadata, normalization and measurement geometry.
- Add lateral scatter / kernel effects and clinically meaningful dose calibration as supported by the model.
- Study target coverage constraints (e.g. a carefully defined $D_{95}$ requirement), OAR objectives, apertures tied to target size, and clinically meaningful beam-angle selection.
- Include fluence smoothness regularization only with a specified discrete gradient $G$, units, and a scale-selection study for $\lambda$.
- Compare optimizers and step sizes using matched objectives, identical initialization, stopping criteria, and resource accounting.

## 5. Conclusion 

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
