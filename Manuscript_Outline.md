---
header-includes:
  - |
    \usepackage{caption}
    \usepackage{titlesec}
    \titleformat{\paragraph}[block]
      {\normalfont\normalsize\bfseries}{}{0pt}{}
    \titlespacing*{\paragraph}{0pt}{1.5ex}{0.8ex}
    \captionsetup[figure]{justification=centering,singlelinecheck=false}
    \captionsetup[table]{justification=centering,singlelinecheck=false}
  - |
    <style>
    table { border-collapse: collapse; }
    th, td { border: none !important; }
    thead { border-top: 2px solid; border-bottom: 1px solid; }
    tbody { border-bottom: 2px solid; }
    </style>
---
## Discretized Divergent-Beam Transport Model with Verified Adjoint for Fluence Optimization


## Abstract

1. **Background:** Fluence optimization requires repeated forward dose calculations and reliable gradients with respect to beamlet fluence.
2. **Purpose:** Implement a discretized divergent-beam transport surrogate and verify its discrete adjoint, then use it in fluence optimization.
3. **Methods:** Describe divergent-beam BEV geometry, density-dependent water-equivalent depth, Tissue Maximum Ratio(TMR) table lookup, BEV transport and resampling, $B_h=R_hT_h$, and $B_h^T=T_h^TR_h^T$. Compare a manual transpose with automatic differentiation and an explicitly assembled sparse operator; study the effects of BEV and radial sampling. Then fit nonnegative fluence maps for four synthetic beam directions on a water phantom, using a general 3D target mask, beam-specific BEV projections, and a weighted dose objective with different optimizers.
4. **Results:** Report surrogate forward discretization errors, full-grid adjoint agreement, and the multi-beam optimization with exact configurations.
5. **Conclusion:** The results support numerical consistency of the implemented discrete forward/adjoint pair and demonstrate feasibility of a prototype optimization loop; since all results are in relative units, additional physical calibration is required.


## Keywords

Divergent-beam transport; BEV Discretization; Discrete Adjoint; Automatic Differentiation; Fluence Map Optimization.

## 1. Introduction

Inverse treatment planning seeks beam parameters whose delivered dose best satisfies prescribed target and normal-tissue objectives. In fluence-map optimization, the decision variables are the intensities assigned to beam elements, and each candidate fluence map must be mapped to dose throughout the patient volume. This makes repeated dose evaluation and its derivative central computational components of the optimization loop. Beamlet-based methods commonly express this relationship through dose-influence data, while other approaches seek to reduce the cost of storing or repeatedly evaluating those data [1, 2]. The usefulness of an optimization result therefore depends not only on the optimizer, but also on whether the forward dose model and the gradient used to update fluence are mutually consistent.

For external-beam photon transport, beam-eye-view (BEV) coordinates provide a natural way to describe fluence across a field while accounting for the divergence of rays from a finite source. We use the patient volume coordinate system (PVCS) for Cartesian coordinates attached to the patient volume; the PVCS voxel grid is the discrete dose-sampling domain, distinct from the BEV fluence grid. Prior work has used BEV formulations with radiological depth and divergence corrections. In particular, the fluence-convolution broad-beam (FCBB) method combines a BEV fluence operation with ray tracing, while the non-voxel-based broad-beam (NVBB) framework develops a continuous formulation for direct treatment-parameter optimization [3, 4]. These methods motivate the present use of a divergent BEV-to-PVCS mapping. Tissue-maximum ratio (TMR) is an established depth-dose quantity used in photon-beam dose and monitor-unit calculations [6, 7]. In this work, a laboratory-provided 6X TMR table supplies the depth response, which is interpolated at the radiological depth calculated along each divergent ray. These references establish the dosimetric context for using TMR; they do not validate the provenance, normalization, or measurement conditions of the laboratory table used here. The response-table interpretation and sampling conventions are documented in Methods; because its normalization and measurement metadata have not yet been independently confirmed, the resulting dose is treated as a relative-unit research surrogate rather than an absolute dose in Gy. The implementation also omits the lateral-scatter convolution and the full physical dose model of NVBB.

Differentiable dose models introduce a second numerical requirement: the derivative must correspond to the discrete forward computation that is actually run. Sampling, interpolation, and boundary rules are part of that computation, so differentiating an idealized continuous expression alone does not guarantee the correct gradient for the implemented grid model. Reverse-mode automatic differentiation provides one route to sensitivities through a computational graph [5], while a manually constructed transpose makes the discrete operator structure explicit. Comparing these calculations, and checking them against an independently assembled sparse representation, provides a direct test of implementation consistency before gradients are used for fluence optimization.

This study develops and evaluates a divergent beam, BEV-based discrete transport surrogate with an explicit decomposition into transport and resampling operators. The scripts and results can be reproducible with https://github.com/tzhang-nb/Differentiable-Divergent-Beam-Transport. It examines how BEV and radial sampling affect agreement with a direct evaluation of the same surrogate, and verifies the manual discrete adjoint against both automatic differentiation and an explicit sparse-matrix transpose. Finally, it demonstrates nonnegative, multi-beam fluence optimization on a homogeneous water phantom using a supplied three-dimensional synthetic target mask and beam-specific BEV supports. The target mask is treated as an input to the optimization; for generosity, the example does not assume a fixed target geometry in the optimization method. The optimization experiment is intended to demonstrate the numerical pipeline, not clinical planning performance. Together, these studies assess discrete forward/adjoint consistency, sampling behavior, and feasibility of a prototype optimization loop, while leaving physical validation against measurements or an independently validated dose engine for future work.

## 2. Methods

### 2.1 Geometry settings

#### 2.1.1 PVCS and Beam Coordinates

The finite-source beam geometry and BEV coordinate construction are adapted from the non-voxel-based broad-beam (NVBB) framework [4]. In this implementation, the PVCS is a project-local Cartesian frame: $+x$ points toward patient left, $+y$ toward posterior, and $+z$ toward superior. These anatomical signs are consistent with the corresponding DICOM LPS directions, but the phantom is generated directly in the PVCS; no patient DICOM image affine or registration is applied. Physical point coordinates are stored in PVCS $(x,y,z)$ order, whereas voxel arrays use $[z,y,x]$ indexing. The phantom is a 256 mm cube centered at the origin, sampled on a $256^3$ PVCS grid with 1 mm isotropic voxels. Its density is homogeneous water with relative density one. The isocenter is at the origin.

Each beam is represented by an orthonormal basis $(\mathbf e_u,\mathbf e_v,\mathbf e_s)$, where $\mathbf e_s$ points from the source toward the isocenter and $\mathbf e_u,\mathbf e_v$ span the beam-eye-view (BEV) plane. The source-to-axis distance is $s=850\,\mathrm{mm}$, and the source is:

$$
\mathbf S=-s\mathbf e_s,\qquad\text{(1)}
$$

The four fields used in the optimization demonstration are defined by their source sides and central-axis directions in the project coordinate frame: AP enters from the anterior side ($y<0$) along $+y$; PA enters from the posterior side ($y>0$) along $-y$; the left-lateral field enters from patient left ($x>0$) along $-x$; and the right-lateral field enters from patient right ($x<0$) along $+x$. Each central axis intersects the isocenter. These names describe the synthetic geometry only; the fields are not prescribed clinical beam angles and are not machine gantry-angle settings.

#### 2.1.2 BEV Ray Mapping and Depth Coordinates

The BEV reference plane passes through the isocenter and is perpendicular to $\mathbf e_s$. Coordinates $(u,v)$, in millimetres, specify the intersection of a divergent ray with that plane. The source-to-reference-plane distance for an off-axis ray is

$$
r_0(u,v)=\sqrt{s^2+u^2+v^2},\qquad
\mathbf n(u,v)=\frac{s\mathbf e_s+u\mathbf e_u+v\mathbf e_v}{r_0(u,v)},\qquad\text{(2)}
$$

where $\mathbf n$ is the unit ray direction. A point at source distance $r>0$ along this ray is:

$$
\mathbf P(u,v,r)=\mathbf S+r\mathbf n(u,v),\qquad\text{(3)}
$$

Thus $r$ is Euclidean distance from the source, not depth measured from the phantom surface. Conversely, for a point $\mathbf P$ expressed in the PVCS, let $\mathbf w=\mathbf P-\mathbf S$. Its BEV coordinates and source distance are:

$$
u=s\frac{\mathbf w\cdot\mathbf e_u}{\mathbf w\cdot\mathbf e_s},\qquad
v=s\frac{\mathbf w\cdot\mathbf e_v}{\mathbf w\cdot\mathbf e_s},\qquad
r=\|\mathbf w\|_2,\qquad\text{(4)}
$$

provided the point is in front of the source plane ($\mathbf w\cdot\mathbf e_s>0$). This inverse map is a coordinate transformation used for sampling and target projection; it is not the transpose or adjoint of the dose operator.

The ray-box intersection gives the source distances $r_{\mathrm{entry}}$ and $r_{\mathrm{exit}}$ where the ray enters and leaves the phantom. Geometric path length inside the phantom is $r_{\mathrm{exit}}-r_{\mathrm{entry}}$. For a relative-density field $\rho_{\mathrm{rel}}$, water-equivalent depth at a point on the ray is instead:

$$
\widehat r(u,v,r)=\int_{r_{\mathrm{entry}}}^{r}
\rho_{\mathrm{rel}}\left(\mathbf P(u,v,t)\right)\,\mathrm{d}t,\qquad\text{(5)}
$$

with zero accumulated depth before entry or for a ray that misses the phantom. In the homogeneous-water fitting phantom, $\rho_{\mathrm{rel}}=1$, so water-equivalent depth equals the in-phantom geometric path length. The geometry settings are summarized in Table 1.
\clearpage
<p align="center">Table 1. Geometry Configurations</p>

| Parameter | Configuration |
|:--|:--|
| **Geometry and phantom** | |
| Phantom cases | 256 mm cube homogeneous water and slab layered phantom |
| Primary patient grid | $256^3$ voxel centers; 1 mm isotropic |
| Beam geometry | Finite source, SAD = 850 mm |
| **BEV sampling** | |
| Transverse sampling | $64^{2}, 128^{2}, 256^{2}$ centers; 5 mm, 2.5 mm, 1.25 mm spacing |
| Radial sampling | 350 steps; $r$ ranges [700,1050] mm; 1 mm spacing |
| Density quadrature | Forward transport depth integration: maximum 0.50 mm steps |
| **Interpolation and TMR** | |
| Density reconstruction | Trilinear; border extension inside, zero outside |
| BEV resampling | Trilinear; zero padding with support mask |
| TMR data | Lab 6X; 300 nodes; depth [0,598] mm; 2 mm spacing |
| TMR lookup | Piecewise linear |
| **Main transport: fluence and reference** | |
| Prescribed fluence | Relative-amplitude maps in square field, (1) a defined radial cone field; (2) a modulated fluence field. Formula peak = 1 |
| Dose reference | Direct evaluation at each patient-grid voxel center |
| **Numerical implementation** | |
| Precision | CPU `float64`; TMR file: `float32` |
| Fluence fitting optimizer | FISTA; SGD |

### 2.2 Forward Transport Surrogate

For each beam, the forward calculation maps a BEV fluence map to a relative dose field on the PVCS grid. It has two stages: (1)a ray-wise transport stage on the BEV grid, (2)interpolation from that grid to PVCS voxel centers. Geometry and density are fixed during fluence optimization, so the ray paths, radiological depths, and transport coefficients can be precomputed. At a BEV coordinate $(u,v)$ and source distance $r$, the volume element is related to the BEV coordinates by the divergent-ray Jacobian. The model uses its reciprocal as a geometric-divergence factor:

$$
J(u,v,r)=\frac{s r^2}{r_0(u,v)^3},\qquad
a(u,v,r)=\frac{1}{J(u,v,r)}=\frac{r_0(u,v)^3}{s r^2},\qquad\text{(6)}
$$

On the central axis, this factor reduces to $(s/r)^2$. It accounts for geometric divergence in this transport surrogate. The depth-response function $c_{\mathrm{TMR}}$ uses the laboratory-provided table identified as 6X TMR. TMR is an established depth-dose quantity in photon-beam dosimetry and monitor-unit calculations [6, 7]. Between neighboring nodes, the response is evaluated by piecewise-linear interpolation. For each ray $j$ and radial sample $k$, the transport coefficient is the product of the geometric factor, tabulated depth response, and phantom support indicator. The BEV fluence value is held constant along that ray, giving

$$
q_{kj}=\mathbf{1}_{\Omega}(P_{kj})a_{kj}c_{\mathrm{TMR}}(\widehat r_{kj}),\qquad
(T_h f)_{kj}=q_{kj}f_j,\qquad\text{(7)}
$$

In equation (7), the phantom-support indicator equals one inside the physical phantom box and zero outside. At each radial sample, water-equivalent depth is accumulated from the actual ray entry using the relative-density field. Density is trilinearly reconstructed from PVCS voxel-center samples; border values are extended to the physical box boundary and density is zero outside. Integration uses midpoint quadrature with subinterval lengths no greater than 0.50 mm. In the homogeneous-water phantom, water-equivalent depth equals geometric path length; in density-varying phantoms, it reflects the accumulated relative density. The second stage maps each PVCS voxel center to its BEV coordinates and source distance, then trilinearly samples the transported field. Sampling uses trilinear interpolation, zero extension, and an explicit finite BEV-support mask. Thus, for one beam, the implemented discrete forward map is:

$$
D_h=R_h(T_hf)=B_hf,\qquad B_h=R_hT_h,\qquad\text{(8)}
$$

For multiple beams, the PVCS-grid dose fields from the individual beams are summed. The main transport-accuracy study uses a 5 mm BEV grid and radial edges from 700 to 1050 mm, with 1 mm radial spacing. The multi-field fluence optimization experiment uses 2.5 mm resolution on BEV plane over the same transverse bounds and radial edges from 600 to 1150 mm, also at 1 mm spacing, so the divergent rays cover the phantom for all beam directions. The schematic of this work is illustrated in Figure 1.

![Geometry and forward/backward operators. (a) Divergent beam geometry and sampling. (b) Radiological depth and TMR lookup. (c) Discrete forward and backward operators.](<Figures/Figure 1.png>)



### 2.3 Discretization and Forward Reference Comparison

The BEV transport result was compared with a direct evaluation of the same TMR response surrogate at the centers of the PVCS grid to investigate the BEV sampling effect on dose calculation. The direct path maps each PVCS point back to its BEV coordinates and source distance, evaluates the analytic test fluence there, and uses an independently computed water-equivalent depth. It therefore bypasses sampling the fluence on the finite BEV grid, radial accumulation, and BEV-to-PVCS resampling. Theoretically its calculation can be continous by calculating every point in the phantom, but in realistic it needs to be discretized. The investigation of gird sampling size effect on direct dose calculation is in the repository, we used $128^3$, $256^3$, $512^3$, $1024^3$ grid sampling size, it turns out that the dose profiles are pretty much the same, you can check the analysis in the repository. So the $256^3$ PVCS grid size has been adopted for the rest of this work. At each PVCS grid point, the direct reference is

$$
D_{\mathrm{ref}}(P)=a(u,v,r)c_{\mathrm{TMR}}(\widehat r(P))f(u,v),\qquad (u,v,r)=\mathrm{BEV}(P).\qquad\text{(10)}
$$

Two fixed BEV fluence map inputs were used in sampling size study: a cone-shaped radial profile and a cosine-squared radially modulated profile. Both have a square aperture with half-width 100 mm; values outside it are zero. The cone is a defined smooth, while the cosine-squared profile follows the stated radial form:

$$
\begin{aligned}
f_{\mathrm{cone}}(u,v)&=\max\left(1-\frac{\sqrt{u^2+v^2}}{100\sqrt{2}},0\right),\\
f_{\mathrm{mod}}(u,v)&=\cos^2\left(\frac{\pi\sqrt{u^2+v^2}}{20}\right),
\end{aligned}\qquad\text{(11)}
$$

The transport and reference fields were compared over the $256^3$ PVCS grid, with the same phantom and finite BEV support. To quantify sampling sensitivity, BEV resolution was varied while radial spacing remained fixed. These full volume tests were run for both inputs in homogeneous water pahntom.


### 2.4 Discrete Adjoint

The discrete forward operator is the composition of transport and resampling. Its Euclidean array transpose reverses the order of those stages:

$$
B_h=R_hT_h,\qquad B_h^T=T_h^TR_h^T,\qquad\text{(12)}
$$

For a PVCS-grid sensitivity field $y$, the fluence space vector-Jacobian product is

$$
g_{\mathrm{manual}}=B_h^Ty=T_h^TR_h^Ty,\qquad\text{(13)}
$$

The resampling transpose  $R_h^T$  scatters each PVCS-grid sensitivity to the same up to eight BEV neighbors and with the same trilinear weights used by the forward gather. Repeated contributions are accumulated. Neighbors beyond zero padding are discarded without renormalizing the remaining interpolation weights, and points outside the half-open physical BEV support contribute zero. The transport transpose  $T_h^T$  multiplies these accumulated values by the precomputed ray coefficient and sums over radial samples for each BEV fluence coefficient. The primary comparison used the full water phantom and the existing cone fluence input. Two PVCS-grid sensitivity probes were prescribed independently of any dose objective: a constant field equal to one, and a smooth signed field defined by $sin(2πx/Lx) + 0.50 cos(2πy/Ly) − 0.30 sin(2πz/Lz)$, evaluated at every PVCS voxel center.

For each probe, the manual transpose was compared with (i) PyTorch autograd’s vector-Jacobian product [8] of the scalar pairing between forward dose and the probe field and (ii) an explicitly assembled sparse matrix transpose. The scalar pairing was only a way to request the autograd derivative; it was not a fluence optimization loss. The full forward matrix has 16,777,216 PVCS voxel rows and 4,096 fluence columns. Rather than allocate a dense matrix, which would require 512 GB in float64, the implementation explicitly constructs sparse row blocks. Each PVCS voxel row includes its interpolation weights multiplied by the corresponding ray coefficient; duplicate fluence columns are coalesced. Sparse products are then used to check both the forward output and the transpose result. Every PVCS voxel row and fluence coefficient is included, relative $L_2$ differences are defined as:

$$
E_{ab}=\frac{\|g_a-g_b\|_2}{\|g_b\|_2},\qquad\text{(14)}
$$

The full-grid comparison requires three methods relative L2 differences below $1 × 10^{-10}$.



### 2.5 Fluence Optimization

The fluence optimization demonstration uses the homogeneous water phantom described in Section 2.1. Its anatomy is represented by a uint8 structure-label volume aligned voxel-for-voxel with the density volume: label 0 denotes normal tissue, label 1 the target, and the rest can be representatives of OARs. The Boolean target mask is derived from label 1; all voxels outside it form the non-target. The optimization receives this three-dimensional mask as input and does not prescribe a particular target location or shape. In the reported example, the mask is a reproducible synthetic lobulated target. The visualization of mask is illustrated in Figure 2.

![Synthetic target mask used for fluence optimization. Axial, coronal, and sagittal slices pass through the target center. The three-dimensional view shows the target surface voxels in patient coordinates.](<Figures/Figure 2.png>)



In this work, four synthetic beam fields are used: AP, PA, LR, RL. For each field, target-voxel centers are projected into that beam's BEV coordinates and binned onto a 2.5 mm grid in each transverse direction. This projection defines a beam-specific bixel support. Each map is initialized to fluence amplitude 1 on its projected support and 0 elsewhere in this work, because there is no clinical meaning in this prototype, we need to make it more understandable. The decision variables are the fluence values, while the target mask and projected supports are fixed. After every optimization update, fluence is projected onto the nonnegative orthant and set to zero outside the corresponding beam support. For dose distribution comparison, a 8 beams configuration has also been applied to investigate the effect of BEV resolution, beam angle selection on dose distribution.

The prescribed dose is set as 10 relative surrogate units in target voxels and zero in non-target voxels for simplicity as well. Let the combined PVCS-grid dose be the sum of the four beam contributions. The feasible fluence is nonnegative and zero outside the stacked beam-specific projected supports. Define the objective function and diagonal region-normalized weight matrix as follows:

$$
\begin{aligned}
\min_f\quad & F(f)=\frac{1}{2}(B_h f-d^{\ast})^{T}W(B_h f-d^{\ast})+\frac{\lambda}{2}\left\lVert Gf\right\rVert_2^2,\\
\text{s.t.}\quad & f\geq 0,
\end{aligned}\qquad\text{(15)}
$$

The diagonal entries are

$$
W_{ii}=\begin{cases}
\alpha_T/|T|,&i\in T,\\
\alpha_N/|N|,&i\in N,
\end{cases}
\qquad\text{(16)}
$$

Here, $G$ is the discrete finite-difference gradient operator applied to each beam's BEV fluence map, which means that the second term is the regularization term to make the fluence map smoother. Because this study does not include separately OARs, all voxels outside the target are grouped into non-target region. We normalize the target and non-target penalty terms by their respective voxel counts. This prevents the larger non-target volume from dominating the objective simply because it contains more voxels. The coefficients $\alpha_{T}$ and $\alpha_{N}$ then set the relative importance of target coverage and dose outside the target.The current experiment uses $\alpha_{T}=3$ and $\alpha_{N}=1$. This normalization makes the target and non-target terms region means before applying their respective weights. No fluence-smoothness penalty is active in this experiment ($\lambda = 0$), so the regularization term does not affect the reported results.

The same full-grid objective and initialization are used to compare three projected optimizers over 100 iterations: FISTA with quadratic upper-bound backtracking [9] and restart [10]; full-batch stochastic gradient descent (SGD) without momentum [11]; and full-batch SGD with momentum [11, 12]. Projection onto nonnegative fluence and the beam-specific support is applied after each update. Dose values are relative surrogate units and are not calibrated to Gy.

## 3. Results

### 3.1 Adjoint Verification

The manually implemented discrete transpose was compared with the PyTorch autograd vector–Jacobian product and the transpose of an explicitly assembled sparse forward matrix for two independently prescribed PVCS-grid sensitivity fields: a constant field and a smooth, spatially varying signed field. The comparison covered all PVCS voxels and all fluence coefficients. For both fluence field inputs, the three gradient calculations agreed to within a relative $L_2$ difference of $4.3\times10^{-16}$; the maximum absolute difference between the manual and autograd gradients was below $2.8\times10^{-12}$ as you can see in Table 2. The agreement for the signed field additionally checks accumulation when positive and negative sensitivities contribute to the same fluence coefficients.

Figure 3 shows the fluence-space gradients from the three methods and their absolute differences for both fluence inputs. The maps visually overlap, while the difference panels remain at numerical roundoff levels. These results establish numerical consistency of the implemented discrete transpose for this configuration.

![Numerical verification of the discrete adjoint. Fluence gradients from the manual transpose, PyTorch autograd, and the explicit sparse matrix transpose are compared for (a) constant sensitivity ($y=1$) and (b) smooth nonuniform signed sensitivity. Absolute-difference maps are shown for each comparison.](<Figures/Figure 3.png>)



\clearpage
<p align="center">Table 2. Numerical verification</p>

| Sensitivity probe | Manual vs autograd relative $L_2$ | Manual vs matrix relative $L_2$ | Autograd vs matrix relative $L_2$ | Maximum absolute manual–autograd difference |
|---|---:|---:|---:|---:|
| Constant  | $1.34\times10^{-16}$ | $4.13\times10^{-16}$ | $4.12\times10^{-16}$ | $2.73\times10^{-12}$ |
| Nonuniform signed | $1.35\times10^{-16}$ | $4.25\times10^{-16}$ | $4.25\times10^{-16}$ | $1.82\times10^{-12}$ |



### 3.2 BEV Sampling Investigation

The effect of BEV sampling was evaluated against the direct reference in Equation (10) for the cone and radially modulated fluence maps defined in Equation (11). The full volume comparison used the homogeneous water phantom on the $256^3$ PVCS grid with 1 mm voxel spacing. The transverse BEV edges remained at $\pm160$ mm and the radial edges at 700 and 1050 mm. The transverse and radial resolutions were varied independently while the fluence functions, TMR table, and physical support remained fixed.

For a discrete dose field $D_h$ and direct reference $D_{\mathrm{ref}}$, the reported $L_{2}$ relative error was defined in Equation (14). Table 3 reports the resulting full grid differences as percentages.

<p align="center">Table 3. Full-volume BEV and radial sampling errors</p>

| Varied sampling | BEV spatial resolution (mm) | Radial spacing (mm) | Cone $L_2$ | Modulated $L_2$ |
|:---|---:|---:|---:|---:|
| Transverse | 5 | 1 | 3.87% | 15.95% |
| Transverse | 2.5 | 1 | 2.77% | 8.07% |
| Transverse | 1.25 | 1 | 2.01% | 5.28% |
| Radial | 2.5 | 7 | 4.88% | 9.03% |
| Radial | 2.5 | 3.5 | 3.56% | 8.38% |
| Radial | 2.5 | 1 | 2.77% | 8.07% |

At a fixed radial spacing of 1 mm, increasing the transverse grid from $64^2$ to $256^2$ reduced the full volume relative difference from 3.87% to 2.01% for the cone and from 15.95% to 5.28% for the radially modulated map. At 2.5 mm BEV spatial resolution, the corresponding differences were 2.77% and 8.07%. The modulated map contains rapid oscillations with transverse radius, making its representation more sensitive to transverse sampling. With the transverse grid fixed at $128^2$, reducing the radial spacing from 7 to 1 mm reduced the cone difference from 4.88% to 2.77% and the modulated difference from 9.03% to 8.07%. The smaller change for the modulated map indicates that radial refinement alone leaves a substantial discrepancy at this transverse resolution.


Additional profile comparisons used $64^2$, $128^2$, and $256^2$ transverse centers with 1 mm radial spacing. Figures 4 and 5 show the depth and lateral profiles for the cone and radially modulated fluence inputs, respectively. The depth profile was evaluated at $x=y=0.5$ mm and the lateral profile at $y=0.5$ mm and a depth of 99.5 mm from phantom entry. These profile errors are calculated over the individual lines.

<p align="center">Table 4. Relative errors for depth and lateral profiles</p>

| BEV resolution(mm) | Cone depth | Cone lateral | Modulated depth | Modulated lateral |
|---|---:|---:|---:|---:|
| 5 | 1.98% | 2.79% | 26.76% | 17.80% |
| 2.5 | 0.72% | 2.00% | 6.19% | 8.72% |
| 1.25 | 0.10% | 1.64% | 0.54% | 6.42% |

Table 4 summarizes the relative $L_2$ differences along these profiles. For the cone, the depth and lateral differences decreased from 1.98% and 2.79% at $64^2$ grid to 0.10% and 1.64% at $256^2$ grid. For the modulated input, the depth difference decreased from 26.76% to 0.54%, while the lateral difference decreased from 17.80% to 6.42%. The largest lateral discrepancy occurred near the aperture edge at $x=96.5$ mm for all three grids. The abrupt aperture truncation contributes to this localized discrepancy. The profile results show that the benefit of transverse refinement depends on both the fluence map and the region sampled.

![Dose profile under different BEV spatial resolutions with cone fluence input in homogeneous water phantom. Left panel shows depth profile at $x=y=0.5$ mm. Right panel shows lateral profile at $y=0.5$ mm and 99.5 mm depth. Curves compare $64^2$, $128^2$, and $256^2$ BEV grids with the direct reference.](<Figures/Figure 4.png>)

![Dose profile under different BEV spatial resolutions with radially modulated input in homogeneous water phantom. Left panel shows depth profile at $x=y=0.5$ mm. Right panel shows lateral profile at $y=0.5$ mm and 99.5 mm depth. Curves compare $64^2$, $128^2$, and $256^2$ BEV grids with the direct reference.](<Figures/Figure 5.png>)

### 3.3 Fluence Optimization

#### 3.3.1 Optimization Convergence

First we used a 4 beams configuration experiment to compare different optimizers: projected FISTA, full-batch SGD, and SGD with momentum using the objective in Equation (15), with $\alpha_T=3$, $\alpha_N=1$, and $\lambda=0$. All three runs used the same target-projection initialization with maximum 100 iterations. SGD used a learning rate of 0.1, with momentum 0 or 0.9, because we used the whole grid for gradient descent so SGD is actually GD. FISTA used quadratic backtracking and restart.

Figure 6 demonstrates the convergence analysis. The common initial objective was 75.7784. After 100 iterations, FISTA reached 0.2618, SGD with momentum reached 0.4668, both nearly converged and SGD without momentum reached 8.4037. The momentum run showed a transient increase after its initial decrease. These results compare progress per iteration for the specified settings. FISTA backtracking can require additional function evaluations, so the curves do not establish a wall-clock speed advantage.

![Convergence analysis for four-beam FISTA, SGD, and SGD with momentum with maximum 100 iterations.](<Figures/Figure 6.png>){width=90%}

#### 3.3.2 4 Beams Fluence Optimization

Specically, we can take FISTA's result for analysis. For the 4 beams FISTA run, the target mean dose increased from 2.893 to 10.002 relative surrogate units, close to the prescribed value of 10. Figure 7 shows the optimized dose in three orthogonal sections through the target region. Figure 8 shows the initial and optimized beam-specific fluence maps. The target-projected support was fixed during optimization, and all fluence values remained nonnegative. From the axial section, the dose conformity seems not optimal as other two sections, mainly because all beams are arranged in the axial plane. The coronal and sagittal views appear more conformal due to they are showed in beam's eye view. This difference reflects the directional dependence of the coplanar beam geometry. And from Figure 8, we can find the typical IMRT optimization pattern as different fluence intensity on each BEV pixel.

![Optimized 4 beams dose distribution in axial, coronal, and sagittal sections. The cyan contour marks the target.](<Figures/Figure 7.png>){width=85%}

![Initial and optimized fluence maps for the four beam directions.](<Figures/Figure 8.png>){height=4in}

#### 3.3.3 Effect of Beam Configuration

To investigate how the number of incident beam directions influences fluence optimization and dose conformity, the 4 beams configuration was extended to an 8 beams configuration with an angular separation of 45°. In the 4 beams arrangement, dose is delivered from four orthogonal directions, which limits the angular freedom available to the optimizer. Introducing four additional oblique beams provides more opportunities to shape the cumulative dose distribution through the superposition of individual beam contributions. Both configurations use the same target mask, prescription, objective weights, and FISTA optimizer. However, the 8 beams configuration also uses a finer BEV sampling size (1.25 mm), so the observed differences reflect the combined effects of angular and transverse sampling. Its optimized dose sections are compared with the 4 beams result in Figure 9, and the corresponding target DVHs comparsion are shown in Figure 10. Figure 11 shows the initial and optimized fluence maps for the eight beam directions. The first two rows show initialization and the last two rows show the optimized maps, using a common color scale. Basically we can see a optimal conformity in this current 8 beams configuration.

Table 5 reports dose metrics for target coverage and conformity evaluations at the prescription of 10 relative units. Here $V_{100}$ is the fraction of target voxels at or above prescription, and $D_{95}$ is the dose received by at least 95% of the target. The Paddick conformity index (CI) was evaluated using the 95% prescription isodose [13]. Let $T$ denote the target volume and $P_{95}=\{i:d_i\geq0.95D_{\mathrm{p}}\}$ denote the volume receiving at least 95% of the prescription over the full phantom. With $D_{\mathrm{p}}=10$, the threshold is 9.5 relative units. The index is:

$$
CI_{95}=\frac{|T\cap P_{95}|^2}{|T|\,|P_{95}|},\qquad\text{(17)}
$$

The index ranges from 0 to 1 for nonempty volumes. A value of 1 indicates complete target coverage with no dose at or above the threshold outside the target. Lower values can reflect undercoverage, dose spill, or both. Equal voxel volumes allow the volumes to be calculated from voxel counts. The 8 beams result had higher $V_{100}$ and $CI_{95}$, while $D_{95}$ and the target mean were similar.

<p align="center">Table 5. Dose metrics in different beam configurations</p>

| Configuration | Target mean | $D_{95}$ | $V_{100}$ | $CI_{95}$ |
|---|---:|---:|---:|---:|
| 4 Beams | 10.002 | 9.530 | 57.53% | 0.696 |
| 8 Beams | 10.024 | 9.560 | 64.92% | 0.906 |
\clearpage

![Optimized dose distributions sections for 4 and 8 beams.](<Figures/Figure 9.png>){width=75%}



![Target DVHs comparison for the optimized 4 and 8 beams configurations.](<Figures/Figure 10.png>){width=85%}



![Initial and optimized fluence maps for the 8 beams directions.](<Figures/Figure 11.png>){width=95%}

\clearpage


## 4. Discussion

The agreement between the manual transpose, automatic differentiation, and the explicit sparse-matrix transpose supports the numerical consistency of the discrete transport model. The signed sensitivity test also checks the accumulation of positive and negative contributions to each fluence coefficient. These checks establish consistency with the implemented forward operator under the tested conditions but they do not establish the physical accuracy of the dose surrogate.

The sampling results show that transverse resolution is particularly important for spatially modulated fluence. Refining the radial spacing reduced the full volume discrepancy, but its effect on the modulated input was smaller at the fixed transverse resolution. The profile comparisons also showed residual differences near the aperture edge, where interpolation must represent an abrupt change in fluence. Sampling should therefore be selected with both the spatial variation of the input and the computational cost in mind.

In current fluence optimization experiment, FISTA with backline search reached a lower objective after 100 iterations than the tested full-batch gradient methods. Backtracking can require additional evaluations, so iteration counts alone do not establish a runtime advantage. The 4 beams result showed dose extension along the beam paths in the axial section, while the coronal and sagittal sections appeared more conformal near the target. This directional appearance is consistent with the coplanar beam geometry and the restricted superior–inferior extent of the fields. The three-dimensional comparison showed a higher $CI_{95}$ for 8 beams (0.906 versus 0.696), with similar target mean doses. The 8 beams run also used a finer BEV pitch, so the contributions of angular and transverse sampling cannot be separated from these results.

The objective formulation offers another explanation for the coverage–conformity trade-off. Averaging the non-target penalty over the full phantom can dilute the contribution of dose near the target. Exploratory tests restricted the non-target penalty to a 5 mm target-shaped margin. Target coverage remained sensitive to the relative weights and normalization of the two regions. For example, still with voxel-count averaging and $\alpha_T=10$, the margin experiment yielded a target $D_{95}$ of 8.58, compared with 9.56 for the no-margin baseline but with better dose conformity visually. These findings motivate further study of margin thickness(or ring structure) and penalty weights. Another possible extension is to use separate overdosing and underdosing thresholds. An underdosing threshold for the target could penalize undercoverage, while an overdosing threshold could limit excess dose within the target. An overdosing threshold in the surrounding margin could additionally control spill. These choices require systematic evaluation against coverage, conformity, and non-target dose. The current experiments use a synthetic target in homogeneous water and relative dose units. Validation against measurements or a validated dose engine, heterogeneous phantom tests, and explicit organ-at-risk objectives remain important next steps.

## 5. Conclusion

The implemented divergent-beam surrogate has a numerically verified discrete transpose and supports a first full-grid constrained fluence optimization demonstration. Current results show internal numerical consistency and optimization feasibility under synthetic assumptions. Physical and clinical validity remain open and require independent calibration and validation.



## References

1. Oelfke, U., and Bortfeld, T. “Inverse planning for photon and proton beams.” *Medical Dosimetry* 26, no. 2 (2001): 113–124. https://doi.org/10.1016/S0958-3947(01)00057-7.
2. Jeleń, U., Söhn, M., and Alber, M. “A finite size pencil beam for IMRT dose optimization.” *Physics in Medicine & Biology* 50, no. 8 (2005): 1747–1766. https://doi.org/10.1088/0031-9155/50/8/009.
3. Lu, W., and Chen, M. “Fluence-convolution broad-beam (FCBB) dose calculation.” *Physics in Medicine & Biology* 55, no. 23 (2010): 7211–7229. https://doi.org/10.1088/0031-9155/55/23/003.
4. Lu, W. “A non-voxel-based broad-beam (NVBB) framework for IMRT treatment planning.” *Physics in Medicine & Biology* 55, no. 23 (2010): 7175–7210. https://doi.org/10.1088/0031-9155/55/23/002.
5. Giles, M. B. “An extended collection of matrix derivative results for forward and reverse mode automatic differentiation.” Oxford University Computing Laboratory, Numerical Analysis Group Report NA-08/01 (2008). https://people.maths.ox.ac.uk/gilesm/files/NA-08-01.pdf.
6. Gibbons, J. P., Antolak, J. A., Followill, D. S., et al. “Monitor unit calculations for external photon and electron beams: Report of the AAPM Therapy Physics Committee Task Group No. 71.” *Medical Physics* 41, no. 3 (2014): 031501. https://doi.org/10.1118/1.4864244.
7. Khan, F. M., Sewchand, W., Lee, J., and Williamson, J. F. “Revision of tissue-maximum ratio and scatter-maximum ratio concepts for cobalt 60 and higher energy x-ray beams.” *Medical Physics* 7, no. 3 (1980): 230–237. https://doi.org/10.1118/1.594648.
8. Paszke, A., Gross, S., Chintala, S., Chanan, G., Yang, E., DeVito, Z., Lin, Z., Desmaison, A., Antiga, L., and Lerer, A. “Automatic differentiation in PyTorch.” In *NIPS 2017 Workshop on Autodiff*, 2017.
9. Beck, A., and Teboulle, M. “A fast iterative shrinkage-thresholding algorithm for linear inverse problems.” *SIAM Journal on Imaging Sciences* 2, no. 1 (2009): 183–202. https://doi.org/10.1137/080716542.
10. O’Donoghue, B., and Candès, E. “Adaptive restart for accelerated gradient schemes.” *Foundations of Computational Mathematics* 15, no. 3 (2015): 715–732. https://doi.org/10.1007/s10208-013-9150-3.
11. Bottou, L., Curtis, F. E., and Nocedal, J. “Optimization methods for large-scale machine learning.” *SIAM Review* 60, no. 2 (2018): 223–311. https://doi.org/10.1137/16M1080173.
12. Polyak, B. T. “Some methods of speeding up the convergence of iteration methods.” *USSR Computational Mathematics and Mathematical Physics* 4, no. 5 (1964): 1–17. https://doi.org/10.1016/0041-5553(64)90137-5.

13. Paddick, I. “A simple scoring ratio to index the conformity of radiosurgical treatment plans. Technical note.” *Journal of Neurosurgery* 93, Suppl. 3 (2000): 219–222. https://pubmed.ncbi.nlm.nih.gov/11143252/.
