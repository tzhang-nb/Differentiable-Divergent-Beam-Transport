# Table-driven transport: Methods and proposed comparison protocol

Implementation reading order: `transport.py` contains laboratory data loading, table arithmetic, grid sampling, forward operators, and the layered phantom; `run_transport.py` runs experiments and plotting; `test_transport.py` verifies the implementation. The established geometry is imported from `../Geometry/geometry.py`. Run `python run_transport.py` for the main study, `--experiment layered` for circular fields, `--experiment all` for both forward studies, `--experiment profiles` for BEV refinement, `--test-only` for the 60 forward/geometry checks, or `--plot-only` for the laboratory curve alone. `compare_direct_resolution.py` separately studies direct-model output sampling.

## 1. Scope and assumptions

All response curves, forward fields, numerical comparisons, and research conclusions use the laboratory-provided 6X TMR table. The water and slab density phantoms remain controlled numerical test cases for the lab-table model.

The same lab response is used in forward transport, direct same-model references, and the separately sampled continuous adjoint. All outputs use relative units. Patient density, beam geometry, and the table are fixed; fluence amplitudes are the variable input. No lateral convolution or full physical dose engine is implemented.

The raw lab data are used under explicit coordinate, decoding, and zero-value assumptions detailed below. The lab's normalization and measurement/export conventions remain unconfirmed. These open metadata questions do not prevent numerical implementation under the recorded convention, but limit its physical interpretation.

The existing `../Geometry/geometry.py` supplies the beam coordinate maps and phantom factory. The production defaults and full transport runner use SAD=850 mm and a 256³, 1-mm phantom, aligned with the cited commissioning/homogeneous-water setup. Individual analytic unit checks use an explicitly smaller 100-mm, 40³ phantom to remain fast; they retain the production SAD. The piecewise-constant density sampler remains available; the transport implementation introduces an explicitly different trilinear reconstruction.

## 2. Geometry, arrays, and interpolation

For the primary transport calculation, the source is $S=-s e_s$, with $s=850$ mm and isocenter at the origin. For the zero-angle beam,

$$
r_0=\sqrt{s^2+u^2+v^2},\qquad
P(u,v,r)=S+r\frac{s e_s+u e_u+v e_v}{r_0},



J=\frac{s r^2}{r_0^3},\qquad a=\frac1J.
$$

The primary patient box is $[-128,128)^3$ mm, with $256^3$ center samples at 1-mm spacing, stored as `[z,y,x]`. The BEV array is `[radial,v,u]`, with 64 u centers and 64 v centers between edges -160 and 160 mm (5-mm spacing); radial edges are 700 and 1050 mm with 1-mm cells. These BEV bounds/resolutions are project-selected numerical settings, not paper parameters. Fluence is `[v,u]`. Radiological integration excludes all upstream vacuum. Analytic unit tests may request the separate 100-mm, 40³ fixture.

For a regular grid with lower physical edge $x_L$, spacing $\Delta x$, and $N_x$ cells, the continuous center index and normalized coordinate are

$$
i_x=\frac{x-(x_L+\Delta x/2)}{\Delta x},\qquad
x_n=\frac{2(i_x+1/2)}{N_x}-1
=2\frac{x-x_L}{N_x\Delta x}-1.
$$

Every trilinear call specifies `align_corners=False`. Density query vectors are `(x_n,y_n,z_n)` for `[z,y,x]` input; BEV query vectors are `(u_n,v_n,r_n)` for `[radial,v,u]` input.

**Density boundary rule:** continue outermost center values to the physical boundary using border padding, then set density to zero outside the half-open physical box. This preserves constant water inside the entire box, including the half-cell margin.

**Transport/resampling boundary rule:** q is zero outside the physical phantom. Resampling uses the zero-extended BEV center interpolant and an explicit finite BEV edge-box mask. This can create finite-grid approximation effects near a body interface; these belong to the numerical model and are not hidden by output normalization.

## 3. Water-equivalent depth

**Main-experiment update:** the `slab` dose case now uses the FCBB-inspired
multi-material stack in `transport.py`. The single density-2 slab
derivation below describes only the retained small analytic unit-test fixture.
For the main stack, the reference exactly integrates its center-sampled,
piecewise-linear density profile (constant extension to the outer physical
edges), divided by the ray's axial direction cosine. Integration starts at
the actual ray entry, including side-face entry. Sharp-layer and reconstructed
profiles are compared separately.

For each ray, the slab intersection algorithm determines exact entry and exit distances. At every radial sample,

$$
\widehat r(u,v,r)=
\int_{r_{\mathrm{entry}}}^{\min(r,r_{\mathrm{exit}})}
\rho_{\mathrm{rel}}^{\mathrm{tri}}(P(u,v,t))\,dt,
$$

with zero depth before entry or for a missed ray. Density is dimensionless and the result is water-equivalent mm. The superscript tri identifies the declared trilinear reconstruction.

Integration proceeds through consecutive radial target intervals. Each interval is clipped to entry/exit before midpoint subdivision. The first interval ends at the first sample center and includes the partial path from entry. Subinterval lengths do not exceed the specified maximum (0.50 mm by default). Interval contributions are cumulatively summed along radial distance.

For uniform water, the independent reference is the clipped geometric path. For the slab, reconstructing voxel centers creates ramps over $[-11.25,-8.75]$ and $[8.75,11.25]$ mm, rather than sharp jumps at +/-10 mm. At the unrotated upstream-entry fixture, let $z$ be the endpoint axial coordinate and $n_z$ the ray's axial unit-direction component:

$$
\widehat r_{\mathrm{tri}}=\frac{z+50+E(z)}{n_z},



E(z)=\frac{(z+11.25)_+^2-(z+8.75)_+^2-(z-8.75)_+^2+(z-11.25)_+^2}{5},
$$

where $(x)_+=\max(x,0)$. The ideal sharp slab instead has excess depth $\operatorname{clip}(z+10,0,20)/n_z$. Comparisons with both references distinguish density-representation error from quadrature error. The slab oracle is restricted to zero-angle rays entering through the upstream z face.

## 4. Laboratory-provided 6X TMR response

The original files are `data/TPRTable10x10_bg0.header` and `.img`. The user identifies them as 6X TMR data; the header itself does not specify beam quality. `transport.py` decodes the 1,200-byte payload as 300 little-endian float32 values and promotes them to CPU float64 without rescaling. It reads x spacing 0.20 and x start 0 with `LinearMeasureUnit=cm`, and assumes

$$
d_i=10(x_{\mathrm{start}}+i\,x_{\mathrm{pixdim}})\;\mathrm{mm},\quad i=0,\ldots,299.
$$

Thus the depth nodes are 0–598 mm at 2-mm spacing. No half-cell shift is introduced. The transport model interprets this coordinate as water-equivalent depth. Lookup uses the **piecewise-linear interpolant of the original nodes**. There is no fitted analytic generator or known interpolation-error reference for this table. Out-of-range depths raise an error.

The first stored value c(0)=0 is retained. For depths between 0 and 2 mm, the model therefore uses the line from that zero to the original next value. The sampled maximum is 1.04 at 18 mm; it is not divided out. No smoothing, zero replacement, extrapolation, or peak normalization is applied. Input metadata record SHA-256 hashes of both original files.

Pending lab confirmation: normalization reference and response scale; whether the first zero is physical or a placeholder; exact node coordinate and byte-order conventions; TMR/TPR export interpretation; field size and measurement conditions. The filename hints at 10x10, but does not establish all those conditions. Reported sampled peak depth is conditional on the coordinate convention; it is not an independently established physical dmax. The output remains a relative-dose surrogate without Gy calibration.

## 5. Discrete forward

For ray j and radial center k,

$$
q_{kj}=\mathbf1_\Omega(P_{kj})a_{kj}c_{\mathrm{tab}}(\widehat r_{kj}),
\qquad (T_hf)_{kj}=q_{kj}f_j.
$$

Patient-grid coordinates are mapped to BEV coordinates with the existing inverse map, normalized relative to the BEV input grid, and sampled by trilinear gather:

$$
d_h=R_h(T_hf_h)=B_hf_h.
$$

q is precomputed and independent of fluence. Its construction does not need gradients with respect to fixed geometry/density. The f-to-output chain retains ordinary PyTorch autograd. No output-maximum normalization or additive correction is used. Signed f arrays are permitted for algebraic tests; future physically constrained fitting will enforce nonnegative fluence.

Two paper-inspired continuous test inputs are used. Figure 6 does not specify a closed-form fluence map, so its cone-shaped map is represented by the explicitly project-defined radial profile

$$
f_{\mathrm{cone}}(u,v)=\max\left(1-\frac{\sqrt{u^2+v^2}}{100\sqrt2},0\right),
$$

inside the square aperture $|u|,|v|\le100$ mm and zero outside. The Figure 7 map follows the stated formula exactly:

$$
f_{\mathrm{rings}}(u,v)=\cos^2\left(\frac{\pi\sqrt{u^2+v^2}}{20}\right),
$$

also inside the 20×20 cm² square aperture and zero outside. Both maps have unit peak and are relative amplitudes, not area-integrated energy. They remain fixed as continuous functions across BEV-resolution comparisons.

The direct patient-grid reference is evaluated independently from BEV sampling:

$$
D_{\mathrm{ref}}(P)=a(P)c_{\mathrm{tab}}(\widehat r(P))f(u(P),v(P)).
$$

Comparing the discrete BEV transport/resampling result against this expression measures numerical discretization of the same dose surrogate. It does not compare against an independent CCCS engine or measured dose.

### 5.1 Separate discrete backward stage

The exact discrete transpose, weighted adjoint, explicit-matrix check,
objective gradient derivation, and 10 dedicated tests are now maintained in
[Discrete Adjoint](<../Discrete Adjoint/README.md>). See its
[methods](<../Discrete Adjoint/Methods.md>) and
[results](<../Discrete Adjoint/results/REPORT.md>).
The forward code in this folder is the shared reference imported by that stage.
Run `python run_adjoint.py` inside `../Discrete Adjoint` to reproduce it.

## 6. Continuous adjoint derivation

Let $U$ be the finite fluence-plane domain and $\Omega$ the common patient volume covered by its rays. Write $I(u,v)$ for the in-body radial interval. For the continuous surrogate,

$$
(\mathcal Bf)(P(u,v,r))=a\,c_{\mathrm{tab}}(\widehat r)f(u,v).
$$

With fluence-area and patient-volume inner products,

$$
\begin{aligned}
\langle\mathcal Bf,y\rangle_\Omega
&=\int_\Omega (\mathcal Bf)(x)y(x)\,dV\\
&=\int_U\int_{I(u,v)}
a\,c_{\mathrm{tab}}(\widehat r)f(u,v)y(P)\,\frac1a\,dr\,du\,dv\\
&=\int_U f(u,v)\left[\int_{I(u,v)}
c_{\mathrm{tab}}(\widehat r)y(P)\,dr\right]du\,dv.
\end{aligned}
$$

Hence

$$
(\mathcal B^\dagger y)(u,v)=\int_{I(u,v)}
c_{\mathrm{tab}}(\widehat r(u,v,r))y(P(u,v,r))\,dr.
$$

The a factor cancels with the volume Jacobian, and f can be moved outside the radial integral because it is constant along a fixed ray. The integration domains and support masks must be identical on both sides. This is an area/volume adjoint, not the raw-array transpose.

The independently sampled implementation fits separate midpoint intervals to each ray's exact entry/exit. It reconstructs the patient test field with trilinear border interpolation inside the physical box and zero outside. The input y consists of field samples; it must not already include a patient-volume quadrature factor. This baseline reads y along rays and integrates c*y; it never calls R transpose. Its output samples the continuous-adjoint field on the supplied u/v nodes.

For y=1 in uniform water, depth equals ray length, so the independent integral oracle is the exact antiderivative of the piecewise-linear table over the in-body path. A Gaussian y field is additionally shown as a qualitative sampled-adjoint example. Neither is a completed discrete-adjoint consistency study.

## 7. Checks and acceptance criteria

This folder's runner has 60 checks: 15 geometry checks and 45 transport
checks. They cover laboratory decoding, table arithmetic, sampling, depth
integration, the forward, continuous integration, and layered references.
The 10 discrete-backward tests are in `../Discrete Adjoint/test_adjoint.py`.
That stage's runner combines all 70 checks and records its own test log.

Representative predeclared criteria:

| Check | Acceptance criterion | Basis |
|---|---|---|
| Normalized coordinates | max absolute difference < 1e-14 | Explicit coordinate arithmetic in CPU float64 |
| Affine patient sampling | < 1e-13 | Trilinear interpolation reproduces affine fields in the center interior |
| Water path integration | max absolute difference < 2e-10 mm | Constant-density analytic path plus floating-point arithmetic |
| Reconstructed slab integral check | < 2.00e-3 mm at the test's 0.10-mm step | Midpoint quadrature against the declared ramp-profile oracle |
| Table nodes | < 1e-15 | Reproduction of supplied knots |
| Affine BEV resampling | < 2e-12 | Independent u/v/r affine function |
| Forward superposition | max absolute difference < 2e-13 | Fixed linear operations and floating-point summation |

Tolerances are numerical test criteria selected for this fixture, not measured errors, universal standards, or clinical acceptance limits. Actual values and raw refinement observations are recorded in results/lab_6x/. Lab integration is checked against independent trapezoids over the original nodes. No independently established continuous response is available for quantifying the source table interpolation error. A zero error on an aligned constant-density case does not imply zero error in general.

## 8. Research question, completed checks, and remaining comparison protocol

**Proposed question for mentor confirmation:** How do BEV/radial sampling and patient-grid resampling affect the difference between a separately sampled continuous adjoint and the weighted adjoint of the implemented forward, and when does that difference affect nonnegative fluence fitting?

The protocol is proposed, not recorded as already agreed with the mentor:

1. Freeze physical domains, fluence/field definitions, selected lab table, density reconstruction, and boundary rules.
2. **Implemented and checked on tiny cases:** the exact discrete transpose $B_h^T=T_h^TR_h^T$, using the matched R gather weights/support in a scatter-add transpose.
3. **Verified on tiny cases:** manual backward, autograd, an explicit B matrix, signed/localized probes, component/full dot identities, and a quadratic-objective directional derivative. Reproduce with `python run_adjoint.py` in the sibling folder; see [the numerical report](<../Discrete Adjoint/results/REPORT.md>).
4. **Implemented and algebraically checked:** positive center-cell weights $M_f=\Delta u\Delta v\,I$ and $M_D=\Delta x\Delta y\Delta z\,I$, with $A_h=M_f^{-1}B_h^TM_D$. This is a discrete weighted identity check.
5. Compare $A_hy_h$ with the independent sampled continuous integral for samples of common physical fields. Record weighted norms and inner-product residuals; do not compare raw norms across differently sized arrays.
6. Vary BEV spacing, radial spacing, and patient evaluation spacing one at a time before combinations. Hold the physical density reconstruction fixed when changing the evaluation grid; density-representation refinement is a separate factor.
7. Use homogeneous on-axis/off-axis, slab, and narrow-feature/boundary cases. Retain negligible discrepancies and nonmonotone trends.
8. After derivative verification, compare fitting under matched objectives, weights, initialization, step policy, and stopping criteria. Separate forward approximation, derivative, and optimization errors.

## 9. Source attribution and limits

### FCBB-inspired layered experiment

The main outer geometry is unchanged: 256 mm cube, 1 mm patient grid, SAD
850 mm. From the entrance, the layer thicknesses in mm are
15, 16, 16, 16, 96, 16, 16, 16, 16, 16, 17, in material order
A, M, B, M, L, M, B, A, B, M, A. Their sum is 256 mm. Synthetic
water-relative coefficients are A=0.95, M=1.00, B=1.60 and L=0.30. Only
the material order and the choice to compare 2 cm and 10 cm circular fields
are taken from FCBB Figs. 9–10. Layer thicknesses and coefficients are
project choices. They are not claimed to be exact tissue properties or the
original paper's unpublished parameters.

`run_transport.py` regenerates the cone and radially modulated water/layered
cases under their existing filenames. `run_transport.py --experiment layered` separately runs
unit-amplitude 2 cm / 10 cm circular fields at 5 mm BEV spacing and repeats
the 2 cm field at 2.50 mm BEV spacing. These comparisons validate numerical
sampling of the same no-convolution TMR surrogate, not physical lateral
scatter or agreement with CCCS. `layers.csv` in each output directory is
the machine-readable record of the chosen setup.

The geometry follows NVBB section 3.1/Appendix A; the continuous ray-integral structure follows its section 3.6. The project brief's sections 2–4 define the surrogate and operator responsibilities. The laboratory supplies the 6X TMR input. The reference papers do not establish the provenance or normalization of this particular table. The no-convolution model does not inherit FCBB dose-accuracy claims.

The sibling Discrete Adjoint stage includes a manual discrete transpose, a tiny three-way VJP
comparison, and a discrete weighted-adjoint identity check using the
laboratory table. A confirmed measurement protocol, a controlled comparison
of weighted discrete and sampled continuous adjoints, production-scale
backward benchmarks, and nonnegative fluence fitting remain outstanding.
No flattened-beam input or clinical dose engine has been added.
