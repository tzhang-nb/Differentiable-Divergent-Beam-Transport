# Discrete adjoint: derivation and verification methods

This stage validates the exact transpose of the implemented laboratory-TMR
forward B_h=R_h T_h. The forward model and original laboratory data are reused
from [TMR Transport](<../TMR Transport/Methods.md>).

The input is f[v,u], the BEV field is [radial,v,u], and the output is d[z,y,x].
Array flattening is C-order. The forward uses trilinear grid_sample with
align_corners=False, zero padding, and a half-open physical BEV support mask.
All checks use the original laboratory 6X table and CPU float64.

## 1. Exact discrete transpose: derivation and implementation

Let i index patient samples, j index fluence centers, and k index radial
centers. Write w_{i,kj} for the trilinear weight from BEV node (k,j) to
patient sample i, including the physical-support mask. Only up to eight
neighbor weights contribute to each patient query. Then

$$
(R_h z)_i=\sum_{k,j}w_{i,kj}z_{kj},\qquad
(T_h f)_{kj}=q_{kj}f_j.
$$

Using the ordinary array inner product and rearranging finite sums,

$$
\begin{aligned}
\sum_i (B_h f)_i y_i
&=\sum_i\sum_{k,j}w_{i,kj}q_{kj}f_jy_i\\
&=\sum_j f_j\sum_k q_{kj}\left(\sum_i w_{i,kj}y_i\right).
\end{aligned}
$$

Therefore

$$
(R_h^T y)_{kj}=\sum_i w_{i,kj}y_i,\qquad
(T_h^T z)_j=\sum_k q_{kj}z_{kj},\qquad
B_h^T y=T_h^T R_h^T y.
$$

`sample_transpose(grid, ...)` computes R_h^T explicitly by scattering each
patient sensitivity to the same eight BEV neighbors, accumulating repeated
contributions with `scatter_add_`. Its normalized-to-center-index mapping is
`((normalized+1)*N-1)/2`, matching `align_corners=False`. Zero-padding
neighbors outside the center array are discarded, without renormalizing the
remaining weights. Queries outside the half-open physical BEV box contribute
zero. This method transposes only the zero-padding gather used by R; it is
not a transpose for the border-padding density sampler.

`AdjointModel.transport_transpose()` computes the q-weighted radial sum.
`backward_manual()` composes the two steps. No dr, dA, or dV factor is
inserted into this Euclidean transpose. q already contains the fixed body
mask and all transport coefficients. No geometry or density derivatives are
claimed. The original forward remains the autograd reference, with no
custom backward replacing `grid_sample`.

For uniform center-cell quadrature, the discrete weighted inner products give

$$
\begin{aligned}
\langle B_h f,y\rangle_{M_D}
&=f^T B_h^T M_D y\\
&=f^T M_f\left(M_f^{-1}B_h^TM_D y\right),\\
B_h^\dagger y&=M_f^{-1}B_h^TM_Dy
=\frac{\Delta x\Delta y\Delta z}{\Delta u\Delta v}B_h^Ty.
\end{aligned}
$$

`weighted_adjoint()` implements this identity for the current uniform grids.
It expects unweighted patient field samples. Its exact discrete weighted-dot
identity does not assert equality with the separately sampled continuous
integral described in the shared forward methods.

## 2. Objective gradient check on tiny fixtures

The verification experiment uses a quadratic objective to check the chain
rule before implementing an optimizer:

$$
F(f)=\frac12\Delta V\|B_h f-d_{\mathrm{target}}\|_2^2
+\frac\lambda2\|f\|_2^2,\qquad
\nabla_f F=B_h^T[\Delta V(B_hf-d_{\mathrm{target}})]+\lambda f.
$$

This is a supplementary finite-difference check on the tiny fixtures. It
corresponds to W=Delta V I and lambda=0.03. The dose derivative already
contains the voxel volume, so pass it to `backward_manual()`, not to
`weighted_adjoint()` with another volume factor. Compare the resulting
gradient with autograd and central directional finite differences. This
illustrative quadratic is not the primary full-grid transpose comparison or
a project fluence-fitting objective.

## 3. Primary project-matched validation

The primary experiment now uses the existing production numerical setup:
256 x 256 x 256 patient centers at 1 mm, a 64 x 64 BEV grid with 5 mm
transverse spacing, 350 radial centers at 1 mm, SAD 850 mm, homogeneous water,
and the original laboratory 6X table. The prescribed input is the same
project-defined cone function sampled at the same BEV centers as the forward
results.

The primary comparison prescribes two patient-grid sensitivity fields directly:

$$
y^{(1)}(x,y,z)=1,
\qquad
y^{(2)}(x,y,z)=\sin\!\left(\frac{2\pi x}{L_x}\right)
0.50\cos\!\left(\frac{2\pi y}{L_y}\right)
-0.30\sin\!\left(\frac{2\pi z}{L_z}\right).
$$

The first is constant; the second is smooth, spatially varying, and signed.
For each fixed y, compare manual `B_h^T y`, autograd's vector-Jacobian product,
and explicit sparse `B_h^T y`. Autograd differentiates the scalar pairing
`sum((B_h f) * y)` only to request that VJP. This pairing does not define a
dose-fitting objective. The continuous-model evaluation remains only in the
separate forward-profile comparison and is not used to construct y.

The full B_h has shape 16,777,216 x 4,096; storing it densely in float64
would take 512 GiB. Instead, the script explicitly forms sparse row blocks
for the full operator. Each patient row gathers at most eight BEV neighbors;
their interpolation weights are multiplied by q and assigned to fluence
columns. Duplicate columns are coalesced. It then computes both B_h f and
B_h^T y with sparse matrix products. Every patient output and every fluence
coefficient participates. This sparse construction is checked independently
against a dense column-by-column matrix on tiny fixtures.

## 4. Supplementary tiny fixtures and reproduction

Four supplementary fixtures use an 8 x 8 x 8 patient grid in a 40-mm cube at 5-mm spacing,
SAD 850 mm, and BEV shape [radial,v,u]=[50,5,6] with radial edges 800--900 mm.
The transverse edges are +/-24 mm, except the limited-support case (+/-12 mm).
Cases are water at 0 degrees, water at 23 degrees, the retained density-2 slab
at 0 degrees, and water with limited BEV support. The slab is not the main
multi-material forward experiment. Geometry and density are fixed.

For the supplementary fixtures, compare the manual VJP, autograd through the inherited forward, and B_h.T from
a matrix built as forward(e_j) column by column. Additional checks cover
noncubic grids, repeated queries, boundary samples, zero support, component
and full dot identities, a weighted identity, and objective finite differences.

The runner requires relative L2 differences below 5e-12, norm-scaled dot
residuals below 1e-12, and a norm-scaled central-difference error below 1e-8
at step 1e-4. Definitions and all finite-difference steps are recorded in
[the results report](results/REPORT.md). These are numerical fixture criteria,
not clinical limits. The quadratic central difference has no exact-arithmetic
truncation error; small steps can amplify floating-point cancellation.

Run `python run_adjoint.py` here to run the shared regression checks and
primary full-grid cone experiment, then write the comparison tables, arrays,
plots, and report. Use `--bev-size 128` or `--bev-size 256` to vary only BEV
transverse sampling. Use `--experiment tiny` for the four supplementary
dense-matrix fixtures. Use `--test-only` to run tests without numerical
recomputation or `python -m unittest test_adjoint -v` for local tests.

The recorded baseline log contains 70 checks (10 local plus 60 shared).
The sibling `TMR Transport/transport.py`, its `data/` directory, and
`Geometry/geometry.py` are shared dependencies. This folder has its own
implementation stage, entry point, tests, derivation, and outputs while
reusing the authoritative forward and laboratory input.

These results establish agreement among the three discrete backward
calculations for both prescribed y fields on the project-matched cone/water setup. A weighted
discrete/continuous-adjoint comparison and nonnegative fluence fitting remain
separate next tasks.
