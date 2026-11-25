# Full-grid cone/water: discrete transpose verification

The primary experiment uses the same full patient grid, cone input, laboratory TMR table, BEV transport and resampling conventions as the earlier forward results.

## Configuration

- Patient: 256 x 256 x 256 centers; 1-mm spacing; edges [-128,128) mm.
- BEV: 64 x 64 transverse centers over edges +/-160 mm; 5-mm transverse spacing; 350 radial centers over 700--1050 mm at 1 mm.
- Beam: SAD 850 mm, rotation 0 degrees; uniform water; density quadrature step <=0.5 mm.
- Input: the existing cone formula, sampled at those BEV centers, with the original square aperture.
- Response: unchanged laboratory 6X table, CPU float64, no dose/fluence maximum normalization.

## Sensitivity probes and backward comparisons

No dose-fitting objective or dose target is used to define y. Both patient-grid fields are prescribed independently: (1) constant y=1 at every patient center; and (2) the smooth signed field y=sin(2*pi*x/Lx)+0.5*cos(2*pi*y/Ly)-0.3*sin(2*pi*z/Lz). For each fixed field, compare manual T_h^T R_h^T y, the autograd VJP of the scalar pairing sum((B_h f)y), and explicit-matrix B_h^T y. The scalar pairing is only an autograd VJP probe, not a project loss or fluence-fitting objective. The previous direct same-surrogate calculation remains only in the separate forward-profile figure and does not enter y.

## Explicit matrix on the full grid

B_h has shape 16777216 x 4096. A dense float64 matrix would require 512 GiB. Instead, explicitly assemble at most eight neighbor contributions per patient row, multiply interpolation weights by q, assign fluence columns, coalesce duplicate columns, and use sparse matrix products one row block at a time. All patient rows and all fluence coefficients are included. This is not a reduced-grid matrix. Tiny unit-fluence column matrices independently test this sparse construction.

## Results

- Sparse matrix B_h f versus forward relative L2: 3.007101e-16.

| Sensitivity y | Manual vs autograd rel. L2 | Manual vs explicit matrix rel. L2 | Autograd vs explicit matrix rel. L2 | Max abs. manual/autograd | Forward dot residual | Weighted dot residual | Pass |
|---|---:|---:|---:|---:|---:|---:|---|
| constant | 1.344538e-16 | 4.125485e-16 | 4.121506e-16 | 2.728484e-12 | 9.441004e-17 | 0.000000e+00 | PASS |
| nonuniform_signed | 1.354583e-16 | 4.250875e-16 | 4.245704e-16 | 1.818989e-12 | 0.000000e+00 | 0.000000e+00 | PASS |

Overall acceptance: **PASS**. Relative L2 differences are ||g1-g2||_2/||g2||_2. Dot residuals are norm-scaled. Tolerances are numerical implementation checks, not clinical criteria.

## Link to previous results

{
  "fluence_vu_max_absolute_difference": 0.0,
  "q_rvu_max_absolute_difference": 0.0,
  "dose_surrogate_zyx_max_absolute_difference": 0.0,
  "direct_reference_zyx_max_absolute_difference": 0.0,
  "source_file": "TMR Transport/results/lab_6x/forward_cone_water.npz",
  "matched": true
}

The baseline 64-grid forward is checked against the previously saved full cone/water arrays. For refinement sizes, the patient grid and physical cone remain fixed while the BEV changes.

## Files and reproduction

- `verification.csv` and `results.json`: errors, exact configuration, matrix dimensions, tolerances, and source metadata.
- `cone_gradient_arrays.npz`: both y fields, all six gradient maps, and representative patient profiles/slices.
- `gradient_comparison_constant_y.png`: three gradient maps and absolute differences for constant y=1.
- `gradient_comparison_nonuniform_y.png`: three gradient maps and absolute differences for the signed nonuniform y.
- `cone_forward_check.png`: matched near-axis depth-dose and lateral dose profiles.

Run `python run_adjoint.py --bev-size 64` from the Discrete Adjoint folder. The old small fixtures remain under results/tiny solely as implementation checks. A weighted discrete vs independently sampled continuous-adjoint comparison remains separate.
