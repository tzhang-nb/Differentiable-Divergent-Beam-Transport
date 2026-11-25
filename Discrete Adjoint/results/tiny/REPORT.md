# Discrete transpose verification with laboratory 6X TMR data

This experiment validates the derivative of the implemented discrete forward, B_h = R_h T_h. It does not establish physical dose accuracy or convergence to the continuous model.

## What was compared

- Manual: eight-corner scatter-add R_h^T, followed by sum_r q*z for T_h^T.
- Autograd: differentiate sum(forward(f)*y) through the existing grid_sample forward.
- Matrix: construct each column as forward(e_j), then multiply B_h.T by y.
- Weighted identity: dV <B_h f,y> = dA <f,B_h^dagger y>, with B_h^dagger=(dV/dA) B_h^T.
- Objective: F=0.5*dV*sum((B_h f-target)^2)+0.5*lambda*sum(f^2), lambda=0.03. Compare its manual gradient to autograd and central finite differences.

## Fixed conventions

CPU float64; SAD 850 mm; an 8 x 8 x 8 center grid in a 40-mm cube; a [radial,v,u]=[50,5,6] BEV grid; radial edges 800--900 mm; density midpoint step <=0.5 mm. The BEV transverse edges are +/-24 mm, except the deliberately limited-support case (+/-12 mm). The slab uses the retained density-2 verification fixture, not the main multi-material phantom. Signed f/y are algebraic probes, not prescriptions for delivered fluence.

Forward resampling is trilinear, align_corners=False, zero padded, with a half-open physical-support mask. The transpose keeps the same support and weights; exterior neighbors are discarded without weight renormalization.

## Results

| Case | Manual vs autograd relative L2 | Manual vs matrix relative L2 | B dot residual | Weighted dot residual | FD error at 1e-4 | Pass |
|---|---:|---:|---:|---:|---:|---|
| water | 5.258e-16 | 4.747e-16 | 2.295e-17 | 1.880e-17 | 1.750e-12 | PASS |
| rotated_water | 2.627e-16 | 2.779e-16 | 8.282e-18 | 8.480e-18 | 1.814e-12 | PASS |
| density_slab | 3.473e-16 | 3.641e-16 | 6.378e-18 | 9.797e-18 | 1.658e-12 | PASS |
| limited_bev_support | 1.215e-16 | 2.095e-16 | 1.443e-17 | 2.586e-17 | 6.986e-13 | PASS |

Relative L2 means ||actual-reference||_2 / ||reference||_2. Dot residuals are divided by ||forward||*||dual|| + ||input||*||transpose||. Finite-difference errors are divided by ||gradient||*||direction||; they are not relative errors divided by a potentially small directional derivative.

Predeclared limits: relative L2 < 5e-12; norm-scaled dot residual < 1e-12; norm-scaled finite-difference error at step 1e-4 < 1e-08. These are numerical fixture tolerances, not clinical criteria. The objective is quadratic, so exact-arithmetic central differences have no truncation error; very small steps may increase floating-point cancellation.

## Files and reproduction

- `verification.csv`: all cases, component checks, objective gradients, and acceptance results.
- `finite_differences.csv`: every tested step, including cancellation effects.
- `verification_arrays.npz`: explicit matrices and probe arrays for independent inspection.
- `results.json`: configuration, tolerances, original laboratory source hashes, and results.
- `../test_log.txt`: the combined geometry, transport and adjoint regression log.

Run `python run_adjoint.py --experiment tiny` from the Discrete Adjoint folder. Run `python run_adjoint.py --test-only` for all geometry and transport regression checks.

## Interpretation and next work

Agreement is evidence of algebraic implementation correctness for these cases. Three correct derivatives are expected to agree. The weighted dot identity checks the discrete measure convention; it is not a comparison against the independently sampled continuous adjoint. That controlled comparison and nonnegative fluence fitting remain separate next tasks. No real flattened-beam input has been inferred or substituted.
