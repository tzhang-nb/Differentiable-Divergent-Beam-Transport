# Transport report: Lab-provided 6X TMR table

All reported calculations use the lab-provided 6X TMR table. Results directory: `results/lab_6x/`.

## Input and interpretation

The laboratory supplied the 6X TMR table as a binary file with 300 float32 values. The header x coordinates are interpreted as depth, with d_i = 10*(x_start + i*x_pixdim) mm: 0–598 mm at 2-mm spacing. Little-endian float32 is the recorded decoding convention.

All original values are retained, including c(0)=0 and the sampled maximum 1.036324024 at 18 mm. No peak normalization, smoothing, fitting, or replacement of the initial zero is performed. The piecewise-linear interpolant is the actual model input. Out-of-range depths raise an error.

The source filename says TPRTable10x10_bg0; the 6X TMR identification comes from the user. Normalization, the first zero, the exact coordinate/export convention, field size, and measurement conditions still require lab confirmation. Current calculations are numerical results under these declared assumptions; they do not establish absolute-dose or clinical accuracy.

See [input metadata](results/lab_6x/input_metadata.json) and [the decoded calculation table](results/lab_6x/depth_response.csv). Input SHA-256 hashes are included for the lab file pair.

## Forward model and configuration

The FCBB-inspired test fluence maps are sampled on the BEV grid, transported through density sampling -> cumulative water-equivalent depth -> selected lab-table lookup -> q=a*c(depth) -> patient-grid resampling R. Each output is compared with the direct patient-grid formula D(P)=a(P)c(rhat(P))f(u(P),v(P)); this is an independent evaluation path for the same surrogate, not an external dose standard.

The cone-shaped map is a project-defined smooth radial approximation inspired by figure 6 because the paper does not publish its exact map formula. The figure-7 map uses the paper formula A=cos^2(pi R/20), R in mm, inside a 20×20 cm² square field. Both maps have unit peak and are zero outside that square aperture.

The calculations use SAD=850 mm and 256×256×256 homogeneous-water/slab grids at 1-mm spacing. The project-selected BEV grid has 64×64 transverse centers over u,v edges ±160 mm (5-mm spacing) and radial edges 700–1050 mm (1-mm spacing). The literature specifies the source distance and homogeneous-water grid, not these BEV sampling choices; their adequacy is checked by the recorded resolution-refinement study. Density midpoint steps are at most 0.5 mm. Computation is CPU float64 with align_corners=False. Dose inputs are the two fluence maps above; outputs remain on a relative scale.

Main slab: A–M–B–M–L–M–B–A–B–M–A, replacing the former single density-2 slab. All layers fill the full transverse phantom section. See layers.csv for project-selected thicknesses and water-relative density coefficients; these values are not reported FCBB material parameters. The direct reference integrates the matching reconstructed profile.

## Recorded verification

Automated checks: **60 passed**. Transport checks use SAD=850 mm with lightweight phantoms where an analytic oracle is needed; a dedicated test verifies the full 256³ default grid and BEV/radial corner coverage. The separate geometry-only regression fixture also retains its explicit 1000-mm SAD. See [test log](results/lab_6x/test_log.txt).

| Quantity | Recorded value | Interpretation |
|---|---:|---|
| Water depth maximum absolute error | 0 mm | Independent clipped geometric path |
| Selected table node maximum error | 0 | Original knots reproduced |
| Slab quadrature error at finest irregular probes | 0.000330634 mm | Analytic integral of reconstructed density |
| Reconstructed vs sharp slab depth difference | 0.0875 mm | Representation difference, not quadrature error |

Uniform-water zeros are the actual float64 outcomes for these constant-density samples. The aligned slab profile can agree near roundoff; irregular probes provide the more general quadrature check.

## Patient-grid forward approximation

The reference evaluates the same selected table interpolant directly at common patient centers, using analytic fluence and an independently known water-equivalent depth. It bypasses BEV resampling. Errors below measure numerical approximation of this surrogate, not accuracy against measured dose.

| Fluence map / phantom | Maximum absolute difference | Relative volume-weighted L2 difference |
|---|---:|---:|
| cone_water | 0.206862 | 3.8697% |
| radially_modulated_water | 1.00798 | 15.9472% |
| cone_slab | 0.20724 | 3.8797% |
| radially_modulated_slab | 1.00366 | 15.9525% |

Paper-style comparison panels show the fluence map, central-axis depth-dose, and lateral profile at 100 mm depth. Solid curves denote transport plus BEV resampling; dashed curves denote the direct same-surrogate reference. See `fluence_dose_cone_water.png`, `fluence_dose_cone_slab.png`, `fluence_dose_radially_modulated_water.png`, and `fluence_dose_radially_modulated_slab.png` in the results directory.


## One-resolution-at-a-time checks

| Fluence map | Varied sampling | BEV centers per axis | Radial step (mm) | Relative L2 difference |
|---|---|---:|---:|---:|
| cone | BEV | 16 | 1 | 8.1422% |
| cone | BEV | 32 | 1 | 5.5110% |
| cone | BEV | 64 | 1 | 3.8697% |
| cone | radial | 64 | 7 | 5.5708% |
| cone | radial | 64 | 3.5 | 4.4741% |
| cone | radial | 64 | 1 | 3.8697% |
| radially_modulated | BEV | 16 | 1 | 73.4682% |
| radially_modulated | BEV | 32 | 1 | 43.1705% |
| radially_modulated | BEV | 64 | 1 | 15.9472% |
| radially_modulated | radial | 64 | 7 | 16.5132% |
| radially_modulated | radial | 64 | 3.5 | 16.1270% |
| radially_modulated | radial | 64 | 1 | 15.9472% |

These six settings are evaluated on the full 256³ patient grid. Body support and interpolation near boundaries contribute to errors; convergence need not be monotone for every source or alignment. The BEV resolution is a project-selected numerical setting, not a value specified by the cited paper.

## Independently sampled continuous adjoint

For y=1 in water, the independent ray integral is compared against the exact integral of the selected table interpolant. Maximum absolute error changes from 0.722709 at an 8-mm requested step to 1.31434e-05 at 0.1 mm. This is not an exact discrete-transpose comparison.

## Figures

- [Selected depth-response table](results/lab_6x/depth_response.png).
- [Water depth checks](results/lab_6x/water_depth_checks.png).
- [Slab reconstruction and quadrature checks](results/lab_6x/slab_depth_checks.png).
- [Cone-fluence water comparison](results/lab_6x/fluence_dose_cone_water.png).
- [Radially modulated water comparison](results/lab_6x/fluence_dose_radially_modulated_water.png).
- [Cone-fluence slab comparison](results/lab_6x/fluence_dose_cone_slab.png).
- [Radially modulated slab comparison](results/lab_6x/fluence_dose_radially_modulated_slab.png).
- [Continuous-adjoint integral](results/lab_6x/continuous_adjoint_check.png).

PNG figures, raw arrays, CSV observations, input metadata, and results.json are saved together. Every response lookup uses the original lab table.

## Discrete backward verification (2026-11-14)

The manual transpose B_h^T=T_h^T R_h^T is implemented and verified against
PyTorch autograd and explicit matrices on four tiny cases: water, rotated
water, a density-2 slab, and limited BEV support. The largest manual/autograd
relative L2 difference is 5.26e-16; the largest manual/matrix difference is
4.75e-16. Component/full/weighted dot identities and objective directional
finite differences pass. The complete regression suite now has **70 passing
checks**; the 60-check log above belongs to the earlier forward run.

See the [backward report](<../Discrete Adjoint/results/REPORT.md>),
[verification table](<../Discrete Adjoint/results/verification.csv>), and
[latest full test log](<../Discrete Adjoint/results/test_log.txt>).
Run `python run_adjoint.py` in the sibling `Discrete Adjoint` folder to reproduce the numerical
comparison. These are derivative checks, not an optimization result or a
comparison of continuous and discrete adjoints. The existing forward
results were not recomputed during this addition.

## Remaining work

- Confirm the lab export and normalization conventions; revise assumptions if required.
- Compare the weighted discrete adjoint against the independently sampled continuous adjoint.
- Demonstrate nonnegative fluence fitting after derivative verification.
- No lateral convolution, clinical calibration, or independent physical-dose accuracy validation has been added.

## Reproduce

```bash
cd './TMR Transport'
python run_transport.py
```
