# Discrete adjoint verification

This folder contains the discrete-backward stage of the divergent-beam
transport project, separately from the forward experiments in TMR Transport.
The primary validation now uses the same 256^3 patient grid, 64 x 64 BEV
sampling, 350 radial samples, and cone input as the existing water forward
result. Small matrix fixtures remain supplementary checks.

## Files

| File | Purpose |
|---|---|
| [adjoint.py](adjoint.py) | Manual $R_h^T$ scatter-add, $T_h^T$ radial reduction, weighted adjoint, tiny dense matrix, and full-grid sparse matrix blocks |
| [run_adjoint.py](run_adjoint.py) | Compare full-grid cone gradients and supplementary tiny matrix fixtures |
| [test_adjoint.py](test_adjoint.py) | Local backward tests, including checks that sparse assembly matches the tiny dense matrix |
| [Methods.md](Methods.md) | Discrete-transpose derivation, weighted measures, objective gradient, and conventions |
| [results/REPORT.md](results/REPORT.md) | Overview of the aligned full-grid results |
| [results/cone_water_bev64/REPORT.md](results/cone_water_bev64/REPORT.md) | Primary $256^3$ water, 64 x 64 BEV, cone-input three-way comparison |
| [results/cone_water_bev64/verification.csv](results/cone_water_bev64/verification.csv) | Full-grid gradient differences and checks |
| [results/cone_water_bev64/gradient_comparison_constant_y.png](results/cone_water_bev64/gradient_comparison_constant_y.png) | Three gradient maps and absolute differences for constant y=1 |
| [results/cone_water_bev64/gradient_comparison_nonuniform_y.png](results/cone_water_bev64/gradient_comparison_nonuniform_y.png) | Three gradient maps and absolute differences for signed nonuniform y |
| [results/cone_water_bev64/cone_forward_check.png](results/cone_water_bev64/cone_forward_check.png) | Forward profiles matched against the existing continuous-model evaluation |
| [results/test_log.txt](results/test_log.txt) | Combined regression log |
| [results/tiny/REPORT.md](results/tiny/REPORT.md) | Supplementary small-grid matrix construction checks |

## Run

From this folder:

```bash
python run_adjoint.py
```

The runner first executes the complete suite, then regenerates the backward
experiment outputs. This defaults to the project-matched 64 x 64 BEV case.
Use `--bev-size 128` or `--bev-size 256` to refine only the BEV sampling while
keeping the patient grid and cone definition fixed. For the supplementary
tiny dense-matrix cases, use `--experiment tiny`. For tests alone:

```bash
python run_adjoint.py --test-only
```

To run just the ten local backward tests:

```bash
python -m unittest test_adjoint -v
```

Dependencies: Python, NumPy, and PyTorch. The verified local interpreter is
`python`.

## Relationship to the forward stage

`AdjointModel` inherits the unchanged `ForwardModel` from the sibling
[TMR Transport/transport.py](<../TMR Transport/transport.py>). The lab
TMR data stay in that folder's `data/` directory. Geometry is shared from
[Geometry/geometry.py](<../Geometry/geometry.py>). No forward implementation
or laboratory input is copied into this folder.

The 70 checks consist of 15 shared geometry, 45 shared transport, and 10
local backward tests. The forward folder's own runner executes its 60 checks.
The new backward runner can be launched from any working directory by giving
its absolute script path; it resolves shared files relative to itself.

## Scope of the result

The aligned full-grid case compares ($B_h^T y$) using manual scatter-add,
autograd, and an explicitly assembled sparse matrix for two prescribed
patient-grid fields: constant (y=1) and a smooth signed nonuniform field.
Neither y is constructed from a dose target or fitting objective. Here (f) is
the existing cone map. The small water/slab cases check matrix assembly
independently. All depth responses use the original laboratory 6X table.
Weighted discrete versus continuous-adjoint comparison and nonnegative
fluence fitting remain future work.
