# Fluence fitting

This study fits four beam-specific BEV fluence maps on the full 256³ homogeneous-water phantom. The four source directions are AP, PA, left lateral, and right lateral, with a common SAD of 850 mm. In the project coordinate frame, +x is patient left, +y is posterior, and +z is superior. The labels describe synthetic anatomical directions; they are not clinical machine gantry-angle instructions.

## General target and beam-specific aperture

The phantom stores anatomy in one `uint8` structure-label volume with the same `[z,y,x]` shape as its density volume: 0 denotes normal tissue, 1 the target, and 2 the illustrative avoidance region. Boolean target and avoidance masks are derived from those label values. The optimization example uses a reproducible randomly lobulated synthetic target (`target_shape=random_lobulated`, seed `20261204`) to demonstrate that the target need not be a sphere. The target is an input mask; the fitting method does not assume a fixed tumor location or shape.

For each beam, the 3D target voxel centers are transformed into that beam's BEV coordinates. The occupied BEV bixels form that beam's fluence support. Each initial 128 × 128 fluence map is 1 inside its projected support and 0 outside; optimization is constrained to the same support and enforces nonnegative fluence by projection. This couples aperture shape to the supplied target mask. The synthetic target mask is shown in `../Geometry/results/target_mask_visualization.png`. This is a simple geometric demonstration, not a clinical aperture-design method.

The prescription is 10 relative surrogate units in the target and 0 elsewhere. For the four concatenated maps `f`, the script minimizes

$$
\begin{gathered}
F(f) = \frac{1}{2}(B_h f - d_p)^T W (B_h f - d_p) + \frac{\lambda}{2} \lVert \nabla f \rVert_2^2, \\
\text{s.t.} \qquad f \geq 0,
\end{gathered}
$$

with additional zero support outside each beam's target projection. `W` assigns total region weights `alpha_T=3` and `alpha_N=1`, each divided by the corresponding voxel count. The regularization coefficient is `lambda=0`, so the regularizer is inactive. The OAR label remains illustrative and has no separate penalty term in this experiment.

The diagonal entries of the patient-voxel weight matrix are

$$
W_{ii}=
\begin{cases}
\alpha_T/|T|, & i\in T,\\
\alpha_N/|N|, & i\in N,
\end{cases}
\qquad N=\Omega\setminus T.
$$

Here, `N` includes all phantom voxels outside the target, including the illustrative avoidance region. The implementation evaluates the two masked sums directly rather than constructing `W` explicitly.

## Reproduce the three optimizer runs

All three primary runs use a 128 × 128 BEV fluence grid and 100 full-batch iterations, with `alpha_T=3` and `alpha_N=1`: projected FISTA with backtracking; SGD without momentum at learning rate 0.10; and SGD with momentum 0.90 at learning rate 0.10. The patient dose grid remains 256³.

```bash
python "Fluence Fitting/run_fluence_fitting.py" --beam-setup four_field_box \
  --initial-fluence target_projection --fluence-amplitude 1 \
  --target-shape random_lobulated --target-seed 20261204 \
  --target-dose 10 --alpha-target 3 --alpha-non-target 1 --iterations 100 \
  --bev-samples-per-axis 128 --optimizer fista \
  --output-dir "Fluence Fitting/results/Constant Fluence Map_4 Beam/FISTA"

python "Fluence Fitting/run_fluence_fitting.py" --beam-setup four_field_box \
  --initial-fluence target_projection --fluence-amplitude 1 \
  --target-shape random_lobulated --target-seed 20261204 \
  --target-dose 10 --alpha-target 3 --alpha-non-target 1 --iterations 100 \
  --bev-samples-per-axis 128 \
  --learning-rate 0.1 --optimizer sgd \
  --output-dir "Fluence Fitting/results/Constant Fluence Map_4 Beam/SGD no momentum lr0.1 iter100 bev128"

python "Fluence Fitting/run_fluence_fitting.py" --beam-setup four_field_box \
  --initial-fluence target_projection --fluence-amplitude 1 \
  --target-shape random_lobulated --target-seed 20261204 \
  --target-dose 10 --alpha-target 3 --alpha-non-target 1 --iterations 100 \
  --bev-samples-per-axis 128 \
  --learning-rate 0.1 --momentum 0.9 --optimizer sgd \
  --output-dir "Fluence Fitting/results/Constant Fluence Map_4 Beam/SGD momentum0.9 lr0.1 iter100 bev128"
```

Run `python "Fluence Fitting/plot_optimizer_comparison.py"` to regenerate the combined objective plot saved in the FISTA folder.

The four-beam outputs are stored under `results/Constant Fluence Map_4 Beam/`. Each optimizer folder contains an axial dose-distribution figure, objective convergence plot, four-beam geometry, initial/final BEV fluence maps, iteration CSV, settings JSON, and a local compressed array file. Large `.npz` arrays remain local and are excluded from Git; the tracked CSV, JSON, and figures provide the reproducible settings and reported results.

| Optimizer | BEV map | Iterations | Learning rate | Objective, initial → final | Final target mean | Final target minimum |
|---|---:|---:|---:|---:|---:|---:|
| Projected FISTA | 128 × 128 | 100 | Backtracking | 75.78 → 0.26 | 10.00 | 8.21 |
| SGD, no momentum | 128 × 128 | 100 | 0.10 | 75.78 → 8.40 | 7.89 | 4.20 |
| SGD, momentum 0.90 | 128 × 128 | 100 | 0.10 | 75.78 → 0.47 | 9.93 | 7.35 |

FISTA and SGD with momentum approach the target mean within 100 iterations, while SGD without momentum remains below prescription at the same learning rate. The minimum dose remains below 10 because the objective penalizes average squared error rather than imposing a voxelwise coverage constraint. Because both region weights were scaled by the same factor (from 60/20 to 3/1), the relative target/non-target trade-off is unchanged. With no fluence regularization, this common scaling leaves the minimizer unchanged but scales the gradient and objective values; using the prior SGD learning rate of 0.10 therefore gives smaller SGD updates.

The no-momentum run at learning rate 0.50 was evaluated separately as an earlier 64 × 64, 250-iteration learning-rate control; it oscillated between the zero-fluence projection and an oversized update. Its results are in `SGD no momentum lr0.5 iter250/`.


