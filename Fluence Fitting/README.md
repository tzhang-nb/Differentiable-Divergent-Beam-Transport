# Full-grid fluence fitting

This folder documents the three-beam water-phantom fluence-fitting example. The optimization updates three independent BEV fluence maps using full-grid dose evaluations on the 256³ patient grid. The illustrative OAR mask is not assigned a separate objective term.

## Three coplanar beams: constant input fluence 2

The three-beam setup uses three independent BEV fluence maps and sums their patient-grid doses. The patient-axis convention is `+x` = patient left (LR), `+y` = posterior (AP), and `+z` = superior (SI). All central axes lie in the LR–SI (`x`–`z`) plane, with directions toward isocenter at 0°, 120°, and 240° about the AP (`y`) axis. Each source is 850 mm from isocenter. This is a synthetic coplanar geometry, not a clinical AP/PA/LR four-beam arrangement or a gantry-angle prescription.

Each BEV map is a top-hat open field: fluence is 2 for BEV bixel centers with `|u|, |v| ≤ 100 mm` and 0 outside. The radial support is extended to 600–1150 mm so it covers all three beams' intersections with the phantom.

Run the baseline calculation with:

```bash
python "./Fluence Fitting/run_fluence_fitting.py" --beam-setup coplanar3 --initial-fluence uniform --fluence-amplitude 2 --optimizer none
```

Results are saved under `results/coplanar3_uniform_fluence_amplitude2/`. The folder contains separate and summed dose distributions, the three input fluence maps, a beam-geometry diagram, and a settings/summary file. In the existing illustrative target-mask region, the individual beam mean doses were 1.3289, 1.3827, and 1.3827 relative surrogate units, summing to 4.0943.

## Three-beam fluence fitting

For the three-beam setup, `f` denotes the concatenation of all three BEV fluence maps, and `B_h` denotes the corresponding combined discrete dose operator. The objective is written in the requested form:

$$
\underset{f}{\min}\quad F(f)=\frac{1}{2}(B_hf-d_p)^T W(B_hf-d_p)+\frac{\lambda}{2}\|\nabla f\|_2^2,\\
\text{s.t.}\quad f\ge 0.
$$

The diagonal weights are defined by target and non-target membership:

$$
W_{ii}=\begin{cases}
\alpha_T/|T|,&i\in T,\\
\alpha_N/|N|,&i\in N.
\end{cases}
$$

Here, `T` is the target voxel set and `N` is the non-target patient voxel set. The prescription vector `d_p` is 4.5 relative surrogate units in the target and zero elsewhere. For the reported run, α_T = 60, α_N = 20, and λ = 0, so the regularization term is inactive. The displayed gradient-regularization form documents the intended objective; the current script's optional nonzero fluence regularizer is an L2 penalty on `f`, so it would need to be changed before running with λ > 0 to match the displayed gradient penalty. Nonnegativity is enforced after each update by projection (`clamp_min(0)`).

Starting from the three uniform BEV maps at amplitude 2, all maps were optimized jointly against summed dose on the full patient grid using projected FISTA with quadratic backtracking and restart, with a 250-iteration limit. The objective decreased from 108.6564 to 1.49644 and reached a near-flat plateau well before the iteration limit. The optimized target mean was 4.48891 (minimum 4.13790, 10th percentile 4.42914), compared with the initial target mean of 4.09431. Non-target RMS dose decreased from 3.22020 to 0.37371. The mean target dose is close to prescription, but the minimum target dose remains below it; the prescription is not a voxelwise constraint. Dose values are relative surrogate units and are not calibrated to Gy.

Run this case with:

```bash
python "./Fluence Fitting/run_fluence_fitting.py" --beam-setup coplanar3 --initial-fluence uniform --fluence-amplitude 2 --target-dose 4.5 --alpha-non-target 20 --iterations 250 --optimizer fista
```

Results are saved in `results/coplanar3_uniform_alphaN_20_amplitude2_rx4p5_iter250_projected_fista/`, including the dose distribution, all three before/after fluence maps, objective convergence, iteration history, arrays, and run summary.

The same three-beam case was also run with full-batch `torch.optim.SGD` without momentum, using learning rate 0.7 and 250 iterations. The initial fluence, prescription, and weights were unchanged. This learning rate is too large for stable progress in this setup: the objective rises from 108.656 at initialization, then alternates between roughly 465 and 756, while target mean dose alternates between roughly 0.70 and 9.10. The final saved iterate has objective 465.460, target mean 0.70081, and non-target RMS 0.51529. This is an oscillatory, non-converged run and is substantially worse than FISTA. Results are in `results/Constant Fluence Map_3 Beam/SGD lr0.7 iter250/`.

## Outputs

- `results/dose_distribution.png`: initial and optimized dose on the near-central x–z slice, with the target boundary.
- `results/objective_convergence.png`: unnormalized total objective for optimization runs.
- `results/optimization_history.csv`: per-iteration loss and target dose summary for optimization runs.
- `results/fluence_fitting_arrays.npz`: initial/final fluence and full dose arrays, target mask, and coordinate axes.
- `results/settings_and_summary.json`: run configuration and dose summaries.
- `results/coplanar3_uniform_fluence_amplitude2/beam_geometry.png`: source locations, 120° coplanar spacing, central axes, and field-edge rays for the three-beam baseline.

The target and OAR are illustrative geometric masks from the existing geometry module. The dose output retains the lab-table model's relative scale; it is not calibrated to Gy. A zero prescription outside the target is a penalty target.
