# Full-grid fluence fitting

The default run starts from the existing cone fluence map; an optional uniform open-field initialization is also available. Both use PyTorch's built-in `torch.optim.SGD` without momentum. Each full-batch step evaluates dose on the complete $256^3$ water patient grid and updates the $64^2$ BEV fluence coefficients. The current illustrative target mask is used; the OAR mask is not assigned a separate objective.

## Objective

For the non-flattened filtered cone input test field, the target prescription is set as 0.70 relative surrogate units, and every other patient voxel has prescription zero. The objective is written in the weighted matrix form:

$$
\underset{f}{min}\quad F(f)=\frac12(B_hf-d_{p})^T W(B_hf-d_{p})
+\frac{\lambda}{2}\|G f\|_2^2,\\
s.t.\quad f\ge0.
$$

where \(d_i^*=0.70\) for target voxels \(i\in T\), \(d_i^*=0\) for non-target voxels \(i\in N\), and the diagonal weights are:

\[
W_{ii}=\begin{cases}
\alpha_T/|T|,&i\in T,\\
\alpha_N/|N|,&i\in N.\\

\end{cases}
\]

At the first run, I set \(\alpha_T=60\), \(\alpha_N=1\), and \(\lambda=0\)(for simplicity), so it uses no fluence regularizer. The target weight is larger so the target fit remains influential even though its initial dose is already near the prescription. The nonnegativity constraint is applied by projecting each SGD update with `clamp_(min=0)`. This is full-batch gradient descent using the `SGD` optimizer class; no patient voxels are subsampled. The SGD learning rate is reduced to 0.1 for this run because the target term's weight is much larger than in the initial trial. With 250 iterations, the total objective decreased from 0.2573 to 0.07404, and mean dose in the target mask increased from 0.6219 to 0.6982. The objective was still decreasing slowly at the final iteration, so this run is a useful initial fit rather than a claim of fully converged optimization.

## Run

From any directory:

```bash
python "./Fluence Fitting/run_fluence_fitting.py"
```

To initialize from a uniform 20 $\times$ 20 cm$^2$ open field instead, run:

```bash
python "./Fluence Fitting/run_fluence_fitting.py" --initial-fluence uniform
```

The uniform-field run is saved separately in `results/uniform_fluence/`. With the same 250 iterations and learning rate, its target mean dose increased from 0.6645 to 0.6985, while the objective decreased from 0.2485 to 0.2114. Its fluence map remains broadly open-field-like, with a small increase near the target. This reduction is smaller than for the cone initialization, which is consistent with the uniform field depositing more dose throughout the non-target region.

A cone-initialized sweep over the non-target weight can be run with:

```bash
python "./Fluence Fitting/run_fluence_fitting.py" --initial-fluence cone --alpha-non-target 1
python "./Fluence Fitting/run_fluence_fitting.py" --initial-fluence cone --alpha-non-target 5
python "./Fluence Fitting/run_fluence_fitting.py" --initial-fluence cone --alpha-non-target 10
```

These runs use the same 250 iterations and learning rate. The measured target mean doses were 0.6982, 0.6974, and 0.6964, while non-target RMS doses were 0.3100, 0.3033, and 0.2952, respectively. Thus larger \(\alpha_N\) modestly reduced non-target dose at a small cost to target dose in this finite run. Each weight has its own `results/cone_alphaN_*` directory. The raw objective values should not be compared across weights because changing \(\alpha_N\) changes the objective's scale and trade-off.For \(\alpha_N=10\), a 500-iteration run from the same cone initialization reduced the objective from 0.6854 to 0.4190. Target mean dose was 0.6965 and non-target RMS was 0.2800. The objective was still decreasing visibly at 500 iterations; these values are not a converged solution. Results are in `results/cone_alphaN_10_iter500/`. For \(\alpha_N=20\), a 1000-iteration SGD run reached objective 0.45797 with learning rate 0.1, while learning rate 0.2 reached 0.25000. The latter reduced non-target RMS to 0.14746, with target mean dose 0.69431; it was still decreasing at 1000 iterations. A 500-iteration projected FISTA run with backtracking and restart can be run
with:

```bash
python "./Fluence Fitting/run_fluence_fitting.py" --initial-fluence cone --alpha-non-target 20 --iterations 500 --optimizer fista
```

It reached objective 0.11783 and non-target RMS 0.09233, with target mean dose
0.69439. The objective reached a numerical plateau by roughly 250 iterations.
Results are in `results/cone_alphaN_20_iter500_projected_fista/`.

## Three coplanar beams: constant input fluence 2

The three-beam setup uses three independent BEV fluence maps and sums their patient-grid doses. The patient-axis convention is $+x$ = patient left (LR), $+y$ = posterior (AP), and $+z$ = superior (SI). All central axes lie in the LR–SI ($x$–$z$) plane, with directions toward isocenter at 0°, 120°, and 240° about the AP ($y$) axis. Each source is 850 mm from isocenter. This is a synthetic coplanar geometry, not a clinical AP/PA/LR four-beam arrangement or a gantry-angle prescription.

Each BEV map is a top-hat open field: fluence is 2 for BEV bixel centers with $|u|,|v|\le100$ mm and 0 outside. The radial support is extended to 600–1150 mm so it covers all three beams' intersections with the phantom.

Run the baseline calculation with:

```bash
python "./Fluence Fitting/run_fluence_fitting.py" --beam-setup coplanar3 --initial-fluence uniform --fluence-amplitude 2 --optimizer none
```

Results are saved under `results/coplanar3_uniform_fluence_amplitude2/`. The folder contains separate and summed dose distributions, the three input fluence maps, a beam-geometry diagram, and a settings/summary file. In the existing illustrative target-mask region, the individual beam mean doses were 1.3289, 1.3827, and 1.3827 relative surrogate units, summing to 4.0943. 

## Three-beam fluence fitting: 

Starting from the three uniform BEV maps at amplitude 2, all three maps were optimized jointly against the summed dose on the full patient grid. This run uses projected FISTA with quadratic backtracking and restart, a target prescription of 4.5 relative surrogate units, \(\alpha_T=60\), \(\alpha_N=20\), \(\lambda=0\), and a 250-iteration limit. The non-target prescription is zero and fluence is constrained to be nonnegative. The beam geometry and sampling are the same as in the coplanar baseline above; only the fluence maps are updated.

The objective decreased from 108.6564 to 1.49644 and reached a near-flat plateau well before the iteration limit. The optimized target mean was 4.48891 (minimum 4.13790, 10th percentile 4.42914), compared with the initial target mean of 4.09431. Non-target RMS dose decreased from 3.22020 to 0.37371. Thus, the mean target dose is close to the prescription, but the minimum target dose remains below it; the prescription is not a voxelwise constraint. Dose values are relative surrogate units and are not calibrated to Gy.

Run this case with:

```bash
python "./Fluence Fitting/run_fluence_fitting.py" --beam-setup coplanar3 --initial-fluence uniform --fluence-amplitude 2 --target-dose 4.5 --alpha-non-target 20 --iterations 250 --optimizer fista
```

Results are saved in `results/coplanar3_uniform_alphaN_20_amplitude2_rx4p5_iter250_projected_fista/`, including the dose distribution, all three before/after fluence maps, objective convergence, iteration history, arrays, and run summary.

The same three-beam case was also run with the first optimizer, full-batch `torch.optim.SGD` without momentum, using learning rate 0.7 and 250 iterations. The initial fluence, prescription, and weights were unchanged (constant amplitude 2, target dose 4.5, \(\alpha_T=60\), and \(\alpha_N=20\)). This learning rate is too large for stable progress in this setup: the objective rises from 108.656 at initialization, then alternates between roughly 465 and 756, while target mean dose alternates between roughly 0.70 and 9.10. The final saved iterate has objective 465.460, target mean 0.70081, and non-target RMS 0.51529. This is an oscillatory, non-converged run and is substantially worse than FISTA. Results are in `results/Constant Fluence Map_3 Beam/SGD lr0.7 iter250/`.

## Outputs

- `results/dose_distribution.png`: initial and optimized dose
  on the near-central x-z slice, with the target boundary.
- `results/objective_convergence.png`: unnormalized total objective for optimization runs.
- `results/optimization_history.csv`: per-iteration loss and target dose summary for optimization runs.
- `results/fluence_fitting_arrays.npz`: initial/final fluence and full dose
  arrays, target mask, and coordinate axes.
- `results/settings_and_summary.json`: run configuration and dose summaries.
- `results/coplanar3_uniform_fluence_amplitude2/beam_geometry.png`: source locations, 120° coplanar spacing, central axes, and field-edge rays for the three-beam baseline.
- The same output files for the uniform initialization are under
  `results/uniform_fluence/`.

The target and OAR are illustrative geometric masks from the existing geometry module. The dose output retains the lab-table model's relative scale; it is not calibrated to Gy. A zero prescription outside the target is a penalty target.

Questions from Dr. Lu:
(1) How to write $f \ge0$ as a hard constraint in script. (Done)
(2) How to choose beam direction. Haven't defined AP, LF, SI direction in current geometry settings. The beam direction should be based on those directions.(Done, but haven't change the beam for optimization)
(3) Setting $f=2$ as a constant field should be reasonable also the target dose precription. If this is a toy example, the numerical setting should be easy to understand.(?)
(4) The fluence map is defined on BEV field. The map size should be adjusted to relate to the tumor size, means that in realistic scenario, you don't need a $200mm^2$ fluence map for a small sphere target, cuz the optimization would take more time.(To do)

