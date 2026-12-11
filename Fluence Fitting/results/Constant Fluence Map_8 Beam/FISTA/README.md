# Eight-beam FISTA experiment

This is the exploratory eight-beam run requested for comparing dose conformity. It uses the same 1.25 mm BEV bixel pitch as a 256 x 256 grid over a 320 mm plane, but restricts the sampled square to the central 80 x 80 mm (64 x 64 bixels). Thus the stored fluence map is 8 x 64 x 64, not a full-field 8 x 256 x 256 tensor. This cropped support covers the target projection and reduces computation.

## Reproduce

From the repository root, run:

```bash
python "Fluence Fitting/run_fluence_fitting.py" \
  --beam-setup eight_field_ring \
  --initial-fluence target_projection \
  --target-shape random_lobulated --target-seed 20261204 \
  --optimizer fista --iterations 100 \
  --target-dose 10 --alpha-target 3 --alpha-non-target 1 \
  --bev-edge-mm 40 --bev-samples-per-axis 64 \
  --output-dir "Fluence Fitting/results/Constant Fluence Map_8 Beam/FISTA"
```

The eight coplanar beam directions are 0°, 45°, 90°, 135°, 180°, 225°, 270°, and 315° around the transverse plane. Fluence is constrained to be nonnegative and zero outside each beam's projected target support. The phantom is a homogeneous water surrogate on a 256³ grid with 1 mm spacing. Dose values are relative surrogate units and are not calibrated to Gy or intended for clinical planning.

## Contents

- `fluence_fitting_arrays.npz`: initial/optimized fluence and dose arrays, target mask, support mask, and coordinate vectors.
- `optimization_history.csv`, `settings_and_summary.json`: iteration history and full run settings/summary.
- `dose_distribution.png`, `fluence_maps_before_after.png`, `objective_convergence.png`: standard run outputs.
- `fluence_maps_4x4_zoom.png`: zoomed BEV maps with the requested concise panel labels.
- `dvh_comparison_4_vs_8_beams.png`, `four_vs_eight_optimized_dose.png`: comparison figures.
- `dose_slices_axial_coronal_sagittal.png`, `target_mask_visualization.png`: supporting views.
