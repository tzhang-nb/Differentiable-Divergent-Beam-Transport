# Direct dose-curve sampling-resolution comparison: radially_modulated

## Setup

- Homogeneous-water phantom: fixed physical box of 256 mm per side.
- The water density model and lab-provided 6X TMR table are held fixed.
- SAD: 850 mm; fluence: project-defined radial modulation A=cos²(πR/20) in a 20 cm square field.
- 256³, 512³, and 1024³ denote patient-grid spacings of 1, 0.50, and 0.25 mm.
- Only the central-axis depth curve and the lateral curve at the isocenter plane are evaluated; no 3D dose volume is allocated.
- Direct formula: geometric factor × TMR(water-equivalent depth) × fluence.
- Dose values are relative surrogate outputs, not calibrated physical dose.

## Comparison metric

For the 256 and 512 curves, the sampled values are linearly interpolated onto the 1024-grid positions over their common coordinate interval. The table reports maximum absolute difference as a percentage of the 1024-grid curve peak and relative L2 difference. These metrics measure curve sampling/interpolation only; the pointwise direct model is unchanged.

| Curve | Grid vs. 1024³ | Max difference (% of 1024³ peak) | Relative L2 difference |
|---|---:|---:|---:|
| Central-axis depth-dose | 256³ | 4.52% at 1.88 mm | 0.35% |
| Lateral at isocenter | 256³ | 37.86% at -99.88 mm | 4.61% |
| Central-axis depth-dose | 512³ | 1.51% at 1.88 mm | 0.11% |
| Lateral at isocenter | 512³ | 25.09% at -99.88 mm | 2.90% |

## Outputs

- `radially_modulated_direct_dose_sampling_resolution.png` and `.pdf`: full curves and zooms.
- `radially_modulated_direct_dose_curves.csv`: direct samples at all three resolutions.
- `radially_modulated_sampling_comparison.csv`: interpolation comparison metrics.
