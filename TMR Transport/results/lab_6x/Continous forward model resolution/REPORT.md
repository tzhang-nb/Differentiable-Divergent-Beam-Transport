# Direct dose-curve sampling-resolution comparison

## Setup

- Homogeneous-water phantom: fixed physical box of 256 mm per side.
- The water density model and lab-provided 6X TMR table are held fixed.
- SAD: 850 mm; fluence: the project-defined cone map.
- 256³, 512³, and 1024³ denote patient-grid spacings of 1, 0.5, and 0.25 mm.
- Only the central-axis depth curve and the lateral curve at the isocenter plane are evaluated; no 3D dose volume is allocated.
- Direct formula: geometric factor × TMR(water-equivalent depth) × cone fluence.
- Dose values are relative surrogate outputs, not calibrated physical dose.

## Comparison metric

For the 256 and 512 curves, the sampled values are linearly interpolated onto the 1024-grid positions over their common coordinate interval. The table reports maximum absolute difference as a percentage of the 1024-grid curve peak and relative L2 difference. These metrics measure curve sampling/interpolation only; the pointwise direct model is unchanged.

The lateral cone fluence is hard-truncated at the 20 cm square-field boundary. Its largest local sampling discrepancy occurs at that edge; the interior lateral profile is much less sensitive. The depth curve largest discrepancy is in the steep buildup region.

| Curve | Grid vs. 1024³ | Max difference (% of 1024³ peak) | Relative L2 difference |
|---|---:|---:|---:|
| Central-axis depth-dose | 256³ | 4.52266% at 1.875 mm | 0.348095% |
| Lateral at isocenter | 256³ | 11.1493% at -100.125 mm | 1.21001% |
| Central-axis depth-dose | 512³ | 1.50593% at 1.875 mm | 0.109932% |
| Lateral at isocenter | 512³ | 7.38865% at -100.125 mm | 0.765152% |

## Outputs

- `direct_dose_sampling_resolution.png` and `.pdf`: full curves and zooms.
- `direct_dose_curves.csv`: direct samples at all three resolutions.
- `sampling_comparison.csv`: interpolation comparison metrics.
