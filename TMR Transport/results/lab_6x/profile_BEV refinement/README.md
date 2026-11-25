# BEV transverse refinement: radially modulated input in water

Reproduce from `Lab TMR Transport`:

```sh
python run_transport.py --experiment profiles
```

This command now runs both radial-input and cone-input comparisons. The
radial-input files remain in this folder; cone-input files are in `cone/`.

The comparison changes only the transverse BEV sampling: 64, 128 and 256
centers per axis over edges -160 to 160 mm, giving spacings of 5, 2.5 and
1.25 mm. Radial edges remain 700-1050 mm with 1 mm spacing. The water phantom
has 256 centers per axis at 1 mm spacing; SAD is 850 mm. All calculations use
the original laboratory 6X table and the existing interpolation/support rules.
The maximum density midpoint step remains 0.5 mm. No dose normalization is
applied.

The depth profile fixes x = y = 0.5 mm. The lateral profile fixes y = 0.5 mm
and depth from entrance = 99.5 mm. Each profile contains 256 patient centers.
The continuous forward model is evaluated directly at those same points.

| BEV grid | Spacing (mm) | Depth profile relative L2 difference | Lateral profile relative L2 difference |
| --- | ---: | ---: | ---: |
| 64 x 64 | 5 | 26.7640% | 17.7964% |
| 128 x 128 | 2.5 | 6.1912% | 8.7224% |
| 256 x 256 | 1.25 | 0.5445% | 6.4186% |

These errors use each complete profile, including the square-aperture edges;
they are not whole-volume errors. At all three resolutions the largest lateral
absolute difference occurs at x = 96.5 mm, near the projected aperture edge.
The hard aperture truncation leaves localized differences even when interior
oscillations are well resolved. This experiment verifies a discretization of
the chosen surrogate, not physical dose accuracy or convergence in general.

The implementation constructs the full transported BEV field in transverse
strips and applies the existing resampling operator only to the two requested
lines. It does not save three full patient dose volumes. The 64-grid curves
match extraction from the previously saved full-volume calculation exactly
(maximum absolute difference 0). Direct evaluation also matches the saved
direct-evaluation curves within the checked floating-point tolerance.

Files: `radially_modulated_water_profiles.png`, `depth_profiles.csv`,
`lateral_profiles.csv`, `profile_metrics.csv`, `profile_samples.npz`, and
`settings.json`.
