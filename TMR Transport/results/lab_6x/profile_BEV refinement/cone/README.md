# Cone input in water: BEV transverse refinement

Run `python run_transport.py --experiment profiles` from `Lab TMR Transport`
to reproduce both the radial-input comparison and this cone-input comparison.

Only the BEV transverse count changes (64, 128, 256 centers per axis; spacing
5, 2.5, 1.25 mm). The setup matches the adjacent radial-input study: SAD 850 mm,
256-mm water phantom, 1-mm patient spacing, 1-mm radial spacing over edges
700-1050 mm, maximum density midpoint step 0.5 mm, and original lab 6X TMR.
The input remains the project-defined linear radial cone inside a square
aperture, not an exact reconstruction of the FCBB paper's input.

| BEV grid | Depth profile relative L2 difference | Lateral profile relative L2 difference |
| --- | ---: | ---: |
| 64 x 64 | 1.9751% | 2.7919% |
| 128 x 128 | 0.7194% | 2.0014% |
| 256 x 256 | 0.0978% | 1.6433% |

Each error compares a complete 256-point profile against continuous-model
evaluation at identical patient centers. Depth profile: x = y = 0.5 mm.
Lateral profile: y = 0.5 mm, depth from entrance = 99.5 mm. These are not
whole-volume errors. The largest lateral discrepancy remains near the hard
aperture edge at x = 96.5 mm for all three grids.

The 64-grid calculation matches the existing full-volume profile samples
exactly (maximum absolute difference 0). No dose normalization is applied.
Construction in transverse strips and restriction of R to the two output
lines retain the existing discrete forward rules.

Files include `cone_water_profiles.png`, plotted samples in CSV and NPZ,
`profile_metrics.csv`, and `settings.json`.
