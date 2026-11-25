# FCBB-inspired layered phantom test

Material order follows Lu and Chen (2010), Fig. 9. Thicknesses and water-relative density coefficients are explicitly chosen synthetic project parameters. This is not an exact reproduction of the published slab or a calibrated tissue model.

The outer water and layered geometries both use a 256 mm cube, 1 mm patient spacing and SAD 850 mm. Tests use 2 cm and 10 cm circular apertures defined at the isocenter plane. The 2 cm case additionally uses 2.5 mm BEV sampling.

The direct reference evaluates a*c(TMR-depth)*f at patient centers using the exact integral of the trilinearly reconstructed layered density. It handles side entry. This isolates numerical transport errors relative to the same model, not physical dose accuracy or FCBB lateral-scatter behaviour.

Automated checks: 60 passed.

| Field diameter (mm) | BEV spacing (mm) | Relative L2 error | Max absolute error (relative units) |
|---|---|---|---|
| 20 | 5 | 32.8204% | 1.05394 |
| 100 | 5 | 16.2057% | 1.20312 |
| 20 | 2.5 | 23.2286% | 0.848558 |

PNG figures: `layered_density_depth.png`, `layered_circular_20mm.png`, `layered_circular_100mm.png`. Exact values and layer boundaries: `layers.csv`. Profiles, metrics, JSON, and test log are stored here. No SVG files are generated.

Caution: the 2 cm field spans only four 5 mm BEV cells across its diameter. A hard aperture and finite support introduce edge interpolation errors. Do not interpret passing unit checks as negligible field-edge error. The 128-per-axis comparison probes sampling sensitivity but is not a convergence guarantee.

Reproduce: `python run_transport.py --experiment layered` from the Lab TMR Transport directory.
