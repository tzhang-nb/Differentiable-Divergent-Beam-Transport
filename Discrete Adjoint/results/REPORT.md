# Discrete adjoint results

The primary experiment uses the existing full 256³ water phantom and cone input. It compares manual, autograd and explicit sparse transposes for constant and smooth signed nonuniform patient sensitivity fields. Small matrices are supplementary implementation checks.

- [Full-grid cone, BEV 64 x 64](cone_water_bev64/REPORT.md): PASS.
- [Supplementary tiny basis-column matrix checks](tiny/REPORT.md).

[Combined regression test log](test_log.txt). Run `python run_adjoint.py` for the primary 64-grid cone experiment.
