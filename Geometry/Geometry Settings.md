# Week-1 deliverables: geometry, synthetic phantoms, reading, and conceptual explanations

> Historical week-1 record. Its small-fixture, piecewise-constant phantom results are not the current project results. Use the updated 256³ water/slab phantom results in [the current transport report](../Lab%20TMR%20Transport/results/lab_6x/TRANSPORT_REPORT.md) and [results.json](../Lab%20TMR%20Transport/results/lab_6x/results.json) for current findings.

This package addresses the week-1 plan in §8 of the project brief and the three discussion questions at the end of that brief. The stated work is **geometry, synthetic phantom, and focused literature review**; the meeting evidence is **analytic checks, a related-work table, and a manuscript outline**.

The delivered work includes a runnable PyTorch geometry prototype, synthetic data, analytic checks, figures, an initial literature comparison, and a manuscript outline. The geometry API defaults to a **literature-aligned verification configuration**, not machine or patient parameters mandated by the brief. Lightweight numerical unit checks explicitly select a smaller fixture. A lab-table-driven forward dose surrogate has since been implemented; exact discrete-adjoint verification and fluence optimization remain future work. The results do not establish clinical dose accuracy.

## 1. Week-1 requirements and delivered work

| Requirement | Deliverable | Status |
|---|---|---|
| Geometry | BEV/patient forward and inverse coordinate maps, ray direction, Jacobian, and geometric factor | Implemented and checked |
| Synthetic phantom | Literature-aligned 3D water-grid defaults; lightweight water/slab fixtures for fast analytic checks | Implemented |
| Analytic checks | Central-axis, reference-plane, off-axis, rotation, round-trip, determinant, analytic path-length, and finite-source divergence checks | 15 unit checks passed |
| Focused literature review | Question-oriented comparison and verification of geometry formula sources | Initial version; not an exhaustive review |
| Manuscript outline | Report sections and planned evidence | Prepared; main study results remain pending |

Entry points:

- [Geometry implementation](geometry.py)
- [Fifteen checks](test_geometry.py)
- [Reproducible experiments and figures](<Geometry test results.py>)
- [Related-work comparison](<Related Work.md>)
- [Manuscript outline](../Manuscript_Outline.md)
- [Recorded results](results/results.json) and [test log](results/test_log.txt)

## 2. First explanation: how do fluence and dose differ?

### 2.1. A fluence map describes the beam input

Radiation input amplitudes can vary across a reference plane, forming a 2D function or array \(f(u,v)\). Each position on this plane identifies a ray from the source.

Precise physical terminology distinguishes particle fluence, the number of particles per unit area, from energy fluence, radiation energy per unit area. Whether a numerical fluence map represents either quantity or a machine-output-normalized amplitude depends on the model convention. This project initially uses **relative fluence amplitudes with an explicitly declared normalization**. An arbitrary array should not be interpreted as a calibrated particle count or absolute dose.

### 2.2. Dose describes energy absorption inside tissue

Absorbed dose is energy absorbed per unit mass, measured in Gy, or J/kg. It is a 3D field inside the patient, whereas the fluence map describes the beam input on a reference plane.

The project relationship is:

\[
\text{Fluence input }f
\quad\xrightarrow{\text{geometry, density, depth response, interpolation}}\quad
\text{Dose-surrogate output }D=Bf.
\]

Here \(D\) is the surrogate output. Numerical consistency alone does not establish how closely it approximates actual absorbed dose; that requires separate physical evidence.

An oral explanation:

> A fluence map describes how much radiation enters at each lateral beam position. A dose distribution describes how much energy is absorbed per unit mass at each location inside tissue. The same fluence map can produce different dose distributions when the geometry or density changes.

Given \(f\), predicting \(D\) is the forward calculation. Finding \(f\) from a dose objective is an optimization problem. The adjoint maps objective sensitivities back to the input; it does not directly invert dose to recover fluence.

## 3. Second explanation: why does TMR need measurement conditions?

TMR compares the dose at depth \(d\) with the dose at the reference maximum-dose depth \(d_{\max}\), using the **same source-to-measurement-point distance and the same field size at that point**:

\[
\operatorname{TMR}(d)
=\frac{D(d;\ R,A_Q,Q)}{D(d_{\max};\ R,A_Q,Q)}.
\]

Here \(R\) denotes the measurement source distance, \(A_Q\) the field at the measurement point, and \(Q\) the beam quality. A 1D notation such as \(c(d)\) suppresses a fixed set of measurement conditions; it does not imply that these conditions have no effect. See IAEA §6.8.5 and the project's Background section.

The most relevant information is:

| Information | Consequence for implementation |
|---|---|
| Depth units and water-equivalent depth convention | Mixing millimeters and centimeters gives incorrect lookup positions; the relative-density definition must also agree |
| Beam quality, field size, and phantom conditions | The curve includes depth and scatter response under those conditions; it is not a universal beam attenuation function |
| Reference depth and normalization | Establishes which values equal 1 and how the curve can be combined with fluence and the geometric factor |
| Relative fluence and dose scale | A relative table does not establish an absolute dose calibration in Gy |
| Measured depth range | Out-of-range behavior must be explicit, rather than silently extrapolated or clamped |

The laboratory should primarily supply measurement metadata. Numerical interpolation, boundary handling, and out-of-range rules must be selected, documented, and verified during implementation. Geometry verification can begin before TMR data arrive.

An oral explanation:

> TMR is a measured relative depth response for a specified beam, field, and measurement geometry. It is not a universal constant determined only by depth. I need the measurement conditions to choose the lookup depth, interpret the normalization, and combine the curve consistently with the geometric factor.

PDD holds source-to-surface distance fixed, so deeper measurement points are also farther from the source. TMR holds source-to-measurement-point distance fixed between the two dose measurements. A fixed-SSD PDD curve divided by 100 cannot simply replace TMR. Actual conversion also depends on field-size and scatter conventions.

## 4. Third explanation: why is source distance different from radiological depth?

Four quantities must be distinguished:

| Quantity | Definition | Depends on density? |
|---|---|---|
| Source-to-point distance \(r\) | \(\|P-S\|\) | No |
| Ray path length inside the phantom \(\ell\) | \(r-r_{\rm entry}\) for the connected phantom used here | No |
| Depth projected along the central-axis direction | \(z-z_{\rm entry}\) in this fixture | No |
| Water-equivalent/radiological depth \(\widehat r\) | \(\int_{r_{\rm entry}}^r \rho_{\rm rel}(P(t))\,dt\) | Yes |

### 4.1. A numerical example

Let the source be at \((0,0,-1000)\) mm, the reference plane at \(z=0\), and the water cube occupy \([-50,50]^3\) mm.

At central-axis isocenter \(P=(0,0,0)\):

- Source-to-point distance: \(r=1000\) mm.
- Phantom entry: \(r_{\rm entry}=950\) mm.
- Entry-to-point path length: \(\ell=50\) mm.
- In uniform water, \(\rho_{\rm rel}=1\), so \(\widehat r=50\) mm.

If the slab \(-10\le z<10\) mm instead has test density 2, the path to isocenter contains 40 mm of water and 10 mm of the denser slab:

\[
\widehat r=40\times1+10\times2=60\ \mathrm{mm}.
\]

The source distance remains 1000 mm and the geometric path remains 50 mm. Only water-equivalent depth changes. Density 2 is a synthetic test parameter, not a calibrated representation of a particular tissue.

### 4.2. Off-axis ray length also differs from axial depth

The reference-plane point \((u,v)=(30,40)\) mm has:

\[
r_0=\sqrt{1000^2+30^2+40^2}=1001.249219725\ \mathrm{mm}.
\]

This ray enters through the upstream plane \(z=-50\). Its path from entry to the reference plane is:

\[
\ell=\frac{50}{\cos\theta}
=50\frac{r_0}{s}
=50.062460986\ \mathrm{mm},\qquad \cos\theta=s/r_0.
\]

Thus axial depth 50 mm, ray path length 50.06246 mm, and source distance 1001.24922 mm are distinct quantities.

An oral explanation:

> Source distance is measured from the machine source. Radiological depth starts at patient entry and integrates relative density along the ray. In water, it equals the path length inside the patient. In a heterogeneous medium, it also changes with density. The TMR lookup uses water-equivalent depth, not source distance.

The historical simple-slab illustration has been removed; current layered-phantom figures are in `../Lab TMR Transport/results/fcbb_layered/`.

## 5. Week-1 geometry derivation

The convention follows project §3A and NVBB §3.1 and Appendix A. The implementation is genuinely 3D; the displayed 2D slices are visualizations.

### 5.1. Source, reference plane, and ray

Set isocenter at the origin. Choose a right-handed orthonormal basis \(\{e_u,e_v,e_s\}\), with \(e_s\) pointing from the source toward isocenter. For source-to-axis distance \(s\):

\[
S=-se_s,\qquad P_0=ue_u+ve_v.
\]

The ray intersects the reference plane at \(P_0\). Its source-to-reference distance and unit direction are:

\[
r_0=\sqrt{s^2+u^2+v^2},\qquad
n=\frac{se_s+ue_u+ve_v}{r_0}.
\]

A point along the ray is:

\[
\boxed{P(u,v,r)=S+rn.}
\]

This equals the NVBB expression \(P=P_0+(r-r_0)n\), because \(P_0=S+r_0n\).

Special cases to check:

1. Central axis, \(u=v=0\): \(r_0=s\) and \(P=(r-s)e_s\).
2. At \(r=s,u=v=0\), the point is isocenter.
3. For a general ray, the reference-plane position is \(r=r_0\), which is not always \(s\).

### 5.2. Inverse coordinate map

For a patient-space point \(P\), define \(w=P-S\). When \(w\cdot e_s>0\):

\[
\boxed{
r=\|w\|,\qquad
u=s\frac{w\cdot e_u}{w\cdot e_s},\qquad
v=s\frac{w\cdot e_v}{w\cdot e_s}.
}
\]

Intersecting the line along \(w\) with the reference plane scales its axial component to \(s\). The source and points on or behind the plane through the source perpendicular to \(e_s\) are outside the normal domain of this forward-ray parameterization.

### 5.3. Volume Jacobian and geometric factor

A reference-plane area element \(du\,dv\) has projection factor \(\cos\theta=s/r_0\) as seen from the source. Its solid angle is:

\[
d\Omega=\frac{\cos\theta}{r_0^2}du\,dv
=\frac{s}{r_0^3}du\,dv.
\]

At source distance \(r\), the spherical area element is \(r^2d\Omega\). Multiplying by radial thickness \(dr\) gives:

\[
\boxed{dV=\frac{sr^2}{r_0^3}\,du\,dv\,dr.}
\]

Therefore:

\[
\boxed{J=\left|\det\frac{\partial P}{\partial(u,v,r)}\right|
=\frac{sr^2}{r_0^3},\qquad a=\frac1J=\frac{r_0^3}{sr^2}.}
\]

This is a change of coordinate volume measure. **Verifying it alone does not prove dose or energy conservation.** Its use must agree with the model's field quantity, fluence normalization, and TMR conditions.

For an algebraic derivation, set \(e_u=e_x,e_v=e_y,e_s=e_z\):

\[
P=\left(\frac{ru}{r_0},\frac{rv}{r_0},\frac{rs}{r_0}-s\right),
\]

\[
\frac{\partial P}{\partial(u,v,r)}=
\begin{pmatrix}
\frac{r(v^2+s^2)}{r_0^3}&-\frac{ruv}{r_0^3}&\frac{u}{r_0}\\
-\frac{ruv}{r_0^3}&\frac{r(u^2+s^2)}{r_0^3}&\frac{v}{r_0}\\
-\frac{rsu}{r_0^3}&-\frac{rsv}{r_0^3}&\frac{s}{r_0}
\end{pmatrix}.
\]

Its determinant is \(J\) above. Rotation into another right-handed orthonormal beam basis preserves that determinant.

### 5.4. Central-axis limit

When \(u=v=0\), \(r_0=s\):

\[
J=(r/s)^2,\qquad a=(s/r)^2.
\]

This recovers the central-axis inverse-square form, with \(a=1\) at \(r=s\).

On the off-axis reference plane, \(r=r_0\), so \(J=s/r_0\) and \(a=r_0/s\), which need not equal 1. This follows from the selected radial-distance and reference-plane-area measures. The off-axis factor cannot be replaced indiscriminately by the central-axis formula.

## 6. Synthetic phantom and numerical conventions

The geometry API's primary defaults follow the homogeneous-water commissioning dimensions reported by Lu and Chen (2010). These are literature-aligned verification choices, not clinical or patient-specific parameters. The quick analytic and transport experiments explicitly request the smaller fixture listed separately below.

| Item | Configuration |
|---|---|
| Patient coordinates | Cartesian patient-space axes with isocenter at the origin; chosen anatomical orientation is +x = patient left (LR), +y = posterior (AP), +z = superior (SI). This axis convention does not make the synthetic beam rotations clinical gantry angles. |
| Default beam | SAD 850 mm; source \((0,0,-850)\) mm at zero angle; reference plane \(z=0\) |
| Default water phantom | \(256\times256\times256\) mm³, \(256^3\) voxels |
| Default voxel spacing | 1 mm isotropic; values at voxel centers, array order `[z,y,x]` |
| Lightweight numerical fixture | 100 mm cube; \(40^3\) voxels at 2.5 mm. Geometry-only depth runner: SAD 1000 mm; transport tests: production SAD 850 mm |
| Fixture density | 1 inside water and 0 outside; optional synthetic density-2 slab at \(-10\le z<10\) mm |
| Fixture target mask | Sphere centered at `(0,0,15)` mm, radius 15 mm |
| Fixture avoidance mask | Sphere centered at `(25,0,5)` mm, radius 8 mm; a geometric label only |
| Example fluence | 32×32 cell-center samples on fixture reference-plane domain \([-40,40]^2\) mm; relative Gaussian amplitude |
| Density sampling | Piecewise constant within voxels at this stage; trilinear density interpolation has not been implemented |
| Integration | Midpoint quadrature after phantom entry; the exterior contribution from source to entry is zero |
| Boundaries | Half-open voxel domain, zero density outside; rays missing the phantom return no intersection |
| Precision | PyTorch CPU float64 |

The density slab and path integration are small diagnostics anticipating week 2, rather than a completed dose model. Slab interfaces align with voxel boundaries, so these experiments primarily isolate radial quadrature error rather than mixing it with complex density-representation error. The existing recorded depth and transport results use the lightweight fixture; the 256³ default was not used to generate those reported measurements.

### Literature-aligned divergence check

The 256³, 1-mm phantom is the phantom factory default. Small analytic unit tests explicitly request a 100-mm, 2.5-mm fixture to avoid allocating and processing more than 16 million cells for each small check. Transport tests use that smaller phantom at the production SAD; the full transport runner and its 6X TMR forward calculation use the full default phantom and SAD. The literature parameters are a reproducible homogeneous-water example, not a clinical prescription, and should not be assumed for the paper's heterogeneous examples without checking their specific setup.

For the divergence check, the source is at \((0,0,-850)\) mm and the reference plane is \(z=0\). Two rays pass through \(x=\pm100\) mm on that plane. Their transverse separation is 200.0 mm at the reference plane, 169.9 mm at the upstream face \(z=-128\) mm, and 230.1 mm at the downstream face \(z=128\) mm. Thus they share a finite source but are not parallel: beam width increases with source distance. This is a geometric check, not a dose or clinical validation. The reproducible plot is [divergence_literature_geometry.png](results/divergence_literature_geometry.png); exact measured coordinates and widths are saved by the experiment runner in [results.json](results/results.json).

![Geometry slices and synthetic phantom](results/geometry_overview.png)

The target and avoidance masks check region representation. They do not establish a clinical prescription or demonstrate completed optimization.

## 7. Recorded results and their interpretation

The runtime environment and raw values are recorded in `results/results.json`; test output is in `results/test_log.txt`.

| Check | Recorded result | Supported conclusion |
|---|---:|---|
| Unit checks | 12/12 passed | The listed special cases and domain behavior passed |
| Coordinate round trip: 1000 points, 3 beam angles | Maximum absolute error \(4.55\times10^{-13}\) mm | Forward/inverse maps agree on these samples |
| Analytic Jacobian vs. Cartesian finite-difference determinant | Maximum relative difference \(6.78\times10^{-11}\) | Agreement with an independent determinant check at finite-difference step 0.001 mm |
| Uniform-water depth, on and off axis | Maximum absolute error \(4.26\times10^{-14}\) mm | Water-equivalent depth agrees with analytic ray path length |
| BEV wedge volume, midpoint resolution 4→64 | Relative error about \(2.59\times10^{-5}\to1.01\times10^{-7}\) | Refinement improves volume integration of the smooth Jacobian |
| Density slab, 4 fixed rays, radial step 16→0.01 mm | Maximum depth error about 5.72→0.00400 mm | Radial refinement improves depth calculation for this synthetic case |

Interpretation limits:

- The wedge-volume check uses an independent rectangular-solid-angle formula. Its domain is a curved BEV wedge, not the patient cube.
- Water errors approach roundoff because the integrand is constant along each ray. This does not imply comparable accuracy for complex density, interpolation, or dose.
- With piecewise density, midpoint error depends on how samples align with interfaces. The 8 mm and 4 mm steps give equal errors in this experiment; strict improvement at every refinement should not be assumed.
- These results do not include TMR lookup, patient-dose resampling, or the complete forward/backward operator. They are not dose-engine validation or a completed adjoint study.

The historical simple-slab refinement figure has been removed. The numerical checks above are retained as historical test records.

## 8. Using the literature table and manuscript outline

[Related Work.md](<Related Work.md>) compares Bortfeld, IAEA, NVBB, FCBB, the AD survey, and unmatched-backprojector work. It states the reading scope, relevance, and limits of inference for each source.

Week 1 prioritizes IMRT background, TMR definitions, and NVBB geometry. AD and unmatched-operator papers provide context now; detailed derivations can proceed in weeks 2–3 as planned.

[Manuscript outline](../Manuscript_Outline.md) supplies an English structure for continued writing. At this stage, Results can contain only the geometry verification already performed. Discrete-derivative comparisons, sampling studies, and optimization results remain pending.

One source discrepancy needs follow-up: the project/NVBB factor \(a=r_0^3/(sr^2)\) differs from the expression printed in the supplied FCBB text. The literature table records the locations and check. This implementation follows the consistent project/NVBB convention and lists the discrepancy as a question for the professor.

## 9. Reproduction

Run the experiments from the relocated folder:

```bash
cd "Geometry"
python "Geometry test results.py"
```

Run only the checks:

```bash
cd "Geometry"
python -m unittest -v test_geometry
```

The recorded run used the existing Python 3.11.6, PyTorch 2.14.1, NumPy 1.26.4, and Matplotlib 3.10.3 environment. No packages were installed or the environment modified for this task. Other environments need the three packages; the JSON record identifies the versions used for these results.

`Geometry test results.py` generates phantom and fluence `.npz` files, JSON/CSV results, a test log, and three PNG figures. The `.npz` files store axis-center coordinates, spacing, and array ordering for later transport integration.

## 10. Five answers to understand before the meeting

1. **What do the three BEV coordinates mean?** \(u,v\) identify the reference-plane intersection; \(r\) is distance from the source along that ray.
2. **How is a point located inside the patient?** Travel distance \(r\) from the source along unit direction \(n\): \(P=S+rn\).
3. **Why is the Jacobian needed?** Uniform BEV coordinate increments do not represent equal patient-space volumes; use \(dV=Jdu\,dv\,dr\).
4. **What was checked this week?** Geometry and path lengths in simple density fields were checked; dose physics and the full adjoint were not verified.
5. **What comes next?** Obtain measured TMR and its measurement/normalization metadata, establish density and interpolation conventions, implement transport and the continuous adjoint, and then compare the three discrete-transpose implementations.

Review the code, figures, and derivations personally so that these answers reflect your own understanding. Current transport meeting notes are indexed in the project README.

## References

- Original project brief (maintained outside this repository), Background and §§2–4, 8, 10.
- Lu, 2010, NVBB paper, §3.1 and Appendix A; complete bibliographic information should be added in the manuscript reference list.
- [IAEA handbook](https://www-pub.iaea.org/MTCD/Publications/PDF/Pub1196_web.pdf), §§6.7.1, 6.8.5–6.8.6.
- Additional background sources and reading locations are listed in the [related-work comparison](<Related Work.md>).
