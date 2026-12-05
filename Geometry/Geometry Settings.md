# Geometry Model

This section defines the patient and beam geometry used in the transport and fluence-fitting studies. The geometry follows the finite-source BEV mapping used in the NVBB framework.

## Patient and BEV coordinates

The patient-volume coordinate system (PVCS) is Cartesian, with isocenter at the origin. The project convention is `+x` = patient left (LR), `+y` = posterior (AP), and `+z` = superior (SI). Coordinates are written `(x,y,z)`; voxel arrays are stored as `[z,y,x]`. Distances are in millimeters.

For a beam, `(e_u,e_v,e_s)` is a right-handed orthonormal basis, with `e_s` pointing from the source toward isocenter. Let `s` be the source-to-axis distance (SAD), and let `(u,v)` locate the ray on the reference plane through isocenter. Then

$$
S=-s e_s,\qquad P_0=u e_u+v e_v,\qquad
r_0=\sqrt{s^2+u^2+v^2},\qquad
n=\frac{s e_s+u e_u+v e_v}{r_0}.
$$

The point at source distance `r` along this ray is

$$
P(u,v,r)=S+r n.
$$

Here `r` is source-to-point distance, not depth from the patient surface. For a patient point `P`, define `w=P-S`; its inverse BEV coordinates are

$$
r=\|w\|_2,\qquad
u=s\frac{w\cdot e_u}{w\cdot e_s},\qquad
v=s\frac{w\cdot e_v}{w\cdot e_s},\qquad w\cdot e_s>0.
$$

The coordinate-volume Jacobian is

$$
dV=J\,du\,dv\,dr,\qquad
J=\left|\det\frac{\partial P}{\partial(u,v,r)}\right|
=\frac{s r^2}{r_0^3}.
$$

The reciprocal `1/J` is the corresponding geometric factor. It accounts for the coordinate-volume change; it is not, by itself, a dose model or a physical dose-conservation result.

## Synthetic study geometry

- **Patient grid:** 256 mm cubic volume, 1 mm isotropic spacing (`256³` voxel centers), with edges `[-128,128)` mm; reference SAD is 850 mm.
- **Water phantom:** uniform relative density 1.
- **Layered slab phantom:** layers extend across the transverse section and vary along `z`; sequence and synthetic coefficients are listed in [`layers.csv`](../TMR%20Transport/results/lab_6x/layers.csv). These are not CT-derived or calibrated tissue densities.
- **Structure representation:** one `uint8` label volume, with 0 for normal tissue, 1 for target, and 2 for illustrative avoidance/OAR. Target and avoidance masks are derived by testing these label values; the label volume has the same `[z,y,x]` shape as density and does not alter density. The geometry default target is a sphere centered at `(0,0,15)` mm, radius 15 mm; the default avoidance sphere is centered at `(25,0,5)` mm, radius 8 mm. Fluence fitting can instead use a reproducible synthetic irregular target generated from a seed.
- **Four-field fitting setup:** AP, PA, left-lateral, and right-lateral source directions. These synthetic directions follow the project anatomical axes and are not clinical machine gantry instructions. For each beam, target voxel centers are mapped through the inverse BEV transform; the occupied BEV bixels define the fluence-map support.

Transport, discrete-transpose verification, and fluence fitting use the water phantom; the layered phantom is used for transport studies. The geometry and sampling details for each study are summarized in the [repository README](../README.md).

## Geometry verification

The implementation checks the forward/inverse maps, central and off-axis rays, Jacobian, phantom intersections, and radiological path length. Geometry diagrams and recorded checks are in [`results/`](results/).

For SAD 850 mm, rays through `u=±100 mm, v=0` are 200 mm apart on the reference plane. In the 256 mm phantom their separation is about 169.90 mm at `z=-128 mm` and 230.10 mm at `z=128 mm`, demonstrating finite-source divergence.

## References

- Lu W. A non-voxel-based broad-beam (NVBB) framework for IMRT treatment planning. *Physics in Medicine & Biology*. 2010;55(23):7175–7210. [doi:10.1088/0031-9155/55/23/002](https://doi.org/10.1088/0031-9155/55/23/002).
- Lu W, Chen M. Fluence-convolution broad-beam (FCBB) dose calculation. *Physics in Medicine & Biology*. 2010;55(23):7211–7229. [doi:10.1088/0031-9155/55/23/003](https://doi.org/10.1088/0031-9155/55/23/003).
