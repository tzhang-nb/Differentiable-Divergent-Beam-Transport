"""Define geometry and density-path functions for this Project.

Conventions follow the project brief and Lu (2010), NVBB section 3.1, eqs. 6-14.
All lengths are in mm; calculations use CPU torch.float64. Patient-space points have
last axis [x, y, z], while density arrays use [z, y, x]. For anatomical orientation,
this project maps +x to patient left (LR), +y to posterior (AP), and +z to superior
(SI). This labels the coordinate axes; it does not turn the synthetic beam rotations
into clinical gantry angles. BEV coordinates are (u, v, r): reference-plane
coordinates u/v and source-to-point distance r.

Read Beam first, then Phantom and radiological_depth. This module defines
functions without running an experiment; Another script,Geometry test results.py supplies
that workflow.
It computes geometry and path lengths, not measured-TMR dose or its adjoint.
"""
from dataclasses import dataclass
import math
import random
import torch

DTYPE = torch.float64
DEFAULT_SAD_MM = 850.0
DEFAULT_PHANTOM_SIDE_MM = 256.0
DEFAULT_VOXEL_SPACING_MM = 1.0
LABEL_NORMAL = 0
LABEL_TARGET = 1
LABEL_AVOIDANCE = 2


def tensor(value):
    """Convert a scalar/array to the common CPU double-precision tensor type."""
    return torch.as_tensor(value, dtype=DTYPE, device="cpu")


@dataclass
class Beam:
    """Fixed divergent-beam geometry with isocenter at the patient origin.

    sad_mm is s, the source-to-isocenter distance; its default 850 mm follows
    the cited commissioning configuration. rotation_deg rotates the beam
    basis about rotation_axis; this is a synthetic angle convention, not a
    declaration of clinical gantry coordinates. Patient axes use +x = left,
    +y = posterior, and +z = superior; zero-angle source is therefore inferior.
    """
    sad_mm: float = DEFAULT_SAD_MM
    rotation_deg: float = 0.0
    rotation_axis: str = "y"

    def __post_init__(self):
        """Build the right-handed orthonormal basis and source S = -s e_s."""
        if not math.isfinite(self.sad_mm) or self.sad_mm <= 0:
            raise ValueError("SAD must be finite and positive.")
        if self.rotation_axis not in {"x", "y", "z"}:
            raise ValueError("Beam rotation_axis must be one of 'x', 'y', or 'z'.")
        theta = math.radians(self.rotation_deg)
        c, s = math.cos(theta), math.sin(theta)
        if self.rotation_axis == "x":
            rotation = tensor([[1, 0, 0], [0, c, -s], [0, s, c]])
        elif self.rotation_axis == "y":
            rotation = tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        else:
            rotation = tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        # Rotate the zero-angle BEV basis; e_s points toward isocenter.
        self.eu = rotation @ tensor([1.0, 0.0, 0.0])
        self.ev = rotation @ tensor([0.0, 1.0, 0.0])
        self.es = rotation @ tensor([0.0, 0.0, 1.0])
        self.source = -self.sad_mm * self.es

    def ray(self, u, v):
        """Return (unit direction, r0) for reference-plane coordinates in mm.

        u and v may be broadcastable arrays. The direction has shape
        (..., 3), and r0 has shape (...). Here r0 is source-to-reference-plane
        intersection distance, which exceeds s for an off-axis ray.
        """
        u, v = torch.broadcast_tensors(tensor(u), tensor(v))
        r0 = torch.sqrt(self.sad_mm**2 + u**2 + v**2)
        # q = P0 - S; dividing by its length r0 gives a unit ray direction.
        q = self.sad_mm * self.es + u[..., None] * self.eu + v[..., None] * self.ev
        return q / r0[..., None], r0

    def forward(self, u, v, r):
        """Map BEV (u, v, r) in mm to patient points (..., 3): P = S + r n.

        This is a forward coordinate map, not the fluence-to-dose operator.
        r is positive source distance, not depth since patient entry.
        """
        u, v, r = torch.broadcast_tensors(tensor(u), tensor(v), tensor(r))
        if not torch.isfinite(torch.stack([u, v, r])).all() or torch.any(r <= 0):
            raise ValueError("Finite BEV coordinates and positive source distance required.")
        direction, _ = self.ray(u, v)
        return self.source + r[..., None] * direction

    def inverse(self, points):
        """Map patient points (..., 3) to BEV coordinates (..., 3), all in mm.

        Only w dot e_s > 0, with w = P - S, is admissible. Scaling the axial
        component of w to s finds its intersection with the reference plane.
        This inverse coordinate map is not a backward/adjoint dose operator.
        """
        points = tensor(points)
        if points.shape[-1] != 3 or not torch.isfinite(points).all():
            raise ValueError("Expected finite xyz coordinates.")
        w = points - self.source
        axial = w @ self.es
        if torch.any(axial <= 0):
            raise ValueError("Point must be in front of the source plane.")
        return torch.stack([
            self.sad_mm * (w @ self.eu) / axial,
            self.sad_mm * (w @ self.ev) / axial,
            torch.linalg.vector_norm(w, dim=-1),
        ], dim=-1)

    def jacobian(self, u, v, r):
        """Return the volume Jacobian J = s r^2 / r0^3, not a 3x3 matrix.

        dV = J du dv dr. The r^2/r0^2 area expansion and s/r0 obliquity
        factor account for divergence and reference-plane projection.
        """
        _, r0 = self.ray(u, v)
        r = tensor(r)
        if torch.any(r <= 0):
            raise ValueError("Exclude the source singularity.")
        return self.sad_mm * r**2 / r0**3

    def geometric_factor(self, u, v, r):
        """Return a = 1/J under the project/NVBB convention.

        On axis this is (s/r)^2. This geometric factor alone is not dose;
        the depth-response model and its normalization are separate inputs.
        """
        return 1.0 / self.jacobian(u, v, r)


def ray_box_interval(origin, direction, lower, upper):
    """Intersect a forward ray with an axis-aligned box, all lengths in mm.

    Return (entry_distance, exit_distance) measured from origin, or None if
    there is no positive-length intersection. direction must be a unit vector.
    This function handles one ray at a time. The slab algorithm intersects
    the admissible distance intervals for the three Cartesian axes.
    """
    origin, direction, lower, upper = map(tensor, (origin, direction, lower, upper))
    if not torch.isclose(torch.linalg.vector_norm(direction), tensor(1.0), atol=1e-12):
        raise ValueError("Ray direction must have unit norm.")
    near, far = 0.0, math.inf
    for o, d, lo, hi in zip(origin.tolist(), direction.tolist(), lower.tolist(), upper.tolist()):
        if abs(d) < 1e-14:
            # A parallel ray misses the box if it lies outside this axis slab.
            if not lo <= o <= hi:
                return None
            continue
        a, b = (lo - o) / d, (hi - o) / d
        # min/max also handle a negative direction component correctly.
        near, far = max(near, min(a, b)), min(far, max(a, b))
        if far <= near:
            return None
    return near, far


@dataclass
class Phantom:
    """Voxelized synthetic density and region labels, with isotropic spacing.

    rho_rel contains dimensionless relative density, not CT numbers.
    structure_labels is a uint8 [z,y,x] label map: 0 normal tissue,
    1 target, and 2 illustrative avoidance region.
    lower_xyz is the lower cell boundary, not the first cell center.
    """
    rho_rel: torch.Tensor  # [z,y,x], piecewise-constant cell values
    lower_xyz: torch.Tensor
    spacing_mm: float
    structure_labels: torch.Tensor  # [z,y,x], uint8

    @property
    def target(self):
        """Boolean target mask derived from the shared multi-label volume."""
        return self.structure_labels == LABEL_TARGET

    @property
    def avoidance(self):
        """Boolean avoidance mask derived from the shared multi-label volume."""
        return self.structure_labels == LABEL_AVOIDANCE

    @property
    def upper_xyz(self):
        """Upper boundary in xyz order; reverse the stored zyx array shape."""
        return self.lower_xyz + self.spacing_mm * tensor(self.rho_rel.shape[::-1])

    def sample(self, points):
        """Piecewise-constant voxel lookup. Exterior density is exactly zero.

        Week 1 tests the geometry of a known density field. Trilinear density
        interpolation and its distinct boundary conventions belong to the next step.
        """
        points = tensor(points)
        shape = points.shape[:-1]
        flat = points.reshape(-1, 3)
        # Floor selects the containing cell. Use a half-open [lower, upper)
        # domain so upper-boundary points are outside and never index past it.
        indices = torch.floor((flat - self.lower_xyz) / self.spacing_mm).to(torch.int64)
        valid = ((flat >= self.lower_xyz) & (flat < self.upper_xyz)).all(dim=-1)
        result = torch.zeros(len(flat), dtype=DTYPE)
        idx = indices[valid]
        # Input positions are xyz; density indexing is [z, y, x].
        result[valid] = self.rho_rel[idx[:, 2], idx[:, 1], idx[:, 0]]
        return result.reshape(shape)


def make_phantom(with_slab=False, side_mm=DEFAULT_PHANTOM_SIDE_MM,
                 spacing_mm=DEFAULT_VOXEL_SPACING_MM, target_shape='sphere',
                 target_seed=20261204):
    """Create the 256 mm literature-aligned grid with 1 mm voxels by default.

    These are test coefficients, not a patient CT-to-density calibration.
    Structure labels are illustrative and do not specify a clinical plan.
    target_shape may be 'sphere' (the geometry-study default) or
    'random_lobulated' (a reproducible synthetic optimization target).
    The default dimensions match the homogeneous-water grid reported for
    commissioning and homogeneous-media tests in Lu and Chen (2010). Smaller
    verification fixtures should pass side_mm and spacing_mm explicitly.
    """
    if (not math.isfinite(side_mm) or side_mm <= 0
            or not math.isfinite(spacing_mm) or spacing_mm <= 0):
        raise ValueError("Phantom side and voxel spacing must be finite and positive.")
    if target_shape not in {'sphere', 'random_lobulated'}:
        raise ValueError("target_shape must be 'sphere' or 'random_lobulated'.")
    count = round(side_mm / spacing_mm)
    if count < 1 or not math.isclose(count * spacing_mm, side_mm, rel_tol=0, abs_tol=1e-10):
        raise ValueError("Phantom side must be an integer multiple of voxel spacing.")
    spacing = float(spacing_mm)
    lower = -float(side_mm) / 2
    axis = lower + (torch.arange(count, dtype=DTYPE) + 0.5) * spacing
    z = axis[:, None, None]
    y = axis[None, :, None]
    x = axis[None, None, :]
    rho = torch.ones((count, count, count), dtype=DTYPE)
    if with_slab:
        slab_layers = (axis >= -10) & (axis < 10)
        rho[slab_layers] = 2.0
    # A single uint8 label volume represents multiple mutually exclusive
    # regions; masks are derived from its label values when needed.
    labels = torch.zeros((count, count, count), dtype=torch.uint8)
    if target_shape == 'sphere':
        target = x**2 + y**2 + (z - 15)**2 <= 15**2
    else:
        # Synthetic irregular target: a compact ellipsoidal core plus random
        # lobes deliberately centered near/outside its boundary. A local RNG
        # and recorded seed make the generated shape repeatable.
        core_radii = (9.0, 8.0, 7.0)
        target = ((x / core_radii[0])**2 + (y / core_radii[1])**2
                  + ((z - 15.0) / core_radii[2])**2 <= 1.0)
        rng = random.Random(int(target_seed))
        for _ in range(8):
            azimuth = rng.uniform(0.0, 2.0 * math.pi)
            cos_polar = rng.uniform(-1.0, 1.0)
            sin_polar = math.sqrt(1.0 - cos_polar**2)
            direction = (sin_polar * math.cos(azimuth),
                         sin_polar * math.sin(azimuth), cos_polar)
            surface_denom = math.sqrt(sum(
                (core_radii[i] * direction[i])**2 for i in range(3)
            ))
            center_scale = rng.uniform(0.82, 1.02)
            cx = center_scale * core_radii[0]**2 * direction[0] / surface_denom
            cy = center_scale * core_radii[1]**2 * direction[1] / surface_denom
            cz = 15.0 + center_scale * core_radii[2]**2 * direction[2] / surface_denom
            radius = rng.uniform(4.0, 6.0)
            lobe = (x - cx)**2 + (y - cy)**2 + (z - cz)**2 <= radius**2
            target |= lobe
    avoidance = (x - 25)**2 + y**2 + (z - 5)**2 <= 8**2
    labels[target] = LABEL_TARGET
    # The current illustrative regions are disjoint; preserve target labels
    # if future test contours overlap.
    labels[avoidance & ~target] = LABEL_AVOIDANCE
    return Phantom(rho, tensor([lower] * 3), spacing, labels)


def radiological_depth(beam, u, v, r_end, phantom, max_step_mm=1.0):
    """Integrate relative density along one ray to obtain water-equivalent mm.

    Approximate integral rho_rel(P(t)) dt from phantom entry to r_end.
    r_end is source distance in mm. max_step_mm bounds the actual midpoint
    interval size. Missing rays and points before entry have depth zero;
    endpoints beyond the phantom are clipped to exit (exterior density zero).
    Returns a Python float. This diagnostic is not a differentiable full
    transport implementation; density lookup is currently piecewise constant.
    """
    if max_step_mm <= 0:
        raise ValueError("Sampling step must be positive.")
    direction, _ = beam.ray(u, v)
    interval = ray_box_interval(beam.source, direction, phantom.lower_xyz, phantom.upper_xyz)
    if interval is None or float(r_end) <= interval[0]:
        return 0.0
    start, stop = interval[0], min(float(r_end), interval[1])
    # Fit an integer number of equal intervals exactly into [start, stop].
    count = max(1, math.ceil((stop - start) / max_step_mm))
    step = (stop - start) / count
    r = start + (torch.arange(count, dtype=DTYPE) + 0.5) * step
    # Sample each interval at its midpoint, then sum rho * path length.
    rho = phantom.sample(beam.source + r[:, None] * direction)
    return float(rho.sum() * step)


def finite_difference_jacobian(beam, coords, eps_mm=1e-3):
    """Estimate the 3x3 derivative d(x,y,z)/d(u,v,r) by centered differences.

    coords is a single BEV triple in mm. Column j perturbs only coordinate j.
    Taking this matrix's determinant gives an independent numerical check
    of Beam.jacobian. This is not a finite-difference dose-gradient check.
    """
    coords = tensor(coords)
    columns = []
    for j in range(3):
        offset = torch.zeros(3, dtype=DTYPE)
        offset[j] = eps_mm
        columns.append((beam.forward(*(coords + offset)) - beam.forward(*(coords - offset))) / (2 * eps_mm))
    return torch.stack(columns, dim=1)
