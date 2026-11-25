"""Check geometry against analytic answers and independent estimates.
In the following 15 tests, we mainly want to verify:
(1) The transformation between BEV coordinates and patient coordinates is correct
(2) Beam direction and coordinate basis are correctly defined
(3) The geometric factor and Jacobian are correctly computed
(4) Beam intersection with the patient volume is correctly determined
(5) Density integration along the ray is correctly performed
(6) The calculation radiological depth is correct
(7) A finite-SAD point source produces rays that spread across a patient-sized depth
(8) Literature-aligned geometry is the default, with lightweight fixtures selected explicitly
Run with: python -m unittest -v test_geometry or just run this script
Each test documents its expected result. Coordinates and tolerances expressed
as lengths use mm. Small absolute tolerances are appropriate for this fixed
CPU float64 fixture; they do not establish dose accuracy or adjoint validity.
"""
import math
import unittest
import torch
from geometry import (Beam, DEFAULT_PHANTOM_SIDE_MM, DEFAULT_SAD_MM,
                      DEFAULT_VOXEL_SPACING_MM, tensor, make_phantom,
                      ray_box_interval, radiological_depth, finite_difference_jacobian)


SMALL_SAD_MM = 1000.0


def small_beam(rotation_deg=0.0):
    return Beam(sad_mm=SMALL_SAD_MM, rotation_deg=rotation_deg)


def small_phantom(with_slab=False):
    return make_phantom(with_slab, side_mm=100.0, spacing_mm=2.5)


class GeometryChecks(unittest.TestCase):
    """Checks covering coordinate maps, divergence, boundaries, and density paths."""

    def test_central_axis_isocenter(self):
        """At u=v=0 and r=s, P=S+s*e_s must be the patient origin(isocenter)."""
        beam = small_beam()
        self.assertLess(float(torch.linalg.vector_norm(beam.forward(0, 0, SMALL_SAD_MM))), 1e-12)

    def test_off_axis_reference_plane_uses_r0(self):
        """Off axis, the reference plane is reached at r0, not at SAD s."""
        beam = small_beam()
        _, r0 = beam.ray(30, 40)
        self.assertTrue(torch.allclose(beam.forward(30, 40, r0), tensor([30, 40, 0]), atol=1e-11, rtol=0))
        self.assertGreater(abs(float(beam.forward(30, 40, 1000)[2])), 1.0)

    def test_coordinate_roundtrip_with_rotation(self):
        """Recover 1000 BEV triples after forward/inverse maps at three angleses.
        BEV coordinates-forward()-PVCS-inverse()-BEV coordinates roundtrip."""
        # A fixed seed makes the same sample set available on every run.
        gen = torch.Generator().manual_seed(20261023)
        inputs = torch.rand((1000, 3), generator=gen, dtype=torch.float64)
        inputs = inputs * tensor([160, 160, 250]) + tensor([-80, -80, 875])
        for angle in [0, 25, 80]:
            beam = small_beam(rotation_deg=angle)
            actual = beam.inverse(beam.forward(*inputs.T))
            self.assertLess(float(torch.max(torch.abs(actual - inputs))), 1e-10)

    def test_unit_ray_and_right_handed_basis(self):
        """Check unit ray length and a basis determinant of +1 after rotation."""
        beam = small_beam(rotation_deg=25)
        direction, _ = beam.ray(30, 40)
        self.assertAlmostEqual(float(torch.linalg.vector_norm(direction)), 1.0, places=14)
        self.assertAlmostEqual(float(torch.linalg.det(torch.stack([beam.eu, beam.ev, beam.es], dim=1))), 1.0, places=14)

    def test_finite_source_rays_diverge_across_literature_phantom(self):
        """A finite SAD makes an off-axis field widen through a 256-mm body."""
        sad = 850.0
        beam = Beam(sad_mm=sad)
        half_field = 100.0
        x_at_z = {}
        for z in [-128.0, 0.0, 128.0]:
            positions = []
            for u in [-half_field, half_field]:
                direction, _ = beam.ray(u, 0.0)
                distance = (z - float(beam.source[2])) / float(direction[2])
                point = beam.forward(u, 0.0, distance)
                self.assertAlmostEqual(float(point[2]), z, places=12)
                positions.append(float(point[0]))
            x_at_z[z] = positions

        width_at_entry = x_at_z[-128.0][1] - x_at_z[-128.0][0]
        width_at_reference = x_at_z[0.0][1] - x_at_z[0.0][0]
        width_at_exit = x_at_z[128.0][1] - x_at_z[128.0][0]
        self.assertAlmostEqual(width_at_reference, 2 * half_field, places=12)
        self.assertLess(width_at_entry, width_at_reference)
        self.assertLess(width_at_reference, width_at_exit)
        self.assertAlmostEqual(width_at_entry, 2 * half_field * (sad - 128) / sad, places=12)
        self.assertAlmostEqual(width_at_exit, 2 * half_field * (sad + 128) / sad, places=12)

    def test_central_axis_geometric_factor(self):
        """The NVBB factor must reduce to inverse-square scaling on axis."""
        beam = small_beam()
        for r in [900.0, 1000.0, 1100.0]:
            self.assertAlmostEqual(float(beam.geometric_factor(0, 0, r)), (SMALL_SAD_MM / r)**2, places=14)

    def test_jacobian_against_cartesian_finite_differences(self):
        """Compare analytic J with det(dP/dq) estimated by centered differences."""
        for angle in [0, 25]:
            beam = small_beam(rotation_deg=angle)
            for q in [[0, 0, 1000], [30, 40, 980], [-60, 20, 1050]]:
                numerical = float(torch.linalg.det(finite_difference_jacobian(beam, q)))
                exact = float(beam.jacobian(*q))
                # Relative tolerance allows cancellation in finite differences.
                self.assertLess(abs(numerical / exact - 1), 2e-8)

    def test_reject_source_and_backward_points(self):
        """Reject r=0 and points outside the forward coordinate-map domain."""
        beam = small_beam()
        with self.assertRaises(ValueError):
            beam.forward(0, 0, 0)
        with self.assertRaises(ValueError):
            beam.inverse(beam.source)
        with self.assertRaises(ValueError):
            beam.inverse(tensor([0, 0, -1100]))

    def test_axis_aligned_ray_entry_and_miss(self):
        """The axial cube interval is [950,1050] mm; a distant ray misses it."""
        beam, phantom = small_beam(), small_phantom()
        interval = ray_box_interval(beam.source, tensor([0, 0, 1]), phantom.lower_xyz, phantom.upper_xyz)
        self.assertEqual(interval, (950.0, 1050.0))
        direction, _ = beam.ray(200, 0)
        self.assertIsNone(ray_box_interval(beam.source, direction, phantom.lower_xyz, phantom.upper_xyz))

    def test_uniform_water_depth_analytic_axis_and_off_axis(self):
        """To z=0, water depth is 50/cos(theta) = 0.05*r0 for SAD 1000."""
        beam, phantom = small_beam(), small_phantom()
        for u, v in [(0, 0), (30, 40), (-25, 15)]:
            r0 = math.sqrt(SMALL_SAD_MM**2 + u*u + v*v)
            for step in [13.0, 2.0, 0.25]:
                actual = radiological_depth(beam, u, v, r0, phantom, step)
                self.assertAlmostEqual(actual, 0.05 * r0, places=10)

    def test_upstream_vacuum_and_exterior(self):
        """Depth before entry is zero; density is zero outside and at z=50."""
        beam, phantom = small_beam(), small_phantom()
        self.assertEqual(radiological_depth(beam, 0, 0, 900, phantom), 0)
        self.assertEqual(float(phantom.sample(tensor([0, 0, -51]))), 0)
        self.assertEqual(float(phantom.sample(tensor([0, 0, 50]))), 0)

    def test_slab_at_interface_aligned_quadrature(self):
        """Aligned midpoint cells give 80*1 + 20*2 = 120 mm water-equivalent."""
        # Full 100 mm axis path: 80 mm of rho=1 and 20 mm of rho=2.
        value = radiological_depth(small_beam(), 0, 0, 1050, small_phantom(True), 1.0)
        self.assertAlmostEqual(value, 120.0, places=10)

    def test_phantom_masks_and_volume(self):
        """Check cube size and nonempty, disjoint illustrative region masks."""
        p = small_phantom()
        self.assertEqual(tuple(p.rho_rel.shape), (40, 40, 40))
        self.assertEqual(p.rho_rel.numel() * p.spacing_mm**3, 1_000_000.0)
        self.assertGreater(int(p.target.sum()), 0)
        self.assertGreater(int(p.avoidance.sum()), 0)
        self.assertEqual(int((p.target & p.avoidance).sum()), 0)

    def test_phantom_dimensions_are_configurable(self):
        """Check custom grid dimensions and reject invalid side/spacing ratios."""
        p = make_phantom(side_mm=20, spacing_mm=1)
        self.assertEqual(tuple(p.rho_rel.shape), (20, 20, 20))
        self.assertEqual(tuple(float(v) for v in p.lower_xyz), (-10.0, -10.0, -10.0))
        self.assertEqual(p.spacing_mm, 1.0)
        with self.assertRaises(ValueError):
            make_phantom(side_mm=10, spacing_mm=3)
        with self.assertRaises(ValueError):
            make_phantom(side_mm=10, spacing_mm=0)

    def test_literature_aligned_geometry_is_the_default(self):
        """Check public defaults without allocating a 256-cubed phantom."""
        self.assertEqual(DEFAULT_SAD_MM, 850.0)
        self.assertEqual(DEFAULT_PHANTOM_SIDE_MM, 256.0)
        self.assertEqual(DEFAULT_VOXEL_SPACING_MM, 1.0)
        self.assertEqual(Beam().sad_mm, DEFAULT_SAD_MM)


if __name__ == '__main__':
    unittest.main(verbosity=2)
