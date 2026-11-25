"""Lab-table transport checks against independent analytic/model references.

Run: python run_transport.py --test-only
Floating-point tolerances apply to exact affine/constant cases. Slab and
continuous-adjoint tolerances also allow the specified midpoint quadrature
error. None of these thresholds is a published clinical accuracy criterion.
"""
import shutil
import struct
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from transport import TMRTable, DEFAULT_DATA, STEM, load_lab_tmr
from transport import (UniformGrid,DTYPE,Beam,make_phantom,patient_grid,density_at,ray_intervals,
                       accumulate_depth,ForwardModel,sampled_continuous_adjoint,
                       water_depth_reference,slab_depth_reference)
from geometry import (DEFAULT_PHANTOM_SIDE_MM, DEFAULT_SAD_MM,
                      DEFAULT_VOXEL_SPACING_MM, ray_box_interval)
from transport import cone_fluence,radially_modulated_fluence
from transport import (LAYERS, Layer, layer_rows, make_layered_phantom,
    axial_integral, layered_depth_reference, circular_fluence)
from transport import accumulate_depth, density_at


torch.set_num_threads(4)


def small_beam(rotation_deg=0.0):
    """Use the production SAD with a lightweight phantom for fast unit checks."""
    return Beam(rotation_deg=rotation_deg)


def small_phantom(with_slab=False):
    """Use a 40^3 geometry fixture for fast, deterministic analytic checks."""
    return make_phantom(with_slab,side_mm=100.0,spacing_mm=2.5)


class ProductionGeometryChecks(unittest.TestCase):
    """Check that the transport package adopts the documented production defaults."""
    def test_default_beam_and_phantom_match_literature_configuration(self):
        beam=Beam()
        phantom=make_phantom()
        self.assertEqual(beam.sad_mm,DEFAULT_SAD_MM)
        self.assertEqual(DEFAULT_SAD_MM,850.0)
        self.assertEqual(tuple(phantom.rho_rel.shape),(256,256,256))
        self.assertEqual(DEFAULT_PHANTOM_SIDE_MM,256.0)
        self.assertEqual(phantom.spacing_mm,DEFAULT_VOXEL_SPACING_MM)
        self.assertEqual(phantom.lower_xyz.tolist(),[-128.0,-128.0,-128.0])
        self.assertEqual(phantom.upper_xyz.tolist(),[128.0,128.0,128.0])
        axis=torch.tensor([-128.0,128.0],dtype=DTYPE)
        z,y,x=torch.meshgrid(axis,axis,axis,indexing='ij')
        corners=torch.stack([x,y,z],dim=-1)
        bev=beam.inverse(corners)
        self.assertLessEqual(float(bev[...,:2].abs().max()),160.0)
        self.assertGreaterEqual(float(bev[...,2].min()),700.0)
        self.assertLessEqual(float(bev[...,2].max()),1050.0)


class FluenceMapChecks(unittest.TestCase):
    """Check the test maps derived from FCBB Figures 6 and 7."""
    def test_cone_map_is_unit_peak_and_aperture_limited(self):
        u=torch.tensor([0.,100.,100.,110.],dtype=DTYPE)
        v=torch.tensor([0.,0.,100.,0.],dtype=DTYPE)
        values=cone_fluence(u,v)
        self.assertEqual(float(values[0]),1.)
        self.assertGreater(float(values[1]),0.)
        self.assertEqual(float(values[2]),0.)
        self.assertEqual(float(values[3]),0.)
        self.assertTrue(torch.all((values>=0)&(values<=1)))

    def test_radial_modulation_matches_paper_formula(self):
        u=torch.tensor([0.,10.,20.,101.],dtype=DTYPE)
        v=torch.zeros_like(u)
        values=radially_modulated_fluence(u,v)
        self.assertTrue(torch.allclose(values[:3],torch.tensor([1.,0.,1.],dtype=DTYPE),atol=1e-14,rtol=0))
        self.assertEqual(float(values[3]),0.)


class SamplingChecks(unittest.TestCase):
    """Verify physical units, normalized locations, interpolation, and support."""
    def setUp(self):
        """Use the retained 40^3 water fixture for sampling checks."""
        self.phantom=small_phantom()
        self.grid=patient_grid(self.phantom)

    def test_normalization_centers_and_edges(self):
        """False-aligned edges map to +/-1; first cell centers map to +/-0.975."""
        points=torch.tensor([[-50,-50,-50],[0,0,0],[50,50,50],[10,0,0],[-48.75,-48.75,-48.75]],dtype=DTYPE)
        expected=torch.tensor([[-1,-1,-1],[0,0,0],[1,1,1],[.2,0,0],[-.975,-.975,-.975]],dtype=DTYPE)
        self.assertLess(float((self.grid.normalized(points)-expected).abs().max()),1e-14)

    def test_trilinear_reproduces_affine_field(self):
        """An affine xyz field has a known exact trilinear reconstruction inside centers."""
        xyz=self.grid.points()
        field=2+xyz[...,0]*.03-xyz[...,1]*.02+xyz[...,2]*.01
        points=torch.tensor([[3.2,-7.4,9.6],[-22.1,17.3,-31.7]],dtype=DTYPE)
        exact=2+points[:,0]*.03-points[:,1]*.02+points[:,2]*.01
        self.assertLess(float((self.grid.sample(field,points)-exact).abs().max()),1e-13)

    def test_water_boundary_extension_and_exterior(self):
        """Water stays one inside the physical box, including its half-cell margin."""
        points=torch.tensor([[-50,0,0],[-49.99,0,0],[49.99,0,0],[50,0,0],[0,0,-51]],dtype=DTYPE)
        self.assertTrue(torch.equal(density_at(self.phantom,points),torch.tensor([1,1,1,0,0],dtype=DTYPE)))

    def test_center_reproduction_and_axis_order(self):
        """Nonsymmetric xyz coefficients expose accidental x/z index reversal."""
        xyz=self.grid.points()
        values=xyz[...,0]+10*xyz[...,1]+100*xyz[...,2]
        points=xyz[::9,::11,::13]
        actual=self.grid.sample(values,points)
        expected=values[::9,::11,::13]
        self.assertLess(float((actual-expected).abs().max()),1e-10)

    def test_slab_is_reconstructed_with_ramps(self):
        """Unlike constant cells, the interface at z=-10 has interpolated density 1.5."""
        values=density_at(small_phantom(True),torch.tensor([[0,0,-11.25],[0,0,-10],[0,0,-8.75]],dtype=DTYPE))
        self.assertLess(float((values-torch.tensor([1,1.5,2],dtype=DTYPE)).abs().max()),1e-13)

    def test_invalid_nonuniform_axis(self):
        """Reject axes for which the regular-grid normalization would be wrong."""
        with self.assertRaises(ValueError):
            UniformGrid(torch.tensor([0.,1.,3.]),torch.arange(3),torch.arange(3))


class TableUtilityChecks(unittest.TestCase):
    """Verify generic table validation and I/O without inventing a beam curve."""
    def test_reject_invalid_tables(self):
        """Reject duplicate nodes or negative response values."""
        for depths,values in [([0,1,1],[.3,.5,.7]),([0,1],[.3,-.1])]:
            with self.assertRaises(ValueError):
                TMRTable(depths,values)

    def test_lab_csv_roundtrip(self):
        """Saved and reloaded lab-table values agree exactly."""
        table,_=load_lab_tmr()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'lab_tmr.csv'
            table.save_csv(path)
            loaded=TMRTable.load_csv(path)
            self.assertTrue(torch.equal(loaded.depth_mm,table.depth_mm))
            self.assertTrue(torch.equal(loaded.values,table.values))

    def test_lab_node_reproduction(self):
        """The table interpolant reproduces all original lab nodes."""
        table,_=load_lab_tmr()
        self.assertLess(float((table(table.depth_mm)-table.values).abs().max()),1e-15)






class DepthChecks(unittest.TestCase):
    """Compare batched integration with geometry and independent density oracles."""
    def test_batched_intersections_match_existing_scalar_geometry(self):
        """Batching must preserve the established scalar ray-box behavior."""
        u=torch.tensor([[0.,30.,200.]],dtype=DTYPE)
        v=torch.tensor([[0.,40.,0.]],dtype=DTYPE)
        phantom=small_phantom()
        for angle in [0.,25.]:
            beam=small_beam(rotation_deg=angle)
            directions,entry,exit,hit=ray_intervals(beam,u,v,phantom)
            for j in range(3):
                expected=ray_box_interval(beam.source,directions[0,j],phantom.lower_xyz,phantom.upper_xyz)
                self.assertEqual(bool(hit[0,j]),expected is not None)
                if expected:
                    self.assertAlmostEqual(float(entry[0,j]),expected[0],places=10)
                    self.assertAlmostEqual(float(exit[0,j]),expected[1],places=10)

    def test_water_all_radial_points_on_and_off_axis(self):
        """Constant density integrates to clipped path length, before/inside/after body."""
        beam,phantom=small_beam(),small_phantom()
        u=torch.tensor([[0.,30.,-25.]],dtype=DTYPE)
        v=torch.tensor([[0.,40.,15.]],dtype=DTYPE)
        r=torch.arange(780.,920.,2.,dtype=DTYPE)[:,None,None].expand(-1,1,3)
        actual=accumulate_depth(beam,phantom,u,v,r,780.,.7)
        _,entry,exit,hit=ray_intervals(beam,u,v,phantom)
        exact=(torch.minimum(r,exit[None])-entry[None]).clamp_min(0)*hit[None]
        self.assertLess(float((actual-exact).abs().max()),2e-10)

    def test_first_partial_interval(self):
        """The first cell-center depth includes entry-to-center length, not zero/full step."""
        u=v=torch.zeros((1,1),dtype=DTYPE)
        r=torch.tensor([800.25,800.75,801.25],dtype=DTYPE)[:,None,None]
        depth=accumulate_depth(small_beam(),small_phantom(),u,v,r,799.7,.2)
        self.assertLess(float((depth[:,0,0]-torch.tensor([.25,.75,1.25],dtype=DTYPE)).abs().max()),1e-13)

    def test_rotated_water_path(self):
        """Rotating the beam leaves constant-density path integration exact."""
        beam,phantom=small_beam(rotation_deg=25.),small_phantom()
        u=torch.tensor([[0.,25.,-20.]],dtype=DTYPE)
        v=torch.tensor([[0.,15.,-30.]],dtype=DTYPE)
        r=torch.linspace(780.,920.,77,dtype=DTYPE)[:,None,None].expand(-1,1,3)
        actual=accumulate_depth(beam,phantom,u,v,r,780.,.4)
        _,entry,exit,hit=ray_intervals(beam,u,v,phantom)
        expected=(torch.minimum(r,exit[None])-entry[None]).clamp_min(0)*hit[None]
        self.assertLess(float((actual-expected).abs().max()),2e-10)

    def test_reconstructed_slab_against_analytic_integral(self):
        """Compare with the integrated linear density ramps, not an incompatible sharp slab."""
        beam,phantom=small_beam(),small_phantom(True)
        u=v=torch.zeros((1,1),dtype=DTYPE)
        r=torch.arange(801.,899.1,.5,dtype=DTYPE)[:,None,None]
        depth=accumulate_depth(beam,phantom,u,v,r,799.,.1)
        points=beam.forward(u[None],v[None],r)
        reference=slab_depth_reference(beam,phantom,points)
        self.assertLess(float((depth-reference).abs().max()),2e-3)

    def test_slab_representation_difference_is_explicit(self):
        """At the interface the reconstructed and ideal sharp fields differ by 0.3125 mm."""
        beam,phantom=small_beam(),small_phantom(True)
        point=torch.tensor([[0,0,-10.]],dtype=DTYPE)
        difference=slab_depth_reference(beam,phantom,point)-slab_depth_reference(beam,phantom,point,False)
        self.assertAlmostEqual(float(difference[0]),.3125,places=12)

    def test_bad_steps_and_late_start_rejected(self):
        """A later-than-entry start would silently omit upstream material."""
        u=v=torch.zeros((1,1),dtype=DTYPE)
        r=torch.tensor([900.],dtype=DTYPE)[:,None,None]
        for start,step in [(780.,0.),(810.,1.)]:
            with self.assertRaises(ValueError):
                accumulate_depth(small_beam(),small_phantom(),u,v,r,start,step)


class ForwardChecks(unittest.TestCase):
    """Verify the implemented linear forward and its interpolation semantics."""
    @classmethod
    def setUpClass(cls):
        """Cache a small BEV forward setup shared by the algebraic checks."""
        cls.beam=small_beam()
        cls.phantom=small_phantom()
        cls.table,_=load_lab_tmr()
        cls.bev=UniformGrid.cell_centered([-80,-80,780],[80,80,920],(140,19,17))
        cls.model=ForwardModel(cls.beam,cls.phantom,cls.table,cls.bev,1.)

    def test_transport_matches_independent_product(self):
        """Inside one known BEV node, T f equals a * lab-table(depth) * f."""
        f=torch.ones(self.model.fluence_shape,dtype=DTYPE)*2
        k,j,i=40,9,8
        point=self.model.points[k,j,i]
        depth=water_depth_reference(self.beam,self.phantom,point)
        exact=self.beam.geometric_factor(self.model.u[j,i],self.model.v[j,i],self.model.r[k,j,i])*self.table(depth)*2
        self.assertAlmostEqual(float(self.model.transport(f)[k,j,i]),float(exact),places=12)

    def test_direct_reference_is_a_times_table_times_selected_fluence(self):
        """Check D(P)=a(P)c(rhat(P))f(u(P),v(P)) at patient-grid points."""
        uv=self.model.patient_bev
        fluence_function=radially_modulated_fluence
        depth=water_depth_reference(self.beam,self.phantom,self.model.patient_points)
        expected=(self.beam.geometric_factor(uv[...,0],uv[...,1],uv[...,2])*
                  self.table(depth)*fluence_function(uv[...,0],uv[...,1])*
                  self.model.bev_grid.inside(uv))
        actual=self.model.direct_reference(
            fluence_function,
            lambda points,coordinates:water_depth_reference(self.beam,self.phantom,points))
        self.assertLess(float((actual-expected).abs().max()),1e-14)

    def test_resampling_reproduces_affine_bev_field(self):
        """An affine u/v/r function exposes axis-order and normalized-coordinate mistakes."""
        coords=self.model.coords
        values=1+.01*coords[...,0]+.02*coords[...,1]+.003*(coords[...,2]-850)
        uv=self.model.patient_bev
        expected=1+.01*uv[...,0]+.02*uv[...,1]+.003*(uv[...,2]-850)
        self.assertLess(float((self.model.resample(values)-expected).abs().max()),2e-12)

    def test_forward_linearity_with_signed_test_inputs(self):
        """Signed arrays are algebraic probes, not nonnegative physical fluences."""
        gen=torch.Generator().manual_seed(29)
        f=torch.randn(self.model.fluence_shape,dtype=DTYPE,generator=gen)
        g=torch.randn(self.model.fluence_shape,dtype=DTYPE,generator=gen)
        lhs=self.model.forward(.7*f-.3*g)
        rhs=.7*self.model.forward(f)-.3*self.model.forward(g)
        self.assertLess(float((lhs-rhs).abs().max()),2e-13)

    def test_zero_and_scaling(self):
        """There is no dose-maximum renormalization or additive offset."""
        f=torch.ones(self.model.fluence_shape,dtype=DTYPE)
        self.assertEqual(float(self.model.forward(f*0).abs().max()),0.)
        self.assertLess(float((self.model.forward(2*f)-2*self.model.forward(f)).abs().max()),1e-14)

    def test_fluence_autograd_connection(self):
        """The f->T->R path retains AD; ../Discrete Adjoint/test_adjoint.py verifies its VJP."""
        f=torch.ones(self.model.fluence_shape,dtype=DTYPE,requires_grad=True)
        grad=torch.autograd.grad(self.model.forward(f).sum(),f)[0]
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float(grad.abs().max()),0.)

    def test_q_has_zero_exterior_support(self):
        """Finite phantom support is included in the forward coefficients."""
        self.assertEqual(float(self.model.q[~self.model.inside].abs().max()),0.)
        self.assertTrue(torch.all(self.model.q>=0))

    def test_invalid_shapes_and_radial_coverage(self):
        """Reject incorrect fluence shape and a radial grid missing patient entry."""
        with self.assertRaises(ValueError):
            self.model.forward(torch.ones((2,2),dtype=DTYPE))
        with self.assertRaises(ValueError):
            ForwardModel(self.beam,self.phantom,self.table,
                         UniformGrid.cell_centered([-20,-20,890],[20,20,920],(30,3,3)))


class ContinuousAdjointChecks(unittest.TestCase):
    """Check the separately sampled continuous integral without calling R^T."""
    def test_uniform_field_in_water_vs_exact_table_integral(self):
        """For y=1 and water, each ray integral is integral_0^L c(d) dd."""
        beam,phantom=small_beam(),small_phantom()
        table,_=load_lab_tmr()
        u=torch.tensor([[0.,30.]],dtype=DTYPE)
        v=torch.tensor([[0.,40.]],dtype=DTYPE)
        y=torch.ones_like(phantom.rho_rel)
        result=sampled_continuous_adjoint(beam,phantom,table,u,v,y,.1,.05)
        _,entry,exit,hit=ray_intervals(beam,u,v,phantom)
        exact=table.integral(exit-entry)
        self.assertLess(float((result-exact).abs().max()),2e-4)

    def test_zero_and_linearity(self):
        """The integral is linear in its patient-space test field."""
        beam,phantom=small_beam(),small_phantom()
        table,_=load_lab_tmr()
        u=v=torch.zeros((1,1),dtype=DTYPE)
        y=torch.ones_like(phantom.rho_rel)
        zero=sampled_continuous_adjoint(beam,phantom,table,u,v,y*0,1.,.5)
        self.assertEqual(float(zero.abs().max()),0.)
        one=sampled_continuous_adjoint(beam,phantom,table,u,v,y,1.,.5)
        two=sampled_continuous_adjoint(beam,phantom,table,u,v,y*2,1.,.5)
        self.assertAlmostEqual(float(two[0,0]),float(2*one[0,0]),places=12)


# Laboratory export checks and its use in both forward and adjoint calculations.
class LabTableChecks(unittest.TestCase):
    """Detect unit, endian, normalization, and boundary-policy mistakes."""
    @classmethod
    def setUpClass(cls):
        cls.table, cls.metadata = load_lab_tmr()

    def test_original_binary_values_preserved(self):
        """Independently decode all bytes with struct, without a rescaling step."""
        raw = (DEFAULT_DATA / f'{STEM}.img').read_bytes()
        expected = torch.tensor(struct.unpack('<300f', raw), dtype=DTYPE)
        self.assertTrue(torch.equal(self.table.values, expected))
        self.assertEqual(self.table.values.dtype, torch.float64)

    def test_depth_units_and_coordinates(self):
        """The observed 0.2-cm header step becomes 2 mm, not 0.2 mm."""
        self.assertEqual(len(self.table.depth_mm), 300)
        self.assertTrue(torch.allclose(self.table.depth_mm,
                                       torch.arange(300, dtype=DTYPE)*2,
                                       atol=1e-12, rtol=0))
        self.assertAlmostEqual(float(self.table.depth_mm[-1]), 598, places=12)

    def test_peak_and_zero_not_replaced(self):
        """Keep the original zero and maximum above one; do not peak-normalize."""
        self.assertEqual(float(self.table.values[0]), 0)
        self.assertEqual(int(self.table.values.argmax()), 9)
        self.assertAlmostEqual(float(self.table.values.max()), 1.0363240242004395, places=14)

    def test_interpolation_against_numpy(self):
        """Compare off-node lookups against an independent interpolation routine."""
        d = np.array([0., .7, 1., 3.3, 17., 99.1, 372.5, 597.9, 598.])
        expected = np.interp(d, self.table.depth_mm.numpy(), self.table.values.numpy())
        np.testing.assert_allclose(self.table(d).numpy(), expected, rtol=0, atol=2e-15)

    def test_strict_bounds(self):
        """No extrapolation or replacement outside the original source range."""
        for d in [-1e-6, 598.001, float('nan')]:
            with self.assertRaises(ValueError):
                self.table(d)

    def test_integral_against_original_trapezoids(self):
        """A full-range integral must equal trapezoids over the original nodes."""
        expected = np.trapz(self.table.values.numpy(), self.table.depth_mm.numpy())
        self.assertAlmostEqual(float(self.table.integral(598.)), expected, places=10)

    def test_provenance_explicit(self):
        """Assumptions and missing measurement metadata must remain visible."""
        self.assertEqual(self.metadata['source'], 'lab_6x')
        self.assertIn('no peak normalization', self.metadata['normalization'])
        self.assertIn('meaning of the first zero', self.metadata['unresolved'])
        self.assertEqual(len(self.metadata['source_sha256']), 2)

    def test_truncated_input_rejected(self):
        """A truncated lab payload must fail instead of silently dropping nodes."""
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            shutil.copyfile(DEFAULT_DATA / f'{STEM}.header', folder / f'{STEM}.header')
            raw = (DEFAULT_DATA / f'{STEM}.img').read_bytes()
            (folder / f'{STEM}.img').write_bytes(raw[:-4])
            with self.assertRaises(ValueError):
                load_lab_tmr(folder)


class LabTransportChecks(unittest.TestCase):
    """Validate that the original lab response drives both numerical routes."""
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.table, _ = load_lab_tmr()
        cls.beam, cls.phantom = small_beam(), small_phantom()
        cls.grid = UniformGrid.cell_centered([-80,-80,780], [80,80,920], (70,8,8))
        cls.model = ForwardModel(cls.beam, cls.phantom, cls.table, cls.grid, .5)

    def test_full_forward_uses_lab_coefficients(self):
        """Build q independently with NumPy lookup, then apply the existing R."""
        model = self.model
        depth_response = np.interp(model.depth.numpy(), self.table.depth_mm.numpy(),
                                   self.table.values.numpy())
        independent_q = model.a * torch.tensor(depth_response, dtype=DTYPE) * model.inside
        f = torch.exp(-(model.u**2+model.v**2)/450)
        expected = model.resample(independent_q * f[None])
        self.assertLess(float((model.forward(f)-expected).abs().max()), 2e-14)

    def test_continuous_integral_uses_lab_table(self):
        """Central water ray: compare the sampled adjoint to original trapezoids."""
        zero = torch.zeros((1,1), dtype=DTYPE)
        result = sampled_continuous_adjoint(self.beam, self.phantom, self.table,
                                            zero, zero, torch.ones_like(self.phantom.rho_rel),
                                            radial_step_mm=.1, density_step_mm=.25)
        selected = self.table.depth_mm.numpy() <= 100
        expected = np.trapz(self.table.values.numpy()[selected],
                            self.table.depth_mm.numpy()[selected])
        self.assertLess(abs(float(result)-expected), 2e-10)





class LayeredChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.phantom = make_layered_phantom(spacing_mm=2.)
        cls.beam = Beam()

    def test_layout_and_length(self):
        self.assertEqual(''.join(layer.code for layer in LAYERS), 'AMBMLMBABMA')
        self.assertEqual(layer_rows()[-1]['exit_depth_mm'], 256.)
        self.assertEqual(self.phantom.rho_rel.shape, (128,128,128))
        self.assertEqual(float(self.phantom.rho_rel[50,20,30]), .3)

    def test_integral_against_independent_trapezoids(self):
        p = self.phantom
        z = np.r_[-128., -128+(np.arange(128)+.5)*2, 128.]
        rho = p.rho_rel[:,0,0].numpy()
        rho = np.r_[rho[0],rho,rho[-1]]
        for endpoint in [-127.8,-113.,-64.7,0.123,32.,127.9,128.]:
            nodes = np.r_[z[z<endpoint],endpoint]
            expected = np.trapz(np.interp(nodes,z,rho),nodes)
            self.assertAlmostEqual(float(axial_integral(p,endpoint)),expected,places=10)

    def test_off_axis_quadrature(self):
        u = torch.tensor([[0.,30.,-45.]], dtype=DTYPE)
        v = torch.tensor([[0.,40.,15.]], dtype=DTYPE)
        r = torch.linspace(730.137,970.137,41,dtype=DTYPE)[:,None,None].expand(-1,1,3)
        estimate = accumulate_depth(self.beam,self.phantom,u,v,r,700.,.05)
        points = self.beam.forward(u[None],v[None],r)
        exact = layered_depth_reference(self.beam,self.phantom,points)
        self.assertLess(float((estimate-exact).abs().max()),.003)

    def test_side_entry_and_constant_density(self):
        layers = (Layer('W','water',256.,1.),)
        p = make_layered_phantom(4., layers)
        point = torch.tensor([[-127.,0.,120.]],dtype=DTYPE)
        uv = self.beam.inverse(point)
        from transport import ray_intervals
        _,entry,_,_ = ray_intervals(self.beam,uv[:,0],uv[:,1],p)
        expected = uv[:,2]-entry
        self.assertTrue(torch.allclose(layered_depth_reference(self.beam,p,point),expected,atol=1e-10))

    def test_material_interpolation_at_interface(self):
        p = self.phantom
        # The first physical boundary is at depth 15 mm (z=-113 mm).
        z = torch.tensor([-114.,-113.,-112.],dtype=DTYPE)
        pts = torch.stack([torch.zeros_like(z),torch.zeros_like(z),z],-1)
        values = density_at(p,pts)
        self.assertTrue(torch.all(values[1:]>=values[:-1]))

    def test_circular_field_geometry(self):
        u=torch.tensor([0.,9.,11.,49.,51.],dtype=DTYPE);v=torch.zeros_like(u)
        self.assertEqual(circular_fluence(u,v,20.).tolist(),[1.,1.,0.,0.,0.])
        self.assertEqual(circular_fluence(u,v,100.).tolist(),[1.,1.,1.,1.,0.])



if __name__ == "__main__":
    unittest.main()
