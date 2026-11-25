"""Entry point for reproducible geometry experiments and figures.
Dependencies: torch, numpy, matplotlib. No measured TMR or dose engine is used.

Workflow: run geometry checks -> generate fixtures -> measure numerical errors
-> save arrays/tables/environment -> render figures.
All geometric lengths are mm, volumes mm^3, and relative densities dimensionless.
"""
from pathlib import Path
import csv
import json
import math
import platform
import sys
import unittest
import numpy as np
import torch
import matplotlib
# Use a noninteractive backend so figures can be generated without a GUI.
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from geometry import Beam, DTYPE, tensor, make_phantom, radiological_depth, finite_difference_jacobian
from test_geometry import GeometryChecks

# Resolve paths from this file, so moving the project does not break outputs.
ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'


def plot_divergence_figure(output_path=None, dpi=600):
    """Render the literature-aligned field-divergence geometry figure only."""
    from matplotlib.patches import Rectangle

    literature_sad = 850.0
    half_field_mm = 100.0
    phantom_half_side_mm = 128.0
    beam = Beam(sad_mm=literature_sad)
    navy, teal, orange = '#172d45', '#087f83', '#c86b2a'
    fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
    ax.add_patch(Rectangle((-phantom_half_side_mm, -phantom_half_side_mm),
        2*phantom_half_side_mm, 2*phantom_half_side_mm,
        facecolor='#e7edf1', edgecolor=navy, alpha=.8, label='256 mm phantom'))
    ax.axvline(0, color=teal, ls='--', lw=1.3, label='Reference plane z=0')
    ax.plot([-literature_sad, 150], [0, 0], color=navy, ls=':', lw=1,
        label='Central axis')
    for u, color, label in [(-half_field_mm, orange, 'Field edge rays'),
                            (half_field_mm, orange, None)]:
        direction, r0 = beam.ray(u, 0.0)
        rr = np.linspace(0, 1.16*float(r0), 250)
        points = beam.source.numpy() + rr[:, None]*direction.numpy()
        ax.plot(points[:, 2], points[:, 0], color=color, lw=1.8, label=label)
    for z in [-phantom_half_side_mm, phantom_half_side_mm]:
        edges = []
        for u in [-half_field_mm, half_field_mm]:
            direction, _ = beam.ray(u, 0.0)
            distance = (z - float(beam.source[2])) / float(direction[2])
            point = beam.forward(u, 0.0, distance)
            edges.append(float(point[0]))
        width = edges[1] - edges[0]
        ax.plot([z, z], edges, color=teal, lw=2.2)
        ax.annotate(f'{width:.1f} mm', (z, 0), xytext=(5, 0),
            textcoords='offset points', va='center', color=teal, fontsize=9)
    ax.set(xlim=(-900, 165), ylim=(-155, 155),
        xlabel='Superior–inferior coordinate z (SI, mm)',
        ylabel='Left–right coordinate x (LR, mm)',
        title='Finite-SAD divergence in the LR–SI plane; SAD 850 mm, field edges at x=±100 mm')
    ax.text(.02, .02,
        'Anatomical axes: +x = patient left; +y = posterior (out of plane); +z = superior.',
        transform=ax.transAxes, fontsize=8, color=navy,
        bbox=dict(facecolor='white', edgecolor='none', alpha=.88))
    ax.legend(loc='upper left', fontsize=9)
    ax.grid(alpha=.2)
    fig.savefig(output_path or OUT/'divergence_literature_geometry.png', dpi=dpi)
    plt.close(fig)


def main():
    """Run the test_geometry tests and write all verification results to disk."""
    # 1. Stop on failed checks before producing a new experiment summary.
    OUT.mkdir(exist_ok=True)
    with (OUT / 'test_log.txt').open('w') as log:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(GeometryChecks)
        check = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    if not check.wasSuccessful():
        raise RuntimeError('Geometry checks failed. Read results/test_log.txt.')

    # 2. Quantify map consistency and the analytic volume Jacobian.
    # These are geometry checks; they do not compare full dose gradients.
    # Numerical depth fixtures stay small and match their analytic 1000-mm-SAD references.
    beam = Beam(sad_mm=1000.0)
    gen = torch.Generator().manual_seed(20261023)
    q = torch.rand((1000, 3), generator=gen, dtype=DTYPE) * tensor([160, 160, 250]) + tensor([-80, -80, 875])
    # q columns are [u,v,r]; the chosen ranges avoid the source singularity.
    roundtrip_error = max(float((Beam(sad_mm=1000.0, rotation_deg=a).inverse(
        Beam(sad_mm=1000.0, rotation_deg=a).forward(*q.T)) - q).abs().max())
        for a in [0, 25, 80])
    jac_errors = []
    for angle in [0, 25]:
        b = Beam(sad_mm=1000.0, rotation_deg=angle)
        for point in [[0, 0, 1000], [30, 40, 980], [-60, 20, 1050]]:
            exact = float(b.jacobian(*point))
            measured = float(torch.linalg.det(finite_difference_jacobian(b, point)))
            jac_errors.append(abs(measured / exact - 1))

    # 3. Save two known density fields, including coordinate metadata.(Based on the former definition of make_phantom)
    # The slab changes density only; both phantoms share geometry and masks.
    water = make_phantom(side_mm=100.0, spacing_mm=2.5)
    slab = make_phantom(True, side_mm=100.0, spacing_mm=2.5)
    centers = (-50 + (np.arange(40) + .5) * 2.5)
    for name, phantom in [('water', water), ('slab', slab)]:
        np.savez_compressed(OUT / f'phantom_{name}.npz', rho_rel_zyx=phantom.rho_rel.numpy(),
            target_mask_zyx=phantom.target.numpy(), avoidance_mask_zyx=phantom.avoidance.numpy(),
            x_centers_mm=centers, y_centers_mm=centers, z_centers_mm=centers,
            spacing_mm=np.array(2.5), lower_xyz_mm=np.array([-50.] * 3))

    # 4. Generate an illustrative 2D Gaussian input（32*32）, independent of dose.
    # This is for the verification of midpoint fluence-area quadrature approxiate the result of the exact Gaussian integral.
    delta = 80 / 32#grid length
    fluence_axis = -40 + (np.arange(32) + .5) * delta
    v, u = np.meshgrid(fluence_axis, fluence_axis, indexing='ij')
    # Stored f is [v,u]; it is a relative amplitude, not calibrated Gy.
    f = np.exp(-((u - 10)**2 + (v + 5)**2) / (2 * 15**2))
    area_integral = float(f.sum() * delta**2)
    def gaussian_integral(mu):
        """Exact integral of one Gaussian factor on [-40,40] via erf."""
        return 15 * math.sqrt(math.pi / 2) * (math.erf((40-mu)/(15*math.sqrt(2))) - math.erf((-40-mu)/(15*math.sqrt(2))))
    exact_fluence_integral = gaussian_integral(10) * gaussian_integral(-5)
    np.savez_compressed(OUT / 'fluence.npz', f_vu=f, u_centers_mm=fluence_axis, v_centers_mm=fluence_axis,
        area_weight_mm2=np.array(delta**2), reference_plane_point_xyz_mm=np.zeros(3))

    # 5. Water gives an analytic depth reference: entry is at z=-50, endpoint
    # at z=0, and path length is 50/cos(theta) = 0.05*r0 for s=1000 mm.
    water_cases = []
    max_water_error = 0.
    for u0, v0 in [(0, 0), (30, 40), (-25, 15)]:
        r0 = math.sqrt(beam.sad_mm**2 + u0*u0 + v0*v0)
        exact = .05 * r0
        measured = radiological_depth(beam, u0, v0, r0, water, 2.0)# max_step_mm=2.0
        max_water_error = max(max_water_error, abs(measured-exact))
        water_cases.append(dict(u_mm=u0, v_mm=v0, source_distance_mm=r0,
            axial_depth_since_entry_mm=50., ray_path_since_entry_mm=exact,
            computed_water_equivalent_depth_mm=measured))

    # 6. Refine radial midpoint integration on four fixed full-phantom rays.
    # The known slab interfaces coincide with voxel edges. This isolates radial
    # quadrature error from density representation and density interpolation error.
    slab_rows = []
    for h in [16., 8., 4., 2., 1., .5, .25, .1, .05, .01]:
        errors = []
        for u0, v0 in [(0, 0), (30, 40), (-25, 15), (38, -22)]:
            direction, r0 = beam.ray(u0, v0)
            n_z = float(direction[2])
            exact = 120.0 / n_z  # Full ray: 80 mm water + 20 mm rho=2 in z.
            r_exit = 1.05 * float(r0)
            actual = radiological_depth(beam, u0, v0, r_exit, slab, h)
            errors.append(abs(actual-exact))
        slab_rows.append(dict(max_step_mm=h, max_depth_error_mm=max(errors)))

    # 7. Refine a BEV volume integral using the analytic Jacobian.
    # Volume of a rectangular angular wedge and spherical radial shell.
    # This region is distinct from the Cartesian patient cube.
    U, V, s, lo, hi = 40., 30., 1000., 950., 1050.
    omega = 4 * math.atan(U*V / (s*math.sqrt(s*s+U*U+V*V)))
    # Solid angle times integral r^2 dr supplies an independent exact volume.
    volume_exact = omega * (hi**3-lo**3) / 3
    volume_rows = []
    for n in [4, 8, 16, 32, 64]:
        uu = -U + (np.arange(n) + .5) * (2*U/n)
        vv = -V + (np.arange(n) + .5) * (2*V/n)
        rr = lo + (np.arange(n) + .5) * ((hi-lo)/n)
        # J = [s/(s^2+u^2+v^2)^(3/2)] * r^2 is separable, so midpoint
        # sums can be evaluated as an area sum times a radial sum.
        uv_integral = (s / (s*s+uu[None,:]**2+vv[:,None]**2)**1.5).sum()*(2*U/n)*(2*V/n)
        radial_integral = (rr**2).sum()*(hi-lo)/n
        numerical = uv_integral * radial_integral
        volume_rows.append(dict(samples_per_axis=n, numerical_volume_mm3=numerical,
            relative_error=abs(numerical/volume_exact-1)))
    # Coarse acceptance bounds for this fixture, not universal error claims.
    # Slab errors need not decrease at every step because interfaces jump.
    assert volume_rows[-1]['relative_error'] < 5e-6
    assert abs(area_integral/exact_fluence_integral-1) < 3e-3
    assert slab_rows[-1]['max_depth_error_mm'] < 0.025

    # 8. Quantify field expansion for the literature-aligned geometry example.
    # The paper reports SAD=850 mm for its commissioning setup and a 256 mm
    # homogeneous-water grid with 1 mm voxels. Depth checks above retain the
    # explicitly requested lightweight fixture for fast reproducibility.
    literature_sad = 850.0
    literature_half_field_mm = 100.0
    phantom_half_side_mm = 128.0
    divergence_beam = Beam(sad_mm=literature_sad)
    divergence_positions = {}
    for z in [-phantom_half_side_mm, 0.0, phantom_half_side_mm]:
        x_edges = []
        for u in [-literature_half_field_mm, literature_half_field_mm]:
            direction, _ = divergence_beam.ray(u, 0.0)
            distance = (z - float(divergence_beam.source[2])) / float(direction[2])
            point = divergence_beam.forward(u, 0.0, distance)
            x_edges.append(float(point[0]))
        divergence_positions[str(int(z))] = x_edges
    width_entry = divergence_positions['-128'][1] - divergence_positions['-128'][0]
    width_reference = divergence_positions['0'][1] - divergence_positions['0'][0]
    width_exit = divergence_positions['128'][1] - divergence_positions['128'][0]
    assert width_entry < width_reference < width_exit

    # 9. Record raw measurements and conventions, including software versions.
    results = dict(
        status='passed', unit_tests_run=check.testsRun,
        scope='BEV geometry, a synthetic density grid, and path-length checks only. No TMR dose or fluence optimization.',
        conventions=dict(length_unit='mm', dtype='float64', device='CPU', tensor_order='[z,y,x]',
            fluence_order='[v,u]', density_sampling='piecewise constant cells',
            exterior_density=0, upstream_water_equivalent_depth_mm=0,
            body_box_xyz_mm=[[-50,-50,-50],[50,50,50]], sad_mm=1000,
            default_geometry=dict(sad_mm=850, phantom_side_mm=256,
                voxel_spacing_mm=1, phantom_shape_zyx=[256,256,256]),
            numerical_fixture=dict(sad_mm=1000, phantom_side_mm=100,
                voxel_spacing_mm=2.5, phantom_shape_zyx=[40,40,40])),
        coordinate_roundtrip_max_abs_error_mm=roundtrip_error,
        finite_difference_jacobian_max_relative_error=max(jac_errors),
        finite_difference_step_mm=1e-3, uniform_water_max_depth_error_mm=max_water_error,
        literature_aligned_divergence_check=dict(
            source_to_axis_distance_mm=literature_sad,
            reference_plane_z_mm=0,
            homogeneous_phantom_side_mm=256,
            phantom_voxel_spacing_mm=1,
            phantom_shape_zyx=[256, 256, 256],
            field_edge_coordinates_at_reference_plane_x_mm=[
                -literature_half_field_mm, literature_half_field_mm],
            field_width_at_z_mm={
                'entry_z_-128': width_entry,
                'reference_z_0': width_reference,
                'exit_z_128': width_exit},
            edge_positions_x_mm_by_z=divergence_positions),
        water_cases=water_cases, slab_quadrature=slab_rows, volume_refinement=volume_rows,
        analytic_wedge_volume_mm3=volume_exact,
        fluence_integral_midpoint_relative_units_mm2=area_integral,
        fluence_integral_analytic_relative_units_mm2=exact_fluence_integral,
        environment=dict(python=sys.version.split()[0], executable=sys.executable, torch=torch.__version__,
                         numpy=np.__version__, matplotlib=matplotlib.__version__, platform=platform.platform()),
    )
    (OUT / 'results.json').write_text(json.dumps(results, indent=2)+'\n')
    for name, rows in [('slab_quadrature',slab_rows),('volume_refinement',volume_rows),('water_cases',water_cases)]:
        with (OUT / f'{name}.csv').open('w', newline='') as stream:
            writer=csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

    # 10. Render geometry_overview.png: source/rays, patient zoom, slab slice.
    # In the ray views, horizontal is patient z and vertical is patient x.
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
    navy, teal, orange = '#172d45','#087f83','#c86b2a'
    fig, axes=plt.subplots(1,3,figsize=(15,4.8),layout='constrained')
    for ax in axes[:2]:
        ax.add_patch(Rectangle((-50,-50),100,100,facecolor='#e7edf1',edgecolor=navy,alpha=.8))
        ax.axvline(0,color=teal,ls='--',lw=1.4,label='Reference plane z=0')
        for uf in [-40,0,40]:
            direction,r0=beam.ray(uf,0)
            rr=np.linspace(0,1.065*float(r0),200)
            points=beam.source.numpy()+rr[:,None]*direction.numpy()
            ax.plot(points[:,2],points[:,0],color=orange if uf else navy,lw=1.4)
        ax.set(xlabel='Superior–inferior coordinate z (SI, mm)',
               ylabel='Left–right coordinate x (LR, mm)')
    axes[0].scatter([-1000],[0],marker='*',s=100,color=navy,zorder=4)
    axes[0].annotate('Source S',( -1000,0),(-990,30),color=navy)
    axes[0].set(xlim=(-1050,100),ylim=(-70,70),title='Small fixture: SAD 1000 mm')
    axes[1].set(xlim=(-65,65),ylim=(-65,65),title='100-mm fixture and reference plane',aspect='equal')
    axes[1].legend(loc='upper left',fontsize=9)
    # Array index y=20 corresponds to the cell center y=1.25 mm.
    zgrid,xgrid=np.meshgrid(centers,centers,indexing='ij')
    axes[2].imshow(slab.rho_rel[:,20,:].numpy(),extent=[-50,50,50,-50],cmap='Blues',vmin=0,vmax=2,aspect='equal')
    axes[2].contour(xgrid,zgrid,water.target[:,20,:].numpy(),levels=[.5],colors=[teal],linewidths=2)
    axes[2].contour(xgrid,zgrid,water.avoidance[:,20,:].numpy(),levels=[.5],colors=[orange],linewidths=2)
    axes[2].text(-45,39,'Target mask',color=teal)
    axes[2].text(13,28,'Avoidance mask',color=orange,fontsize=9)
    axes[2].set(title='Synthetic slab phantom, y=1.25 mm',
                xlabel='x / LR (mm; + = left)', ylabel='z / SI (mm; + = superior)')
    axes[2].text(0.03, 0.03, '+y = posterior (AP; slice direction)',
                 transform=axes[2].transAxes, fontsize=8, color=navy,
                 bbox=dict(facecolor='white', edgecolor='none', alpha=.85))
    fig.savefig(OUT/'geometry_overview.png');plt.close(fig)

    # Render a separate, literature-aligned ray plot to show field expansion
    # through the 256 mm cube without allocating a 256^3 density volume.
    plot_divergence_figure()

    # Render depth_comparison.png using exact central-axis examples.
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    rr=np.linspace(950,1050,501)
    water_depth=rr-950
    # The density-2 slab adds one extra water-equivalent mm per physical mm
    # traversed inside r=[990,1010]; no extra contribution is added elsewhere.
    slab_depth=water_depth+np.clip(rr-990,0,20)
    axes[0].plot(rr,water_depth,color=teal,lw=2,label='Water-equivalent depth')
    axes[0].set(title='Central ray in uniform water',xlabel='Source distance r (mm)',ylabel='Depth from patient entry (mm)')
    axes[0].annotate('Patient entry: r=950 mm, depth=0',(950,0),(958,12),fontsize=9)
    axes[1].plot(rr,water_depth,color=navy,label='Geometric path length',lw=2)
    axes[1].plot(rr,slab_depth,color=orange,label='Water-equivalent depth',lw=2)
    axes[1].axvspan(990,1010,color=orange,alpha=.12,label='Synthetic density=2 slab')
    axes[1].set(title='Same geometry, different relative density',xlabel='Source distance r (mm)',ylabel='Depth from patient entry (mm)')
    axes[1].legend(fontsize=9)
    # Retired simple-slab figure: export disabled.
    # fig.savefig(OUT/'depth_comparison.png')
    plt.close(fig)

    # 11. Render quadrature_refinement.png from the measured error tables.
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    axes[0].loglog([r['samples_per_axis'] for r in volume_rows],[r['relative_error'] for r in volume_rows],'o-',color=teal)
    axes[0].set(title='Jacobian volume quadrature',xlabel='Midpoint samples per coordinate',ylabel='Relative volume error')
    axes[1].plot([r['max_step_mm'] for r in slab_rows],[r['max_depth_error_mm'] for r in slab_rows],'o-',color=orange)
    axes[1].set_xscale('log');axes[1].set_yscale('log');axes[1].invert_xaxis()
    axes[1].set(title='Slab integration: four fixed rays',xlabel='Maximum radial step (mm)',ylabel='Maximum absolute depth error (mm)')
    for ax in axes:ax.grid(alpha=.2)
    # Retired simple-slab figure: export disabled.
    # fig.savefig(OUT/'quadrature_refinement.png')
    plt.close(fig)
    print(json.dumps({k:results[k] for k in ['status','unit_tests_run','coordinate_roundtrip_max_abs_error_mm',
        'finite_difference_jacobian_max_relative_error','uniform_water_max_depth_error_mm']},indent=2))
    print('Results:',OUT)


if __name__=='__main__':
    main()
