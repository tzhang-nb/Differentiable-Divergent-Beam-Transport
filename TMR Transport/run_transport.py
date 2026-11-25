"""Reproduce transport calculations using the lab-provided 6X TMR table.

Run the main experiment: python run_transport.py
Circular-field experiment: python run_transport.py --experiment layered
Both experiments: python run_transport.py --experiment all
Compare cone/radial profiles at 64/128/256: python run_transport.py --experiment profiles
Verification only: python run_transport.py --test-only
Plot the lab table only: python run_transport.py --plot-only
All forward, same-model reference, and continuous-adjoint calculations use
original lab values. Outputs are saved under results/lab_6x/ and results/fcbb_layered/. Original header
and binary files are read only. Discrete backward verification has its own
entry point in ../Discrete Adjoint/run_adjoint.py; no fluence optimizer is included.
"""
from pathlib import Path
import argparse
import gc
import csv
import json
import math
import platform
import sys
import time
import unittest
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from transport import (
    load_lab_tmr, cone_fluence, radially_modulated_fluence,
    LAYERS, axial_integral, layered_depth_reference, circular_fluence,
    patient_grid, UniformGrid, DTYPE, Beam, make_phantom, ForwardModel,
    accumulate_depth, ray_intervals, water_depth_reference, density_at,
    sampled_continuous_adjoint, make_layered_phantom, layer_rows,
)
from geometry import DEFAULT_PHANTOM_SIDE_MM, DEFAULT_SAD_MM, DEFAULT_VOXEL_SPACING_MM

# Main experiments use the full layered phantom reference.
slab_depth_reference = layered_depth_reference

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'/'lab_6x'
DATA=ROOT/'data'
NAVY,TEAL,ORANGE='#18324B','#087F83','#B75B23'
SAD_MM=DEFAULT_SAD_MM
PHANTOM_SIDE_MM=DEFAULT_PHANTOM_SIDE_MM
VOXEL_SPACING_MM=DEFAULT_VOXEL_SPACING_MM
BEV_EDGE_MM=160.0
RADIAL_EDGES_MM=(700.0,1050.0)






def bev_grid(n=64,radial_step=1.):
    """Cover the 256-mm phantom with project-selected transverse/radial support."""
    radial_length=RADIAL_EDGES_MM[1]-RADIAL_EDGES_MM[0]
    count=round(radial_length/radial_step)
    if abs(count*radial_step-radial_length)>1e-10:
        raise ValueError('Radial step must partition the declared radial interval.')
    return UniformGrid.cell_centered(
        [-BEV_EDGE_MM,-BEV_EDGE_MM,RADIAL_EDGES_MM[0]],
        [BEV_EDGE_MM,BEV_EDGE_MM,RADIAL_EDGES_MM[1]],(count,n,n))


def metrics(actual,reference):
    """Absolute and volume-weighted-relative errors on the common uniform patient grid.

    The constant voxel-volume factor cancels in the relative L2 ratio. The
    reference is the same table-driven surrogate, not an independent physical dose.
    """
    difference=actual-reference
    return dict(max_abs_error=float(difference.abs().max()),
                relative_l2_error=float(torch.linalg.vector_norm(difference)/torch.linalg.vector_norm(reference)))


def save_rows(name,rows):
    """Write raw observations with units encoded in column names."""
    with (OUT/name).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def save_figure(fig,name):
    """Export English scientific figures as PNG images."""
    fig.savefig(OUT/(name+'.png'),dpi=180)
    # fig.savefig(OUT/(name+'.svg'))  # SVG export disabled by request.
    plt.close(fig)


def plot_lab_tmr(table):
    """Show every original sample and a zoom around the sampled maximum."""
    root = ROOT
    output = root / 'results'
    output.mkdir(exist_ok=True)
    depth, values = table.depth_mm.numpy(), table.values.numpy()
    peak = int(np.argmax(values))
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 11,
        'axes.spines.top': False, 'axes.spines.right': False,
        'svg.fonttype': 'none',
    })
    navy, teal, orange = '#163553', '#007E87', '#C56823'
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.6),
                             gridspec_kw={'width_ratios': [1.35, 1]})
    fig.subplots_adjust(left=.085, right=.97, bottom=.23, top=.76, wspace=.23)
    fig.text(.085, .935, 'Lab-provided 6X depth-response table', fontsize=23,
             weight='bold', color=navy)
    fig.text(.085, .875,
             'Source: TPRTable10x10_bg0  |  300 stored values  |  Original scale preserved',
             fontsize=12, color='#536577')
    for ax in axes:
        # Straight segments connect adjacent data points for readability.
        # No smoothing, fitting, peak normalization, or zero replacement.
        ax.plot(depth, values, color=navy, linewidth=2,
                marker='o', markersize=2.8, markerfacecolor='white',
                markeredgewidth=.7, label='Stored samples; straight connections')
        ax.axhline(1, color='#A8B5C1', linestyle=':', linewidth=1)
        ax.scatter([depth[peak]], [values[peak]], s=42, color=teal, zorder=5)
        ax.set_ylim(-.025, 1.19)
        ax.set_xlabel('Depth (mm; interpreted from header x-axis)', labelpad=10)
        ax.grid(axis='y', alpha=.14)
        ax.set_yticks([0, .2, .4, .6, .8, 1])
    axes[0].set_xlim(0, 600)
    axes[0].set_xticks(np.arange(0, 601, 100))
    axes[0].set_ylabel('Tabulated response (original scale)', labelpad=10)
    axes[0].set_title('Full depth range', loc='left', fontsize=14,
                      weight='bold', pad=16)
    axes[0].annotate(
        f'Sampled maximum\n{values[peak]:.6f} at {depth[peak]:.0f} mm',
        xy=(depth[peak], values[peak]), xytext=(130, 1.055), color=teal,
        arrowprops={'arrowstyle': '-', 'color': teal}, va='center')
    axes[1].set_xlim(0, 60)
    axes[1].set_xticks(np.arange(0, 61, 10))
    axes[1].set_title('First 60 mm enlarged', loc='left', fontsize=14,
                      weight='bold', pad=16)
    axes[1].axvline(depth[peak], color=teal, linestyle='--', linewidth=1,
                    alpha=.7)
    axes[1].scatter([depth[0]], [values[0]], s=46, facecolors='white',
                    edgecolors=orange, linewidths=1.5, zorder=6)
    axes[1].annotate('First stored value = 0\nMeaning to be confirmed',
                     xy=(depth[0], values[0]), xytext=(13, .25), color=orange,
                     arrowprops={'arrowstyle': '-', 'color': orange})
    fig.text(.085, .115,
             'Coordinate convention: depth[i] = 10 × (x_start + i × x_pixdim) mm; '
             'source spacing = 0.2 cm = 2 mm.', fontsize=10, color='#536577')
    fig.text(.085, .065,
             '6X designation supplied by the user. Normalization/reference depth '
             'and the first zero are not established by the header.',
             fontsize=10, color='#536577')
    for extension in (
        'png',
        # 'svg',  # SVG export disabled by request.
    ):
        path = output / f'lab_6x_tmr_raw.{extension}'
        fig.savefig(path, dpi=180, facecolor='white')
        print(path)
    plt.close(fig)
    # CSV keeps decoded values at sufficient precision for exact float32 recovery.
    path = output / 'lab_6x_tmr_raw.csv'
    np.savetxt(path, np.column_stack([depth, values]), delimiter=',',
               header='depth_mm_assuming_x_start_plus_i_spacing,tabulated_response_original_scale',
               comments='', fmt=['%.10g', '%.17g'])
    print(path)


def plot_fluence_dose_comparison(fluence_name,fluence_function,model,dose,reference,phantom_name):
    """Render a paper-style fluence/depth/lateral comparison."""
    fig,axes=plt.subplots(1,3,figsize=(16,4.5),layout='constrained')
    bev_extent=[-BEV_EDGE_MM,BEV_EDGE_MM,-BEV_EDGE_MM,BEV_EDGE_MM]
    fluence=fluence_function(model.u,model.v)
    image=axes[0].imshow(fluence.numpy(),origin='lower',extent=bev_extent,cmap='magma')
    axes[0].add_patch(Rectangle((-100,-100),200,200,fill=False,
        edgecolor='white',linewidth=1.1))
    axes[0].set(title=f'{fluence_name.replace("_"," ").title()} fluence',
        xlabel='BEV coordinate u (mm)',ylabel='BEV coordinate v (mm)')
    fig.colorbar(image,ax=axes[0],label='Relative fluence amplitude')

    mid_y=len(model.patient_grid.y)//2
    mid_x=len(model.patient_grid.x)//2
    x_mm=model.patient_grid.x.numpy()
    depth_mm=(model.patient_grid.z-model.patient_grid.lower_xyz[2]).numpy()
    axes[1].plot(depth_mm,dose[:,mid_y,mid_x].numpy(),color=NAVY,
        label='BEV-discretized Resampling')
    axes[1].plot(depth_mm,reference[:,mid_y,mid_x].numpy(),color=ORANGE,
        linestyle='--',label='Continuous forward model')
    axes[1].set(title='Central-axis depth-dose',xlabel='Depth from phantom entrance (mm)',
        ylabel='Relative dose surrogate')
    axes[1].legend(fontsize=8)

    lateral_depth_mm=100.0
    lateral_index=int(np.argmin(np.abs(depth_mm-lateral_depth_mm)))
    actual_depth=float(depth_mm[lateral_index])
    axes[2].plot(x_mm,dose[lateral_index,mid_y,:].numpy(),color=NAVY,
        label='BEV-discretized Resampling')
    axes[2].plot(x_mm,reference[lateral_index,mid_y,:].numpy(),color=ORANGE,
        linestyle='--',label='Continuous forward model')
    axes[2].set(title=f'Lateral profile at depth {actual_depth:.1f} mm',
        xlabel='Lateral patient coordinate x (mm)',ylabel='Relative dose surrogate')
    axes[2].legend(fontsize=8)
    fig.suptitle(f'{phantom_name.title()} phantom: {fluence_name.replace("_"," ").title()} input')
    save_figure(fig,f'fluence_dose_{fluence_name}_{phantom_name}')



def write_report(result):
    """Write a lab-table report with actual results and explicit assumptions."""
    folder='results/lab_6x'
    meta=result['depth_response_metadata']
    lines=['# Transport report: Lab-provided 6X TMR table', '',
        'All reported calculations use the lab-provided 6X TMR table. Results directory: `results/lab_6x/`.', '',
        '## Input and interpretation', '',
        'The laboratory supplied the 6X TMR table as a binary file with 300 float32 values. The header x coordinates are interpreted as depth, with d_i = 10*(x_start + i*x_pixdim) mm: 0–598 mm at 2-mm spacing. Little-endian float32 is the recorded decoding convention.', '',
        f"All original values are retained, including c(0)={meta['first_value']:g} and the sampled maximum {meta['sampled_maximum_response']:.9f} at {meta['sampled_maximum_depth_mm']:g} mm. No peak normalization, smoothing, fitting, or replacement of the initial zero is performed. The piecewise-linear interpolant is the actual model input. Out-of-range depths raise an error.", '',
        'The source filename says TPRTable10x10_bg0; the 6X TMR identification comes from the user. Normalization, the first zero, the exact coordinate/export convention, field size, and measurement conditions still require lab confirmation. Current calculations are numerical results under these declared assumptions; they do not establish absolute-dose or clinical accuracy.', '']
    lines += [
        f"See [input metadata]({folder}/input_metadata.json) and [the decoded calculation table]({folder}/depth_response.csv). Input SHA-256 hashes are included for the lab file pair.", '',
        '## Forward model and configuration', '',
        'The FCBB-inspired test fluence maps are sampled on the BEV grid, transported through density sampling -> cumulative water-equivalent depth -> selected lab-table lookup -> q=a*c(depth) -> patient-grid resampling R. Each output is compared with the direct patient-grid formula D(P)=a(P)c(rhat(P))f(u(P),v(P)); this is an independent evaluation path for the same surrogate, not an external dose standard.', '',
        'The cone-shaped map is a project-defined smooth radial approximation inspired by figure 6 because the paper does not publish its exact map formula. The figure-7 map uses the paper formula A=cos^2(pi R/20), R in mm, inside a 20×20 cm² square field. Both maps have unit peak and are zero outside that square aperture.', '',
        'The calculations use SAD=850 mm and 256×256×256 homogeneous-water/slab grids at 1-mm spacing. The project-selected BEV grid has 64×64 transverse centers over u,v edges ±160 mm (5-mm spacing) and radial edges 700–1050 mm (1-mm spacing). The literature specifies the source distance and homogeneous-water grid, not these BEV sampling choices; their adequacy is checked by the recorded resolution-refinement study. Density midpoint steps are at most 0.5 mm. Computation is CPU float64 with align_corners=False. Dose inputs are the two fluence maps above; outputs remain on a relative scale.', '',
        'Main slab: A–M–B–M–L–M–B–A–B–M–A, replacing the former single density-2 slab. All layers fill the full transverse phantom section. See layers.csv for project-selected thicknesses and water-relative density coefficients; these values are not reported FCBB material parameters. The direct reference integrates the matching reconstructed profile.', '',
        '## Recorded verification', '',
        f"Automated checks: **{result['tests_run']} passed**. Transport checks use SAD=850 mm with lightweight phantoms where an analytic oracle is needed; a dedicated test verifies the full 256³ default grid and BEV/radial corner coverage. The separate geometry-only regression fixture also retains its explicit 1000-mm SAD. See [test log]({folder}/test_log.txt).", '',
        '| Quantity | Recorded value | Interpretation |',
        '|---|---:|---|',
        f"| Water depth maximum absolute error | {result['water_depth_max_abs_error_mm']:.6g} mm | Independent clipped geometric path |",
        f"| Selected table node maximum error | {result['tmr_node_max_abs_error']:.6g} | Original knots reproduced |",
        f"| Slab quadrature error at finest irregular probes | {result['slab_refinement'][-1]['quadrature_max_abs_error_mm']:.6g} mm | Analytic integral of reconstructed density |",
        f"| Reconstructed vs sharp slab depth difference | {result['slab_profile_max_reconstruction_vs_sharp_difference_mm']:.6g} mm | Representation difference, not quadrature error |"]
    lines += ['',
        'Uniform-water zeros are the actual float64 outcomes for these constant-density samples. The aligned slab profile can agree near roundoff; irregular probes provide the more general quadrature check.', '',
        '## Patient-grid forward approximation', '',
        'The reference evaluates the same selected table interpolant directly at common patient centers, using analytic fluence and an independently known water-equivalent depth. It bypasses BEV resampling. Errors below measure numerical approximation of this surrogate, not accuracy against measured dose.', '',
        '| Fluence map / phantom | Maximum absolute difference | Relative volume-weighted L2 difference |',
        '|---|---:|---:|']
    for name,error in result['forward'].items():
        lines.append(f"| {name} | {error['max_abs_error']:.6g} | {100*error['relative_l2_error']:.4f}% |")
    lines += ['',
        'Paper-style comparison panels show the fluence map, central-axis depth-dose, and lateral profile at 100 mm depth. Solid curves denote transport plus BEV resampling; dashed curves denote the direct same-surrogate reference. See `fluence_dose_cone_water.png`, `fluence_dose_cone_slab.png`, `fluence_dose_radially_modulated_water.png`, and `fluence_dose_radially_modulated_slab.png` in the results directory.', '']
    lines += ['', '## One-resolution-at-a-time checks', '',
        '| Fluence map | Varied sampling | BEV centers per axis | Radial step (mm) | Relative L2 difference |',
        '|---|---|---:|---:|---:|']
    for row in result['forward_refinement']:
        lines.append(f"| {row['fluence_map']} | {row['varied_axis']} | {row['bev_samples_per_axis']} | {row['radial_step_mm']:g} | {100*row['relative_l2_error']:.4f}% |")
    lines += ['',
        'These six settings are evaluated on the full 256³ patient grid. Body support and interpolation near boundaries contribute to errors; convergence need not be monotone for every source or alignment. The BEV resolution is a project-selected numerical setting, not a value specified by the cited paper.', '',
        '## Independently sampled continuous adjoint', '',
        'For y=1 in water, the independent ray integral is compared against the exact integral of the selected table interpolant. Maximum absolute error changes from '
        f"{result['continuous_adjoint_checks'][0]['max_abs_error']:.6g} at an 8-mm requested step to {result['continuous_adjoint_checks'][-1]['max_abs_error']:.6g} at 0.1 mm. This is not an exact discrete-transpose comparison.", '',
        '## Figures', '',
        f'- [Selected depth-response table]({folder}/depth_response.png).',
        f'- [Water depth checks]({folder}/water_depth_checks.png).',
        f'- [Slab reconstruction and quadrature checks]({folder}/slab_depth_checks.png).',
        f'- [Cone-fluence water comparison]({folder}/fluence_dose_cone_water.png).',
        f'- [Radially modulated water comparison]({folder}/fluence_dose_radially_modulated_water.png).',
        f'- [Cone-fluence slab comparison]({folder}/fluence_dose_cone_slab.png).',
        f'- [Radially modulated slab comparison]({folder}/fluence_dose_radially_modulated_slab.png).',
        f'- [Continuous-adjoint integral]({folder}/continuous_adjoint_check.png).', '',
        'PNG figures, raw arrays, CSV observations, input metadata, and results.json are saved together. Every response lookup uses the original lab table.', '',
        '## Discrete backward verification', '',
        f'The manual transpose B_h^T=T_h^T R_h^T and the uniform-grid weighted adjoint are implemented. '
        f'Run `python run_adjoint.py` in the sibling Discrete Adjoint folder for a tiny three-way comparison with autograd '
        f'and an explicit matrix, component/full/weighted dot identities, and objective finite differences. '
        'See the [separate backward report](<../Discrete Adjoint/results/REPORT.md>). '
        'This forward report retains the test count and numerical results of its own recorded run.', '',
        '## Remaining work', '',
        '- Confirm the lab export and normalization conventions; revise assumptions if required.',
        '- Compare the weighted discrete adjoint against the independently sampled continuous adjoint.',
        '- Demonstrate nonnegative fluence fitting after derivative verification.',
        '- No lateral convolution, clinical calibration, or independent physical-dose accuracy validation has been added.', '',
        '## Reproduce', '', '```bash',
        f"cd '{ROOT}'",
        'python run_transport.py', '```', '']
    report='\n'.join(lines)
    (ROOT/'Transport_Report.md').write_text(report)
    (OUT/'TRANSPORT_REPORT.md').write_text(report.replace(f'({folder}/','(').replace('(<../Discrete Adjoint/','(<../../../Discrete Adjoint/'))


def run_main_experiment(plot_only=False):
    """Run the main experiment, or only render the original laboratory table."""
    if plot_only:
        table,_=load_lab_tmr(DATA)
        with plt.rc_context():
            plot_lab_tmr(table)
        return
    start_total=time.perf_counter()
    torch.set_num_threads(4)
    OUT.mkdir(parents=True,exist_ok=True)
    # Run both new and retained geometry checks without touching week-1 logs.
    with (OUT/'test_log.txt').open('w') as log:
        suite=unittest.TestSuite([
            unittest.defaultTestLoader.loadTestsFromName('test_geometry'),
            unittest.defaultTestLoader.loadTestsFromName('test_transport')])
        outcome=unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
    if not outcome.wasSuccessful():
        raise RuntimeError(f'Read {OUT}/test_log.txt: verification failed.')

    table,metadata=load_lab_tmr(DATA)
    # Save the decoded calculation table without rewriting either raw source.
    table.save_csv(OUT/'depth_response.csv')
    (OUT/'input_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    beam=Beam()

    # Independent analytic uniform-water comparison at many endpoints, including
    # before entry and after exit, on central and off-axis rays.
    u=torch.tensor([[0.,30.,-25.]],dtype=DTYPE)
    v=torch.tensor([[0.,40.,15.]],dtype=DTYPE)
    rr=torch.linspace(RADIAL_EDGES_MM[0],RADIAL_EDGES_MM[1],351,dtype=DTYPE)[:,None,None].expand(-1,1,3)
    water=make_phantom(side_mm=PHANTOM_SIDE_MM,spacing_mm=VOXEL_SPACING_MM)
    depth=accumulate_depth(beam,water,u,v,rr,RADIAL_EDGES_MM[0],.5)
    _,entry,exit,hit=ray_intervals(beam,u,v,water)
    exact=(torch.minimum(rr,exit[None])-entry[None]).clamp_min(0)*hit[None]
    water_rows=[]
    for j in range(3):
        for k in range(len(rr)):
            water_rows.append(dict(u_mm=float(u[0,j]),v_mm=float(v[0,j]),r_mm=float(rr[k,0,j]),
                analytic_depth_mm=float(exact[k,0,j]),computed_depth_mm=float(depth[k,0,j]),
                absolute_error_mm=float(abs(depth[k,0,j]-exact[k,0,j]))))
    save_rows('water_depth_checks.csv',water_rows)

    # The ideal sharp slab and the trilinear reconstruction are different
    # density fields. Check quadrature against the latter and report both.
    # The main slab experiment now uses the FCBB-inspired multi-material stack.
    # The old single dense slab is retained only in small unit-test fixtures.
    slab=make_layered_phantom(spacing_mm=VOXEL_SPACING_MM)
    save_rows('layers.csv',layer_rows())
    center=torch.zeros((1,1),dtype=DTYPE)
    slab_entry=beam.sad_mm+float(slab.lower_xyz[2])
    slab_exit=beam.sad_mm+float(slab.upper_xyz[2])
    r_slab=torch.linspace(slab_entry,slab_exit,513,dtype=DTYPE)[:,None,None]
    slab_points=beam.forward(center[None],center[None],r_slab)
    slab_reference=slab_depth_reference(beam,slab,slab_points)
    sharp_reference=slab_depth_reference(beam,slab,slab_points,False)
    slab_fine=accumulate_depth(beam,slab,center,center,r_slab,RADIAL_EDGES_MM[0],.05)
    slab_rows=[]
    for step in [4.,2.,1.,.5,.25,.1,.05]:
        # A common irregular probe set prevents accidental perfect alignment
        # with every reconstructed density kink during the refinement check.
        probe=torch.linspace(slab_entry+.137,slab_exit-.137,73,dtype=DTYPE)[:,None,None]
        points=beam.forward(center[None],center[None],probe)
        estimate=accumulate_depth(beam,slab,center,center,probe,RADIAL_EDGES_MM[0],step)
        reconstructed=slab_depth_reference(beam,slab,points)
        sharp=slab_depth_reference(beam,slab,points,False)
        slab_rows.append(dict(max_step_mm=step,
            quadrature_max_abs_error_mm=float((estimate-reconstructed).abs().max()),
            total_vs_sharp_max_abs_error_mm=float((estimate-sharp).abs().max()),
            reconstruction_vs_sharp_max_abs_difference_mm=float((reconstructed-sharp).abs().max())))
    save_rows('slab_quadrature_checks.csv',slab_rows)
    save_rows('slab_depth_profiles.csv',[dict(r_mm=float(r_slab[k,0,0]),
        computed_depth_mm=float(slab_fine[k,0,0]),reconstructed_reference_mm=float(slab_reference[k,0,0]),
        sharp_reference_mm=float(sharp_reference[k,0,0])) for k in range(len(r_slab))])

    # Compare paper-inspired fluence maps against the direct patient-grid
    # reference D(P)=a(P)c(depth(P))f(u(P),v(P)).
    fluence_cases={
        'cone':cone_fluence,
        'radially_modulated':radially_modulated_fluence,
    }
    outputs={};models={};forward_records={};fluence_maps={}
    for phantom_name,phantom in [('water',water),('slab',slab)]:
        start=time.perf_counter()
        model=ForwardModel(beam,phantom,table,bev_grid(),.5)
        setup=time.perf_counter()-start
        depth_function=(lambda p,uv:water_depth_reference(beam,phantom,p)) if phantom_name=='water' else \
            (lambda p,uv:slab_depth_reference(beam,phantom,p))
        models[phantom_name]=model
        for fluence_name,fluence_function in fluence_cases.items():
            f=fluence_function(model.u,model.v)
            fluence_maps[fluence_name]=f
            begin=time.perf_counter()
            dose=model.forward(f)
            forward_time=time.perf_counter()-begin
            reference=model.direct_reference(fluence_function,depth_function)
            error=metrics(dose,reference)
            error.update(setup_seconds=setup,observed_single_forward_seconds=forward_time,
                         minimum_output=float(dose.min()),maximum_output=float(dose.max()))
            key=f'{fluence_name}_{phantom_name}'
            forward_records[key]=error
            outputs[(fluence_name,phantom_name)]=(dose,reference)
            np.savez_compressed(OUT/f'forward_{key}.npz',fluence_vu=f.numpy(),
                depth_rvu_mm=model.depth.numpy(),q_rvu=model.q.numpy(),
                dose_surrogate_zyx=dose.numpy(),direct_reference_zyx=reference.numpy(),
                u_centers_mm=model.bev_grid.x.numpy(),v_centers_mm=model.bev_grid.y.numpy(),
                r_centers_mm=model.bev_grid.z.numpy(),patient_x_centers_mm=model.patient_grid.x.numpy(),
                patient_y_centers_mm=model.patient_grid.y.numpy(),patient_z_centers_mm=model.patient_grid.z.numpy())
    np.savez_compressed(OUT/'fluence_maps.npz',
        u_centers_mm=models['water'].bev_grid.x.numpy(),
        v_centers_mm=models['water'].bev_grid.y.numpy(),
        cone_vu=fluence_maps['cone'].numpy(),
        radially_modulated_vu=fluence_maps['radially_modulated'].numpy())

    # Vary one sampling resolution at a time on the same 256^3 patient grid.
    refinement=[]
    for fluence_name,fluence_function in fluence_cases.items():
        direct_reference=outputs[(fluence_name,'water')][1]
        for axis,settings in [('BEV',[(16,1.),(32,1.),(64,1.)]),('radial',[(64,7.),(64,3.5),(64,1.)])]:
            for n,dr in settings:
                refined_model=ForwardModel(beam,water,table,bev_grid(n,dr),.5)
                result=refined_model.forward(fluence_function(refined_model.u,refined_model.v))
                error=metrics(result,direct_reference)
                refinement.append(dict(fluence_map=fluence_name,varied_axis=axis,
                    bev_samples_per_axis=n,radial_step_mm=dr,**error))
    save_rows('forward_refinement.csv',refinement)

    # Separately sampled continuous-adjoint checks. This does not compare
    # against the exact discrete transpose: use a separate controlled study.
    au=torch.tensor([[0.,30.]],dtype=DTYPE);av=torch.tensor([[0.,40.]],dtype=DTYPE)
    _,ae,ax,_=ray_intervals(beam,au,av,water)
    adjoint_exact=table.integral(ax-ae)
    adjoint_rows=[]
    for dr in [8.,4.,2.,1.,.5,.25,.1]:
        estimate=sampled_continuous_adjoint(beam,water,table,au,av,torch.ones_like(water.rho_rel),dr,.25)
        adjoint_rows.append(dict(requested_radial_step_mm=dr,
            max_abs_error=float((estimate-adjoint_exact).abs().max()),
            relative_l2_error=float(torch.linalg.vector_norm(estimate-adjoint_exact)/torch.linalg.vector_norm(adjoint_exact))))
    save_rows('continuous_adjoint_checks.csv',adjoint_rows)
    model=models['water']
    pp=model.patient_points
    y=torch.exp(-(pp[...,0]**2+pp[...,1]**2+(pp[...,2]-10)**2)/(2*20**2))
    adjoint_field=sampled_continuous_adjoint(beam,water,table,model.u,model.v,y,.5,.25)
    np.savez_compressed(OUT/'continuous_adjoint_sample.npz',patient_field_zyx=y.numpy(),
        adjoint_vu=adjoint_field.numpy(),u_centers_mm=model.bev_grid.x.numpy(),v_centers_mm=model.bev_grid.y.numpy())

    # Collect actual outcomes rather than prewriting expected conclusions.
    result=dict(status='passed',depth_response_source='lab_6x',
        lab_data_used=True,depth_response_metadata=metadata,
        scope='Table-driven forward transport and continuous-adjoint integral only; exact discrete-transpose comparison not yet performed.',
        tests_run=outcome.testsRun,tests_failed=len(outcome.failures)+len(outcome.errors),
        input_metadata='results/lab_6x/input_metadata.json',
        tmr_node_max_abs_error=float((table(table.depth_mm)-table.values).abs().max()),
        water_depth_max_abs_error_mm=float((depth-exact).abs().max()),
        slab_profile_max_abs_quadrature_error_mm=float((slab_fine-slab_reference).abs().max()),
        slab_profile_max_reconstruction_vs_sharp_difference_mm=float((slab_reference-sharp_reference).abs().max()),
        slab_refinement=slab_rows,forward=forward_records,forward_refinement=refinement,
        continuous_adjoint_checks=adjoint_rows,
        configuration=dict(sad_mm=SAD_MM,beam_rotation_deg=0.,
            slab_layers=layer_rows(),
            slab_provenance='FCBB Fig. 9 material order; synthetic project-selected thicknesses and density coefficients',
            patient_shape_zyx=[round(PHANTOM_SIDE_MM/VOXEL_SPACING_MM)]*3,
            patient_spacing_mm=VOXEL_SPACING_MM,phantom_side_mm=PHANTOM_SIDE_MM,
            bev_shape_rvu=list(models['water'].bev_grid.shape_zyx),
            bev_edges_uv_mm=[-BEV_EDGE_MM,BEV_EDGE_MM],radial_edges_mm=list(RADIAL_EDGES_MM),
            bev_transverse_spacing_mm=2*BEV_EDGE_MM/64,radial_spacing_mm=1.,
            density_max_quadrature_step_mm=.5,align_corners=False,
            density_interpolation='trilinear; border extension inside half-open body box, zero outside',
            resampling='trilinear zero extension plus finite BEV edge-box mask',
            transported_support='q=0 outside the physical phantom',
            fluence_maps=dict(
                cone='max(1-sqrt(u^2+v^2)/(100*sqrt(2)),0) inside |u|,|v|<=100 mm; project-defined Fig. 6-inspired cone',
                radially_modulated='cos(pi*sqrt(u^2+v^2)/20)^2 inside |u|,|v|<=100 mm; Fig. 7 profile'),
            dose_reference='a(P)*c(rhat(P))*f(u(P),v(P)); same surrogate evaluated directly at patient-grid points',
            dose_units='relative surrogate output; no output renormalization'),
        environment=dict(python=platform.python_version(),python_executable=sys.executable,
            torch=torch.__version__,numpy=np.__version__,matplotlib=matplotlib.__version__,
            platform=platform.platform(),torch_threads=torch.get_num_threads()))

    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'svg.fonttype':'none','axes.titlesize':11})
    fig,axes=plt.subplots(1,2,figsize=(11.6,4.1),layout='constrained')
    for ax in axes:
        ax.plot(table.depth_mm,table.values,'o-',ms=2.5,color=NAVY,lw=1.5)
        ax.axhline(1,color=TEAL,ls=':',lw=1)
        ax.set(xlabel='Interpreted water-equivalent depth (mm)',ylabel='Tabulated response; original scale')
    axes[0].set_title('Lab-provided 6X TMR: full table')
    axes[1].set(xlim=(0,60),title='First 60 mm; stored zero retained')
    fig.suptitle('Original nodes with linear interpolation; normalization unconfirmed',fontsize=11)
    save_figure(fig,'depth_response')

    fig,axes=plt.subplots(1,2,figsize=(11.6,4.1),layout='constrained')
    axes[0].plot([0,102],[0,102],color=NAVY,label='Analytic identity')
    for j,(color,marker) in enumerate([(TEAL,'o'),(ORANGE,'x'),(NAVY,'+')]):
        label=f'u={float(u[0,j]):g}, v={float(v[0,j]):g} mm'
        axes[0].plot(exact[::12,0,j],depth[::12,0,j],marker,ms=4,color=color,label=label)
        axes[1].plot(rr[:,0,j],(depth-exact)[:,0,j],color=color,label=label)
    axes[0].set(xlabel='Analytic in-body ray path (mm)',ylabel='Computed water-equivalent depth (mm)',title='Uniform water: numerical vs analytic')
    axes[1].set(xlabel='Source-to-point distance r (mm)',ylabel='Computed minus analytic depth (mm)',title='Actual depth errors; CPU float64')
    axes[1].ticklabel_format(axis='y',style='sci',scilimits=(0,0))
    maximum_water_error=float((depth-exact).abs().max())
    if maximum_water_error==0:
        # With a constant integrand these particular sums coincide exactly in
        # float64. Choose a readable display scale, not the default +/-0.05 mm.
        axes[1].set_ylim(-1e-12,1e-12)
    axes[1].text(.04,.92,f'Maximum absolute error: {maximum_water_error:.3g} mm',
                 transform=axes[1].transAxes,va='top',fontsize=9)
    axes[0].legend(fontsize=8)
    save_figure(fig,'water_depth_checks')

    fig,axes=plt.subplots(1,3,figsize=(14.5,4.0),layout='constrained')
    zz=slab_points[:,0,0,2]
    axes[0].plot(zz,density_at(slab,slab_points)[:,0,0],color=TEAL,label='Trilinear reconstruction')
    sharp_rho=torch.zeros_like(zz)
    for row in layer_rows():
        selected=((zz+128)>=row['entrance_depth_mm'])&((zz+128)<row['exit_depth_mm'])
        sharp_rho[selected]=row['rho_rel']
    axes[0].plot(zz,sharp_rho,'--',color=NAVY,label='Ideal sharp slab')
    axes[0].set(xlabel='Axial coordinate z (mm)',ylabel='Relative density',title='Density representation at interfaces')
    axes[0].set_xlim(-128,128);axes[0].legend(fontsize=8)
    axes[1].plot(zz,(slab_fine-sharp_reference)[:,0,0],color=ORANGE,label='Numerical minus sharp reference')
    axes[1].plot(zz,(slab_reference-sharp_reference)[:,0,0],'--',color=TEAL,label='Reconstruction minus sharp reference')
    axes[1].set(xlabel='Axial coordinate z (mm)',ylabel='Depth difference (mm)',title='Representation error is separate')
    axes[1].legend(fontsize=8)
    axes[2].loglog([x['max_step_mm'] for x in slab_rows],[max(x['quadrature_max_abs_error_mm'],1e-15) for x in slab_rows],'o-',color=TEAL)
    axes[2].invert_xaxis();axes[2].set(xlabel='Maximum density quadrature step (mm)',ylabel='Maximum absolute error (mm)',title='Quadrature vs reconstructed-field oracle')
    save_figure(fig,'slab_depth_checks')

    for fluence_name,fluence_function in fluence_cases.items():
        for phantom_name in ['water','slab']:
            dose,reference=outputs[(fluence_name,phantom_name)]
            plot_fluence_dose_comparison(fluence_name,fluence_function,
                models[phantom_name],dose,reference,phantom_name)

    fig,axes=plt.subplots(1,2,figsize=(11.6,4.1),layout='constrained')
    axes[0].loglog([x['requested_radial_step_mm'] for x in adjoint_rows],[max(x['max_abs_error'],1e-15) for x in adjoint_rows],'o-',color=TEAL)
    axes[0].invert_xaxis();axes[0].set(title='Continuous integral: y=1 in water',xlabel='Maximum ray-integral step (mm)',ylabel='Maximum absolute integral error')
    bev_extent=[-BEV_EDGE_MM,BEV_EDGE_MM,-BEV_EDGE_MM,BEV_EDGE_MM]
    im=axes[1].imshow(adjoint_field.numpy(),origin='lower',extent=bev_extent,cmap='viridis')
    axes[1].set(title='Sampled continuous adjoint of a Gaussian test field',xlabel='u (mm)',ylabel='v (mm)')
    fig.colorbar(im,ax=axes[1],label='Integral (relative field units x mm)')
    save_figure(fig,'continuous_adjoint_check')

    # The same entry point also regenerates the annotated raw-table preview.
    # Isolate its visual style so it does not alter the experiment figures.
    with plt.rc_context():
        plot_lab_tmr(table)
    result['observed_total_run_seconds']=time.perf_counter()-start_total
    (OUT/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    write_report(result)
    print(json.dumps({k:result[k] for k in ['status','tests_run','depth_response_source','water_depth_max_abs_error_mm',
        'tmr_node_max_abs_error','slab_profile_max_abs_quadrature_error_mm','observed_total_run_seconds']},indent=2))
    print('Forward errors:',json.dumps(forward_records,indent=2))
    print('Results:',OUT)



# Supplementary circular-field experiment.
LAYERED_OUT = ROOT / "results" / "fcbb_layered"

def save_layered_csv(name, rows):
    with (LAYERED_OUT/name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def layer_marks(ax, rows, inside=False):
    for row in rows:
        ax.axvline(row['entrance_depth_mm'], color='black', linewidth=.4, alpha=.3)
        center = .5*(row['entrance_depth_mm']+row['exit_depth_mm'])
        ax.text(center, .98 if inside else 1.01, row['code'], ha='center',
                va='top' if inside else 'bottom',
                transform=ax.get_xaxis_transform(), fontsize=9)


def run_layered_experiment():
    started = time.perf_counter()
    torch.set_num_threads(4)
    LAYERED_OUT.mkdir(parents=True, exist_ok=True)
    suite = unittest.TestSuite([
        unittest.defaultTestLoader.loadTestsFromName('test_geometry'),
        unittest.defaultTestLoader.loadTestsFromName('test_transport')])
    with (LAYERED_OUT/'test_log.txt').open('w') as log:
        outcome = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    if not outcome.wasSuccessful():
        raise RuntimeError(f'Tests failed: {LAYERED_OUT}/test_log.txt')
    rows = layer_rows()
    save_layered_csv('layers.csv', rows)
    beam = Beam()
    phantom = make_layered_phantom()
    table, metadata = load_lab_tmr()
    print('Layered phantom: 256 mm cube, 1 mm patient grid; SAD 850 mm.', flush=True)
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False,
                         'axes.spines.right':False})

    # Independent depth validation at irregular endpoints and off-axis rays.
    u = torch.tensor([[0.,30.,-45.]], dtype=DTYPE)
    v = torch.tensor([[0.,40.,15.]], dtype=DTYPE)
    probes = torch.linspace(730.137,970.137,61,dtype=DTYPE)[:,None,None].expand(-1,1,3)
    points = beam.forward(u[None],v[None],probes)
    exact_depth = layered_depth_reference(beam,phantom,points)
    depth_records = []
    for step in [2.,1.,.5,.25,.1]:
        estimated = accumulate_depth(beam,phantom,u,v,probes,700.,step)
        depth_records.append(dict(max_step_mm=step,
            maximum_depth_error_mm=float((estimated-exact_depth).abs().max())))
    save_layered_csv('depth_refinement.csv',depth_records)

    z = torch.linspace(-128,128,2049,dtype=DTYPE)
    central_points = torch.stack([z*0,z*0,z],-1)
    reconstructed_rho = density_at(phantom,central_points)
    integral = axial_integral(phantom,z)
    fig,axes=plt.subplots(1,3,figsize=(14,4.2),layout='constrained')
    edges=[row['entrance_depth_mm'] for row in rows]+[256.]
    densities=[row['rho_rel'] for row in rows]
    axes[0].stairs(densities,edges,color='black',label='Sharp prescribed layers')
    axes[0].plot((z+128).numpy(),reconstructed_rho.numpy(),color='black',ls='--',label='Trilinear reconstruction')
    axes[0].set(xlabel='Depth from entrance (mm)',ylabel='Synthetic relative density')
    layer_marks(axes[0],rows);axes[0].legend(fontsize=8)
    axes[1].plot((z+128).numpy(),integral.numpy(),color='black',label='Exact reconstructed-profile integral')
    axes[1].plot((z+128).numpy(),(z+128).numpy(),color='black',ls=':',label='Uniform-water path')
    axes[1].set(xlabel='Depth from entrance (mm)',ylabel='Water-equivalent depth (mm)');axes[1].legend(fontsize=8)
    axes[2].loglog([r['max_step_mm'] for r in depth_records],
        [max(r['maximum_depth_error_mm'],1e-15) for r in depth_records],'ko-')
    axes[2].set(xlabel='Maximum integration step (mm)',ylabel='Maximum depth error (mm)')
    fig.suptitle('FCBB-inspired layered fixture: project-selected thicknesses and densities')
    fig.savefig(LAYERED_OUT/'layered_density_depth.png',dpi=180);plt.close(fig)

    records=[]
    for n in [64,128]:
        begin=time.perf_counter()
        model=ForwardModel(beam,phantom,table,bev_grid(n),.5)
        setup=time.perf_counter()-begin
        print(f'Built BEV {n} x {n}; setup {setup:.2f} s.',flush=True)
        diameters=[20.,100.] if n==64 else [20.]
        for diameter in diameters:
            fluence=lambda uu,vv: circular_fluence(uu,vv,diameter)
            dose=model.forward(fluence(model.u,model.v))
            reference=model.direct_reference(fluence,
                lambda pp,uv:layered_depth_reference(beam,phantom,pp))
            error=metrics(dose,reference)
            record=dict(field_diameter_mm=diameter,bev_samples_per_axis=n,
                bev_spacing_mm=320/n,radial_spacing_mm=1.,setup_seconds=setup,**error)
            records.append(record)
            print(record,flush=True)
            mid=len(model.patient_grid.y)//2
            depths=(model.patient_grid.z+128).numpy()
            x=model.patient_grid.x.numpy()
            near_dose=dose[:,mid,mid].numpy()
            near_ref=reference[:,mid,mid].numpy()
            save_layered_csv(f'profile_{int(diameter)}mm_bev{n}.csv',[
                dict(depth_mm=float(dep),transport=float(dd),direct_reference=float(rr))
                for dep,dd,rr in zip(depths,near_dose,near_ref)])
            if n==64:
                fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
                axes[0,0].imshow(fluence(model.u,model.v).numpy(),origin='lower',
                    extent=[-160,160,-160,160],cmap='gray_r',vmin=0,vmax=1)
                axes[0,0].set(xlim=(-65,65),ylim=(-65,65),xlabel='BEV u (mm)',ylabel='BEV v (mm)',title='Unit circular fluence at isocenter')
                axes[0,1].plot(depths,near_dose,'k-',label='Transport + BEV resampling')
                axes[0,1].plot(depths,near_ref,'k--',label='Direct same-model reference')
                layer_marks(axes[0,1],rows,inside=True)
                axes[0,1].set(xlabel='Depth from entrance (mm)',ylabel='Relative dose surrogate',title='Near-axis profile: x = y = 0.5 mm')
                axes[0,1].legend(fontsize=8)
                for dep,style in [(100.,'-'),(180.,'--')]:
                    k=int(np.argmin(abs(depths-dep)))
                    axes[1,0].plot(x,dose[k,mid,:].numpy(),color='black',ls=style,label=f'Transport, depth {depths[k]:.1f} mm')
                    axes[1,0].plot(x,reference[k,mid,:].numpy(),color='black',ls=':',label=f'Reference, depth {depths[k]:.1f} mm')
                axes[1,0].set(xlim=(-75,75),xlabel='Patient x (mm)',ylabel='Relative dose surrogate',title='Lateral profiles')
                axes[1,0].legend(fontsize=7)
                difference=(dose[:,mid,:]-reference[:,mid,:]).numpy()
                bound=max(float(np.abs(difference).max()),1e-12)
                im=axes[1,1].imshow(difference,origin='upper',extent=[-128,128,256,0],
                    aspect='auto',cmap='gray',vmin=-bound,vmax=bound)
                axes[1,1].set(xlim=(-75,75),xlabel='Patient x (mm)',ylabel='Depth from entrance (mm)',title='Transport minus reference: y = 0.5 mm')
                fig.colorbar(im,ax=axes[1,1],label='Dose difference (relative units)')
                fig.suptitle(f'Layered phantom; {diameter/10:g} cm diameter; 5 mm BEV sampling')
                fig.savefig(LAYERED_OUT/f'layered_circular_{int(diameter)}mm.png',dpi=180);plt.close(fig)
            del dose,reference
            gc.collect()
        del model
        gc.collect()
    save_layered_csv('forward_metrics.csv',records)
    result=dict(scope='Same-surrogate numerical validation; no lateral scatter or CCCS comparison',
        geometry=dict(sad_mm=850,phantom_side_mm=256,patient_spacing_mm=1,
            bev_edges_mm=[-160,160],radial_edges_mm=[700,1050]),
        provenance='Material sequence follows FCBB Fig. 9; all thicknesses and density coefficients are project choices.',
        layers=rows,tests_run=outcome.testsRun,forward=records,depth_refinement=depth_records,
        lab_input_metadata=metadata,elapsed_seconds=time.perf_counter()-started)
    (LAYERED_OUT/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    report=['# FCBB-inspired layered phantom test','',
        'Material order follows Lu and Chen (2010), Fig. 9. Thicknesses and water-relative density coefficients are explicitly chosen synthetic project parameters. This is not an exact reproduction of the published slab or a calibrated tissue model.','',
        'The outer water and layered geometries both use a 256 mm cube, 1 mm patient spacing and SAD 850 mm. Tests use 2 cm and 10 cm circular apertures defined at the isocenter plane. The 2 cm case additionally uses 2.5 mm BEV sampling.','',
        'The direct reference evaluates a*c(TMR-depth)*f at patient centers using the exact integral of the trilinearly reconstructed layered density. It handles side entry. This isolates numerical transport errors relative to the same model, not physical dose accuracy or FCBB lateral-scatter behaviour.','',
        f'Automated checks: {outcome.testsRun} passed.','',
        '| Field diameter (mm) | BEV spacing (mm) | Relative L2 error | Max absolute error (relative units) |',
        '|---|---|---|---|']
    for row in records:
        report.append(f"| {row['field_diameter_mm']:g} | {row['bev_spacing_mm']:g} | {100*row['relative_l2_error']:.4f}% | {row['max_abs_error']:.6g} |")
    report += ['', 'PNG figures: `layered_density_depth.png`, `layered_circular_20mm.png`, `layered_circular_100mm.png`. Exact values and layer boundaries: `layers.csv`. Profiles, metrics, JSON, and test log are stored here. No SVG files are generated.', '',
        'Caution: the 2 cm field spans only four 5 mm BEV cells across its diameter. A hard aperture and finite support introduce edge interpolation errors. Do not interpret passing unit checks as negligible field-edge error. The 128-per-axis comparison probes sampling sensitivity but is not a convergence guarantee.', '',
        'Reproduce: `python run_transport.py --experiment layered` from the TMR Transport directory.']
    (LAYERED_OUT/'REPORT.md').write_text('\n'.join(report)+'\n')
    print(f'Finished: {LAYERED_OUT}; elapsed {result["elapsed_seconds"]:.1f} s',flush=True)



def run_profile_refinement(fluence_name='radially_modulated'):
    """Compare water profiles with fixed radial/physical settings.

    Build the same transported BEV field in transverse strips to limit memory.
    Evaluate R only at the two plotted patient-grid lines. This is a restriction
    of R_h T_h f_h to those lines, not a different dose approximation. Check the
    64-grid profiles against the previously saved full-volume calculation.
    """
    torch.set_num_threads(4)
    fluence_function = {'cone':cone_fluence,
                        'radially_modulated':radially_modulated_fluence}[fluence_name]
    output = OUT/'profile_BEV refinement'
    # Keep the original radial-input paths stable; store cone data separately.
    if fluence_name == 'cone':
        output = output/'cone'
    output.mkdir(parents=True, exist_ok=True)
    table, metadata = load_lab_tmr(DATA)
    beam = Beam()
    phantom = make_phantom(side_mm=PHANTOM_SIDE_MM, spacing_mm=VOXEL_SPACING_MM)
    patient = patient_grid(phantom)
    mid_x, mid_y = len(patient.x)//2, len(patient.y)//2
    depths = patient.z-patient.lower_xyz[2]
    lateral_k = int(torch.argmin(torch.abs(depths-100.0)))

    # Query exactly the same voxel centers used in the original comparison.
    depth_points = torch.stack([torch.full_like(patient.z, patient.x[mid_x]),
        torch.full_like(patient.z, patient.y[mid_y]), patient.z], dim=-1)
    lateral_points = torch.stack([patient.x,
        torch.full_like(patient.x, patient.y[mid_y]),
        torch.full_like(patient.x, patient.z[lateral_k])], dim=-1)
    queries = torch.cat([depth_points, lateral_points])
    queries_bev = beam.inverse(queries)
    reference_depth = water_depth_reference(beam, phantom, queries)
    continuous = (beam.geometric_factor(*queries_bev.unbind(-1))*table(reference_depth)
        *fluence_function(queries_bev[:,0], queries_bev[:,1])
        *bev_grid().inside(queries_bev))
    count_depth = len(depths)
    profiles = {}
    baseline_check = None

    for n in (64, 128, 256):
        print(f'Computing {fluence_name} profiles: BEV {n} x {n}', flush=True)
        grid = bev_grid(n=n, radial_step=1.0)
        transported = torch.empty(grid.shape_zyx, dtype=DTYPE)
        # Each strip retains all radial samples; ray integrals do not depend
        # on neighboring rays. Stripping changes storage, not the operator.
        for first_v in range(0, n, 16):
            last_v = min(first_v+16, n)
            v, u = torch.meshgrid(grid.y[first_v:last_v], grid.x, indexing='ij')
            r = grid.z[:,None,None].expand(-1, len(v), n)
            points = beam.forward(u, v, r)
            depth = accumulate_depth(beam, phantom, u, v, r,
                RADIAL_EDGES_MM[0], max_step_mm=0.5)
            transported[:,first_v:last_v,:] = (beam.geometric_factor(u,v,r)
                *table(depth)*patient.inside(points)*fluence_function(u,v)[None])
        values = grid.sample(transported, queries_bev, padding_mode='zeros')
        profiles[n] = values.numpy().copy()
        del transported, points, depth

        if n == 64:
            # A full-volume baseline is available; assert equivalent extraction
            # rather than assuming the memory-saving calculation is identical.
            with np.load(OUT/f'forward_{fluence_name}_water.npz') as saved:
                dose = saved['dose_surrogate_zyx']
                previous = np.concatenate([dose[:,mid_y,mid_x], dose[lateral_k,mid_y,:]])
                direct = saved['direct_reference_zyx']
                previous_direct = np.concatenate([direct[:,mid_y,mid_x], direct[lateral_k,mid_y,:]])
                baseline_check = float(np.max(np.abs(previous-profiles[n])))
                np.testing.assert_allclose(profiles[n], previous, rtol=1e-11, atol=1e-12)
                np.testing.assert_allclose(continuous.numpy(), previous_direct, rtol=1e-11, atol=1e-12)
                del dose, direct

    # Export the exact plotted samples. These are profile errors, not whole-
    # volume errors, and must not be mixed with forward_refinement.csv.
    continuous_np = continuous.numpy()
    records = []
    for profile_name, section in [('depth', slice(0,count_depth)),
                                  ('lateral', slice(count_depth,None))]:
        ref = continuous_np[section]
        for n, values in profiles.items():
            difference = values[section]-ref
            records.append(dict(profile=profile_name, bev_samples_per_axis=n,
                transverse_spacing_mm=320/n,
                relative_l2_difference=float(np.linalg.norm(difference)/np.linalg.norm(ref)),
                maximum_absolute_difference=float(np.max(np.abs(difference)))))
    with (output/'profile_metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader(); writer.writerows(records)
    samples = dict(depth_mm=depths.numpy(), lateral_x_mm=patient.x.numpy(),
        continuous_depth=continuous_np[:count_depth], continuous_lateral=continuous_np[count_depth:])
    for n, values in profiles.items():
        samples[f'bev{n}_depth'] = values[:count_depth]
        samples[f'bev{n}_lateral'] = values[count_depth:]
    np.savez_compressed(output/'profile_samples.npz', **samples)
    for name, coordinate, section in [('depth', depths.numpy(), slice(0,count_depth)),
                                     ('lateral', patient.x.numpy(), slice(count_depth,None))]:
        with (output/f'{name}_profiles.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow([f'{name}_coordinate_mm','continuous_model','bev64','bev128','bev256'])
            writer.writerows(zip(coordinate,continuous_np[section],
                *[profiles[n][section] for n in (64,128,256)]))

    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig, axes = plt.subplots(1,2,figsize=(15,5.6))
    colors = {64:NAVY,128:TEAL,256:'#8E5497'}
    styles = {64:'-',128:'--',256:'-.'}
    for ax, coordinate, section in [(axes[0],depths.numpy(),slice(0,count_depth)),
                                    (axes[1],patient.x.numpy(),slice(count_depth,None))]:
        for n in (64,128,256):
            ax.plot(coordinate,profiles[n][section],color=colors[n],ls=styles[n],lw=1.6,
                label=f'BEV-discretized Resampling: {n} x {n} ({320/n:g} mm)')
        ax.plot(coordinate,continuous_np[section],color=ORANGE,ls=(0,(5,3)),lw=1.8,
            label='Continuous forward model')
        ax.set_ylabel('Relative dose surrogate')
    axes[0].set(title=f'Near-axis depth-dose: x = y = {float(patient.x[mid_x]):g} mm',
        xlabel='Depth from phantom entrance (mm)')
    axes[1].set(title=f'Lateral dose profile at {float(depths[lateral_k]):g} mm depth',
        xlabel='Lateral patient coordinate x (mm)')
    axes[1].set_xlim(-110,110)
    title = fluence_name.replace('_',' ').capitalize()
    fig.suptitle(f'{title} input in water: BEV transverse refinement',fontsize=17,y=.98)
    handles,labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=2,fontsize=10,frameon=False,bbox_to_anchor=(.5,.005))
    fig.subplots_adjust(left=.065,right=.985,bottom=.24,top=.79,wspace=.23)
    fig.savefig(output/f'{fluence_name}_water_profiles.png',dpi=200)
    plt.close(fig)
    (output/'settings.json').write_text(json.dumps(dict(
        fluence_map=fluence_name,phantom='homogeneous water',sad_mm=beam.sad_mm,
        phantom_side_mm=PHANTOM_SIDE_MM, patient_spacing_mm=VOXEL_SPACING_MM,
        bev_transverse_counts=[64,128,256],bev_edges_mm=[-160,160],
        radial_edges_mm=list(RADIAL_EDGES_MM),radial_spacing_mm=1,
        density_max_midpoint_step_mm=.5, depth_profile_xy_mm=[float(patient.x[mid_x]),float(patient.y[mid_y])],
        lateral_profile_depth_mm=float(depths[lateral_k]),lateral_profile_y_mm=float(patient.y[mid_y]),
        baseline64_max_absolute_difference=baseline_check,
        evaluation='Same transported BEV field and R operator, restricted to two output lines; no full dose volume saved.',
        metrics_scope='Two individual profiles; not whole-volume errors.',
        laboratory_input_metadata=metadata),indent=2)+'\n')
    print(json.dumps(records,indent=2),flush=True)
    print(f'Saved profile comparison in {output}',flush=True)




def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--experiment', choices=('main', 'layered', 'all', 'profiles'),
                      help='main: cone/radial fields; layered: circular fields; all: both forward studies; '
                           'profiles: cone/radial water refinement.')
    mode.add_argument('--plot-only', action='store_true', help='Plot only the laboratory TMR table.')
    mode.add_argument('--test-only', action='store_true', help='Run numerical checks without generating figures.')
    args = parser.parse_args()
    if args.test_only:
        suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(name)
            for name in ('test_geometry', 'test_transport'))
        outcome = unittest.TextTestRunner(verbosity=2).run(suite)
        if not outcome.wasSuccessful():
            raise SystemExit(1)
        return
    if args.plot_only or args.experiment in (None, 'main', 'all'):
        run_main_experiment(plot_only=args.plot_only)
    if args.experiment in ('layered', 'all'):
        run_layered_experiment()
    if args.experiment == 'profiles':
        for fluence_name in ('radially_modulated','cone'):
            run_profile_refinement(fluence_name)


if __name__ == '__main__':
    main()
