"""Verify the backward on the existing full cone/water forward configuration.

Run: python run_adjoint.py
Tests only: python run_adjoint.py --test-only
Tiny matrix fixtures only: python run_adjoint.py --experiment tiny
The complete suite includes the shared forward/geometry regressions.
Original TMR files are read from the sibling TMR Transport/data folder.
"""
from pathlib import Path
import argparse
import csv
import gc
import io
import json
import math
import time
import unittest
import numpy as np
import torch
from adjoint import AdjointModel, UniformGrid, DTYPE, Beam, make_phantom, load_lab_tmr

ROOT=Path(__file__).resolve().parent
torch.set_num_threads(4)


def run_discrete_adjoint_experiment():
    """Reproduce algebraic backward checks without changing the forward study.

    The four small phantoms are verification fixtures, not new physical beam
    models. Explicit matrices use the unchanged grid_sample forward; manual
    VJPs use independent eight-neighbor scatter-add. Original lab TMR values
    are used in every case. Full production matrices are never constructed.
    """
    output=ROOT/'results'/'tiny'
    output.mkdir(parents=True,exist_ok=True)
    table,metadata=load_lab_tmr()
    generator=torch.Generator().manual_seed(20261114)
    configurations=[('water',False,0.,24.),('rotated_water',False,23.,24.),
                    ('density_slab',True,0.,24.),('limited_bev_support',False,0.,12.)]
    records=[]
    differences=[]
    arrays={}
    vjp_tolerance=5e-12
    dot_tolerance=1e-12
    fd_tolerance=1e-8

    def relative_difference(actual,reference):
        return float((actual-reference).norm()/reference.norm().clamp_min(1e-30))

    def dot_residual(forward_value,dual,input_value,transpose_value):
        # Normalize by norm products, rather than a possibly cancelling dot.
        lhs=(forward_value*dual).sum()
        rhs=(input_value*transpose_value).sum()
        scale=forward_value.norm()*dual.norm()+input_value.norm()*transpose_value.norm()
        return float((lhs-rhs).abs()/scale.clamp_min(1e-30))

    for name,slab,angle,edge in configurations:
        phantom=make_phantom(slab,side_mm=40.,spacing_mm=5.)
        bev=UniformGrid.cell_centered([-edge,-edge,800],[edge,edge,900],(50,5,6))
        model=AdjointModel(Beam(rotation_deg=angle),phantom,table,bev,.5)
        matrix=model.explicit_matrix()
        f=torch.randn(model.fluence_shape,dtype=DTYPE,generator=generator,requires_grad=True)
        y=torch.randn(model.patient_grid.shape_zyx,dtype=DTYPE,generator=generator)
        dose=model.forward(f)
        auto=torch.autograd.grad((dose*y).sum(),f)[0]
        manual=model.backward_manual(y)
        explicit=(matrix.T@y.reshape(-1)).reshape_as(f)
        bev_y=torch.randn(model.bev_grid.shape_zyx,dtype=DTYPE,generator=generator)
        volume=model.patient_grid.spacing_xyz.prod()
        area=model.bev_grid.spacing_xyz[:2].prod()
        weighted=model.weighted_adjoint(y)
        f0=f.detach()

        # The objective is F = 1/2 * dV * ||Bf-target||^2 + lambda/2 * ||f||^2.
        # Its raw array gradient is B^T[dV*(Bf-target)] + lambda*f. Volume is
        # already included in the dose derivative and must not be added twice.
        target=torch.rand(model.patient_grid.shape_zyx,dtype=DTYPE,generator=generator)
        lam=.03
        def objective(x):
            return .5*volume*((model.forward(x)-target)**2).sum()+.5*lam*(x*x).sum()
        gradient=model.backward_manual(volume*(model.forward(f0)-target))+lam*f0
        auto_gradient=torch.autograd.grad(objective(f),f)[0]
        direction=torch.randn(model.fluence_shape,dtype=DTYPE,generator=generator)
        direction=direction/direction.norm()
        analytic=float((gradient*direction).sum())
        fd_at_check_step=None
        for step in (1e-2,1e-3,1e-4,1e-5,1e-6):
            finite=float((objective(f0+step*direction)-objective(f0-step*direction))/(2*step))
            error=abs(finite-analytic)/max(float(gradient.norm()*direction.norm()),1e-30)
            differences.append(dict(case=name,step=step,analytic_directional_derivative=analytic,
                                    central_difference=finite,norm_scaled_absolute_error=error))
            if step==1e-4:
                fd_at_check_step=error
        record=dict(case=name,rotation_deg=angle,patient_samples=y.numel(),fluence_coefficients=f.numel(),
                    manual_vs_autograd_relative_l2=relative_difference(manual,auto),
                    manual_vs_matrix_relative_l2=relative_difference(manual,explicit),
                    autograd_vs_matrix_relative_l2=relative_difference(auto,explicit),
                    forward_vs_matrix_relative_l2=relative_difference(dose.detach().reshape(-1),matrix@f0.reshape(-1)),
                    transport_dot_residual=dot_residual(model.transport(f0),bev_y,f0,model.transport_transpose(bev_y)),
                    resampling_dot_residual=dot_residual(model.resample(bev_y),y,bev_y,model.resample_transpose(y)),
                    forward_dot_residual=dot_residual(dose.detach(),y,f0,manual),
                    weighted_dot_residual=dot_residual(dose.detach(),volume*y,f0,area*weighted),
                    objective_gradient_relative_l2=relative_difference(gradient,auto_gradient),
                    finite_difference_error_at_1e_4=fd_at_check_step,
                    patient_volume_mm3=float(volume),fluence_area_mm2=float(area),
                    masked_patient_samples=int((~bev.inside(model.patient_bev)).sum()))
        record['passed']=bool(
            max(record[key] for key in ('manual_vs_autograd_relative_l2','manual_vs_matrix_relative_l2',
                'autograd_vs_matrix_relative_l2','forward_vs_matrix_relative_l2','objective_gradient_relative_l2'))<vjp_tolerance
            and max(record[key] for key in ('transport_dot_residual','resampling_dot_residual',
                'forward_dot_residual','weighted_dot_residual'))<dot_tolerance
            and fd_at_check_step<fd_tolerance)
        records.append(record)
        arrays.update({f'{name}_{key}':value.detach().numpy() for key,value in dict(
            B=matrix,f=f0,y=y,manual=manual,autograd=auto,matrix_transpose=explicit,
            weighted_adjoint=weighted,target=target,objective_gradient=gradient,direction=direction).items()})
        print(f'{name}: manual/autograd relative L2={record["manual_vs_autograd_relative_l2"]:.3e}; '
              f'manual/matrix={record["manual_vs_matrix_relative_l2"]:.3e}; passed={record["passed"]}',flush=True)

    for filename,rows in [('verification.csv',records),('finite_differences.csv',differences)]:
        with (output/filename).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    np.savez_compressed(output/'verification_arrays.npz',**arrays)
    settings=dict(seed=20261114,dtype='CPU float64',torch_version=torch.__version__,
        patient_edges_mm=[-20,20],patient_shape_zyx=[8,8,8],patient_spacing_mm=5.,sad_mm=850.,
        bev_shape_rvu=[50,5,6],radial_edges_mm=[800,900],density_max_step_mm=.5,
        cases=[dict(name=name,slab=slab,angle_deg=angle,transverse_edge_mm=edge)
               for name,slab,angle,edge in configurations],
        slab_fixture='density 2 for -10 <= z < 10 mm; density 1 elsewhere, reconstructed trilinearly',
        array_order='f[v,u], d[z,y,x], BEV[r,v,u]; C-order flattening',
        tolerances=dict(relative_l2=vjp_tolerance,norm_scaled_dot=dot_tolerance,
                        norm_scaled_finite_difference_at_1e_4=fd_tolerance),
        laboratory_input_metadata=metadata,records=records,
        all_passed=all(row['passed'] for row in records))
    (output/'results.json').write_text(json.dumps(settings,indent=2)+'\n')
    lines=['# Discrete transpose verification with laboratory 6X TMR data','',
        'This experiment validates the derivative of the implemented discrete forward, B_h = R_h T_h. '
        'It does not establish physical dose accuracy or convergence to the continuous model.','',
        '## What was compared','',
        '- Manual: eight-corner scatter-add R_h^T, followed by sum_r q*z for T_h^T.',
        '- Autograd: differentiate sum(forward(f)*y) through the existing grid_sample forward.',
        '- Matrix: construct each column as forward(e_j), then multiply B_h.T by y.',
        '- Weighted identity: dV <B_h f,y> = dA <f,B_h^dagger y>, with B_h^dagger=(dV/dA) B_h^T.',
        '- Objective: F=0.5*dV*sum((B_h f-target)^2)+0.5*lambda*sum(f^2), lambda=0.03. '
        'Compare its manual gradient to autograd and central finite differences.','',
        '## Fixed conventions','',
        'CPU float64; SAD 850 mm; an 8 x 8 x 8 center grid in a 40-mm cube; '
        'a [radial,v,u]=[50,5,6] BEV grid; radial edges 800--900 mm; density midpoint step <=0.5 mm. '
        'The BEV transverse edges are +/-24 mm, except the deliberately limited-support case (+/-12 mm). '
        'The slab uses the retained density-2 verification fixture, not the main multi-material phantom. '
        'Signed f/y are algebraic probes, not prescriptions for delivered fluence.','',
        'Forward resampling is trilinear, align_corners=False, zero padded, with a half-open physical-support mask. '
        'The transpose keeps the same support and weights; exterior neighbors are discarded without weight renormalization.','',
        '## Results','',
        '| Case | Manual vs autograd relative L2 | Manual vs matrix relative L2 | B dot residual | Weighted dot residual | FD error at 1e-4 | Pass |',
        '|---|---:|---:|---:|---:|---:|---|']
    for row in records:
        lines.append(f'| {row["case"]} | {row["manual_vs_autograd_relative_l2"]:.3e} | '
            f'{row["manual_vs_matrix_relative_l2"]:.3e} | {row["forward_dot_residual"]:.3e} | '
            f'{row["weighted_dot_residual"]:.3e} | {row["finite_difference_error_at_1e_4"]:.3e} | '
            f'{"PASS" if row["passed"] else "FAIL"} |')
    lines+=['','Relative L2 means ||actual-reference||_2 / ||reference||_2. '
        'Dot residuals are divided by ||forward||*||dual|| + ||input||*||transpose||. '
        'Finite-difference errors are divided by ||gradient||*||direction||; they are not relative errors '
        'divided by a potentially small directional derivative.','',
        f'Predeclared limits: relative L2 < {vjp_tolerance:g}; norm-scaled dot residual < {dot_tolerance:g}; '
        f'norm-scaled finite-difference error at step 1e-4 < {fd_tolerance:g}. '
        'These are numerical fixture tolerances, not clinical criteria. '
        'The objective is quadratic, so exact-arithmetic central differences have no truncation error; '
        'very small steps may increase floating-point cancellation.','',
        '## Files and reproduction','',
        '- `verification.csv`: all cases, component checks, objective gradients, and acceptance results.',
        '- `finite_differences.csv`: every tested step, including cancellation effects.',
        '- `verification_arrays.npz`: explicit matrices and probe arrays for independent inspection.',
        '- `results.json`: configuration, tolerances, original laboratory source hashes, and results.',
        '- `../test_log.txt`: the combined geometry, transport and adjoint regression log.','',
        'Run `python run_adjoint.py --experiment tiny` from the Discrete Adjoint folder. '
        'Run `python run_adjoint.py --test-only` for all geometry and transport regression checks.','',
        '## Interpretation and next work','',
        'Agreement is evidence of algebraic implementation correctness for these cases. '
        'Three correct derivatives are expected to agree. The weighted dot identity checks the discrete '
        'measure convention; it is not a comparison against the independently sampled continuous adjoint. '
        'That controlled comparison and nonnegative fluence fitting remain separate next tasks. '
        'No real flattened-beam input has been inferred or substituted.']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    if not settings['all_passed']:
        raise RuntimeError(f'Discrete transpose verification failed; inspect {output}.')
    print(f'Saved discrete transpose verification in {output}',flush=True)


def run_full_grid_cone_experiment(bev_size=64, block_rows=100_000):
    """Compare three discrete transposes with constant and signed nonuniform y.

    The matrix reference is explicitly assembled in sparse row blocks on this
    same full patient/BEV grid. Sensitivities are independent probe fields;
    neither is derived from a dose target or an optimization objective.
    """
    from transport import cone_fluence, water_depth_reference
    from run_transport import bev_grid as shared_bev_grid

    output=ROOT/'results'/f'cone_water_bev{bev_size}'
    output.mkdir(parents=True,exist_ok=True)
    print(f'Full cone/water: patient 256^3; BEV {bev_size}^2 x 350.',flush=True)
    started=time.perf_counter()
    table,metadata=load_lab_tmr()
    beam=Beam()
    phantom=make_phantom(False)
    model=AdjointModel(beam,phantom,table,shared_bev_grid(n=bev_size,radial_step=1.),.5)
    f=cone_fluence(model.u,model.v).detach().requires_grad_(True)
    setup_seconds=time.perf_counter()-started
    start=time.perf_counter()
    dose=model.forward(f)
    forward_seconds=time.perf_counter()-start
    print('Full cone forward complete; preparing independent sensitivity probes.',flush=True)

    # Reproduce the previous continuous-model evaluation at identical patient
    # centers. Query in chunks to avoid temporary full-volume coordinate arrays.
    # This is a same-surrogate numerical target, not measured or clinical dose.
    target=torch.empty_like(dose)
    patient_points=model.patient_points.reshape(-1,3)
    bev_points=model.patient_bev.reshape(-1,3)
    with torch.no_grad():
        for first in range(0,len(patient_points),block_rows):
            stop=first+block_rows
            xyz=patient_points[first:stop]
            uv=bev_points[first:stop]
            depth=water_depth_reference(beam,phantom,xyz)
            target.reshape(-1)[first:stop]=(beam.geometric_factor(*uv.unbind(-1))*table(depth)
                *cone_fluence(uv[:,0],uv[:,1])*model.bev_grid.inside(uv))

    volume=model.patient_grid.spacing_xyz.prod()
    area=model.bev_grid.spacing_xyz[:2].prod()

    # Both are patient-grid probe fields. The smooth field is deterministic,
    # spatially varying, and signed; neither field is derived from dose error.
    X=model.patient_grid.x[None,None,:]
    Y=model.patient_grid.y[None,:,None]
    Z=model.patient_grid.z[:,None,None]
    lx=float(model.patient_grid.upper_xyz[0]-model.patient_grid.lower_xyz[0])
    ly=float(model.patient_grid.upper_xyz[1]-model.patient_grid.lower_xyz[1])
    lz=float(model.patient_grid.upper_xyz[2]-model.patient_grid.lower_xyz[2])
    sensitivities={
        'constant':torch.ones_like(dose),
        'nonuniform_signed':(torch.sin(2*math.pi*X/lx)
            +0.5*torch.cos(2*math.pi*Y/ly)
            -0.3*torch.sin(2*math.pi*Z/lz)).expand_as(dose).contiguous(),
    }
    sensitivity_formulas={
        'constant':'y(x,y,z)=1 at every patient-grid center',
        'nonuniform_signed':'sin(2*pi*x/Lx)+0.5*cos(2*pi*y/Ly)-0.3*sin(2*pi*z/Lz)',
    }
    gradients={}
    timing={}
    names=list(sensitivities)
    for index,name in enumerate(names):
        y=sensitivities[name]
        start=time.perf_counter()
        # Scalarization is only how autograd requests the VJP J_B(f)^T y;
        # it is not a dose-fitting objective or a project loss definition.
        auto=torch.autograd.grad((dose*y).sum(),f,retain_graph=index<len(names)-1)[0].detach()
        timing[f'autograd_{name}']=time.perf_counter()-start
        start=time.perf_counter()
        manual=model.backward_manual(y)
        timing[f'manual_{name}']=time.perf_counter()-start
        gradients[name]={'y':y,'manual':manual,'autograd':auto}
    print('Full-grid manual and autograd VJPs complete; assembling explicit sparse B blocks.',flush=True)

    # Assemble B_ij explicitly and use actual sparse matrix multiplication.
    # Both Bf and B^T y are checked, rather than only comparing two backwards.
    matrix_forward=torch.empty_like(dose).reshape(-1)
    matrix_gradients={name:torch.zeros_like(f).reshape(-1,1) for name in names}
    count_nonzero=0
    blocks=0
    start=time.perf_counter()
    for first,block in model.explicit_sparse_blocks(block_rows=block_rows):
        stop=first+block.shape[0]
        matrix_forward[first:stop]=torch.sparse.mm(block,f.detach().reshape(-1,1)).reshape(-1)
        for name in names:
            y=gradients[name]['y']
            matrix_gradients[name]+=torch.sparse.mm(
                block.transpose(0,1),y.reshape(-1,1)[first:stop])
        count_nonzero+=block._nnz()
        blocks+=1
        if blocks%32==0:
            print(f'Explicit sparse B: {stop}/{dose.numel()} patient rows complete.',flush=True)
    for name in names:
        matrix_gradients[name]=matrix_gradients[name].reshape_as(f)
    matrix_seconds=time.perf_counter()-start

    def relative(actual,reference):
        return float((actual-reference).norm()/reference.norm().clamp_min(1e-30))

    sensitivity_errors={}
    for name in names:
        y=gradients[name]['y']
        manual=gradients[name]['manual']
        auto=gradients[name]['autograd']
        matrix_gradient=matrix_gradients[name]
        lhs=float((dose.detach()*y).sum())
        rhs=float((f.detach()*manual).sum())
        dot_scale=float(dose.detach().norm()*y.norm()+f.detach().norm()*manual.norm())
        weighted=manual*(volume/area)
        weighted_lhs=float(volume*(dose.detach()*y).sum())
        weighted_rhs=float(area*(f.detach()*weighted).sum())
        weighted_scale=float(volume*dose.detach().norm()*y.norm()+area*f.detach().norm()*weighted.norm())
        sensitivity_errors[name]=dict(
            manual_vs_autograd_relative_l2=relative(manual,auto),
            manual_vs_sparse_matrix_relative_l2=relative(manual,matrix_gradient),
            autograd_vs_sparse_matrix_relative_l2=relative(auto,matrix_gradient),
            manual_vs_autograd_max_absolute=float((manual-auto).abs().max()),
            manual_vs_sparse_matrix_max_absolute=float((manual-matrix_gradient).abs().max()),
            forward_dot_residual=abs(lhs-rhs)/max(dot_scale,1e-30),
            weighted_dot_residual=abs(weighted_lhs-weighted_rhs)/max(weighted_scale,1e-30),
            y_min=float(y.min()),y_max=float(y.max()),y_mean=float(y.mean()),
            y_positive_count=int((y>0).sum()),y_negative_count=int((y<0).sum()))

    previous={}
    cache=ROOT.parent/'TMR Transport'/'results'/'lab_6x'/'forward_cone_water.npz'
    if bev_size==64 and cache.exists():
        with np.load(cache) as saved:
            # Confirm the link to the previously reported complete dose volume.
            for key,value in [('fluence_vu',f.detach()),('q_rvu',model.q),
                              ('dose_surrogate_zyx',dose.detach()),('direct_reference_zyx',target)]:
                old=torch.from_numpy(saved[key])
                previous[key+'_max_absolute_difference']=float((value-old).abs().max())
                del old
        previous['source_file']=str(cache.relative_to(ROOT.parent))
        previous['matched']=bool(max(v for k,v in previous.items() if k.endswith('_difference'))<1e-12)

    matrix_forward_error=relative(matrix_forward,dose.detach().reshape(-1))
    tolerances=dict(three_way_relative_l2=1e-10,forward_relative_l2=1e-10,norm_scaled_dot=1e-12)
    per_sensitivity_passed={name:bool(
        max(sensitivity_errors[name][key] for key in (
            'manual_vs_autograd_relative_l2','manual_vs_sparse_matrix_relative_l2',
            'autograd_vs_sparse_matrix_relative_l2'))<tolerances['three_way_relative_l2']
        and max(sensitivity_errors[name]['forward_dot_residual'],
                sensitivity_errors[name]['weighted_dot_residual'])<tolerances['norm_scaled_dot'])
        for name in names}
    passed=bool(all(per_sensitivity_passed.values())
        and matrix_forward_error<tolerances['forward_relative_l2']
        and (not previous or previous['matched']))
    settings=dict(case='cone_water_full_grid',fluence='cone',patient_shape_zyx=list(model.patient_grid.shape_zyx),
        patient_edges_mm=[model.patient_grid.lower_xyz.tolist(),model.patient_grid.upper_xyz.tolist()],
        patient_spacing_xyz_mm=model.patient_grid.spacing_xyz.tolist(),
        bev_shape_rvu=list(model.bev_grid.shape_zyx),bev_edges_uv_mm=[-160,160],
        bev_spacing_uv_mm=model.bev_grid.spacing_xyz[:2].tolist(),radial_edges_mm=[700,1050],
        radial_spacing_mm=1.,density_max_midpoint_step_mm=.5,sad_mm=beam.sad_mm,rotation_deg=beam.rotation_deg,
        dtype='CPU float64',threads=torch.get_num_threads(),laboratory_input_metadata=metadata,
        purpose='Compare B_h^T y from independent implementations; no dose objective, target, or optimization loss is defined.',
        sensitivity_fields={name:dict(formula=sensitivity_formulas[name],
            metrics=sensitivity_errors[name],passed=per_sensitivity_passed[name]) for name in names},
        direct_forward_reference='Used only in the separate forward-profile comparison; not used to define either y.',
        cone_formula='max(1-sqrt(u^2+v^2)/(100*sqrt(2)),0) inside |u|,|v|<=100 mm, zero outside',
        matrix_shape=[dose.numel(),f.numel()],dense_matrix_gib=dose.numel()*f.numel()*8/1024**3,
        sparse_block_rows=block_rows,sparse_block_count=blocks,sparse_nonzero_count=count_nonzero,
        matrix_method='Explicit sparse row blocks of the full B_h; physical-coordinate weights times q; duplicates coalesced',
        matrix_forward_relative_l2=matrix_forward_error,tolerances=tolerances,
        previous_forward_comparison=previous,passed=passed,
        observed_seconds=dict(setup=setup_seconds,forward=forward_seconds,
            **timing,sparse_assembly_and_products=matrix_seconds,
            total=time.perf_counter()-started))
    (output/'results.json').write_text(json.dumps(settings,indent=2)+'\n')
    with (output/'verification.csv').open('w',newline='') as stream:
        csv_rows=[dict(case=name,**sensitivity_errors[name],passed=per_sensitivity_passed[name])
                  for name in names]
        writer=csv.DictWriter(stream,fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)

    mid=128
    depth=model.patient_grid.z-model.patient_grid.lower_xyz[2]
    lateral=int(torch.argmin((depth-100.).abs()))
    array_data=dict(fluence_vu=f.detach().numpy(),u_centers_mm=model.bev_grid.x.numpy(),
        v_centers_mm=model.bev_grid.y.numpy(),
        patient_x_mm=model.patient_grid.x.numpy(),depth_mm=depth.numpy(),
        dose_depth=dose.detach()[:,mid,mid].numpy(),continuous_depth=target[:,mid,mid].numpy(),
        dose_lateral=dose.detach()[lateral,mid,:].numpy(),continuous_lateral=target[lateral,mid,:].numpy(),
        dose_xz=dose.detach()[:,mid,:].numpy(),target_xz=target[:,mid,:].numpy(),
        matrix_forward_relative_l2=np.asarray(matrix_forward_error))
    for name in names:
        array_data[f'y_{name}_zyx']=sensitivities[name].numpy()
        array_data[f'y_{name}_central_xy']=sensitivities[name][mid].numpy()
        array_data[f'gradient_manual_{name}_vu']=gradients[name]['manual'].numpy()
        array_data[f'gradient_autograd_{name}_vu']=gradients[name]['autograd'].numpy()
        array_data[f'gradient_sparse_matrix_{name}_vu']=matrix_gradients[name].numpy()
        array_data[f'weighted_adjoint_{name}_vu']=(gradients[name]['manual']*(volume/area)).numpy()
    np.savez_compressed(output/'cone_gradient_arrays.npz',**array_data)
    plot_full_grid_cone(output,settings)
    report=['# Full-grid cone/water: discrete transpose verification','',
        'The primary experiment uses the same full patient grid, cone input, laboratory TMR table, '
        'BEV transport and resampling conventions as the earlier forward results.','',
        '## Configuration','',
        f'- Patient: 256 x 256 x 256 centers; 1-mm spacing; edges [-128,128) mm.',
        f'- BEV: {bev_size} x {bev_size} transverse centers over edges +/-160 mm; '
        f'{320/bev_size:g}-mm transverse spacing; 350 radial centers over 700--1050 mm at 1 mm.',
        '- Beam: SAD 850 mm, rotation 0 degrees; uniform water; density quadrature step <=0.5 mm.',
        '- Input: the existing cone formula, sampled at those BEV centers, with the original square aperture.',
        '- Response: unchanged laboratory 6X table, CPU float64, no dose/fluence maximum normalization.','',
        '## Sensitivity probes and backward comparisons','',
        'No dose-fitting objective or dose target is used to define y. Both patient-grid fields are prescribed independently: '
        '(1) constant y=1 at every patient center; and '
        '(2) the smooth signed field y=sin(2*pi*x/Lx)+0.5*cos(2*pi*y/Ly)-0.3*sin(2*pi*z/Lz). '
        'For each fixed field, compare manual T_h^T R_h^T y, the autograd VJP of the scalar pairing sum((B_h f)y), '
        'and explicit-matrix B_h^T y. The scalar pairing is only an autograd VJP probe, not a project loss or fluence-fitting objective. '
        'The previous direct same-surrogate calculation remains only in the separate forward-profile figure and does not enter y.','',
        '## Explicit matrix on the full grid','',
        f'B_h has shape {dose.numel()} x {f.numel()}. A dense float64 matrix would require '
        f'{settings["dense_matrix_gib"]:g} GiB. Instead, explicitly assemble at most eight neighbor '
        'contributions per patient row, multiply interpolation weights by q, assign fluence columns, '
        'coalesce duplicate columns, and use sparse matrix products one row block at a time. '
        'All patient rows and all fluence coefficients are included. This is not a reduced-grid matrix. '
        'Tiny unit-fluence column matrices independently test this sparse construction.','',
        '## Results','',
        f'- Sparse matrix B_h f versus forward relative L2: {matrix_forward_error:.6e}.','',
        '| Sensitivity y | Manual vs autograd rel. L2 | Manual vs explicit matrix rel. L2 | Autograd vs explicit matrix rel. L2 | Max abs. manual/autograd | Forward dot residual | Weighted dot residual | Pass |',
        '|---|---:|---:|---:|---:|---:|---:|---|']
    for name in names:
        e=sensitivity_errors[name]
        report.append(f'| {name} | {e["manual_vs_autograd_relative_l2"]:.6e} | '
            f'{e["manual_vs_sparse_matrix_relative_l2"]:.6e} | {e["autograd_vs_sparse_matrix_relative_l2"]:.6e} | '
            f'{e["manual_vs_autograd_max_absolute"]:.6e} | {e["forward_dot_residual"]:.6e} | '
            f'{e["weighted_dot_residual"]:.6e} | {"PASS" if per_sensitivity_passed[name] else "FAIL"} |')
    report += ['',f'Overall acceptance: **{"PASS" if passed else "FAIL"}**. '
        'Relative L2 differences are ||g1-g2||_2/||g2||_2. Dot residuals are norm-scaled. '
        'Tolerances are numerical implementation checks, not clinical criteria.','',
        '## Link to previous results','',json.dumps(previous,indent=2),'',
        'The baseline 64-grid forward is checked against the previously saved full cone/water arrays. '
        'For refinement sizes, the patient grid and physical cone remain fixed while the BEV changes.','',
        '## Files and reproduction','',
        '- `verification.csv` and `results.json`: errors, exact configuration, matrix dimensions, tolerances, and source metadata.',
        '- `cone_gradient_arrays.npz`: both y fields, all six gradient maps, and representative patient profiles/slices.',
        '- `gradient_comparison_constant_y.png`: three gradient maps and absolute differences for constant y=1.',
        '- `gradient_comparison_nonuniform_y.png`: three gradient maps and absolute differences for the signed nonuniform y.',
        '- `cone_forward_check.png`: matched near-axis depth-dose and lateral dose profiles.','',
        f'Run `python run_adjoint.py --bev-size {bev_size}` from the Discrete Adjoint folder. '
        'The old small fixtures remain under results/tiny solely as implementation checks. '
        'A weighted discrete vs independently sampled continuous-adjoint comparison remains separate.']
    (output/'REPORT.md').write_text('\n'.join(report)+'\n')
    print(json.dumps(sensitivity_errors,indent=2),flush=True)
    print(f'Full-grid cone result: passed={passed}; saved in {output}',flush=True)
    del model,dose,target,sensitivities,gradients,matrix_forward
    gc.collect()
    if not passed:
        raise RuntimeError(f'Full-grid cone transpose comparison failed; inspect {output}.')


def plot_full_grid_cone(output,settings):
    """Create English figures from the saved full-grid fluence-gradient arrays."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with np.load(output/'cone_gradient_arrays.npz') as data:
        extent=[-160,160,-160,160]
        for name,suffix,title_suffix in [('constant','constant_y','(a) Constant y = 1'),
                                         ('nonuniform_signed','nonuniform_y','(b) Nonuniform signed y')]:
            grads=[data[f'gradient_{method}_{name}_vu']
                   for method in ('manual','autograd','sparse_matrix')]
            limit=max(float(np.abs(g).max()) for g in grads)
            fig,axes=plt.subplots(2,3,figsize=(15,8),constrained_layout=True)
            for ax,g,title in zip(axes[0],grads,
                    ['Manual transpose','PyTorch autograd','Explicit matrix transpose']):
                im=ax.imshow(g,origin='lower',extent=extent,cmap='RdBu_r',vmin=-limit,vmax=limit)
                ax.set(title=title,xlabel='u (mm)',ylabel='v (mm)')
                fig.colorbar(im,ax=ax,label='Derivative with respect to fluence' if ax is axes[0,2] else None)
            for ax,other,title in [(axes[1,0],grads[1],'|Manual - autograd|'),
                                   (axes[1,1],grads[2],'|Manual - explicit matrix|')]:
                im=ax.imshow(np.abs(grads[0]-other),origin='lower',extent=extent,cmap='viridis')
                ax.set(title=title,xlabel='u (mm)',ylabel='v (mm)')
                fig.colorbar(im,ax=ax,label='Absolute difference')
            im=axes[1,2].imshow(data['fluence_vu'],origin='lower',extent=extent,cmap='magma')
            axes[1,2].set(title='Cone input',xlabel='u (mm)',ylabel='v (mm)')
            fig.colorbar(im,ax=axes[1,2],label='Relative fluence')
            fig.suptitle(title_suffix)
            fig.savefig(output/f'gradient_comparison_{suffix}.png',dpi=160)
            plt.close(fig)
        from PIL import Image
        figure_path = ROOT.parent/'Figures'/'Figure 3.png'
        with Image.open(output/'gradient_comparison_constant_y.png') as upper, \
             Image.open(output/'gradient_comparison_nonuniform_y.png') as lower:
            combined = Image.new('RGB', (max(upper.width, lower.width), upper.height + lower.height), 'white')
            combined.paste(upper.convert('RGB'), (0, 0))
            combined.paste(lower.convert('RGB'), (0, upper.height))
            combined.save(figure_path, dpi=(160, 160))
        obsolete=output/'gradient_comparison.png'
        if obsolete.exists():
            obsolete.unlink()
        fig,axes=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
        axes[0].plot(data['depth_mm'],data['dose_depth'],label='BEV-discretized Resampling')
        axes[0].plot(data['depth_mm'],data['continuous_depth'],'--',label='Continuous forward model')
        axes[0].set(title='Near-axis depth-dose: x = y = 0.5 mm',xlabel='Depth from entrance (mm)',ylabel='Relative dose surrogate')
        axes[1].plot(data['patient_x_mm'],data['dose_lateral'],label='BEV-discretized Resampling')
        axes[1].plot(data['patient_x_mm'],data['continuous_lateral'],'--',label='Continuous forward model')
        axes[1].set(title='Lateral profile: depth 99.5 mm, y = 0.5 mm',xlabel='Patient x (mm)',ylabel='Relative dose surrogate')
        for ax in axes:
            ax.legend(fontsize=9)
        fig.savefig(output/'cone_forward_check.png',dpi=160)
        plt.close(fig)


def write_overview():
    """Keep the public results entry point centered on the full-grid cone case."""
    output=ROOT/'results'
    lines=['# Discrete adjoint results','',
        'The primary experiment uses the existing full 256³ water phantom and cone input. '
        'It compares manual, autograd and explicit sparse transposes for constant and '
        'smooth signed nonuniform patient sensitivity fields. Small matrices are supplementary implementation checks.','']
    for n in (64,128,256):
        path=output/f'cone_water_bev{n}'/'results.json'
        if path.exists():
            result=json.loads(path.read_text())
            lines.append(f'- [Full-grid cone, BEV {n} x {n}](cone_water_bev{n}/REPORT.md): '
                         f'{"PASS" if result["passed"] else "FAIL"}.')
    if (output/'tiny'/'REPORT.md').exists():
        lines.append('- [Supplementary tiny basis-column matrix checks](tiny/REPORT.md).')
    lines+=['','[Combined regression test log](test_log.txt). '
            'Run `python run_adjoint.py` for the primary 64-grid cone experiment.']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')


def run_tests():
    """Run and record local adjoint plus 60 shared regression checks."""
    # Importing adjoint has made the shared transport/geometry modules available.
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(name)
        for name in ('test_geometry','test_transport','test_adjoint'))
    stream=io.StringIO()
    outcome=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    text=stream.getvalue()
    output=ROOT/'results'
    output.mkdir(parents=True,exist_ok=True)
    (output/'test_log.txt').write_text(text)
    print(text,end='')
    if not outcome.wasSuccessful():
        raise SystemExit(1)
    return outcome.testsRun


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test-only',action='store_true',help='Run regression checks without regenerating numerical tables.')
    parser.add_argument('--experiment',choices=('cone','tiny','all'),default='cone',help='Default: full-grid cone/water; tiny: supplementary matrix fixtures; all: both.')
    parser.add_argument('--bev-size',type=int,choices=(64,128,256),default=64,help='Use the same existing BEV sampling sizes; patient grid stays 256^3.')
    parser.add_argument('--block-rows',type=int,default=100_000,help='Sparse matrix rows stored at once; does not change sampling.')
    args=parser.parse_args()
    run_tests()
    if not args.test_only:
        if args.experiment in ('cone','all'):
            run_full_grid_cone_experiment(args.bev_size,args.block_rows)
        if args.experiment in ('tiny','all'):
            run_discrete_adjoint_experiment()
        write_overview()


if __name__ == '__main__':
    main()
