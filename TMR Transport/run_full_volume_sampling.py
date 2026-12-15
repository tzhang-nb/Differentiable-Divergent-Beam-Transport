"""Full-PVCS sampling study for Table 3. Run with Python from any directory.

Build the same transported BEV field in strips to limit memory, then apply
the same trilinear resampling on patient-grid slabs. The reference is the
direct evaluation of the same surrogate at all patient voxel centers.
"""
from pathlib import Path
import csv
import time

import torch

from run_transport import (bev_grid, DATA, OUT, DTYPE, Beam, make_phantom,
    patient_grid, load_lab_tmr, accumulate_depth, water_depth_reference,
    cone_fluence, radially_modulated_fluence, PHANTOM_SIDE_MM, VOXEL_SPACING_MM)


def main():
    torch.set_num_threads(4)
    table, _ = load_lab_tmr(DATA)
    beam = Beam()
    phantom = make_phantom(side_mm=PHANTOM_SIDE_MM, spacing_mm=VOXEL_SPACING_MM)
    patient = patient_grid(phantom)
    maps = {'cone': cone_fluence, 'radially_modulated': radially_modulated_fluence}
    settings = [('BEV', 64, 1.), ('BEV', 128, 1.), ('BEV', 256, 1.),
                ('radial', 128, 7.), ('radial', 128, 3.5), ('radial', 128, 1.)]
    rows = []
    for axis, n, dr in settings:
        start = time.perf_counter()
        grid = bev_grid(n, dr)
        fields = {name: torch.empty(grid.shape_zyx, dtype=DTYPE) for name in maps}
        # Each ray is independent, so strips preserve the original transport.
        for first in range(0, n, 8):
            last = min(first+8, n)
            v,u = torch.meshgrid(grid.y[first:last], grid.x, indexing='ij')
            r = grid.z[:,None,None].expand(-1,len(v),n)
            points = beam.forward(u[None],v[None],r)
            depth = accumulate_depth(beam,phantom,u,v,r,grid.lower_xyz[2],.5)
            q = beam.geometric_factor(u[None],v[None],r)*table(depth)*patient.inside(points)
            for name, fn in maps.items():
                fields[name][:,first:last,:] = q*fn(u,v)[None]
        del points, depth, q
        totals = {name: [0., 0., 0.] for name in maps}
        for first in range(0,len(patient.z),4):
            z,y,x = torch.meshgrid(patient.z[first:first+4],patient.y,patient.x,indexing='ij')
            points = torch.stack((x,y,z),dim=-1)
            uv = beam.inverse(points)
            ref_depth = water_depth_reference(beam,phantom,points)
            base = beam.geometric_factor(*uv.unbind(-1))*table(ref_depth)*grid.inside(uv)
            for name, fn in maps.items():
                ref = base*fn(uv[...,0],uv[...,1])
                actual = grid.sample(fields[name],uv,padding_mode='zeros')
                diff = actual-ref
                totals[name][0] += float(torch.sum(diff.square()))
                totals[name][1] += float(torch.sum(ref.square()))
                totals[name][2] = max(totals[name][2],float(diff.abs().max()))
        for name, (err,denom,maximum) in totals.items():
            rows.append(dict(fluence_map=name,varied_axis=axis,bev_samples_per_axis=n,
                radial_step_mm=dr,max_abs_error=maximum,relative_l2_error=(err/denom)**.5))
        del fields
        print(f'{axis} {n}x{n} dr={dr:g}: {time.perf_counter()-start:.1f}s; '+
              ', '.join(f'{k}={100*(v[0]/v[1])**.5:.4f}%' for k,v in totals.items()),flush=True)
        # Checkpoint after each setting.
        with (OUT/'forward_refinement_64_128_256.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader();writer.writerows(rows)


if __name__ == '__main__':
    main()
