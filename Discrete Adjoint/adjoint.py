"""Discrete backward operators for the shared laboratory-TMR forward model.

Reading order: sample_transpose -> AdjointModel.resample_transpose ->
transport_transpose -> backward_manual -> weighted_adjoint -> explicit_matrix.

The sibling TMR Transport folder owns the forward, geometry conventions,
and TMR importer. This module reuses that exact forward rather than copying it.
Geometry and density are fixed; all calculations use CPU float64.
"""
from pathlib import Path
import math
import sys
import torch

FORWARD_DIR = Path(__file__).resolve().parents[1] / 'TMR Transport'
if str(FORWARD_DIR) not in sys.path:
    sys.path.insert(0, str(FORWARD_DIR))
from transport import ForwardModel, UniformGrid, DTYPE, Beam, make_phantom, load_lab_tmr


def sample_transpose(grid, sensitivities, points, chunk_size=200_000):
    """Transpose the zero-padded sample() gather using eight-corner scatter-add.

    This routine is derived independently of PyTorch autograd. It implements
    only the zero-padding rule used by R, including its half-open physical
    support mask. It is NOT a reverse-direction interpolation. Each query
    sends its sensitivity back to the same neighboring center samples that
    contributed to the forward value. Repeated neighbors must accumulate.

    The normalized-coordinate round trip mirrors align_corners=False in
    the forward grid_sample call. Geometry is fixed: derivatives with
    respect to the query coordinates are outside this routine's scope.
    """
    points = torch.as_tensor(points, dtype=DTYPE, device='cpu')
    normalized = grid.normalized(points)  # Also validate finite xyz vectors.
    if (tuple(sensitivities.shape) != tuple(points.shape[:-1])
            or sensitivities.dtype != DTYPE or sensitivities.device.type != 'cpu'):
        raise ValueError('Expected CPU float64 sensitivities matching the query shape.')
    if chunk_size < 1:
        raise ValueError('Positive chunk size required.')
    nz, ny, nx = grid.shape_zyx
    sizes = torch.tensor([nx, ny, nz], dtype=DTYPE)
    output = sensitivities.new_zeros(nz * ny * nx)
    flat_points = points.reshape(-1, 3)
    flat_normalized = normalized.reshape(-1, 3)
    flat_y = sensitivities.reshape(-1)
    for start in range(0, len(flat_y), chunk_size):
        stop = start + chunk_size
        # Map normalized xyz coordinates to fractional center indices.
        index = ((flat_normalized[start:stop] + 1) * sizes - 1) / 2
        base = torch.floor(index).to(torch.long)
        fraction = index - base
        inside = grid.inside(flat_points[start:stop])
        y = flat_y[start:stop]
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    corner = base + base.new_tensor([dx, dy, dz])
                    ix, iy, iz = corner.unbind(-1)
                    valid = (inside & (ix >= 0) & (ix < nx)
                             & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < nz))
                    # Invalid neighbors represent the zero exterior. Do not
                    # renormalize the remaining weights near a grid edge.
                    weight = ((fraction[:, 0] if dx else 1-fraction[:, 0])
                              * (fraction[:, 1] if dy else 1-fraction[:, 1])
                              * (fraction[:, 2] if dz else 1-fraction[:, 2]))
                    linear = (iz[valid] * ny + iy[valid]) * nx + ix[valid]
                    output.scatter_add_(0, linear, (y * weight)[valid])
    return output.reshape(grid.shape_zyx)


class AdjointModel(ForwardModel):
    """Extend the shared forward with its manually implemented array transpose.

        Inherited forward() still uses ordinary PyTorch grid_sample. Autograd is
        therefore an independent reference, not a call to backward_manual().
        """
    def resample_transpose(self, patient_sensitivities):
        """Apply R_h^T: scatter patient sensitivities to the BEV grid."""
        if tuple(patient_sensitivities.shape) != self.patient_grid.shape_zyx:
            raise ValueError('Patient sensitivities must match the patient grid.')
        return sample_transpose(self.bev_grid, patient_sensitivities, self.patient_bev)

    def transport_transpose(self, bev_sensitivities):
        """Apply T_h^T: multiply by fixed q, then sum over radial centers.

        There is no radial quadrature factor here: this is the ordinary array
        transpose of (T_h f)[k,v,u] = q[k,v,u] * f[v,u].
        """
        if (tuple(bev_sensitivities.shape) != self.bev_grid.shape_zyx
                or bev_sensitivities.dtype != DTYPE or bev_sensitivities.device.type != 'cpu'):
            raise ValueError('Expected CPU float64 sensitivities on the BEV grid.')
        return (self.q * bev_sensitivities).sum(dim=0)

    def backward_manual(self, patient_sensitivities):
        """Return the Euclidean VJP B_h^T y = T_h^T R_h^T y.

        The input may be a signed test field or the derivative of a specified
        objective with respect to dose entries. No area/volume weights are
        inserted implicitly. The reference autograd path remains the ordinary
        forward() implementation; no custom autograd.Function is installed.
        """
        return self.transport_transpose(self.resample_transpose(patient_sensitivities))

    def weighted_adjoint(self, patient_field):
        """Apply M_f^{-1} B_h^T M_D for uniform center-cell quadrature.

        M_D = dx*dy*dz I and M_f = du*dv I. patient_field contains field
        samples, not a dose gradient that already includes volume weights.
        This algebraic weighted adjoint is not the independently sampled
        continuous ray integral and need not equal it at finite resolution.
        """
        volume = self.patient_grid.spacing_xyz.prod()
        area = self.bev_grid.spacing_xyz[:2].prod()
        return self.backward_manual(patient_field) * (volume / area)

    def explicit_matrix(self, max_entries=1_000_000):
        """Build B_h column by column from unit fluences, for tiny checks only.

        Flattening uses contiguous [v,u] and [z,y,x] order (last axis varies
        fastest). Avoid allocating a dense matrix on production-sized grids.
        """
        columns = math.prod(self.fluence_shape)
        rows = math.prod(self.patient_grid.shape_zyx)
        if rows * columns > max_entries:
            raise ValueError('Explicit B_h exceeds the tiny-case entry limit.')
        matrix = torch.empty((rows, columns), dtype=DTYPE)
        with torch.no_grad():
            for j in range(columns):
                basis = torch.zeros(self.fluence_shape, dtype=DTYPE)
                basis.reshape(-1)[j] = 1
                matrix[:, j] = self.forward(basis).reshape(-1)
        return matrix

    def explicit_sparse_blocks(self, block_rows=100_000):
        """Yield (first_row, sparse B block) on the SAME full patient/BEV grids.

        Each output row has at most eight BEV-neighbor contributions. The
        radial index is eliminated by multiplying the interpolation weight
        by q and assigning it to the corresponding (v,u) fluence column.
        Duplicate columns in a row (from two radial neighbors) are coalesced.
        These are explicit matrix coefficients, not calls to a backward or
        autograd routine. Rows are flattened in [z,y,x] order.

        Only a block is stored at a time. Column-by-column explicit_matrix()
        remains an independent tiny-case reference for this construction.
        Fractions are computed from physical centers rather than copying
        the manual scatter's normalized-coordinate implementation.
        """
        if not isinstance(block_rows, int) or block_rows < 1:
            raise ValueError('block_rows must be a positive integer.')
        grid = self.bev_grid
        nr, nv, nu = grid.shape_zyx
        points = self.patient_bev.reshape(-1, 3)
        q = self.q.reshape(-1)
        size = points.new_tensor([nu, nv, nr])
        for first in range(0, len(points), block_rows):
            physical = points[first:first+block_rows]
            # Physical lower edges lie half a spacing before the first center.
            index = (physical-grid.lower_xyz)/grid.spacing_xyz-.5
            base = torch.floor(index).to(torch.long)
            fraction = index-base
            inside = grid.inside(physical)
            row = torch.arange(len(physical), dtype=torch.long)
            row_parts, column_parts, value_parts = [], [], []
            for dr in (0, 1):
                for dv in (0, 1):
                    for du in (0, 1):
                        corner = base + base.new_tensor([du, dv, dr])
                        valid = inside & ((corner >= 0) & (corner < size)).all(-1)
                        iu, iv, ir = corner[valid].unbind(-1)
                        weight = ((fraction[:, 0] if du else 1-fraction[:, 0])
                                  * (fraction[:, 1] if dv else 1-fraction[:, 1])
                                  * (fraction[:, 2] if dr else 1-fraction[:, 2]))
                        coefficient = weight[valid]*q[(ir*nv+iv)*nu+iu]
                        nonzero = coefficient != 0
                        row_parts.append(row[valid][nonzero])
                        column_parts.append((iv*nu+iu)[nonzero])
                        value_parts.append(coefficient[nonzero])
            indices = torch.stack([torch.cat(row_parts), torch.cat(column_parts)])
            values = torch.cat(value_parts)
            block = torch.sparse_coo_tensor(indices, values,
                size=(len(physical), nv*nu), dtype=DTYPE, check_invariants=True).coalesce()
            yield first, block
