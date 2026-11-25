"""TMR transport model: laboratory table, geometry sampling, and layered phantom.

Reading order: TMRTable/load_lab_tmr -> UniformGrid -> depth integration ->
ForwardModel -> reference functions -> layered phantom -> input fluence maps.
This file owns the shared forward model. Discrete backward operators are
implemented separately in ../Discrete Adjoint/adjoint.py.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
import csv
import hashlib
import math
import sys
import numpy as np
import torch
import torch.nn.functional as F

GEOMETRY_DIR = Path(__file__).resolve().parents[1] / 'Geometry'
if str(GEOMETRY_DIR) not in sys.path:
    sys.path.insert(0, str(GEOMETRY_DIR))
from geometry import Beam, Phantom, make_phantom, DTYPE

# Laboratory response table and original-data decoding.
DTYPE = torch.float64


# Table arithmetic: no measurement-specific assumptions are introduced here.
@dataclass
class TMRTable:
    """A 1D depth table; the actual transport model uses its linear interpolant."""
    depth_mm: torch.Tensor
    values: torch.Tensor
    provenance: str = 'unspecified depth-response table'

    def __post_init__(self):
        """Validate the table and disallow ambiguous ordering or invalid values."""
        self.depth_mm=torch.as_tensor(self.depth_mm,dtype=DTYPE,device='cpu')
        self.values=torch.as_tensor(self.values,dtype=DTYPE,device='cpu')
        if self.depth_mm.ndim!=1 or self.values.shape!=self.depth_mm.shape or len(self.depth_mm)<2:
            raise ValueError('Expected matching 1D depth and response arrays.')
        if not torch.isfinite(self.depth_mm).all() or not torch.isfinite(self.values).all():
            raise ValueError('TMR table must be finite.')
        if torch.any(self.depth_mm[1:]<=self.depth_mm[:-1]) or self.depth_mm[0]<0 or torch.any(self.values<0):
            raise ValueError('Depths must increase, be nonnegative, and have nonnegative responses.')

    def __call__(self, depth_mm):
        """Linear interpolation, with ERROR on any out-of-range query.

        No silent extrapolation, clipping, or maximum-dose renormalization.
        Table nodes are reproduced up to floating-point arithmetic. Search
        indices are discrete; interpolation is linear within each interval.
        """
        d=torch.as_tensor(depth_mm,dtype=DTYPE,device='cpu')
        if not torch.isfinite(d).all() or torch.any(d<self.depth_mm[0]) or torch.any(d>self.depth_mm[-1]):
            raise ValueError('Depth is outside the declared depth-response table range.')
        index=torch.searchsorted(self.depth_mm,d.contiguous(),right=True)-1
        index=index.clamp(0,len(self.depth_mm)-2)
        fraction=(d-self.depth_mm[index])/(self.depth_mm[index+1]-self.depth_mm[index])
        return self.values[index]+fraction*(self.values[index+1]-self.values[index])

    def integral(self, depth_mm):
        """Exact integral of this table's piecewise-linear interpolant from depth[0].

        This is an independent check for radial quadrature in uniform water;
        it integrates the tabulated response without assuming an analytic generator.
        """
        d=torch.as_tensor(depth_mm,dtype=DTYPE,device='cpu')
        self(d)  # Reuse strict query-domain validation.
        lengths=self.depth_mm[1:]-self.depth_mm[:-1]
        areas=(self.values[1:]+self.values[:-1])*lengths/2
        cumulative=torch.cat([torch.zeros(1,dtype=DTYPE),areas.cumsum(0)])
        index=(torch.searchsorted(self.depth_mm,d.contiguous(),right=True)-1).clamp(0,len(self.depth_mm)-2)
        delta=d-self.depth_mm[index]
        slope=(self.values[index+1]-self.values[index])/lengths[index]
        return cumulative[index]+self.values[index]*delta+slope*delta*delta/2

    def save_csv(self,path):
        """Write depth in mm and response on its original numerical scale."""
        path=Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('w',newline='') as stream:
            writer=csv.writer(stream)
            writer.writerow(['water_equivalent_depth_mm','relative_response'])
            writer.writerows(zip(self.depth_mm.tolist(),self.values.tolist()))

    @classmethod
    def load_csv(cls,path):
        """Load a decoded depth-response CSV without inventing provenance."""
        with Path(path).open() as stream:
            rows=list(csv.DictReader(stream))
        return cls([float(row['water_equivalent_depth_mm']) for row in rows],
                   [float(row['relative_response']) for row in rows])


# Laboratory input: source-file decoding, unit conversion, and provenance.
DEFAULT_DATA = Path(__file__).resolve().parent / 'data'
STEM = 'TPRTable10x10_bg0'


def load_lab_tmr(folder=DEFAULT_DATA):
    """Return the original values as a float64 table plus provenance metadata.

    This importer supports the observed single-channel file pair only.
    Decode float32 little-endian, interpret x_i=start+i*spacing as depth in
    cm, then convert to mm. No half-cell shift, smoothing, zero replacement,
    extrapolation, or normalization is introduced. These coordinate/byte-order
    interpretations are explicit assumptions pending the lab's confirmation.
    """
    folder = Path(folder)
    header_path = folder / f'{STEM}.header'
    image_path = folder / f'{STEM}.img'
    header_bytes = header_path.read_bytes()
    image_bytes = image_path.read_bytes()
    header = {}
    for line in header_bytes.decode().splitlines():
        if '=' in line:
            key, value = line.split('=', 1)
            header[key.strip()] = value.strip()
    if (header['data_type'] != 'single' or int(header['bytes_pix']) != 4
            or int(header['byte_order']) != 0):
        raise ValueError('Unsupported binary layout; inspect the source header.')
    if int(header['y_dim']) != 1 or int(header['z_dim']) != 1:
        raise ValueError('Expected a one-dimensional response table.')
    if header['LinearMeasureUnit'] != 'cm' or int(header['reverseX']) != 0:
        raise ValueError('Expected unreversed x coordinates with cm units.')
    count = int(header['x_dim'])
    step_cm = float(header['x_pixdim'])
    start_cm = float(header['x_start'])
    if len(image_bytes) != count * 4 or count < 2 or step_cm <= 0:
        raise ValueError('Invalid dimensions, spacing, or binary payload size.')
    values = np.frombuffer(image_bytes, dtype='<f4').astype(np.float64)
    depths_mm = 10 * (start_cm + np.arange(count) * step_cm)
    table = TMRTable(depths_mm, values,
                     provenance='lab-provided table; identified as 6X TMR by the user')
    peak = int(torch.argmax(table.values))
    metadata = dict(
        source='lab_6x', provenance=table.provenance,
        source_files=[f'data/{STEM}.header', f'data/{STEM}.img'],
        source_sha256={f'{STEM}.header': hashlib.sha256(header_bytes).hexdigest(),
                       f'{STEM}.img': hashlib.sha256(image_bytes).hexdigest()},
        header_fields=header, binary_interpretation='little-endian float32; byte_order=0',
        calculation_dtype='CPU float64; original float32 values preserved',
        depth_coordinate_assumption='d_i = 10*(x_start + i*x_pixdim) mm; no half-cell shift',
        depth_use='table depth interpreted as water-equivalent depth in the surrogate',
        depth_range_mm=[float(depths_mm[0]), float(depths_mm[-1])],
        table_step_mm=step_cm*10, node_count=count,
        sampled_maximum_depth_mm=float(table.depth_mm[peak]),
        sampled_maximum_response=float(table.values[peak]),
        first_value=float(table.values[0]), first_value_policy='retain the stored zero; interpolate linearly to the next node',
        normalization='original scale retained; no peak normalization',
        interpolation='piecewise linear between original 2-mm nodes; no smoothing or fitting',
        out_of_range='raise ValueError; no clipping or extrapolation',
        beam_quality_user_identification='6X; absent from the header',
        field_size_filename_hint='10x10; dimensions/units and measurement conditions unconfirmed',
        unresolved=['normalization reference and dose scale', 'meaning of the first zero',
                    'depth-node coordinate convention and byte_order mapping',
                    'TMR/TPR export convention, measurement conditions, and field size'],
        dose_scale='relative surrogate output; no Gy calibration established')
    return table, metadata


# Grid sampling, transport, and independent references.
# Grid sampling: physical centers, normalized coordinates, and interpolation.
@dataclass
class UniformGrid:
    """A cell-centered regular grid with axes x/y/z and storage order z/y/x."""
    x: torch.Tensor
    y: torch.Tensor
    z: torch.Tensor

    def __post_init__(self):
        """Validate finite, strictly increasing, uniformly spaced axes."""
        for name in ('x', 'y', 'z'):
            axis = torch.as_tensor(getattr(self, name), dtype=DTYPE, device='cpu')
            if axis.ndim != 1 or axis.numel() < 2 or not torch.isfinite(axis).all():
                raise ValueError('Each grid axis must have at least two finite centers.')
            step = axis[1:] - axis[:-1]
            if not torch.all(step > 0) or not torch.allclose(step, step[0].expand_as(step), atol=1e-10, rtol=1e-10):
                raise ValueError('Grid axes must be strictly increasing and uniform.')
            setattr(self, name, axis)

    @classmethod
    def cell_centered(cls, lower_xyz, upper_xyz, shape_zyx):
        """Create center coordinates from physical edges and (Nz,Ny,Nx)."""
        axes = []
        for lo, hi, n in zip(lower_xyz, upper_xyz, shape_zyx[::-1]):
            if n < 2 or hi <= lo:
                raise ValueError('Positive extent and at least two cells per axis required.')
            axes.append(float(lo) + (torch.arange(n, dtype=DTYPE) + .5) * (float(hi)-float(lo))/n)
        return cls(*axes)

    @property
    def spacing_xyz(self):
        """Return positive physical sampling increments in xyz order."""
        return torch.stack([a[1]-a[0] for a in (self.x, self.y, self.z)])

    @property
    def lower_xyz(self):
        """Return physical lower edges, half a cell below the first centers."""
        return torch.stack([a[0] for a in (self.x,self.y,self.z)]) - self.spacing_xyz/2

    @property
    def upper_xyz(self):
        """Return physical upper edges, half a cell above the last centers."""
        return torch.stack([a[-1] for a in (self.x,self.y,self.z)]) + self.spacing_xyz/2

    @property
    def shape_zyx(self):
        """Storage shape: depth, height, width."""
        return (len(self.z),len(self.y),len(self.x))

    def points(self):
        """Return world/BEV coordinate vectors with shape [Nz,Ny,Nx,3]."""
        zz, yy, xx = torch.meshgrid(self.z,self.y,self.x,indexing='ij')
        return torch.stack([xx,yy,zz],dim=-1)

    def normalized(self, points):
        """Convert physical xyz to grid_sample coordinates, align_corners=False.

        g = 2*(x-lower_edge)/(upper_edge-lower_edge)-1. Therefore +/-1 denote
        the outer CELL EDGES, not the first/last sample centers.
        """
        points = torch.as_tensor(points,dtype=DTYPE,device='cpu')
        if points.ndim < 1 or points.shape[-1] != 3 or not torch.isfinite(points).all():
            raise ValueError('Expected finite coordinate vectors with final dimension 3.')
        return 2*(points-self.lower_xyz)/(self.upper_xyz-self.lower_xyz)-1

    def inside(self, points):
        """Physical support is half-open [lower,upper) on every axis."""
        return ((points >= self.lower_xyz) & (points < self.upper_xyz)).all(dim=-1)

    def sample(self, values, points, padding_mode='zeros', chunk_size=200_000):
        """Trilinearly gather values at physical coordinates, with zero exterior.

        values is [Nz,Ny,Nx]; points is [...,3]. Padding='border' continues the
        outer center values only INSIDE the physical box. Padding='zeros' uses
        a zero-extended center interpolant. An explicit mask makes both outputs
        exactly zero outside the declared physical support. Gradients with
        respect to values are retained; these are ordinary PyTorch operations.
        """
        if tuple(values.shape) != self.shape_zyx or values.dtype != DTYPE or values.device.type != 'cpu':
            raise ValueError('Expected CPU float64 values matching the grid shape.')
        if padding_mode not in ('zeros','border') or chunk_size < 1:
            raise ValueError('Unsupported padding mode or chunk size.')
        points = torch.as_tensor(points,dtype=DTYPE,device='cpu')
        normalized = self.normalized(points)
        flat = normalized.reshape(-1,3)
        if len(flat) == 0:
            return values.new_empty(points.shape[:-1])
        parts=[]
        for chunk in flat.split(chunk_size):
            # 5D input [N,C,D,H,W], query vectors [x,y,z]. The output's three
            # spatial dimensions only organize query points; they need not
            # reproduce the input grid layout.
            result=F.grid_sample(values[None,None],chunk.reshape(1,-1,1,1,3),
                                 mode='bilinear',padding_mode=padding_mode,align_corners=False)
            parts.append(result.reshape(-1))
        sampled=torch.cat(parts).reshape(points.shape[:-1])
        return sampled*self.inside(points).to(values.dtype)



# Ray transport: density integration, T, R, and the independent adjoint integral.

def patient_grid(phantom):
    """Build a center-sampled Cartesian grid from the existing Phantom object."""
    return UniformGrid.cell_centered(phantom.lower_xyz.tolist(),phantom.upper_xyz.tolist(),
                                    tuple(phantom.rho_rel.shape))


def density_at(phantom,points):
    """Trilinear density reconstruction, with explicit physical body support.

    Border extension inside the cell box preserves uniform water all the way
    to its physical boundary. Outside the half-open box, density is exactly
    zero. In the slab, this reconstructs linear ramps between unlike voxel
    center values; it is different from the week-1 piecewise-constant field.
    """
    return patient_grid(phantom).sample(phantom.rho_rel,points,padding_mode='border')


def ray_intervals(beam,u,v,phantom):
    """Vectorized counterpart of week-1 ray_box_interval; distances are mm.

    Returns direction [...,3], entry [...], exit [...], and a Boolean hit mask.
    Nonintersecting rays receive finite placeholder distances (zero); callers
    always mask their contributions. A tangency has no positive-length path.
    """
    direction,_=beam.ray(u,v)
    parallel=direction.abs()<1e-14
    safe=torch.where(parallel,torch.ones_like(direction),direction)
    lo=(phantom.lower_xyz-beam.source)/safe
    hi=(phantom.upper_xyz-beam.source)/safe
    near=torch.where(parallel,torch.full_like(lo,-math.inf),torch.minimum(lo,hi))
    far=torch.where(parallel,torch.full_like(hi,math.inf),torch.maximum(lo,hi))
    parallel_miss=(parallel & ((beam.source<phantom.lower_xyz)|(beam.source>phantom.upper_xyz))).any(-1)
    entry=near.amax(-1).clamp_min(0)
    exit=far.amin(-1)
    hit=(exit>entry)&~parallel_miss
    return direction,torch.where(hit,entry,0.),torch.where(hit,exit,0.),hit


def accumulate_depth(beam,phantom,u,v,r_targets,start_distance,max_step_mm=0.5):
    """Accumulate density to every target distance using clipped midpoint cells.

    u/v have ray-grid shape [Nv,Nu]; r_targets has [K,Nv,Nu], nondecreasing
    along K, and start_distance is a scalar/ray array BEFORE entry. The first
    interval ends at the first target, so the half interval to a cell center
    is included explicitly. Each interval is clipped to [entry,exit] before
    subdivision; actual density quadrature steps never exceed max_step_mm.
    This computation is preprocessing: fixed density/geometry do not need AD.
    """
    if not math.isfinite(max_step_mm) or max_step_mm<=0:
        raise ValueError('Positive finite integration step required.')
    r=torch.as_tensor(r_targets,dtype=DTYPE,device='cpu')
    if r.ndim!=3 or r.shape[1:]!=u.shape or u.shape!=v.shape or not torch.isfinite(r).all():
        raise ValueError('Expected finite target distances [K,Nv,Nu].')
    if r.shape[0]<1 or torch.any(r[1:]<r[:-1]):
        raise ValueError('Radial target distances must be nondecreasing.')
    direction,entry,exit,hit=ray_intervals(beam,u,v,phantom)
    start=torch.broadcast_to(torch.as_tensor(start_distance,dtype=DTYPE),u.shape)
    if torch.any(start>r[0]) or torch.any(hit & (start>entry+1e-10)):
        raise ValueError('Integration must start no later than entry and the first target.')
    previous=torch.cat([start[None],r[:-1]],dim=0)
    left=torch.maximum(previous,entry[None])
    right=torch.minimum(r,exit[None])
    lengths=(right-left).clamp_min(0)*hit[None]
    subdivisions=max(1,math.ceil(float(lengths.max())/max_step_mm))
    integral=torch.zeros_like(r)
    grid=patient_grid(phantom)
    for sub in range(subdivisions):
        midpoint=left+(sub+0.5)*lengths/subdivisions
        points=beam.source+midpoint[...,None]*direction[None]
        rho=grid.sample(phantom.rho_rel,points,padding_mode='border')
        integral=integral+rho*lengths/subdivisions
    return integral.cumsum(dim=0)


class ForwardModel:
    """Precomputed ray transport T followed by trilinear patient resampling R.

    BEV fields are [radial,v,u], fluence is [v,u], patient fields are [z,y,x].
    q = a*c(depth) is zero outside the phantom. R uses zero padding plus finite
    BEV support. Fluence entries are amplitudes, not area-integrated values.
    No normalization by the computed maximum is performed.
    """
    def __init__(self,beam,phantom,table,bev_grid,integration_step_mm=0.5):
        """Cache fixed physical coordinates, cumulative depths, q, and R queries."""
        if not isinstance(table,TMRTable):
            raise ValueError('A declared depth-response table is required.')
        if bev_grid.lower_xyz[2]<=0:
            raise ValueError('The radial support must exclude the source singularity.')
        self.beam,self.phantom,self.table,self.bev_grid=beam,phantom,table,bev_grid
        self.integration_step_mm=integration_step_mm
        self.patient_grid=patient_grid(phantom)
        self.coords=bev_grid.points()  # final vector components [u,v,r]
        self.u,self.v=self.coords[0,...,0],self.coords[0,...,1]
        self.r=self.coords[...,2]
        self.direction,self.entry,self.exit,self.hit=ray_intervals(beam,self.u,self.v,phantom)
        # All intersections for active rays must fit within the radial edge box.
        if torch.any(self.hit & ((self.entry<bev_grid.lower_xyz[2]) | (self.exit>bev_grid.upper_xyz[2]))):
            raise ValueError('Radial support must cover every active ray intersection.')
        self.points=beam.forward(self.coords[...,0],self.coords[...,1],self.r)
        self.depth=accumulate_depth(beam,phantom,self.u,self.v,self.r,bev_grid.lower_xyz[2],integration_step_mm).detach()
        self.c_depth=table(self.depth).detach()
        self.inside=self.patient_grid.inside(self.points)
        self.a=beam.geometric_factor(self.coords[...,0],self.coords[...,1],self.r).detach()
        self.q=(self.a*self.c_depth*self.inside).detach()
        # inverse() returns [u,v,r], exactly the sampling-vector order expected
        # for a source volume stored as [radial,v,u].
        self.patient_points=self.patient_grid.points()
        self.patient_bev=beam.inverse(self.patient_points).detach()

    @property
    def fluence_shape(self):
        """The 2D input grid stores rows v, columns u."""
        return (len(self.bev_grid.y),len(self.bev_grid.x))

    def transport(self,fluence):
        """Apply T: broadcast the fluence across radial samples and multiply q."""
        if tuple(fluence.shape)!=self.fluence_shape or fluence.dtype!=DTYPE or fluence.device.type!='cpu':
            raise ValueError('Expected CPU float64 fluence in [v,u] order.')
        return self.q*fluence[None]

    def resample(self,bev_values):
        """Apply R: trilinearly gather the BEV field at patient-grid locations."""
        return self.bev_grid.sample(bev_values,self.patient_bev,padding_mode='zeros')

    def forward(self,fluence):
        """Apply the complete fixed linear map B_h=R_h T_h to fluence."""
        return self.resample(self.transport(fluence))






    def direct_reference(self,fluence_function,depth_function):
        """Evaluate the SAME surrogate directly at patient points, bypassing R.

        The user supplies an analytic continuous fluence and an independently
        known water-equivalent depth. This reference assesses discretization,
        not physical dose accuracy. It uses the table interpolant, rather than
        substituting a different depth-response model for the laboratory table.
        """
        uv=self.patient_bev
        depth=depth_function(self.patient_points,uv)
        value=(self.beam.geometric_factor(uv[...,0],uv[...,1],uv[...,2])*
               self.table(depth)*fluence_function(uv[...,0],uv[...,1]))
        return value*self.bev_grid.inside(uv)


def sampled_continuous_adjoint(beam,phantom,table,u,v,y,radial_step_mm=0.5,density_step_mm=0.25):
    """Independently discretize integral c(depth)*y(P) dr on each ray.

    Patient input y contains FIELD SAMPLES, not a loss gradient already weighted
    by cell volumes. y is reconstructed by border-extended trilinear sampling
    inside the patient box, with zero exterior. The integration uses separate
    midpoint nodes fitted between each ray's exact entry/exit. It does not call
    the forward resampling R, its transpose, or autograd. The output is sampled
    on the supplied u/v grid. Comparing it to the sibling Discrete Adjoint weighted operator is a separate
    controlled-study task; finite-grid equality is not asserted.
    """
    if radial_step_mm<=0 or not math.isfinite(radial_step_mm):
        raise ValueError('Positive finite radial step required.')
    grid=patient_grid(phantom)
    if tuple(y.shape)!=grid.shape_zyx:
        raise ValueError('Patient field shape must match the phantom.')
    direction,entry,exit,hit=ray_intervals(beam,u,v,phantom)
    length=(exit-entry)*hit
    count=max(1,math.ceil(float(length.max())/radial_step_mm))
    weights=length/count
    r=entry[None]+(torch.arange(count,dtype=DTYPE)[:,None,None]+.5)*weights[None]
    # Missed rays use a benign positive coordinate; their weights are zero.
    r=torch.where(hit[None],r,torch.ones_like(r))
    depth=accumulate_depth(beam,phantom,u,v,r,torch.where(hit,entry,torch.zeros_like(entry)),density_step_mm)
    points=beam.source+r[...,None]*direction[None]
    values=grid.sample(y,points,padding_mode='border')
    return (table(depth)*values).sum(dim=0)*weights


def water_depth_reference(beam,phantom,points):
    """Analytic in-body water path for arbitrary beam rotation and query points."""
    uv=beam.inverse(points)
    _,entry,exit,hit=ray_intervals(beam,uv[...,0],uv[...,1],phantom)
    return (torch.minimum(uv[...,2],exit)-entry).clamp_min(0)*hit


def slab_depth_reference(beam,phantom,points,reconstructed=True):
    """Analytic path for the unrotated layered fixture, including ramp smoothing.

    With reconstructed=True, integrate the piecewise-linear z profile implied
    by the center-sampled slab using its voxel spacing. With False, integrate
    the ideal sharp slab. They are different continuous fields near +/-10 mm.
    This reference applies to rays entering through the upstream z face.
    """
    if abs(beam.rotation_deg)>1e-12:
        raise ValueError('This slab oracle is restricted to the zero-angle fixture.')
    uv=beam.inverse(points)
    direction,entry,_,hit=ray_intervals(beam,uv[...,0],uv[...,1],phantom)
    entry_z=beam.source[2]+entry*direction[...,2]
    lower_z=float(phantom.lower_xyz[2])
    if torch.any(~hit) or not torch.allclose(entry_z,torch.full_like(entry_z,lower_z),atol=1e-8,rtol=0):
        raise ValueError('Slab oracle requires upstream-z-face entry.')
    z=points[...,2]
    if reconstructed:
        axis=phantom.lower_xyz[2]+(torch.arange(phantom.rho_rel.shape[0],dtype=DTYPE)+.5)*phantom.spacing_mm
        slab_centers=axis[(axis>=-10)&(axis<10)]
        if slab_centers.numel()==0:
            raise ValueError('Slab must contain at least one voxel-center layer.')
        step=phantom.spacing_mm
        lower_ramp_start=float(slab_centers[0]-step)
        lower_ramp_end=float(slab_centers[0])
        upper_ramp_start=float(slab_centers[-1])
        upper_ramp_end=float(slab_centers[-1]+step)
        positive=lambda x: torch.clamp_min(x,0)**2
        excess=(positive(z-lower_ramp_start)-positive(z-lower_ramp_end)
                -positive(z-upper_ramp_start)+positive(z-upper_ramp_end))/(2*step)
    else:
        excess=(z+10).clamp(0,20)
    return (z-lower_z+excess)/direction[...,2]


# FCBB-inspired layered phantom (synthetic thicknesses and densities).
@dataclass(frozen=True)
class Layer:
    code: str
    material: str
    thickness_mm: float
    rho_rel: float


LAYERS = (
    Layer('A', 'adipose-like', 15., .95),
    Layer('M', 'muscle-like', 16., 1.),
    Layer('B', 'bone-like', 16., 1.6),
    Layer('M', 'muscle-like', 16., 1.),
    Layer('L', 'lung-like', 96., .3),
    Layer('M', 'muscle-like', 16., 1.),
    Layer('B', 'bone-like', 16., 1.6),
    Layer('A', 'adipose-like', 16., .95),
    Layer('B', 'bone-like', 16., 1.6),
    Layer('M', 'muscle-like', 16., 1.),
    Layer('A', 'adipose-like', 17., .95),
)


def layer_rows(layers=LAYERS):
    """Return entrance-depth boundaries; all values remain explicit metadata."""
    depth = 0.
    rows = []
    for layer in layers:
        if layer.thickness_mm <= 0 or layer.rho_rel <= 0:
            raise ValueError('Positive thickness and relative density required.')
        rows.append(dict(**asdict(layer), entrance_depth_mm=depth,
                         exit_depth_mm=depth + layer.thickness_mm))
        depth += layer.thickness_mm
    return rows


def make_layered_phantom(spacing_mm=1., layers=LAYERS):
    """Fill the full transverse cross-section with z-normal material layers."""
    rows = layer_rows(layers)
    side = rows[-1]['exit_depth_mm']
    phantom = make_phantom(side_mm=side, spacing_mm=spacing_mm)
    depth = (torch.arange(phantom.rho_rel.shape[0], dtype=DTYPE) + .5) * spacing_mm
    profile = torch.zeros_like(depth)
    for row in rows:
        selected = (depth >= row['entrance_depth_mm']) & (depth < row['exit_depth_mm'])
        profile[selected] = row['rho_rel']
    if torch.any(profile <= 0):
        raise ValueError('Layer definition did not cover the phantom.')
    phantom.rho_rel = profile[:, None, None].expand_as(phantom.rho_rel).clone()
    return phantom


def axial_integral(phantom, z):
    """Exact integral of the trilinearly reconstructed layered density in z.

    The profile is linear between voxel centers and constant from each outer
    center to the physical edge, matching density_at(). This does not invoke
    the transport midpoint integrator or its density-sampling implementation.
    """
    z = torch.as_tensor(z, dtype=DTYPE)
    lo, hi = float(phantom.lower_xyz[2]), float(phantom.upper_xyz[2])
    centers = lo + (torch.arange(phantom.rho_rel.shape[0], dtype=DTYPE)+.5)*phantom.spacing_mm
    nodes = torch.cat([torch.tensor([lo], dtype=DTYPE), centers,
                       torch.tensor([hi], dtype=DTYPE)])
    profile = phantom.rho_rel[:, 0, 0]
    values = torch.cat([profile[:1], profile, profile[-1:]])
    widths = nodes[1:] - nodes[:-1]
    areas = .5*(values[:-1]+values[1:])*widths
    prefix = torch.cat([torch.zeros(1, dtype=DTYPE), areas.cumsum(0)])
    query = z.clamp(lo, hi)
    idx = (torch.searchsorted(nodes, query.contiguous(), right=True)-1).clamp(0, len(nodes)-2)
    delta = query-nodes[idx]
    slope = (values[idx+1]-values[idx])/widths[idx]
    return prefix[idx]+values[idx]*delta+.5*slope*delta**2


def sharp_axial_integral(phantom, z):
    """Integral of the explicitly prescribed sharp project layers."""
    z = torch.as_tensor(z, dtype=DTYPE)
    depth = (z-float(phantom.lower_xyz[2])).clamp(0,256.)
    result = torch.zeros_like(depth)
    for row in layer_rows():
        result += (depth-row['entrance_depth_mm']).clamp(0,row['thickness_mm'])*row['rho_rel']
    return result


def layered_depth_reference(beam, phantom, points, reconstructed=True):
    """Analytic reconstructed-density path for the zero-angle layered fixture.

    Integration starts at the actual ray entry, including side-face entry.
    This supports all patient centers, not only rays entering the front face.
    """
    if abs(beam.rotation_deg) > 1e-12:
        raise ValueError('Layered analytic reference requires the zero-angle beam.')
    points = torch.as_tensor(points, dtype=DTYPE)
    uv = beam.inverse(points)
    direction, entry, exit, hit = ray_intervals(beam, uv[..., 0], uv[..., 1], phantom)
    clipped_r = torch.minimum(uv[..., 2], exit)
    entry_z = beam.source[2]+entry*direction[..., 2]
    end_z = beam.source[2]+clipped_r*direction[..., 2]
    safe_nz = direction[..., 2].clamp_min(1e-15)
    integral = axial_integral if reconstructed else sharp_axial_integral
    return ((integral(phantom, end_z)-integral(phantom, entry_z))/safe_nz).clamp_min(0)*hit


def circular_fluence(u, v, diameter_mm):
    """Unit-amplitude circular field, with diameter defined at isocenter."""
    if diameter_mm <= 0:
        raise ValueError('Positive field diameter required.')
    return (u**2+v**2 <= (diameter_mm/2)**2).to(DTYPE)


# Input fluence definitions shared by experiments and verification.
def cone_fluence(u,v):
    """Project-defined cone-shaped 20-cm field inspired by FCBB Fig. 6.

    The paper does not publish an analytic formula for its plotted map; this
    linear radial cone is an explicit reproducible approximation.
    """
    radius=torch.sqrt(u**2+v**2)
    field=(u.abs()<=100)&(v.abs()<=100)
    return torch.clamp(1-radius/(100*math.sqrt(2)),min=0)*field

def radially_modulated_fluence(u,v):
    """FCBB Fig. 7 profile A=cos^2(pi R/20) in a 20-cm square field."""
    radius=torch.sqrt(u**2+v**2)
    field=(u.abs()<=100)&(v.abs()<=100)
    return torch.cos(math.pi*radius/20)**2*field
