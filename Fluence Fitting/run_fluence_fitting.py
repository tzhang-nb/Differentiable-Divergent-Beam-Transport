"""Full-grid fluence fitting with projected PyTorch SGD or FISTA.

Run from any directory:
    python ".../Fluence Fitting/run_fluence_fitting.py"

The unknown is one 64 x 64 BEV fluence map per beam. Every optimization step
evaluates the summed forward dose on the full 256^3 patient grid. Target masks
are represented in a shared label volume; BEV support is projected from the
three-dimensional target for each beam. Dose values remain relative surrogate units, not Gy.
"""
from pathlib import Path
import argparse
import csv
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

# Reuse the project's existing forward model and geometry definitions.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
FORWARD_DIR = PROJECT_ROOT / 'TMR Transport'
GEOMETRY_DIR = PROJECT_ROOT / 'Geometry'
if str(FORWARD_DIR) not in sys.path:
    sys.path.insert(0, str(FORWARD_DIR))
if str(GEOMETRY_DIR) not in sys.path:
    sys.path.insert(0, str(GEOMETRY_DIR))

from geometry import (DEFAULT_PHANTOM_SIDE_MM, DEFAULT_SAD_MM,
                      DEFAULT_VOXEL_SPACING_MM, ray_box_interval)
from transport import (
    DTYPE,
    Beam,
    ForwardModel,
    UniformGrid,
    cone_fluence,
    load_lab_tmr,
    make_phantom,
)


# Reuse the current production geometry and beam sampling.
RESULTS_DIR = Path(__file__).resolve().parent / 'results'
OUTPUT_DIR = RESULTS_DIR
INITIAL_FLUENCE_NAME = 'cone'
PATIENT_SIDE_MM = DEFAULT_PHANTOM_SIDE_MM
PATIENT_SPACING_MM = DEFAULT_VOXEL_SPACING_MM
SAD_MM = DEFAULT_SAD_MM
BEV_EDGE_MM = 160.0
BEV_SAMPLES_PER_AXIS = 128
RADIAL_EDGES_MM = (700.0, 1050.0)
RADIAL_STEP_MM = 1.0
DENSITY_STEP_MM = 0.5

# First optimization settings. Region weights are total-region weights after
# normalizing each regional squared error by its voxel count.
TARGET_DOSE = 0.70
ALPHA_TARGET = 60.0
ALPHA_NON_TARGET = 1.0
FLUENCE_L2 = 0.0  # The small-fixture verification value is not carried over.
LEARNING_RATE = 0.1  # Reduced after increasing the target term's weight.
ITERATIONS = 250
TORCH_THREADS = 4

NAVY = '#18324B'
TEAL = '#087F83'
ORANGE = '#B75B23'


def make_bev_grid(radial_edges_mm=RADIAL_EDGES_MM, bev_samples_per_axis=None):
    """Build a cell-centered BEV grid with the selected transverse resolution."""
    if bev_samples_per_axis is None:
        bev_samples_per_axis = BEV_SAMPLES_PER_AXIS
    radial_count = round((radial_edges_mm[1] - radial_edges_mm[0]) / RADIAL_STEP_MM)
    return UniformGrid.cell_centered(
        [-BEV_EDGE_MM, -BEV_EDGE_MM, radial_edges_mm[0]],
        [BEV_EDGE_MM, BEV_EDGE_MM, radial_edges_mm[1]],
        (radial_count, bev_samples_per_axis, bev_samples_per_axis),
    )


def region_losses(dose, target_mask, target_count, non_target_count):
    """Compute region-normalized half-MSE terms without a full target array."""
    target_dose = dose[target_mask]
    loss_target = 0.5 * ALPHA_TARGET * (target_dose - TARGET_DOSE).square().mean()

    # Dose is exactly zero outside the patient grid's physical support. Subtract
    # target squared dose from the full sum to avoid allocating a 256^3 mask copy.
    squared_non_target_sum = dose.square().sum() - target_dose.square().sum()
    loss_non_target = 0.5 * ALPHA_NON_TARGET * squared_non_target_sum / non_target_count
    return loss_target, loss_non_target


def uniform_square_fluence(u, v):
    """Unit-amplitude open field on the existing 20 x 20 cm^2 BEV aperture."""
    inside = (u.abs() <= 100.0) & (v.abs() <= 100.0)
    return inside.to(dtype=DTYPE)


def total_dose(models, fluence_maps):
    """Sum patient-grid doses from independently parameterized beams."""
    dose = models[0].forward(fluence_maps[0])
    for beam_index in range(1, len(models)):
        dose = dose + models[beam_index].forward(fluence_maps[beam_index])
    return dose


def evaluate(models, fluence_maps, target_mask, target_count, non_target_count):
    """Return summed dose and scalar objective terms for all beam fluences."""
    dose = total_dose(models, fluence_maps)
    loss_target, loss_non_target = region_losses(
        dose, target_mask, target_count, non_target_count
    )
    loss_fluence = 0.5 * FLUENCE_L2 * fluence_maps.square().sum()
    total = loss_target + loss_non_target + loss_fluence
    return dose, total, loss_target, loss_non_target, loss_fluence


def summarize_region(dose, mask):
    """Summarize voxel-dose coverage in one binary mask."""
    values = dose[mask]
    return {
        'mean': float(values.mean()),
        'minimum': float(values.min()),
        'maximum': float(values.max()),
        'p10': float(torch.quantile(values, 0.10)),
        'p90': float(torch.quantile(values, 0.90)),
    }


def write_history(rows):
    """Save per-iteration objective components for checking and reuse."""
    path = OUTPUT_DIR / 'optimization_history.csv'
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def plot_convergence(history):
    """Plot the unnormalized full-batch objective and no other curves."""
    steps = np.array([row['iteration'] for row in history], dtype=float)
    objective = np.array([row['objective'] for row in history], dtype=float)

    fig, ax = plt.subplots(figsize=(8.2, 5.2), constrained_layout=True)
    ax.plot(steps, objective, color=NAVY, linewidth=2.4)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Objective function $F(f)$')
    ax.set_title('Full-grid fluence fitting')
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.25)
    fig.savefig(OUTPUT_DIR / 'objective_convergence.png', dpi=260)
    plt.close(fig)


def plot_dose_distribution(initial_dose, optimized_dose, phantom):
    """Compare dose on the axial plane through the target centroid."""
    target_mask = phantom.target
    target_indices = torch.nonzero(target_mask, as_tuple=False)
    z_index = int(target_indices[:, 0].float().mean().round())
    target_slice = target_mask[z_index, :, :].numpy()
    x = -PATIENT_SIDE_MM / 2 + (np.arange(phantom.target.shape[2]) + 0.5) * PATIENT_SPACING_MM
    y = -PATIENT_SIDE_MM / 2 + (np.arange(phantom.target.shape[1]) + 0.5) * PATIENT_SPACING_MM
    extent = [x[0] - PATIENT_SPACING_MM / 2, x[-1] + PATIENT_SPACING_MM / 2,
              y[0] - PATIENT_SPACING_MM / 2, y[-1] + PATIENT_SPACING_MM / 2]
    initial_slice = initial_dose[z_index, :, :].numpy()
    optimized_slice = optimized_dose[z_index, :, :].numpy()
    color_max = max(float(initial_slice.max()), float(optimized_slice.max()))

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2), constrained_layout=True)
    images = []
    for ax, field, title in zip(
        axes,
        (initial_slice, optimized_slice),
        ('Initial', 'After optimization'),
    ):
        image = ax.imshow(field, origin='lower', extent=extent, aspect='equal',
                          cmap='inferno', vmin=0.0, vmax=color_max, interpolation='nearest')
        ax.contour(x, y, target_slice, levels=[0.5], colors=[TEAL], linewidths=1.8)
        ax.set_title(title)
        ax.set_xlabel('Patient x (mm)')
        ax.set_ylabel('Patient y / AP (mm)')
        ax.set_xlim(-128, 128)
        ax.set_ylim(-128, 128)
        images.append(image)
    colorbar = fig.colorbar(images[-1], ax=axes, shrink=0.88, pad=0.025)
    colorbar.set_label('Relative dose')
    fig.savefig(OUTPUT_DIR / 'dose_distribution.png', dpi=260)
    plt.close(fig)


def plot_fluence_maps(initial_fluence, optimized_fluence, beam_labels, initial_label,
                      zoom_bounds_mm=None):
    """Save the initial and optimized BEV maps using a shared color scale."""
    extent = [-BEV_EDGE_MM, BEV_EDGE_MM, -BEV_EDGE_MM, BEV_EDGE_MM]
    initial = initial_fluence.detach().cpu().numpy()
    optimized = None if optimized_fluence is None else optimized_fluence.detach().cpu().numpy()
    vmax = float(initial.max()) if optimized is None else max(float(initial.max()), float(optimized.max()))

    beam_count = initial.shape[0]
    row_count, column_count = ((1, beam_count) if optimized is None else (beam_count, 2))
    figure_size = (5.0 * beam_count, 5.1) if optimized is None else (11, 4.2 * beam_count)
    fig, axes = plt.subplots(row_count, column_count, figsize=figure_size,
                             constrained_layout=True, squeeze=False)
    image = None
    for beam_index, beam_label in enumerate(beam_labels):
        if optimized is None:
            panels = [(initial[beam_index], f'{beam_label}: {initial_label}')]
            axis_indices = [(0, beam_index)]
        else:
            panels = [(initial[beam_index], beam_label)]
            panels.append((optimized[beam_index], f'{beam_label}: after optimization'))
            axis_indices = [(beam_index, column) for column in range(2)]
        for (row, column), (field, title) in zip(axis_indices, panels):
            ax = axes[row, column]
            image = ax.imshow(
                field, origin='lower', extent=extent, interpolation='nearest',
                cmap='magma', vmin=0.0, vmax=vmax, aspect='equal'
            )
            ax.set_title(title, fontsize=12)
            ax.set_xlabel('')
            ax.set_ylabel('')
            bounds = (-BEV_EDGE_MM, BEV_EDGE_MM) if zoom_bounds_mm is None else zoom_bounds_mm
            ax.set_xlim(*bounds)
            ax.set_ylim(*bounds)
    colorbar = fig.colorbar(image, ax=axes, shrink=0.92, pad=0.03)
    colorbar.set_label('Fluence amplitude (relative units)')
    fig.savefig(OUTPUT_DIR / 'fluence_maps_before_after.png', dpi=220, bbox_inches='tight')
    plt.close(fig)


def plot_three_beam_baseline(beam_doses, summed_dose, phantom, beam_labels):
    """Show individual and summed dose from the three fixed initial beams."""
    y_index = len(phantom.target[:, :, 0]) // 2
    target_slice = phantom.target[:, y_index, :].numpy()
    x = -PATIENT_SIDE_MM / 2 + (np.arange(phantom.target.shape[2]) + 0.5) * PATIENT_SPACING_MM
    z = -PATIENT_SIDE_MM / 2 + (np.arange(phantom.target.shape[0]) + 0.5) * PATIENT_SPACING_MM
    extent = [x[0] - PATIENT_SPACING_MM / 2, x[-1] + PATIENT_SPACING_MM / 2,
              z[0] - PATIENT_SPACING_MM / 2, z[-1] + PATIENT_SPACING_MM / 2]
    fields = [dose[:, y_index, :].numpy() for dose in beam_doses]
    fields.append(summed_dose[:, y_index, :].numpy())
    titles = [f'{label}: dose' for label in beam_labels] + ['Summed dose']
    vmax = max(float(field.max()) for field in fields)
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), constrained_layout=True)
    image = None
    for ax, field, title in zip(axes.flat, fields, titles):
        image = ax.imshow(field, origin='lower', extent=extent, aspect='equal',
                          cmap='inferno', vmin=0.0, vmax=vmax, interpolation='nearest')
        ax.contour(x, z, target_slice, levels=[0.5], colors=[TEAL], linewidths=1.3)
        ax.set_title(title)
        ax.set_xlim(-128, 128)
        ax.set_ylim(-128, 128)
        ax.set_xlabel('Patient x (mm)')
        ax.set_ylabel('Patient z (mm)')
    colorbar = fig.colorbar(image, ax=axes, shrink=0.9, pad=0.025)
    colorbar.set_label('Relative dose')
    fig.savefig(OUTPUT_DIR / 'dose_distribution.png', dpi=260)
    plt.close(fig)


def plot_three_beam_geometry(beams, phantom):
    """Draw the coplanar x-z beam arrangement and its 20 x 20 cm aperture."""
    from matplotlib.patches import Arc, Circle, Rectangle

    fig, (overview, zoom) = plt.subplots(
        1, 2, figsize=(13.2, 6.2), constrained_layout=True,
        gridspec_kw={'width_ratios': [1.15, 1.0]},
    )
    lower = float(phantom.lower_xyz[0])
    upper = float(phantom.upper_xyz[0])
    side = upper - lower
    colors = ['#18324B', '#087F83', '#B75B23']
    overview.add_patch(Rectangle((lower, lower), side, side, facecolor='#F3F6F8',
                                 edgecolor='#536574', linewidth=1.5, zorder=0,
                                 label='256 mm water phantom'))
    zoom.add_patch(Rectangle((lower, lower), side, side, facecolor='#F3F6F8',
                             edgecolor='#536574', linewidth=1.5, zorder=0,
                             label='Water phantom'))
    for ax in (overview, zoom):
        # These circles are projections of the 3D spherical masks; they do not
        # alter phantom density or prescribe dose.
        ax.add_patch(Circle((0.0, 15.0), 15.0, facecolor='#087F83', alpha=0.15,
                            edgecolor='#087F83', linewidth=1.6, label='Illustrative target'))
        ax.add_patch(Circle((25.0, 5.0), 8.0, facecolor='#B75B23', alpha=0.18,
                            edgecolor='#B75B23', linewidth=1.5, linestyle='--',
                            label='Illustrative avoidance'))
        ax.scatter([0], [0], marker='x', color='#18324B', s=45, linewidth=1.8,
                   zorder=6, label='Isocenter')

    for i, (beam, color) in enumerate(zip(beams, colors), start=1):
        source = beam.source.detach().cpu().numpy()
        s2 = np.array([source[0], source[2]])
        overview.annotate('', xy=(0, 0), xytext=s2,
                          arrowprops=dict(arrowstyle='-|>', color=color, lw=1.8,
                                          mutation_scale=13), zorder=3)
        overview.scatter([s2[0]], [s2[1]], marker='*', s=125, color=color,
                         edgecolor='white', linewidth=0.5, zorder=6,
                         label=f'Beam {i} source')
        # Draw central and field-edge rays only where they pass through the phantom.
        direction, _ = beam.ray(0.0, 0.0)
        direction = direction.detach().cpu().numpy()
        interval = ray_box_interval(beam.source, torch.as_tensor(direction),
                                    phantom.lower_xyz, phantom.upper_xyz)
        if interval is not None:
            entry, exit_ = interval
            p0, p1 = source + entry * direction, source + exit_ * direction
            zoom.annotate('', xy=(p1[0], p1[2]), xytext=(p0[0], p0[2]),
                          arrowprops=dict(arrowstyle='-|>', color=color, lw=1.6,
                                          mutation_scale=11), zorder=4)
        # Two divergent field-edge rays through u=+/-100 mm on the BEV plane.
        for u in (-100.0, 100.0):
            direction, _ = beam.ray(u, 0.0)
            direction = direction.detach().cpu().numpy()
            interval = ray_box_interval(beam.source, torch.as_tensor(direction),
                                        phantom.lower_xyz, phantom.upper_xyz)
            if interval is not None:
                entry, exit_ = interval
                p0 = source + entry * direction
                p1 = source + exit_ * direction
                zoom.plot([p0[0], p1[0]], [p0[2], p1[2]], color=color,
                          lw=1.4, alpha=0.78, linestyle='--', zorder=3)

    # Three equal angular sectors around isocenter (angles measured in x-z plane).
    for angle in (90, 210, 330):
        theta = np.deg2rad(angle)
        overview.text(255 * np.cos(theta), 255 * np.sin(theta), '120°',
                ha='center', va='center', fontsize=11, color='#18324B',
                fontweight='bold')
    overview.add_patch(Arc((0, 0), 470, 470, theta1=30, theta2=150,
                           color='#71808D', linewidth=0.9))
    overview.add_patch(Arc((0, 0), 470, 470, theta1=150, theta2=270,
                           color='#71808D', linewidth=0.9))
    overview.add_patch(Arc((0, 0), 470, 470, theta1=270, theta2=390,
                           color='#71808D', linewidth=0.9))

    overview.set_aspect('equal')
    overview.set_xlim(-960, 960)
    overview.set_ylim(-960, 960)
    overview.set_xlabel('Patient x / LR (mm; + = left)')
    overview.set_ylabel('Patient z / SI (mm; + = superior)')
    overview.set_title('Beam arrangement (SAD = 850 mm)')
    overview.grid(True, color='#D7DEE4', linewidth=0.6, alpha=0.7)
    overview.legend(loc='upper right', fontsize=8, framealpha=0.95, ncol=2)
    overview.text(0.03, 0.03,
                  'Axes and SAD shown to scale\n+y = posterior (out of plane)',
                  transform=overview.transAxes,
                  fontsize=9, color='#536574',
                  bbox=dict(facecolor='white', edgecolor='none', alpha=0.88))

    zoom.set_aspect('equal')
    zoom.set_xlim(-175, 175)
    zoom.set_ylim(-175, 175)
    zoom.set_xlabel('Patient x / LR (mm; + = left)')
    zoom.set_ylabel('Patient z / SI (mm; + = superior)')
    zoom.set_title('Central axes and field edges through phantom')
    zoom.grid(True, color='#D7DEE4', linewidth=0.6, alpha=0.7)
    fig.suptitle(
        'Synthetic beams in the LR–SI plane; 120° spacing; +y (posterior) is out of plane',
        fontsize=15,
    )
    fig.savefig(OUTPUT_DIR / 'beam_geometry.png', dpi=300)
    plt.close(fig)


def plot_four_field_geometry(beams, phantom, beam_labels):
    """Draw the AP/PA and opposed lateral source arrangement in axial view."""
    from matplotlib.patches import Rectangle

    lower, upper = float(phantom.lower_xyz[0]), float(phantom.upper_xyz[0])
    side = upper - lower
    z_index = int(torch.nonzero(phantom.target, as_tuple=False)[:, 0].float().mean().round())
    target_slice = phantom.target[z_index].numpy()
    avoidance_slice = phantom.avoidance[z_index].numpy()
    x = -side / 2 + (np.arange(target_slice.shape[1]) + 0.5) * phantom.spacing_mm
    y = -side / 2 + (np.arange(target_slice.shape[0]) + 0.5) * phantom.spacing_mm
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 6.2),
                             gridspec_kw={'width_ratios': [1.0, 1.15]})
    overview, zoom = axes
    for ax in axes:
        ax.add_patch(Rectangle((lower, lower), side, side, facecolor='#F3F6F8',
                               edgecolor='#536574', linewidth=1.5, zorder=0))
        ax.contour(x, y, target_slice, levels=[0.5], colors=[TEAL], linewidths=1.8)
        if avoidance_slice.any():
            ax.contour(x, y, avoidance_slice, levels=[0.5], colors=[ORANGE],
                       linewidths=1.5, linestyles='--')
        ax.scatter([0], [0], marker='x', color=NAVY, s=55, zorder=6)
        ax.set_aspect('equal')
        ax.grid(True, color='#D7DEE4', linewidth=0.6, alpha=0.7)
        ax.set_xlabel('Patient x/LR (mm)')
        ax.set_ylabel('Patient y / AP (mm; + = posterior)')
    colors = [NAVY, TEAL, ORANGE, '#7651A1']
    for beam, label, color in zip(beams, beam_labels, colors):
        source = beam.source.detach().cpu().numpy()
        sx, sy = source[0], source[1]
        overview.annotate('', xy=(0, 0), xytext=(sx, sy),
                           arrowprops=dict(arrowstyle='-|>', color=color, lw=1.8), zorder=3)
        overview.scatter([sx], [sy], marker='*', color=color, s=140, edgecolor='white',
                          linewidth=0.5, zorder=5, label=f'{label} source')
        direction = beam.es.detach().cpu().numpy()
        interval = ray_box_interval(beam.source, torch.as_tensor(direction),
                                    phantom.lower_xyz, phantom.upper_xyz)
        if interval is not None:
            entry, exit_ = interval
            p0, p1 = source + entry * direction, source + exit_ * direction
            zoom.annotate('', xy=(p1[0], p1[1]), xytext=(p0[0], p0[1]),
                          arrowprops=dict(arrowstyle='-|>', color=color, lw=1.7), zorder=4)
    overview.set_xlim(-1000, 1000)
    overview.set_ylim(-1000, 1000)
    overview.set_title('Four-field arrangement')
    overview.legend(loc='upper right', fontsize=8, framealpha=0.95)
    zoom.set_xlim(-170, 170)
    zoom.set_ylim(-170, 170)
    zoom.set_title('Central axes through the phantom')
    fig.suptitle('AP/PA and LR/RL fields', fontsize=15)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.13, top=0.88, wspace=0.28)
    fig.savefig(OUTPUT_DIR / 'beam_geometry.png', dpi=300)
    plt.close(fig)


def plot_target_mask(phantom, seed):
    """Show the synthetic 3D target in three orthogonal slices and 3D view."""
    mask = phantom.target.numpy()
    indices = np.argwhere(mask)
    center = np.rint(indices.mean(axis=0)).astype(int)
    zc, yc, xc = center
    x = -PATIENT_SIDE_MM / 2 + (np.arange(mask.shape[2]) + 0.5) * PATIENT_SPACING_MM
    y = -PATIENT_SIDE_MM / 2 + (np.arange(mask.shape[1]) + 0.5) * PATIENT_SPACING_MM
    z = -PATIENT_SIDE_MM / 2 + (np.arange(mask.shape[0]) + 0.5) * PATIENT_SPACING_MM
    pad_mm = 10.0
    x_bounds = (x[indices[:, 2].min()] - pad_mm, x[indices[:, 2].max()] + pad_mm)
    y_bounds = (y[indices[:, 1].min()] - pad_mm, y[indices[:, 1].max()] + pad_mm)
    z_bounds = (z[indices[:, 0].min()] - pad_mm, z[indices[:, 0].max()] + pad_mm)

    # Surface voxels are those with at least one of six face-neighbors outside.
    interior = (np.roll(mask, 1, axis=0) & np.roll(mask, -1, axis=0)
                & np.roll(mask, 1, axis=1) & np.roll(mask, -1, axis=1)
                & np.roll(mask, 1, axis=2) & np.roll(mask, -1, axis=2))
    surface_zyx = np.argwhere(mask & ~interior)

    fig = plt.figure(figsize=(12.0, 8.0), constrained_layout=True)
    ax_axial = fig.add_subplot(2, 2, 1)
    ax_coronal = fig.add_subplot(2, 2, 2)
    ax_sagittal = fig.add_subplot(2, 2, 3)
    ax_3d = fig.add_subplot(2, 2, 4, projection='3d')

    ax_axial.imshow(mask[zc], origin='lower', extent=[x[0], x[-1], y[0], y[-1]],
                    cmap='GnBu', interpolation='nearest', aspect='equal')
    ax_axial.set_title(f'Axial slice (z = {z[zc]:.1f} mm)')
    ax_axial.set_xlabel('Patient x / LR (mm)')
    ax_axial.set_ylabel('Patient y / AP (mm)')
    ax_axial.set_xlim(*x_bounds)
    ax_axial.set_ylim(*y_bounds)

    ax_coronal.imshow(mask[:, yc, :], origin='lower',
                      extent=[x[0], x[-1], z[0], z[-1]],
                      cmap='GnBu', interpolation='nearest', aspect='equal')
    ax_coronal.set_title(f'Coronal slice (y = {y[yc]:.1f} mm)')
    ax_coronal.set_xlabel('Patient x / LR (mm)')
    ax_coronal.set_ylabel('Patient z / SI (mm)')
    ax_coronal.set_xlim(*x_bounds)
    ax_coronal.set_ylim(*z_bounds)

    ax_sagittal.imshow(mask[:, :, xc], origin='lower',
                       extent=[y[0], y[-1], z[0], z[-1]],
                       cmap='GnBu', interpolation='nearest', aspect='equal')
    ax_sagittal.set_title(f'Sagittal slice (x = {x[xc]:.1f} mm)')
    ax_sagittal.set_xlabel('Patient y / AP (mm)')
    ax_sagittal.set_ylabel('Patient z / SI (mm)')
    ax_sagittal.set_xlim(*y_bounds)
    ax_sagittal.set_ylim(*z_bounds)

    ax_3d.scatter(x[surface_zyx[:, 2]], y[surface_zyx[:, 1]], z[surface_zyx[:, 0]],
                  s=5, c=TEAL, alpha=0.55, linewidths=0, depthshade=False)
    ax_3d.set_title('3D target surface voxels')
    ax_3d.set_xlabel('x / LR (mm)')
    ax_3d.set_ylabel('y / AP (mm)')
    ax_3d.set_zlabel('z / SI (mm)')
    ax_3d.set_box_aspect((1, 1, 1))
    fig.suptitle('target mask')
    save_path = RESULTS_DIR / 'target_mask_visualization.png'
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=280)
    # Keep a canonical copy with the geometry results so the synthetic mask
    # visualization is available independently of a particular optimizer run.
    fig.savefig(GEOMETRY_DIR / 'results' / 'target_mask_visualization.png', dpi=280)
    plt.close(fig)


def run_projected_fista(models, initial_fluence, support_masks, target_mask, target_count, non_target_count):
    """Projected FISTA with quadratic-majorization backtracking and restart."""
    x = initial_fluence.detach().clone() * support_masks
    y = x.clone()
    momentum = 1.0
    lipschitz = 5.0  # Warm start based on the stable projected-SGD step size 0.2.
    backtracking_factor = 2.0
    rows = []
    with torch.no_grad():
        initial_dose, x_value_tensor, initial_target_loss, initial_non_target_loss, initial_fluence_loss = evaluate(
            models, x, target_mask, target_count, non_target_count
        )
        x_value = float(x_value_tensor)
    rows.append({
        'iteration': 0,
        'objective': x_value,
        'target_loss': float(initial_target_loss),
        'non_target_loss': float(initial_non_target_loss),
        'fluence_l2_loss': float(initial_fluence_loss),
        'target_mean_dose': float(initial_dose[target_mask].mean()),
        'fluence_max': float(x.max()),
        'step_size': 1.0 / lipschitz,
    })

    def step_from(base, lipschitz_guess):
        base = base.detach().requires_grad_(True)
        _, value, _, _, _ = evaluate(
            models, base, target_mask, target_count, non_target_count
        )
        value.backward()
        grad = base.grad.detach()
        base_value = float(value.detach())
        local_lipschitz = lipschitz_guess
        while True:
            with torch.no_grad():
                candidate = torch.clamp(base.detach() - grad / local_lipschitz, min=0.0) * support_masks
                delta = candidate - base.detach()
                candidate_dose, candidate_value, target_loss, non_target_loss, fluence_loss = evaluate(
                    models, candidate, target_mask, target_count, non_target_count
                )
                upper_bound = (base_value + torch.sum(grad * delta).item()
                               + 0.5 * local_lipschitz * torch.sum(delta * delta).item())
                if float(candidate_value) <= upper_bound + 1e-12:
                    return (candidate, candidate_dose, candidate_value.detach(),
                            target_loss.detach(), non_target_loss.detach(),
                            fluence_loss.detach(), local_lipschitz)
            local_lipschitz *= backtracking_factor

    for iteration in range(ITERATIONS):
        result = step_from(y, lipschitz)
        candidate, dose, value, loss_target, loss_non_target, loss_fluence, lipschitz = result
        restarted = float(value) > x_value + 1e-12
        if restarted:
            momentum = 1.0
            y = x.clone()
            candidate, dose, value, loss_target, loss_non_target, loss_fluence, lipschitz = step_from(y, lipschitz)

        rows.append({
            'iteration': iteration + 1,
            'objective': float(value),
            'target_loss': float(loss_target),
            'non_target_loss': float(loss_non_target),
            'fluence_l2_loss': float(loss_fluence),
            'target_mean_dose': float(dose[target_mask].mean()),
            'fluence_max': float(candidate.max()),
            'step_size': 1.0 / lipschitz,
        })

        next_momentum = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * momentum * momentum))
        beta = (momentum - 1.0) / next_momentum
        y = (candidate + beta * (candidate - x)) * support_masks
        x = candidate.detach()
        x_value = float(value)
        momentum = next_momentum
        if (iteration + 1) % 25 == 0 or iteration == ITERATIONS - 1:
            print(f"iter={iteration + 1:4d} F={float(value):.6e} "
                  f"target_mean={float(dose[target_mask].mean()):.5f} "
                  f"step={1.0/lipschitz:.3e}", flush=True)
            # Keep the latest completed FISTA iterate and history recoverable
            # if a long multi-beam run is interrupted before final plotting.
            np.savez_compressed(
                OUTPUT_DIR / 'optimization_checkpoint.npz',
                iteration=np.asarray(iteration + 1),
                fluence=x.detach().cpu().numpy(),
                objective=np.asarray(float(value)),
            )
            write_history(rows)
    return x, rows


def main():
    """Run full-grid, full-batch projected SGD and save the two main figures."""
    global OUTPUT_DIR, INITIAL_FLUENCE_NAME, ALPHA_TARGET, ALPHA_NON_TARGET, ITERATIONS, LEARNING_RATE, TARGET_DOSE, BEV_SAMPLES_PER_AXIS, BEV_EDGE_MM
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--initial-fluence', choices=('cone', 'uniform', 'target_projection'), default='cone',
        help='initial BEV fluence map; each run is saved in its own result folder',
    )
    parser.add_argument('--beam-setup', choices=('single', 'orthogonal3', 'coplanar3', 'four_field_box', 'eight_field_ring'), default='single')
    parser.add_argument('--target-shape', choices=('sphere', 'random_lobulated'), default='sphere')
    parser.add_argument('--target-seed', type=int, default=20261204)
    parser.add_argument('--bev-samples-per-axis', type=int, default=128,
                        help='number of BEV bixels along each transverse axis')
    parser.add_argument('--bev-edge-mm', type=float, default=BEV_EDGE_MM,
                        help='half-width of the square BEV sampling plane in millimetres')
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--fluence-amplitude', type=float, default=1.0,
                        help='constant level used for uniform initial fluence')
    parser.add_argument(
        '--alpha-non-target', type=float, default=None,
        help='non-target objective weight; when set, saves to an alpha-specific folder',
    )
    parser.add_argument('--alpha-target', type=float, default=ALPHA_TARGET,
                        help='target objective weight')
    parser.add_argument('--target-dose', type=float, default=None,
                        help='uniform prescription within the illustrative target mask')
    parser.add_argument(
        '--iterations', type=int, default=None,
        help='number of SGD iterations; when set, saves to an iteration-specific folder',
    )
    parser.add_argument(
        '--learning-rate', type=float, default=None,
        help='SGD learning rate; when set, saves to a learning-rate-specific folder',
    )
    parser.add_argument('--momentum', type=float, default=0.0,
                        help='SGD momentum factor; nonzero values get a separate result folder')
    parser.add_argument('--optimizer', choices=('none', 'sgd', 'fista'), default='sgd',
                        help='use none to calculate baseline dose without fitting fluence')
    args = parser.parse_args()
    INITIAL_FLUENCE_NAME = args.initial_fluence
    if args.iterations is not None:
        ITERATIONS = args.iterations
    if args.learning_rate is not None:
        LEARNING_RATE = args.learning_rate
    ALPHA_TARGET = args.alpha_target
    if args.bev_samples_per_axis < 1:
        parser.error('--bev-samples-per-axis must be a positive integer')
    BEV_SAMPLES_PER_AXIS = args.bev_samples_per_axis
    if args.bev_edge_mm <= 0:
        parser.error('--bev-edge-mm must be positive')
    BEV_EDGE_MM = args.bev_edge_mm
    if args.alpha_non_target is not None:
        ALPHA_NON_TARGET = args.alpha_non_target
        weight_label = f'{ALPHA_NON_TARGET:g}'.replace('.', 'p')
        run_label = f'{INITIAL_FLUENCE_NAME}_alphaN_{weight_label}'
    else:
        run_label = 'cone' if INITIAL_FLUENCE_NAME == 'cone' else 'uniform_fluence'
    if args.beam_setup in ('orthogonal3', 'coplanar3'):
        run_label = 'orthogonal3_' + run_label
        if args.beam_setup == 'coplanar3':
            run_label = 'coplanar3_' + run_label.removeprefix('orthogonal3_')
    elif args.beam_setup == 'four_field_box':
        run_label = 'four_field_box_' + run_label
    elif args.beam_setup == 'eight_field_ring':
        run_label = 'eight_field_ring_' + run_label
    if args.target_shape != 'sphere':
        run_label += f'_{args.target_shape}_seed{args.target_seed}'
    if INITIAL_FLUENCE_NAME == 'uniform' and args.fluence_amplitude != 1.0:
        amp_label = f'{args.fluence_amplitude:g}'.replace('.', 'p')
        run_label += f'_amplitude{amp_label}'
    if args.target_dose is not None:
        TARGET_DOSE = args.target_dose
        target_label = f'{TARGET_DOSE:g}'.replace('.', 'p')
        run_label += f'_rx{target_label}'
    if args.iterations is not None:
        run_label += f'_iter{ITERATIONS}'
    if args.learning_rate is not None:
        lr_label = f'{LEARNING_RATE:g}'.replace('.', 'p')
        run_label += f'_lr{lr_label}'
    if args.momentum != 0.0:
        momentum_label = f'{args.momentum:g}'.replace('.', 'p')
        run_label += f'_momentum{momentum_label}'
    if args.optimizer == 'fista':
        run_label += '_projected_fista'
    OUTPUT_DIR = args.output_dir if args.output_dir is not None else (RESULTS_DIR if args.alpha_non_target is None and args.iterations is None and INITIAL_FLUENCE_NAME == 'cone' else RESULTS_DIR / run_label)

    torch.set_num_threads(TORCH_THREADS)
    torch.manual_seed(20261119)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # The target and non-target masks are the existing illustrative Geometry
    # masks. The water phantom density and fixed divergent beam stay unchanged.
    phantom = make_phantom(
        with_slab=False,
        side_mm=PATIENT_SIDE_MM,
        spacing_mm=PATIENT_SPACING_MM,
        target_shape=args.target_shape,
        target_seed=args.target_seed,
    )
    if args.target_shape == 'random_lobulated':
        plot_target_mask(phantom, args.target_seed)
    target_mask = phantom.target
    target_count = int(target_mask.sum())
    non_target_count = int(target_mask.numel() - target_count)

    table, table_metadata = load_lab_tmr()
    if args.beam_setup == 'orthogonal3':
        # Beam axes are mutually perpendicular: +z, +x, and -y toward isocenter.
        beam_specs = [(0.0, 'y'), (90.0, 'y'), (90.0, 'x')]
        beam_labels = ['Beam 1 (+z)', 'Beam 2 (+x)', 'Beam 3 (-y)']
    elif args.beam_setup == 'coplanar3':
        # All axes lie in x-z and point to isocenter at 0, 120, and 240 degrees.
        beam_specs = [(0.0, 'y'), (120.0, 'y'), (240.0, 'y')]
        beam_labels = ['Beam 1 (0°)', 'Beam 2 (120°)', 'Beam 3 (240°)']
    elif args.beam_setup == 'four_field_box':
        # +x = left, +y = posterior: AP, PA and opposed lateral sources.
        beam_specs = [(-90.0, 'x'), (90.0, 'x'), (-90.0, 'y'), (90.0, 'y')]
        beam_labels = ['AP', 'PA', 'LR', 'RL']
    elif args.beam_setup == 'eight_field_ring':
        # Eight equally spaced coplanar transverse directions around isocenter.
        beam_specs = [(float(angle), 'z') for angle in range(0, 360, 45)]
        beam_labels = [f'{angle}°' for angle in range(0, 360, 45)]
    else:
        beam_specs = [(0.0, 'y')]
        beam_labels = ['Beam 1 (+z)']
    # Oblique coplanar beams can intersect the phantom near its corners at
    # shorter source distances than the original central-axis setup.
    run_radial_edges_mm = (600.0, 1150.0) if args.beam_setup in ('orthogonal3', 'coplanar3', 'four_field_box', 'eight_field_ring') else RADIAL_EDGES_MM
    bev = make_bev_grid(run_radial_edges_mm, BEV_SAMPLES_PER_AXIS)
    print(f'Precomputing {len(beam_specs)} fixed 256^3 forward model(s)...', flush=True)
    models = []
    for angle, axis in beam_specs:
        beam = Beam(sad_mm=SAD_MM, rotation_deg=angle, rotation_axis=axis)
        if args.beam_setup == 'eight_field_ring':
            phi = np.deg2rad(angle)
            beam.es = torch.tensor([np.cos(phi), np.sin(phi), 0.0], dtype=DTYPE)
            beam.eu = torch.tensor([-np.sin(phi), np.cos(phi), 0.0], dtype=DTYPE)
            beam.ev = torch.tensor([0.0, 0.0, 1.0], dtype=DTYPE)
            beam.source = -SAD_MM * beam.es
        models.append(ForwardModel(beam, phantom, table, bev, DENSITY_STEP_MM))

    # Project the three-dimensional target voxel centers onto every beam's BEV
    # plane. The resulting silhouette defines the feasible bixels per beam.
    target_indices = torch.nonzero(target_mask, as_tuple=False)
    x_axis = phantom.lower_xyz[0] + (torch.arange(phantom.rho_rel.shape[2], dtype=DTYPE) + 0.5) * phantom.spacing_mm
    y_axis = phantom.lower_xyz[1] + (torch.arange(phantom.rho_rel.shape[1], dtype=DTYPE) + 0.5) * phantom.spacing_mm
    z_axis = phantom.lower_xyz[2] + (torch.arange(phantom.rho_rel.shape[0], dtype=DTYPE) + 0.5) * phantom.spacing_mm
    target_xyz = torch.stack((x_axis[target_indices[:, 2]], y_axis[target_indices[:, 1]],
                              z_axis[target_indices[:, 0]]), dim=1)
    support_masks = []
    for model in models:
        bev_xy = model.beam.inverse(target_xyz)[:, :2]
        iu = torch.floor((bev_xy[:, 0] + BEV_EDGE_MM) / (2 * BEV_EDGE_MM) * BEV_SAMPLES_PER_AXIS).long()
        iv = torch.floor((bev_xy[:, 1] + BEV_EDGE_MM) / (2 * BEV_EDGE_MM) * BEV_SAMPLES_PER_AXIS).long()
        valid = (iu >= 0) & (iu < BEV_SAMPLES_PER_AXIS) & (iv >= 0) & (iv < BEV_SAMPLES_PER_AXIS)
        support = torch.zeros((BEV_SAMPLES_PER_AXIS, BEV_SAMPLES_PER_AXIS), dtype=torch.bool)
        support[iv[valid], iu[valid]] = True
        support_masks.append(support)
    projected_support_masks = torch.stack(support_masks)
    support_masks = (projected_support_masks if INITIAL_FLUENCE_NAME == 'target_projection'
                     else torch.ones_like(projected_support_masks))

    # Start from the selected fluence pattern sampled on BEV cell centers.
    with torch.no_grad():
        initial_per_beam = []
        for model in models:
            if INITIAL_FLUENCE_NAME == 'cone':
                beam_fluence = cone_fluence(model.u, model.v).clone()
            elif INITIAL_FLUENCE_NAME == 'uniform':
                beam_fluence = args.fluence_amplitude * uniform_square_fluence(model.u, model.v)
            else:
                beam_fluence = args.fluence_amplitude * support_masks[len(initial_per_beam)].to(DTYPE)
            beam_fluence *= support_masks[len(initial_per_beam)].to(DTYPE)
            initial_per_beam.append(beam_fluence)
        initial_fluence = torch.stack(initial_per_beam)
        initial_dose = total_dose(models, initial_fluence)
    if args.optimizer == 'fista':
        optimized_fluence, history = run_projected_fista(
            models, initial_fluence, support_masks, target_mask, target_count, non_target_count
        )
        fluence = torch.nn.Parameter(optimized_fluence)
        optimizer_description = 'projected FISTA with quadratic backtracking and restart'
    elif args.optimizer == 'sgd':
        fluence = torch.nn.Parameter(initial_fluence.clone())
        optimizer = torch.optim.SGD([fluence], lr=LEARNING_RATE,
                                    momentum=args.momentum)
        history = []
        for iteration in range(ITERATIONS):
            optimizer.zero_grad(set_to_none=True)
            dose = total_dose(models, fluence)
            loss_target, loss_non_target = region_losses(
                dose, target_mask, target_count, non_target_count
            )
            loss_fluence = 0.5 * FLUENCE_L2 * fluence.square().sum()
            objective = loss_target + loss_non_target + loss_fluence
            if not torch.isfinite(objective):
                raise FloatingPointError(f'Non-finite objective at iteration {iteration}.')
            history.append({
                'iteration': iteration,
                'objective': float(objective.detach()),
                'target_loss': float(loss_target.detach()),
                'non_target_loss': float(loss_non_target.detach()),
                'fluence_l2_loss': float(loss_fluence.detach()),
                'target_mean_dose': float(dose.detach()[target_mask].mean()),
                'fluence_max': float(fluence.detach().max()),
                'step_size': LEARNING_RATE,
            })
            objective.backward()
            optimizer.step()
            with torch.no_grad():
                fluence.clamp_(min=0.0).mul_(support_masks)
            if iteration % 25 == 0 or iteration == ITERATIONS - 1:
                print(f"iter={iteration:4d} F={history[-1]['objective']:.6e} "
                      f"target_mean={history[-1]['target_mean_dose']:.5f}", flush=True)
        optimizer_description = (
            f'torch.optim.SGD; full batch; momentum={args.momentum:g}; dampening=0'
        )
    else:
        fluence = torch.nn.Parameter(initial_fluence.clone(), requires_grad=False)
        history = []
        optimizer_description = 'forward-only baseline; no fluence optimization'

    # Evaluate the final fluence iterate so plots and summaries use final values.
    with torch.no_grad():
        if args.optimizer == 'none':
            final_dose = initial_dose
            final_objective = final_target_loss = final_non_target_loss = final_fluence_loss = None
        else:
            final_dose, final_objective, final_target_loss, final_non_target_loss, final_fluence_loss = evaluate(
                models, fluence, target_mask, target_count, non_target_count
            )
            final_row = {
                'iteration': ITERATIONS,
                'objective': float(final_objective),
                'target_loss': float(final_target_loss),
                'non_target_loss': float(final_non_target_loss),
                'fluence_l2_loss': float(final_fluence_loss),
                'target_mean_dose': float(final_dose[target_mask].mean()),
                'fluence_max': float(fluence.max()),
                'step_size': history[-1]['step_size'],
            }
            if history[-1]['iteration'] == ITERATIONS:
                history[-1] = final_row
            else:
                history.append(final_row)

    beam_doses = None
    if args.optimizer == 'none' and args.beam_setup in ('orthogonal3', 'coplanar3'):
        beam_doses = [model.forward(initial_fluence[i]) for i, model in enumerate(models)]
        plot_three_beam_baseline(beam_doses, initial_dose, phantom, beam_labels)
        if args.beam_setup == 'coplanar3':
            plot_three_beam_geometry([model.beam for model in models], phantom)
    else:
        plot_dose_distribution(initial_dose, final_dose, phantom)
    if args.beam_setup == 'four_field_box':
        plot_four_field_geometry([model.beam for model in models], phantom, beam_labels)
    if history:
        plot_convergence(history)
    initial_label = ('cone input' if INITIAL_FLUENCE_NAME == 'cone'
                     else f'constant f={args.fluence_amplitude:g}')
    fluence_zoom = (-35.0, 35.0) if args.beam_setup == 'four_field_box' else None
    plot_fluence_maps(initial_fluence, None if args.optimizer == 'none' else fluence,
                      beam_labels, initial_label, zoom_bounds_mm=fluence_zoom)
    if history:
        write_history(history)

    # Save the final numerical state and the settings needed to reproduce it.
    np.savez_compressed(
        OUTPUT_DIR / 'fluence_fitting_arrays.npz',
        initial_fluence_vu=initial_fluence.numpy(),
        optimized_fluence_vu=fluence.detach().numpy(),
        initial_dose_zyx=initial_dose.numpy(),
        optimized_dose_zyx=final_dose.numpy(),
        target_mask_zyx=target_mask.numpy(),
        structure_labels_zyx=phantom.structure_labels.numpy(),
        fluence_support_vu=support_masks.numpy(),
        x_mm=models[0].patient_grid.x.numpy(),
        y_mm=models[0].patient_grid.y.numpy(),
        z_mm=models[0].patient_grid.z.numpy(),
    )
    settings = {
        'optimizer': optimizer_description,
        'beam_setup': args.beam_setup,
        'beam_count': len(models),
        'beam_rotations_deg_axis': [list(spec) for spec in beam_specs],
        'beam_axis_directions_xyz': [model.beam.es.tolist() for model in models],
        'iterations': None if args.optimizer == 'none' else ITERATIONS,
        'learning_rate': LEARNING_RATE if args.optimizer == 'sgd' else None,
        'momentum': None if args.optimizer != 'sgd' else args.momentum,
        'dampening': None if args.optimizer != 'sgd' else 0.0,
        'fluence_constraint': ('initial fluence is nonnegative by construction; no optimization'
                               if args.optimizer == 'none' else 'f >= 0 and zero outside projected target support; projected after every update'),
        'initial_fluence': f'{INITIAL_FLUENCE_NAME} fluence on the {BEV_SAMPLES_PER_AXIS} x {BEV_SAMPLES_PER_AXIS} BEV grid, restricted to projected target support',
        'initial_fluence_amplitude': args.fluence_amplitude,
        'uniform_fluence_amplitude': args.fluence_amplitude if INITIAL_FLUENCE_NAME == 'uniform' else None,
        'uniform_open_field_aperture_uv_mm': [-100.0, 100.0] if INITIAL_FLUENCE_NAME == 'uniform' else None,
        'target_prescription_relative_surrogate': None if args.optimizer == 'none' else TARGET_DOSE,
        'non_target_prescription_relative_surrogate': 0.0,
        'alpha_target': None if args.optimizer == 'none' else ALPHA_TARGET,
        'alpha_non_target': None if args.optimizer == 'none' else ALPHA_NON_TARGET,
        'fluence_l2_regularization': FLUENCE_L2,
        'patient_grid_shape_zyx': list(phantom.rho_rel.shape),
        'patient_spacing_mm': PATIENT_SPACING_MM,
        'fluence_shape_beam_vu': list(fluence.shape),
        'bev_samples_per_axis': BEV_SAMPLES_PER_AXIS,
        'bev_edges_uv_mm': [-BEV_EDGE_MM, BEV_EDGE_MM],
        'radial_edges_mm': list(run_radial_edges_mm),
        'radial_step_mm': RADIAL_STEP_MM,
        'density_integration_step_mm': DENSITY_STEP_MM,
        'sad_mm': SAD_MM,
        'phantom': 'homogeneous water with uint8 structure labels (0 normal, 1 target, 2 avoidance)',
        'target_shape': args.target_shape,
        'target_seed': args.target_seed if args.target_shape == 'random_lobulated' else None,
        'fluence_aperture_definition': ('BEV bixels hit by projecting target voxel centers through each beam inverse geometry'
                                        if INITIAL_FLUENCE_NAME == 'target_projection' else 'support follows the selected legacy input fluence map'),
        'fluence_support_bixel_count_per_beam': support_masks.sum(dim=(1, 2)).tolist(),
        'target_voxel_count': target_count,
        'non_target_voxel_count': non_target_count,
        'illustrative_mask_dose_baseline': summarize_region(initial_dose, target_mask),
        'target_dose_optimized': None if args.optimizer == 'none' else summarize_region(final_dose, target_mask),
        'non_target_rms_initial': float((initial_dose.square().sum() - initial_dose[target_mask].square().sum()).sqrt() / np.sqrt(non_target_count)),
        'non_target_rms_optimized': None if args.optimizer == 'none' else float((final_dose.square().sum() - final_dose[target_mask].square().sum()).sqrt() / np.sqrt(non_target_count)),
        'per_beam_dose_mean_in_illustrative_mask': None if beam_doses is None else [float(dose[target_mask].mean()) for dose in beam_doses],
        'initial_objective': None if not history else history[0]['objective'],
        'final_objective': None if not history else history[-1]['objective'],
        'dose_scale': table_metadata.get('dose_scale', 'relative surrogate output'),
        'warning': 'Relative dose surrogate; not calibrated to Gy and not clinical treatment planning.',
    }
    import json
    (OUTPUT_DIR / 'settings_and_summary.json').write_text(json.dumps(settings, indent=2) + '\n')
    checkpoint_path = OUTPUT_DIR / 'optimization_checkpoint.npz'
    if checkpoint_path.exists():
        checkpoint_path.unlink()

    print(f"\nDose mean in illustrative target mask: {settings['illustrative_mask_dose_baseline']['mean']:.6f}")
    if beam_doses is not None:
        print('Per-beam dose mean in illustrative mask: ' + ', '.join(
            f'{float(dose[target_mask].mean()):.6f}' for dose in beam_doses
        ))
    if args.optimizer != 'none':
        print(f"Optimized target mean dose: {settings['target_dose_optimized']['mean']:.6f}")
        print(f"Objective: {settings['initial_objective']:.6e} -> {settings['final_objective']:.6e}")
    print(f'Figures and data saved under: {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
