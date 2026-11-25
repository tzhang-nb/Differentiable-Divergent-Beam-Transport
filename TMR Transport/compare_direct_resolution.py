"""Compare direct dose-curve sampling at 256^3, 512^3, and 1024^3 grids.

Only the two one-dimensional curves are evaluated; no 3D dose volume is
allocated. The homogeneous-water phantom and its physical density model stay
fixed while the curve sample spacing changes.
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

from transport import (
    Beam,
    DTYPE,
    TMRTable,
    cone_fluence,
    load_lab_tmr,
    make_phantom,
    radially_modulated_fluence,
    water_depth_reference,
)


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'results' / 'lab_6x' / 'direct_resolution'
PHANTOM_SIDE_MM = 256.0
SAD_MM = 850.0
RESOLUTIONS = (256, 512, 1024)
COLORS = {256: '#B75B23', 512: '#087F83', 1024: '#18324B'}


def direct_dose_curve(
    beam: Beam,
    phantom: object,
    table: TMRTable,
    points: torch.Tensor,
    fluence_function,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate the same direct surrogate at a list of patient coordinates."""
    bev = beam.inverse(points)
    depth = water_depth_reference(beam, phantom, points)
    dose = (
        beam.geometric_factor(bev[..., 0], bev[..., 1], bev[..., 2])
        * table(depth)
        * fluence_function(bev[..., 0], bev[..., 1])
    )
    return depth, dose


def make_curves(
    beam: Beam, phantom: object, table: TMRTable, fluence_function
) -> dict:
    curves = {}
    for resolution in RESOLUTIONS:
        spacing = PHANTOM_SIDE_MM / resolution
        axis = -PHANTOM_SIDE_MM / 2 + (
            torch.arange(resolution, dtype=DTYPE) + 0.5
        ) * spacing

        depth_points = torch.stack(
            (torch.zeros_like(axis), torch.zeros_like(axis), axis), dim=-1
        )
        depth_mm, depth_dose = direct_dose_curve(
            beam, phantom, table, depth_points, fluence_function
        )

        lateral_points = torch.stack(
            (axis, torch.zeros_like(axis), torch.zeros_like(axis)), dim=-1
        )
        lateral_depth_mm, lateral_dose = direct_dose_curve(
            beam, phantom, table, lateral_points, fluence_function
        )
        curves[resolution] = {
            'spacing_mm': spacing,
            'depth_mm': depth_mm.numpy(),
            'depth_dose': depth_dose.numpy(),
            'lateral_x_mm': axis.numpy(),
            'lateral_depth_mm': lateral_depth_mm.numpy(),
            'lateral_dose': lateral_dose.numpy(),
        }
    return curves


def interpolation_metrics(coarse_x: np.ndarray, coarse_y: np.ndarray,
                          fine_x: np.ndarray, fine_y: np.ndarray
                          ) -> tuple[float, float, float]:
    common = (fine_x >= coarse_x[0]) & (fine_x <= coarse_x[-1])
    fine_x_common = fine_x[common]
    fine_y_common = fine_y[common]
    interpolated = np.interp(fine_x_common, coarse_x, coarse_y)
    difference = interpolated - fine_y_common
    max_abs = float(np.max(np.abs(difference)))
    max_location = float(fine_x_common[np.argmax(np.abs(difference))])
    peak = float(np.max(np.abs(fine_y_common)))
    max_pct_peak = 100 * max_abs / peak if peak else 0.0
    relative_l2 = (
        100 * float(np.linalg.norm(difference) / np.linalg.norm(fine_y_common))
        if np.linalg.norm(fine_y_common)
        else 0.0
    )
    return max_pct_peak, relative_l2, max_location


def write_curve_data(curves: dict, output: Path, prefix: str) -> None:
    path = output / f'{prefix}direct_dose_curves.csv'
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow([
            'grid', 'spacing_mm', 'curve', 'coordinate_mm',
            'water_equivalent_depth_mm', 'relative_dose_surrogate',
        ])
        for resolution, curve in curves.items():
            for kind, coordinate_key, depth_key, dose_key in (
                ('central_axis_depth', 'depth_mm', 'depth_mm', 'depth_dose'),
                ('lateral_at_isocenter', 'lateral_x_mm',
                 'lateral_depth_mm', 'lateral_dose'),
            ):
                for coordinate, depth, dose in zip(
                    curve[coordinate_key], curve[depth_key], curve[dose_key]
                ):
                    writer.writerow([
                        f'{resolution}^3', curve['spacing_mm'], kind,
                        f'{coordinate:.10g}', f'{depth:.10g}', f'{dose:.17g}',
                    ])


def write_summary(curves: dict, output: Path, prefix: str) -> None:
    fine = curves[1024]
    comparisons = []
    for resolution in (256, 512):
        curve = curves[resolution]
        for label, x_key, y_key in (
            ('central_axis_depth', 'depth_mm', 'depth_dose'),
            ('lateral_at_isocenter', 'lateral_x_mm', 'lateral_dose'),
        ):
            max_pct_peak, relative_l2, max_location = interpolation_metrics(
                curve[x_key], curve[y_key], fine[x_key], fine[y_key]
            )
            comparisons.append(
                (resolution, label, max_pct_peak, relative_l2, max_location)
            )
    with (output / f'{prefix}sampling_comparison.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow([
            'coarse_grid', 'curve', 'max_abs_error_percent_of_1024_peak',
            'relative_l2_error_percent', 'max_abs_error_location_mm',
        ])
        writer.writerows(comparisons)


def plot_curves(curves: dict, output: Path, fluence_label: str,
                prefix: str) -> Path:
    plt.rcParams.update({
        'font.family': 'Times New Roman',
        'font.size': 11,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })
    fig = plt.figure(figsize=(13, 9), layout='constrained')
    grid = fig.add_gridspec(2, 2)
    depth_axis = fig.add_subplot(grid[0, :])
    lateral_axis = fig.add_subplot(grid[1, 0])
    edge_axis = fig.add_subplot(grid[1, 1])
    panels = (
        (depth_axis, 'depth_mm', 'depth_dose',
         'Central-axis depth-dose', 'Depth from entrance (mm)', (0, 256)),
        (lateral_axis, 'lateral_x_mm', 'lateral_dose',
         'Lateral dose at isocenter plane', 'Lateral position x (mm)', (-128, 128)),
        (edge_axis, 'lateral_x_mm', 'lateral_dose',
         'Lateral field-edge detail', 'Lateral position x (mm)', (94, 106)),
    )
    for ax, x_key, y_key, title, xlabel, xlim in panels:
        for resolution, curve in curves.items():
            ax.plot(
                curve[x_key], curve[y_key],
                color=COLORS[resolution], linewidth=1.5 if resolution < 1024 else 1.8,
                label=f'{resolution}³ ({curve["spacing_mm"]:g} mm)',
            )
        ax.set(title=title, xlabel=xlabel, ylabel='Relative dose surrogate')
        ax.set_xlim(*xlim)
        ax.grid(True, color='#D8DEE5', linewidth=.7, alpha=.8)
    depth_axis.legend(frameon=False)
    lateral_axis.legend(frameon=False)

    fig.suptitle(
        'Continuous forward model sampling resolution in water phantom\n'
        f'{fluence_label} fluence input',
        fontsize=17, fontweight='bold',
    )
    output.mkdir(parents=True, exist_ok=True)
    png = output / f'{prefix}direct_dose_sampling_resolution.png'
    pdf = output / f'{prefix}direct_dose_sampling_resolution.pdf'
    fig.savefig(png, dpi=220, facecolor='white', bbox_inches='tight')
    fig.savefig(pdf, facecolor='white', bbox_inches='tight')
    plt.close(fig)
    return png


def write_report(curves: dict, output: Path, fluence_name: str,
                 fluence_description: str, prefix: str) -> None:
    fine = curves[1024]
    lines = [
        f'# Direct dose-curve sampling-resolution comparison: {fluence_name}',
        '',
        '## Setup',
        '',
        '- Homogeneous-water phantom: fixed physical box of 256 mm per side.',
        '- The water density model and lab-provided 6X TMR table are held fixed.',
        f'- SAD: 850 mm; fluence: {fluence_description}.',
        '- 256³, 512³, and 1024³ denote patient-grid spacings of 1, 0.5, and 0.25 mm.',
        '- Only the central-axis depth curve and the lateral curve at the isocenter plane are evaluated; no 3D dose volume is allocated.',
        '- Direct formula: geometric factor × TMR(water-equivalent depth) × fluence.',
        '- Dose values are relative surrogate outputs, not calibrated physical dose.',
        '',
        '## Comparison metric',
        '',
        'For the 256 and 512 curves, the sampled values are linearly interpolated '
        'onto the 1024-grid positions over their common coordinate interval. '
        'The table reports maximum absolute difference as a percentage of the '
        '1024-grid curve peak and relative L2 difference. These metrics measure '
        'curve sampling/interpolation only; the pointwise direct model is unchanged.',
        '',
        '| Curve | Grid vs. 1024³ | Max difference (% of 1024³ peak) | Relative L2 difference |',
        '|---|---:|---:|---:|',
    ]
    for resolution in (256, 512):
        curve = curves[resolution]
        for label, x_key, y_key in (
            ('Central-axis depth-dose', 'depth_mm', 'depth_dose'),
            ('Lateral at isocenter', 'lateral_x_mm', 'lateral_dose'),
        ):
            max_pct_peak, relative_l2, max_location = interpolation_metrics(
                curve[x_key], curve[y_key], fine[x_key], fine[y_key]
            )
            lines.append(
                f'| {label} | {resolution}³ | {max_pct_peak:.6g}% at '
                f'{max_location:.6g} mm | {relative_l2:.6g}% |'
            )
    lines += [
        '',
        '## Outputs',
        '',
        f'- `{prefix}direct_dose_sampling_resolution.png` and `.pdf`: full curves and zooms.',
        f'- `{prefix}direct_dose_curves.csv`: direct samples at all three resolutions.',
        f'- `{prefix}sampling_comparison.csv`: interpolation comparison metrics.',
        '',
    ]
    (output / f'{prefix}REPORT.md').write_text('\n'.join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--fluence', choices=('cone', 'radially_modulated'), default='cone'
    )
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    args = parser.parse_args()
    fluence_functions = {
        'cone': (cone_fluence, 'Cone', 'project-defined cone'),
        'radially_modulated': (
            radially_modulated_fluence,
            'Radially modulated',
            'project-defined radial modulation A=cos²(πR/20) in a 20 cm square field',
        ),
    }
    fluence_function, fluence_label, fluence_description = (
        fluence_functions[args.fluence]
    )
    prefix = '' if args.fluence == 'cone' else f'{args.fluence}_'
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table, _ = load_lab_tmr(ROOT / 'data')
    beam = Beam(sad_mm=SAD_MM)
    phantom = make_phantom(side_mm=PHANTOM_SIDE_MM, spacing_mm=1.0)
    curves = make_curves(beam, phantom, table, fluence_function)
    write_curve_data(curves, args.output_dir, prefix)
    write_summary(curves, args.output_dir, prefix)
    figure = plot_curves(curves, args.output_dir, fluence_label, prefix)
    write_report(
        curves, args.output_dir, args.fluence, fluence_description, prefix
    )
    print(f'Figure: {figure}')
    print(f'Report: {args.output_dir / f"{prefix}REPORT.md"}')


if __name__ == '__main__':
    main()
