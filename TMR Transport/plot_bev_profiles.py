"""Render BEV profile figures from the saved profile samples, without titles."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
PROFILES = ROOT/'results'/'lab_6x'/'profile_BEV refinement'


def plot_profiles(depths, lateral_x, profiles, reference, count_depth, output_path):
    """Plot depth and lateral profiles using the shared publication style."""
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))
    colors = {64: '#18324B', 128: '#087F83', 256: '#8E5497'}
    styles = {64: '-', 128: '--', 256: '-.'}
    for ax, coordinate, section in [(axes[0], depths, slice(0, count_depth)),
                                    (axes[1], lateral_x, slice(count_depth, None))]:
        for n in (64, 128, 256):
            ax.plot(coordinate, profiles[n][section], color=colors[n], ls=styles[n], lw=1.6,
                    label=f'BEV-discretized Resampling: {n} x {n} ({320/n:g} mm)')
        ax.plot(coordinate, reference[section], color='#B75B23', ls=(0, (5, 3)), lw=1.8,
                label='Continuous forward model')
        ax.set_ylabel('Relative dose surrogate')
    axes[0].set_xlabel('Depth from phantom entrance (mm)')
    axes[1].set_xlabel('Lateral patient coordinate x (mm)')
    axes[1].set_xlim(-110, 110)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, fontsize=10,
               frameon=False, bbox_to_anchor=(.5, .005))
    fig.subplots_adjust(left=.065, right=.985, bottom=.24, top=.96, wspace=.23)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def render_saved(folder, filename):
    import numpy as np

    def read(name, coordinate):
        with (folder/name).open() as stream:
            rows = list(csv.DictReader(stream))
        return np.array([[float(row[key]) for key in
                          (coordinate, 'continuous_model', 'bev64', 'bev128', 'bev256')]
                         for row in rows]).T

    depth = read('depth_profiles.csv', 'depth_coordinate_mm')
    lateral = read('lateral_profiles.csv', 'lateral_coordinate_mm')
    reference = np.concatenate([depth[1], lateral[1]])
    profiles = {n: np.concatenate([depth[i+2], lateral[i+2]])
                for i, n in enumerate((64, 128, 256))}
    plot_profiles(depth[0], lateral[0], profiles, reference, len(depth[0]), folder/filename)


if __name__ == '__main__':
    render_saved(PROFILES/'cone', 'cone_water_profiles.png')
    render_saved(PROFILES, 'radially_modulated_water_profiles.png')
