"""Draw Figure 1: geometry, TMR preprocessing, and matched operator paths.

Run: python create_figure_1.py
Outputs: Figure 1.png (300 dpi) and an English caption in the Figures directory.
This is a mathematical schematic, not a dose computation or measured TMR plot.
The geometry panel depicts a v=0 slice of a THREE-dimensional model; its 3D
volume Jacobian is not intended as the area Jacobian of a standalone 2D model.
The lower panel shows the Euclidean discrete transpose; the volume/area-weighted
adjoint is written separately. All figure text and comments are in English.
"""
from pathlib import Path
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / 'output'

# One consistent palette: dark blue geometry, teal forward, orange transpose.
INK = '#18324B'
MUTED = '#536574'
TEAL = '#087F83'
ORANGE = '#B75B23'
GRID = '#C9D3DC'
PALE = '#F1F5F7'
TEAL_PALE = '#EEF7F6'
ORANGE_PALE = '#FCF2EB'

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 11,
    'mathtext.fontset': 'dejavusans',
    'svg.fonttype': 'none',  # Keep labels editable as text in the vector output.
    'axes.unicode_minus': False,
})


def text(ax, x, y, value, size=11, color=INK, ha='left', va='center', weight='normal', **kwargs):
    """Place a label in panel coordinates with shared typography."""
    return ax.text(x, y, value, fontsize=size, color=color, ha=ha, va=va,
                   fontweight=weight, **kwargs)


def arrow(ax, start, end, color=INK, width=1.6, style='-|>', scale=11, **kwargs):
    """Add a directed connection; endpoint coordinates use the panel's units."""
    patch = FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=scale,
                            linewidth=width, color=color, shrinkA=0, shrinkB=0,
                            **kwargs)
    ax.add_patch(patch)
    return patch


def box(ax, center, width, height, face=PALE, edge=GRID):
    """Draw a lightly filled process or field box centered at the given point."""
    x, y = center
    patch = FancyBboxPatch((x-width/2, y-height/2), width, height,
                            boxstyle='round,pad=0.008,rounding_size=0.012',
                            facecolor=face, edgecolor=edge, linewidth=0.9)
    ax.add_patch(patch)
    return patch


def panel(fig, bounds, title):
    """Create a normalized diagram panel and place its heading above content."""
    ax = fig.add_axes(bounds)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis('off')
    fig.text(bounds[0], bounds[1]+bounds[3]+0.035, title,
             fontsize=14, fontweight='bold', color=INK, va='center')
    return ax


def draw_geometry(fig):
    """Show Cartesian voxels and divergent BEV samples in a 3D-model slice."""
    ax = fig.add_axes([0.045, 0.51, 0.46, 0.365])
    ax.set(xlim=(-0.05, 7.6), ylim=(-2.55, 2.25), aspect='equal')
    ax.axis('off')
    ax.set_anchor('W')
    fig.text(0.045, 0.9, '(a) Geometry and sampling', fontsize=14,
             fontweight='bold', color=INK, va='center')

    source = np.array([0.45, 0.0])
    plane_x = 4.95
    lower_x, upper_x = 3.35, 7.05
    lower_y, upper_y = -1.55, 1.55
    ax.add_patch(Rectangle((lower_x, lower_y), upper_x-lower_x, upper_y-lower_y,
                           facecolor=PALE, edgecolor=MUTED, linewidth=1.1))
    # Patient voxels are Cartesian; their cell edges do not follow divergence.
    for x in np.linspace(lower_x, upper_x, 9)[1:-1]:
        ax.plot([x, x], [lower_y, upper_y], color=GRID, linewidth=0.65)
    for y in np.linspace(lower_y, upper_y, 7)[1:-1]:
        ax.plot([lower_x, upper_x], [y, y], color=GRID, linewidth=0.65)
    text(ax, 6.05, 1.90, 'Patient grid [z, y, x]', ha='center', size=11)

    # A reference-plane coordinate labels a ray. Radial samples have equal
    # source-distance increments and do not coincide with Cartesian voxels.
    radial_samples = np.linspace(3.0, 6.6, 8)
    for u in [-1.15, -0.575, 0, 0.575, 1.15]:
        p0 = np.array([plane_x, u])
        direction = p0-source
        direction /= np.linalg.norm(direction)
        end = source+7.0*direction
        ax.plot([source[0], end[0]], [source[1], end[1]], color=TEAL,
                linewidth=0.85, alpha=0.42, zorder=2)
        points = source+radial_samples[:, None]*direction
        inside = ((points[:, 0] >= lower_x) & (points[:, 0] <= upper_x)
                  & (points[:, 1] >= lower_y) & (points[:, 1] <= upper_y))
        ax.scatter(points[inside, 0], points[inside, 1], s=12, color=TEAL,
                   edgecolors='none', zorder=3)

    # The BEV plane is a line in this slice; all rays share the same plane.
    ax.plot([plane_x, plane_x], [-1.86, 1.78], color=TEAL, linewidth=2)
    text(ax, plane_x, 2.16, 'BEV plane', color=TEAL, ha='center', size=11)
    ax.plot(source[0], source[1], '*', markersize=12, color=INK, zorder=6)
    text(ax, source[0]-0.06, -0.27, r'$S$', ha='center', size=13)
    ax.scatter([plane_x], [0], s=16, color=INK, zorder=6)
    text(ax, plane_x+0.10, -0.17, r'$O$', size=11)

    # Highlight one off-axis ray, including entry, plane crossing, and endpoint.
    u = 0.575
    direction = np.array([plane_x-source[0], u])
    r0 = np.linalg.norm(direction)
    direction /= r0
    p0 = source+r0*direction
    p = source+6.0*direction
    entry_r = (lower_x-source[0])/direction[0]
    entry = source+entry_r*direction
    ax.plot([source[0], p[0]], [source[1], p[1]], color=INK,
            linewidth=1.8, zorder=4)
    ax.scatter(p0[0], p0[1], s=38, marker='s', facecolor='white',
               edgecolor=INK, linewidth=1.2, zorder=7)
    ax.scatter(p[0], p[1], s=35, color=INK, zorder=7)
    ax.scatter(entry[0], entry[1], s=30, color=ORANGE, zorder=7)
    text(ax, p0[0]-0.12, p0[1]-0.28, r'$P_0(u,v)$', ha='right', size=10)
    text(ax, p[0]+0.10, p[1]+0.05, r'$P$', size=12)
    text(ax, entry[0]-0.08, entry[1]+0.31, 'Entry', color=ORANGE, ha='center', size=10)

    # A parallel dimension line distinguishes total source distance r from the
    # in-body density integral used by the TMR lookup in panel (b).
    offset = np.array([-direction[1], direction[0]])*0.37
    arrow(ax, source+offset, p+offset, color=INK, width=1.0, style='<->', scale=9)
    mid = (source+p)/2+offset
    text(ax, mid[0]-0.10, mid[1]+0.17, r'$r=\|P-S\|$', ha='center', size=10)
    below = np.array([0, -0.14])
    arrow(ax, entry+below, p+below, color=ORANGE, width=2.2, style='-', scale=9)

    # These are the projected basis directions for the zero-angle illustration.
    arrow(ax, (0.75, -1.26), (1.75, -1.26), color=MUTED, width=1.1)
    arrow(ax, (0.75, -1.26), (0.75, -0.53), color=MUTED, width=1.1)
    text(ax, 1.83, -1.26, r'$e_s$', size=11)
    text(ax, 0.57, -0.47, r'$e_u$', size=11)
    text(ax, 0.73, -1.63, r'$e_v$: out of slice', size=9)

    ax.scatter([3.05], [-1.94], s=14, color=TEAL)
    text(ax, 3.22, -1.94, 'BEV samples [radial, v, u]', size=9.5)
   # text(ax, 0.03, -2.15, '3D model shown at v = 0; schematic, not to scale.', size=9, color=MUTED)
    text(ax, 0.03, -2.47,
         r'$P=S+r e_r\quad r_0=\sqrt{s^2+u^2+v^2}\quad dV=J\,du\,dv\,dr\quad J=\dfrac{sr^2}{r_0^3}=\dfrac{1}{a}$',
         size=11)


def draw_coefficients(fig):
    """Show how fixed geometry/density and the measured table determine q."""
    ax = panel(fig, [0.55, 0.53, 0.405, 0.335], '(b) Radiological depth and TMR lookup')
    box(ax, (0.5, 0.88), 0.95, 0.15)
    text(ax, 0.5, 0.905, 'Sample fixed relative density along the ray', ha='center', size=11)
    text(ax, 0.5, 0.848, r'$\rho_{\mathrm{rel}}(P(u,v,t))$', ha='center', size=12)
    arrow(ax, (0.5, 0.796), (0.5, 0.752), color=MUTED, scale=10)

    box(ax, (0.5, 0.65), 0.95, 0.18)
    text(ax, 0.5, 0.682,
         r'$\widehat r(u,v,r)=\int_{r_{\mathrm{entry}}}^{r}\rho_{\mathrm{rel}}(P(u,v,t))\,dt$',
         ha='center', size=13)
    text(ax, 0.5, 0.592, 'Water-equivalent depth from patient entry (mm)', ha='center', size=10)
    arrow(ax, (0.32, 0.551), (0.32, 0.493), color=MUTED, scale=10)

    box(ax, (0.32, 0.37), 0.59, 0.22, face=TEAL_PALE)
    text(ax, 0.32, 0.425, 'Measured TMR table', ha='center', size=11, weight='bold')
    text(ax, 0.32, 0.363, r'$c(d)=\mathrm{TMR}_{\mathrm{measured}}(d)$', ha='center', size=11)
    text(ax, 0.32, 0.296, '1D interpolation at '+r'$d=\widehat r$', ha='center', size=10)

    box(ax, (0.805, 0.37), 0.32, 0.22)
    text(ax, 0.805, 0.425, 'Geometry', ha='center', size=11)
    text(ax, 0.805, 0.345, r'$a=\dfrac{r_0^3}{sr^2}$', ha='center', size=13)
    arrow(ax, (0.32, 0.251), (0.43, 0.183), color=TEAL, scale=10)
    arrow(ax, (0.805, 0.251), (0.65, 0.183), color=MUTED, scale=10)

    box(ax, (0.5, 0.105), 0.95, 0.14, face=TEAL_PALE)
    text(ax, 0.5, 0.108, r'$q(u,v,r)=a(u,v,r)\,c(\widehat r(u,v,r))$', ha='center', size=13)
    #text(ax, 0.5, -0.035, 'Precompute q for fixed geometry and density; q is independent of f.',
    #     ha='center', size=9.5, color=MUTED)


def draw_operators(fig):
    """Diagram the discrete forward map and its exactly matched transpose."""
    ax = panel(fig, [0.045, 0.13, 0.91, 0.31], '(c) Discrete forward and backward paths')
    centers = [0.12, 0.5, 0.88]
    width, height = 0.21, 0.215
    top, bottom = 0.78, 0.285
    for x in centers:
        box(ax, (x, top), width, height, face=TEAL_PALE)
        box(ax, (x, bottom), width, height, face=ORANGE_PALE)

    text(ax, centers[0], top+0.035, r'$f[v,u]$', size=17, ha='center')
    text(ax, centers[0], top-0.055, '2D fluence input', size=11, ha='center')
    text(ax, centers[1], top+0.035, r'$\widetilde D_{\mathrm{BEV}}[k,v,u]$', size=16, ha='center')
    text(ax, centers[1], top-0.055, '3D BEV field', size=11, ha='center')
    text(ax, centers[2], top+0.035, r'$d[z,y,x]$', size=17, ha='center')
    text(ax, centers[2], top-0.055, 'Patient dose surrogate', size=11, ha='center')

    arrow(ax, (0.241, top), (0.378, top), color=TEAL, width=2.0, scale=13)
    arrow(ax, (0.621, top), (0.758, top), color=TEAL, width=2.0, scale=13)
    text(ax, 0.31, top+0.105, r'$T_h$', size=15, ha='center', color=TEAL)
    text(ax, 0.31, top-0.14, r'Replicate $f$; multiply by $q$', size=10, ha='center')
    text(ax, 0.69, top+0.105, r'$R_h$', size=15, ha='center', color=TEAL)
    text(ax, 0.69, top-0.14, 'Trilinear gather', size=10, ha='center')

    text(ax, centers[0], bottom+0.035, r'$g_f=B_h^T y$', size=16, ha='center')
    text(ax, centers[0], bottom-0.055, 'Fluence sensitivity', size=11, ha='center')
    text(ax, centers[1], bottom+0.035, r'$z=R_h^T y$', size=16, ha='center')
    text(ax, centers[1], bottom-0.055, 'BEV sensitivity', size=11, ha='center')
    text(ax, centers[2], bottom+0.035, r'$y=\partial F/\partial d$', size=16, ha='center')
    text(ax, centers[2], bottom-0.055, 'Patient-grid sensitivity', size=11, ha='center')

    arrow(ax, (0.378, bottom), (0.241, bottom), color=ORANGE, width=2.0, scale=13)
    arrow(ax, (0.758, bottom), (0.621, bottom), color=ORANGE, width=2.0, scale=13)
    text(ax, 0.31, bottom+0.115, r'$T_h^T$', size=15, ha='center', color=ORANGE)
    text(ax, 0.31, bottom-0.14, r'Multiply by $q$; sum over $k$', size=10, ha='center')
    text(ax, 0.69, bottom+0.115, r'$R_h^T$', size=15, ha='center', color=ORANGE)
    text(ax, 0.69, bottom-0.14, 'Same-weight scatter-add', size=10, ha='center')

    text(ax, 0.5, 0.535,
         r'$B_h=R_hT_h\qquad\qquad B_h^T=T_h^TR_h^T$',
         size=13, ha='center')
    text(ax, 0.5, 0.015,
         'Use identical interpolation weights, support, and boundary rules in forward and transpose.',
         size=10.5, ha='center', color=MUTED)


def main():
    """Export editable vector labels and a high-resolution raster preview."""
    OUT.mkdir(exist_ok=True)
    fig = plt.figure(figsize=(15.6, 10.8), facecolor='white')
    fig.text(0.045, 0.965, 'Figure 1. Geometry and forward/backward operators',
             fontsize=20, fontweight='bold', color=INK, va='top')
    # fig.text(0.045, 0.933,
    #          'TMR-based divergent-beam transport with fixed patient density and beam geometry',
    #          fontsize=12, color=MUTED, va='top')
    draw_geometry(fig)
    draw_coefficients(fig)
    draw_operators(fig)

    # State the weighted-adjoint convention separately from the raw-array
    # transpose shown in panel (c); these are not interchangeable operators.
    fig.text(0.045, 0.073,
             r'Weighted adjoint:  $B_h^{\dagger}=M_f^{-1}B_h^TM_D$'
             r'     ($M_f$: fluence-area weights; $M_D$: patient-volume weights)',
             fontsize=11, color=INK)
    #fig.text(0.045, 0.039,
    #         'Scope: relative-dose surrogate; no lateral convolution. TMR lookup is schematic; no measured curve is plotted.',
    #         fontsize=10, color=MUTED)

    # Render once so text extents can be checked before exporting.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    for label in fig.findobj(matplotlib.text.Text):
        if not label.get_visible() or not label.get_text():
            continue
        bounds = label.get_window_extent(renderer)
        if bounds.x0 < canvas.x0-2 or bounds.y0 < canvas.y0-2 or bounds.x1 > canvas.x1+2 or bounds.y1 > canvas.y1+2:
            raise RuntimeError('Label outside figure: '+label.get_text())
    for suffix in [
        'png',
        # 'svg',  # SVG export disabled by request.
    ]:
        target = OUT / ('Figure 1.'+suffix)
        fig.savefig(target, dpi=300, facecolor='white')
        print(target)
    plt.close(fig)

    caption = '''# Figure 1. Geometry and forward/backward operators

(a) A v=0 slice illustrates a three-dimensional divergent-beam coordinate system. Rays from the point source S are labeled by their intersections P0(u,v) with the BEV plane through isocenter O. The radial coordinate r measures source-to-point distance; r0 is source-to-reference-plane-intersection distance and s is the source-to-isocenter distance. BEV samples follow divergent rays, while patient samples occupy a Cartesian grid. The full three-dimensional volume measure is dV = J du dv dr, with J = s r^2/r0^3 = 1/a. Geometry and sample spacing are schematic, not to scale.

(b) Relative density is integrated from patient entry to the calculation point to obtain water-equivalent depth. A laboratory-supplied measured TMR table is interpolated at that depth. Its response c is combined with the geometric factor a to obtain q = a c(rhat). The coefficients can be precomputed when geometry and density are fixed. This diagram does not depict measured TMR values or claim that the full transport implementation has been completed.

(c) The discrete forward map is B_h = R_h T_h. Transport broadcasts each fluence coefficient along its ray and multiplies by q; trilinear gather resamples the BEV field onto the patient grid. For a patient-grid output sensitivity y, the exact Euclidean transpose is B_h^T y = T_h^T R_h^T y. The resampling transpose scatters and accumulates using the same forward interpolation weights, support, and boundary rules; the transport transpose multiplies by q and sums over radial samples. A volume-weighted loss already contributes its volume weights to y through the loss derivative. The weighted adjoint under separate area and volume inner products is M_f^{-1} B_h^T M_D and is distinguished from the array transpose shown here. All forward and transpose relations refer to the same fixed discretization.

The diagram describes the project model and planned operators, rather than evidence of completed dose/adjoint verification. Output is a relative-dose surrogate without lateral convolution.

Source: project brief, sections 2, 3A-B, and 9; geometry follows Lu (2010), NVBB section 3.1 and Appendix A.

Reproduce from the Geometry directory: `python create_figure_1.py`.
'''
    (OUT/'Figure 1 caption.md').write_text(caption)


if __name__ == '__main__':
    main()
