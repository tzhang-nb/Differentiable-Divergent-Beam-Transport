"""Plot matched axial, coronal, and sagittal dose slices for 4/8-beam FISTA."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FOUR_BEAM = RESULTS / "4 Beams" / "FISTA" / "fluence_fitting_arrays.npz"
EIGHT_BEAM = RESULTS / "8 Beams" / "FISTA" / "fluence_fitting_arrays.npz"
OUTPUT = RESULTS / "8 Beams" / "FISTA" / "4 beam vs 8 beam.png"
SLICE_CENTER_MM = {"x": -0.5, "y": 0.5, "z": 14.5}
DISPLAY_LIMITS_MM = (-40.0, 40.0)


def nearest_index(coordinates, coordinate_mm):
    return int(np.argmin(np.abs(coordinates - coordinate_mm)))


def main():
    with np.load(FOUR_BEAM) as four, np.load(EIGHT_BEAM) as eight:
        datasets = [
            ("4 Beams", four["optimized_dose_zyx"], four["target_mask_zyx"].astype(bool)),
            ("8 Beams", eight["optimized_dose_zyx"], eight["target_mask_zyx"].astype(bool)),
        ]
        x, y, z = (eight[name] for name in ("x_mm", "y_mm", "z_mm"))

    if not np.array_equal(datasets[0][2], datasets[1][2]):
        raise ValueError("The 4-beam and 8-beam target masks do not match.")

    ix = nearest_index(x, SLICE_CENTER_MM["x"])
    iy = nearest_index(y, SLICE_CENTER_MM["y"])
    iz = nearest_index(z, SLICE_CENTER_MM["z"])
    slice_specs = [
        ("Axial", f"z = {z[iz]:.1f} mm", x, y, lambda d, t: (d[iz], t[iz]),
         "Patient x / LR (mm)", "Patient y / AP (mm)"),
        ("Coronal", f"y = {y[iy]:.1f} mm", x, z, lambda d, t: (d[:, iy, :], t[:, iy, :]),
         "Patient x / LR (mm)", "Patient z / SI (mm)"),
        ("Sagittal", f"x = {x[ix]:.1f} mm", y, z, lambda d, t: (d[:, :, ix], t[:, :, ix]),
         "Patient y / AP (mm)", "Patient z / SI (mm)"),
    ]

    vmax = max(float(dose.max()) for _, dose, _ in datasets)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4))
    last_image = None
    for row, (beam_label, dose, target) in enumerate(datasets):
        for col, (view, coordinate, horizontal, vertical, extract, xlabel, ylabel) in enumerate(slice_specs):
            field, mask = extract(dose, target)
            ax = axes[row, col]
            last_image = ax.imshow(
                field,
                origin="lower",
                extent=(horizontal[0] - 0.5, horizontal[-1] + 0.5,
                        vertical[0] - 0.5, vertical[-1] + 0.5),
                aspect="equal",
                cmap="inferno",
                vmin=0.0,
                vmax=vmax,
                interpolation="nearest",
            )
            ax.contour(horizontal, vertical, mask.astype(float), levels=[0.5],
                       colors=["#00e5ff"], linewidths=1.8)
            ax.set_xlim(DISPLAY_LIMITS_MM)
            ax.set_ylim(DISPLAY_LIMITS_MM)
            ax.set_title(f"{view} ({coordinate})")
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            if col == 0:
                ax.text(-0.28, 0.5, beam_label, transform=ax.transAxes,
                        rotation=90, va="center", ha="center",
                        fontsize=15, fontweight="bold")

    fig.subplots_adjust(left=0.10, right=0.91, bottom=0.09, top=0.94,
                        wspace=0.30, hspace=0.28)
    colorbar_axis = fig.add_axes([0.94, 0.18, 0.018, 0.64])
    colorbar = fig.colorbar(last_image, cax=colorbar_axis)
    colorbar.set_label("Relative dose")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
