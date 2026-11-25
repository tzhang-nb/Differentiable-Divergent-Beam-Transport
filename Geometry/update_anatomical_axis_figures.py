"""Add the project AP/LR/SI coordinate convention to existing geometry figures.

This is a figure-only refresh: it does not run transport or geometry tests and
does not change the beam model. Execute with the project's Python environment.
"""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
RESULTS = ROOT / 'results'
FIT_DIR = PROJECT_ROOT / 'Fluence Fitting'
FIT_RESULTS = FIT_DIR / 'results' / 'Constant Fluence Map_3 Beam'

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'TMR Transport'))
from geometry import Beam, tensor


def load_module(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def add_footer(image_path, text):
    """Append a crisp annotation band while preserving the source figure pixels."""
    image_path = Path(image_path)
    image = Image.open(image_path).convert('RGB')
    band_height = max(130, round(image.width * 0.035))
    canvas = Image.new('RGB', (image.width, image.height + band_height), 'white')
    canvas.paste(image, (0, 0))
    draw = ImageDraw.Draw(canvas)
    font_path = '/System/Library/Fonts/Supplemental/Arial.ttf'
    try:
        font = ImageFont.truetype(font_path, max(30, round(image.width * 0.012)))
    except OSError:
        font = ImageFont.load_default()
    draw.text((round(image.width * 0.025), image.height + band_height // 2),
              text, fill='#18324B', font=font, anchor='lm')
    canvas.save(image_path, format='PNG', dpi=(300, 300), optimize=True)


def main():
    # Regenerate the divergence plot with its axis meaning in labels and note.
    geometry_results = load_module('geometry_test_results_for_figures',
                                   ROOT / 'Geometry test results.py')
    geometry_results.plot_divergence_figure(RESULTS / 'divergence_literature_geometry.png')

    # Regenerate the three-beam diagram only; no 256^3 dose calculation is run.
    fitting = load_module('fluence_fitting_for_geometry_figure',
                          FIT_DIR / 'run_fluence_fitting.py')
    fitting.OUTPUT_DIR = FIT_RESULTS
    phantom_bounds = type('PhantomBounds', (), {
        'lower_xyz': tensor([-128.0, -128.0, -128.0]),
        'upper_xyz': tensor([128.0, 128.0, 128.0]),
    })()
    beams = [Beam(sad_mm=850.0, rotation_deg=angle, rotation_axis='y')
             for angle in (0.0, 120.0, 240.0)]
    fitting.plot_three_beam_geometry(beams, phantom_bounds)

    # These two explanatory schematics are hand-authored PNGs without source
    # plotting scripts in this checkout. Preserve their artwork and append the
    # same coordinate convention in a high-resolution footer.
    add_footer(RESULTS / 'slab_phantom_schematic.png',
        'Patient axes: +x = left (LR); +y = posterior (AP); +z = superior (SI).')
    add_footer(RESULTS / 'target_oar_schematic.png',
        'This x–z projection uses +x = patient left (LR), +z = superior (SI); +y = posterior (AP) is normal to the page.')

    print('Updated geometry figures:')
    for path in (RESULTS / 'divergence_literature_geometry.png',
                 RESULTS / 'slab_phantom_schematic.png',
                 RESULTS / 'target_oar_schematic.png',
                 FIT_RESULTS / 'beam_geometry.png'):
        print(path)


if __name__ == '__main__':
    main()
