"""Render matched 3D dose volumes for the four-beam FISTA example."""

from pathlib import Path

import numpy as np
from vtkmodules.util.numpy_support import numpy_to_vtk
from vtkmodules.vtkCommonCore import vtkLookupTable
from vtkmodules.vtkCommonDataModel import vtkImageData
from vtkmodules.vtkFiltersCore import vtkFlyingEdges3D
from vtkmodules.vtkRenderingCore import (
    vtkActor,
    vtkColorTransferFunction,
    vtkPolyDataMapper,
    vtkRenderer,
    vtkRenderWindow,
    vtkTextActor,
    vtkVolume,
    vtkVolumeProperty,
    vtkWindowToImageFilter,
)
from vtkmodules.vtkCommonDataModel import vtkPiecewiseFunction
from vtkmodules.vtkIOImage import vtkPNGWriter
from vtkmodules.vtkRenderingAnnotation import vtkScalarBarActor
from vtkmodules.vtkRenderingVolume import vtkFixedPointVolumeRayCastMapper
import vtkmodules.vtkRenderingVolumeOpenGL2  # Register off-screen volume rendering backends.


HERE = Path(__file__).resolve().parent
FISTA_DIR = HERE / "results" / "Constant Fluence Map_4 Beam" / "FISTA"
ARRAYS = FISTA_DIR / "fluence_fitting_arrays.npz"
OUTPUT = FISTA_DIR / "dose_distribution_3d_comparison.png"


def image_from_zyx(array, origin_xyz, spacing_xyz):
    """Convert a [z,y,x] NumPy volume to VTK image data."""
    nz, ny, nx = array.shape
    image = vtkImageData()
    image.SetDimensions(nx, ny, nz)
    image.SetOrigin(*origin_xyz)
    image.SetSpacing(*spacing_xyz)
    vtk_values = numpy_to_vtk(np.ascontiguousarray(array).ravel(), deep=True)
    vtk_values.SetName("dose")
    image.GetPointData().SetScalars(vtk_values)
    return image


def make_volume(dose, origin_xyz, spacing_xyz, vmax):
    image = image_from_zyx(dose.astype(np.float32), origin_xyz, spacing_xyz)

    mapper = vtkFixedPointVolumeRayCastMapper()
    mapper.SetInputData(image)
    mapper.SetSampleDistance(1.0)

    colors = vtkColorTransferFunction()
    colors.AddRGBPoint(0.0, 0.01, 0.005, 0.03)
    colors.AddRGBPoint(vmax * 0.08, 0.12, 0.02, 0.25)
    colors.AddRGBPoint(vmax * 0.25, 0.48, 0.04, 0.34)
    colors.AddRGBPoint(vmax * 0.50, 0.88, 0.16, 0.15)
    colors.AddRGBPoint(vmax * 0.75, 1.00, 0.50, 0.05)
    colors.AddRGBPoint(vmax, 1.00, 0.98, 0.45)

    opacity = vtkPiecewiseFunction()
    opacity.AddPoint(0.0, 0.0)
    opacity.AddPoint(vmax * 0.04, 0.0)
    opacity.AddPoint(vmax * 0.10, 0.035)
    opacity.AddPoint(vmax * 0.25, 0.09)
    opacity.AddPoint(vmax * 0.50, 0.17)
    opacity.AddPoint(vmax * 0.75, 0.27)
    opacity.AddPoint(vmax, 0.38)

    prop = vtkVolumeProperty()
    prop.SetColor(colors)
    prop.SetScalarOpacity(opacity)
    prop.SetInterpolationTypeToLinear()
    prop.ShadeOff()
    prop.SetScalarOpacityUnitDistance(2.0)

    volume = vtkVolume()
    volume.SetMapper(mapper)
    volume.SetProperty(prop)
    return volume


def make_target_outline(mask, origin_xyz, spacing_xyz):
    image = image_from_zyx(mask.astype(np.uint8), origin_xyz, spacing_xyz)
    surface = vtkFlyingEdges3D()
    surface.SetInputData(image)
    surface.SetValue(0, 0.5)
    surface.ComputeNormalsOn()

    mapper = vtkPolyDataMapper()
    mapper.SetInputConnection(surface.GetOutputPort())
    actor = vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(0.0, 0.9, 0.9)
    actor.GetProperty().SetRepresentationToSurface()
    actor.GetProperty().SetOpacity(0.55)
    actor.GetProperty().LightingOff()
    return actor


def main():
    data = np.load(ARRAYS)
    initial = data["initial_dose_zyx"]
    optimized = data["optimized_dose_zyx"]
    target = data["target_mask_zyx"]
    x, y, z = (data[name] for name in ("x_mm", "y_mm", "z_mm"))

    # Crop to a target-centered 150 mm cube, retaining enough surrounding dose
    # to show the four intersecting fields without rendering empty margins.
    tz, ty, tx = np.where(target)
    center = (float(np.median(z[tz])), float(np.median(y[ty])),
              float(np.median(x[tx])))
    iz = int(np.argmin(np.abs(z - center[0])))
    iy = int(np.argmin(np.abs(y - center[1])))
    ix = int(np.argmin(np.abs(x - center[2])))
    half_width = 75
    z0, z1 = max(0, iz - half_width), min(len(z), iz + half_width + 1)
    y0, y1 = max(0, iy - half_width), min(len(y), iy + half_width + 1)
    x0, x1 = max(0, ix - half_width), min(len(x), ix + half_width + 1)
    crop = (slice(z0, z1), slice(y0, y1), slice(x0, x1))
    spacing = (float(x[1] - x[0]), float(y[1] - y[0]), float(z[1] - z[0]))
    origin = (float(x[x0]), float(y[y0]), float(z[z0]))
    vmax = float(optimized.max())

    renderers = []
    for title, dose in (("Initial dose", initial),
                        ("After optimization", optimized)):
        renderer = vtkRenderer()
        renderer.SetBackground(0.0, 0.0, 0.0)
        renderer.SetViewport((0.0, 0.0, 0.42, 1.0) if not renderers
                             else (0.42, 0.0, 0.84, 1.0))
        renderer.AddVolume(make_volume(dose[crop], origin, spacing, vmax))
        renderer.AddActor(make_target_outline(target[crop], origin, spacing))

        label = vtkTextActor()
        label.SetInput(title)
        label.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
        label.SetPosition(0.06, 0.93)
        label.GetTextProperty().SetFontSize(30)
        label.GetTextProperty().SetColor(1.0, 1.0, 1.0)
        renderer.AddViewProp(label)
        renderers.append(renderer)

    # Use the same camera for both panels.
    camera = renderers[0].GetActiveCamera()
    camera.SetFocalPoint(*center[::-1])  # VTK coordinate order is x,y,z.
    camera.SetPosition(center[2] + 245, center[1] - 300, center[0] + 210)
    camera.SetViewUp(0, 0, 1)
    camera.ParallelProjectionOn()
    camera.SetParallelScale(82)
    renderers[1].SetActiveCamera(camera)

    # A dedicated narrow viewport keeps one shared dose scale beside both views.
    colorbar_renderer = vtkRenderer()
    colorbar_renderer.SetBackground(0.0, 0.0, 0.0)
    colorbar_renderer.SetViewport(0.84, 0.0, 1.0, 1.0)
    lut = vtkLookupTable()
    lut.SetTableRange(0.0, vmax)
    lut.SetNumberOfTableValues(256)
    lut.Build()
    dose_stops = np.array([0.0, 0.08, 0.25, 0.50, 0.75, 1.0])
    rgb_stops = np.array([
        [0.01, 0.005, 0.03], [0.12, 0.02, 0.25], [0.48, 0.04, 0.34],
        [0.88, 0.16, 0.15], [1.00, 0.50, 0.05], [1.00, 0.98, 0.45],
    ])
    for i in range(256):
        t = i / 255
        rgb = [float(np.interp(t, dose_stops, rgb_stops[:, channel]))
               for channel in range(3)]
        lut.SetTableValue(i, *rgb, 1.0)
    scalar_bar = vtkScalarBarActor()
    scalar_bar.SetLookupTable(lut)
    scalar_bar.SetTitle("Relative dose")
    scalar_bar.SetNumberOfLabels(6)
    scalar_bar.SetLabelFormat("%.1f")
    scalar_bar.SetWidth(0.36)
    scalar_bar.SetHeight(0.66)
    scalar_bar.SetPosition(0.08, 0.18)
    scalar_bar.GetTitleTextProperty().SetFontSize(12)
    scalar_bar.GetTitleTextProperty().ItalicOff()
    scalar_bar.GetTitleTextProperty().SetColor(1.0, 1.0, 1.0)
    scalar_bar.GetLabelTextProperty().SetFontSize(12)
    scalar_bar.GetLabelTextProperty().ItalicOff()
    scalar_bar.GetLabelTextProperty().SetColor(1.0, 1.0, 1.0)
    colorbar_renderer.AddViewProp(scalar_bar)

    window = vtkRenderWindow()
    window.SetSize(1800, 900)
    window.SetOffScreenRendering(1)
    window.SetWindowName("3D dose distribution comparison")
    for renderer in renderers:
        window.AddRenderer(renderer)
    window.AddRenderer(colorbar_renderer)
    window.Render()

    capture = vtkWindowToImageFilter()
    capture.SetInput(window)
    capture.SetInputBufferTypeToRGB()
    capture.ReadFrontBufferOff()
    capture.Update()
    writer = vtkPNGWriter()
    writer.SetFileName(str(OUTPUT))
    writer.SetInputConnection(capture.GetOutputPort())
    writer.Write()
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
