"""
Geometry of the PCM tank cross-section and of the HTF tube arrangement.

Coordinates are in metres, origin at the lower-left corner of the tank's bounding box,
x to the right, y up.

Tank walls are adiabatic (Neumann). No boundary-condition code is needed for them: the
solver simply never creates a flux between a PCM cell and a cell outside the tank.

HTF elements (tubes) occupy cells of their own. Their fluid temperature and film resistance come
from the HTF object (pcm_characteristics.py), applied by the solver. Each element has an index,
stored in `Domain.element_id`, so per-tube values can be attached later.

Straight tubes of a given length along z are simulated as nz slices (quasi-3D): see build_domain.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
from scipy import ndimage


# ---------------------------------------------------------------- tank shapes
@dataclass(frozen=True)
class Rectangle:
    """Rectangular tank cross-section."""
    length: float
    height: float

    def __post_init__(self):
        if self.length <= 0 or self.height <= 0:
            raise ValueError("Rectangle needs a positive length and height")

    @property
    def bbox(self):
        return self.length, self.height

    @property
    def center(self):
        return self.length / 2, self.height / 2

    @property
    def area(self):
        return self.length * self.height

    def contains(self, X, Y):
        return (X >= 0) & (X <= self.length) & (Y >= 0) & (Y <= self.height)


@dataclass(frozen=True)
class Circle:
    """Circular tank cross-section"""
    radius: float

    def __post_init__(self):
        if self.radius <= 0:
            raise ValueError("Circle needs a positive radius")

    @property
    def bbox(self):
        return 2 * self.radius, 2 * self.radius

    @property
    def center(self):
        return self.radius, self.radius

    @property
    def area(self):
        return math.pi * self.radius**2

    def contains(self, X, Y):
        return (X - self.radius) ** 2 + (Y - self.radius) ** 2 <= self.radius**2


# ---------------------------------------------------------------- HTF elements
@dataclass(frozen=True)
class Tube:
    """HTF tube cross-section: a circle of given centre and radius."""
    x: float
    y: float
    radius: float

    def __post_init__(self):
        if self.radius <= 0:
            raise ValueError("Tube needs a positive radius")

    @property
    def area(self):
        return math.pi * self.radius**2

    @property
    def perimeter(self):
        return 2 * math.pi * self.radius

    def contains(self, X, Y):
        return (X - self.x) ** 2 + (Y - self.y) ** 2 <= self.radius**2


@dataclass(frozen=True)
class Plate:
    """Rectangular heat-exchanger element. Mainly useful for validation against 1D theory."""
    x0: float
    y0: float
    x1: float
    y1: float

    def __post_init__(self):
        if self.x1 <= self.x0 or self.y1 <= self.y0:
            raise ValueError("Plate needs x1 > x0 and y1 > y0")

    @property
    def area(self):
        return (self.x1 - self.x0) * (self.y1 - self.y0)

    def contains(self, X, Y):
        return (X >= self.x0) & (X <= self.x1) & (Y >= self.y0) & (Y <= self.y1)


# ---------------------------------------------------------------- tube arrangements
def single_tube(center, radius):
    return (Tube(center[0], center[1], radius),)


def inline_array(n_cols, n_rows, pitch_x, pitch_y, radius, center):
    """n_cols x n_rows tubes on a rectangular grid, centred on `center`."""
    xs = center[0] + (np.arange(n_cols) - (n_cols - 1) / 2) * pitch_x
    ys = center[1] + (np.arange(n_rows) - (n_rows - 1) / 2) * pitch_y
    return tuple(Tube(float(x), float(y), radius) for x in xs for y in ys)


def staggered_array(n_cols, n_rows, pitch, radius, center):
    """Triangular (staggered) layout: odd rows shifted by half a pitch, row spacing pitch*sqrt(3)/2."""
    row_spacing = pitch * math.sqrt(3) / 2
    points = [(c * pitch + (r % 2) * pitch / 2, r * row_spacing)
              for r in range(n_rows) for c in range(n_cols)]
    pts = np.array(points)
    pts -= (pts.min(axis=0) + pts.max(axis=0)) / 2          # centre the pattern
    return tuple(Tube(float(center[0] + px), float(center[1] + py), radius) for px, py in pts)


def ring(n, ring_radius, radius, center, phase=0.0):
    """n tubes equally spaced on a circle of radius `ring_radius` around `center`."""
    angles = phase + 2 * math.pi * np.arange(n) / n
    return tuple(Tube(center[0] + ring_radius * math.cos(a),
                      center[1] + ring_radius * math.sin(a), radius) for a in angles)


def sandwich(n_layers, pcm_thickness, plate_thickness, length, *, orientation="horizontal",
             outer_plates=True):
    """Sandwich (flat-plate) store: PCM layers alternating with HTF plates.

    Returns (tank, plates), ready for build_domain(tank, plates, cell_size).

    n_layers        number of PCM layers
    pcm_thickness   thickness of each PCM layer [m]
    plate_thickness thickness of each HTF plate [m]
    length          extent of the layers along the plates [m]
    orientation     "horizontal": plates lie flat and are stacked in y
                    "vertical":   plates stand upright and are stacked in x
    outer_plates    True:  plate | PCM | plate | ... | PCM | plate   (n_layers + 1 plates)
                    False: PCM | plate | PCM | ... | plate | PCM     (n_layers - 1 plates,
                           outer faces adiabatic, so each layer is heated from one side only)

    Choose thicknesses that are whole multiples of cell_size so the layers fall on cell edges.
    """
    if n_layers < 1:
        raise ValueError("Sandwich needs at least one PCM layer")
    if pcm_thickness <= 0 or plate_thickness <= 0 or length <= 0:
        raise ValueError("Sandwich needs positive thicknesses and length")
    if orientation not in ("horizontal", "vertical"):
        raise ValueError('orientation must be "horizontal" or "vertical"')
    if not outer_plates and n_layers < 2:
        raise ValueError("Without outer plates a sandwich needs at least two PCM layers")

    # 1D stack of (start, end) positions of the plates across the layers
    spans, s = [], 0.0
    if outer_plates:
        spans.append((s, s + plate_thickness))
        s += plate_thickness
    for i in range(n_layers):
        s += pcm_thickness
        if outer_plates or i < n_layers - 1:
            spans.append((s, s + plate_thickness))
            s += plate_thickness
    depth = s

    if orientation == "horizontal":
        tank = Rectangle(length, depth)
        plates = tuple(Plate(0.0, a, length, b) for a, b in spans)
    else:
        tank = Rectangle(depth, length)
        plates = tuple(Plate(a, 0.0, b, length) for a, b in spans)
    return tank, plates


# ---------------------------------------------------------------- discretised domain
@dataclass(frozen=True, eq=False)
class Domain:
    """The geometry on a uniform grid. Arrays are indexed [i, j] <-> (x_i, y_j)."""
    tank: object
    elements: tuple
    nx: int
    ny: int
    dx: float
    dy: float
    x: np.ndarray                # cell-centre x coordinates
    y: np.ndarray                # cell-centre y coordinates
    inside: np.ndarray           # bool: cell centre inside the tank
    element_id: np.ndarray       # int: index of the HTF element occupying the cell, -1 if none
    pcm: np.ndarray              # bool: cell holds PCM
    length: float = None         # tube / tank length along z [m]; None = 2D, per metre of depth
    nz: int = 1                  # number of slices along z (quasi-3D)

    @property
    def dz(self):
        return self.length / self.nz if self.length else 1.0

    @property
    def element(self):
        return self.element_id >= 0

    @property
    def n_elements(self):
        return len(self.elements)

    @property
    def n_pcm(self):
        return int(self.pcm.sum())

    @property
    def width(self):
        return self.nx * self.dx

    @property
    def height(self):
        return self.ny * self.dy

    @property
    def extent_mm(self):
        return [0.0, self.width * 1e3, 0.0, self.height * 1e3]

    @property
    def pcm_area(self):
        return self.n_pcm * self.dx * self.dy

    @property
    def exact_pcm_area(self):
        return self.tank.area - sum(el.area for el in self.elements)

    @property
    def area_error(self):
        """Relative error of the staircase PCM area against the exact geometric area."""
        return (self.pcm_area - self.exact_pcm_area) / self.exact_pcm_area

    def describe(self):
        axial = f", {self.nz} slice(s) of {self.dz * 1e3:.0f} mm" if self.length else ", per metre depth"
        return (f"{self.nx} x {self.ny} grid, dx = {self.dx * 1e3:.2f} mm, dy = {self.dy * 1e3:.2f} mm, "
                f"{self.n_pcm} PCM cells, {self.n_elements} HTF element(s){axial}, "
                f"PCM area error {100 * self.area_error:+.2f} %")


def _on_cell_edges(plate, dx, dy, rtol=1e-6):
    """True if all four sides of the plate lie on grid lines."""
    def on_grid(value, step):
        n = value / step
        return abs(n - round(n)) < rtol * max(1.0, abs(n))
    return all(on_grid(v, dx) for v in (plate.x0, plate.x1)) and \
        all(on_grid(v, dy) for v in (plate.y0, plate.y1))


def build_domain(tank, elements=(), cell_size=1e-3, length=None, nz=1):
    """
    Rasterise tank + HTF elements onto a uniform grid with cells of about `cell_size` metres.

    length, nz : straight tubes of this length along z, simulated as nz slices (quasi-3D: the slices
                 are coupled only through the fluid in the tubes). length=None gives plain 2D.
                 Not to be confused with sandwich()'s `length`, which lies in the cross-section.
    """
    elements = tuple(elements)
    if length is None and nz != 1:
        raise ValueError("nz > 1 needs a tube length")
    if length is not None and (length <= 0 or nz < 1):
        raise ValueError("length must be positive and nz >= 1")
    width, height = tank.bbox
    nx, ny = max(1, round(width / cell_size)), max(1, round(height / cell_size))
    dx, dy = width / nx, height / ny
    x, y = (np.arange(nx) + 0.5) * dx, (np.arange(ny) + 0.5) * dy
    X, Y = np.meshgrid(x, y, indexing="ij")

    inside = tank.contains(X, Y)
    element_id = np.full((nx, ny), -1, dtype=int)
    for k, el in enumerate(elements):
        cells = el.contains(X, Y)
        if not cells.any():
            raise ValueError(f"Element {k} ({el}) covers no cell centre: make it larger or the cells smaller")
        if (cells & ~inside).any():
            raise ValueError(f"Element {k} ({el}) reaches outside the tank (or into the wall cells)")
        if (cells & (element_id >= 0)).any():
            raise ValueError(f"Element {k} ({el}) overlaps another element")
        element_id[cells] = k
    pcm = inside & (element_id < 0)

    if not pcm.any():
        raise ValueError("No PCM cells left: the elements fill the whole tank")
    if elements and not (ndimage.binary_dilation(element_id >= 0) & pcm).any():
        raise ValueError("No HTF element touches a PCM cell")

    for k, el in enumerate(elements):
        n_cells = int((element_id == k).sum())
        if isinstance(el, Tube) and n_cells < 12:
            warnings.warn(f"Tube {k} is only {n_cells} cells: its circular shape is poorly resolved, "
                          f"use a smaller cell_size or a larger radius", stacklevel=2)
        if isinstance(el, Plate) and not _on_cell_edges(el, dx, dy):
            warnings.warn(f"Plate {k} ({el}) does not fall on cell edges (dx = {dx * 1e3:.3g} mm, "
                          f"dy = {dy * 1e3:.3g} mm): plate and PCM layer thicknesses are rounded to whole "
                          f"cells, so layers come out uneven. Use thicknesses that are whole multiples "
                          f"of the cell size", stacklevel=2)
    labels, n_parts = ndimage.label(pcm)
    if n_parts > 1:
        touching = np.unique(labels[ndimage.binary_dilation(element_id >= 0) & pcm])
        n_isolated = n_parts - len(touching)
        if n_isolated:
            warnings.warn(f"{n_isolated} of the {n_parts} disconnected PCM parts touch no HTF element "
                          f"and will never change", stacklevel=2)

    return Domain(tank, elements, nx, ny, dx, dy, x, y, inside, element_id, pcm, length, nz)
