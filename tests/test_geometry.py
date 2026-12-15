"""Tank / element geometry and rasterisation (pcm_model.geometry)."""
import warnings

import pytest

from pcm_model.geometry import (Circle, Plate, Rectangle, Tube, build_domain, inline_array, ring,
                                sandwich, single_tube, staggered_array)


@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
@pytest.mark.parametrize("outer_plates, n_plates", [(True, 4), (False, 2)])
def test_sandwich_layouts(orientation, outer_plates, n_plates):
    tank, plates = sandwich(3, 0.01, 0.002, 0.05, orientation=orientation, outer_plates=outer_plates)
    assert len(plates) == n_plates
    with warnings.catch_warnings():
        warnings.simplefilter("error")                      # aligned layers: no warning
        domain = build_domain(tank, plates, 1e-3)
    assert domain.n_elements == n_plates
    assert domain.area_error == pytest.approx(0.0, abs=1e-12)
    assert domain.n_pcm == 3 * 10 * 50                      # 3 layers of 10 x 50 cells
    for k in range(n_plates):
        assert (domain.element_id == k).sum() == 2 * 50     # every plate 2 cells thick


def test_sandwich_misaligned_layers_warn():
    tank, plates = sandwich(3, 0.01, 0.0015, 0.05)          # 1.5 mm plates on a 1 mm grid
    with pytest.warns(UserWarning, match="does not fall on cell edges"):
        build_domain(tank, plates, 1e-3)


def test_sandwich_rejects_bad_input():
    with pytest.raises(ValueError):
        sandwich(0, 0.01, 0.002, 0.05)
    with pytest.raises(ValueError):
        sandwich(1, 0.01, 0.002, 0.05, outer_plates=False)
    with pytest.raises(ValueError):
        sandwich(3, 0.01, 0.002, 0.05, orientation="diagonal")


def test_tube_arrangements_fit_in_tank():
    rect = Rectangle(0.08, 0.05)
    circ = Circle(0.04)
    layouts = [
        (rect, inline_array(3, 2, 0.024, 0.024, 0.004, rect.center)),
        (rect, staggered_array(3, 3, 0.022, 0.004, rect.center)),
        (circ, ring(6, 0.026, 0.004, circ.center) + single_tube(circ.center, 0.004)),
    ]
    for tank, tubes in layouts:
        domain = build_domain(tank, tubes, 1e-3)
        assert domain.n_elements == len(tubes)
        assert abs(domain.area_error) < 0.01


def test_element_outside_circular_tank():
    with pytest.raises(ValueError, match="outside the tank"):
        build_domain(Circle(0.02), [Tube(0.034, 0.034, 0.004)], 1e-3)   # in the corner


@pytest.mark.xfail(strict=True, reason="KNOWN BUG: a rectangle's grid covers only the tank, so a tube "
                                       "sticking out of it is silently cut off instead of rejected")
def test_element_outside_rectangular_tank():
    with pytest.raises(ValueError, match="outside the tank"):
        build_domain(Rectangle(0.02, 0.02), [Tube(0.019, 0.01, 0.004)], 1e-3)


def test_overlapping_elements():
    with pytest.raises(ValueError, match="overlaps"):
        build_domain(Rectangle(0.04, 0.04), [Tube(0.02, 0.02, 0.005), Tube(0.025, 0.02, 0.005)], 1e-3)


def test_element_smaller_than_a_cell():
    with pytest.raises(ValueError, match="covers no cell centre"):
        build_domain(Rectangle(0.05, 0.05), [Plate(0.0, 0.0, 0.05, 0.0002)], 1e-3)


def test_poorly_resolved_tube_warns():
    with pytest.warns(UserWarning, match="poorly resolved"):
        build_domain(Rectangle(0.04, 0.04), [Tube(0.02, 0.02, 0.0015)], 1e-3)


def test_slices_need_a_length():
    with pytest.raises(ValueError, match="needs a tube length"):
        build_domain(Rectangle(0.04, 0.04), [Tube(0.02, 0.02, 0.004)], 1e-3, nz=5)
