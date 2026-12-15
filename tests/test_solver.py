"""2D / quasi-3D enthalpy solver (pcm_model.solver via charge / discharge)."""
import numpy as np
import pytest

from pcm_model.analytic import neumann_time
from pcm_model.charge import charge
from pcm_model.discharge import discharge
from pcm_model.geometry import Plate, Rectangle, Tube, build_domain, sandwich
from pcm_model.pcm_characteristics import HTF, get_material

M = get_material("Paraffin")
CELL = 0.25e-3
PCM_LENGTH = 0.005


@pytest.fixture(scope="module")
def slab():
    """A plate along one wall of a thin rectangle: a 1D problem with a known solution."""
    tank = Rectangle(PCM_LENGTH + CELL, 4 * CELL)
    return build_domain(tank, [Plate(0, 0, CELL, 4 * CELL)], CELL)


def test_charge_matches_neumann(slab):
    T_hot = 70.0
    res = charge(slab, T_hot, material=M)
    ste = M.c_l * (T_hot - M.T_m) / M.L
    expected = neumann_time(PCM_LENGTH, ste, M.k_l / (M.rho * M.c_l))
    assert res["reason"] == "target SoC reached"
    assert res["t_done"] == pytest.approx(expected, rel=0.02)
    assert res["energy_err"] < 1e-10


def test_discharge_matches_neumann(slab):
    T_cold = 30.0
    res = discharge(slab, T_cold, material=M)
    ste = M.c_s * (M.T_m - T_cold) / M.L
    expected = neumann_time(PCM_LENGTH, ste, M.k_s / (M.rho * M.c_s))
    assert res["t_done"] == pytest.approx(expected, rel=0.02)
    assert res["energy_err"] < 1e-10


def test_soc_moves_the_right_way(slab):
    up = charge(slab, 70.0, material=M)["soc"]
    down = discharge(slab, 30.0, material=M)["soc"]
    assert np.all(np.diff(up) >= -1e-12) and up[-1] >= 1.0 - 1e-9
    assert np.all(np.diff(down) <= 1e-12) and down[-1] <= 1e-9


def test_sandwich_finite_flow_energy_balance():
    """Plates fed with finite HTF flow: PCM-side and fluid-side energy balances both close."""
    tank, plates = sandwich(2, 0.004, 0.001, 0.01)
    domain = build_domain(tank, plates, 0.5e-3, length=1.0, nz=5)
    htf = HTF(T_in=60.0, m_dot=0.005)
    res = charge(domain, htf, material=M, t_max=3 * 3600)
    assert res["soc"][-1] > 0.99
    assert res["energy_err"] < 1e-10
    assert res["energy_err_fluid"] < 1e-8
    T_out = res["T_out"][1:]                                 # first record is NaN (t = 0)
    assert np.all(T_out <= htf.T_in + 1e-9)                  # fluid only gives heat away
    assert np.all(T_out >= M.T_m - 1e-9)                     # ... and never below the PCM


def test_charge_needs_hot_fluid(slab):
    with pytest.raises(ValueError, match="above the PCM melting"):
        charge(slab, M.T_m - 1, material=M)
    with pytest.raises(ValueError, match="below the PCM melting"):
        discharge(slab, M.T_m + 1, material=M)


def test_finite_flow_needs_a_length():
    domain = build_domain(Rectangle(0.02, 0.02), [Tube(0.01, 0.01, 0.003)], 0.5e-3)
    with pytest.raises(ValueError, match="needs a tube length"):
        charge(domain, HTF(T_in=60.0, m_dot=0.01), material=M)
