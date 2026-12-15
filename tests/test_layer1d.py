"""1D sandwich store used in the year simulation (pcm_model.layer1d.SandwichStore)."""
import pytest

from pcm_model.analytic import neumann_time
from pcm_model.layer1d import SandwichStore
from pcm_model.pcm_characteristics import get_material

M = get_material("Paraffin")


def make_store(**kw):
    return SandwichStore(4, 0.01, 0.5, material=M, **kw)


def test_capacity():
    s = make_store()
    assert s.pcm_mass == pytest.approx(800 * 4 * 0.01 * 0.5)
    assert s.latent_capacity_kwh == pytest.approx(s.pcm_mass * 200e3 / 3.6e6)


def test_full_charge_time_matches_neumann():
    """Each half-layer (5 mm) is heated from one plate, so it is the 1D Stefan problem."""
    T_hot = 70.0
    s = SandwichStore(1, 0.01, 1.0, material=M, n_cells=20, dt=30.0)
    t = 0.0
    while s.soc < 0.999 and t < 3600:
        s.charge(T_hot, 1e9, seconds=10.0)
        t += 10.0
    ste = M.c_l * (T_hot - M.T_m) / M.L
    assert t == pytest.approx(neumann_time(0.005, ste, M.k_l / (M.rho * M.c_l)), rel=0.03)


def test_energy_conserved_with_losses():
    """heat in - heat out - ambient loss == change of stored energy, over a mixed sequence."""
    s = make_store(ua=2.0, T_ambient=20.0)
    e0 = s.energy_kwh
    q_in = s.charge(60.0, 5.0) + s.charge(60.0, 1e9)
    s.rest(4 * 3600)
    q_out = s.discharge(30.0, 1.0) + s.discharge(30.0, 1e9)
    s.rest(3600)
    assert s.loss_kwh > 0
    assert q_in - q_out - s.loss_kwh == pytest.approx(s.energy_kwh - e0, abs=1e-9)


def test_adiabatic_rest_keeps_energy():
    s = make_store()
    s.charge(60.0, 0.5)
    e = s.energy_kwh
    s.rest(10 * 3600)
    assert s.energy_kwh == pytest.approx(e, abs=1e-12)
    assert s.loss_kwh == 0.0


@pytest.mark.xfail(strict=True, reason="KNOWN BUG: SandwichStore._run shortens the last step by linear "
                                       "scaling for at most 8 tries; heat ~ sqrt(t) converges too slowly, "
                                       "so a discharge overshoots its budget by ~0.8 %")
def test_budget_is_respected():
    s = make_store()
    assert s.charge(60.0, 0.3) == pytest.approx(0.3, rel=1e-3)
    assert s.discharge(30.0, 0.1) == pytest.approx(0.1, rel=1e-3)


def test_fluid_cannot_push_heat_the_wrong_way():
    s = make_store()                                         # solid at T_m
    assert s.charge(M.T_m - 10, 1.0) == 0.0                  # colder fluid cannot charge
    s.charge(60.0, 1e9)
    assert s.discharge(M.T_m + 20, 1.0) == 0.0               # hotter fluid cannot discharge


def test_soc_stays_in_range():
    s = make_store()
    for _ in range(5):
        s.charge(60.0, 1e9)
        assert 0.0 <= s.soc <= 1.0
    assert s.soc == pytest.approx(1.0, abs=1e-3)
