"""Heat pump, reference system and year simulation: energy balances on the real Karlsruhe data."""
import numpy as np
import pytest

from heat_pump_model_v0 import HeatPump
from pcm_model.layer1d import SandwichStore
from pcm_model.pcm_characteristics import get_material
from reference_system_model.reference_system_v0 import (HeatPumpSettings, House, make_heat_demand,
                                                        run_reference)
from reference_system_model.reference_system_v0 import load_data as load_reference_data
from year_sim import SystemConfig, load_data, simulate_year, summarize

# ---------------------------------------------------------------- heat pump


def test_heat_pump_energy_balance():
    r = HeatPump().run(5.0, 2.0, 30.0, 35.0)
    assert r["Q_cond"] == pytest.approx(r["P_el"] + r["Q_evap"])
    assert r["COP"] == pytest.approx(r["Q_cond"] / r["P_el"])


def test_heat_pump_smallest_limit_wins():
    hp = HeatPump(q_max=4.95)
    big_flows = hp.run(5.0, -5.0, 30.0, 35.0, m_air=10.0, m_water=10.0)
    assert big_flows["limiting_factor"] == "size"
    assert big_flows["Q_cond"] == pytest.approx(4.95)
    small_water = hp.run(5.0, -5.0, 30.0, 35.0, m_air=10.0, m_water=0.05)
    assert small_water["limiting_factor"] == "water"
    assert small_water["Q_cond"] == pytest.approx(0.05 * 4.186 * 5)


def test_colder_air_lower_cop():
    hp = HeatPump()
    assert hp.run(-10.0, -13.0, 30.0, 35.0)["COP"] < hp.run(10.0, 7.0, 30.0, 35.0)["COP"]


# ---------------------------------------------------------------- reference system


@pytest.fixture(scope="module")
def reference():
    data = make_heat_demand(load_reference_data(), House())
    return run_reference(data, HeatPumpSettings())          # asserts its own balances inside


def test_reference_balances(reference):
    r, k = reference
    assert np.allclose(r["heat_kwh"], r["heat_space_kwh"] + r["heat_dhw_kwh"])
    assert k["Hot water demand [kWh]"] == pytest.approx(House().dhw_kwh_year)
    assert np.all(r["pv_used"] <= r["pv_ac_kwh"] + 1e-12)
    assert np.all(r[["q_hp", "q_backup", "q_unmet", "grid_import", "feed_in"]] >= -1e-12)


# ---------------------------------------------------------------- year simulation

HOURS = slice(4000, 4720)        # ~ late April to late May: heating demand and PV surplus


@pytest.fixture(scope="module")
def year_month():
    data = load_data().iloc[HOURS].reset_index(drop=True)
    store = SandwichStore(30, 0.01, 0.75, material=get_material("Paraffin"), ua=2.0, T_ambient=20.0)
    e0 = store.energy_kwh
    res = simulate_year(data, store, HeatPump(), SystemConfig())
    base = simulate_year(data, None, HeatPump(), SystemConfig())
    return res, base, store, e0


def test_data_has_no_gaps():
    data = load_data()
    assert not data.isna().any().any()
    assert len(data) >= 8760


def test_year_heat_balance(year_month):
    res, base, _, _ = year_month
    for r in (res, base):
        supplied = r["heat_hp_direct"] + r["heat_from_pcm"] + r["backup_el"]
        assert np.allclose(supplied, r["heat_kwh"], atol=1e-9)


def test_year_store_balance(year_month):
    res, _, store, e0 = year_month
    assert res["heat_into_pcm"].sum() > 0 and res["heat_from_pcm"].sum() > 0   # store was used
    net = res["heat_into_pcm"].sum() - res["heat_from_pcm"].sum() - res["pcm_loss"].sum()
    assert net == pytest.approx(store.energy_kwh - e0, abs=1e-6)
    assert not ((res["heat_into_pcm"] > 0) & (res["heat_from_pcm"] > 0)).any()
    assert res["soc"].between(0, 1).all()


@pytest.mark.xfail(strict=True, reason="KNOWN BUG: the store overshoots its charge/discharge budget "
                                       "(see test_layer1d), so a few hours do not balance by ~0.002 kWh")
def test_year_electricity_balance(year_month):
    res, base, _, _ = year_month
    for r in (res, base):
        sources = r["pv_kwh"] + r["grid_import"]
        uses = (r["elec_kwh"] + r["hp_el_direct"] + r["hp_el_charge"] + r["backup_el"]
                + r["export"] + r["curtailed"])
        assert np.abs(sources - uses).max() < 1e-6


def test_store_does_not_increase_grid_import(year_month):
    res, base, _, _ = year_month
    assert summarize(res)["grid import [kWh]"] <= summarize(base)["grid import [kWh]"] + 1e-9
