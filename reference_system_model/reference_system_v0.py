import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "grid_house_data_pull" 
sys.path.insert(0, str(HERE.parent / "heatpump_model"))

@dataclass
class House:
    """Building parameters and heat loss coefficients."""
    t_in: float = 20.0

    wall_gross: float = 117.0
    win_area: float = 23.4
    win_south_share: float = 0.5
    door_area: float = 2.0
    roof_area: float = 123.0
    u_wall: float = 0.28
    u_win: float = 1.3
    u_door: float = 1.8
    u_roof: float = 0.20

    u_thermal_bridge: float = 0.0

    air_volume: float = 305.3
    n_vent: float = 0.5

    internal_gain_w_m2: float = 5.0
    gain_area: float = 151.5
    g_win: float = 0.6
    frame_factor: float = 0.7
    shading_factor: float = 0.9
    use_solar_gains: bool = True

    dhw_kwh_year: float = 2000.0

    def h_transmission(self):
        """Transmission heat loss coefficient [W/K]."""
        wall_net = self.wall_gross - self.win_area - self.door_area
        h = (wall_net * self.u_wall + self.win_area * self.u_win +
             self.door_area * self.u_door + self.roof_area * self.u_roof)
        a_env = self.wall_gross + self.roof_area
        return h + self.u_thermal_bridge * a_env

    def h_ventilation(self):
        """Ventilation heat loss coefficient [W/K]."""
        return 0.34 * self.n_vent * self.air_volume

    def h_total(self):
        """Total heat loss coefficient [W/K]."""
        return self.h_transmission() + self.h_ventilation()


_DHW_SHAPE = np.array([0.2, 0.1, 0.1, 0.1, 0.2, 0.6, 1.6, 2.0, 1.4, 0.8, 0.6, 0.6,
                       0.8, 0.7, 0.5, 0.5, 0.7, 1.2, 1.8, 1.8, 1.2, 0.8, 0.5, 0.3])
_DHW_SHAPE = _DHW_SHAPE / _DHW_SHAPE.mean()


def carnot_cop(t_air, t_flow, eta=0.5, pinch_evap=5.0, pinch_cond=5.0, dT_air=3.0):
    """COP = eta * T_cond / (T_cond - T_evap), temperatures in K."""
    t_evap = np.asarray(t_air, float) - dT_air - pinch_evap + 273.15
    t_cond = t_flow + pinch_cond + 273.15
    return np.clip(eta * t_cond / (t_cond - t_evap), 1.5, 6.0)


@dataclass
class HeatPumpSettings:
    """Heat pump settings used by the reference system."""
    q_max: float = 4.95
    t_flow_space: float = 35.0
    t_flow_dhw: float = 55.0
    backup_kw: float = 0.0
    t_cutoff: float = -20.0

    eta_carnot: float = 0.50
    pinch_evap: float = 5.0
    pinch_cond: float = 5.0
    dT_air: float = 3.0
    cop_fn: Optional[Callable] = None

    def cop(self, t_air, t_flow):
        """COP for given outdoor air and flow temperatures."""
        if self.cop_fn is not None:
            return np.asarray(self.cop_fn(np.asarray(t_air, float), t_flow), float)
        return carnot_cop(t_air, t_flow, self.eta_carnot, self.pinch_evap, self.pinch_cond, self.dT_air)


def cop_from_teammate_model(hp, dT_air=3.0, Tw1=30.0):
    """Wrap a HeatPump object from heat_pump_model_v0 as a COP function."""
    def cop_fn(t_air, t_flow):
        return np.array([hp.run(t, t - dT_air, Tw1, t_flow)["COP"] for t in t_air])
    return cop_fn


def load_data(folder=DATA_DIR):
    """Hourly table of weather, PV generation and household electricity demand."""
    folder = Path(folder)
    m = pd.read_csv(folder / "karlsruhe_merged_hourly.csv")
    t_utc = pd.to_datetime(m["timestamp_utc"], utc=True)
    t_loc = t_utc.dt.tz_convert("Europe/Berlin").dt.tz_localize(None)

    dem = pd.read_csv(folder / "demand_hourly.csv")
    dem["timestamp_local"] = pd.to_datetime(dem["timestamp_local"], format="%Y-%m-%dT%H")
    dem = dem.set_index("timestamp_local")
    elec = dem["elec_kwh"].reindex(t_loc).ffill().to_numpy()

    df = pd.DataFrame({
        "time_utc": t_utc, "time_local": t_loc,
        "temp_air": m["temp_air"], "ghi": m["ghi"], "dni": m["dni"], "dhi": m["dhi"],
        "pv_ac_kwh": m["pv_ac_kwh"],
        "price_ct": m["electricity_day_ahead_ct_per_kwh"],
        "elec_kwh": elec,
    })
    return df.set_index("time_local")


def _vertical_irradiance(df, azimuth):
    """Irradiance on a vertical wall facing the given azimuth [kW/m2]."""
    import pvlib
    loc = pvlib.location.Location(49.0069, 8.4037, tz="UTC", altitude=115)
    mid = pd.DatetimeIndex(df["time_utc"] + pd.Timedelta(minutes=30))
    sp = loc.get_solarposition(mid)
    ex = pvlib.irradiance.get_extra_radiation(mid)
    p = pvlib.irradiance.get_total_irradiance(
        90, azimuth, sp["apparent_zenith"], sp["azimuth"],
        df["dni"].to_numpy(), df["ghi"].to_numpy(), df["dhi"].to_numpy(),
        dni_extra=ex, model="haydavies", albedo=0.2)
    return p["poa_global"].fillna(0).clip(lower=0).to_numpy() / 1000


def make_heat_demand(df, house=House()):
    """Add hourly space heating, hot water and total heat demand [kWh]."""
    d = df.copy()
    T = d["temp_air"].to_numpy(float)

    q_loss = house.h_total() * (house.t_in - T) / 1000
    q_int = house.internal_gain_w_m2 * house.gain_area / 1000
    q_sol = np.zeros(len(d))
    if house.use_solar_gains:
        a_s = house.win_area * house.win_south_share
        a_n = house.win_area - a_s
        k = house.g_win * house.frame_factor * house.shading_factor
        q_sol = k * (a_s * _vertical_irradiance(d, 180) + a_n * _vertical_irradiance(d, 0))

    d["heat_space_kwh"] = np.maximum(0.0, q_loss - q_int - q_sol)

    hour = d.index.hour.to_numpy()
    d["heat_dhw_kwh"] = house.dhw_kwh_year / len(d) * _DHW_SHAPE[hour]
    d["heat_kwh"] = d["heat_space_kwh"] + d["heat_dhw_kwh"]
    return d


def run_reference(d, hp=HeatPumpSettings()):
    """Run the demand-driven reference system; returns hourly results and KPIs."""
    T = d["temp_air"].to_numpy(float)
    space = d["heat_space_kwh"].to_numpy(float)
    dhw = d["heat_dhw_kwh"].to_numpy(float)
    demand = space + dhw
    elec = d["elec_kwh"].to_numpy(float)
    pv = d["pv_ac_kwh"].to_numpy(float)

    cop_space = hp.cop(T, hp.t_flow_space)
    cop_dhw = hp.cop(T, hp.t_flow_dhw)

    cap = np.where(T < hp.t_cutoff, 0.0, hp.q_max)
    q_hp = np.minimum(demand, cap)
    share = np.divide(q_hp, demand, out=np.zeros_like(demand), where=demand > 0)
    p_hp = space * share / cop_space + dhw * share / cop_dhw
    q_backup = np.minimum(demand - q_hp, hp.backup_kw)
    q_unmet = demand - q_hp - q_backup
    p_heat = p_hp + q_backup

    load = elec + p_heat
    pv_used = np.minimum(pv, load)
    feed_in = pv - pv_used
    grid = load - pv_used
    pv_to_heat = np.minimum(p_heat, np.maximum(pv - elec, 0.0))
    grid_heat = p_heat - pv_to_heat

    r = d.copy()
    r["cop_space"], r["cop_dhw"] = cop_space, cop_dhw
    r["q_hp"], r["q_backup"], r["q_unmet"] = q_hp, q_backup, q_unmet
    r["p_hp"], r["p_backup"], r["p_heat"] = p_hp, q_backup, p_heat
    r["load"], r["pv_used"], r["feed_in"] = load, pv_used, feed_in
    r["grid_import"], r["pv_to_heat"], r["grid_import_heat"] = grid, pv_to_heat, grid_heat

    assert np.abs(demand - q_hp - q_backup - q_unmet).max() < 1e-9, "heat balance does not close"
    assert np.abs(load - pv_used - grid).max() < 1e-9, "electricity balance does not close"
    assert np.abs(pv - pv_used - feed_in).max() < 1e-9, "PV balance does not close"

    return r, kpis(r)


def kpis(r):
    """Key performance indicators of the reference system."""
    q_hp_sum, p_hp_sum = r["q_hp"].sum(), r["p_hp"].sum()
    return {

        "PV self-consumption rate [-]": r["pv_used"].sum() / r["pv_ac_kwh"].sum(),
        "Heat pump grid import [kWh]": r["grid_import_heat"].sum(),
        "Peak thermal power delivered [kW]": (r["q_hp"] + r["q_backup"]).max(),

        "Space heating demand [kWh]": r["heat_space_kwh"].sum(),
        "Hot water demand [kWh]": r["heat_dhw_kwh"].sum(),
        "Heat from heat pump [kWh]": q_hp_sum,
        "Heat from backup [kWh]": r["q_backup"].sum(),
        "Unmet heat [kWh]": r["q_unmet"].sum(),
        "Heat pump electricity [kWh]": p_hp_sum,
        "Seasonal COP (heat pump) [-]": q_hp_sum / p_hp_sum if p_hp_sum else float("nan"),
        "Peak heat pump electric power [kW]": r["p_hp"].max(),
        "Household electricity [kWh]": r["elec_kwh"].sum(),
        "PV generation [kWh]": r["pv_ac_kwh"].sum(),
        "PV used on site [kWh]": r["pv_used"].sum(),
        "PV to heating [kWh]": r["pv_to_heat"].sum(),
        "PV feed-in [kWh]": r["feed_in"].sum(),
        "Total grid import [kWh]": r["grid_import"].sum(),
        "Autarky (whole house) [-]": r["pv_used"].sum() / r["load"].sum(),
    }


def plot_weeks(r, filename=HERE / "reference_weeks.png"):
    """Plot a winter and a summer week."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(13, 7), sharex="col")
    for j, (name, start) in enumerate({"Winter week": "2026-01-12", "Summer week": "2026-07-13"}.items()):
        w = r.loc[start:str(pd.Timestamp(start) + pd.Timedelta(days=7))]
        a = ax[0, j]
        a.stackplot(w.index, w["q_hp"], w["q_backup"], w["q_unmet"],
                    labels=["Heat pump", "Backup", "Unmet"], alpha=0.8)
        a.plot(w.index, w["heat_kwh"], "k", lw=1, label="Heat demand")
        a.set_title(name); a.set_ylabel("Heat [kW]"); a.legend(loc="upper right", fontsize=8)
        b = ax[1, j]
        b.plot(w.index, w["load"], lw=1, label="Electric load (house + heat)")
        b.plot(w.index, w["pv_ac_kwh"], lw=1, label="PV")
        b.set_ylabel("Electric power [kW]"); b.legend(loc="upper right", fontsize=8)
        for tl in a.get_xticklabels() + b.get_xticklabels():
            tl.set_rotation(30)
    fig.suptitle("Reference system without PCM storage")
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    return filename


if __name__ == "__main__":
    house = House()
    hp = HeatPumpSettings()

    print(f"House: H = {house.h_total():.1f} W/K "
          f"(transmission {house.h_transmission():.1f} + ventilation {house.h_ventilation():.1f})")

    data = load_data()
    data = make_heat_demand(data, house)
    data[["temp_air", "heat_space_kwh", "heat_dhw_kwh", "heat_kwh", "elec_kwh"]].round(4).to_csv(
        HERE / "heat_demand_hourly.csv", date_format="%Y-%m-%dT%H")

    res, k = run_reference(data, hp)
    res.to_csv(HERE / "reference_results.csv", date_format="%Y-%m-%dT%H")
    pd.Series(k, name="value").round(3).to_csv(HERE / "reference_kpis.csv", header=True)

    print("\nKPIs (reference system, no PCM)")
    for name, v in k.items():
        print(f"  {name:<40s} {v:>12.3f}")
    if k["Unmet heat [kWh]"] > 0:
        print("\nWARNING: unmet heat > 0 (heat pump too small and no backup heater set).")
    if "--plot" in sys.argv:
        print("saved", plot_weeks(res))