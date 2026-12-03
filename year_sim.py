"""
Hourly year simulation: PV + heat pump + optional PCM store, for one house.

Each hour, in this order:
  1. PV covers the household electricity first; any shortfall comes from the grid.
  2. Heat demand: heat pump at the heating supply temperature, powered by the remaining PV;
     then the PCM store (if any); then the heat pump on grid power; anything the heat pump
     cannot deliver (capacity limit) comes from an electric backup heater (COP 1, grid).
  3. PV still left over runs the heat pump at the (higher) charging temperature to charge the
     PCM, within the heat pump's remaining capacity in that hour. No charging in an hour the
     store discharged.
  4. Any PV left after that is exported. At negative prices it is curtailed (sell_buy_v0 rule).

The baseline is the same house without the store (store=None).
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from heat_pump_model_v0 import HeatPump

DATA_DIR = Path(__file__).parent / "grid_house_data_pull"


def load_data(data_dir=DATA_DIR):
    """Prices + PV (karlsruhe_merged_hourly.csv) joined with heat/electricity demand (demand_hourly.csv).

    The demand file is on a continuous local clock, the merged file follows real local time
    (DST), so they are joined on the local hour: the missing spring hour is dropped and the
    repeated autumn hour uses the same demand twice."""
    merged = pd.read_csv(data_dir / "karlsruhe_merged_hourly.csv")
    demand = pd.read_csv(data_dir / "demand_hourly.csv").set_index("timestamp_local")
    key = merged["timestamp_local"].str[:13]
    df = pd.DataFrame({
        "timestamp_local": merged["timestamp_local"],
        "price_ct": merged["electricity_day_ahead_ct_per_kwh"].to_numpy(),
        "pv_kwh": merged["pv_ac_kwh"].to_numpy(),
        "temp_air": merged["temp_air"].to_numpy(),
        "elec_kwh": demand.loc[key, "elec_kwh"].to_numpy(),
        "heat_kwh": demand.loc[key, "heat_kwh"].to_numpy(),
    })
    if df.isna().any().any():
        raise ValueError("Missing values after joining the data files")
    return df


@dataclass
class SystemConfig:
    T_supply: float = 35.0          # heating supply temperature for direct heat pump operation [degC]
    T_charge: float = 60.0          # heat pump outlet while charging the PCM (must exceed T_m) [degC]
    T_return: float = 30.0          # heating return water that the PCM heats up when discharging [degC]
    water_dT: float = 5.0           # condenser water temperature rise [K]
    air_dT: float = 3.0             # evaporator air temperature drop [K]
    import_surcharge_ct: float = 0.0  # grid fees/taxes added to the day-ahead price when buying [ct/kWh]


def simulate_year(data, store=None, hp=None, cfg=SystemConfig()):
    """Return an hourly DataFrame of energy flows (kWh per hour, costs in ct)."""
    hp = hp or HeatPump()
    if store is not None and cfg.T_charge <= store.material.T_m:
        raise ValueError("T_charge must be above the PCM melting temperature")
    n = len(data)
    cols = ("grid_import", "export", "curtailed", "hp_el_direct", "hp_el_charge", "backup_el",
            "heat_hp_direct", "heat_from_pcm", "heat_into_pcm", "pcm_loss", "soc", "cost_ct")
    out = {c: np.zeros(n) for c in cols}
    loss_prev = 0.0

    for i, (price, pv, Ta, elec, heat) in enumerate(zip(
            data["price_ct"].to_numpy(), data["pv_kwh"].to_numpy(), data["temp_air"].to_numpy(),
            data["elec_kwh"].to_numpy(), data["heat_kwh"].to_numpy())):
        direct = hp.run(Ta, Ta - cfg.air_dT, cfg.T_supply - cfg.water_dT, cfg.T_supply)
        q_max, cop = direct["Q_cond"], direct["COP"]

        # 1. household electricity
        grid = max(elec - pv, 0.0)
        pv_left = max(pv - elec, 0.0)

        # 2. heat demand
        q_pv = min(heat, q_max, pv_left * cop)
        pv_left -= q_pv / cop
        rest = heat - q_pv
        q_pcm = store.discharge(cfg.T_return, rest) if store is not None and rest > 0 else 0.0
        rest -= q_pcm
        q_grid = min(rest, q_max - q_pv)
        grid += q_grid / cop
        rest -= q_grid
        backup = max(rest, 0.0)
        grid += backup

        # 3. charge the PCM with leftover PV
        q_in, el_charge = 0.0, 0.0
        if store is not None:
            hp_free = 1.0 - (q_pv + q_grid) / q_max          # share of the hour the heat pump is free
            if q_pcm == 0.0 and pv_left > 0 and hp_free > 0:
                ch = hp.run(Ta, Ta - cfg.air_dT, cfg.T_charge - cfg.water_dT, cfg.T_charge)
                budget = min(pv_left * ch["COP"], ch["Q_cond"] * hp_free)
                q_in = store.charge(cfg.T_charge, budget)
                el_charge = q_in / ch["COP"]
                pv_left = max(pv_left - el_charge, 0.0)
            elif q_pcm == 0.0:
                store.rest()

        # 4. export
        exported = pv_left if price >= 0 else 0.0
        o = out
        o["grid_import"][i], o["export"][i], o["curtailed"][i] = grid, exported, pv_left - exported
        o["hp_el_direct"][i], o["hp_el_charge"][i], o["backup_el"][i] = (q_pv + q_grid) / cop, el_charge, backup
        o["heat_hp_direct"][i], o["heat_from_pcm"][i], o["heat_into_pcm"][i] = q_pv + q_grid, q_pcm, q_in
        o["cost_ct"][i] = grid * (price + cfg.import_surcharge_ct) - exported * price
        if store is not None:
            o["soc"][i] = store.soc
            o["pcm_loss"][i], loss_prev = store.loss_kwh - loss_prev, store.loss_kwh

    res = pd.DataFrame(out)
    res.insert(0, "timestamp_local", data["timestamp_local"].to_numpy())
    for c in ("pv_kwh", "elec_kwh", "heat_kwh", "price_ct"):
        res[c] = data[c].to_numpy()
    return res


def summarize(res):
    """Yearly totals [kWh, EUR] and ratios."""
    pv = res["pv_kwh"].sum()
    used_pv = pv - res["export"].sum() - res["curtailed"].sum()
    return {
        "PV produced [kWh]": pv,
        "PV self-consumption [%]": 100 * used_pv / pv,
        "grid import [kWh]": res["grid_import"].sum(),
        "export [kWh]": res["export"].sum(),
        "curtailed (negative price) [kWh]": res["curtailed"].sum(),
        "heat pump electricity [kWh]": res["hp_el_direct"].sum() + res["hp_el_charge"].sum(),
        "backup heater electricity [kWh]": res["backup_el"].sum(),
        "heat demand [kWh]": res["heat_kwh"].sum(),
        "heat from PCM [kWh]": res["heat_from_pcm"].sum(),
        "heat from PCM [% of demand]": 100 * res["heat_from_pcm"].sum() / res["heat_kwh"].sum(),
        "heat into PCM [kWh]": res["heat_into_pcm"].sum(),
        "PCM ambient loss [kWh]": res["pcm_loss"].sum(),
        "net electricity cost [EUR]": res["cost_ct"].sum() / 100,
    }
