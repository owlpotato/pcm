"""
Year simulation of a house with PV, a heat pump and a sandwich PCM store (Karlsruhe data).

Runs the year twice, without and with the store, and reports how much the store changed:
grid import, PV self-consumption, cost, heat delivered from the PCM.
Run from the project folder:  python main.py
"""
import time
from pathlib import Path

import matplotlib.pyplot as plt

from heat_pump_model_v0 import HeatPump
from pcm_model.layer1d import SandwichStore
from pcm_model.pcm_characteristics import get_material
from year_sim import SystemConfig, load_data, simulate_year, summarize

OUTPUT_DIR = Path(__file__).parent / "output"

# ---- PCM store: sandwich of PCM layers between HTF plates -----------------------------
MATERIAL = "Paraffin"
N_LAYERS = 30            # PCM layers
PCM_THICKNESS = 0.01     # m, per layer
PLATE_AREA = 0.75        # m^2, one face of one layer
UA = 2.0                 # W/K, heat-loss coefficient of the casing (0 = perfectly insulated)
T_AMBIENT = 20.0         # degC, where the store stands (e.g. heated basement)

# ---- system --------------------------------------------------------------------------
CONFIG = SystemConfig(
    T_supply=35.0,             # heating supply temperature
    T_charge=60.0,             # heat pump outlet when charging the PCM
    T_return=30.0,             # heating return water heated by the PCM
    import_surcharge_ct=0.0,   # grid fees/taxes on top of day-ahead when buying, ct/kWh
)


def make_store():
    return SandwichStore(N_LAYERS, PCM_THICKNESS, PLATE_AREA, material=get_material(MATERIAL),
                         ua=UA, T_ambient=T_AMBIENT)


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    data = load_data()
    store = make_store()
    print(f"Store: {N_LAYERS} x {PCM_THICKNESS * 1e3:.0f} mm {MATERIAL}, {store.pcm_mass:.0f} kg, "
          f"latent capacity {store.latent_capacity_kwh:.1f} kWh, UA {UA} W/K")

    t0 = time.time()
    base = simulate_year(data, None, HeatPump(), CONFIG)
    with_pcm = simulate_year(data, store, HeatPump(), CONFIG)
    print(f"Simulated {len(data)} hours in {time.time() - t0:.0f} s\n")

    s0, s1 = summarize(base), summarize(with_pcm)
    print(f"{'':36s}{'no PCM':>12s}{'with PCM':>12s}{'change':>12s}")
    for key in s0:
        print(f"{key:36s}{s0[key]:12.1f}{s1[key]:12.1f}{s1[key] - s0[key]:+12.1f}")
    cycles = s1["heat from PCM [kWh]"] / store.latent_capacity_kwh
    eff = 100 * s1["heat from PCM [kWh]"] / max(s1["heat into PCM [kWh]"], 1e-9)
    print(f"\nEquivalent full cycles: {cycles:.0f}; heat out / heat in: {eff:.0f} %")

    with_pcm.to_csv(OUTPUT_DIR / "year_with_pcm.csv", index=False)
    base.to_csv(OUTPUT_DIR / "year_no_pcm.csv", index=False)
    plot(base, with_pcm)


def plot(base, with_pcm):
    month = with_pcm["timestamp_local"].str[:7]
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)
    monthly = with_pcm.groupby(month)[["heat_from_pcm", "heat_into_pcm", "pcm_loss"]].sum()
    monthly["grid saved"] = (base.groupby(month)["grid_import"].sum()
                             - with_pcm.groupby(month)["grid_import"].sum())
    monthly.plot.bar(ax=axes[0])
    axes[0].set_ylabel("kWh per month")
    axes[0].set_title("PCM store, monthly")
    axes[1].plot(with_pcm["soc"].to_numpy() * 100, lw=0.4)
    axes[1].set_xlabel("hour of the year")
    axes[1].set_ylabel("PCM SoC [%]")
    axes[1].set_xlim(0, len(with_pcm))
    axes[1].set_ylim(0, 100)
    fig.savefig(OUTPUT_DIR / "year_pcm.png", dpi=130)


if __name__ == "__main__":
    main()
