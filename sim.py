"""Entry point. Run THIS file from the project folder (python main.py)."""
from pathlib import Path

import matplotlib.pyplot as plt

from pcm_model.analytic import neumann_time
from pcm_model.charge import charge_2d
from pcm_model.discharge import discharge_2d
from pcm_model.geometry import (Circle, Plate, Rectangle, build_domain, inline_array, ring,
                          single_tube, staggered_array)
from pcm_model.pcm_characteristics import get_material
from pcm_model.plotting import plot_domain, plot_snapshots  # , animate   (GIF export)

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

CELL_SIZE = 1e-3      # m; tubes need a radius of at least ~3 cells to be resolved


def describe(name, res):
    hours = res["t_done"] / 3600 if res["t_done"] is not None else res["t"][-1] / 3600
    print(f"[{name}] stopped after {hours:.2f} h: {res['reason']}; "
          f"SoC = {res['soc'][-1]:.2f}; energy balance error {res['energy_err']:.1e}")


def validate(material, T_hot=70.0, T_cold=30.0):
    """A plate covering one wall of a rectangular tank must reproduce the 1D Neumann solution."""
    pcm_length, height = 0.05, 0.04
    tank = Rectangle(pcm_length + CELL_SIZE, height)               # plate takes the first cell column
    domain = build_domain(tank, [Plate(0, 0, CELL_SIZE, height)], CELL_SIZE)

    alpha_l = material.k_l / (material.rho * material.c_l)
    alpha_s = material.k_s / (material.rho * material.c_s)
    ste_charge = material.c_l * (T_hot - material.T_m) / material.L
    ste_discharge = material.c_s * (material.T_m - T_cold) / material.L

    res = charge_2d(domain, T_hot, material=material)
    print(f"[validation charge]    2D: {res['t_done'] / 3600:.2f} h, "
          f"Neumann: {neumann_time(pcm_length, ste_charge, alpha_l) / 3600:.2f} h")
    res = discharge_2d(domain, T_cold, material=material)
    print(f"[validation discharge] 2D: {res['t_done'] / 3600:.2f} h, "
          f"Neumann: {neumann_time(pcm_length, ste_discharge, alpha_s) / 3600:.2f} h")


def preview_layouts():
    """Draw a few geometries to check them before simulating anything."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)

    rect = Rectangle(0.08, 0.05)
    tubes = inline_array(3, 2, pitch_x=0.024, pitch_y=0.024, radius=0.004, center=rect.center)
    plot_domain(build_domain(rect, tubes, CELL_SIZE), axes[0], "rectangle, in-line 3 x 2")

    tubes = staggered_array(3, 3, pitch=0.022, radius=0.004, center=rect.center)
    plot_domain(build_domain(rect, tubes, CELL_SIZE), axes[1], "rectangle, staggered 3 x 3")

    circ = Circle(0.04)
    tubes = ring(6, 0.026, 0.004, circ.center) + single_tube(circ.center, 0.004)
    plot_domain(build_domain(circ, tubes, CELL_SIZE), axes[2], "circle, ring of 6 + centre tube")

    fig.savefig(OUTPUT_DIR / "geometry_preview.png", dpi=130)


def main():
    material = get_material("Paraffin")
    T_hot, T_cold = 70.0, 30.0

    validate(material, T_hot, T_cold)
    preview_layouts()

    # ---- case: cylindrical tank (circular cross-section), ring of 6 tubes + one in the middle ----
    tank = Circle(radius=0.04)
    tubes = ring(6, ring_radius=0.026, radius=0.004, center=tank.center) \
        + single_tube(tank.center, radius=0.004)
    domain = build_domain(tank, tubes, CELL_SIZE)
    print(f"[case] {domain.describe()}")

    # a rate cutoff of 25 %/h means: stop once the storage absorbs/releases less than that
    charge = charge_2d(domain, T_hot, material=material, min_rate_pct_per_h=25.0,
                       window=600.0, snap_dt=300.0)
    describe("charge", charge)
    plot_snapshots(charge, fname=OUTPUT_DIR / "charge_snapshots.png")

    discharge = discharge_2d(domain, T_cold, material=material, min_rate_pct_per_h=25.0,
                             window=600.0, snap_dt=300.0)
    describe("discharge", discharge)
    plot_snapshots(discharge, fname=OUTPUT_DIR / "discharge_snapshots.png")

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(charge["t"] / 3600, charge["soc"] * 100, label="charge")
    ax.plot(discharge["t"] / 3600, discharge["soc"] * 100, label="discharge")
    ax.set_xlabel("t [h]")
    ax.set_ylabel("SoC [%]")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "soc_vs_time.png", dpi=130)

    plt.show()


if __name__ == "__main__":
    main()