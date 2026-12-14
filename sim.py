"""Entry point. Run THIS file from the project folder (python main.py)."""
from pathlib import Path

import matplotlib.pyplot as plt

from pcm_model.analytic import neumann_time
from pcm_model.charge import charge
from pcm_model.discharge import discharge
from pcm_model.geometry import (Circle, Plate, Rectangle, build_domain, inline_array, ring,
                          single_tube, staggered_array)
from pcm_model.pcm_characteristics import HTF, get_material
from pcm_model.plotting import plot_domain, plot_htf, plot_snapshots  # , animate   (GIF export)

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

CELL_SIZE = 1e-3      # m; tubes need a radius of at least ~3 cells to be resolved


def describe(name, res):
    hours = res["t_done"] / 3600 if res["t_done"] is not None else res["t"][-1] / 3600
    fluid = res["energy_err_fluid"]
    fluid_text = f", fluid-side {fluid:.1e}" if fluid is not None else ""
    print(f"[{name}] stopped after {hours:.2f} h: {res['reason']}; SoC = {res['soc'][-1]:.2f}; "
          f"energy balance error {res['energy_err']:.1e}{fluid_text}")


def validate(material, T_hot=70.0, T_cold=30.0):
    """A plate covering one wall of a rectangular tank must reproduce the 1D Neumann solution."""
    pcm_length, height = 0.05, 0.04
    tank = Rectangle(pcm_length + CELL_SIZE, height)               # plate takes the first cell column
    domain = build_domain(tank, [Plate(0, 0, CELL_SIZE, height)], CELL_SIZE)

    alpha_l = material.k_l / (material.rho * material.c_l)
    alpha_s = material.k_s / (material.rho * material.c_s)
    ste_charge = material.c_l * (T_hot - material.T_m) / material.L
    ste_discharge = material.c_s * (material.T_m - T_cold) / material.L

    res = charge(domain, T_hot, material=material)
    print(f"[validation charge]    2D: {res['t_done'] / 3600:.2f} h, "
          f"Neumann: {neumann_time(pcm_length, ste_charge, alpha_l) / 3600:.2f} h")
    res = discharge(domain, T_cold, material=material)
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

    validate(material)
    preview_layouts()

    # ---- cylindrical tank: ring of 6 straight tubes + one in the middle, 1 m long ----
    tank = Circle(radius=0.04)
    tubes = ring(6, ring_radius=0.026, radius=0.004, center=tank.center) \
        + single_tube(tank.center, radius=0.004)
    domain = build_domain(tank, tubes, CELL_SIZE, length=1.0, nz=10)
    print(f"[case] {domain.describe()}")

    # HTF: all tubes in parallel, same inlet temperature, equal flow. The demo tank is small:
    # 2 g/s per tube is what ~0.22 kg/s (heat pump datasheet flow) gives in a tank with ~100 tubes.
    n_tubes = domain.n_elements
    m_dot = n_tubes * 0.002                                         # kg/s through this tank
    htf_charge = HTF(T_in=60.0, m_dot=m_dot)                        # heat pump supply temperature
    htf_discharge = HTF(T_in=30.0, m_dot=m_dot)                     # return water of the heating loop
    cutoff = dict(min_rate_pct_per_h=15.0, window=900.0)            # stop when SoC rate < 15 %/h

    ideal = charge(domain, HTF(T_in=60.0), material=material, **cutoff)
    describe("charge, ideal tubes (no cooling)", ideal)
    cooled = charge(domain, htf_charge, material=material, snap_dt=300.0, **cutoff)
    describe("charge, HTF cooling", cooled)
    emptied = discharge(domain, htf_discharge, material=material, snap_dt=300.0, **cutoff)
    describe("discharge, HTF heating", emptied)

    plot_snapshots(cooled, z_index=0, fname=OUTPUT_DIR / "charge_snapshots_inlet.png")
    plot_snapshots(cooled, z_index=-1, fname=OUTPUT_DIR / "charge_snapshots_outlet.png")
    plot_htf(cooled, fname=OUTPUT_DIR / "charge_htf.png")
    plot_htf(emptied, fname=OUTPUT_DIR / "discharge_htf.png")

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(ideal["t"] / 3600, ideal["soc"] * 100, "--", label="charge, ideal tubes")
    ax.plot(cooled["t"] / 3600, cooled["soc"] * 100, label="charge, HTF cooling")
    ax.plot(emptied["t"] / 3600, emptied["soc"] * 100, label="discharge, HTF heating")
    ax.set_xlabel("t [h]")
    ax.set_ylabel("SoC [%]")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "soc_vs_time.png", dpi=130)

    plt.show()


if __name__ == "__main__":
    main()
