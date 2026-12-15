# pcm

Simulation of a phase-change-material (PCM) heat store in a house with PV and an air-source
heat pump (Karlsruhe data). The store is charged with surplus PV through the heat pump and
discharged into the heating loop. A reference system without a store is the baseline.

## Setup

The project uses its own virtual environment (`.venv`, not Anaconda). Create it once, from the
project folder, with a python.org / Homebrew Python 3.12:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Then run scripts with `.venv/bin/python sim.py` (or `source .venv/bin/activate` first and use
`python`). In VS Code pick the interpreter `.venv/bin/python` (Python: Select Interpreter).

## Project layout

| Path | What it is |
|---|---|
| `pcm_model/` | The PCM store: materials, geometry, 2D / quasi-3D solver, 1D sandwich store, plots |
| `heatpump_model/heat_pump_model_v0.py` | Air-to-water heat pump (Carnot-fraction COP, air / water / size limits) |
| `year_sim.py` | Hourly year simulation: PV + heat pump + optional PCM store |
| `reference_system_model/` | Reference house without a store (own heat demand model, KPIs) |
| `grid_house_data_pull/` | Scripts that download / build the hourly input data, and the CSVs they produce |
| `sim.py` | Detailed 2D PCM runs: validation against theory, geometry preview, tube tank charge/discharge |
| `main.py` | Year with and without the sandwich store, side by side |
| `tests/` | pytest test suite |

## Running

All commands from the project folder. Figures and result CSVs go to `output/` (not in git).

```bash
.venv/bin/python sim.py                                  # 2D PCM simulations (~1 min)
PYTHONPATH=heatpump_model .venv/bin/python main.py       # year with / without the store (~1 min)
cd reference_system_model && ../.venv/bin/python reference_system_v0.py [--plot]
```

`main.py` still needs `PYTHONPATH=heatpump_model`, because `year_sim.py` imports the heat pump
module directly.

Input data (only needed to refresh it, needs internet):

```bash
cd grid_house_data_pull
../.venv/bin/python karlsruhe_prices.py     # day-ahead prices  -> karlsruhe_prices_hourly.csv
../.venv/bin/python karlsruhe_pv.py         # weather + PV      -> karlsruhe_pv_hourly.csv
../.venv/bin/python merge_data.py           # both together     -> karlsruhe_merged_hourly.csv
../.venv/bin/python demand.py               # BDEW demand       -> demand_hourly.csv
```

## Using the PCM model

### 2D / quasi-3D tank (`pcm_model.charge`, `pcm_model.discharge`)

Build a tank cross-section with its heat-transfer-fluid (HTF) elements, put it on a grid, then
charge or discharge it:

```python
from pcm_model.charge import charge
from pcm_model.discharge import discharge
from pcm_model.geometry import Circle, build_domain, ring, sandwich, single_tube
from pcm_model.pcm_characteristics import HTF, get_material

material = get_material("Paraffin")

# tube tank: ring of 6 tubes + one in the middle, 1 m long, 10 slices along the tubes
tank = Circle(radius=0.04)
tubes = ring(6, ring_radius=0.026, radius=0.004, center=tank.center) + single_tube(tank.center, 0.004)
domain = build_domain(tank, tubes, cell_size=1e-3, length=1.0, nz=10)

res = charge(domain, HTF(T_in=60.0, m_dot=0.014), material=material)
print(res["t_done"], res["soc"][-1], res["energy_err"])

# sandwich store: PCM layers between HTF plates
tank, plates = sandwich(n_layers=3, pcm_thickness=0.01, plate_thickness=0.002, length=0.05)
domain = build_domain(tank, plates, cell_size=1e-3)
res = discharge(domain, 30.0, material=material)   # a bare number = plates fixed at that temperature
```

- `htf` is either an `HTF` object (inlet temperature, total mass flow, film coefficient) or just a
  temperature. A finite flow needs a tube `length` in `build_domain`.
- Available geometry: tanks `Rectangle`, `Circle`; elements `Tube`, `Plate`; layouts
  `single_tube`, `inline_array`, `staggered_array`, `ring`, `sandwich`.
- `build_domain` raises an error for elements that overlap or are too small for the grid, and
  warns about poorly resolved tubes and plates that do not fall on cell edges.
- The result dictionary holds `t`, `soc`, `t_done`, `reason` (why it stopped), `T_out`, `power`,
  snapshots for plotting (`snap_dt=...`), and the energy-balance errors `energy_err` /
  `energy_err_fluid`.
- Plots: `pcm_model.plotting.plot_domain`, `plot_snapshots`, `plot_htf`, `animate`.
- `pcm_model.analytic.neumann_time` gives the exact 1D melting time, used for validation.

### 1D sandwich store for year simulations (`pcm_model.layer1d.SandwichStore`)

A fast 1D model of a sandwich store (implicit time steps), stepped hour by hour:

```python
from pcm_model.layer1d import SandwichStore

store = SandwichStore(n_layers=30, pcm_thickness=0.01, plate_area=0.75,
                      material=material, ua=2.0, T_ambient=20.0)
q_in = store.charge(60.0, budget_kwh=2.0)       # heat taken up in one hour [kWh]
q_out = store.discharge(30.0, budget_kwh=1.0)   # heat released in one hour [kWh]
store.rest()                                    # one hour without flow
print(store.soc, store.latent_capacity_kwh, store.loss_kwh)
```

### Materials and conversions

Materials are registered in `pcm_model/pcm_characteristics.py` (currently `"Paraffin"`); add a
`PCM(...)` there and to `MATERIALS` to use another one. `pcm_model.soc` converts between
enthalpy, temperature and state of charge.

## Tests

```bash
.venv/bin/python -m pytest
```

The suite (~20 s) checks the solver against the analytic Neumann solution, energy conservation
of the 2D solver and the 1D store, the geometry checks, the heat pump, and the energy balances of
the reference system and the year simulation. Tests marked `xfail` document known bugs; they
are strict, so when a bug is fixed pytest reports it and the marker should be removed.
