# pcm
Project regarding PCM

## Setup

The project uses its own virtual environment (`.venv`, not Anaconda). Create it once, from the
project folder, with a python.org / Homebrew Python 3.12:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Then run scripts with `.venv/bin/python sim.py` (or `source .venv/bin/activate` first and use
`python`). In VS Code pick the interpreter `.venv/bin/python` (Python: Select Interpreter).

## PCM simulations

The 1D and 2D solvers share material properties from `pcm_model.pcm_characteristics`.
Select a registered material with `get_material()` and pass it to the operation you
want to run:

```python
from pcm_model.charge import charge_1d
from pcm_model.discharge import discharge_2d
from pcm_model.pcm_characteristics import get_material

material = get_material("Paraffin")
t, soc, completion_time = charge_1d(70.0, material=material)
result = discharge_2d(
    0.05, 0.04, 50, 40, wall_mask, 30.0, material=material
)
```

`charge_1d`/`discharge_1d` return time, state-of-charge, and completion time.
The 2D operations return the solver result dictionary, including its SoC history.
Use `pcm_model.soc` for enthalpy, temperature, and state-of-charge conversions.
The simulation code is maintained in `charge.py` and `discharge.py`; the former
`heatsim1Dstefan.py` and `heatsim2Dstefan.py` modules have been removed.
