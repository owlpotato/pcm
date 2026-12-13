import math
from dataclasses import dataclass


@dataclass(frozen=True)
class PCM:
    name: str
    rho: float
    c_s: float
    c_l: float
    k_s: float
    k_l: float
    L: float
    T_m: float

    @property
    def h_s(self):
        return self.c_s * self.T_m

    @property
    def h_l(self):
        return self.h_s + self.L

paraffin = PCM("Paraffin", 800, 2000, 2200, 0.24, 0.20, 200e3, 50.0)

MATERIALS = {paraffin.name: paraffin}
DEFAULT_MATERIAL = paraffin


def get_material(name: str = "Paraffin") -> PCM:
    """Return a registered PCM material by name."""
    try:
        return MATERIALS[name]
    except KeyError:
        available = ", ".join(sorted(MATERIALS))
        raise ValueError(f"Unknown PCM material {name!r}. Available materials: {available}") from None


@dataclass(frozen=True)
class HTF:
    """
    Heat-transfer fluid in the tubes. All tubes are straight, connected in parallel, fed with the same
    inlet temperature, and share the total flow equally. The defaults m_dot = inf and h = inf mean
    "tube wall at the inlet temperature everywhere" (fixed-temperature tubes).
    """
    T_in: float                     # inlet temperature, identical for every tube        [degC]
    m_dot: float = math.inf         # total mass flow through the tank, split equally    [kg/s]
    c_p: float = 4186.0             # specific heat of the fluid                         [J/(kg K)]
    h: float = math.inf             # fluid-side heat transfer coefficient               [W/(m^2 K)]

    def __post_init__(self):
        if self.m_dot <= 0 or self.c_p <= 0 or self.h <= 0:
            raise ValueError("m_dot, c_p and h must be positive (use math.inf for 'ideal')")

    @property
    def finite_flow(self):
        return math.isfinite(self.m_dot)

    def heat_capacity_rate_per_tube(self, n_tubes):
        """m_dot * c_p of one tube [W/K]."""
        return self.m_dot / n_tubes * self.c_p
