"""
1D model of a sandwich PCM store (geometry.sandwich with outer_plates=True), fast enough for a
year of hourly operation.

Every PCM layer sits between two HTF plates, so it is symmetric about its mid-plane: one
half-layer, plate on one side (fixed temperature, as in the 2D solver) and adiabatic mid-plane on
the other, describes the whole store. Results are scaled by the number of half-layers
(2 * n_layers) and the plate area.

Time stepping is implicit (Voller's enthalpy iteration), so steps of minutes are stable. The
enthalpy, temperature and state-of-charge conventions are those of soc.py.

Ambient loss: the casing loses ua [W/K] * (T_store - T_ambient), spread evenly over the PCM
(lumped: the casing is assumed to be at the local PCM temperature). ua = 0 gives an adiabatic store,
as in the 2D solver.
"""
import numpy as np
from scipy.linalg import solve_banded

from .pcm_characteristics import PCM, DEFAULT_MATERIAL
from .soc import enthalpy_from_state_of_charge, state_of_charge, temperature_from_enthalpy


class SandwichStore:
    """
    n_layers        number of PCM layers
    pcm_thickness   thickness of one PCM layer [m]
    plate_area      area of one face of one layer [m^2] (plate length x plate depth)
    n_cells         cells across one half-layer
    dt              largest implicit time step [s]
    ua              heat-loss coefficient of the whole casing [W/K]
    T_ambient       temperature around the store [degC]
    """

    def __init__(self, n_layers, pcm_thickness, plate_area, *, material: PCM = DEFAULT_MATERIAL,
                 soc_init=0.0, n_cells=10, dt=120.0, ua=0.0, T_ambient=20.0):
        if n_layers < 1 or pcm_thickness <= 0 or plate_area <= 0:
            raise ValueError("SandwichStore needs n_layers >= 1 and a positive thickness and plate area")
        self.material = material
        self.n_layers, self.pcm_thickness, self.plate_area = n_layers, pcm_thickness, plate_area
        self.n = n_cells
        self.dx = pcm_thickness / 2 / n_cells
        self.dt_max = dt
        self.face_area = 2 * n_layers * plate_area           # area of all half-layers together
        self.h = np.full(n_cells, float(enthalpy_from_state_of_charge(soc_init, material)))
        self.ua, self.T_ambient = ua, T_ambient
        self.g_loss = ua / self.face_area / n_cells          # per cell, per m^2 of half-layer [W/m^2K]
        self.loss_kwh = 0.0                                   # running total of ambient loss

    # ------------------------------------------------------------ properties
    @property
    def pcm_mass(self):
        """kg"""
        return self.material.rho * self.n_layers * self.pcm_thickness * self.plate_area

    @property
    def latent_capacity_kwh(self):
        return self.pcm_mass * self.material.L / 3.6e6

    @property
    def soc(self):
        return float(state_of_charge(self.h, self.material).mean())

    @property
    def temperature(self):
        return temperature_from_enthalpy(self.h, self.material)

    @property
    def energy_kwh(self):
        """Stored enthalpy relative to fully solid at T_m."""
        return (self.h.mean() - self.material.h_s) * self.pcm_mass / 3.6e6

    # ------------------------------------------------------------ one implicit step
    def _step(self, h_old, T_plate, dt):
        """Advance one step; return (new enthalpy, heat into the PCM through the plate in J/m^2).
        T_plate=None means the plate is idle (adiabatic)."""
        m, n, dx = self.material, self.n, self.dx
        f_old = state_of_charge(h_old, m)
        k = m.k_s + (m.k_l - m.k_s) * f_old                 # conductivity frozen over the step
        G = 2 * k[:-1] * k[1:] / (k[:-1] + k[1:]) / dx      # cell-cell conductances [W/m^2K]
        G0 = 0.0 if T_plate is None else k[0] / (dx / 2)    # plate-cell conductance
        cap = m.rho * dx / dt

        diag = np.zeros(n)
        diag[:-1] += G
        diag[1:] += G
        diag[0] += G0
        diag += self.g_loss
        ab = np.zeros((3, n))
        ab[0, 1:] = -G
        ab[2, :-1] = -G
        b_plate = np.full(n, self.g_loss * self.T_ambient)
        if T_plate is not None:
            b_plate[0] = G0 * T_plate

        f = f_old.copy()
        for _ in range(100):
            c = m.c_s + (m.c_l - m.c_s) * f
            ab[1] = diag + cap * c
            rhs = b_plate + cap * (h_old - m.h_s - m.L * f + c * m.T_m)
            T = solve_banded((1, 1), ab, rhs)
            f_new = np.clip(f + c * (T - m.T_m) / m.L, 0.0, 1.0)
            if np.abs(f_new - f).max() < 1e-8:
                break
            f = f_new

        # conservative update from the converged temperatures
        flux = np.zeros(n)
        q = G * (T[1:] - T[:-1])
        flux[:-1] += q
        flux[1:] -= q
        q_plate = 0.0
        if T_plate is not None:
            q_plate = G0 * (T_plate - T[0])
            flux[0] += q_plate
        q_loss = self.g_loss * (T - self.T_ambient)
        flux -= q_loss
        return h_old + flux / cap, q_plate * dt, q_loss.sum() * dt

    # ------------------------------------------------------------ operation
    def _run(self, T_plate, budget_kwh, seconds, sign):
        """Run with the plate at T_plate until `budget_kwh` has moved (sign +1 in, -1 out) or time is up."""
        budget = max(budget_kwh, 0.0) * 3.6e6 / self.face_area   # J/m^2
        moved, t = 0.0, 0.0
        while t < seconds - 1e-9 and moved < budget * (1 - 1e-6):
            dt = min(self.dt_max, seconds - t)
            h_new, e, loss = self._step(self.h, T_plate, dt)
            e *= sign
            if e <= 0:                                    # plate cannot drive heat that way
                break
            remaining = budget - moved
            if e > remaining:                             # shorten the last step to hit the budget
                dt_try, e_try = dt, e
                for _ in range(8):
                    dt_try *= remaining / e_try
                    h_new, e_try, loss = self._step(self.h, T_plate, dt_try)
                    e_try *= sign
                    if abs(e_try - remaining) < 1e-3 * remaining:
                        break
                dt, e = dt_try, e_try
            self.h, moved, t = h_new, moved + e, t + dt
            self.loss_kwh += loss * self.face_area / 3.6e6
        if t < seconds - 1e-9:
            self.rest(seconds - t)
        return moved * self.face_area / 3.6e6

    def charge(self, T_htf, budget_kwh, seconds=3600.0):
        """Take up to budget_kwh of heat from HTF at T_htf. Returns heat absorbed [kWh]."""
        return self._run(T_htf, budget_kwh, seconds, +1)

    def discharge(self, T_htf, budget_kwh, seconds=3600.0):
        """Give up to budget_kwh of heat to HTF at T_htf. Returns heat released [kWh]."""
        return self._run(T_htf, budget_kwh, seconds, -1)

    def rest(self, seconds=3600.0):
        """No HTF flow: heat only redistributes inside the layers."""
        if seconds > 0:
            self.h, _, loss = self._step(self.h, None, seconds)
            self.loss_kwh += loss * self.face_area / 3.6e6
