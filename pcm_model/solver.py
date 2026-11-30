"""
Shared 2D enthalpy solver on an arbitrary Domain (cell-centred finite volume, explicit).

Face rules (physics-to-geometry conversion):
  PCM  | PCM      conductive flux, harmonic-mean conductivity over a distance dx (or dy)
  PCM  | element   fixed-temperature (Dirichlet) element: conductivity of the PCM cell over dx/2
  anything else    no flux  -> tank walls are adiabatic (Neumann) automatically
charge_2d / discharge_2d (charge.py, discharge.py) are thin wrappers around run_2d().
"""
import bisect

import numpy as np

from .geometry import Domain
from .pcm_characteristics import PCM
from .soc import (
    enthalpy_from_state_of_charge,
    mean_state_of_charge,
    state_of_charge,
    state_of_charge_rate,
    temperature_from_enthalpy,
)


def _face_masks(domain: Domain):
    """Float masks of the faces between PCM-PCM, PCM-element and element-PCM cells, per direction."""
    P, E = domain.pcm, domain.element
    return {
        "pp_x": (P[:-1, :] & P[1:, :]).astype(float),
        "pt_x": (P[:-1, :] & E[1:, :]).astype(float),
        "tp_x": (E[:-1, :] & P[1:, :]).astype(float),
        "pp_y": (P[:, :-1] & P[:, 1:]).astype(float),
        "pt_y": (P[:, :-1] & E[:, 1:]).astype(float),
        "tp_y": (E[:, :-1] & P[:, 1:]).astype(float),
    }


def stable_dt(domain: Domain, material: PCM, masks=None, safety=0.8):
    """Explicit stability limit from the worst PCM cell (element faces count double: distance dx/2)."""
    m = masks or _face_masks(domain)
    nx, ny = domain.nx, domain.ny
    w_left, w_right = np.zeros((nx, ny)), np.zeros((nx, ny))
    w_below, w_above = np.zeros((nx, ny)), np.zeros((nx, ny))
    w_left[1:, :] = m["pp_x"] + 2 * m["tp_x"]
    w_right[:-1, :] = m["pp_x"] + 2 * m["pt_x"]
    w_below[:, 1:] = m["pp_y"] + 2 * m["tp_y"]
    w_above[:, :-1] = m["pp_y"] + 2 * m["pt_y"]
    coefficient = (w_left + w_right) / domain.dx**2 + (w_below + w_above) / domain.dy**2
    alpha_max = max(material.k_s / (material.rho * material.c_s),
                    material.k_l / (material.rho * material.c_l))
    return safety / (alpha_max * coefficient[domain.pcm].max())


def run_2d(domain, T_htf, *, charging, f_init, target_soc, t_max, min_rate_pct_per_h,
           window, snap_dt, record_every, material):
    if domain.n_elements == 0:
        raise ValueError("The domain has no HTF elements, so nothing drives the simulation")
    nx, ny, dx, dy = domain.nx, domain.ny, domain.dx, domain.dy
    P, E = domain.pcm, domain.element
    Pf = P.astype(float)
    m = _face_masks(domain)
    pp_x, pt_x, tp_x, pp_y, pt_y, tp_y = (m[k] for k in ("pp_x", "pt_x", "tp_x", "pp_y", "pt_y", "tp_y"))
    heat_sign_x, heat_sign_y = tp_x - pt_x, tp_y - pt_y     # picks "flux into the PCM" on element faces

    dt = stable_dt(domain, material, m)
    n_max = int(t_max / dt)

    h = np.full((nx, ny), enthalpy_from_state_of_charge(f_init, material))
    energy_initial = material.rho * dx * dy * h[P].sum()     # J per metre depth
    energy_in = 0.0
    t_hist, soc_hist = [0.0], [f_init]
    snapshots = []
    next_snapshot = 0.0
    reason, t_done = "t_max reached", None

    def snapshot(t_now):
        T_snap = temperature_from_enthalpy(h, material)
        T_snap[E] = T_htf
        f_snap = np.where(P, state_of_charge(h, material), np.nan).astype(np.float32)
        snapshots.append((t_now, f_snap, np.where(domain.inside, T_snap, np.nan).astype(np.float32)))

    for step in range(1, n_max + 1):
        T = temperature_from_enthalpy(h, material)
        T[E] = T_htf
        k = material.k_s + (material.k_l - material.k_s) * state_of_charge(h, material)

        kL, kR = k[:-1, :], k[1:, :]
        G_x = (pp_x * (2 * kL * kR / (kL + kR)) + 2 * (pt_x * kL + tp_x * kR)) / dx
        kB, kT = k[:, :-1], k[:, 1:]
        G_y = (pp_y * (2 * kB * kT / (kB + kT)) + 2 * (pt_y * kB + tp_y * kT)) / dy

        F_x = -G_x * (T[1:, :] - T[:-1, :])                  # flux in +x through each interior face
        F_y = -G_y * (T[:, 1:] - T[:, :-1])

        div = np.zeros((nx, ny))
        div[:-1, :] -= F_x / dx
        div[1:, :] += F_x / dx
        div[:, :-1] -= F_y / dy
        div[:, 1:] += F_y / dy

        h += (dt / material.rho) * Pf * div
        energy_in += (dy * (F_x * heat_sign_x).sum() + dx * (F_y * heat_sign_y).sum()) * dt

        if step % record_every:
            continue
        t_now = step * dt
        soc = mean_state_of_charge(h, material, mask=P)
        if snap_dt is not None and t_now >= next_snapshot:
            snapshot(t_now)
            next_snapshot += snap_dt

        rate = None
        i0 = bisect.bisect_left(t_hist, t_now - window)
        if i0 < len(t_hist) and t_now - t_hist[i0] >= 0.9 * window:
            rate = state_of_charge_rate(soc, soc_hist[i0], t_now - t_hist[i0])

        t_hist.append(t_now)
        soc_hist.append(soc)
        if (charging and soc >= target_soc) or (not charging and soc <= target_soc):
            reason, t_done = "target SoC reached", t_now
            break
        if min_rate_pct_per_h is not None and rate is not None and rate < min_rate_pct_per_h:
            reason, t_done = f"rate fell below {min_rate_pct_per_h} %/h", t_now
            break

    if snap_dt is not None:
        snapshot(t_hist[-1])
    energy_end = material.rho * dx * dy * h[P].sum()
    T_final = temperature_from_enthalpy(h, material)
    T_final[E] = T_htf
    return {
        "t": np.array(t_hist),
        "soc": np.array(soc_hist),
        "snaps": snapshots,
        "reason": reason,
        "t_done": t_done,
        "dt": dt,
        "f": np.where(P, state_of_charge(h, material), np.nan),
        "T": np.where(domain.inside, T_final, np.nan),
        "domain": domain,
        "T_htf": T_htf,
        "T_m": material.T_m,
        "energy_err": abs((energy_end - energy_initial) - energy_in) / max(abs(energy_in), 1e-30),
    }