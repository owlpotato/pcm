"""
Quasi-3D enthalpy solver on a Domain (cell-centred finite volume, explicit in time).

The cross-section is solved in every axial slice k = 0 .. nz-1. Slices exchange heat only through the
fluid in the tubes (no axial conduction in the PCM). With nz = 1 and no tube length this is the plain
2D model, per metre of depth.

Face rules:
  PCM | PCM       conduction, harmonic-mean conductivity over dx (or dy)
  PCM | tube cell  series resistance: fluid film 1/h plus half a PCM cell, d / (2 k).  h = inf gives a
                   fixed-temperature tube (Dirichlet).
  anything else    no flux  ->  tank walls and end caps are adiabatic (Neumann) automatically
Fluid: T_f is marched along each tube slice by slice from the common inlet temperature (march_htf).
"""
import bisect
import warnings

import numpy as np
from scipy import sparse

from .geometry import Domain
from .pcm_characteristics import HTF, PCM
from .soc import (
    enthalpy_from_state_of_charge,
    mean_state_of_charge,
    state_of_charge,
    state_of_charge_rate,
    temperature_from_enthalpy,
)


def march_htf(T_in, U_len, S_len, heat_capacity_rate, dz):
    """
    Quasi-steady fluid temperature along the tubes, one slice after the other.

    U_len : (n_tubes, nz)  sum over a slice's tube faces of U * face length   [W/(m K)]
    S_len : (n_tubes, nz)  the same sum weighted with the adjacent PCM temperature [W/m]
    The heat into the PCM per metre of tube is  q' = U_len * T_f - S_len,  with T_f the slice-mean
    fluid temperature, and  m*c_p*(T_in - T_out) = q' * dz  for the slice. Solved exactly per slice.
    Returns T_f (n_tubes, nz) slice means and the outlet temperature (n_tubes,).
    """
    n_tubes, nz = U_len.shape
    T_f = np.empty((n_tubes, nz))
    T_i = np.full(n_tubes, float(T_in))
    for k in range(nz):
        beta = U_len[:, k] * dz / heat_capacity_rate
        T_o = (T_i * (1 - beta / 2) + dz * S_len[:, k] / heat_capacity_rate) / (1 + beta / 2)
        T_f[:, k] = 0.5 * (T_i + T_o)
        T_i = T_o
    return T_f, T_i


def _face_masks(domain: Domain):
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
    """Explicit stability limit from the worst PCM cell (tube faces count double, as for h = inf)."""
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


def _interface_faces(domain: Domain):
    """
    List every face between a PCM cell and a tube cell once:
    flat index of the PCM cell, tube id, face length, distance between the two cell centres.
    """
    P, E, eid = domain.pcm, domain.element, domain.element_id
    ny, dx, dy = domain.ny, domain.dx, domain.dy
    all_, first, last = slice(None), slice(None, -1), slice(1, None)
    blocks = [   # (face mask, PCM-cell slices, tube-cell slices, face length, centre distance)
        (P[:-1, :] & E[1:, :], (first, all_), (last, all_), dy, dx),
        (E[:-1, :] & P[1:, :], (last, all_), (first, all_), dy, dx),
        (P[:, :-1] & E[:, 1:], (all_, first), (all_, last), dx, dy),
        (E[:, :-1] & P[:, 1:], (all_, last), (all_, first), dx, dy),
    ]
    cells, tubes, lengths, dists = [], [], [], []
    for mask, ps, ts, length, dist in blocks:
        ii, jj = np.nonzero(mask)
        cells.append((ii + (ps[0].start or 0)) * ny + (jj + (ps[1].start or 0)))
        tubes.append(eid[ii + (ts[0].start or 0), jj + (ts[1].start or 0)])
        lengths.append(np.full(len(ii), length))
        dists.append(np.full(len(ii), dist))
    return (np.concatenate(cells), np.concatenate(tubes),
            np.concatenate(lengths), np.concatenate(dists))


def run_tank(domain, htf: HTF, *, charging, f_init, target_soc, t_max, min_rate_pct_per_h,
             window, snap_dt, record_every, material):
    if domain.n_elements == 0:
        raise ValueError("The domain has no HTF elements, so nothing drives the simulation")
    if htf.finite_flow and domain.length is None:
        raise ValueError("A finite HTF flow needs a tube length: build_domain(..., length=..., nz=...)")
    nx, ny, nz = domain.nx, domain.ny, domain.nz
    dx, dy, dz = domain.dx, domain.dy, domain.dz
    P, E, eid = domain.pcm, domain.element, domain.element_id
    n_tubes, rho = domain.n_elements, material.rho
    cell_volume = dx * dy * dz

    masks = _face_masks(domain)
    pp_x, pp_y = masks["pp_x"][:, :, None], masks["pp_y"][:, :, None]
    dt = stable_dt(domain, material, masks)
    n_max = int(t_max / dt)

    # ---- tube faces: gather / scatter lists and the film resistance of each tube ----
    cell_idx, tube_idx, face_len, face_dist = _interface_faces(domain)
    n_faces = len(cell_idx)
    heff = np.full(n_tubes, htf.h)
    if np.isfinite(htf.h):
        for p, element in enumerate(domain.elements):
            true_perimeter = getattr(element, "perimeter", None)
            if true_perimeter is not None:     # the staircase perimeter of a circle is up to 27 % too long
                heff[p] = htf.h * true_perimeter / face_len[tube_idx == p].sum()
    film_resistance = (1.0 / heff)[tube_idx][:, None]                  # 0 for h = inf
    half_cell = (face_dist / 2)[:, None]
    to_tube = sparse.csr_matrix((np.ones(n_faces), (tube_idx, np.arange(n_faces))), shape=(n_tubes, n_faces))
    to_cell = sparse.csr_matrix((np.ones(n_faces), (cell_idx, np.arange(n_faces))), shape=(nx * ny, n_faces))
    heat_capacity_rate = htf.heat_capacity_rate_per_tube(n_tubes) if htf.finite_flow else None

    h = np.full((nx, ny, nz), enthalpy_from_state_of_charge(f_init, material))
    pcm_cells = np.broadcast_to(P[:, :, None], h.shape)
    energy_initial = rho * cell_volume * h[pcm_cells].sum()
    energy_in = energy_fluid = 0.0
    t_hist, soc_hist = [0.0], [f_init]
    T_out_hist, power_hist = [np.full(n_tubes, np.nan)], [np.nan]
    snapshots, htf_snapshots = [], []
    next_snapshot = 0.0
    reason, t_done = "t_max reached", None
    warned = False

    def snapshot(t_now, T, T_f):
        T_snap = T.copy()
        T_snap[E, :] = T_f[eid[E]]
        f_snap = np.where(pcm_cells, state_of_charge(h, material), np.nan).astype(np.float32)
        snapshots.append((t_now, f_snap, np.where(domain.inside[:, :, None], T_snap, np.nan).astype(np.float32)))
        htf_snapshots.append((t_now, T_f.copy()))

    for step in range(1, n_max + 1):
        T = temperature_from_enthalpy(h, material)
        k = material.k_s + (material.k_l - material.k_s) * state_of_charge(h, material)

        # PCM-PCM conduction, x and y only
        kL, kR = k[:-1], k[1:]
        F_x = -pp_x * (2 * kL * kR / (kL + kR)) / dx * (T[1:] - T[:-1])
        kB, kT = k[:, :-1], k[:, 1:]
        F_y = -pp_y * (2 * kB * kT / (kB + kT)) / dy * (T[:, 1:] - T[:, :-1])
        div = np.zeros((nx, ny, nz))
        div[:-1] -= F_x / dx
        div[1:] += F_x / dx
        div[:, :-1] -= F_y / dy
        div[:, 1:] += F_y / dy

        # tube faces
        T_cell = T.reshape(-1, nz)[cell_idx]                                  # (n_faces, nz)
        U_len = face_len[:, None] / (film_resistance + half_cell / k.reshape(-1, nz)[cell_idx])
        if heat_capacity_rate is None:
            T_f = np.full((n_tubes, nz), htf.T_in)
            T_out = np.full(n_tubes, htf.T_in)
        else:
            T_f, T_out = march_htf(htf.T_in, to_tube @ U_len, to_tube @ (U_len * T_cell),
                                   heat_capacity_rate, dz)
            if not warned and (to_tube @ U_len).max() * dz / heat_capacity_rate > 1.5:
                warnings.warn("Slices are too long for the flow: U*dz/(m*cp) > 1.5. Use more slices (nz).")
                warned = True
        q = U_len * (T_f[tube_idx] - T_cell)                                   # W per metre of tube
        div.reshape(-1, nz)[...] += (to_cell @ q) / (dx * dy)

        h += (dt / rho) * div
        energy_in += q.sum() * dz * dt
        if heat_capacity_rate is not None:
            energy_fluid += heat_capacity_rate * (htf.T_in - T_out).sum() * dt

        if step % record_every:
            continue
        t_now = step * dt
        soc = mean_state_of_charge(h, material, mask=pcm_cells)
        if snap_dt is not None and t_now >= next_snapshot:
            snapshot(t_now, T, T_f)
            next_snapshot += snap_dt

        rate = None
        i0 = bisect.bisect_left(t_hist, t_now - window)
        if i0 < len(t_hist) and t_now - t_hist[i0] >= 0.9 * window:
            rate = state_of_charge_rate(soc, soc_hist[i0], t_now - t_hist[i0])

        t_hist.append(t_now)
        soc_hist.append(soc)
        T_out_hist.append(T_out.copy())
        power_hist.append(q.sum() * dz)
        if (charging and soc >= target_soc) or (not charging and soc <= target_soc):
            reason, t_done = "target SoC reached", t_now
            break
        if min_rate_pct_per_h is not None and rate is not None and rate < min_rate_pct_per_h:
            reason, t_done = f"rate fell below {min_rate_pct_per_h} %/h", t_now
            break

    if snap_dt is not None:
        snapshot(t_hist[-1], T, T_f)
    energy_end = rho * cell_volume * h[pcm_cells].sum()
    delta_energy = energy_end - energy_initial
    return {
        "t": np.array(t_hist),
        "soc": np.array(soc_hist),
        "T_out": np.array(T_out_hist),          # (n_records, n_tubes), outlet temperature of each tube
        "power": np.array(power_hist),          # heat into the PCM [W]  (W per metre depth in 2D)
        "T_f": T_f,                             # last fluid temperature field (n_tubes, nz)
        "htf_snaps": htf_snapshots,
        "snaps": snapshots,
        "reason": reason,
        "t_done": t_done,
        "dt": dt,
        "f": np.where(pcm_cells, state_of_charge(h, material), np.nan),
        "domain": domain,
        "htf": htf,
        "T_m": material.T_m,
        "energy_err": abs(delta_energy - energy_in) / max(abs(energy_in), 1e-30),
        "energy_err_fluid": (abs(delta_energy - energy_fluid) / max(abs(energy_fluid), 1e-30)
                             if heat_capacity_rate is not None else None),
    }
