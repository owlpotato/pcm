from .geometry import Domain
from .pcm_characteristics import PCM, DEFAULT_MATERIAL
from .solver import run_2d


def discharge_2d(
    domain: Domain,
    T_htf,
    *,
    f_init=None,
    t_max=48 * 3600.0,
    min_rate_pct_per_h=None,
    window=1800.0,
    snap_dt=None,
    record_every=10,
    material: PCM = DEFAULT_MATERIAL,
    target_soc=0.0,
):
    if T_htf >= material.T_m:
        raise ValueError("Discharging requires an HTF temperature below the PCM melting temperature")
    if not 0.0 <= target_soc <= 1.0:
        raise ValueError("target_soc must be between 0 and 1")
    if t_max <= 0:
        raise ValueError("t_max must be positive")
    if record_every < 1:
        raise ValueError("record_every must be positive")
    if f_init is None:
        f_init = 1.0
    if not 0.0 <= target_soc <= f_init <= 1.0:
        raise ValueError("Discharging requires 0 <= target_soc <= f_init <= 1")
    return run_2d(domain, T_htf, charging=False, f_init=f_init, target_soc=target_soc, t_max=t_max,
                  min_rate_pct_per_h=min_rate_pct_per_h, window=window, snap_dt=snap_dt,
                  record_every=record_every, material=material)
