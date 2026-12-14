import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.colors import ListedColormap

_ELEMENT_COLOR = ListedColormap(["0.25"])
_PCM_COLOR = ListedColormap(["#cfe3f5"])


def _draw_elements(ax, domain):
    """HTF tubes as dark cells on top of whatever is already drawn."""
    mask = np.ma.masked_where(~domain.element, np.ones(domain.element.shape))
    ax.imshow(mask.T, origin="lower", extent=domain.extent_mm, cmap=_ELEMENT_COLOR,
              vmin=0, vmax=1, interpolation="nearest")


def plot_domain(domain, ax=None, title=None):
    """Preview of the geometry: PCM in light blue, HTF tubes in dark grey."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4), constrained_layout=True)
    pcm = np.ma.masked_where(~domain.pcm, np.ones(domain.pcm.shape))
    ax.imshow(pcm.T, origin="lower", extent=domain.extent_mm, cmap=_PCM_COLOR,
              vmin=0, vmax=1, interpolation="nearest")
    _draw_elements(ax, domain)
    ax.set_xlim(0, domain.width * 1e3)
    ax.set_ylim(0, domain.height * 1e3)
    ax.set_aspect("equal")
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.set_title(title or f"{domain.n_pcm} PCM cells, {domain.n_elements} tube(s)")
    return ax


def _draw_fraction(ax, domain, fraction):
    image = ax.imshow(np.ma.masked_invalid(fraction).T, origin="lower", extent=domain.extent_mm,
                      vmin=0, vmax=1, cmap="coolwarm", interpolation="nearest")
    if np.nanmin(fraction) < 0.5 < np.nanmax(fraction):
        ax.contour(domain.x * 1e3, domain.y * 1e3, np.ma.masked_invalid(fraction).T,
                   levels=[0.5], colors="k", linewidths=0.8)
    _draw_elements(ax, domain)
    ax.set_xlim(0, domain.width * 1e3)
    ax.set_ylim(0, domain.height * 1e3)
    ax.set_aspect("equal")
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    return image


def _slice_label(domain, z_index):
    if not domain.length:
        return ""
    return f", z = {(z_index % domain.nz + 0.5) * domain.dz:.2f} m"


def plot_snapshots(res, z_index=0, n_panels=6, fname=None):
    """Phase maps of one axial slice (z_index = 0 is the inlet, -1 the outlet)."""
    domain, snapshots = res["domain"], res["snaps"]
    indices = np.linspace(0, len(snapshots) - 1, n_panels).astype(int)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    for ax, i in zip(axes.flat, indices):
        time, fraction, _ = snapshots[i]
        image = _draw_fraction(ax, domain, fraction[:, :, z_index])
        ax.set_title(f"t = {time / 3600:.1f} h, SoC = {np.nanmean(fraction):.2f}{_slice_label(domain, z_index)}",
                     fontsize=10)
    fig.colorbar(image, ax=axes, label="liquid fraction f (0 = solid, 1 = liquid)")
    if fname:
        fig.savefig(fname, dpi=130)
    return fig


def plot_htf(res, n_profiles=5, fname=None):
    """Fluid temperature along the tubes, outlet temperature and heat rate over time."""
    domain, htf = res["domain"], res["htf"]
    if not htf.finite_flow:
        raise ValueError("plot_htf needs a finite HTF flow (otherwise the fluid does not cool)")
    t_h = res["t"][1:] / 3600
    T_out = res["T_out"][1:]
    z = (np.arange(domain.nz) + 0.5) * domain.dz

    fig, (ax_z, ax_t, ax_p) = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)

    profiles = res["htf_snaps"]
    for i in np.linspace(0, len(profiles) - 1, n_profiles).astype(int):
        time, T_f = profiles[i]
        ax_z.plot(z, T_f.mean(axis=0), marker="o", ms=3, label=f"t = {time / 3600:.1f} h")
    ax_z.axhline(htf.T_in, color="k", ls="--", lw=0.8, label="inlet")
    ax_z.axhline(res["T_m"], color="gray", ls=":", lw=0.8, label="T_m")
    ax_z.set_xlabel("position along tube z [m]")
    ax_z.set_ylabel("fluid temperature [°C] (mean of tubes)")
    ax_z.legend(fontsize=8)

    ax_t.fill_between(t_h, T_out.min(axis=1), T_out.max(axis=1), alpha=0.25, label="range over tubes")
    ax_t.plot(t_h, T_out.mean(axis=1), label="mean outlet")
    ax_t.axhline(htf.T_in, color="k", ls="--", lw=0.8)
    ax_t.axhline(res["T_m"], color="gray", ls=":", lw=0.8)
    ax_t.set_xlabel("t [h]")
    ax_t.set_ylabel("outlet temperature [°C]")
    ax_t.legend(fontsize=8)

    unit = "W" if domain.length else "W per m depth"
    ax_p.plot(t_h, res["power"][1:])
    ax_p.set_xlabel("t [h]")
    ax_p.set_ylabel(f"heat into the PCM [{unit}]")
    fig.suptitle(f"HTF: inlet {htf.T_in:.0f} °C, {htf.m_dot * 1e3:.0f} g/s in total")
    if fname:
        fig.savefig(fname, dpi=130)
    return fig


def animate(res, z_index=0, fname="phase_evolution.gif", fps=10):
    domain, snapshots = res["domain"], res["snaps"]
    fig, (ax_f, ax_t) = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    image_f = _draw_fraction(ax_f, domain, snapshots[0][1][:, :, z_index])
    image_t = ax_t.imshow(
        np.ma.masked_invalid(snapshots[0][2][:, :, z_index]).T, origin="lower", extent=domain.extent_mm,
        cmap="inferno", vmin=min(res["T_m"], res["htf"].T_in), vmax=max(res["T_m"], res["htf"].T_in),
        interpolation="nearest")
    ax_t.set_aspect("equal")
    ax_t.set_xlabel("x [mm]")
    ax_t.set_ylabel("y [mm]")
    fig.colorbar(image_f, ax=ax_f, label="liquid fraction f")
    fig.colorbar(image_t, ax=ax_t, label="T [°C]")

    def update(index):
        time, fraction, temperature = snapshots[index]
        image_f.set_data(np.ma.masked_invalid(fraction[:, :, z_index]).T)
        image_t.set_data(np.ma.masked_invalid(temperature[:, :, z_index]).T)
        fig.suptitle(f"t = {time / 3600:.1f} h, SoC = {np.nanmean(fraction):.2f}{_slice_label(domain, z_index)}")
        return image_f, image_t

    animation = FuncAnimation(fig, update, frames=len(snapshots), interval=1000 / fps)
    animation.save(fname, writer="pillow", fps=fps)
    return animation
