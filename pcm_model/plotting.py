import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.colors import ListedColormap

_ELEMENT_COLOR = ListedColormap(["0.25"])
_PCM_COLOR = ListedColormap(["#cfe3f5"]) #just for preview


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


def plot_snapshots(res, n_panels=6, fname=None):
    domain, snapshots = res["domain"], res["snaps"]
    indices = np.linspace(0, len(snapshots) - 1, n_panels).astype(int)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    for ax, i in zip(axes.flat, indices):
        time, fraction, _ = snapshots[i]
        image = _draw_fraction(ax, domain, fraction)
        ax.set_title(f"t = {time / 3600:.1f} h, SoC = {np.nanmean(fraction):.2f}")
    fig.colorbar(image, ax=axes, label="liquid fraction f (0 = solid, 1 = liquid)")
    if fname:
        fig.savefig(fname, dpi=130)
    return fig


def animate(res, fname="phase_evolution.gif", fps=10):
    domain, snapshots = res["domain"], res["snaps"]
    fig, (ax_f, ax_t) = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    image_f = _draw_fraction(ax_f, domain, snapshots[0][1])
    image_t = ax_t.imshow(
        np.ma.masked_invalid(snapshots[0][2]).T, origin="lower", extent=domain.extent_mm,
        cmap="inferno", vmin=min(res["T_m"], res["T_htf"]), vmax=max(res["T_m"], res["T_htf"]),
        interpolation="nearest")
    ax_t.set_aspect("equal")
    ax_t.set_xlabel("x [mm]")
    ax_t.set_ylabel("y [mm]")
    fig.colorbar(image_f, ax=ax_f, label="liquid fraction f")
    fig.colorbar(image_t, ax=ax_t, label="T [°C]")

    def update(index):
        time, fraction, temperature = snapshots[index]
        image_f.set_data(np.ma.masked_invalid(fraction).T)
        image_t.set_data(np.ma.masked_invalid(temperature).T)
        fig.suptitle(f"t = {time / 3600:.1f} h, SoC = {np.nanmean(fraction):.2f}")
        return image_f, image_t

    animation = FuncAnimation(fig, update, frames=len(snapshots), interval=1000 / fps)
    animation.save(fname, writer="pillow", fps=fps)
    return animation