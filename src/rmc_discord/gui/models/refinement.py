"""Refinement application: refine pair correlations against the observations."""

import threading
import time
from dataclasses import dataclass

import numpy as np

from rmc_discord.gui.models.base_model import BaseModel, display_names


def _domains(info):
    """Twin domain rotations of a sample (their Bragg peaks are masked too), or None."""
    twins = info.get("twins")
    return [np.asarray(R, float) for R, _ in twins] if twins else None


@dataclass
class Settings:
    """Fit settings collected from the view."""

    background: str = "radial"
    knot_spacing: float = 0.5
    degree: int = 1
    ridge: float = 0.0
    scale: float = None  # held fixed when set; refined otherwise
    likelihood: str = "gaussian"  # or "poisson": counts N ~ Poisson(E (model + b))
    percentile: float = None  # fixed background b added to the model: this percentile of each |Q| shell
    shell_width: float = 0.05  # inverse Angstrom, of the percentile shells
    smooth: float = 0.0  # smoothness weight lambda under the masked Bragg bins (0: off)
    smooth_axes: tuple = None  # weights of the second derivatives along x, y, z (None: all 1)
    units: dict = None  # participation scan: {name: [site labels]} candidate units (None: no scan)


def fit_label(settings, measured=False):
    """Short description of the statistics and fixed background of a fit."""
    parts = ["Poisson" if settings.likelihood == "poisson" else "Gaussian"]
    if measured and settings.likelihood == "poisson":
        parts.append("bkg profiled")
    if settings.percentile is not None:
        parts.append(f"p{settings.percentile:g} bkg")
    if settings.smooth:
        parts.append(f"λ {settings.smooth:g}{' (z)' if settings.smooth_axes else ''}")
    if settings.units:
        parts.append(f"scan of {len(settings.units)} units")
    return ", ".join(parts)


def smoothness(obs, structure, weight, axes=None):
    """
    Smoothness rows of :meth:`~rmc_discord.pairs.workflow.PairModel.fit`
    under the Bragg-masked bins of ``obs``: one per independent masked bin
    (Laue images merged), central differences of 0.4 Bragg radii, and an
    uncertainty of the median training error over ``weight`` times the
    Bragg radius squared. ``None`` when nothing was masked.
    """
    from rmc_discord.pairs.selection import canonical, laue_operators

    masked = obs.info.get("masked", {}).get("bragg")
    radius = obs.info.get("bragg_radius", 0.0)
    if not weight or masked is None or not len(masked) or not radius:
        return None
    h = np.unique(canonical(masked, structure, operators=laue_operators(structure)), axis=0)
    sigma = np.median(obs.sigma[~obs.held]) / (weight * radius**2)
    pen = dict(h=h, delta=0.4 * radius, sigma=sigma)
    if axes is not None:
        pen["axes"] = tuple(axes)
    return pen


class RefinementModel(BaseModel):
    def __init__(self, session):
        super().__init__(session)
        self.records = []
        self.running = False
        self.comparison = None
        self._stop = threading.Event()

    def defaults(self):
        return Settings()

    def stop(self):
        """Ask the running fit to stop: it ends at its next row tile or step (seconds) and returns ``None``."""
        self._stop.set()

    # ------------------------------------------------------------------

    def fit(self, settings, progress=None):
        """Refine the session's pair model against its observations (``None`` if stopped)."""
        model, obs = self.session.model, self.session.sample
        if model is None or obs is None:
            raise ValueError("build the model and sample the data first")
        t = time.time()
        steps = {"Column": 5, "Tying": 10, "Checking": 13, "Accumulating": 15, "Percentile": 4, "Poisson": 15}
        if settings.smooth and settings.likelihood != "gaussian":
            raise ValueError("the smoothness weight needs the Gaussian likelihood")
        if settings.units and settings.likelihood != "gaussian":
            raise ValueError("the participation scan needs the Gaussian likelihood")
        if settings.likelihood == "poisson" and not obs.poisson:
            raise ValueError("a Poisson fit needs counts and exposure: load raw counts with their normalization "
                             "(no subtracted background) or a maximum-likelihood reduced volume, and sample again")

        def stage(message):
            if progress:
                progress(message, steps.get(message.split()[0], 5))

        def report(fraction):
            if progress:
                progress(f"Design columns: {100 * fraction:.0f}% of the observations.", int(15 + 75 * fraction))

        from rmc_discord.pairs.workflow import FitCancelled

        self._stop.clear()
        self.running = True
        try:
            stage("Preparing the refinement.")
            offset = None
            if settings.percentile is not None:
                stage("Percentile background of the |Q| shells.")
                offset, curve = self.percentile_background(settings)
            pen = smoothness(obs, self.session.structure, settings.smooth, settings.smooth_axes)
            if pen is not None:
                stage(f"Smoothness rows at {len(pen['h']):,} independent masked bins.")
            fit = model.fit(obs, background=settings.background, spacing=settings.knot_spacing,
                            degree=settings.degree, ridge=settings.ridge, scale=settings.scale, progress=report, stage=stage,
                            cancelled=self._stop.is_set, likelihood=settings.likelihood, offset=offset,
                            smooth=pen, units=settings.units)
        except FitCancelled:
            return None
        finally:
            self.running = False
        if progress:
            progress("Tabulating correlations.", 95)
        tables = model.tables(fit, display_names(self.session.crystal))
        channels = ", ".join(b.name for b in model.blocks if b.report)
        if fit.scan:
            channels += " (" + (" + ".join(fit.scan[0]["units"]) or "no unit") + ")"
        record = dict(channels=channels, r_max=model.spec.r_max, scan=fit.scan,
                      statistics=fit_label(settings, obs.measured_background), stats=fit.stats,
                      free=fit.refinement.rank, chi2_train=fit.chi2_train, chi2_test=fit.chi2_test,
                      n_train=fit.n_train, n_test=fit.n_test, seconds=time.time() - t,
                      scale=fit.refinement.scale, scale_esd=fit.refinement.scale_esd,
                      notes=list(fit.notes), ties=fit.ties, realizability=model.realizability(fit, tables))
        if progress:
            progress("Refined!", 100)
        return fit, tables, record

    def percentile_background(self, settings):
        """
        Fixed background of the session's volume: ``settings.percentile``
        of each ``|Q|`` shell, bins merged 2 x 2 x 2 first (as summed counts
        over summed exposure when known, else the mean of the volume, which
        is background-subtracted when a background was measured). Returns
        ``(background(h), (q, value, error))``.
        """
        from rmc_discord.pairs.sampling import percentile_background

        s = self.session
        if s.volume is None or s.structure is None:
            raise ValueError("sample the data first")
        counts = s.counts or {}
        N, E = (counts.get("N"), counts.get("E")) if "Nb" not in counts else (None, None)
        return percentile_background(s.volume, s.structure, settings.percentile, width=settings.shell_width,
                                     coarsen=2, counts=N, exposure=E)

    def set_fit(self, fit, tables, record):
        self.records.append(record)
        self.comparison = None
        self.session.set_fit(fit, tables)

    # ------------------------------------------------------------------

    def compare_slice(self, normal, value, thickness):
        """
        Observed, calculated, and normalized residual on the measured bins of
        a slab normal to a projection axis of the data volume (the model is
        evaluated at every bin, not only at the merged observations).

        Returns
        -------
        out : dict or None
            ``obs``, ``calc``, ``residual`` images, bin ``edges`` of the two
            in-plane axes, their indices ``axes``, the ``transform`` (skew,
            aspect) for the true metric, and the axis ``names``; None if no
            point lies in the slab.
        """
        crystal, v, fit = self.session.crystal, self.session.volume, self.session.fit
        if crystal is None or v is None or fit is None:
            return None
        W = v.W
        c = self._slab(normal, value, thickness)
        if c is None:
            return None
        u = c["hkl"] @ np.linalg.inv(W).T
        keep = np.ones(len(u), bool)
        axes = [a for a in range(3) if a != normal]
        index, edges = [], []
        for a in axes:
            x = u[keep, a]
            levels = np.unique(np.round(x, 6))
            step = np.min(np.diff(levels)) if len(levels) > 1 else 1.0
            i = np.round((x - levels[0]) / step).astype(int)
            index.append(i)
            edges.append(levels[0] + step * (np.arange(i.max() + 2) - 0.5))
        shape = (len(edges[0]) - 1, len(edges[1]) - 1)
        flat = np.ravel_multi_index(index, shape)
        count = np.bincount(flat, minlength=np.prod(shape)).astype(float)

        def image(values):
            with np.errstate(invalid="ignore"):
                return (np.bincount(flat, values, minlength=count.size) / np.where(count > 0, count, np.nan)).reshape(shape)

        obs, calc, sigma = c["obs"][keep], c["calc"][keep], c["sigma"][keep]
        q = crystal.B @ W
        qa, qb = q[:, axes[0]], q[:, axes[1]]
        la, lb = np.linalg.norm(qa), np.linalg.norm(qb)
        cos = qa @ qb / (la * lb)
        from rmc_discord.gui.models.data import DataModel

        return dict(obs=image(obs), calc=image(calc), residual=image((obs - calc) / sigma), edges=edges,
                    axes=tuple(axes), transform=(lb * cos / la, lb * np.sqrt(max(0.0, 1 - cos**2)) / la),
                    names=DataModel.axis_names_of(W), n=int(keep.sum()))

    def selected(self, hkl):
        """Mask of positions inside the observation selection (``|Q|`` range, ``|h|`` limit, Bragg exclusion)."""
        info = self.session.sample.info if self.session.sample is not None else {}
        structure = self.session.structure
        Q = np.linalg.norm(structure.Q(hkl), axis=1)
        lo, hi = info.get("q_range", (0.0, np.inf))
        keep = (Q >= lo) & (Q <= hi) & (Q > 0)
        if info.get("h_max") is not None:
            keep &= np.all(np.abs(hkl) <= info["h_max"] + 1e-9, axis=1)
        radius = info.get("bragg_radius", 0.0)
        if radius > 0:
            from rmc_discord.pairs.selection import bragg_mask

            keep &= ~bragg_mask(hkl, structure, radius, domains=_domains(info))
        return keep

    def _slab(self, normal, value, thickness):
        """Measured bins in the slab with the model evaluated there (cached)."""
        key = (normal, round(value, 9), round(thickness, 9), id(self.session.fit))
        if self.comparison is not None and self.comparison.get("key") == key:
            return self.comparison
        v, model, fit = self.session.volume, self.session.model, self.session.fit
        centers = v.centers[normal]
        sel = np.flatnonzero(np.abs(centers - value) <= max(thickness / 2, v.widths[normal] / 2) + 1e-9)
        if not sel.size:
            sel = np.array([int(np.argmin(np.abs(centers - value)))])
        signal = np.take(v.signal, sel, axis=normal)
        variance = np.take(v.variance, sel, axis=normal)
        ok = np.isfinite(signal) & np.isfinite(variance) & (variance > 0)
        index = np.argwhere(ok)
        if not len(index):
            return None
        index[:, normal] = sel[index[:, normal]]
        hkl = v.hkl(index)
        obs = signal[ok]
        sigma = np.sqrt(variance[ok])
        keep = self.selected(hkl)  # bins the fit could have used: |Q| range, outside Bragg regions
        if not np.any(keep):
            return None
        hkl, obs, sigma, index = hkl[keep], obs[keep], sigma[keep], index[keep]
        calc = self.session.model_volume("model")[tuple(index.T)]
        self.comparison = dict(key=key, hkl=hkl, obs=obs, calc=calc, sigma=sigma)
        return self.comparison
