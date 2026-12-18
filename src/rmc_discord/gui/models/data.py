"""Data application: load reduced volumes and take observations from them."""

import numpy as np

from rmc_discord.data import volume
from rmc_discord.pairs.sampling import from_volume
from rmc_discord.pairs.twins import closure, format_operator, hkl_matrix, parse_operator, symmetry_operators
from rmc_discord.gui.models.base_model import BaseModel


class DataModel(BaseModel):
    def __init__(self, session):
        super().__init__(session)
        self.data = None
        self.norm = None
        self.subtract = None
        self.subtract_norm = None
        self.mode = None  # how the background was combined: "own norm", "before", "after"
        self.scale = 1.0
        self.display = None
        self.files = {}

    # ------------------------------------------------------------------

    def load(self, data_file, norm_file=None, subtract_file=None, subtract_norm_file=None, mode="auto",
             scale=1.0, progress=None):
        """
        Load the data volume, an optional normalization (data are then
        counts), and an optional background.

        The background is combined according to ``mode``:

        * with its own normalization: ``data/norm - bkg/bkg_norm``;
        * ``"before"``, counts on the data's normalization:
          ``(data - bkg)/norm``;
        * ``"after"``, already normalized: ``data/norm - bkg``;
        * ``"auto"``: ``"before"`` when the background is on the scale of
          the data counts rather than of the normalized data, else ``"after"``.

        ``scale`` multiplies the background in every case, e.g.
        ``(data - c bkg)/norm`` (default 1).
        """
        if progress:
            progress("Loading data.", 20)
        data = volume.load(data_file)
        norm = sub = sub_norm = None
        if norm_file:
            if progress:
                progress("Loading normalization.", 40)
            norm = volume.load(norm_file)
        if subtract_file:
            if progress:
                progress("Loading background.", 60)
            sub = volume.load(subtract_file)
        if subtract_norm_file:
            if sub is None:
                raise ValueError("a background normalization needs a background volume")
            if progress:
                progress("Loading background normalization.", 80)
            sub_norm = volume.load(subtract_norm_file)
        normalized = data / norm if norm is not None else data
        display, warning, applied = normalized, None, None
        scale = float(scale)
        if not np.isfinite(scale) or scale < 0:
            raise ValueError("the background scale must be a non-negative number")
        c = "" if scale == 1 else f"{scale:g}·"
        if sub is not None:
            if sub_norm is not None:
                mode = "own norm"
                applied = f"data/norm − {c}bkg/bkg_norm"
                display = normalized - scale * (sub / sub_norm)
            else:
                if mode == "auto":
                    mode = "before" if norm is not None and _closer(sub, data, normalized) else "after"
                if mode == "before":
                    if norm is None:
                        raise ValueError("subtracting background counts before normalizing needs a normalization")
                    applied = f"(data − {c}bkg)/norm"
                    display = (data - scale * sub) / norm
                else:
                    applied = f"data/norm − {c}bkg" if norm is not None else f"data − {c}bkg"
                    warning = scale_warning(normalized, scale * sub)
                    display = normalized - scale * sub
        if sub is not None and warning is None:
            finite = display.signal[np.isfinite(display.signal)]
            if finite.size and np.mean(finite < 0) > 0.5:
                warning = (f"The background ({applied}) exceeds the data in {100 * np.mean(finite < 0):.0f}% of the "
                           "bins: check its normalization (or give the background normalization).")
        if norm is None and volume.placeholder_errors(data.signal, data.variance):
            # e.g. errors written as the signal itself: estimate them from the data's own scatter
            if progress:
                progress("Estimating errors from the scatter.", 90)
            from dataclasses import replace

            variance = volume.scatter_variance(data.signal)
            if sub is not None:
                variance = variance + scale**2 * np.nan_to_num(sub.variance)
            display = replace(display, variance=variance)
            note = ("The data's errors are placeholders (σ = I or 0 in every bin): they were estimated from the "
                    "scatter of the data (local second differences over 7³ bins).")
            warning = note if warning is None else f"{warning} {note}"
        if progress:
            progress("Data loaded!", 100)
        return dict(data=data, norm=norm, subtract=sub, display=display, warning=warning, background=applied,
                    scale=scale, subtract_norm=sub_norm, mode=mode if sub is not None else None, files=dict(data=data_file, norm=norm_file, subtract=subtract_file,
                                            subtract_norm=subtract_norm_file))

    def background_volume(self):
        """The background on the scale of the normalized data (as subtracted, before its scale), or None."""
        sub = getattr(self, "subtract", None)
        if sub is None:
            return None
        if getattr(self, "subtract_norm", None) is not None:
            return sub / self.subtract_norm
        if self.mode == "before" and self.norm is not None:
            return sub / self.norm
        return sub

    def set_loaded(self, loaded):
        self.data, self.norm, self.subtract = loaded["data"], loaded["norm"], loaded["subtract"]
        self.subtract_norm, self.mode = loaded.get("subtract_norm"), loaded.get("mode")
        self.scale = loaded.get("scale", 1.0)
        self.display, self.files = loaded["display"], loaded["files"]

    def info(self):
        v = self.display
        lattice = v.lattice
        return dict(shape=v.shape, W=v.W, lattice=lattice,
                    ranges=[(e[0], e[-1]) for e in v.edges],
                    measured=float(np.mean(np.isfinite(v.signal))))

    def lattice_mismatch(self, tol=0.005):
        """
        A warning when the structure's cell differs from the data's lattice
        (relative ``tol`` in lengths, 0.5 degrees in angles), else ``""``.

        ``|Q|`` of the Bragg radius, the ``|Q|`` range and the powder rings comes
        from the structure's cell, while the data are indexed on their own
        lattice: a different cell misplaces the ring masks (a sphere in
        ``|Q|`` becomes the wrong band in hkl) and the model's form factors.
        """
        structure = self.session.structure
        if self.display is None or structure is None or getattr(self.display, "lattice", None) is None:
            return ""
        cif, data = np.asarray(structure.cell, float), np.asarray(self.display.lattice, float)
        length = np.abs(cif[:3] / data[:3] - 1)
        angle = np.abs(cif[3:] - data[3:])
        if np.all(length <= tol) and np.all(angle <= 0.5):
            return ""
        fmt = lambda c: ", ".join(f"{x:.4g}" for x in c)  # noqa: E731
        return (f"Warning: the structure's cell ({fmt(cif)}) differs from the data lattice ({fmt(data)}) by up to "
                f"{100 * length.max():.1f}%: |Q|, the Bragg radius and the powder-ring masks use the structure's "
                "cell. Set the cell to the data lattice (Structure tab or the CIF).")

    # ------------------------------------------------------------------
    # symmetry and twins

    def parse_twins(self, rows):
        """
        Twin domains ``[(R, fraction)]`` from table rows ``(operator, fraction)``.

        The operator is in x, y, z (direct) or h, k, l (reciprocal)
        notation, told apart by its letters, or an axis-angle rotation
        ``"60 [0,0,1]"`` (degrees about a direct lattice direction, taken
        with the structure's metric: pseudo-merohedral twin laws). The fractions sum to 1: those
        of the other domains are given (each in [0, 1], at most 1 in
        total) and the main (first) domain takes the rest,
        :math:`f_1 = 1 - \\sum_{t>1} f_t` (its entered fraction is
        ignored). Raises ``ValueError`` with the domain number for
        unreadable rows.
        """
        twins = []
        structure = getattr(self.session, "structure", None)
        for k, (op, fraction) in enumerate(rows, start=1):
            try:
                R = parse_operator(op, structure)
            except (ValueError, ZeroDivisionError, IndexError) as error:
                raise ValueError(f"Domain {k}: {error}") from None
            if k == 1:
                twins.append((R, 1.0))
                continue
            try:
                f = float(fraction)
            except ValueError:
                raise ValueError(f"Domain {k}: the fraction must be a number") from None
            if not np.isfinite(f) or not 0 <= f <= 1:
                raise ValueError(f"Domain {k}: the fraction must be between 0 and 1 (all domains sum to 1)")
            twins.append((R, f))
        if not twins:
            raise ValueError("No domains")
        rest = sum(f for _, f in twins[1:])
        if rest > 1 + 1e-9:
            raise ValueError(f"The fractions of domains 2-{len(twins)} sum to {rest:g} > 1: "
                             "all domains must sum to 1")
        twins[0] = (twins[0][0], max(0.0, 1.0 - rest))
        return twins

    @staticmethod
    def fraction_condition(twins):
        """``"f1 = 1 - (f2 + f3) = 0.5; f1 + f2 + f3 = 1"`` of parsed domains."""
        n = len(twins)
        if n == 1:
            return "One domain: f1 = 1."
        others = " + ".join(f"f{k}" for k in range(2, n + 1))
        rest = f"({others})" if n > 2 else others
        total = " + ".join(f"f{k}" for k in range(1, n + 1))
        return (f"Fractions sum to 1: f1 = 1 - {rest} = {twins[0][1]:.4g} (main domain), "
                f"{total} = 1.")

    def twin_forms(self, rows):
        """``(x, y, z, h, k, l)`` strings of each row's operator, ``None`` where unreadable."""
        forms = []
        structure = getattr(self.session, "structure", None)
        for op, _ in rows:
            try:
                R = parse_operator(op, structure)
                forms.append((format_operator(R), format_operator(hkl_matrix(R), "hkl")))
            except (ValueError, ZeroDivisionError, IndexError):
                forms.append(None)
        return forms

    def symmetry_rows(self, twins):
        """Candidate merging operators (structure Laue group, then those generated with the twin laws)."""
        if self.session.structure is None:
            return []
        return symmetry_operators(self.session.structure, twins)

    @staticmethod
    def merging_group(rows, checks):
        """Group generated by the checked operators, and whether it contains operators that are not valid."""
        checked = [r["R"] for r, on in zip(rows, checks) if on]
        group = closure(checked)
        key = lambda R: (np.round(R, 6) + 0.0).tobytes()  # noqa: E731
        valid = {key(r["R"]) for r in rows if r["valid"]}
        invalid = sum(key(R) not in valid for R in group)
        return group, invalid

    def counts(self):
        """
        Counts and exposure of the displayed volume, for Poisson fits.

        Returns a dict with ``N``, ``E`` (and, with a measured background,
        its counts ``Nb``, exposure ``Eb`` and ``scale``) and a ``source``
        description, or ``None`` when the bins are not Poisson counts over
        a known exposure:

        * data and normalization, the data errors equal to the counts
          (unweighted events): ``N`` the data, ``E`` the normalization. A
          subtracted background must be counts as well (errors equal to
          its counts), over its own normalization or, subtracted before
          normalizing, over the data's;
        * a volume reduced by the Poisson maximum-likelihood estimator
          (:math:`I = N/E`, :math:`\sigma^2 = \max(N, 1)/E^2`), from which
          both are recovered exactly
          (:func:`~rmc_discord.data.volume.poisson_counts`), without a
          background.
        """
        if self.display is None:
            return None

        def counted(v):
            ok = np.isfinite(v.signal) & np.isfinite(v.variance)
            return bool(ok.any()) and np.allclose(v.variance[ok], v.signal[ok], rtol=1e-6, atol=1e-9)

        data, norm, sub = self.data, self.norm, self.subtract
        if norm is not None:
            if not counted(data):
                return None
            out = dict(N=data.signal, E=norm.signal, source="data counts over the normalization")
            if sub is None:
                return out
            if not counted(sub) or self.mode == "after":
                return None
            Eb = self.subtract_norm.signal if self.mode == "own norm" else norm.signal
            out.update(Nb=sub.signal, Eb=Eb, scale=float(self.scale),
                       source="data and background counts over their normalizations")
            return out
        if sub is not None:
            return None
        try:
            N, E = volume.poisson_counts(self.display)
        except ValueError:
            return None
        return dict(N=N, E=E, source="recovered from I and σ (maximum-likelihood reduction)")

    def sample(self, q_min, q_max, bragg_radius, rings, f_sys, merge, held_out, planes=(), symmetry=None,
               twins=None, seed=0, fences=None, rods=None, strong=None, h_max=None,
               progress=None):
        """
        Observations from the displayed volume (bins as measured).

        Bins equivalent under ``symmetry`` (rotations; default the Laue
        group) are merged (``merge`` "mean" or "first"); the Bragg peaks
        of all ``twins`` domains are masked and the fit averages the model
        over them. A fraction is held out.

        ``fences`` is ``None`` (whole Bragg spheres) or ``(k, on,
        radius)``: mask only the Tukey-fence outliers (factor ``k``) inside
        each sphere, judged on the data (``on="data"``) or on the
        normalized background volume (``"background"``, e.g. the
        high-temperature data of a difference), and with the background
        also on the data within ``radius`` (or not, ``None``). ``rods``
        excludes rods (:func:`~rmc_discord.pairs.sampling.rod_mask`);
        ``strong`` ``(fraction, radius)`` the neighbourhoods of the
        strongest Bragg peaks (:func:`~rmc_discord.pairs.sampling.strong_bragg_mask`);
        ``h_max`` keeps the bins with every \|index\| up to it.
        """
        if progress:
            progress("Checking for counts and exposure.", 10)
        counts = self.counts() or {}
        if progress:
            progress("Masking and merging equivalent bins.", 20)
        outlier = reference = signal_radius = None
        if fences is not None:
            outlier, on, signal_radius = fences
            if on == "background":
                reference = self.background_volume()
                if reference is None:
                    raise ValueError("fences judged on the background need a loaded background")
        obs = from_volume(self.display, self.session.structure, bragg_radius=bragg_radius, q_range=(q_min, q_max),
                          bragg_outlier=outlier, bragg_reference=reference, bragg_signal_radius=signal_radius,
                          rods=rods, strong=strong, h_max=h_max,
                          rings=rings, merge=merge, symmetry=symmetry, twins=twins, error_floor=f_sys,
                          held_out=held_out, seed=seed,
                          planes=planes, counts=counts.get("N"), exposure=counts.get("E"),
                          background_counts=counts.get("Nb"), background_exposure=counts.get("Eb"),
                          background_scale=counts.get("scale", 1.0))
        if progress:
            progress("Sampled!", 100)
        info = obs.info
        summary = dict(points=len(obs), bins=info["bins"], bragg=info.get("bragg", 0), rings=info.get("rings", 0),
                       planes=info.get("planes", 0), rods=info.get("rods", 0), strong=info.get("strong", 0), held=int(obs.held.sum()),
                       masked=info["masked"],
                       symmetry=info.get("symmetry"), domains=len(info.get("twins") or ()),
                       fractions=[f for _, f in info.get("twins") or ()],
                       counts=counts.get("source"), counts_info=info.get("counts"), poisson=counts or None)
        return obs, summary

    # ------------------------------------------------------------------
    # display

    def axis_vectors(self):
        """Reciprocal vectors (1/d units) of the projection axes, columns."""
        return self.crystal.B @ self.display.W

    def axis_names(self):
        """Mantid-style projection axis names, e.g. ``[h,h,0]``, ``[-k,k,0]``, ``[0,0,l]``."""
        return self.axis_names_of(self.display.W)

    @staticmethod
    def axis_names_of(W, letters="hkl"):
        """
        Axis ``a`` is named by the letter of the axis index (Mantid style), unless
        the projection permutes the Miller axes (a zero diagonal, e.g. ``h00, 00l,
        0k0``): then each axis takes the letter of a Miller component it carries,
        so ``[0,0,l]`` is not called ``[0,0,k]``. ``letters="xyz"`` names
        directions of the direct lattice (``[x,x,0]``).
        """
        from itertools import permutations

        W = np.asarray(W, float)
        base = letters
        if np.any(np.isclose(np.diag(W), 0)):
            for p in permutations(range(3)):
                if not np.any(np.isclose(W[list(p), range(3)], 0)):
                    letters = "".join(base[k] for k in p)
                    break
        names = []
        for a, col in enumerate(W.T):
            letter = letters[a]
            parts = []
            for c in col:
                if np.isclose(c, 0):
                    parts.append("0")
                elif np.isclose(c, 1):
                    parts.append(letter)
                elif np.isclose(c, -1):
                    parts.append("-" + letter)
                else:
                    parts.append(f"{c:g}{letter}")
            names.append("[" + ",".join(parts) + "]")
        return names

    def slice(self, normal, value, thickness):
        """
        Mean of the display volume over a slab normal to a projection axis.

        Returns
        -------
        image : ndarray, (n_a, n_b)
        edges_a, edges_b : ndarray
        axes : (int, int)
        transform : (float, float)
            Skew ``ub -> ua`` shift factor and the aspect ratio giving the
            true reciprocal metric.
        """
        v = self.display
        axes = [a for a in range(3) if a != normal]
        centers = v.centers[normal]
        sel = np.abs(centers - value) <= max(thickness / 2, v.widths[normal] / 2)
        if not np.any(sel):
            sel = np.abs(centers - value) == np.min(np.abs(centers - value))
        signal = np.moveaxis(v.signal, normal, 0)[sel]
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            image = np.nanmean(signal, axis=0) if signal.shape[0] > 1 else signal[0]
        q = self.axis_vectors()
        qa, qb = q[:, axes[0]], q[:, axes[1]]
        la, lb = np.linalg.norm(qa), np.linalg.norm(qb)
        cos = qa @ qb / (la * lb)
        sin = np.sqrt(max(0.0, 1 - cos**2))
        return image, v.edges[axes[0]], v.edges[axes[1]], tuple(axes), (lb * cos / la, lb * sin / la)

    def cut(self, origin, direction, radius, step=None, t_range=(None, None)):
        """
        Intensity along a line through the display volume.

        The line is :math:`\\mathbf{h}(t) = \\mathbf{h}_0 + t\\,\\mathbf{d}`
        in Miller indices; bins whose centres are within ``radius``
        (inverse Angstrom, :math:`|\\mathbf{Q}| = 2\\pi/d`) of it are
        grouped into steps of :math:`t`.

        Parameters
        ----------
        origin, direction : array_like, (3,)
            :math:`\\mathbf{h}_0` and :math:`\\mathbf{d}` (r.l.u.).
        radius : float
            Cylinder radius (inverse Angstrom).
        step : float, optional
            Step in :math:`t`; by default the bin spacing along the line.
        t_range : (float or None, float or None)
            Limits of :math:`t`; by default where the line is in the volume.

        Returns
        -------
        cut : dict or None
            ``t`` (step centres), ``mean``, ``error`` (of the mean, from the
            variance), ``sigma`` (rms error of one bin), ``std`` (scatter of
            the bins), ``n``; ``bins`` with
            ``t``, ``I``, ``sigma``, ``rho`` (distance from the line, inverse
            Angstrom) of every bin used; ``chi2`` (reduced :math:`\\chi^2` of
            the bins about their step means: about one when the errors
            describe the scatter), ``length`` (inverse Angstrom per unit
            :math:`t`), ``origin``, ``direction``, ``radius``, ``step``.
            None when the line misses the measured bins.
        """
        v = self.display
        h0, d = np.asarray(origin, float), np.asarray(direction, float)
        if not np.any(d):
            raise ValueError("the direction is zero")
        Winv = np.linalg.inv(v.W)
        u0, du = Winv @ h0, Winv @ d  # projection coordinates of the line
        Bq = 2 * np.pi * np.asarray(self.crystal.B, float) @ v.W  # u -> Q (inverse Angstrom)
        length = float(np.linalg.norm(Bq @ du))
        lo = np.array([e[0] for e in v.edges])
        hi = np.array([e[-1] for e in v.edges])
        # t where the line is inside the volume
        t_lo, t_hi = -np.inf, np.inf
        for a in range(3):
            if abs(du[a]) > 1e-12:
                ta, tb = sorted(((lo[a] - u0[a]) / du[a], (hi[a] - u0[a]) / du[a]))
                t_lo, t_hi = max(t_lo, ta), min(t_hi, tb)
            elif not lo[a] <= u0[a] <= hi[a]:
                return None
        if t_range[0] is not None:
            t_lo = max(t_lo, float(t_range[0]))
        if t_range[1] is not None:
            t_hi = min(t_hi, float(t_range[1]))
        if not t_hi > t_lo:
            return None
        widths = np.asarray(v.widths, float)
        if step is None:
            step = float(np.min([widths[a] / abs(du[a]) for a in range(3) if abs(du[a]) > 1e-12]))
        # bounding box of the cylinder in bin indices
        reach = radius * np.linalg.norm(np.linalg.inv(Bq), axis=1)  # largest |du_a| for |dQ| <= radius
        ends = np.array([u0 + t_lo * du, u0 + t_hi * du])
        box_lo, box_hi = ends.min(0) - reach - widths, ends.max(0) + reach + widths
        index = []
        for a in range(3):
            c = v.centers[a]
            index.append(np.flatnonzero((c >= box_lo[a]) & (c <= box_hi[a])))
        if any(len(i) == 0 for i in index):
            return None
        grid = np.meshgrid(*[v.centers[a][index[a]] for a in range(3)], indexing="ij")
        U = np.stack(grid, -1).reshape(-1, 3)
        sub = np.ix_(*index)
        I = v.signal[sub].ravel()
        var = v.variance[sub].ravel()
        Q = (U - u0) @ Bq.T
        qd = Bq @ du / length
        s = Q @ qd  # inverse Angstrom along the line
        rho = np.linalg.norm(Q - np.outer(s, qd), axis=1)
        tt = s / length
        on = (rho <= radius) & (tt >= t_lo) & (tt <= t_hi) & np.isfinite(I)
        if not on.any():
            return None
        tt, I, var, rho = tt[on], I[on], var[on], rho[on]
        k = np.floor((tt - t_lo) / step).astype(int)
        n_steps = int(np.ceil((t_hi - t_lo) / step)) or 1
        k = np.clip(k, 0, n_steps - 1)
        n = np.bincount(k, minlength=n_steps)
        total = np.bincount(k, I, minlength=n_steps)
        good = np.isfinite(var)
        varsum = np.bincount(k[good], var[good], minlength=n_steps)
        sq = np.bincount(k, I**2, minlength=n_steps)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = total / n
            error = np.sqrt(varsum) / n
            one = np.sqrt(varsum / np.maximum(np.bincount(k[good], minlength=n_steps), 1))  # rms sigma of one bin
            std = np.sqrt(np.maximum(sq / n - mean**2, 0) * n / np.maximum(n - 1, 1))
        keep = n > 0
        centres = t_lo + (np.arange(n_steps) + 0.5) * step
        # bins about their step means, in units of their errors (steps with at least 3 bins)
        chi2 = None
        sigma = np.sqrt(np.where(good, var, np.nan))
        use = good & (sigma > 0) & (n[k] >= 3)
        if use.any():
            z = (I[use] - mean[k[use]]) / sigma[use]
            corr = n[k[use]] / (n[k[use]] - 1.0)  # the mean is fitted per step
            chi2 = float(np.mean(z**2 * corr))
        return dict(t=centres[keep], mean=mean[keep], error=error[keep], sigma=one[keep], std=std[keep], n=n[keep],
                    bins=dict(t=tt, I=I, sigma=sigma, rho=rho), chi2=chi2, length=length, origin=h0,
                    direction=d, radius=float(radius), step=float(step))

    @staticmethod
    def write_cut(cut, filename):
        """CSV of a data cut: t, ``|Q|`` offset along the line, mean, error, scatter, bins."""
        import csv

        with open(filename, "w", newline="") as f:
            o, d = (",".join(f"{x:g}" for x in cut[k]) for k in ("origin", "direction"))
            f.write(f"# cut ({o}) + t [{d}]; radius {cut['radius']:g} 1/A; step {cut['step']:g}; "
                    f"{cut['length']:.6g} 1/A per unit t\n")
            w = csv.writer(f)
            w.writerow(["t", "s (1/A)", "mean", "error", "scatter", "bins"])
            for row in zip(cut["t"], cut["t"] * cut["length"], cut["mean"], cut["error"], cut["std"], cut["n"]):
                w.writerow([f"{row[0]:.6g}", f"{row[1]:.6g}", f"{row[2]:.6g}", f"{row[3]:.4g}", f"{row[4]:.4g}",
                            int(row[5])])

    def planes(self, positions):
        """
        Three planes of the display volume through the bins nearest
        ``positions`` (one per projection axis), for the 3-D view.

        Returns
        -------
        planes : list of (ndarray, ndarray)
            Cartesian corner points ``(n_b + 1, n_c + 1, 3)`` (1/d units) and
            the plane of the signal ``(n_b, n_c)``.
        """
        v = self.display
        q = self.axis_vectors()
        planes = []
        for a, value in enumerate(positions):
            i = int(np.argmin(np.abs(v.centers[a] - value)))
            b, c = [k for k in range(3) if k != a]
            u = np.zeros((len(v.edges[b]), len(v.edges[c]), 3))
            u[..., a] = v.centers[a][i]
            u[..., b] = v.edges[b][:, None]
            u[..., c] = v.edges[c][None, :]
            planes.append((u @ q.T, np.take(v.signal, i, axis=a)))
        return planes

    def sample_points_in_slice(self, normal, value, thickness):
        s = self.session.sample
        if s is None:
            return None
        return self._in_slice(s.h, normal, value, thickness)

    def masked_points_in_slice(self, normal, value, thickness):
        """Points removed by the Bragg, powder-ring and plane masks, in the slab."""
        masked = getattr(self, "masked", None)
        if masked is None:
            return None
        return {k: self._in_slice(hkl, normal, value, thickness) for k, hkl in masked.items()}

    def _in_slice(self, hkl, normal, value, thickness):
        u = hkl @ np.linalg.inv(self.display.W).T
        keep = np.abs(u[:, normal] - value) <= thickness / 2
        axes = [a for a in range(3) if a != normal]
        return u[keep][:, axes]

    def cloud(self, masks=False, color="intensity", max_points=300_000, seed=0):
        """
        Point layers of the observations for the 3-D view, in the frame of :meth:`planes` (1/d units).

        Parameters
        ----------
        masks : bool
            Add the bins removed by the Bragg and powder-ring masks.
        color : {"intensity", "held out"}
            Color observations by log10 intensity or by training/held-out set.
        max_points : int
            Random subset per layer, for speed.

        Returns
        -------
        layers : list of dict
            ``points`` (n, 3) and either ``scalars`` with ``name`` or a solid ``color``.
        """
        s = self.session.sample
        if s is None:
            return []
        rng = np.random.default_rng(seed)

        def subset(n):
            return np.arange(n) if n <= max_points else np.sort(rng.choice(n, max_points, replace=False))

        idx = subset(len(s))
        points = s.h[idx] @ self.crystal.B.T
        if color == "held out":
            layers = [dict(points=points, scalars=s.held[idx].astype(float), name="held out", cmap="coolwarm",
                           clim=(0.0, 1.0))]
        else:
            y = s.y[idx]
            pos = y[y > 0]
            floor = np.percentile(pos, 1) if pos.size else 1.0
            layers = [dict(points=points, scalars=np.log10(np.maximum(y, floor)), name="log10 I")]
        masked = getattr(self, "masked", None)
        if masks and masked is not None:
            for key, rgb in (("bragg", "red"), ("rings", "orange"), ("planes", "purple"), ("rods", "magenta"),
                             ("strong", "darkred")):
                hkl = masked.get(key)
                if hkl is not None and len(hkl):
                    layers.append(dict(points=hkl[subset(len(hkl))] @ self.crystal.B.T, color=rgb, name=key))
        return layers


def scale_warning(data, background, ratio=10.0):
    """
    A message when the subtracted volume is on another scale than the data
    (e.g. background counts subtracted from normalized intensity), else None.
    """
    d, b = np.nanmedian(np.abs(data.signal)), np.nanmedian(np.abs(background.signal))
    if not (np.isfinite(d) and np.isfinite(b)) or min(d, b) == 0 or max(d / b, b / d) < ratio:
        return None
    return (f"The subtracted volume (median |I| {b:.3g}) is not on the scale of the data ({d:.3g}): "
            "give its normalization too, e.g. background data and background norm.")


def _closer(background, counts, normalized):
    """Whether the background's typical magnitude is closer (in log) to the counts than to the normalized data."""
    b = np.nanmedian(np.abs(background.signal))
    c, n = np.nanmedian(np.abs(counts.signal)), np.nanmedian(np.abs(normalized.signal))
    if not all(np.isfinite(v) and v > 0 for v in (b, c, n)):
        return False
    return abs(np.log(b / c)) < abs(np.log(b / n))


def parse_planes(text):
    """
    Planes to exclude from text such as ``"l = 0 ± 0.15; [1,1,0] = 2 ± 0.1"``.

    Each entry (separated by ``;``) is a direction, either a letter ``h``,
    ``k`` or ``l`` or three numbers, then the value and the half width, all
    in r.l.u. Returns a tuple of ``(normal, value, half_width)``.
    """
    import re

    planes = []
    for entry in text.split(";"):
        entry = entry.strip()
        if not entry:
            continue
        letter = re.match(r"^\s*([hkl])\b", entry, flags=re.IGNORECASE)
        numbers = [float(v) for v in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", entry)]
        if letter:
            normal = np.eye(3)["hkl".index(letter.group(1).lower())]
        elif len(numbers) == 5:
            normal, numbers = np.array(numbers[:3]), numbers[3:]
        else:
            raise ValueError(f"cannot read the plane {entry!r}: use e.g. 'l = 0 ± 0.15' or '[0,0,1] = 0 ± 0.15'")
        if len(numbers) != 2 or numbers[1] < 0 or not np.any(normal):
            raise ValueError(f"cannot read the plane {entry!r}: give a value and a half width, e.g. 'l = 0 ± 0.15'")
        planes.append((tuple(normal), numbers[0], numbers[1]))
    return tuple(planes)
