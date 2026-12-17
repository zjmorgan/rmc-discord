"""Correlations application: refined pair correlations of each channel."""

import numpy as np

from rmc_discord.analysis import write_shells
from rmc_discord.gui.models.base_model import BaseModel

NAMES = {
    "occupancy": "Occupancy ⟨δn δn⟩",
    "size effect": "Size Effect (along the bond, Å)",
    "displacement": "Displacement (tr V, Å²)",
    "spin": "Spin ⟨S·S⟩",
    "stacking": "Stacking g_Δ(E)",
}


class CorrelationsModel(BaseModel):
    def __init__(self, session):
        super().__init__(session)
        self.shown = None
        self.channel = None
        self.normalized = False
        self.scale = None

    def available(self):
        return list(self.session.correlations)

    def select(self, channel, normalize=False):
        """Table of one channel; occupancies optionally as correlation coefficients."""
        table = self.session.correlations.get(channel)
        self.channel = channel
        self.normalized = False
        if table is not None and normalize and channel == "occupancy":
            block = next(b for b in self.session.model.blocks if b.name == channel)
            c = np.asarray(block.sites.occupancy, float)
            v = c * (1 - c)
            scale = np.sqrt(v[table.sites[:, 0]] * v[table.sites[:, 1]])
            table = table.select(np.arange(len(table)))
            with np.errstate(invalid="ignore", divide="ignore"):
                table.value = table.value / scale
                table.error = table.error / scale
            table.normalized = self.normalized = True
        elif table is not None and self.scale and self.difference():
            table = table.select(np.arange(len(table)))
            table.value = table.value / self.scale
            table.error = table.error / self.scale
        self.shown = table
        return table

    def difference(self):
        """Spin correlations refined from difference data (known only times the scale)."""
        model = self.session.model
        return self.channel == "spin" and model is not None and bool(getattr(model.spec, "difference", False))

    def info(self):
        t = self.shown
        if t is None:
            return ""
        return f"{len(t):,} pair vectors on {len(set(t.labels))} site pairs to {t.distance.max():.2f} Å."

    # ------------------------------------------------------------------

    def pair_names(self):
        if self.shown is None:
            return []
        return sorted({"-".join(sorted(label.split("-"))) for label in self.shown.labels})

    def filtered(self, pair, r_min, r_max):
        c = self.shown
        if c is None:
            return None
        if pair and pair != "All pairs":
            a, b = pair.split("-")
            c = c.pair(a, b)
        c = c.within(r_max, r_min)
        return c.select(c.distance > 1e-8)

    def shells(self, pair, r_min, r_max, tol=1e-3):
        c = self.filtered(pair, r_min, r_max)
        if c is None or len(c) == 0:
            return None
        return c.shells(tol=tol)

    def plane(self, pair, hkl, d, tol, r_max):
        """
        Pair vectors on the plane ``(h,k,l) . [x,y,z] = d`` within ``tol``.

        Returns the in-plane coordinates of each vector in lattice units
        along the two shortest in-plane directions ``[u1]`` and ``[u2]``
        (``s``, ``t``; ``u2`` at an acute angle to ``u1``), the shear and
        aspect that draw them with the true metric (as the reciprocal-space
        maps: ``x = s + skew t``, ``y = t``), and Cartesian coordinates
        (Angstrom) along ``e1 = [u1]`` and the in-plane perpendicular ``e2``
        on the side of ``[u2]``, with coincident vectors of different site
        pairs averaged; or None.
        """
        c = self.filtered(pair, 0.0, r_max)
        hkl = np.asarray(hkl, float)
        if c is None or not np.any(hkl):
            return None
        A, B = self.session.structure.A, self.session.structure.B
        n = B @ hkl
        n = n / np.linalg.norm(n)
        on = np.abs(c.r @ B @ hkl - d) <= tol
        directions = in_plane_directions(hkl, A)
        a1, a2 = A @ directions[0], A @ directions[1]
        e1 = a1 / np.linalg.norm(a1)
        e2 = np.cross(n, e1)
        if a2 @ e2 < 0:  # [u2] up: view the plane from the side that keeps the basis right-handed on screen
            e2 = -e2
        r, value, error, count = c.r[on], c.value[on], c.error[on], np.maximum(c.count[on], 1)
        if len(r):
            _, first, inverse = np.unique(np.round(r, 4), axis=0, return_index=True, return_inverse=True)
            inverse = inverse.ravel()
            w = np.bincount(inverse, count)
            value = np.bincount(inverse, count * value) / w
            error = np.sqrt(np.bincount(inverse, (count * error) ** 2)) / w
            r = r[first]
        inplane = r - np.outer(r @ n, n)
        M = np.array([[a1 @ a1, a1 @ a2], [a1 @ a2, a2 @ a2]])
        st = np.linalg.solve(M, np.array([inplane @ a1, inplane @ a2])) if len(r) else np.zeros((2, 0))
        return {"x": r @ e1, "y": r @ e2, "s": st[0], "t": st[1], "value": value, "error": error,
                "directions": directions, "skew": float(a2 @ e1 / np.linalg.norm(a1)),
                "aspect": float(a2 @ e2 / np.linalg.norm(a1)),
                "axes": np.array([[A @ u @ e1, A @ u @ e2] for u in directions]), "hkl": hkl, "d": d}

    def cut(self, pair, uvw, origin, radius, r_max, mode="line", group=0.05):
        """
        One-dimensional cut of the pair correlations along the direction ``uvw`` (``[x,y,z]``).

        The pair vectors in the cylinder of ``radius`` (Angstrom) around
        the line :math:`\\mathbf{r}_0 + s\\,\\hat{\\mathbf{u}}` through the
        fractional ``origin`` are kept, with :math:`s` the coordinate
        along the line and :math:`\\rho` the distance from it. The cylinder
        stops where it leaves the refined pair range :math:`R` (the
        smaller of ``r_max`` and the longest refined vector),
        :math:`|s| \\le \\sqrt{R^2 - \\rho_{max}^2}`, so every point has its
        whole cross-section.

        ``mode="line"``: each vector is a point (coincident vectors of
        different site pairs of one label averaged), to be drawn per pair.

        ``mode="projection"``: vectors with the same :math:`s` (gaps
        below ``group`` Angstrom, e.g. one layer) are combined:
        the sum over the cross-section per origin site, the correlation of
        a site with the whole layer at :math:`s` (``value``), and the mean
        over the vectors (``mean``). Vectors of one orbit share one
        refined coefficient, so their errors add linearly; different
        orbits in quadrature (their covariances are not kept).

        Returns
        -------
        dict or None
            ``s`` (Angstrom), ``x`` (:math:`s/|[x,y,z]|`, lattice units),
            ``value``, ``error``, ``n`` (vectors), ``rho``, ``label``
            (line mode; the unordered site pair), ``mean`` and ``mean_error`` (projection),
            ``uvw``, ``length`` (:math:`|[x,y,z]|`), ``s_max``, ``mode``.
        """
        c = self.filtered(pair, 0.0, r_max)
        uvw = np.asarray(uvw, float)
        if c is None or not np.any(uvw):
            return None
        A = self.session.structure.A
        a = A @ uvw
        length = float(np.linalg.norm(a))
        u = a / length
        r = c.r - A @ np.asarray(origin, float)
        s = r @ u
        rho = np.linalg.norm(r - np.outer(s, u), axis=1)
        reach = min(float(r_max), float(self.shown.distance.max()) if len(self.shown) else 0.0)
        s_max = float(np.sqrt(max(reach ** 2 - radius ** 2, 0.0)))
        on = (rho <= radius) & (np.abs(s) <= s_max + 1e-9)
        s, rho, value, error = s[on], rho[on], c.value[on], c.error[on]
        # one series per unordered pair: C_ab(r) = C_ba(-r)
        labels = np.array(["-".join(sorted(label.split("-"))) for label in c.labels], dtype=object)[on]
        out = {"uvw": uvw, "length": length, "s_max": s_max, "mode": mode, "radius": radius,
               "origin": np.asarray(origin, float)}
        if mode == "line":
            if len(s):
                key = np.column_stack([np.unique(labels, return_inverse=True)[1].ravel(), np.round(r[on], 4)])
                _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
                inverse = inverse.ravel()
                n = np.bincount(inverse).astype(float)
                value = np.bincount(inverse, value) / n
                error = np.sqrt(np.bincount(inverse, error ** 2)) / n
                s, rho, labels = s[first], rho[first], labels[first]
                order = np.argsort(s, kind="stable")
                s, rho, labels, value, error, n = s[order], rho[order], labels[order], value[order], error[order], \
                    n[order]
            else:
                n = np.zeros(0)
            out.update(s=s, x=s / length, value=value, error=error, n=n.astype(int), rho=rho, label=labels)
            return out
        # projection: layers of equal s
        n_origin = max(len(np.unique(c.sites[:, 0])), 1)
        if len(s):
            order = np.argsort(s, kind="stable")
            s, value, error, labels = s[order], value[order], error[order], labels[order]
            layer = np.r_[0, np.cumsum(np.diff(s) > group)]
            # vectors of one orbit: same layer, distance, coefficient and error
            dist = np.round(c.distance[on][order], 4)
            key = np.column_stack([layer, dist, value, error])
            _, first, orbit = np.unique(key, axis=0, return_index=True, return_inverse=True)
            orbit = orbit.ravel()
            m = np.bincount(orbit).astype(float)
            ol, ov, oe = layer[first], value[first], error[first]
            total = np.bincount(ol, m * ov)
            sigma = np.sqrt(np.bincount(ol, (m * oe) ** 2))
            n = np.bincount(layer)
            centre = np.bincount(layer, s) / n
            mean, mean_error = total / n, sigma / n
            value, error = total / n_origin, sigma / n_origin
        else:
            centre = mean = mean_error = value = error = np.zeros(0)
            n = np.zeros(0, int)
        out.update(s=centre, x=centre / length, value=value, error=error, n=n, mean=mean, mean_error=mean_error,
                   n_origin=n_origin)
        return out

    @staticmethod
    def correlation_length(s, value, error):
        """
        Damped cosine through the points beyond ``s = 0``:

        .. math::

            C(s) = e^{-|s|/\\xi}\\,(a \\cos q|s| + b \\sin q|s|),

        with the envelope :math:`\\pm A e^{-|s|/\\xi}`, :math:`A =
        \\sqrt{a^2 + b^2}`. Correlations that oscillate about zero
        (staggered, incommensurate or with nodes) keep all their points,
        signs included; :math:`q = 0` is a monotonic decay and :math:`q =
        \\pi/\\Delta` (the median spacing of the points) alternates. A grid over
        :math:`(\\xi, q)` with the linear :math:`(a, b)` at each, refined
        by least squares.

        Returns
        -------
        fit : dict or None
            ``xi``, ``esd`` (of :math:`\\xi`), ``amplitude`` (:math:`A`),
            ``q`` (per Angstrom when ``s`` is), ``q_esd``, ``a``, ``b``,
            ``chi2`` (reduced) and ``span`` (the largest :math:`|s|`
            fitted) and ``kind`` ("monotonic", "alternating" or
            "oscillating"); None for fewer than five points or no decay.
        """

        from scipy.optimize import least_squares

        s, value, error = (np.asarray(x, float) for x in (s, value, error))
        keep = np.abs(s) > 1e-6
        x, y = np.abs(s[keep]), value[keep]
        sy = np.where(error[keep] > 0, error[keep], 1.0) if np.any(error[keep] > 0) else np.ones(len(x))
        distinct = np.unique(np.round(x, 6))
        if len(x) < 5 or len(distinct) < 3:
            return None
        step = np.median(np.diff(distinct))  # irregular line cuts: the typical spacing sets the Nyquist q
        span = x.max()
        q_max = np.pi / step

        def linear(xi, q):
            damp = np.exp(-x / xi)
            X = np.column_stack([damp * np.cos(q * x), damp * np.sin(q * x)]) / sy[:, None]
            ab = np.linalg.lstsq(X, y / sy, rcond=None)[0]
            return ab, X @ ab - y / sy

        best = None
        for xi in np.geomspace(0.25 * step, 20 * span, 48):
            for q in np.linspace(0, q_max, int(np.clip(4 * span / step, 61, 801)) + 1):
                ab, res = linear(xi, q)
                chi2 = res @ res
                if best is None or chi2 < best[0]:
                    best = (chi2, xi, q, ab)
        _, xi0, q0, ab0 = best

        def residual(p):
            xi, q, a, b = p
            damp = np.exp(-x / xi)
            return (damp * (a * np.cos(q * x) + b * np.sin(q * x)) - y) / sy

        lower, upper = [1e-3 * step, 0.0, -np.inf, -np.inf], [100 * span, q_max, np.inf, np.inf]
        p0 = np.clip([xi0, q0, *ab0], [lo + 1e-12 if np.isfinite(lo) else -np.inf for lo in lower], upper)
        sol = least_squares(residual, p0, bounds=(lower, upper), x_scale="jac")
        xi, q, a, b = sol.x
        damp = np.exp(-x / xi)
        sine, cosine = np.linalg.norm(damp * np.sin(q * x) / sy), np.linalg.norm(damp * np.cos(q * x) / sy)
        if sine < 1e-6 * cosine or q < 1e-9 * q_max or q > (1 - 1e-9) * q_max:
            # on a bound (monotonic or alternating): the sine term vanishes, refine xi and a only
            q = 0.0 if q < 0.5 * q_max else q_max
            sol = least_squares(lambda p: residual([p[0], q, p[1], 0.0]), [xi, a],
                                bounds=([lower[0], -np.inf], [upper[0], np.inf]), x_scale="jac")
            (xi, a), b = sol.x, 0.0
            jac = np.zeros((len(x), 4))
            jac[:, [0, 2]] = sol.jac
            n_par = 2
        else:
            jac, n_par = sol.jac, 4
        dof = max(len(x) - n_par, 1)
        chi2 = float(sol.fun @ sol.fun / dof)
        cov = np.linalg.pinv(jac.T @ jac)
        if np.any(error[keep] > 0):  # scale by the reduced chi^2 when it exceeds 1
            cov = cov * max(1.0, chi2)
        else:
            cov = cov * chi2
        if not np.isfinite(xi) or xi >= 99 * span:
            return None
        return dict(xi=float(xi), esd=float(np.sqrt(max(cov[0, 0], 0))), amplitude=float(np.hypot(a, b)),
                    q=float(q), q_esd=float(np.sqrt(max(cov[1, 1], 0))), a=float(a), b=float(b), chi2=chi2,
                    span=float(span), kind="monotonic" if q == 0 else ("alternating" if q == q_max else "oscillating"))

    def write_cut(self, cut, filename):
        """CSV of a cut: s (Angstrom), s in lattice units of [x,y,z], value, error, vectors (and pair or mean)."""
        import csv

        with open(filename, "w", newline="") as fh:
            xyz = ",".join(f"{x:g}" for x in cut["uvw"])
            fh.write(f"# {cut['mode']} cut along [{xyz}]; length {cut['length']:.6g} A; "
                     f"radius {cut['radius']:g} A; origin ({','.join(f'{x:g}' for x in cut['origin'])})\n")
            w = csv.writer(fh)
            if cut["mode"] == "line":
                w.writerow(["s (A)", "s (l.u.)", "value", "error", "vectors", "rho (A)", "pair"])
                for row in zip(cut["s"], cut["x"], cut["value"], cut["error"], cut["n"], cut["rho"], cut["label"]):
                    w.writerow([f"{row[0]:.6f}", f"{row[1]:.6f}", f"{row[2]:.8g}", f"{row[3]:.4g}", row[4],
                                f"{row[5]:.4f}", row[6]])
            else:
                w.writerow(["s (A)", "s (l.u.)", "layer sum per site", "error", "mean", "mean error", "vectors"])
                for row in zip(cut["s"], cut["x"], cut["value"], cut["error"], cut["mean"], cut["mean_error"],
                               cut["n"]):
                    w.writerow([f"{row[0]:.6f}", f"{row[1]:.6f}", f"{row[2]:.8g}", f"{row[3]:.4g}",
                                f"{row[4]:.8g}", f"{row[5]:.4g}", row[6]])

    def save(self, filename):
        self.shown.save(filename)

    def write_shells(self, shells, filename):
        write_shells(shells, filename)


def in_plane_directions(hkl, A, n=6):
    """
    Two short independent lattice directions [x,y,z] with ``(h,k,l) . [x,y,z] = 0``, drawn right and up.

    The first is the shortest, preferring fewer nonzero and negative
    components ([100] over [110]); the second the shortest independent one
    at an acute or right angle to it, preferring non-negative components
    (hexagonal (001): [100] and [110] at 60 degrees, cubic (001): [100] and
    [010]).
    """
    g = np.arange(-n, n + 1)
    u = np.array(np.meshgrid(g, g, g, indexing="ij")).reshape(3, -1).T
    u = u[(u @ np.asarray(hkl) == 0) & np.any(u != 0, axis=1)]
    divisor = np.gcd.reduce(np.abs(u), axis=1)
    u = np.unique(u[divisor == 1], axis=0)
    length = np.round(np.linalg.norm(u @ A.T, axis=1), 6)
    nonzero, negative = np.sum(u != 0, axis=1), np.sum(u < 0, axis=1)
    order = np.lexsort((-u[:, 2], -u[:, 1], -u[:, 0], negative, nonzero, length))
    first = u[order[0]]
    a = A @ first
    order2 = np.lexsort((-u[:, 2], -u[:, 1], -u[:, 0], nonzero, negative, length))
    for v in u[order2]:
        b = A @ v
        if np.linalg.norm(np.cross(a, b)) > 1e-6 * np.linalg.norm(a) * np.linalg.norm(b) and a @ b >= -1e-9:
            return np.array([first, v])
    raise ValueError("no in-plane lattice directions")

