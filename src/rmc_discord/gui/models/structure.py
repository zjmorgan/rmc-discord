"""Structure application: average structure, disordered sites, pair-correlation model."""

import itertools
import re
from dataclasses import replace

import numpy as np

from rmc_discord.crystal import tables
from rmc_discord.crystal.cif import read_cif
from rmc_discord.crystal.structure import Crystal
from rmc_discord.gui.models.base_model import BaseModel, site_name
from rmc_discord.pairs import Structure
from rmc_discord.pairs.workflow import ModelSpec, PairModel


def parse_mapping(text, many=False, number=False):
    """
    Parse ``"A: x; B: y"`` into a dict.

    With ``many`` the values are comma-separated lists; with ``number``
    they are floats.
    """
    out = {}
    for item in text.replace("\n", ";").split(";"):
        if not item.strip():
            continue
        if ":" not in item:
            raise ValueError(f"expected 'key: value' in {item.strip()!r}")
        key, value = (s.strip() for s in item.split(":", 1))
        if many:
            out[key] = [v.strip() for v in value.split(",") if v.strip()]
        elif number:
            out[key] = float(value)
        else:
            out[key] = value
    return out


def format_mapping(mapping):
    return "; ".join(
        f"{k}: {', '.join(v) if isinstance(v, (list, tuple)) else v}" for k, v in mapping.items()
    )


class StructureModel(BaseModel):
    def __init__(self, session):
        super().__init__(session)
        self.cif = None
        self.filename = None

    # ------------------------------------------------------------------

    def load_cif(self, filename):
        self.cif = read_cif(filename)
        self.filename = str(filename)
        crystal = self.make_crystal(self.cif.cell, {})
        self.session.set_crystal(crystal, Structure.from_crystal(crystal))
        return crystal

    def make_crystal(self, cell, occupancies):
        sites = [replace(s, occupancy=float(occupancies.get(s.label, s.occupancy))) for s in self.cif.sites]
        return Crystal(tuple(cell), self.cif.space_group, sites, operators=self.cif.operators, number=self.cif.number)

    def site_rows(self):
        """Asymmetric sites: label, type, occupancy, x, y, z, U_iso, multiplicity."""
        crystal = self.crystal
        if crystal is None:
            return []
        mult = np.bincount(crystal.atom_index, minlength=len(crystal.asymmetric))
        rows = []
        for k, s in enumerate(crystal.asymmetric):
            U = s.U_iso if s.U is None else float(np.trace(crystal._U_cartesian(s)) / 3)
            rows.append(dict(label=s.label, symbol=s.symbol, occupancy=s.occupancy,
                             x=s.xyz[0], y=s.xyz[1], z=s.xyz[2], U=U, multiplicity=int(mult[k])))
        return rows

    @staticmethod
    def magnetic_positions(crystal, ions, moments):
        """
        Magnetic positions from ``{label: ion}`` and ``{ion or label: moment}``.

        Co-located CIF labels form one position, named by its first label,
        with the occupancy-weighted moment of its magnetic occupants
        (non-magnetic occupants and vacancies carry none).

        Returns
        -------
        labels : list of str
        mixtures : dict
            ``{label: [(occupancy, ion or None), ...]}``.
        by_ion : dict
            ``{ion: moment}``.
        """
        unknown = set(ions) - {s.label for s in crystal.asymmetric}
        if unknown:
            raise ValueError(f"unknown labels in magnetic ions: {sorted(unknown)}")
        by_ion = {}
        for label, ion in ions.items():
            moment = moments.get(label, moments.get(ion))
            if moment is None:
                raise ValueError(f"no moment for {label} ({ion})")
            by_ion[ion] = float(moment)
        groups = []
        for s in crystal.asymmetric:
            for g in groups:
                d = (g[0].xyz - s.xyz + 0.5) % 1 - 0.5
                if np.all(np.abs(d) < 1e-4):
                    g.append(s)
                    break
            else:
                groups.append([s])
        labels, mixtures = [], {}
        for g in groups:
            if not any(s.label in ions for s in g):
                continue
            labels.append(g[0].label)
            mixtures[g[0].label] = [(float(s.occupancy), ions.get(s.label)) for s in g]
        return labels, mixtures, by_ion

    def magnetic_rows(self):
        """Sites that can carry a moment: ``dict(label, ions, ion)`` with a default ion."""
        from rmc_discord.crystal.moments import magnetic_ions, parse_ion, spin_states

        rows = []
        crystal = self.session.crystal
        if crystal is None:
            return rows
        for s in crystal.asymmetric:
            # the CIF type symbol may carry a charge (Ho3+, O2-) or a label suffix (Fe1): use its element
            element = re.match(r"[A-Z][a-z]?", s.symbol.strip())
            if element is None:
                continue
            ions = [i for i in magnetic_ions(element.group()) if parse_ion(i)[1] > 0 and spin_states(i)]  # cations
            if not ions:
                continue
            charges = {parse_ion(i)[1]: i for i in ions}
            try:
                given = parse_ion(s.symbol)[1]  # the CIF's own charge, when it names an ion
            except ValueError:
                given = 0
            if given > 0 and not spin_states(f"{element.group()}{given}+"):
                continue  # the CIF names an ion without a moment (e.g. Ti4+, d0)
            default = next((charges[q] for q in (given, 3, 2) if q in charges), ions[0])
            rows.append(dict(label=s.label, ions=ions, ion=default))
        return rows

    def build_model(self, cell, occupancies, labels, channels, magnetic, ions, moments, r_max, cluster_distance,
                    restrict=(None, None), difference=False, g=None, radiation="neutron", options=None,
                    progress=None):
        """
        Crystal with the edited lattice and occupancies, and its pair model.

        Parameters
        ----------
        labels : list of str
            Sites with occupational/displacive disorder.
        channels : dict
            ``occupancy``, ``size_effect``, ``displacement`` booleans.
        magnetic : {None, "isotropic", "tensor"}
        ions, moments : dict
            ``{label: ion}`` and ``{ion: moment}`` of the magnetic sites.
        r_max : float or tuple
            Pair range, or ``(r_a, r_b, r_c)`` along a, b and c.
        restrict : tuple
            ``(axis, plane)`` restricting displacement directions (either may be None).
        g : dict, optional
            ``{ion: g}`` Landé factors for the form factors (2 by default).
        radiation : {"neutron", "xray"}
            Scattering lengths or X-ray form factors (no magnetic channel).
        options : dict, optional
            Further :class:`~rmc_discord.pairs.workflow.ModelSpec` fields
            (``cylinder``, ``size_r_max``, ``neighbours``,
            ``neighbour_r_max``, ``free_self``).
        """
        if progress:
            progress("Building crystal.", 20)
        crystal = self.make_crystal(cell, occupancies)
        structure = Structure.from_crystal(crystal)
        mlabels, mixtures, by_ion = ([], {}, {})
        if magnetic and radiation == "xray":
            raise ValueError("X-rays have no magnetic channel")
        if magnetic:
            if not ions:
                raise ValueError("check at least one magnetic site for a magnetic model")
            mlabels, mixtures, by_ion = self.magnetic_positions(crystal, ions, moments)
        spec = ModelSpec(active=list(labels), r_max=_range(r_max), cluster_distance=float(cluster_distance),
                         occupancy=channels.get("occupancy", False), size_effect=channels.get("size_effect", False),
                         displacement=channels.get("displacement", False), self_term=channels.get("self_term", False),
                         axis=restrict[0], plane=restrict[1],
                         magnetic=magnetic, magnetic_sites=mlabels, ions=mixtures, moments=by_ion,
                         g={ion: v for ion, v in (g or {}).items() if ion in by_ion}, difference=difference,
                         radiation=radiation, **(options or {}))
        if progress:
            progress("Finding pair orbits and constraints.", 50)
        model = PairModel(structure, spec)
        if progress:
            progress("Model built!", 100)
        return crystal, structure, model

    def model_rows(self):
        model = self.session.model
        if model is None:
            return []
        rows = []
        for b in model.blocks:
            sites = ", ".join(dict.fromkeys(b.sites.label))
            orbits = len(b.columns) if b.kind == "orbit" else b.orbits.n_orbits
            rows.append(dict(channel=b.name if b.report else f"{b.name} (fixed)", sites=sites, orbits=orbits,
                             coefficients=b.n,
                             free=b.parameterization.n_free))
        return rows

    # ------------------------------------------------------------------
    # display

    def _symbols(self):
        return {s.label: s.symbol for s in self.crystal.asymmetric}

    def unit_cell_atoms(self, active=()):
        """
        Atoms of the unit cell with boundary copies.

        Returns positions (A), RGB colors, radii, opacity mask (active
        labels opaque), labels, and fractional positions ``x``.
        """
        crystal = self.crystal
        xyz = crystal.atom_xyz
        labels = np.array([crystal.asymmetric[i].label for i in crystal.atom_index], dtype=object)
        occ = np.array([crystal.asymmetric[i].occupancy for i in crystal.atom_index])
        all_x, all_l, all_o = [xyz], [labels], [occ]
        for shift in itertools.product([0, 1], repeat=3):
            shift = np.array(shift)
            if not shift.any():
                continue
            keep = np.all((xyz < 1e-3) | (shift == 0), axis=1)
            if np.any(keep):
                all_x.append(xyz[keep] + shift)
                all_l.append(labels[keep])
                all_o.append(occ[keep])
        xyz, labels, occ = np.concatenate(all_x), np.concatenate(all_l), np.concatenate(all_o)
        style = self._style(crystal.cartesian(xyz), labels, set(active), occ)
        style["x"] = xyz
        return style

    def _style(self, r, labels, active, occupancy):
        symbols = self._symbols()
        colors, radii = {}, {}
        for label in set(labels):
            symbol = symbols.get(label, label)
            try:
                colors[label] = tables.color(symbol)
            except (KeyError, ValueError):
                colors[label] = (0.6, 0.6, 0.6)
            try:
                radii[label] = tables.radius(symbol)
            except (KeyError, ValueError):
                radii[label] = 1.0
        rgb = np.array([colors[l] for l in labels]).reshape(-1, 3)
        radius = 0.35 * np.array([radii[l] for l in labels])
        opaque = np.array([l in active for l in labels], dtype=bool)
        return dict(r=r, rgb=(255 * rgb).astype(np.uint8), radius=radius, active=opaque, labels=labels,
                    occupancy=occupancy)

    @staticmethod
    def _charge_sign(symbol):
        """Sign of the charge in a type symbol such as ``Ba2+`` or ``O2-`` (0 if none)."""
        import re

        m = re.search(r"\d*([+-])\s*$", str(symbol))
        return 0 if m is None else (1 if m.group(1) == "+" else -1)

    def _covalent(self, label, symbols):
        try:
            return tables.radius(symbols.get(label, label), "Covalent (single bond)")
        except (KeyError, ValueError):
            return 1.0

    def bonds(self, style, max_length=0.0, complete=True, tolerance=1.15, min_length=0.5):
        """
        Bonds between drawn atoms and their periodic neighbors.

        A pair is bonded when its distance lies between ``min_length`` and
        ``max_length`` (A), or, with ``max_length`` zero, below
        ``tolerance`` times the sum of the covalent radii. Neighbors are
        searched over all lattice translations, so bonds across the cell
        boundary are found. With ``complete`` a neighbor outside the drawn
        atoms is added to them (VESTA's "search additional atoms if A1 is
        included in the boundary"); otherwise only bonds between drawn
        atoms are kept.

        Returns
        -------
        style : dict
            ``style`` with any added atoms appended.
        pairs : ndarray of int, (n, 2)
            Indices of the bonded atoms in the returned style.
        """
        from scipy.spatial import cKDTree

        crystal = self.crystal
        symbols = self._symbols()
        x0 = np.asarray(crystal.atom_xyz, float)
        l0 = np.array([crystal.asymmetric[i].label for i in crystal.atom_index], dtype=object)
        o0 = np.array([crystal.asymmetric[i].occupancy for i in crystal.atom_index])
        shifts = np.array(list(itertools.product([-1, 0, 1], repeat=3)), float)
        cx = (x0[None] + shifts[:, None]).reshape(-1, 3)
        cl, co = np.tile(l0, len(shifts)), np.tile(o0, len(shifts))
        cr = crystal.cartesian(cx)
        cov = {l: self._covalent(l, symbols) for l in set(l0)}
        sign = {l: self._charge_sign(symbols.get(l, l)) for l in set(l0)}
        reach = max_length if max_length > 0 else tolerance * 2 * max(cov.values())
        x, r = np.asarray(style["x"], float), np.asarray(style["r"], float)
        labels = np.asarray(style["labels"], dtype=object)
        index = {tuple(np.round(v, 4) + 0.0): i for i, v in enumerate(x)}
        added, pairs = {}, set()
        for i, near in enumerate(cKDTree(cr).query_ball_point(r, reach)):
            for j in near:
                d = np.linalg.norm(cr[j] - r[i])
                cutoff = max_length if max_length > 0 else tolerance * (cov[labels[i]] + cov[cl[j]])
                if d < min_length or d > cutoff:
                    continue
                if max_length <= 0 and sign[labels[i]] * sign[cl[j]] > 0:
                    continue
                key = tuple(np.round(cx[j], 4) + 0.0)
                k = index.get(key)
                if k is None:
                    if not complete:
                        continue
                    k = added.setdefault(key, (len(x) + len(added), j))[0]
                if k != i:
                    pairs.add((min(i, k), max(i, k)))
        if added:
            js = [j for _, j in sorted(added.values())]
            active = set(labels[np.asarray(style["active"], bool)])
            extra = self._style(cr[js], cl[js], active, co[js])
            extra["x"] = cx[js]
            style = {k: np.concatenate([np.asarray(style[k]), np.asarray(extra[k])]) for k in extra}
        return style, np.array(sorted(pairs), int).reshape(-1, 2)

    def cell_edges(self, N=(1, 1, 1)):
        """Line segments of the (super)cell outline, (12, 2, 3)."""
        corners = np.array(list(itertools.product([0, 1], repeat=3)), dtype=float)
        edges = []
        for i, j in itertools.combinations(range(8), 2):
            if np.sum(np.abs(corners[i] - corners[j])) == 1:
                edges.append((corners[i] * N, corners[j] * N))
        return self.crystal.cartesian(np.array(edges))


def _range(r_max):
    """A float for a spherical range, else a tuple of three reaches."""
    r = tuple(float(v) for v in np.atleast_1d(r_max))
    return r[0] if len(set(r)) == 1 else r
