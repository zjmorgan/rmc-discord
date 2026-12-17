"""
Tutorial screenshots: stacking correlations of Rh0.1Ru0.9Cl3, CORELLI.

The settings follow ``examples/rucl3_figure.py``: rigid layers, three per
cell (R-3 in hexagonal axes) at z = 1/3, layer separations up to 6, rods
of coherence length 21 Å, obverse and reverse twins 50:50, whole Bragg
spheres of 0.12 1/A, the neighbourhoods of the strongest peaks
(|F|^2 above 5% of the largest, 0.5 1/A) and the powder rings masked, no
merging, half held out.
"""

from utilities import DATA, first, run_qt_scenario, tutorial

ROOT = DATA / "Rh0p1Ru0p9Cl3"

CASE = dict(
    prefix="RuCl3",
    cif=ROOT / "RuCl3.cif",
    model=dict(sites=(), channels=(), r_max=1.0,
               stacking=dict(n_layers=3, z0="1/3", delta_max=6, xi=21.0)),
    data=dict(data=first(ROOT, "*126x361x126_data.nxs"), norm=first(ROOT, "*126x361x126_norm.nxs")),
    sampling=dict(q=(0.5, 6.0), bragg=0.12, rings=True, merge=None, held_out=0.5, strong=(0.05, 0.5),
                  twins=[("x, y, z", 0.5), ("-x, -y, z", 0.5)]),
    slice=("Axis 1/2", 0.0),
    thickness=0.04,
    fit=dict(knots=0.5, ridge=1e-8),
    correlations=dict(r_max=35, plane=(1, -1, 0)),
)

if __name__ == "__main__":
    run_qt_scenario(lambda app, window, errors: tutorial(app, window, errors, CASE))
