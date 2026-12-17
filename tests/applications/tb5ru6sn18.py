"""
Tutorial screenshots: occupational correlations of Tb5Ru6Sn18, TOPAZ, 293 K.

The settings follow ``examples/tb5ru6sn18_figure.py``: the partially
occupied Tb2, Sn1 and Sn2 to 26 Å, clusters within 1.2 Å, the measured
background subtracted, |h|, |k|, |l| <= 15, Tukey's fences of the Bragg
peaks at 0.14 1/A, the m-3m data merged, half held out, a background
polynomial of degree 2 in |Q|^2, a smoothness weight of 1 under the
masked Bragg bins, and the participation scan of two units: the Tb2/Sn1
lines and the Sn2 cages.
"""

from utilities import DATA, first, run_qt_scenario, tutorial

ROOT = DATA / "Tb5Ru6Sn18_293K"

CASE = dict(
    prefix="Tb5Ru6Sn18",
    cif=ROOT / "Tb5Ru6Sn18.cif",
    model=dict(sites=("Tb2", "Sn1", "Sn2"), channels=("occupancy",), r_max=26.0, cluster=1.2),
    data=dict(data=first(ROOT, "*m-3m_data.nxs"), norm=first(ROOT, "*m-3m_norm.nxs"),
              subtract=first(ROOT, "*m-3m_bkg_data.nxs"), subtract_norm=first(ROOT, "*m-3m_bkg_norm.nxs")),
    sampling=dict(h_max=15, bragg=0.14, fences=(1.5, "Data"), merge="first", held_out=0.5),
    slice=("Axis 1/2", 1.0),
    fit=dict(background="polynomial", degree=2, smooth=1.0, units="Tb2/Sn1 lines: Tb2 Sn1; Sn2 cages: Sn2"),
    correlations=dict(r_max=26, plane=(0, 0, 1)),
)

if __name__ == "__main__":
    run_qt_scenario(lambda app, window, errors: tutorial(app, window, errors, CASE))
