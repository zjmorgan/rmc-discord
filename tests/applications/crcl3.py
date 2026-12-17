"""
Tutorial screenshots: two-dimensional spin correlations of CrCl3 above T_N, CORELLI.

The settings follow ``examples/crcl3_figure.py`` (the paper's figure):
the 18 K - 100 K difference, isotropic spin correlations of Cr to 45 Å in
the layer and 18 Å across, plus the pairs within 6 Å of c up to 36 Å,
obverse and reverse twins (61:39), Tukey's fences of the 100 K peaks, and
a smoothness weight along c* under the masked bins.
"""

from utilities import DATA, first, run_qt_scenario, tutorial

ROOT = DATA / "CrCl3"

CASE = dict(
    prefix="CrCl3",
    cif=ROOT / "CrCl3.cif",
    model=dict(magnetic=("Isotropic", {"Cr0": ("Cr3+", 3.0)}), difference=True, r_max=(45.0, 45.0, 18.0),
               cylinder=((0, 0, 1), 6.0, 36.0)),
    data=dict(data=first(ROOT, "CrCl3_18K_*_data.nxs"), norm=first(ROOT, "CrCl3_18K_*_norm.nxs"),
              subtract=first(ROOT, "CrCl3_100K_*_data.nxs"), subtract_norm=first(ROOT, "CrCl3_100K_*_norm.nxs")),
    sampling=dict(q=(0.35, 5.0), bragg=0.3, fences=(1.5, "Background"), merge="mean", held_out=0.5,
                  twins=[("x, y, z", 0.61), ("-x, -y, z", 0.39)]),
    fit=dict(knots=0.5, ridge=1e-6, smooth=0.01, smooth_z=True),
    correlations=dict(r_max=45, plane=(0, 0, 1)),
)

if __name__ == "__main__":
    run_qt_scenario(lambda app, window, errors: tutorial(app, window, errors, CASE))
