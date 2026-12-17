"""
Tutorial screenshots: magnetic pair correlations of bixbyite (Fe,Mn)2O3, CORELLI.

The settings follow ``examples/bixbyite_figure.py`` (the paper's figure):
the 6 K - 300 K difference, isotropic spin correlations of the Fe/Mn
sites to 22 Å, Tukey's fences of the 300 K peaks, and half of the
observations held out (one bin per orbit: the data are symmetrized).
"""

from utilities import DATA, first, run_qt_scenario, tutorial

ROOT = DATA / "bixbyite"

CASE = dict(
    prefix="Bixbyite",
    cif=ROOT / "bixbyite.cif",
    model=dict(magnetic=("Isotropic", {"Fe1": ("Fe3+", 5.92), "Mn1": ("Mn3+", 4.90), "Fe2": ("Fe3+", 5.92),
                                       "Mn2": ("Mn3+", 4.90)}), difference=True, r_max=22.0),
    data=dict(data=first(ROOT, "bixbyite_006K_*.nxs"), subtract=first(ROOT, "bixbyite_300K_*.nxs")),
    sampling=dict(q=(0.3, 7.0), bragg=0.2, fences=(1.5, "Background"), merge="first", held_out=0.5),
    fit=dict(knots=0.9, ridge=1e-6),
    correlations=dict(r_max=22, plane=(0, 0, 1)),
)

if __name__ == "__main__":
    run_qt_scenario(lambda app, window, errors: tutorial(app, window, errors, CASE))
