"""
Tutorial screenshots: anisotropic spin correlations of Tb2Ir3Ga9, CORELLI.

The settings follow ``examples/tb2ir3ga9_figure.py`` (the paper's
figure): the 18 K - 75 K difference, the symmetric spin tensor of the Tb
honeycomb to 18 Å with a free self term, three twin domains about c,
Tukey's fences of the 75 K peaks and of the difference, and a smoothness
weight under the masked bins.
"""

from utilities import DATA, first, run_qt_scenario, tutorial

ROOT = DATA / "Tb2Ir3Ga9"

CASE = dict(
    prefix="Tb2Ir3Ga9",
    cif=ROOT / "Tb2Ir3Ga9.cif",
    model=dict(magnetic=("Tensor", {"Tb3": ("Tb3+", 9.72)}), difference=True, free_self=True, r_max=18.0),
    data=dict(data=first(ROOT, "Tb2Ir3Ga9_18K_*_data.nxs"), norm=first(ROOT, "Tb2Ir3Ga9_18K_*_norm.nxs"),
              subtract=first(ROOT, "Tb2Ir3Ga9_75K_*_data.nxs"), subtract_norm=first(ROOT, "Tb2Ir3Ga9_75K_*_norm.nxs")),
    sampling=dict(bragg=0.2, fences=(1.5, "Background and data", 0.25), merge="mean", held_out=0.5,
                  twins=[("x, y, z", 0.14), ("120 [0,0,1]", 0.12), ("240 [0,0,1]", 0.74)]),
    fit=dict(knots=0.9, ridge=1e-6, smooth=0.1),
    correlations=dict(r_max=18, plane=(0, 0, 1)),
)

if __name__ == "__main__":
    run_qt_scenario(lambda app, window, errors: tutorial(app, window, errors, CASE))
