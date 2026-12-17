"""
Tutorial screenshots: carbonate occupancy and size-effect correlations in
Ba3Co2O6(CO3)0.7, CORELLI.

The settings follow ``examples/co3_figure.py`` (the paper's model,
``ell30_10c_size_s30_b0.2t1.5``): the cell of the data, carbonate
occupancy correlations to 30 Å in the plane and 10 cells along c, their
size effect along c to 30 Å, the 6/mmm data as two equal domains of the
P-6 structure, Tukey's fences of the Bragg peaks, and the powder rings
masked. The carbonate occupancies are those of the paper's fit
(0.7 x 0.7/0.6).
"""

from utilities import DATA, first, run_qt_scenario, tutorial

ROOT = DATA / "Ba3Co2O6_CO3_0p7_50K"
OCCUPANCY = 0.7 * 0.7 / 0.6

CASE = dict(
    prefix="Carbonate",
    cif=ROOT / "Ba3Co2O6(CO3)0.7.cif",
    cell=(9.678936, 9.678936, 9.598821),
    occupancies={label: OCCUPANCY for label in ("C1", "C2", "O7", "O8")},
    model=dict(sites=("C1", "C2", "O7", "O8"), channels=("occupancy", "size effect"), axis=(0, 0, 1),
               size_r_max=30.0, r_max=(30.0, 30.0, 95.18)),
    data=dict(data=first(ROOT, "*6_mmm_data.nxs"), norm=first(ROOT, "*6_mmm_norm.nxs")),
    sampling=dict(bragg=0.2, fences=(1.5, "Data"), rings=True, merge="first", held_out=0.5,
                  twins=[("x, y, z", 0.5), ("y, x, z", 0.5)]),
    slice=("Axis 1/2", 2.8),
    fit=dict(knots=0.25),
    correlations=dict(r_max=30, plane=(1, -1, 0)),
)

if __name__ == "__main__":
    run_qt_scenario(lambda app, window, errors: tutorial(app, window, errors, CASE))
