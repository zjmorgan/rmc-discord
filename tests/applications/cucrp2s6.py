"""
Tutorial screenshots: Cu occupancy and S displacement correlations of CuCrP2S6, X-ray.

The settings follow ``examples/cucrp2s6_figure.py`` (the paper's model):
230 K X-ray data, Cu occupancy correlations to 24 Å (up and down sites
of an octahedron grouped), the S size effect of the Cu occupancy to
12 Å, the stacking-fault rods and Tukey's fences of the Bragg peaks
masked, and a smoothness weight under the masked bins.
"""

from utilities import DATA, run_qt_scenario, tutorial

ROOT = DATA / "CuCrP2S6_230K"

CASE = dict(
    prefix="CuCrP2S6",
    cif=ROOT / "CuCrP2S6.cif",
    model=dict(sites=("Cu1",), channels=("occupancy",), radiation="xray", r_max=24.0, cluster=3.0,
               neighbours=("S1", "S2", "S3"), neighbour_r_max=12.0),
    data=dict(data=str(ROOT / "CuCrP2S6_230K_norm.nxs")),
    sampling=dict(q=(0.6, 100.0), bragg=0.25, fences=(1.5, "Data"), merge="first", held_out=0.5,
                  rods=("l", "h+k=2n, k≠3n", (0.05, 0.1))),
    fit=dict(knots=0.5, smooth=0.3),
    correlations=dict(r_max=24, plane=(0, 0, 1)),
)

if __name__ == "__main__":
    run_qt_scenario(lambda app, window, errors: tutorial(app, window, errors, CASE))
