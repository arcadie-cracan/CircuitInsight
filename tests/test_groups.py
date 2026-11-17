"""Groups that recur, found and named (analysis/groups.py)."""
import sys
import warnings
from pathlib import Path

import sympy as sp

from circuitinsight.analysis.groups import name, recurring_groups

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_reduction import affc  # noqa: E402


def test_a_sum_that_recurs_is_found_with_what_comes_with_it():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        H = affc()
    found = {str(g.inner): g for g in recurring_groups(H)}
    g = found["Gm3 + Gma"]
    assert g.count >= 2 and "Ca" in str(g.always) and "times" in g.describe()
    assert "R2 + RL" in found


def test_a_group_is_put_in_under_its_name():
    """A_2h = (g_m2 + g_ma) R_a, put in where its terms stand together over
    a cofactor and where it is a factor of a product (Peng and Sansen
    2004)."""
    Gm2, Gm3, Gma, Gmf, Ra, Ca, A = sp.symbols("Gm2 Gm3 Gma Gmf Ra Ca A2h", positive=True)
    group = {A: (Gm2 + Gma) * Ra}
    e = Gm2 * Gm3 / (Ca * Gm2 * Gm3 * Ra + Ca * Gm3 * Gma * Ra + Ca * Gmf)
    assert sp.simplify(name(e, group) - Gm2 * Gm3 / (Ca * (A * Gm3 + Gmf))) == 0
    short = Gm2 / (Ca * Ra * (Gm2 + Gma))
    assert sp.simplify(name(short, group) - Gm2 / (A * Ca)) == 0
    # where the cofactor lacks R_a the group is not there, and nothing changes
    assert sp.simplify(name(Gm2 + Gma, group) - (Gm2 + Gma)) == 0
