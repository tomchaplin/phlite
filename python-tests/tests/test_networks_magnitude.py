"""Fuzz phlite.networks.magnitude (magnitude homology of digraphs) against Perseus 6's integral magnitude homology:
the ranks over Z/p follow from the integral groups by universal coefficients (the free rank, plus the torsion summands
of order divisible by p in degrees k and k - 1). Random small digraphs, and Kaneta and Yoshinaga's graph of RP^2,
which has 2-torsion."""

import itertools
import warnings

import perseus
from hypothesis import given, note, settings
from hypothesis import strategies as st

import networkx as nx
from phlite.networks import magnitude

MODULI = [2, 3, 5, 251]


def perseus_ranks(n, edges, l_max, p, pairs=None):
    """{(k, l): rank over Z/p} from Perseus's integral groups."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kwargs = dict(n=n, directed=True, lmax=l_max)
        if pairs:
            kwargs["pairs"] = pairs
        table = perseus.magnitude(edges, **kwargs)["table"]
    divisible = lambda group: sum(m for order, m in group["torsion"].items() if int(order) % p == 0) if group else 0
    ranks = {}
    for (k, l), group in table.items():
        rank = group["free"] + divisible(group) + divisible(table.get((k - 1, l)))
        if rank:
            ranks[(k, l)] = rank
    return ranks


def phlite_ranks(table):
    return {(k, l): r for l, row in enumerate(table) for k, r in enumerate(row) if r}


@st.composite
def digraphs(draw):
    n = draw(st.integers(1, 7))
    pairs = [(a, b) for a in range(n) for b in range(n) if a != b]
    edges = draw(st.lists(st.sampled_from(pairs), unique=True, max_size=len(pairs))) if pairs else []
    return n, edges


@given(digraphs(), st.integers(0, 5))
@settings(deadline=None)
def test_ranks_match_perseus(graph, l_max):
    n, edges = graph
    note(f"{n} {edges} l_max={l_max}")
    if not edges:
        # Perseus wants at least one edge; the homology is then one generator per node in MH_{0,0}
        assert magnitude(n, edges, l_max=l_max) == [[n]] + [[0] * (l + 1) for l in range(1, l_max + 1)]
        return
    together = magnitude(n, edges, l_max=l_max, modulus=MODULI)
    for p in MODULI:
        assert phlite_ranks(together[p]) == perseus_ranks(n, edges, l_max, p), p
        assert magnitude(n, edges, l_max=l_max, modulus=p) == together[p]


@given(digraphs(), st.integers(1, 5), st.data())
@settings(deadline=None)
def test_pairs_and_degrees(graph, l_max, data):
    """Each pair on its own, and fewer degrees, as a slice of the whole."""
    n, edges = graph
    by_pair = magnitude(n, edges, l_max=l_max, by_pair=True)
    s, t = data.draw(st.integers(0, n - 1)), data.draw(st.integers(0, n - 1))
    k_max = data.draw(st.integers(0, l_max))
    one = magnitude(n, edges, l_max=l_max, k_max=k_max, pairs=[(s, t)], by_pair=True)
    want = [row[: k_max + 1] for row in by_pair.get((s, t), [])]
    # (Pairs whose ranks, up to k_max, are all zero are left out)
    if not any(r for row in want for r in row):
        assert one == {}
    else:
        assert one == {(s, t): want}


def kaneta_yoshinaga_rp2():
    """The Hasse diagram of the face poset of the 6-vertex RP^2, with a bottom and a top: 33 nodes."""
    triangles = [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 5), (0, 5, 1), (1, 2, 4), (2, 3, 5), (3, 4, 1), (4, 5, 2), (5, 1, 3)]
    faces = {frozenset(s) for t in triangles for k in (1, 2, 3) for s in itertools.combinations(t, k)}
    g = nx.Graph()
    for face in faces:
        for v in face:
            if len(face) > 1:
                g.add_edge(face, face - {v})
        if len(face) == 1:
            g.add_edge("bottom", face)
        if len(face) == 3:
            g.add_edge(face, "top")
    return g


def test_rp2_has_2_torsion():
    """MH_{3,4}(bottom, top) of Kaneta and Yoshinaga's graph of RP^2 is H_1(RP^2) = Z/2: rank 1 over Z/2 (and
    MH_{4,4} too, by universal coefficients), 0 over Z/3 and Z/251."""
    g = kaneta_yoshinaga_rp2().to_directed()
    ranks = magnitude(g, l_max=4, pairs=[("bottom", "top")], modulus=[2, 3, 251], by_pair=True)
    assert len(g) == 33
    assert ranks[2][("bottom", "top")][4][3] == 1
    assert ranks[2][("bottom", "top")][4][4] == 1
    assert ranks[3] == {} or ranks[3][("bottom", "top")][4][3:] == [0, 0]
    assert ranks[251] == {} or ranks[251][("bottom", "top")][4][3:] == [0, 0]


@given(digraphs(), st.integers(0, 5))
@settings(deadline=None)
def test_integral_matches_perseus(graph, l_max):
    """Over the integers, free ranks and torsion against Perseus's integral groups."""
    n, edges = graph
    if not edges:
        return
    ours = magnitude(n, edges, l_max=l_max, integral=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        table = perseus.magnitude(edges, n=n, directed=True, lmax=l_max)["table"]
    free = {key: g["free"] for key, g in table.items() if g["free"]}
    assert {(k, l): r for l, row in enumerate(ours["free"]) for k, r in enumerate(row) if r} == free
    torsion = {key: {int(q): m for q, m in g["torsion"].items()} for key, g in table.items() if g["torsion"]}
    assert ours["torsion"] == torsion


def test_rp2_integral():
    """Kaneta and Yoshinaga's graph of RP^2: MH_{3,4}(bottom, top) = Z/2, exactly."""
    g = kaneta_yoshinaga_rp2().to_directed()
    ours = magnitude(g, l_max=4, pairs=[("bottom", "top")], integral=True)
    assert ours["torsion"] == {(3, 4): {2: 1}}


def test_result_object():
    """magnitude returns a MagnitudeHomology: a list of lists, with entries, groups, a table and the magnitude."""
    from phlite.networks import MagnitudeHomology

    # The directed 3-cycle
    mh = magnitude(3, [(0, 1), (1, 2), (2, 0)], l_max=3)
    assert isinstance(mh, MagnitudeHomology) and mh.modulus == 2
    assert mh[0] == [3] and mh.rank(0, 0) == 3 and mh.rank(1, 1) == 3 and mh.rank(5, 1) == 0
    assert mh.group(1, 1) == "F_2^3" and mh.group(2, 1) == "0"
    assert mh.magnitude_coefficients()[:2] == [3, -3]
    assert "l\\k" in repr(mh) and mh.to_array().shape == (4, 4)
    integral = magnitude(3, [(0, 1), (1, 2), (2, 0)], l_max=3, integral=True)
    assert integral.integral and integral["free"] == integral[:] and integral.group(0, 0) == "Z^3"
    both = magnitude(3, [(0, 1), (1, 2), (2, 0)], l_max=2, modulus=[2, 3])
    assert set(both) == {2, 3} and both[3].modulus == 3


# ---- Edge lengths (weighted=True) ----

CYCLE_EDGES = [(0, 1), (1, 0), (1, 2), (2, 3), (3, 1), (2, 4), (4, 0), (0, 2)]


def test_weights_are_ignored_unless_weighted():
    weighted = [(a, b, 2.5) for a, b in CYCLE_EDGES]
    assert magnitude(5, weighted, l_max=4) == magnitude(5, CYCLE_EDGES, l_max=4)


def test_unit_weights_are_unweighted():
    weighted = [(a, b, 1) for a, b in CYCLE_EDGES]
    assert magnitude(5, weighted, l_max=4, weighted=True) == magnitude(5, CYCLE_EDGES, l_max=4)


def test_scaling_lengths_scales_the_grading():
    """Every length times 3: MH_{k,3l} is MH_{k,l} of the unit graph, and other lengths are zero."""
    unit = magnitude(5, CYCLE_EDGES, l_max=3)
    scaled = magnitude(5, [(a, b, 3) for a, b in CYCLE_EDGES], l_max=9, weighted=True)
    for l in range(10):
        for k in range(l + 1):
            want = unit.rank(k, l // 3) if l % 3 == 0 and k <= l // 3 else 0
            assert scaled.rank(k, l) == want, (k, l)


def test_lengths_change_the_geodesics():
    """A path 0 -> 1 -> 2 with a shortcut 0 -> 2. With the shortcut of length 2 (its weight), 1 lies on a geodesic
    from 0 to 2, so (0, 1, 2) bounds (0, 2) and the pair has no homology at l = 2. With every edge of length 1 it
    doesn't, and (0, 1, 2) is a cycle in MH_{2,2}."""
    edges = [(0, 1, 1), (1, 2, 1), (0, 2, 2)]
    weighted = magnitude(3, edges, l_max=2, weighted=True, by_pair=True)
    unit = magnitude(3, edges, l_max=2, by_pair=True)
    assert (0, 2) not in weighted or weighted[(0, 2)].rank(2, 2) == weighted[(0, 2)].rank(1, 2) == 0
    assert unit[(0, 2)].rank(2, 2) == 1


def test_networkx_weights():
    G = nx.DiGraph()
    G.add_weighted_edges_from([(a, b, 2) for a, b in CYCLE_EDGES])
    assert magnitude(G, l_max=6, weighted=True) == magnitude(5, [(a, b, 2) for a, b in CYCLE_EDGES], l_max=6, weighted=True)


def test_non_integer_lengths_are_refused():
    import pytest

    for w in [0.5, 0, 1.5]:
        with pytest.raises(ValueError, match="positive"):
            magnitude(3, [(0, 1, w), (1, 2, 1)], l_max=2, weighted=True)
