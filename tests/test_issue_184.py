import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from adjustText import adjust_text, get_bboxes


def test_pathcollection_from_vlines_paths():
    npeaks = 5
    xs = np.linspace(0.1, 0.9, npeaks)
    heights = np.full(npeaks, 0.8)

    fig, ax = plt.subplots(figsize=(4, 4))
    vlines = ax.vlines(xs, 0.0, heights)
    texts = [ax.text(x, 0.4, "note", ha="center", va="center") for x in xs]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    pathcoll = mpl.collections.PathCollection(vlines.get_paths())
    bboxes = get_bboxes(pathcoll, ax=ax)
    assert len(bboxes) == npeaks

    adjust_text(texts, objects=pathcoll, avoid_self=False, ax=ax)
    for t, x in zip(texts, xs):
        assert t.get_position() != (x, 0.4)
    plt.close(fig)


def test_linecollection_as_objects():
    fig, ax = plt.subplots(figsize=(4, 4))
    xs = np.array([0.3, 0.7])
    vlines = ax.vlines(xs, 0.2, 0.8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    bboxes = get_bboxes(vlines, ax=ax)
    assert len(bboxes) == 2

    texts = [ax.text(x, 0.5, "hit", ha="center", va="center") for x in xs]
    adjust_text(texts, objects=vlines, avoid_self=False, ax=ax)
    for t, x in zip(texts, xs):
        assert t.get_position() != (x, 0.5)
    plt.close(fig)


def test_empty_and_normal_scatter_pathcollection():
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    empty_sc = ax.scatter([], [])
    assert get_bboxes(empty_sc, ax=ax) == []
    t_empty = ax.text(5, 5, "stay", ha="center", va="center")
    adjust_text([t_empty], objects=empty_sc, avoid_self=False, ax=ax)
    ex, ey = t_empty.get_position()
    assert abs(ex - 5) < 0.1 and abs(ey - 5) < 0.1

    sc = ax.scatter([5], [5], s=400)
    t_sc = ax.text(5, 5, "move", ha="center", va="center")
    adjust_text([t_sc], objects=sc, avoid_self=False, ax=ax)
    sx, sy = t_sc.get_position()
    assert np.hypot(sx - 5, sy - 5) > 0.2
    plt.close(fig)
