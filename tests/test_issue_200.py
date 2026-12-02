import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.transforms import Bbox

from adjustText import adjust_text, get_renderer


def _bboxes_overlap(b1, b2):
    return b1.x0 < b2.x1 and b2.x0 < b1.x1 and b1.y0 < b2.y1 and b2.y0 < b1.y1


def test_fancy_arrow_patch_moves_label_outside_bbox():
    fig, ax = plt.subplots(figsize=(3, 3))
    arrow = FancyArrowPatch((0, 0), (10, 10))
    ax.add_patch(arrow)
    text = ax.text(5, 5, "I won't be nudged", ha="center", va="center")
    ax.set_xlim(-2, 12)
    ax.set_ylim(-2, 12)

    adjust_text([text], objects=[*ax.patches], avoid_self=False, ax=ax)

    renderer = get_renderer(fig)
    assert not _bboxes_overlap(
        text.get_window_extent(renderer), arrow.get_window_extent(renderer)
    )
    plt.close(fig)


def test_mixed_patches_rectangle_and_fancy_arrow():
    fig, ax = plt.subplots(figsize=(4, 4))
    rect = Rectangle((1, 1), 3, 3)
    arrow = FancyArrowPatch((6, 6), (9, 9))
    ax.add_patch(rect)
    ax.add_patch(arrow)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)

    t1 = ax.text(2.5, 2.5, "rect", ha="center", va="center")
    t2 = ax.text(7.5, 7.5, "arrow", ha="center", va="center")

    adjust_text([t1, t2], objects=[*ax.patches], avoid_self=False, ax=ax)

    renderer = get_renderer(fig)
    assert not _bboxes_overlap(
        t1.get_window_extent(renderer), rect.get_window_extent(renderer)
    )
    assert not _bboxes_overlap(
        t2.get_window_extent(renderer), arrow.get_window_extent(renderer)
    )
    plt.close(fig)


def test_legend_scatter_and_bbox_objects():
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot([0, 10], [0, 10], label="line")
    leg = ax.legend(loc="center")
    t_leg = ax.text(5, 5, "overlap legend", ha="center", va="center")
    adjust_text([t_leg], objects=[leg], avoid_self=False, ax=ax)
    renderer = get_renderer(fig)
    assert not _bboxes_overlap(
        t_leg.get_window_extent(renderer), leg.get_window_extent(renderer)
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4, 4))
    sc = ax.scatter([5], [5], s=400)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    t_sc = ax.text(5, 5, "overlap scatter", ha="center", va="center")
    adjust_text([t_sc], objects=sc, avoid_self=False, ax=ax)
    assert t_sc.get_position() != (5, 5)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    bbox = Bbox([[3, 3], [7, 7]])
    t_bbox = ax.text(5, 5, "overlap bbox", ha="center", va="center")
    adjust_text([t_bbox], objects=[bbox], avoid_self=False, ax=ax)
    renderer = get_renderer(fig)
    assert not _bboxes_overlap(
        t_bbox.get_window_extent(renderer), bbox.transformed(ax.transData)
    )
    plt.close(fig)
