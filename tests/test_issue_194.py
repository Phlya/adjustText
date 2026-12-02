import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from adjustText import adjust_text, get_2d_coordinates


def _count_overlaps(texts, ax):
    coords = get_2d_coordinates(texts, ax)
    overlaps = 0
    for i in range(len(coords)):
        for j in range(i + 1, len(coords)):
            if (
                coords[i, 0] < coords[j, 1]
                and coords[j, 0] < coords[i, 1]
                and coords[i, 2] < coords[j, 3]
                and coords[j, 2] < coords[i, 3]
            ):
                overlaps += 1
    return overlaps


def test_horizontally_aligned_texts_only_move_y():
    fig, ax = plt.subplots()
    xs = np.linspace(0.2, 0.3, 5)
    texts = [
        ax.text(x, 0.0, f"Label{i}", ha="center", va="center")
        for i, x in enumerate(xs)
    ]
    ax.set_xlim(0, 1)
    ax.set_ylim(-1, 1)

    adjust_text(texts, only_move="y", avoid_self=False, ax=ax)

    assert _count_overlaps(texts, ax) == 0
    plt.close(fig)


def test_horizontally_aligned_texts_default_move():
    fig, ax = plt.subplots()
    xs = np.linspace(0.2, 0.5, 10)
    texts = [
        ax.text(x, 0.0, f"Label{i}", ha="center", va="center")
        for i, x in enumerate(xs)
    ]
    ax.set_xlim(0, 1)
    ax.set_ylim(-1, 1)

    adjust_text(texts, avoid_self=False, ax=ax)

    assert _count_overlaps(texts, ax) == 0
    plt.close(fig)


def test_horizontally_aligned_texts_only_move_y_plus():
    fig, ax = plt.subplots()
    xs = np.linspace(0.2, 0.3, 5)
    texts = [
        ax.text(x, 0.0, f"Label{i}", ha="center", va="center")
        for i, x in enumerate(xs)
    ]
    ax.set_xlim(0, 1)
    ax.set_ylim(-1, 1)

    adjust_text(texts, only_move="y+", avoid_self=False, ax=ax)

    assert _count_overlaps(texts, ax) == 0
    assert all(t.get_position()[1] >= 0.0 for t in texts)
    plt.close(fig)


def test_vertically_aligned_texts_only_move_x():
    fig, ax = plt.subplots()
    ys = np.linspace(0.2, 0.25, 5)
    texts = [
        ax.text(0.0, y, f"L{i}", ha="center", va="center") for i, y in enumerate(ys)
    ]
    ax.set_xlim(-1, 1)
    ax.set_ylim(0, 1)

    adjust_text(texts, only_move="x", avoid_self=False, ax=ax)

    assert _count_overlaps(texts, ax) == 0
    plt.close(fig)


def test_non_overlapping_horizontally_aligned_texts_untouched():
    fig, ax = plt.subplots()
    t1 = ax.text(0.1, 0.0, "Left", ha="center", va="center")
    t2 = ax.text(0.9, 0.0, "Right", ha="center", va="center")
    ax.set_xlim(0, 1)
    ax.set_ylim(-1, 1)

    adjust_text([t1, t2], only_move="y", avoid_self=False, ax=ax)

    assert abs(t1.get_position()[1]) < 1e-6
    assert abs(t2.get_position()[1]) < 1e-6
    plt.close(fig)
