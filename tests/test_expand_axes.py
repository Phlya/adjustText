import unittest

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from adjustText import adjust_text


class ExpandAxesTests(unittest.TestCase):
    def make_axes(self, xlim, ylim):
        figure = Figure(figsize=(4, 3), dpi=100)
        FigureCanvasAgg(figure)
        ax = figure.subplots()
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        return ax

    def adjust_label(self, ax, x, y):
        text = ax.text(x, y, "label", ha="center", va="center")
        adjust_text(
            [text],
            ax=ax,
            expand_axes=True,
            ensure_inside_axes=False,
            avoid_self=False,
            force_explode=0,
            prevent_crossings=False,
            iter_lim=1,
        )

    def test_expands_only_the_edges_crossed_by_the_label(self):
        for xlim in ((0, 10), (10, 0)):
            for ylim in ((0, 10), (10, 0)):
                with self.subTest(xlim=xlim, ylim=ylim):
                    ax = self.make_axes(xlim, ylim)
                    self.adjust_label(ax, xlim[1], ylim[0])

                    left, right = ax.get_xlim()
                    bottom, top = ax.get_ylim()
                    self.assertEqual(left, xlim[0])
                    self.assertEqual(top, ylim[1])
                    if xlim[0] < xlim[1]:
                        self.assertGreater(right, xlim[1])
                    else:
                        self.assertLess(right, xlim[1])
                    if ylim[0] < ylim[1]:
                        self.assertLess(bottom, ylim[0])
                    else:
                        self.assertGreater(bottom, ylim[0])

    def test_keeps_inverted_limits_when_label_already_fits(self):
        ax = self.make_axes((10, 0), (10, 0))
        self.adjust_label(ax, 5, 5)

        self.assertEqual(ax.get_xlim(), (10, 0))
        self.assertEqual(ax.get_ylim(), (10, 0))
