"""Rendered text must fit the shared desktop canvas, including after resizing."""
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from matplotlib.backend_bases import MouseEvent
from PySide6.QtCore import QCoreApplication, QEvent, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from semi_beam.ui.main_window import FBDApp


def _settle(window):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        QTest.qWait(20)
        if not any(timer.isActive() for timer in window.findChildren(QTimer)):
            if not window.canvas._draw_pending:
                return
    pytest.fail("The plot did not reach idle after resizing")


@pytest.fixture
def window():
    app = QApplication.instance() or QApplication([])
    widget = FBDApp()
    widget.resize(1500, 850)
    widget.show()
    app.processEvents()
    yield widget
    for timer in widget.findChildren(QTimer):
        timer.stop()
    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def _assert_text_visible(window):
    renderer = window.canvas.get_renderer()
    bounds = window.fig.bbox
    checked = []
    for ax in window.fig.axes:
        if not ax.axison or not ax.get_visible():
            continue
        texts = [ax.title, ax.xaxis.label, ax.yaxis.label]
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            texts.extend(tick.label1 for tick in axis.get_major_ticks()
                         if lo <= tick.get_loc() <= hi)
        for text in texts:
            if not text.get_visible() or not text.get_text():
                continue
            box = text.get_window_extent(renderer)
            assert bounds.contains(box.x0, box.y0), (text.get_text(), box.bounds)
            assert bounds.contains(box.x1, box.y1), (text.get_text(), box.bounds)
            checked.append(text.get_text())
        # Space for labels must not consume the useful plotting area.
        assert ax.bbox.width > bounds.width * .70
        assert ax.bbox.height > 80 * window.canvas.device_pixel_ratio
    assert "M [kg·mm]" in checked
    assert any(text.startswith("-") for text in checked)


@pytest.mark.parametrize("tab_name", ["acoplado", "semi", "bitren", "reactions"])
def test_axis_text_fits_after_narrow_wide_and_restored_panel(window, tab_name):
    tab = getattr(window, "tab_" + tab_name)
    window.tabs.setCurrentWidget(tab)
    if tab_name == "reactions":
        tab.import_state({
            "mode_index": 0, "L": 10000., "x_a": 1000., "x_b": 9000.,
            "limit_ra": 9200., "limit_rb": 9200.,
            "loads": [{"type": "Puntual", "magnitude": "18400",
                       "position": "5000", "length": ""}],
        })
        assert tab.current_plot_state() is not None
    else:
        for field, value in ((tab.Lc, 10000), (tab.x_front_or_kp, 1000),
                             (tab.R_front_or_kp, 9200), (tab.Rt, 9200)):
            field.setValue(value)
        if tab_name == "bitren":
            tab.Rp2.setValue(1000)
            tab.x_rp2_rel.setValue(1000)
        tab.btn_solve.click()
        assert tab.get_cache() is not None
    panel = tab.section_panel
    for row, position in enumerate((0, 10000)):
        panel.tbl.item(row, panel.COL_X).setText(str(position))
        panel.tbl.item(row, panel.COL_HWEB).setText("450")
    _settle(window)
    axes = (window.ax_V, window.ax_M, window.ax_defl)
    assert all(ax.lines for ax in axes)
    original_data = [ax.lines[0].get_xydata().copy() for ax in axes]
    original_limits = [(ax.get_xlim(), ax.get_ylim()) for ax in axes]
    callbacks = {event: len(handlers) for event, handlers
                 in window.canvas.callbacks.callbacks.items()}
    widths = []
    # Native panel widths, independent of offscreen platform menu/font minima.
    # Resizing the actual Qt canvas exercises its resize and deferred draw path.
    for width in (1080, 760, 1380, 1080):
        window.canvas.setFixedWidth(width)
        _settle(window)
        widths.append(window.canvas.width())
        _assert_text_visible(window)
        for ax, data, limits in zip(axes, original_data, original_limits):
            np.testing.assert_array_equal(ax.lines[0].get_xydata(), data)
            assert (ax.get_xlim(), ax.get_ylim()) == limits
        assert {event: len(handlers) for event, handlers
                in window.canvas.callbacks.callbacks.items()} == callbacks
    assert widths[1] < widths[0] < widths[2]
    assert widths[-1] == widths[0]

    # Hover still locates the same data after axes have moved within the canvas.
    line = window.ax_M.lines[0]
    x, y = line.get_xydata()[len(line.get_xdata()) // 2]
    px, py = window.ax_M.transData.transform((x, y))
    event = MouseEvent("motion_notify_event", window.canvas, px, py)
    window.canvas.callbacks.process("motion_notify_event", event)
    _settle(window)
    annotation = window._diagram_hover._annotations[window.ax_M]
    assert annotation.get_visible()
    _assert_text_visible(window)

    draws = []
    cid = window.canvas.mpl_connect("draw_event", lambda event: draws.append(event))
    QTest.qWait(250)
    assert draws == []
    window.canvas.mpl_disconnect(cid)
