"""
Scrolling time-trend plots — one PlotWidget per channel group.
Uses pyqtgraph for fast real-time rendering.

Groups displayed:
    - Pressure  (all four tanks)  bar
    - Fill level (all four tanks) %
    - Temperature (all four tanks) K

Each plot shows:
    LOX Storage  — solid blue
    LCH4 Storage — solid amber
    VEH LOX      — dashed blue
    VEH LCH4     — dashed amber
"""

from collections import deque

import numpy as np
import pyqtgraph as pg
from PyQt5.QtGui  import QColor
from PyQt5.QtCore import Qt


# Colour palette
_C_LOX  = "#4fc3f7"   # light blue
_C_LCH4 = "#ffb74d"   # amber

_WINDOW_S = 60.0    # seconds of history shown


class TrendsWidget(pg.GraphicsLayoutWidget):
    """
    Three vertically-stacked pyqtgraph plots sharing a time axis.

    Call  update(log: dict, t: float)  every sim tick.
    """

    def __init__(self, dt: float = 0.1, parent=None):
        super().__init__(parent=parent, show=False)
        self.setBackground("#1a1a2e")
        self.dt = dt
        maxlen = int(_WINDOW_S / dt) + 10

        # ---------------------------------------------------------------- #
        #  Ring buffers  {key: deque}                                       #
        # ---------------------------------------------------------------- #
        keys = [
            "t",
            "lox_store.press",  "lch4_store.press",
            "veh_lox.press",    "veh_lch4.press",
            "lox_store.fill",   "lch4_store.fill",
            "veh_lox.fill",     "veh_lch4.fill",
            "lox_store.temp",   "lch4_store.temp",
            "veh_lox.temp",     "veh_lch4.temp",
        ]
        self._buf = {k: deque(maxlen=maxlen) for k in keys}

        # ---------------------------------------------------------------- #
        #  Build plots                                                       #
        # ---------------------------------------------------------------- #
        pg.setConfigOptions(antialias=True)

        self._p_press = self._make_plot("Pressure (bar)",   row=0)
        self._p_fill  = self._make_plot("Fill Level (%)",   row=1)
        self._p_temp  = self._make_plot("Temperature (K)",  row=2)

        # Pen styles: solid = storage, dashed = vehicle
        _solid  = Qt.SolidLine
        _dashed = Qt.DashLine

        # Curves — four per plot, clearly named
        self._c = {
            "lox_store.press":  self._p_press.plot(pen=pg.mkPen(_C_LOX,  width=2, style=_solid),  name="LOX Storage"),
            "lch4_store.press": self._p_press.plot(pen=pg.mkPen(_C_LCH4, width=2, style=_solid),  name="LCH4 Storage"),
            "veh_lox.press":    self._p_press.plot(pen=pg.mkPen(_C_LOX,  width=2, style=_dashed), name="VEH LOX"),
            "veh_lch4.press":   self._p_press.plot(pen=pg.mkPen(_C_LCH4, width=2, style=_dashed), name="VEH LCH4"),

            "lox_store.fill":   self._p_fill.plot(pen=pg.mkPen(_C_LOX,  width=2, style=_solid),  name="LOX Storage"),
            "lch4_store.fill":  self._p_fill.plot(pen=pg.mkPen(_C_LCH4, width=2, style=_solid),  name="LCH4 Storage"),
            "veh_lox.fill":     self._p_fill.plot(pen=pg.mkPen(_C_LOX,  width=2, style=_dashed), name="VEH LOX"),
            "veh_lch4.fill":    self._p_fill.plot(pen=pg.mkPen(_C_LCH4, width=2, style=_dashed), name="VEH LCH4"),

            "lox_store.temp":   self._p_temp.plot(pen=pg.mkPen(_C_LOX,  width=2, style=_solid),  name="LOX Storage"),
            "lch4_store.temp":  self._p_temp.plot(pen=pg.mkPen(_C_LCH4, width=2, style=_solid),  name="LCH4 Storage"),
            "veh_lox.temp":     self._p_temp.plot(pen=pg.mkPen(_C_LOX,  width=2, style=_dashed), name="VEH LOX"),
            "veh_lch4.temp":    self._p_temp.plot(pen=pg.mkPen(_C_LCH4, width=2, style=_dashed), name="VEH LCH4"),
        }

        # Reference lines on fill plot (cold-density targets; ~95%/97% at flight pressure)
        self._add_ref_line(self._p_fill, 89.5, "#4caf50", "LOX target (cold)")
        self._add_ref_line(self._p_fill, 88.5, "#66bb6a", "LCH4 target (cold)")
        self._add_ref_line(self._p_fill, 91.5, "#ff5722", "IL hi (cold)")

        # Reference lines on pressure plot (flight setpoints)
        self._add_ref_line(self._p_press, 3.5, "#4fc3f7", "LOX flight 3.5 bar")
        self._add_ref_line(self._p_press, 3.0, "#ffb74d", "LCH4 flight 3.0 bar")

    # ------------------------------------------------------------------ #

    def _make_plot(self, title: str, row: int) -> pg.PlotItem:
        p = self.addPlot(row=row, col=0)
        p.setLabel("left",   title)
        p.setLabel("bottom", "Time (s)")
        legend = p.addLegend(offset=(5, 5))
        legend.setLabelTextColor("w")
        p.showGrid(x=True, y=True, alpha=0.3)
        p.getAxis("left").setTextPen("w")
        p.getAxis("bottom").setTextPen("w")
        p.setTitle(title, color="w", size="9pt")
        return p

    def _add_ref_line(self, plot: pg.PlotItem, y: float, colour: str, label: str):
        line = pg.InfiniteLine(
            pos=y, angle=0,
            pen=pg.mkPen(colour, width=1, style=Qt.DashLine),
            label=label, labelOpts={"color": colour, "position": 0.05},
        )
        plot.addItem(line)

    # ------------------------------------------------------------------ #
    #  Public update                                                        #
    # ------------------------------------------------------------------ #

    def update(self, log: dict, t: float) -> None:
        """Called each sim tick with the engine log row."""
        b = self._buf

        b["t"].append(t)
        b["lox_store.press"] .append(log.get("LOX_STORAGE.pressure_Pa",  0) / 1e5)
        b["lch4_store.press"].append(log.get("LCH4_STORAGE.pressure_Pa", 0) / 1e5)
        b["veh_lox.press"]   .append(log.get("VEH_LOX.pressure_Pa",      0) / 1e5)
        b["veh_lch4.press"]  .append(log.get("VEH_LCH4.pressure_Pa",     0) / 1e5)

        b["lox_store.fill"]  .append(log.get("LOX_STORAGE.fill_pct",  0))
        b["lch4_store.fill"] .append(log.get("LCH4_STORAGE.fill_pct", 0))
        b["veh_lox.fill"]    .append(log.get("VEH_LOX.fill_pct",      0))
        b["veh_lch4.fill"]   .append(log.get("VEH_LCH4.fill_pct",     0))

        b["lox_store.temp"]  .append(log.get("LOX_STORAGE.temp_K",  0))
        b["lch4_store.temp"] .append(log.get("LCH4_STORAGE.temp_K", 0))
        b["veh_lox.temp"]    .append(log.get("VEH_LOX.temp_K",      0))
        b["veh_lch4.temp"]   .append(log.get("VEH_LCH4.temp_K",     0))

        t_arr = np.array(b["t"])
        t_min = t - _WINDOW_S

        for key, curve in self._c.items():
            curve.setData(t_arr, np.array(b[key]))

        for p in (self._p_press, self._p_fill, self._p_temp):
            p.setXRange(max(0.0, t_min), t + 1.0, padding=0)