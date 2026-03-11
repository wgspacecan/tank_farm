"""
Industrial P&ID SCADA mimic — Starship Tank Farm.

Visual style matches classic DCS/SCADA panels:
  - Near-black background
  - Bright magenta process piping
  - ISA-style control valve symbols (bow-tie in circle)
  - White instrument tag bubbles (LT / PT / TT)
  - GN2 inert-gas lines in pale blue dashed
"""

from PyQt5.QtWidgets import QWidget
from PyQt5.QtCore    import Qt, QRect, QPoint, QPointF, QRectF
from PyQt5.QtGui     import (
    QPainter, QPen, QBrush, QColor, QFont, QPolygon,
    QPainterPath, QFontMetrics,
)
from dataclasses import dataclass, field


# ── Colour palette ─────────────────────────────────────────────────
C_BG          = QColor("#06060f")    # near-black
C_PIPE        = QColor("#cc44ff")    # bright magenta — process piping
C_PIPE_INERT  = QColor("#7788ee")    # blue — GN2 / inert gas
C_TANK_WALL   = QColor("#d0d8ff")    # near-white tank outline
C_LOX_LIQ     = QColor("#3ec9f7")    # cyan-blue
C_LCH4_LIQ    = QColor("#ffb74d")    # amber
C_LN2_LIQ     = QColor("#80cbc4")    # teal

C_VALVE_RING  = QColor("#ffffff")    # valve circle outline (always white)
C_VALVE_OPEN  = QColor("#ffffff")    # bow-tie fill when open
C_VALVE_SHUT  = QColor("#555566")    # bow-tie fill when closed
C_VALVE_LABEL = QColor("#cc44ff")    # tag below valve

C_INSTR_RING  = QColor("#ccddff")    # instrument bubble outline
C_INSTR_TEXT  = QColor("#ffffff")    # text inside bubble
C_INSTR_VALUE = QColor("#e0e0ff")    # value outside bubble

C_TEXT        = QColor("#ffffff")
C_LABEL       = QColor("#cc44ff")    # secondary labels in pipe colour
C_DIM         = QColor("#888899")
C_ALARM       = QColor("#ff4444")
C_WARN        = QColor("#ffbb00")


# ── MimicState ─────────────────────────────────────────────────────

@dataclass
class MimicState:
    lox_fill_pct:       float = 0.0
    lox_press_bar:      float = 0.0
    lox_temp_K:         float = 0.0
    lox_mass_kg:        float = 0.0

    lch4_fill_pct:      float = 0.0
    lch4_press_bar:     float = 0.0
    lch4_temp_K:        float = 0.0
    lch4_mass_kg:       float = 0.0

    veh_lox_fill_pct:   float = 0.0
    veh_lch4_fill_pct:  float = 0.0
    veh_lox_press_bar:  float = 0.0
    veh_lch4_press_bar: float = 0.0
    veh_lox_temp_K:     float = 0.0
    veh_lch4_temp_K:    float = 0.0
    veh_lox_mass_kg:    float = 0.0
    veh_lch4_mass_kg:   float = 0.0

    valves:     dict  = field(default_factory=dict)
    seq_state:  str   = "IDLE"
    sim_time_s: float = 0.0
    alarms:     list  = field(default_factory=list)


# ── MimicWidget ────────────────────────────────────────────────────

class MimicWidget(QWidget):
    """Animated P&ID tank farm schematic — industrial SCADA style."""

    # Design canvas (all coordinates are in these virtual units, then scaled)
    _W = 700
    _H = 520

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(700, 520)
        self._state = MimicState()
        self.setStyleSheet(f"background-color: {C_BG.name()};")

    def update_state(self, state: MimicState) -> None:
        self._state = state
        self.update()

    # ── Paint ──────────────────────────────────────────────────────

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), C_BG)

        sx = self.width()  / self._W
        sy = self.height() / self._H
        s  = self._state

        self._draw_title(p, s, sx, sy)
        self._draw_pipes(p, sx, sy)
        self._draw_gn2_lines(p, sx, sy)
        self._draw_storage_tanks(p, s, sx, sy)
        self._draw_vehicle_tanks(p, s, sx, sy)
        self._draw_valves(p, s, sx, sy)
        self._draw_instruments(p, s, sx, sy)
        self._draw_status_strip(p, s, sx, sy)
        p.end()

    # ── Title ──────────────────────────────────────────────────────

    def _draw_title(self, p, s, sx, sy):
        p.setFont(QFont("Monospace", max(9, int(10 * min(sx, sy))), QFont.Bold))
        p.setPen(QPen(C_LABEL))
        p.drawText(
            QRect(0, int(4*sy), int(self._W*sx), int(22*sy)),
            Qt.AlignCenter,
            f"STARSHIP TANK FARM   ·   {s.seq_state}   ·   T+{s.sim_time_s:08.2f} s",
        )

    # ── Pipes ──────────────────────────────────────────────────────

    def _draw_pipes(self, p, sx, sy):
        """Process piping — bright magenta, 4 px."""
        pw = max(3, int(4 * min(sx, sy)))
        pen = QPen(C_PIPE, pw, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)

        def line(x1, y1, x2, y2):
            p.drawLine(int(x1*sx), int(y1*sy), int(x2*sx), int(y2*sy))

        # LOX storage → fill valve → manifold
        line(115, 230, 115, 295)   # vertical drop from storage
        line(115, 295, 245, 295)   # horizontal to manifold left

        # LCH4 storage → fill valve → manifold
        line(585, 230, 585, 295)
        line(585, 295, 455, 295)

        # Manifold
        line(245, 295, 455, 295)

        # Down from manifold to vehicle tanks
        line(245, 295, 245, 330)
        line(455, 295, 455, 330)

        # Vent lines from vehicle tank tops
        line(220, 342, 170, 342)   # LOX vent — horizontal to left
        line(170, 342, 170, 295)   # LOX vent — up
        line(480, 342, 530, 342)   # LCH4 vent — horizontal to right
        line(530, 342, 530, 295)   # LCH4 vent — up

        # T-junction dots at manifold branches
        dot_r = max(3, int(4 * min(sx, sy)))
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(C_PIPE))
        for px_, py_ in [(245, 295), (455, 295)]:
            p.drawEllipse(QPoint(int(px_*sx), int(py_*sy)), dot_r, dot_r)

    def _draw_gn2_lines(self, p, sx, sy):
        """GN2 inert-gas lines — pale-blue dashed."""
        pw  = max(2, int(2 * min(sx, sy)))
        pen = QPen(C_PIPE_INERT, pw, Qt.DashLine, Qt.RoundCap)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)

        def line(x1, y1, x2, y2):
            p.drawLine(int(x1*sx), int(y1*sy), int(x2*sx), int(y2*sy))

        # GN2 supply header below vehicle tanks
        line(215, 490, 485, 490)

        # Legs up to each press valve
        line(245, 490, 245, 455)
        line(455, 490, 455, 455)

        # From press valve into tank bottom
        line(245, 440, 245, 460)
        line(455, 440, 455, 460)

        # LN2 chill line — enters from left, tees into LOX fill line
        line(30,  270, 115, 270)   # horizontal from left edge to fill line

        # GN2 label
        p.setFont(QFont("Monospace", max(6, int(7 * min(sx, sy)))))
        p.setPen(QPen(C_PIPE_INERT))
        p.drawText(int(330*sx), int(484*sy), "GN2 PRESS")
        p.drawText(int(12*sx),  int(267*sy), "LN2")

    # ── Storage tanks ──────────────────────────────────────────────

    def _draw_storage_tanks(self, p, s, sx, sy):
        self._draw_tank(p, sx, sy,
            rect=(40, 55, 150, 170),
            fill_pct=s.lox_fill_pct,
            liq_col=C_LOX_LIQ,
            title="LOX STORAGE",
        )
        self._draw_tank(p, sx, sy,
            rect=(510, 55, 150, 170),
            fill_pct=s.lch4_fill_pct,
            liq_col=C_LCH4_LIQ,
            title="LCH4 STORAGE",
        )

    def _draw_vehicle_tanks(self, p, s, sx, sy):
        self._draw_tank(p, sx, sy,
            rect=(185, 330, 120, 150),
            fill_pct=s.veh_lox_fill_pct,
            liq_col=C_LOX_LIQ,
            title="SHIP LOX",
        )
        self._draw_tank(p, sx, sy,
            rect=(395, 330, 120, 150),
            fill_pct=s.veh_lch4_fill_pct,
            liq_col=C_LCH4_LIQ,
            title="SHIP LCH4",
        )

    def _draw_tank(self, p, sx, sy, rect, fill_pct, liq_col, title):
        x, y, w, h = rect
        rx = int(x*sx); ry = int(y*sy); rw = int(w*sx); rh = int(h*sy)

        # Liquid fill from bottom
        fh = int(rh * max(0.0, min(1.0, fill_pct / 100.0)))
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(liq_col))
        p.drawRect(QRect(rx + 2, ry + rh - fh, rw - 4, fh))

        # Tank outline
        p.setPen(QPen(C_TANK_WALL, max(2, int(2*min(sx,sy)))))
        p.setBrush(Qt.NoBrush)
        p.drawRect(QRect(rx, ry, rw, rh))

        # Title above
        p.setFont(QFont("Monospace", max(7, int(8 * min(sx, sy))), QFont.Bold))
        p.setPen(QPen(C_LABEL))
        p.drawText(QRect(rx - 10, ry - 20, rw + 20, 18), Qt.AlignCenter, title)

        # Fill % centred in tank
        p.setFont(QFont("Monospace", max(8, int(9 * min(sx, sy))), QFont.Bold))
        p.setPen(QPen(C_BG if fill_pct > 50 else C_TEXT))
        p.drawText(QRect(rx, ry, rw, rh), Qt.AlignCenter, f"{fill_pct:.1f}%")

    # ── Valves ─────────────────────────────────────────────────────

    def _draw_valves(self, p, s, sx, sy):
        def v(tag, x, y, label):
            self._draw_cv(p, sx, sy, x, y,
                          is_open=s.valves.get(tag, False),
                          label=label)

        v("FV_LOX_FILL",   115, 258, "FV-LOX\nFILL")
        v("FV_LCH4_FILL",  585, 258, "FV-LCH4\nFILL")
        v("FV_LOX_VENT",   170, 318, "FV-LOX\nVENT")
        v("FV_LCH4_VENT",  530, 318, "FV-LCH4\nVENT")
        v("FV_LOX_PRESS",  245, 448, "FV-LOX\nPRESS")
        v("FV_LCH4_PRESS", 455, 448, "FV-LCH4\nPRESS")
        v("FV_LN2_CHILL",   68, 270, "FV-LN2\nCHILL")

    def _draw_cv(self, p, sx, sy, cx_, cy_, is_open, label):
        """
        ISA control-valve symbol:
          circle outline (white) with bow-tie inside.
          Bow-tie is white when open, dark when closed.
        """
        cx = int(cx_ * sx)
        cy = int(cy_ * sy)
        r  = max(10, int(13 * min(sx, sy)))

        # Circle
        p.setPen(QPen(C_VALVE_RING, max(1, int(2*min(sx,sy)))))
        p.setBrush(QBrush(C_BG))
        p.drawEllipse(QPoint(cx, cy), r, r)

        # Bow-tie (two filled triangles, tips meeting at centre)
        bow_col = C_VALVE_OPEN if is_open else C_VALVE_SHUT
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(bow_col))
        margin = max(2, int(3*min(sx,sy)))

        top_tri = QPolygon([
            QPoint(cx - r + margin, cy - r + margin),
            QPoint(cx + r - margin, cy - r + margin),
            QPoint(cx, cy),
        ])
        bot_tri = QPolygon([
            QPoint(cx - r + margin, cy + r - margin),
            QPoint(cx + r - margin, cy + r - margin),
            QPoint(cx, cy),
        ])
        p.drawPolygon(top_tri)
        p.drawPolygon(bot_tri)

        # Re-draw circle outline over the bow-tie
        p.setPen(QPen(C_VALVE_RING, max(1, int(2*min(sx,sy)))))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(QPoint(cx, cy), r, r)

        # Small status dot on top of circle (green = open, grey = shut)
        dot_col = QColor("#44ff88") if is_open else QColor("#ff4444")
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(dot_col))
        dr = max(3, int(4*min(sx,sy)))
        p.drawEllipse(QPoint(cx, cy - r - dr), dr, dr)

        # Tag label below valve
        p.setPen(QPen(C_VALVE_LABEL))
        p.setFont(QFont("Monospace", max(5, int(6 * min(sx, sy)))))
        lbl_h = 26
        lbl_rect = QRect(cx - 38, cy + r + 3, 76, lbl_h)
        p.drawText(lbl_rect, Qt.AlignHCenter | Qt.AlignTop, label)

    # ── Instrument bubbles ─────────────────────────────────────────

    def _draw_instruments(self, p, s, sx, sy):
        """Draw LT/PT/TT instrument bubbles at key measurement points."""

        def instr(itype, x, y, value, unit, tag=""):
            self._draw_bubble(p, sx, sy, x, y, itype, value, unit, tag)

        # Storage tank instruments
        instr("LT", 225, 95,  s.lox_fill_pct,       "%",   "LT-101")
        instr("PT", 225, 130, s.lox_press_bar,       "bar", "PT-101")
        instr("TT", 225, 165, s.lox_temp_K,          "K",   "TT-101")

        instr("LT", 475, 95,  s.lch4_fill_pct,       "%",   "LT-201")
        instr("PT", 475, 130, s.lch4_press_bar,       "bar", "PT-201")
        instr("TT", 475, 165, s.lch4_temp_K,          "K",   "TT-201")

        # Vehicle tank instruments
        instr("LT", 148, 380, s.veh_lox_fill_pct,    "%",   "LT-102")
        instr("PT", 148, 415, s.veh_lox_press_bar,    "bar", "PT-102")
        instr("TT", 148, 450, s.veh_lox_temp_K,       "K",   "TT-102")

        instr("LT", 552, 380, s.veh_lch4_fill_pct,   "%",   "LT-202")
        instr("PT", 552, 415, s.veh_lch4_press_bar,   "bar", "PT-202")
        instr("TT", 552, 450, s.veh_lch4_temp_K,      "K",   "TT-202")

    def _draw_bubble(self, p, sx, sy, cx_, cy_, itype, value, unit, tag):
        """Small instrument circle: type inside, value + tag outside."""
        cx = int(cx_ * sx)
        cy = int(cy_ * sy)
        r  = max(9, int(11 * min(sx, sy)))

        # Circle
        p.setPen(QPen(C_INSTR_RING, max(1, int(1.5*min(sx,sy)))))
        p.setBrush(QBrush(C_BG))
        p.drawEllipse(QPoint(cx, cy), r, r)

        # Instrument type inside
        p.setFont(QFont("Monospace", max(5, int(6 * min(sx, sy))), QFont.Bold))
        p.setPen(QPen(C_INSTR_TEXT))
        p.drawText(QRect(cx-r, cy-r, 2*r, 2*r), Qt.AlignCenter, itype)

        # Value + unit to the right
        fmt = f"{value:.1f} {unit}"
        p.setFont(QFont("Monospace", max(5, int(6 * min(sx, sy)))))
        p.setPen(QPen(C_INSTR_VALUE))
        p.drawText(cx + r + 3, cy + max(4, int(4*min(sx,sy))), fmt)

        # Tag number above bubble
        p.setFont(QFont("Monospace", max(4, int(5 * min(sx, sy)))))
        p.setPen(QPen(C_DIM))
        p.drawText(cx - r, cy - r - max(2, int(3*min(sx,sy))), tag)

    # ── Status strip ───────────────────────────────────────────────

    def _draw_status_strip(self, p, s, sx, sy):
        """
        Bottom strip: key process values as coloured tiles, similar to
        the reference DCS panel.
        """
        tiles = [
            ("LOX FILL",  f"{s.veh_lox_fill_pct:.1f}%",   C_LOX_LIQ),
            ("LCH4 FILL", f"{s.veh_lch4_fill_pct:.1f}%",  C_LCH4_LIQ),
            ("LOX P",     f"{s.veh_lox_press_bar:.2f}b",   C_LOX_LIQ),
            ("LCH4 P",    f"{s.veh_lch4_press_bar:.2f}b",  C_LCH4_LIQ),
            ("LOX T",     f"{s.veh_lox_temp_K:.0f}K",      C_LOX_LIQ),
            ("LCH4 T",    f"{s.veh_lch4_temp_K:.0f}K",     C_LCH4_LIQ),
            ("SEQ",       s.seq_state[:8],                  C_LABEL),
        ]

        strip_y  = int(500 * sy)
        tile_h   = int(18  * sy)
        tile_gap = int(4   * sx)
        tile_w   = (int(self._W * sx) - tile_gap * (len(tiles) + 1)) // len(tiles)

        for i, (label, value, col) in enumerate(tiles):
            tx = tile_gap + i * (tile_w + tile_gap)

            # Tile background (slightly tinted)
            bg = QColor(col)
            bg.setAlpha(50)
            p.setPen(QPen(col, 1))
            p.setBrush(QBrush(bg))
            p.drawRect(tx, strip_y, tile_w, tile_h)

            # Label
            p.setFont(QFont("Monospace", max(5, int(6 * min(sx, sy)))))
            p.setPen(QPen(C_DIM))
            p.drawText(QRect(tx, strip_y, tile_w, tile_h // 2),
                       Qt.AlignCenter, label)

            # Value
            p.setFont(QFont("Monospace", max(6, int(7 * min(sx, sy))), QFont.Bold))
            p.setPen(QPen(col))
            p.drawText(QRect(tx, strip_y + tile_h // 2, tile_w, tile_h // 2),
                       Qt.AlignCenter, value)
