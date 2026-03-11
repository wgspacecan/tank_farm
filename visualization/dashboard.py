"""
Main dashboard window.

Wires together:
    - SimEngine       (physics loop)
    - Sequencer       (state machine)
    - InterlockManager (safety)
    - MimicWidget     (schematic)
    - TrendsWidget    (plots)

The QTimer drives the simulation at configurable real-time speed.
"""

import logging
from datetime import datetime
from pathlib  import Path

from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QSplitter, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QStatusBar, QListWidget, QListWidgetItem,
    QFrame, QSizePolicy, QMenu, QAction,
)
from PyQt5.QtCore    import QTimer, Qt, QSize
from PyQt5.QtGui     import QColor, QFont

from visualization.mimic  import MimicWidget, MimicState
from visualization.trends import TrendsWidget

from control.sequencer   import ValveCmd, PIDCmd, LogMsg, PressSetpoint
from control.interlocks  import ILLevel


# ------------------------------------------------------------------ #
#  Alarm list item (coloured by level)                                 #
# ------------------------------------------------------------------ #

def _alarm_item(text: str, level: ILLevel, tag: str = "") -> QListWidgetItem:
    item = QListWidgetItem(text)
    colours = {
        ILLevel.ADVISORY: QColor("#4fc3f7"),
        ILLevel.WARNING:  QColor("#ffeb3b"),
        ILLevel.CRITICAL: QColor("#f44336"),
    }
    item.setForeground(colours.get(level, QColor("white")))
    # Store tag, raw text, and level for later refresh
    item.setData(Qt.UserRole,     tag)
    item.setData(Qt.UserRole + 1, text)
    item.setData(Qt.UserRole + 2, level)
    return item


# ------------------------------------------------------------------ #
#  Main window                                                         #
# ------------------------------------------------------------------ #

class Dashboard(QMainWindow):
    """
    Top-level GUI.  Construct, then call  .run()  to start the event loop.

    Args:
        engine        : SimEngine instance (tanks + connections registered)
        sequencer     : Sequencer instance (started externally if desired)
        il_manager    : InterlockManager instance
        valve_map     : dict[str, Valve]  — name → valve object
        pid_map       : dict[str, PID]    — name → PID controller
        speed         : simulation speed multiplier (1.0 = real time)
    """

    def __init__(
        self,
        engine,
        sequencer,
        il_manager,
        valve_map:  dict,
        pid_map:    dict,
        speed:      float = 10.0,   # 10× real-time default
        parent=None,
    ):
        super().__init__(parent)
        self.engine      = engine
        self.sequencer   = sequencer
        self.il_manager  = il_manager
        self.valve_map   = valve_map
        self.pid_map     = pid_map
        self.speed       = speed
        self._alarm_log  = []

        self.setWindowTitle("Starship Tank Farm — Ground Control")
        self.setMinimumSize(1280, 800)
        self._init_run_log()
        self._build_ui()
        self._build_timer()

    # ---------------------------------------------------------------- #
    #  Run log (persisted to logs/YYYYMMDD_HHMMSS_run.log)             #
    # ---------------------------------------------------------------- #

    def _init_run_log(self):
        logs_dir = Path("logs")
        logs_dir.mkdir(exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._log_path = logs_dir / f"{ts}_run.log"
        self._run_log = logging.getLogger(f"tank_farm.run.{ts}")
        self._run_log.setLevel(logging.DEBUG)
        self._run_log.propagate = False
        fh = logging.FileHandler(self._log_path)
        fh.setFormatter(logging.Formatter("%(asctime)s.%(msecs)03d  %(levelname)-8s  %(message)s",
                                          datefmt="%H:%M:%S"))
        self._run_log.addHandler(fh)
        self._run_log.info("=== RUN START  log=%s ===", self._log_path)

    def _log_event(self, level: "ILLevel", text: str):
        lvl = {
            ILLevel.ADVISORY: logging.INFO,
            ILLevel.WARNING:  logging.WARNING,
            ILLevel.CRITICAL: logging.ERROR,
        }.get(level, logging.WARNING)
        self._run_log.log(lvl, "[T+%07.2fs] %s", self.engine.t, text)

    # ---------------------------------------------------------------- #
    #  UI construction                                                   #
    # ---------------------------------------------------------------- #

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(4)

        # ── Top: mimic | trends ──────────────────────────────────────
        splitter = QSplitter(Qt.Horizontal)

        self.mimic  = MimicWidget()
        self.trends = TrendsWidget(dt=self.engine.dt)

        splitter.addWidget(self.mimic)
        splitter.addWidget(self.trends)
        splitter.setSizes([640, 640])
        root.addWidget(splitter, stretch=5)

        # ── Bottom: sequencer status + alarm list + buttons ──────────
        bottom = QHBoxLayout()
        root.addLayout(bottom, stretch=2)

        # Sequencer status panel
        status_panel = QFrame()
        status_panel.setFrameShape(QFrame.StyledPanel)
        status_panel.setStyleSheet("background:#111827; color:#e9ecef;")
        sp_layout = QVBoxLayout(status_panel)
        sp_layout.setContentsMargins(8, 4, 8, 4)

        self._lbl_state = QLabel("STATE: IDLE")
        self._lbl_state.setFont(QFont("Monospace", 14, QFont.Bold))
        self._lbl_state.setStyleSheet("color: #4fc3f7;")

        self._lbl_time = QLabel("T+000.0s")
        self._lbl_time.setFont(QFont("Monospace", 12))

        self._lbl_hold = QLabel("")
        self._lbl_hold.setFont(QFont("Monospace", 11))
        self._lbl_hold.setStyleSheet("color: #ffeb3b;")

        sp_layout.addWidget(self._lbl_state)
        sp_layout.addWidget(self._lbl_time)
        sp_layout.addWidget(self._lbl_hold)
        bottom.addWidget(status_panel, stretch=2)

        # Alarm panel
        alarm_panel = QFrame()
        alarm_panel.setFrameShape(QFrame.StyledPanel)
        alarm_panel.setStyleSheet("background:#0d1117;")
        alarm_layout = QVBoxLayout(alarm_panel)
        alarm_layout.setContentsMargins(4, 2, 4, 2)
        alarm_layout.setSpacing(2)

        alarm_header = QHBoxLayout()
        alarm_title = QLabel("ALARMS")
        alarm_title.setFont(QFont("Monospace", 9, QFont.Bold))
        alarm_title.setStyleSheet("color:#adb5bd;")
        alarm_header.addWidget(alarm_title)
        alarm_header.addStretch()

        btn_clear_sel = QPushButton("CLR SEL")
        btn_clear_sel.setFixedHeight(20)
        btn_clear_sel.setStyleSheet(
            "background:#37474f; color:#e9ecef; font-size:9px; padding:2px 6px; border-radius:3px;"
        )
        btn_clear_sel.clicked.connect(self._clear_selected_alarm)
        alarm_header.addWidget(btn_clear_sel)

        btn_clear_all = QPushButton("CLR ALL")
        btn_clear_all.setFixedHeight(20)
        btn_clear_all.setStyleSheet(
            "background:#37474f; color:#e9ecef; font-size:9px; padding:2px 6px; border-radius:3px;"
        )
        btn_clear_all.clicked.connect(self._clear_all_alarms)
        alarm_header.addWidget(btn_clear_all)
        alarm_layout.addLayout(alarm_header)

        self._alarm_list = QListWidget()
        self._alarm_list.setStyleSheet(
            "background:#0d1117; color:#e9ecef; font-family:Monospace; font-size:10px; "
            "border:none;"
        )
        self._alarm_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self._alarm_list.customContextMenuRequested.connect(self._alarm_context_menu)
        alarm_layout.addWidget(self._alarm_list)
        bottom.addWidget(alarm_panel, stretch=3)

        # Control buttons
        btn_panel = QFrame()
        btn_panel.setStyleSheet("background:#111827;")
        btn_layout = QVBoxLayout(btn_panel)
        btn_layout.setSpacing(6)

        def btn(label, colour, callback):
            b = QPushButton(label)
            b.setStyleSheet(
                f"background:{colour}; color:white; font-weight:bold;"
                f"padding:8px; font-size:12px; border-radius:4px;"
            )
            b.clicked.connect(callback)
            btn_layout.addWidget(b)
            return b

        btn("▶  START TANKING", "#2196f3", self._cmd_start_tanking)
        btn("⏸  HOLD",          "#ff9800", self._cmd_hold)
        btn("▶  RESUME",        "#4caf50", self._cmd_resume)
        btn("⏹  ABORT",         "#f44336", self._cmd_abort)

        self._btn_speed = btn(f"⚡ {self.speed:.0f}×", "#37474f", self._toggle_speed)

        bottom.addWidget(btn_panel, stretch=1)

        # Status bar
        self.setStatusBar(QStatusBar())
        self.statusBar().setStyleSheet("color:#adb5bd; background:#0d1117;")
        self.statusBar().showMessage("Simulation ready.  Press START TANKING.")

        # Apply dark theme globally
        self.setStyleSheet("QMainWindow { background: #0d1117; }")

    def _build_timer(self):
        self._timer = QTimer(self)
        self._timer.setInterval(int(self.engine.dt * 1000 / self.speed))
        self._timer.timeout.connect(self._sim_tick)
        self._timer.start()

    # ---------------------------------------------------------------- #
    #  Simulation tick                                                   #
    # ---------------------------------------------------------------- #

    def _sim_tick(self):
        log = self.engine.step()

        # Feed-line temperature model:
        #   Decreases exponentially toward LN2 boiling point while chill valve open,
        #   rises back toward ambient when closed.
        ln2_valve = self.valve_map.get("FV_LN2_CHILL")
        if ln2_valve and ln2_valve.state.name == "OPEN":
            tau = 30.0      # time constant [s]
            Dashboard._line_temp_K += (77.36 - Dashboard._line_temp_K) / tau * self.engine.dt
        else:
            tau = 120.0     # slow warm-back
            Dashboard._line_temp_K += (300.0 - Dashboard._line_temp_K) / tau * self.engine.dt

        # Build context dict for sequencer + interlocks
        ctx = self._build_ctx(log)

        # 1. Interlocks — highest priority
        report = self.il_manager.evaluate(ctx, self.engine.t)
        self._apply_commands(report.commands)
        if report.abort_required:
            cmds = self.sequencer.abort(self.engine.t)
            self._apply_commands(cmds)
        for il in report.new_trips:
            self._add_alarm(f"[{self.engine.t:.1f}s] {il.tag}: {il.description}", il.level, il.tag)

        # 2. Sequencer — nominal path
        _prev_state = self.sequencer.state
        seq_cmds = self.sequencer.step(self.engine.t, ctx)
        self._apply_commands(seq_cmds)
        for cmd in seq_cmds:
            if isinstance(cmd, LogMsg):
                self.statusBar().showMessage(cmd.text)
        # Log every sequencer state transition
        if self.sequencer.state != _prev_state:
            self._run_log.info("SEQ  %s → %s", _prev_state.name, self.sequencer.state.name)

        # Raise an alarm if sequencer self-transitioned to ABORT
        # (interlock-driven aborts are already covered by report.new_trips above)
        if (self.sequencer.state.name == "ABORT"
                and _prev_state.name != "ABORT"
                and not report.abort_required):
            self._add_alarm(
                f"[{self.engine.t:.1f}s] SEQ ABORT from {_prev_state.name}",
                ILLevel.WARNING,
            )

        # 3. PID updates → needle valve positions
        self._update_pids(log, ctx)

        # 4. Refresh widgets
        self._update_mimic(log)
        self.trends.update(log, self.engine.t)
        self._update_status()
        self._refresh_alarm_list()

    # ---------------------------------------------------------------- #
    #  Context builder                                                   #
    # ---------------------------------------------------------------- #

    def _build_ctx(self, log: dict) -> dict:
        return {
            # Storage tank pressures — used by overpressure interlocks
            "LOX.pressure_Pa":      log.get("LOX_STORAGE.pressure_Pa",  0),
            "LCH4.pressure_Pa":     log.get("LCH4_STORAGE.pressure_Pa", 0),
            "LOX.temp_K":           log.get("LOX_STORAGE.temp_K",        0),
            "LCH4.temp_K":          log.get("LCH4_STORAGE.temp_K",       0),
            # Vehicle tank pressures — used by PRESS state transitions
            "VEH_LOX.pressure_Pa":  log.get("VEH_LOX.pressure_Pa",       0),
            "VEH_LCH4.pressure_Pa": log.get("VEH_LCH4.pressure_Pa",      0),
            # Vehicle fill levels — monitored by sequencer for tanking complete
            "LOX.fill_pct":         log.get("VEH_LOX.fill_pct",           0),
            "LCH4.fill_pct":        log.get("VEH_LCH4.fill_pct",          0),
            # Feed-line temperature — updated by LN2 chill model in _sim_tick
            "LINE_TEMP_K":          Dashboard._line_temp_K,
            "GCH4_PPM":             0.0,
            "QD_MATED":             True,
            "ignition_confirmed":   False,
            "cmd_start_tanking":    self._cmd_tanking_flag,
            "_state_name":          self.sequencer.state.name,
        }

    # ---------------------------------------------------------------- #
    #  Command dispatcher                                                #
    # ---------------------------------------------------------------- #

    def _apply_commands(self, cmds):
        for cmd in cmds:
            if isinstance(cmd, ValveCmd):
                v = self.valve_map.get(cmd.valve_name)
                if v:
                    if cmd.action == "open":
                        v.open()
                    elif cmd.action == "close":
                        v.close()
                    else:
                        v.set_position(cmd.position)

            elif isinstance(cmd, PIDCmd):
                pid = self.pid_map.get(cmd.controller)
                if pid:
                    pid._setpoint = cmd.setpoint   # store SP for _update_pids
                    if cmd.enable:
                        pid.enable(pv=0.0, manual_output=0.5)
                    else:
                        pid.disable()

            elif isinstance(cmd, PressSetpoint):
                # Store for use in PID update
                self._press_setpoints[cmd.system] = cmd.target_Pa

    def _update_pids(self, log: dict, ctx: dict):
        """Drive fill-level PIDs → update needle valve Cv positions."""
        for name, pid in self.pid_map.items():
            if not pid.enabled:
                continue
            if "LOX_LEVEL" in name:
                pv = log.get("VEH_LOX.fill_pct", 0)
                sp = getattr(pid, "_setpoint", 95.0)
                pos = pid.update(sp, pv, self.engine.dt)
                v = self.valve_map.get("FV_LOX_FILL")
                if v:
                    v.set_position(pos)
            elif "LCH4_LEVEL" in name:
                pv = log.get("VEH_LCH4.fill_pct", 0)
                sp = getattr(pid, "_setpoint", 95.0)
                pos = pid.update(sp, pv, self.engine.dt)
                v = self.valve_map.get("FV_LCH4_FILL")
                if v:
                    v.set_position(pos)

    # ---------------------------------------------------------------- #
    #  Widget updates                                                    #
    # ---------------------------------------------------------------- #

    def _update_mimic(self, log: dict):
        vmap = {
            name: (v.state.name == "OPEN") for name, v in self.valve_map.items()
        }
        state = MimicState(
            lox_fill_pct       = log.get("LOX_STORAGE.fill_pct",     0),
            lox_press_bar      = log.get("LOX_STORAGE.pressure_Pa",  0) / 1e5,
            lox_temp_K         = log.get("LOX_STORAGE.temp_K",       0),
            lox_mass_kg        = log.get("LOX_STORAGE.mass_kg",       0),
            lch4_fill_pct      = log.get("LCH4_STORAGE.fill_pct",    0),
            lch4_press_bar     = log.get("LCH4_STORAGE.pressure_Pa", 0) / 1e5,
            lch4_temp_K        = log.get("LCH4_STORAGE.temp_K",      0),
            lch4_mass_kg       = log.get("LCH4_STORAGE.mass_kg",      0),
            veh_lox_fill_pct   = log.get("VEH_LOX.fill_pct",         0),
            veh_lch4_fill_pct  = log.get("VEH_LCH4.fill_pct",        0),
            veh_lox_press_bar  = log.get("VEH_LOX.pressure_Pa",      0) / 1e5,
            veh_lch4_press_bar = log.get("VEH_LCH4.pressure_Pa",     0) / 1e5,
            veh_lox_temp_K     = log.get("VEH_LOX.temp_K",           0),
            veh_lch4_temp_K    = log.get("VEH_LCH4.temp_K",          0),
            veh_lox_mass_kg    = log.get("VEH_LOX.mass_kg",          0),
            veh_lch4_mass_kg   = log.get("VEH_LCH4.mass_kg",         0),
            valves             = vmap,
            seq_state          = self.sequencer.state.name,
            sim_time_s         = self.engine.t,
            alarms             = [a[0] for a in self._alarm_log[-4:]],
        )
        self.mimic.update_state(state)

    def _update_status(self):
        self._lbl_state.setText(f"STATE: {self.sequencer.state.name}")
        self._lbl_time .setText(f"T+{self.engine.t:07.2f}s")
        self._lbl_hold .setText("⏸ HOLD ACTIVE" if self.sequencer.on_hold else "")

    def _add_alarm(self, text: str, level: ILLevel, tag: str = ""):
        self._alarm_log.append((text, level, tag))
        self._log_event(level, text)
        item = _alarm_item(self._alarm_label(text, level, tag), level, tag)
        self._alarm_list.insertItem(0, item)
        if self._alarm_list.count() > 50:
            self._alarm_list.takeItem(50)

    def _alarm_label(self, text: str, level: ILLevel, tag: str) -> str:
        """Build display text with active/cleared indicator."""
        il = self.il_manager._ils.get(tag)
        if il is not None:
            marker = "● " if il.tripped else "○ "
        else:
            marker = "  "
        lvl = {"CRITICAL": "CRIT", "WARNING": "WARN", "ADVISORY": "ADVS"}.get(
            level.name, level.name
        )
        return f"{marker}[{lvl}] {text}"

    def _refresh_alarm_list(self):
        """Update active/cleared indicators on every existing alarm item."""
        for i in range(self._alarm_list.count()):
            item = self._alarm_list.item(i)
            tag   = item.data(Qt.UserRole) or ""
            text  = item.data(Qt.UserRole + 1) or ""
            level = item.data(Qt.UserRole + 2)
            if level is not None:
                item.setText(self._alarm_label(text, level, tag))

    def _clear_selected_alarm(self):
        item = self._alarm_list.currentItem()
        if item:
            tag = item.data(Qt.UserRole) or ""
            if tag:
                self.il_manager.clear(tag)
            self._alarm_list.takeItem(self._alarm_list.row(item))

    def _clear_all_alarms(self):
        self.il_manager.clear_all()
        self._alarm_list.clear()
        self._alarm_log.clear()

    def _alarm_context_menu(self, pos):
        item = self._alarm_list.itemAt(pos)
        if not item:
            return
        tag = item.data(Qt.UserRole) or ""
        menu = QMenu(self)
        menu.setStyleSheet("background:#1e2735; color:#e9ecef; font-size:11px;")

        act_clear = QAction("Clear alarm", self)
        act_clear.triggered.connect(lambda: self._clear_selected_alarm())
        menu.addAction(act_clear)

        if tag:
            il = self.il_manager._ils.get(tag)
            if il and not il.inhibited:
                act_inhibit = QAction("Inhibit interlock", self)
                act_inhibit.triggered.connect(lambda: self.il_manager.inhibit(tag))
                menu.addAction(act_inhibit)
            elif il and il.inhibited:
                act_uninhibit = QAction("Un-inhibit interlock", self)
                act_uninhibit.triggered.connect(lambda: self.il_manager.uninhibit(tag))
                menu.addAction(act_uninhibit)

        menu.exec_(self._alarm_list.viewport().mapToGlobal(pos))

    # ---------------------------------------------------------------- #
    #  Button callbacks                                                  #
    # ---------------------------------------------------------------- #

    _cmd_tanking_flag = False
    _press_setpoints  = {}
    _line_temp_K      = 300.0   # feed-line temperature model [K]

    def _cmd_start_tanking(self):
        Dashboard._cmd_tanking_flag = True
        self.statusBar().showMessage("Tanking command issued.")

    def _cmd_hold(self):
        self.sequencer.hold()
        self.statusBar().showMessage("HOLD active.")

    def _cmd_resume(self):
        self.sequencer.resume()
        Dashboard._cmd_tanking_flag = False
        self.statusBar().showMessage("Sequence resumed.")

    def _cmd_abort(self):
        cmds = self.sequencer.abort(self.engine.t)
        self._apply_commands(cmds)
        self._add_alarm(f"[{self.engine.t:.1f}s] MANUAL ABORT", ILLevel.CRITICAL)
        self.statusBar().showMessage("ABORT commanded.")

    def _toggle_speed(self):
        speeds = [1.0, 5.0, 10.0, 50.0, 100.0]
        idx = speeds.index(self.speed) if self.speed in speeds else 0
        self.speed = speeds[(idx + 1) % len(speeds)]
        self._timer.setInterval(max(1, int(self.engine.dt * 1000 / self.speed)))
        self._btn_speed.setText(f"⚡ {self.speed:.0f}×")

    # ---------------------------------------------------------------- #

    def run(self):
        """Show window and start Qt event loop."""
        import sys
        from PyQt5.QtWidgets import QApplication
        self.show()
        return QApplication.instance().exec_()