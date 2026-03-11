import sys
from PyQt5.QtWidgets import QApplication

from config.loader           import load_system
from visualization.dashboard import Dashboard


sys_cfg = load_system(
    farm_yaml      = "config/starship_farm.yaml",
    sequences_yaml = "config/sequences.yaml",
)

app = QApplication(sys.argv)
app.setStyle("Fusion")

dashboard = Dashboard(
    engine     = sys_cfg.engine,
    sequencer  = sys_cfg.sequencer,
    il_manager = sys_cfg.il_manager,
    valve_map  = sys_cfg.valve_map,
    pid_map    = sys_cfg.pid_map,
    speed      = sys_cfg.speed,
)
sys.exit(dashboard.run())
