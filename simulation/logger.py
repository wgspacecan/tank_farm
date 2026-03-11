"""
Lightweight time-series logger.
Buffers rows in memory; flushed to CSV or HDF5 on demand.
"""

import csv
import io
from pathlib import Path
from typing import Optional

import numpy as np

class SimLogger:
    """
    Attach to SimEngine via engine.on_step = logger.record
    
    Example:
        logger = SimLogger(max_rows=50_000)
        engine.on_step = logger.record
        engine.run_until(300.0)
        logger.to_csv("run_001.csv")
    """

    def __init__(self, max_rows: int = 100_000):
        self._rows:     list[dict]  = []
        self._max_rows: int         = max_rows
        self._overflow: int         = 0

    def record(self, engine, log_row: dict) -> None:
        """Callback for engine.on_step"""
        if len(self._rows) < self._max_rows:
            self._rows.append(log_row)
        else:
            self._overflow += 1
        
    def __len__(self) -> int:
        return len(self._rows)

    @property
    def columns(self) -> list[str]:
        if not self._rows:
            return []
        return list(self._rows[0].keys())

    def to_numpy(self, column: str) -> np.ndarray:
        return np.array([r[column] for r in self._rows])
    
    def time_array(self) -> np.ndarray:
        return self.to_numpy("t")
    
    def to_csv(self, path: str | Path) -> None:
        if not self._rows:
            return
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.columns)
            writer.writeheader()
            writer.writerows(self._rows)
    
    def to_hdf5(self, path: str | Path, group: str = "sim") -> None:
        try:
            import h5py
        except ImportError:
            raise ImportError("pip install h5py to use HDF5 export")
        
        with h5py.File(path, "w") as f:
            grp = f.create_group(group)
            for col in self.columns:
                grp.create_dataset(col, data=self.to_numpy(col), compression="gzip")
    
    def clear(self) -> None:
        self._rows.clear()
        self._overflow = 0