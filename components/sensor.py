"""
Sensor model — noise, deadband, range limiting, and fault modes.

Difficulty: Easy (~2-3 hours)

Design
------
Sensors are read-side only: they wrap the true physical value produced by
SimEngine and return a realistic noisy/filtered measurement.  They do NOT
affect the physics simulation — only what the sequencer, interlocks, and
dashboard observe.

Planned class: Sensor
---------------------
Fields (YAML-configurable):
    tag          : str    — unique identifier, e.g. "PT_VEH_LOX_01"
    range_lo     : float  — engineering range low  [unit depends on sensor type]
    range_hi     : float  — engineering range high
    noise_sigma  : float  — 1-σ Gaussian noise [same unit as range]
    deadband     : float  — minimum change before output updates
    fail_mode    : str    — "last" | "zero" | "hi" | "lo"  (behaviour on fault)
    fail_rate    : float  — probability per second of entering fault state
    units        : str    — display label, e.g. "Pa", "K", "%"

Key methods:
    read(true_value: float, dt: float) -> float
        1. Apply Gaussian noise:    noisy = true_value + N(0, noise_sigma)
        2. Apply deadband filter:   if |noisy - _last| < deadband: return _last
        3. Clamp to range:          clamp(range_lo, noisy, range_hi)
        4. If in fault state:       return fail_value based on fail_mode
        5. Random fault injection:  flip _faulted with probability fail_rate*dt

    fault() / clear()    — manually force/clear fault state

Integration plan
----------------
1. Add `sensors:` section to config/starship_farm.yaml.
   Example entry:
       PT_VEH_LOX_01:
         tag:         PT_VEH_LOX_01
         range_lo:    0.0
         range_hi:    6.0e5
         noise_sigma: 200.0
         deadband:    100.0
         fail_mode:   last
         units:       Pa

2. Extend config/loader.py: add _build_sensor() and populate SystemConfig.sensor_map.

3. In SimEngine.step() or Dashboard._sim_tick(), replace raw log values with
   sensor.read(raw_value, dt) before passing to _build_ctx():
       ctx["VEH_LOX.pressure_Pa"] = sensor_map["PT_VEH_LOX"].read(
           log["VEH_LOX.pressure_Pa"], engine.dt
       )

4. Add sensor_map to Dashboard so the mimic can show sensor vs. true value.

5. Tests (~10):
   - noise_distribution: 1000 reads, check mean ≈ true, std ≈ noise_sigma
   - deadband: small changes below threshold do not update output
   - range_clamp: values outside range are clamped
   - fault_last: output frozen at last good value when faulted
   - fault_zero: output returns 0.0 when faulted
   - fault_hi/lo: output goes to range_hi/range_lo when faulted
   - clear_restores: faulted sensor returns to normal after clear()
   - manual_fault: fault() immediately puts sensor in fault state

Dependencies
------------
- None. Sensor is purely a read-side filter with no upstream dependencies.
"""
