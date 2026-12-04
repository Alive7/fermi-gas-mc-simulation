"""The process policy of sweep workers on Windows: below-normal priority so
interactive work comes first, and no efficiency-mode throttling on AC power.
"""

import sys


# WINDOWS. Processes Windows judges nobody is waiting on (hidden windows,
# background jobs) run in efficiency mode, parked on the efficiency cores at low
# clock: eight hidden workers got a quarter of a core each. On AC power each
# sweep process opts out (SetProcessInformation, ProcessPowerThrottling: per
# process, no admin rights, speed only); on battery it is handed back to
# Windows, re-checked every POWER_POLICY_INTERVAL seconds. Sweep processes also
# run at SWEEP_PRIORITY ('below_normal' by default, 'idle' or 'unchanged') so
# interactive work is served first. The parent passes its current values to
# each worker.
SWEEP_UNTHROTTLE_ON_AC = True
POWER_POLICY_INTERVAL = 30.0
SWEEP_PRIORITY = "below_normal"
_PRIORITY_CLASSES = {"idle": 0x40, "below_normal": 0x4000}   # Windows priority classes


def _on_ac_power():
    """True on AC power. False on battery, and when Windows cannot tell (255)."""
    import ctypes
    from ctypes import wintypes

    class _SystemPowerStatus(ctypes.Structure):
        _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                    ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                    ("BatteryLifeTime", wintypes.DWORD), ("BatteryFullLifeTime", wintypes.DWORD)]

    s = _SystemPowerStatus()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)):
        return False
    return s.ACLineStatus == 1


def _set_power_throttling(opt_out):
    """opt_out=True: never throttle this process's execution speed. False: hand
    the decision back to Windows. Returns whether the call succeeded."""
    import ctypes
    from ctypes import wintypes

    class _PowerThrottlingState(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG),
                    ("StateMask", wintypes.ULONG)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                          wintypes.DWORD]
    k32.SetProcessInformation.restype = wintypes.BOOL
    # ControlMask EXECUTION_SPEED (0x1) with StateMask 0 = "I manage speed
    # throttling, and it is off"; both 0 = "the system decides". 4 is
    # ProcessPowerThrottling in PROCESS_INFORMATION_CLASS.
    state = _PowerThrottlingState(1, 0x1 if opt_out else 0, 0)
    return bool(k32.SetProcessInformation(k32.GetCurrentProcess(), 4, ctypes.byref(state),
                                          ctypes.sizeof(state)))


def _priority_class(priority):
    """The Windows priority class for a SWEEP_PRIORITY value; None for
    'unchanged'. Raises on anything else, so a typo fails before a sweep starts."""
    if priority == "unchanged":
        return None
    if priority not in _PRIORITY_CLASSES:
        raise ValueError(f"SWEEP_PRIORITY must be one of {sorted(_PRIORITY_CLASSES)} or "
                         f"'unchanged', not {priority!r}")
    return _PRIORITY_CLASSES[priority]


def _set_priority_class(cls):
    """Set this process's Windows priority class; returns the previous class, or
    None if either call failed (the process is then left as it was)."""
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.GetPriorityClass.argtypes = [wintypes.HANDLE]
    k32.GetPriorityClass.restype = wintypes.DWORD
    k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k32.SetPriorityClass.restype = wintypes.BOOL
    handle = k32.GetCurrentProcess()
    old = k32.GetPriorityClass(handle)
    if not old or not k32.SetPriorityClass(handle, cls):
        return None
    return old


def _power_policy_loop(stop, interval, on_ac=_on_ac_power, apply=_set_power_throttling):
    """Keep this process unthrottled on AC and Windows-managed on battery,
    re-reading the power source every `interval` s until `stop` is set, then
    hand the process back to Windows. on_ac and apply are injectable for tests.
    A failed probe or call is retried next interval; it must never take a sweep
    down."""
    applied = None
    while not stop.is_set():
        try:
            now = bool(on_ac())
            if now != applied:
                apply(now)
                applied = now
        except Exception:
            pass
        stop.wait(interval)
    if applied:
        try:
            apply(False)
        except Exception:
            pass


def start_power_policy(interval=None, enabled=None, priority=None):
    """Apply the sweep's process policy to this process: the priority class
    SWEEP_PRIORITY, and the AC/battery throttling policy (see
    SWEEP_UNTHROTTLE_ON_AC) on a daemon thread. Returns a halt() that undoes
    both -- stops the thread, hands throttling back to Windows, restores the
    priority class -- or None where nothing applies (not Windows, or both
    switched off). Arguments default to the module values."""
    enabled = SWEEP_UNTHROTTLE_ON_AC if enabled is None else enabled
    cls = _priority_class(SWEEP_PRIORITY if priority is None else priority)
    if sys.platform != "win32":
        return None
    old_cls = None
    if cls is not None:
        try:
            old_cls = _set_priority_class(cls)
        except Exception:
            old_cls = None
    stop = thread = None
    if enabled:
        import threading
        stop = threading.Event()
        thread = threading.Thread(target=_power_policy_loop, name="power-policy", daemon=True,
                                  args=(stop, POWER_POLICY_INTERVAL if interval is None else interval))
        thread.start()
    if thread is None and old_cls is None:
        return None

    def halt():
        if thread is not None:
            stop.set()
            thread.join(timeout=5)
        if old_cls is not None:
            try:
                _set_priority_class(old_cls)
            except Exception:
                pass
    return halt


def _sweep_worker_init(enabled, interval, priority="unchanged"):
    """Pool initializer: each worker runs the process policy for its lifetime,
    with the settings the parent had when it built the pool."""
    start_power_policy(interval, enabled, priority)
