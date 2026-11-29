"""This process's peak memory use. Standard library only."""

from __future__ import annotations

import os


def peak_memory_mb() -> dict:
    """{"resident": peak physical memory, "committed": peak private memory} in MB.

    On Windows, "resident" can be understated when the computer is short of
    memory, because pages are moved out; "committed" includes them.
    """
    if os.name != "nt":
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return {"resident": peak / 1024, "committed": None}

    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    *[(name, ctypes.c_size_t) for name in (
                        "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                        "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                        "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters),
                                               wintypes.DWORD]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    if not kernel.K32GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters),
                                          counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return {"resident": counters.PeakWorkingSetSize / 2**20,
            "committed": counters.PeakPagefileUsage / 2**20}


def describe_peak() -> str:
    peak = peak_memory_mb()
    text = f"Peak memory: {peak['resident']:,.0f} MB resident"
    if peak["committed"] is not None:
        text += f", {peak['committed']:,.0f} MB committed"
    return text
