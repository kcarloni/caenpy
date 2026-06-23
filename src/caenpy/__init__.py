"""
caenpy -- read & process the binary ``.dat`` output of the CAEN digitizer.

This is a Python port of the lab's ``CaenProcessing.jl``.  It keeps the same
overall shape so analysis code reads almost identically:

    import caenpy as cp

    run = cp.read_run(".../some_run_dir")
    d0  = run[0]          # channel-0 processed data
    d1  = run[1]          # channel-1 processed data

    d0.waveform_max       # peak height, as an astropy Quantity array (mV)
    d0.peak_ADC           # raw peak in ADC counts (plain numpy array)

Physical quantities are carried as ``astropy.units`` Quantities so the units
travel with the numbers and silly unit-mismatch bugs get caught.  When you hand
a quantity to matplotlib, strip it to a known unit explicitly, e.g.
``plt.hist(d0.waveform_max.to_value(u.mV))``.

A run directory (produced by the ``caen-run`` wrapper) contains:

    run.toml        -- machine-parseable metadata (parse THIS, not filenames)
    used.cfg        -- exact config snapshot passed to wavedump
    run.dat-chN     -- one binary data file per active channel
"""

from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass

import numpy as np
import astropy.units as u

__all__ = [
    "read_run",
    "read_run_config",
    "process_data",
    "read_waveforms",
    "Run",
    "ChannelData",
    "VOLTS_PER_ADC",
    "TIME_PER_SAMPLE",
    "TIME_PER_CLOCK_CYCLE",
    "R_LOAD",
]

# ---------------------------------------------------------------------------
# digitizer setup constants  (mirror CaenProcessing.jl)
# ---------------------------------------------------------------------------
VOLTS_PER_ADC = (2 * u.V) / 2**14   # 14-bit ADC over a 2 V range
TIME_PER_SAMPLE = 2 * u.ns          # 500 MS/s
TIME_PER_CLOCK_CYCLE = 8 * u.ns     # 125 MHz trigger-timestamp clock
R_LOAD = 50 * u.ohm                 # load resistor (for charge = ∫V dt / R)

# Each event in a .dat file is: a 6×uint32 header, then `n_samples`×int16.
_HEADER_N = 6                       # uint32 words in the per-event header
_HEADER_BYTES = _HEADER_N * 4       # = 24
_INT32_MAX = 2**31 - 1              # 2147483647, for the trigger-time overflow fix

# regex matching the per-channel data files, e.g. "run.dat-ch0", "run.dat-ch10"
_CH_FILE_RE = re.compile(r"ch(\d+)$")


# ===========================================================================
# low-level binary reading
# ===========================================================================
def _n_samples(fpath: str) -> int:
    """Number of waveform samples per event (read from the first header)."""
    with open(fpath, "rb") as f:
        first_word = int(np.fromfile(f, dtype="<u4", count=1)[0])
    # header[0] is the event size in bytes, including the 24-byte header
    return (first_word - _HEADER_BYTES) // 2


def _read_raw(fpath: str, n_evts: int | None = None):
    """
    Read a .dat file into raw arrays, without any processing.

    Returns ``(event_counter, trigger_tag, waveforms)`` where ``waveforms`` has
    shape ``(n_events, n_samples)`` and dtype int16 (raw ADC counts).
    """
    n_samples = _n_samples(fpath)
    evt_bytes = _HEADER_BYTES + 2 * n_samples
    n_total = os.path.getsize(fpath) // evt_bytes
    n = n_total if n_evts is None else min(int(n_evts), n_total)

    raw = np.fromfile(fpath, dtype=np.uint8, count=n * evt_bytes).reshape(n, evt_bytes)
    headers = np.ascontiguousarray(raw[:, :_HEADER_BYTES]).view("<u4")   # (n, 6)
    waveforms = np.ascontiguousarray(raw[:, _HEADER_BYTES:]).view("<i2")  # (n, n_samples)

    event_counter = headers[:, 4].astype(np.int64)
    trigger_tag = headers[:, 5]            # uint32; corrected for overflow below
    return event_counter, trigger_tag, waveforms


def read_waveforms(fpath: str, n_evts: int | None = None) -> np.ndarray:
    """
    Read just the raw waveforms from a single ``.dat`` file.

    Returns an int16 array of shape ``(n_events, n_samples)``; ``waveforms[i]``
    is the i-th event's waveform in raw ADC counts.  Handy for eyeballing
    individual pulses (see the Day-1 example).
    """
    return _read_raw(fpath, n_evts)[2]


def _correct_trigger_times(trigger_tag: np.ndarray) -> np.ndarray:
    """
    Undo the 32-bit overflow of the digitizer's trigger-time tag.

    The tag is stored as uint32 and silently wraps around.  We detect a wrap
    by a large backward jump between consecutive triggers (same logic as
    CaenProcessing.jl).  Returns the corrected tag as float64 (still in clock
    ticks; multiply by TIME_PER_CLOCK_CYCLE for a real time).
    """
    tags = trigger_tag.astype(np.float64)
    corrected = np.empty_like(tags)
    num_overflows = 0
    prev = 0.0
    for i, tag in enumerate(tags):
        t = tag + num_overflows * _INT32_MAX
        if (prev - t) > 2e9:
            num_overflows += 1
            t += _INT32_MAX
        corrected[i] = t
        prev = t
    return corrected


# ===========================================================================
# per-event processing  (vectorised over all events at once)
# ===========================================================================
# baseline / charge windows, in samples (mirror CaenProcessing.jl)
_BASELINE_LO, _BASELINE_HI = 0, 81     # samples used to estimate the baseline
_CHARGE_LO = 119                       # charge integral runs from here to the end
_CFD_FRACTION = 0.2                    # constant-fraction-discriminator threshold


def _process(event_counter, trigger_tag, waveforms):
    """Compute per-event summary quantities from raw waveforms. Returns a dict."""
    n = waveforms.shape[0]
    wf = waveforms.astype(np.float64)

    # baseline (mean of the pre-pulse window), then subtract it
    baseline = wf[:, _BASELINE_LO:_BASELINE_HI].mean(axis=1)
    wf -= baseline[:, None]
    baseline_rms = np.sqrt((wf[:, _BASELINE_LO:_BASELINE_HI] ** 2).mean(axis=1))

    # saturation: any raw sample pinned at 0
    is_saturated = (waveforms == 0).any(axis=1)

    # peak: location and (baseline-subtracted) height
    k = wf.argmax(axis=1)
    rows = np.arange(n)
    max_w = wf[rows, k]
    peak_ADC = max_w + baseline                 # raw ADC value at the peak

    # constant-fraction-discriminator start time: the largest pre-peak sample
    # index whose (baseline-subtracted) value is below CFD_FRACTION * peak.
    cols = np.arange(wf.shape[1])[None, :]
    below = (wf < (_CFD_FRACTION * max_w)[:, None]) & (cols <= k[:, None])
    k_start = np.where(below, cols, -1).max(axis=1)   # -1 if no such sample

    # charge integral over the fixed pulse window (baseline-subtracted)
    charge_sum = wf[:, _CHARGE_LO:].sum(axis=1)

    return dict(
        event_id=event_counter,
        trigger_time=(_correct_trigger_times(trigger_tag) * TIME_PER_CLOCK_CYCLE).to(u.s),
        is_saturated=is_saturated,
        baseline=(baseline * VOLTS_PER_ADC).to(u.mV),
        baseline_ADC=baseline,
        baseline_rms=(baseline_rms * VOLTS_PER_ADC).to(u.mV),
        baseline_rms_ADC=baseline_rms,
        waveform_max=(max_w * VOLTS_PER_ADC).to(u.mV),
        peak_ADC=peak_ADC,
        waveform_max_time=(k * TIME_PER_SAMPLE).to(u.ns),
        event_time_CFD=(k_start * TIME_PER_SAMPLE).to(u.ns),
        charge_integral=(charge_sum * VOLTS_PER_ADC / R_LOAD * TIME_PER_SAMPLE).to(u.pC),
    )


@dataclass
class ChannelData:
    """
    Processed waveform summary for one channel.

    Each field is a per-event array (``len(d)`` events).  Physical fields are
    ``astropy`` Quantity arrays; the bare-ADC fields are plain numpy arrays.

    You can boolean-mask the whole table at once, e.g.::

        coinc = (d0.waveform_max > 4*u.mV) & (d1.waveform_max > 4*u.mV)
        d0[coinc].waveform_max      # peaks of the coincident events only
    """
    event_id: np.ndarray
    trigger_time: u.Quantity        # s
    is_saturated: np.ndarray
    baseline: u.Quantity            # mV
    baseline_ADC: np.ndarray
    baseline_rms: u.Quantity        # mV
    baseline_rms_ADC: np.ndarray
    waveform_max: u.Quantity        # mV  (baseline-subtracted peak height)
    peak_ADC: np.ndarray            # raw ADC value at the peak (pedestal NOT removed)
    waveform_max_time: u.Quantity   # ns  (time of the peak sample)
    event_time_CFD: u.Quantity      # ns  (constant-fraction start time)
    charge_integral: u.Quantity     # pC

    def __len__(self):
        return len(self.event_id)

    def __getitem__(self, mask):
        """Index/mask every field at once, returning a new ChannelData."""
        return ChannelData(**{name: getattr(self, name)[mask] for name in self.__dataclass_fields__})

    def __repr__(self):
        return f"ChannelData({len(self)} events)"


def process_data(fpath: str, n_evts: int | None = None) -> ChannelData:
    """Read a single ``run.dat-chN`` file and return its processed ChannelData."""
    return ChannelData(**_process(*_read_raw(fpath, n_evts)))


# ===========================================================================
# run directories
# ===========================================================================
def read_run_config(path: str) -> dict:
    """
    Parse a ``run.toml`` into a dict.  ``path`` may be the run.toml file itself
    or a directory containing it.  The ``channels`` table is re-keyed by int
    channel number (TOML gives string keys "0", "1", ...).
    """
    toml_path = os.path.join(path, "run.toml") if os.path.isdir(path) else path
    with open(toml_path, "rb") as f:
        cfg = tomllib.load(f)
    if "channels" in cfg:
        cfg["channels"] = {int(k): v for k, v in cfg["channels"].items()}
    return cfg


def _run_data_files(config: dict, dirpath: str) -> list[str]:
    """Per-channel data filenames: prefer config.files.data, else glob run.dat-ch*."""
    files = config.get("files", {}).get("data")
    if files:
        return list(files)
    files = [f for f in os.listdir(dirpath) if _CH_FILE_RE.search(f)]
    return sorted(files, key=lambda f: int(_CH_FILE_RE.search(f).group(1)))


@dataclass
class Run:
    """
    A processed ``caen-run`` run directory.

    - ``config`` : parsed ``run.toml`` (dict). Per-channel acquisition settings
      live under ``config["channels"][ch]``.
    - ``data``   : ``{channel_number: ChannelData}``.

    Access a channel with ``run[ch]`` or ``run.data[ch]``.
    """
    config: dict
    data: dict

    def __getitem__(self, ch: int) -> ChannelData:
        return self.data[ch]

    def keys(self):
        return self.data.keys()

    def __repr__(self):
        label = self.config.get("label", "?")
        chans = ", ".join(f"ch{ch}={len(self.data[ch])} evts" for ch in sorted(self.data))
        return f"Run({label!r}: {chans})"


def read_run(dirpath: str, n_evts: int | None = None) -> Run:
    """
    Read & process every per-channel data file in a ``caen-run`` run directory.

    Returns a :class:`Run` whose ``config`` is the parsed ``run.toml`` and whose
    ``data`` maps each channel number to its :class:`ChannelData`.
    """
    config = read_run_config(dirpath)
    data = {}
    for fname in _run_data_files(config, dirpath):
        m = _CH_FILE_RE.search(fname)
        if m is None:
            continue
        ch = int(m.group(1))
        data[ch] = process_data(os.path.join(dirpath, fname), n_evts=n_evts)
    return Run(config, data)
