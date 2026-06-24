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
    "reprocess",
    "read_waveforms",
    "Run",
    "ChannelData",
    "Waveforms",
    "Waveform",
    "VOLTS_PER_ADC",
    "TIME_PER_SAMPLE",
    "TIME_PER_CLOCK_CYCLE",
    "R_LOAD",
]

# ---------------------------------------------------------------------------
# digitizer setup constants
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


def _channel_from_filename(f) -> int:
    """Channel number parsed from a ``run.dat-chN`` filename (-1 if none)."""
    m = _CH_FILE_RE.search(str(f))
    return int(m.group(1)) if m else -1


def read_waveforms(fpath: str, n_evts: int | None = None) -> "Waveforms":
    """
    Read the raw waveforms from a single ``.dat`` file (no pulse processing),
    along with each event's ``event_id`` and ``trigger_time``.

    Returns a :class:`Waveforms`; index it with ``w[i]`` to get one event as a
    :class:`Waveform`. Handy for eyeballing individual pulses.
    """
    event_id, trigger_tag, samples = _read_raw(fpath, n_evts)
    trigger_time = (_correct_trigger_times(trigger_tag) * TIME_PER_CLOCK_CYCLE).to(u.s)
    return Waveforms(samples, _channel_from_filename(fpath), event_id, trigger_time)


def _correct_trigger_times(trigger_tag: np.ndarray) -> np.ndarray:
    """
    Undo the 32-bit overflow of the digitizer's trigger-time tag.

    The tag is stored as uint32 and silently wraps around.  We detect a wrap
    by a large backward jump between consecutive triggers.  Returns the
    corrected tag as float64 (still in clock ticks; multiply by
    TIME_PER_CLOCK_CYCLE for a real time).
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
# raw waveform containers
# ===========================================================================
@dataclass
class Waveform:
    """
    One event's raw waveform: a 0-based, unit-carrying ``sample_times`` axis
    (``0, dt, 2dt, …``) paired with its raw ADC ``samples``, plus provenance
    (``channel``, ``event_id``, ``trigger_time``). ``samples`` is a view into the
    parent :class:`Waveforms`; use ``.volts`` for the samples in physical units.
    """
    sample_times: u.Quantity     # ns, 0-based
    samples: np.ndarray          # raw ADC counts
    channel: int
    event_id: int
    trigger_time: u.Quantity     # s

    @property
    def volts(self) -> u.Quantity:
        """The ADC samples converted to physical units (volts)."""
        return (self.samples * VOLTS_PER_ADC).to(u.V)

    def __len__(self):
        return len(self.samples)

    def __repr__(self):
        return f"Waveform(ch{self.channel}, event_id {self.event_id}, {len(self.samples)} samples)"


@dataclass
class Waveforms:
    """
    Raw waveforms from one channel: the ADC matrix ``samples`` (shape
    ``(n_events, n_samples)``) together with per-event ``event_id`` and
    ``trigger_time``.

    Index with ``w[i]`` to get the i-th event as a :class:`Waveform`. ``len(w)``
    is the number of events, ``w.nsamples`` the samples per event, and
    ``w.sample_times`` the shared 0-based time axis.
    """
    samples: np.ndarray          # (n_events, n_samples), raw ADC
    channel: int
    event_id: np.ndarray
    trigger_time: u.Quantity     # (n_events,), s

    def __len__(self):
        return self.samples.shape[0]

    @property
    def nsamples(self) -> int:
        return self.samples.shape[1]

    @property
    def sample_times(self) -> u.Quantity:
        """The shared sample-time axis, 0-based and unit-carrying: ``0, dt, 2dt, …``."""
        return (np.arange(self.nsamples) * TIME_PER_SAMPLE).to(u.ns)

    def __getitem__(self, i: int) -> Waveform:
        return Waveform(self.sample_times, self.samples[i], self.channel,
                        int(self.event_id[i]), self.trigger_time[i])

    def __repr__(self):
        return f"Waveforms(ch{self.channel}, {len(self)} events × {self.nsamples} samples)"


# ===========================================================================
# per-event processing  (vectorised over all events at once)
# ===========================================================================
# Default processing parameters, in samples (tunable per detector via the
# keyword arguments of `process_data` / `read_run`.
# The windows are anchored to the detected pulse *onset* rather than to fixed
# absolute sample indices, so they adapt to pulses arriving anywhere in the
# record.
_CFD_FRACTION = 0.2      # onset = last pre-peak sample below this fraction of the peak
_SKIP_INITIAL = 16       # ignore the first N samples (digitizer settling transient)
_BASE_GUARD = 8          # gap (samples) between the baseline window and the onset
_BASE_WIDTH = 40         # width (samples) of the pre-pulse baseline window
_CHARGE_PRE = 8          # start the charge integral this many samples before onset
_CHARGE_LEN = 180        # ... and run it this many samples past onset


def _process(event_id, trigger_time, waveforms, *,
             cfd_fraction=_CFD_FRACTION, skip_initial=_SKIP_INITIAL,
             base_guard=_BASE_GUARD, base_width=_BASE_WIDTH,
             charge_pre=_CHARGE_PRE, charge_len=_CHARGE_LEN,
             polarity="POSITIVE"):
    """
    Compute per-event summary quantities from raw waveforms. Returns a dict.

    `event_id` and `trigger_time` are carried through unchanged; the rest is
    derived from `waveforms`. Windows are anchored to the per-event pulse onset
    (see module-level parameter docs). Needs no run config; `polarity` and the
    window sizes are plain keyword arguments so config-less datasets still process.
    """
    n, S = waveforms.shape
    rows = np.arange(n)
    cols = np.arange(S)[None, :]
    sign = 1.0 if str(polarity).upper().startswith("POS") else -1.0

    raw = waveforms.astype(np.float64)
    s = sign * raw                          # work with a positive-going pulse internally

    # --- locate the pulse using a provisional whole-trace median pedestal ---
    prov = np.median(s, axis=1)
    p = s - prov[:, None]
    k = p.argmax(axis=1)                     # peak sample
    peak = p[rows, k]
    # onset: last pre-peak sample below `cfd_fraction` of the peak height (-1 if none)
    below = (p < (cfd_fraction * peak)[:, None]) & (cols <= k[:, None])
    onset = np.where(below, cols, -1).max(axis=1)

    # --- baseline: mean over a `base_width`-sample window ending `base_guard`
    #     samples before the onset, kept clear of the first `skip_initial` samples ---
    bhi = np.clip(onset - base_guard, skip_initial + base_width, S)   # exclusive end
    blo = bhi - base_width
    in_base = (cols >= blo[:, None]) & (cols < bhi[:, None])
    mean_s = (s * in_base).sum(axis=1) / base_width
    mean_s2 = (s * s * in_base).sum(axis=1) / base_width
    baseline = mean_s                                            # pedestal level
    baseline_rms = np.sqrt(np.maximum(mean_s2 - mean_s ** 2, 0.0))

    # --- baseline-subtracted quantities ---
    b = s - baseline[:, None]
    max_w = b[rows, k]                                          # pulse height (positive)

    # --- charge integral over a window bracketing the pulse ---
    clo = np.clip(onset - charge_pre, 0, S)
    chi = np.clip(onset + charge_len, 0, S)
    in_chg = (cols >= clo[:, None]) & (cols < chi[:, None])
    charge_sum = (b * in_chg).sum(axis=1)

    # saturation: any raw sample pinned at 0
    is_saturated = (waveforms == 0).any(axis=1)

    return dict(
        event_id=event_id,
        trigger_time=trigger_time,
        is_saturated=is_saturated,
        baseline=(sign * baseline * VOLTS_PER_ADC).to(u.mV),     # raw pedestal level
        baseline_ADC=sign * baseline,
        baseline_rms=(baseline_rms * VOLTS_PER_ADC).to(u.mV),    # magnitude, sign-independent
        baseline_rms_ADC=baseline_rms,
        waveform_max=(max_w * VOLTS_PER_ADC).to(u.mV),           # pulse amplitude
        peak_ADC=sign * (max_w + baseline),                      # raw ADC value at the peak
        waveform_max_time=(k * TIME_PER_SAMPLE).to(u.ns),
        event_time_CFD=(onset * TIME_PER_SAMPLE).to(u.ns),
        charge_integral=(charge_sum * VOLTS_PER_ADC / R_LOAD * TIME_PER_SAMPLE).to(u.pC),
    )


# ---------------------------------------------------------------------------
# helpers for rich display (used by the _repr_html_ methods below)
# ---------------------------------------------------------------------------
def _unit_of(v):
    """The astropy unit of a column, or None for a plain (unit-less) array."""
    return v.unit if hasattr(v, "unit") else None


def _values_of(v):
    """The bare numpy values of a column (strips units if present)."""
    return v.value if hasattr(v, "unit") else v


def _fmt(x) -> str:
    """Format a single scalar for a table cell."""
    if isinstance(x, (bool, np.bool_)):
        return str(bool(x))
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return f"{x:.4g}"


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

    def row(self, i: int) -> dict:
        """All fields for a single event `i`, as a ``{field: value}`` dict."""
        return {name: getattr(self, name)[i] for name in self.__dataclass_fields__}

    def __getitem__(self, key):
        """
        - integer  ``d[i]``      -> one event, as a row dict (see :meth:`row`)
        - mask/slice ``d[mask]`` -> a new ChannelData with those events
        """
        if isinstance(key, (int, np.integer)):
            return self.row(int(key))
        return ChannelData(**{name: getattr(self, name)[key] for name in self.__dataclass_fields__})

    def __repr__(self):
        fields = ", ".join(self.__dataclass_fields__)
        return f"ChannelData: {len(self)} events × {len(self.__dataclass_fields__)} fields\n  fields: {fields}"

    def _repr_html_(self, max_rows: int = 5):
        """Rich table view (first few events) for Jupyter / the Interactive Window."""
        fields = list(self.__dataclass_fields__)
        n = len(self)

        # column headers: field name, with its unit on a second line if any
        headers = ""
        for f in fields:
            unit = _unit_of(getattr(self, f))
            unit_html = (f"<br><span style='font-weight:normal;color:#888'>"
                         f"[{unit.to_string()}]</span>") if unit is not None else ""
            headers += f"<th style='text-align:right;padding:2px 8px'>{f}{unit_html}</th>"

        # rows: the first `max_rows` events, then an ellipsis row if truncated
        cols = {f: _values_of(getattr(self, f)) for f in fields}
        show = min(n, max_rows)
        rows = ""
        for i in range(show):
            cells = "".join(
                f"<td style='text-align:right;padding:2px 8px'>{_fmt(cols[f][i])}</td>"
                for f in fields)
            rows += f"<tr>{cells}</tr>"
        if n > show:
            rows += "<tr>" + "".join(
                "<td style='text-align:right;padding:2px 8px;color:#888'>⋮</td>"
                for _ in fields) + "</tr>"

        return (
            f"<div><b>ChannelData</b>: {n} events × {len(fields)} fields"
            f"<table style='border-collapse:collapse'>"
            f"<thead><tr>{headers}</tr></thead><tbody>{rows}</tbody></table></div>"
        )


def process_data(source, n_evts: int | None = None, **kwargs) -> ChannelData:
    """
    Process a single channel into a :class:`ChannelData`.

    ``source`` may be a path to a ``run.dat-chN`` file, or an already-loaded
    :class:`Waveforms` (processed in memory, no file read -- handy for
    re-deriving the table with different parameters; see :func:`reprocess`).

    Extra keyword arguments (``polarity``, ``cfd_fraction``, ``skip_initial``,
    ``base_guard``, ``base_width``, ``charge_pre``, ``charge_len``) are passed
    to the per-event processing; see :func:`_process`. Needs no run config.
    """
    w = source if isinstance(source, Waveforms) else read_waveforms(source, n_evts)
    return ChannelData(**_process(w.event_id, w.trigger_time, w.samples, **kwargs))


# ===========================================================================
# run directories
# ===========================================================================
def read_run_config(path: str) -> dict:
    """
    Parse a ``run.toml`` into a dict.  ``path`` may be the run.toml file itself
    or a directory containing it.  The ``channels`` table is re-keyed by int
    channel number (TOML gives string keys "0", "1", ...).

    Returns an empty dict if no ``run.toml`` is present (older, config-less
    datasets), so :func:`read_run` still works on them.
    """
    toml_path = os.path.join(path, "run.toml") if os.path.isdir(path) else path
    if not os.path.exists(toml_path):
        return {}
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

    - ``config``    : parsed ``run.toml`` (dict). Per-channel acquisition settings
      live under ``config["channels"][ch]``.
    - ``data``      : ``{channel_number: ChannelData}``.
    - ``waveforms`` : ``{channel_number: Waveforms}`` of raw waveforms, or
      ``None`` if they were not loaded (see ``read_run``'s ``load_waveforms``).
    - ``dir``       : the run directory this was read from (used by :func:`reprocess`).

    Access a channel with ``run[ch]`` or ``run.data[ch]``.
    """
    config: dict
    data: dict
    waveforms: dict | None = None
    dir: str | None = None

    def __getitem__(self, ch: int) -> ChannelData:
        return self.data[ch]

    def keys(self):
        return self.data.keys()

    def _summary_lines(self):
        """(label, [config lines], [(ch, n_events) ...]) shared by the reprs."""
        c = self.config
        lines = []
        bias = c.get("bias", {}).get("voltage_V")
        if bias is not None:
            lines.append(f"bias = {bias} V")
        run_time = c.get("acquisition", {}).get("run_time_s")
        if run_time is not None:
            lines.append(f"run time = {run_time} s")
        notes = c.get("notes")
        if notes:
            lines.append(f"notes = {notes}")
        chans_cfg = c.get("channels", {})
        if chans_cfg:
            thr = ", ".join(f"ch{ch}={chans_cfg[ch].get('trigger_threshold', '?')}"
                            for ch in sorted(chans_cfg))
            lines.append(f"thresholds: {thr}")
        counts = [(ch, len(self.data[ch])) for ch in sorted(self.data)]
        return c.get("label", "?"), lines, counts

    def __repr__(self):
        label, lines, counts = self._summary_lines()
        chans = ", ".join(f"ch{ch}={n} evts" for ch, n in counts)
        body = "".join(f"\n  {l}" for l in lines)
        wf = "" if self.waveforms is None else "\n  waveforms: loaded"
        return f"Run {label!r}{body}\n  data: {chans}{wf}"

    def _repr_html_(self):
        """Config + per-channel summary for Jupyter / the Interactive Window."""
        label, lines, counts = self._summary_lines()
        ts = self.config.get("timestamp", "")
        cfg_html = "".join(f"<li>{l}</li>" for l in lines)
        chan_html = "".join(f"<li>ch{ch} → {n} events</li>" for ch, n in counts)
        wf_html = "" if self.waveforms is None else (
            "<b>waveforms</b><ul style='margin:2px 0'>"
            + "".join(f"<li>ch{ch} → {len(self.waveforms[ch])} waveforms</li>"
                      for ch in sorted(self.waveforms)) + "</ul>")
        return (
            f"<div><b>Run</b> {label!r}"
            f"{f' <span style=\"color:#888\">({ts})</span>' if ts else ''}"
            f"<ul style='margin:2px 0'>{cfg_html}</ul>"
            f"<b>channels</b><ul style='margin:2px 0'>{chan_html}</ul>{wf_html}</div>"
        )


def read_run(dirpath: str, n_evts: int | None = None,
             load_waveforms: bool = False, **kwargs) -> Run:
    """
    Read & process every per-channel data file in a ``caen-run`` run directory.

    Returns a :class:`Run` whose ``config`` is the parsed ``run.toml`` (empty if
    absent) and whose ``data`` maps each channel number to its
    :class:`ChannelData`. Extra keyword arguments are forwarded to
    :func:`process_data` (e.g. ``polarity``, ``charge_len``).

    Set ``load_waveforms=True`` to also load each channel's raw waveforms into
    the returned run's ``waveforms`` field (a ``{ch: Waveforms}`` dict); by
    default they are not read and that field is ``None``.
    """
    config = read_run_config(dirpath)
    data = {}
    waveforms = {} if load_waveforms else None
    for fname in _run_data_files(config, dirpath):
        m = _CH_FILE_RE.search(fname)
        if m is None:
            continue
        ch = int(m.group(1))
        path = os.path.join(dirpath, fname)
        if load_waveforms:
            w = read_waveforms(path, n_evts)
            waveforms[ch] = w
            data[ch] = process_data(w, **kwargs)        # reuse the loaded waveforms
        else:
            data[ch] = process_data(path, n_evts=n_evts, **kwargs)
    return Run(config, data, waveforms, dirpath)


def reprocess(run: Run, **kwargs) -> Run:
    """
    Re-derive a run's per-channel tables with new processing parameters (e.g.
    ``reprocess(run, charge_len=300)``), returning a new :class:`Run`.

    If the run's raw ``waveforms`` were loaded
    (``read_run(..., load_waveforms=True)``) they are re-processed in memory with
    no file read; otherwise the data files are re-read from the run's ``dir``.
    """
    if run.waveforms is not None:
        data = {ch: process_data(w, **kwargs) for ch, w in run.waveforms.items()}
        return Run(run.config, data, run.waveforms, run.dir)
    if run.dir is not None:
        return read_run(run.dir, **kwargs)
    raise ValueError("cannot reprocess: this Run has neither loaded waveforms nor a source dir")
