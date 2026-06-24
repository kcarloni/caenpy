# caenpy

Read and process binary `.dat` waveform files from our CAEN digitizer (written by
`wavedump` / the `caen-run` acquisition wrapper) into tidy, unit-aware tables. This is a python port of [`CaenProcessing.jl`](https://github.com/Harvard-Neutrino/CaenProcessing.jl).

Editable install into your project's environment (so edits take effect immediately):
```bash
pip install -e /path/to/caenpy        # or  ".[notebooks]"  for the Jupyter extras
```

## Quick start

```python
import caenpy as cp

# process one channel's data file -> a table, one entry per event
d = cp.process_data("run.dat-ch0")

# or read a whole caen-run directory (all channels + metadata) at once
run = cp.read_run("path/to/run_dir")
run.config            # parsed run.toml (dict)
run[0]                # channel 0's table  (shorthand for run.data[0])
```

## Reading data

| Function | Returns | Notes |
|---|---|---|
| `read_waveforms(f_dat, n_evts=None)` | [`Waveforms`](#raw-waveforms) | raw ADC samples + per-event metadata, no processing |
| `process_data(f_dat, n_evts=None, **kw)` | table (one entry per event) | computes the quantities below |
| `read_run_config(path)` | `dict` | parse a `run.toml` (file *or* directory) |
| `read_run(dir, n_evts=None, load_waveforms=False, **kw)` | [`Run`](#read_run-and-the-run-object) | parse config + process every channel |

`n_evts` caps how many events are read (default: all).

## The processed event table

`process_data` returns a `ChannelData` (one entry per event) of high-level summary quantities, some with physical units, as described below. Access a field with `d.field`; physical-unit fields are [astropy](https://docs.astropy.org/en/stable/units/) Quantity arrays and the `_ADC` fields are plain NumPy arrays.

| Column | Unit | Description | Source |
|---|---|---|---|
| `event_id` | — | digitizer event counter | from header |
| `trigger_time` | s | trigger timestamp (overflow-corrected) | from header |
| `is_saturated` | — | `True` if any sample hit the ADC rail | from raw |
| `baseline` / `baseline_ADC` | mV / ADC | pre-pulse pedestal level | from processing |
| `baseline_rms` / `baseline_rms_ADC` | mV / ADC | noise RMS over the baseline window | from processing |
| `waveform_max` | mV | **baseline-subtracted** pulse height | from processing |
| `peak_ADC` | ADC | **absolute** ADC reading at the peak (pedestal *not* subtracted) | from raw |
| `waveform_max_time` | ns | time of the peak sample | from raw |
| `event_time_CFD` | ns | pulse-start time (constant-fraction discriminator) | from processing |
| `charge_integral` | pC | integrated charge over the pulse window | from processing |

**Raw vs. physical.** For convenience some amplitude quantities are provided in both
physical units and raw ADC counts. The `_ADC` fields are exactly the
pre-scaling values, so
```
physical == x_ADC * VOLTS_PER_ADC
```

holds for every `_ADC` pair (e.g. `baseline == baseline_ADC * VOLTS_PER_ADC`).

`peak_ADC` is deliberately *separate* from this rule: it is the literal ADC value
at the peak with the pedestal left in, so unlike `waveform_max` it is **not** just
the pulse height in ADC units. It's handy for saturation / DC-offset checks.

You can boolean-mask the whole table at once (`d[mask]`), or pull a single event as a `{field: value}` dict (`d[i]`):

```python
import astropy.units as u
coinc = (d0.waveform_max > 4*u.mV) & (d1.waveform_max > 4*u.mV)
d0[coinc].waveform_max     # peaks of the coincident events only
d0[7]                      # event 7, all fields
```

### Processing details

Most of the quantities above come straight from the data's header or the raw samples, but some quantities (in particular `waveform_max` and `charge_integral`) depend on the waveform's baseline, which itself requires first determining the onset of the pulse.

The pulse onset and the baseline/charge windows are found event-by-event *from the waveform itself*, as follows:

1. **Onset** — reported as `event_time_CFD`. A provisional pedestal (the median
   of the whole trace) is subtracted to estimate the peak height; the onset is
   the last pre-peak sample below `cfd_fraction` of that height (a
   constant-fraction discriminator).
2. **Baseline** — sets `baseline` / `baseline_ADC`, `baseline_rms` /
   `baseline_rms_ADC`, and hence `waveform_max` (the baseline-subtracted peak
   height). The pedestal is the mean over a `base_width`-sample window ending
   `base_guard` samples before the onset, kept clear of the first `skip_initial`
   samples (which can carry a digitizer settling transient); `baseline_rms` is
   the noise RMS over that same window.
3. **Charge** — sets `charge_integral`: the baseline-subtracted samples summed
   from `charge_pre` samples before the onset to `charge_len` samples after it.

The window sizes (in samples) are keyword arguments of the data loading functions, with the following defaults:

| Keyword | Default | Meaning |
|---|---|---|
| `cfd_fraction` | 0.2 | onset threshold, as a fraction of the peak height |
| `skip_initial` | 16 | samples excluded at the start of the record |
| `base_guard` | 8 | gap between the baseline window and the onset |
| `base_width` | 40 | width of the baseline window |
| `charge_pre` | 8 | charge integral starts this many samples before the onset |
| `charge_len` | 180 | length of the charge-integral window |
| `polarity` | `"POSITIVE"` | pulse direction (`"POSITIVE"` or `"NEGATIVE"`) |

No run configuration is required. Pass overrides as needed, e.g.:

```python
cp.process_data("run.dat-ch0", charge_len=220)     # one channel
cp.read_run("path/to/run_dir", charge_len=220)     # every channel in the run
```

## Raw waveforms

`read_waveforms` returns a `Waveforms`: one channel's raw ADC matrix together with each event's `event_id` and `trigger_time` (no pulse processing). Index it with `w[i]` to get a single event as a `Waveform`, which carries its own time axis.

| Access | Meaning |
|---|---|
| `len(w)` | number of events |
| `w.nsamples` | samples per event |
| `w.sample_times` | shared 0-based, unit-carrying time axis (`0, dt, 2dt, …`) |
| `w.samples` | the raw ADC matrix (`n_evts × n_samples`) |
| `w[i]` | event `i`, as a `Waveform` |

A `Waveform` bundles one event's samples with its time axis and provenance:

| Field | Meaning |
|---|---|
| `wf.sample_times` | sample times (ns), 0-based |
| `wf.samples` | raw ADC samples (a view into the parent matrix) |
| `wf.channel` / `wf.event_id` / `wf.trigger_time` | provenance |
| `wf.volts` | the samples converted to volts |

## `read_run` and the `Run` object

For data taken using the `caen-run` script from `caen-daq` (https://github.com/kcarloni/caen-daq), the `read_run` convenience function can be used to package together the processed data with its metadata:

```
Run 'bias31V_5min'
  bias = 31.0 V
  run time = 300 s
  thresholds: ch0=1200, ch1=1170
  data: ch0=467552 evts, ch1=467552 evts
```

(in Jupyter / the Interactive Window it also displays as a rich table.) The `Run` object has the following properties and accessors:

| Access | Meaning |
|---|---|
| `run.config` | parsed `run.toml` (`run.config["bias"]["voltage_V"]`, `run.config["channels"][ch]`, …) |
| `run.data` | `dict` — channel number → event table |
| `run[ch]` | shorthand for `run.data[ch]` |
| `run.keys()` | the available channel numbers |
| `run.waveforms` | `dict` of raw `Waveforms`, or `None` if not loaded |
| `run.dir` | the run directory this was read from |

### Loading waveforms

By default the raw waveforms are not loaded. Pass `load_waveforms=True` to also load them into `run.waveforms`; they then show up in the run's printout.

### Reprocessing

A suggested workflow is to load in some number of events, visually inspect the waveforms, and then reprocess the summary data tables with adjusted parameters to better match the properties of the waveforms themselves.

The function `reprocess(run, **kwargs)` satisfies this use case. It re-derives the event tables with new processing parameters, returning a new `Run`. If the waveforms were loaded it re-processes them in memory (no file read); otherwise it re-reads the data files from `run.dir`. This makes it cheap to load once and then explore parameter choices:

```python
run = cp.read_run("path/to/run_dir", load_waveforms=True)
run = cp.reprocess(run, charge_len=300)      # re-derive the tables, no re-read
```

## Digitizer constants

caenpy relies on some fixed properties of the CAEN digitizer:

| Constant | Value | Meaning |
|---|---|---|
| `VOLTS_PER_ADC` | 2 V / 2¹⁴ | ADC count → volts |
| `TIME_PER_SAMPLE` | 2 ns | sampling period |
| `TIME_PER_CLOCK_CYCLE` | 8 ns | trigger-timestamp clock (125 MHz) |
| `R_LOAD` | 50 Ω | load resistor (for charge integral) |

All four are importable from the package (`cp.VOLTS_PER_ADC`, …) as `astropy` Quantities, and are occasionally useful for converting raw quantities into physical units.
