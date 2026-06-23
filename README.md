# caenpy

Read and process the binary `.dat` output of the CAEN digitizer.

This is a Python port of the lab's
[`CaenProcessing.jl`](https://github.com/Harvard-Neutrino/CaenProcessing.jl).
It keeps the same overall shape so analysis code reads almost identically
across the two languages.

## Install

Editable install into a project venv (so edits here take effect immediately,
like a `dev`'d Julia package):

```bash
pip install -e /path/to/python_packages/caenpy           # or ".[notebooks]"
```

Dependencies (declared in `pyproject.toml`): numpy, astropy (units),
matplotlib, scipy. The optional `[notebooks]` extra adds Jupyter/ipykernel.

## Usage

```python
import caenpy as cp
import astropy.units as u

run = cp.read_run(".../rundata/0622_stacked_half_length/7-inch_overlap_5min")
d0, d1 = run[0], run[1]

d0.waveform_max                  # peak heights, astropy Quantity array (mV)
d0.waveform_max.to_value(u.mV)   # ... as plain numbers, for plotting

# boolean-mask the whole per-event table at once
coinc = (d0.waveform_max > 4*u.mV) & (d1.waveform_max > 4*u.mV)
d0[coinc].waveform_max           # peaks of coincident events only
```

### API

- `read_run(dir, n_evts=None) -> Run` — parse `run.toml` and process every
  per-channel data file. `run[ch]` / `run.data[ch]` give each channel's data;
  `run.config` is the parsed metadata.
- `process_data(dat_file, n_evts=None) -> ChannelData` — process one
  `run.dat-chN` file.
- `read_waveforms(dat_file, n_evts=None) -> np.ndarray` — raw ADC samples,
  shape `(n_events, n_samples)`, no processing.
- `read_run_config(path) -> dict` — just the parsed `run.toml`.

Per-event `ChannelData` fields: `event_id`, `trigger_time` (s), `is_saturated`,
`baseline`/`baseline_ADC`, `baseline_rms`/`baseline_rms_ADC`, `waveform_max`
(mV), `peak_ADC`, `waveform_max_time` (ns), `event_time_CFD` (ns),
`charge_integral` (pC). Physical fields are `astropy` Quantity arrays; `_ADC`
fields are plain numpy arrays.

## Digitizer constants

`VOLTS_PER_ADC`, `TIME_PER_SAMPLE`, `TIME_PER_CLOCK_CYCLE`, `R_LOAD` are
exported, matching `CaenProcessing.jl`.

## Relationship to CaenProcessing.jl

Faithful port: same binary format parsing, the 32-bit trigger-timestamp
overflow correction, and the same baseline / constant-fraction-discriminator /
charge-integral windows. One intentional difference: when no CFD crossing is
found, `event_time_CFD` is `-1 sample` here vs `-2 samples` in the Julia
version (a 1-indexing artifact there); all real pulses agree exactly.
Processing is vectorized over events with numpy rather than looped.
