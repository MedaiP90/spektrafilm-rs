# Python ↔ Rust parity harness

Tools that compare the Rust engine with the Python reference
[andreavolpato/spektrafilm](https://github.com/andreavolpato/spektrafilm),
commit `3bb2c2d` (version 0.3.4).

## One-time setup

Use Python 3.13. Put the Python repository and the virtual environment outside
this repository:

```bash
git clone https://github.com/andreavolpato/spektrafilm <reference>
git -C <reference> checkout 3bb2c2d
python3.13 -m venv <venv>
<venv>/bin/pip install --upgrade pip setuptools wheel
<venv>/bin/pip install --prefer-binary "numpy~=2.4" "scipy~=1.17" \
    "colour-science~=0.4.6" "scikit-image~=0.26" "matplotlib~=3.10" \
    "opt-einsum~=3.4.0" "numba~=0.64" "OpenImageIO~=3.1.11" "pyfftw~=0.15.0" \
    "rawpy~=0.26.1" "exiv2~=0.18.1" "lensfunpy~=1.18.0"
<venv>/bin/pip install --no-deps -e <reference>
```

`tests/reference/reference.txt` lists the exact package versions of the present
reference files.

## Automatic parity tests

`crates/spektrafilm-core/tests/parity.rs` runs with `cargo test --workspace`.
All values are levels of 255, on linear output.

| Test | Limit |
|---|---|
| CPU against Python, maximum | 0.05 |
| GPU against CPU, mean | 0.2 |
| GPU against CPU, maximum | 4 |

The CPU test renders 20 color films in sRGB, Display P3, and Adobe RGB. To run
it in f64 mode:

```bash
cargo test -p spektrafilm-core --features precision-f64 --test parity
```

The GPU test renders 3 films in sRGB. If no GPU is available, it prints a
`SKIPPED` message and passes. Set `SPEKTRAFILM_REQUIRE_GPU=1` in CI to make a
missing GPU a failure.

Two more GPU tests set halation or the DIR coupler blur to on, with the same
limits. They enlarge the test image 8 times and use a small film format, so that
the blurs are many pixels wide.

In the other tests, auto exposure, grain, halation, glare, the unsharp mask, and
all blurs are off. No test here compares halation with Python.
Thus these tests do not find an error in those effects.

## Scripts

- `make_reference.py <reference>`
  Makes the test image and all files in `tests/reference/`, with a fixed random
  seed. It stops if `<reference>` is not a clean copy of the commit above. The
  settings in `render` must stay the same as in `parity.rs`. Never make the
  reference files with the Rust engine.

- `spektra_compare.py <raw.dng> <out_dir> [film] [paper] [max_dim]`
  Decodes the RAW via rawpy → linear ACES2065-1, downsamples to
  `max_dim` (default 1500 px on the long edge) so Python doesn't OOM at
  full resolution, saves the downsampled image as a linear-float TIFF,
  and renders it through the Python pipeline. Prints the suggested Rust
  CLI invocation to render the same TIFF.

- `py_stages.py`
  Per-stage dump for 5 hard-coded test colors. Prints `raw`, `log_raw`,
  `film dens`, and `final RGB` after running through Python's
  SimulationPipeline. Pair with the `rs_stages` probe binary (kept in
  `/tmp/cmp/rs_stages.rs` during the diagnostic session) for a stage-by-
  stage comparison.

## Current findings (session ending 2026-05-23)

Tested on `IMG_8096.dng` downsampled to 1500 px, kodak_gold_200 +
fujifilm_crystal_archive_typeii, all effects off, AE off:

| Stage                                | Match status                  |
|--------------------------------------|-------------------------------|
| `build_rgb_to_adapted_xyz` matrix    | bit-identical to 7 decimals   |
| Hanatos2025 spectral upsampling       | bit-identical to 6 decimals   |
| log10 + film density curve interp    | bit-identical                 |
| Scan-film mode (skip print + scan)   | 1/255 quantization only       |
| Full chain with printing             | mean 5/255 drift, max 14/255  |

**Conclusion:** the drift is entirely in the **print stage** (between
the film density CMY output and the print density CMY output). The most
likely culprits are:

- `apply_database_neutral_print_filters` neutral filter values
- `compute_exposure_factor` print exposure normalization
- The spectral integration through the film dyes + enlarger illuminant
  + print sensitivities
- The print density curve interpolation

Verified the c/m/y neutral filter values match Python exactly:
`0.0 / 76.95409743164727 / 82.69937618751322` for kodak_gold_200 +
fujifilm_crystal_archive_typeii + TH-KG3.
