# spektrafilm-rs

> **This is a patched fork.** The original project is
> [turbasvin/spektrafilm-rs](https://github.com/turbasvin/spektrafilm-rs).
> This fork starts from version 0.1.2 (commit `9dd59b0`). It corrects color
> differences from the Python reference and adapts the engine for use as a
> library in Inverso. See [Fork changes](#fork-changes) for the list.
> It is not an official release of the original project.

![banner](docs/card.jpg)

A Rust port of [andreavolpato/spektrafilm](https://github.com/andreavolpato/spektrafilm) — a spectral simulator for analogue colour film and the print-and-scan chain.

The same spectral integration the original Python project does (RGB → film dye density → enlarger illuminant → print paper → scanner RGB), reimplemented in Rust with a GPU preview and a CPU export. The goal of the original port was bit-identical output to the Python reference at f64 precision. This fork does not promise an exact match. Its tests keep the CPU output within 0.05 levels of 255 of the reference (see [Parity](#parity)).

---

## Fork changes

Base: [turbasvin/spektrafilm-rs](https://github.com/turbasvin/spektrafilm-rs) version 0.1.2, commit `9dd59b0`.
Python reference: [andreavolpato/spektrafilm](https://github.com/andreavolpato/spektrafilm) version 0.3.4, commit `3bb2c2d`.

[CHANGELOG.md](CHANGELOG.md) has the changes of each version, and the full list of changes that can break a caller.

- **Licenses.** The license identifier of the crates is now `GPL-3.0-only`. The CC BY-SA 4.0 license of the film and paper profiles is now in `data/`.
- **Rust version.** The minimum Rust version is now 1.88.
- **No OpenBLAS on Linux.** The Linux build no longer downloads and compiles OpenBLAS. The CPU path uses the same pure Rust loop as the Windows build. macOS still uses Accelerate.
- **Provia and Velvia.** Fujifilm Provia 100F and Velvia 100 now use their own DIR coupler values, as in the Python reference. Before, they used the general slide film values.
- **No glare on direct film scans.** Viewing glare now applies only to prints, as in the Python reference. Before, it made the deep shadows of film scans too bright.
- **Tungsten and projector light sources.** Kodak Vision3 200T and 500T now use tungsten light for the exposure. Prints on Kodak 2383 and 2393 now use the cinema projector light for viewing. Before, the port used daylight, and the tungsten films had a strong blue cast.
- **Unknown light sources.** An unknown light source name is now an error. `Pipeline::with_params` now returns a `Result`, as `Pipeline::new_with_spectral` does.
- **Display P3 and Adobe RGB output.** `io.output_color_space` now accepts `Display P3` and `Adobe RGB (1998)`, also with gamut compression. Set `io.output_cctf_encoding` to `false` for these spaces and encode the image yourself, because the pipeline has only the sRGB curve. The GPU also makes these images.
- **Unknown color spaces.** An unknown input or output color space name is now an error. Before, the port used ProPhoto RGB for the input and the sRGB matrix for the output, and gave no message.
- **ProPhoto RGB input.** The ProPhoto RGB input matrix now has the same values as the Python reference. The colors of ProPhoto RGB images change a little.
- **Display P3 and Adobe RGB input.** `io.input_color_space` now accepts `Display P3` and `Adobe RGB (1998)`. The input must be linear.
- **Read-only pipeline fields.** The `film`, `print`, and `params` fields of `Pipeline` are now methods. Use `Pipeline::with_params` to change the parameters.
- **Command line errors.** The command line tool now stops with an error if it cannot build the pipeline. Before, it rendered with a simplified path and default parameters.
- **wgpu 27.** The GPU backend and the GUI now use wgpu 27 (before, wgpu 24).
- **GPU on DirectX 12.** The fast GPU render now works on Windows with DirectX 12. Before, the shaders used more invocations for each workgroup than wgpu permits there. Vulkan and Metal do not change.
- **GPU failures.** After a GPU failure, the wgpu backend writes a warning and finishes the render on the CPU. Before, the render stopped with a panic.
- **Halation and DIR coupler blur on the GPU.** The wgpu backend now uses the same blur filters as the CPU, with a width for each channel. In tests with hard color edges, the maximum difference from the CPU is now less than 0.01 levels of 255 (before, 108 with halation on). The render takes about 25 ms more at 1536x1152 on a GeForce GTX 1650, and about the same time at 3072x2304. A coupler `diffusion_size_um` of 0 now also disables the tail of the blur on the GPU, as on the CPU.
- **GPU device of the application.** `WgpuBackend::from_device` uses a wgpu device that the application opened. It returns an error if a device limit is too low, and an image that is too large for the device goes to the CPU. The application must give the GPU errors to `WgpuBackend::error_reporter`.
- **Data in the binary.** The new Cargo feature `embedded-data` of `spektrafilm-core` puts the profiles, the neutral filter database, and the default spectral table in the binary (about 12.5 MB). Use `EmbeddedSource` with `Pipeline::new_with_source`. The `arctic2026alpha02` method still needs the data folder. The profiles have the license CC BY-SA 4.0, so your application must show this license and the credit to Andrea Volpato.
- **Profile list and output path.** `list_profiles` lists all films and papers. `ProfileInfo::output_path` tells if a film needs a print, and on which stock, or a direct scan.
- **Library functions.** Some public functions of the lower-level modules have new parameters, now return a `Result`, or do not exist any more. The changelog lists them.
- **LUT export.** `export-lut` now uses the same calibration as a render. Before, its colors were wrong, so make your old LUT files again.
- **CUDA corrections.** The CUDA backend no longer reads after the end of a table, keeps the values that the gamut compression needs, and does not panic if a CUDA library is missing. These corrections were compiled, but not tested on a CUDA device.
- **Image files in the GUI.** The GUI now loads and saves images with the same code as the command line tool. Some pixels of a saved image change by one level. **Save…** can also write JPEG, and the file dialog shows all supported RAW formats. An unknown file extension is now an error. Before, the GUI saved such a file as PNG.
- **Ignored parameters.** The engine accepts some parameters that it does not use, for example `settings.preview_mode`. It now logs one warning with their names if their value is not the default.
- **Unknown setting names.** An unknown metering method, diffusion filter family, or gamut compression algorithm in a parameter file is now an error that shows the permitted names. Before, the engine used 0 EV or disabled the filter or the compression.
- **Error messages.** The library functions give typed errors in place of text. The command line tool and the GUI show an error with all its causes. Before, the GUI did not show the cause when an image file could not be loaded or saved.
- **CPU speed.** On Linux and Windows, the CPU path uses a faster function for powers of 10. A render with the default parameters is faster, but a render with the enlarger and scanner tables is a little slower (see [Performance](#performance)). The last bits of the result can differ from the Python reference, but the limits of the parity tests did not change.
- **Tests.** New tests compare 20 color films with the Python reference, and the GPU with the CPU. They run on GitHub for Linux, Windows, and macOS.

### Use as a library

Use the tag, not a branch name, because a branch can change:

```toml
[dependencies]
spektrafilm-core = { git = "https://github.com/MedaiP90/spektrafilm-rs", tag = "v0.2.0-inverso.1" }
```

To put the data in the binary, add `features = ["embedded-data"]`. The fork publishes only the tag. It does not publish packages or programs.

### Known limits

- **Halation and coupler blur on CUDA.** The CUDA backend still uses one Gaussian for the blur tails, and the mean blur width of the three channels for halation. The wgpu backend had the same calculation before its correction. With halation on, a 1024x768 test image with hard color edges had a mean difference of 0.9 levels of 255 from the CPU, and a maximum of 108. The CUDA result itself is not measured. Use wgpu or the CPU for an exact image.
- **Black-and-white stocks.** Kodak Tri-X, Double-X, and 2302 are not compared with the Python reference. A direct scan of Tri-X makes a mid-gray brighter than the other films do (about 195 and 116 of 255).
- **Effects.** Grain, halation, and glare are not compared with the Python reference. The comparison tests set these effects to off.

## What it does

- **Spectral pipeline.** Hanatos2025 RGB→raw spectral upsampling, full 81-wavelength film/print/scanner spectral integration, density-curve interpolation, halation, DIR couplers, grain (bit-exact numpy `MT19937` port), glare, output CCTF encoding.
- **Live interactive preview** on the GPU (wgpu / Metal on macOS) — slider drags update at 60 fps on a 6 MP working image.
- **Reference-quality export** on the CPU at f64 — the tests compare it with the Python reference, without the random effects and blurs (see [Parity](#parity)).
- **Decoupled preview + export.** GUI uses f32 GPU for iteration, then shells out to the f64 CPU binary for the final write. The export runs in a worker thread with a cancel button and proper child-process lifecycle.
- **Profiles bundled.** 30+ film and paper profiles in `data/profiles/` — Kodak Gold/Portra/Ektar, Fuji Velvia/Provia, Kodak Endura papers, Fuji Crystal Archive papers.

## Build

Requires Rust stable (≥ 1.88) and the standard system toolchain.

```bash
git clone https://github.com/MedaiP90/spektrafilm-rs.git && cd spektrafilm-rs

# GUI (wgpu/Metal preview, eframe)
cargo build --release -p spektrafilm-gui

# f32 CLI — fast batch processor, defaults to GPU backend
cargo build --release -p spektrafilm-cli

# f32 CLI with experimental native CUDA backend option
cargo build --release -p spektrafilm-cli --features spektrafilm-gpu/cuda-backend

# f64 CLI — reference precision (CPU only; WGSL has no f64)
cargo build --release --features precision-f64 -p spektrafilm-cli --bin spektrafilm-f64

# Helper used by the GUI's Export button — same RAW decode as the CLI
cargo build --release -p spektrafilm-cli --bin decode_raw_gui
```

The GUI auto-detects the f64 binary via `$SPEKTRAFILM_F64_CLI`, then `spektrafilm-f64` next to its own executable, then on `PATH`, then `target/release/spektrafilm-f64`.

Windows builds use the WGSL/wgpu backend by default. On macOS, the CPU path uses the Accelerate framework, which is part of the system. On Linux and Windows, the CPU path uses a pure Rust loop, so the build needs no native BLAS library.

WGSL is the default GPU backend and can be selected explicitly with `SPEKTRAFILM_BACKEND=wgpu`. An experimental native CUDA backend can be built with `--features spektrafilm-gpu/cuda-backend` and selected with `SPEKTRAFILM_BACKEND=cuda`. It uses CUDA 12 driver/NVRTC bindings through dynamic loading, so the NVIDIA driver and NVRTC runtime DLLs must be available. Set `SPEKTRAFILM_CUDA_DEVICE=1` (or another zero-based index) to pick a non-default CUDA device. Both GPU paths have a resident preview implementation: front pass, highlight boost, camera diffusion, camera lens blur, halation, DIR couplers, grain, density curves, enlarger diffusion, print/scan spectral reductions, glare, output gamut compression, scanner lens blur, unsharp, and one readback.

## Usage

### GUI

```bash
./target/release/spektrafilm-gui [optional/path/to/image.orf]
```

- **Open…** — load a TIFF, PNG, or camera RAW (DNG/CR2/CR3/NEF/ARW/ORF/RW2/etc., decoded via [`rawler`](https://github.com/dnglab/dnglab)).
- **Sliders** — exposure, film format, halation, DIR couplers, grain, glare, scanner, enlarger, output. All live-updating against the GPU preview.
- **Profiles** — film stock and print paper combo boxes; picking a film auto-selects its paired paper (`target_print` in the profile).
- **Zoom** — scroll wheel or trackpad pinch over the preview (cursor-anchored), click-drag to pan, double-click to reset.
- **Export…** — re-runs the pipeline at f64 precision on the CPU and writes a PNG/TIFF/JPEG. Status bar shows elapsed time; **Cancel** kills the child cleanly. Closing the GUI mid-export also kills the child (no orphans).
- **Save…** — write the f32 GPU preview directly (instant, less precise).

### CLI

```bash
# f32 GPU (fast)
./target/release/spektrafilm process input.ORF -o out.png \
    --film kodak_gold_200 --paper kodak_portra_endura --data-dir data

# f32 native CUDA, when built with spektrafilm-gpu/cuda-backend
SPEKTRAFILM_BACKEND=cuda \
    ./target/release/spektrafilm process input.ORF -o out.png \
    --film kodak_gold_200 --paper kodak_portra_endura --data-dir data

# f64 CPU (reference)
SPEKTRAFILM_BACKEND=cpu \
    ./target/release/spektrafilm-f64 process input.ORF -o out.png \
    --film kodak_gold_200 --paper kodak_portra_endura --data-dir data

# Override any params via JSON (matches RuntimeParams struct)
... --params my_params.json

# Export a 3D LUT (.cube)
./target/release/spektrafilm export-lut --film kodak_portra_400 -o portra.cube --data-dir data

# List available film + paper profiles
./target/release/spektrafilm list-profiles --data-dir data
```

## Parity

The tests of this fork compare 20 color films with Python `spektrafilm` v0.3.4 on linear output, without random effects and blurs. The maximum permitted difference is 0.05 levels of 255 on the CPU. [scripts/parity/README.md](scripts/parity/README.md) has all limits.

The numbers in this table are measurements of the original project, not of this fork.

Verified against the upstream Python `spektrafilm` v0.3.2 reference on the bare-chain (no stochastic FX):

| Stage | Max diff | Mean diff | Identical pixels |
|---|---|---|---|
| `log_raw` (post-Hanatos + log10) | **8.9 × 10⁻¹⁵** (one f64 ULP) | 3.4 × 10⁻¹⁶ | — |
| Film density CMY | **1.1 × 10⁻¹⁵** | 1.7 × 10⁻¹⁶ | — |
| Print density CMY | **3.1 × 10⁻¹⁵** | 3.0 × 10⁻¹⁶ | — |
| Final PNG (8-bit) | **1 / 255** | 0.00004 / 255 | **99.9962 %** |

With grain on, the binomial sampler's rejection step is sensitive to upstream ULP shifts and the rendered grain texture diverges per pixel — this is by design (matches numpy's behaviour) and produces the same average tone with a different grain pattern.

The LUT path (`use_enlarger_lut` + `use_scanner_lut`, the typical export config) uses a port of Python's PCHIP 3D interpolation (`crates/spektrafilm-math/src/pchip3d.rs` ↔ `spektrafilm/utils/fast_interp_lut.py`). The original project measured the same parity numbers with and without the LUTs.

## Performance

This fork on the CPU: median of 5 renders of a 3000x2000 image with Kodak Portra 400, on Linux with a Core i7-10710U (12 threads) and the f32 build.

| Parameters | 0.1.2-inverso.1 | 0.2.0-inverso.1 |
|---|---|---|
| Default | 7.8 s | 6.9 s |
| `use_enlarger_lut` and `use_scanner_lut` on | 3.4 s | 3.6 s |

All other numbers in this section are measurements of the original project, not of this fork.

f64 CPU export on a 16 MP Olympus ORF (kodak_gold_200 → kodak_portra_endura, full FX):

| | Wall time | Notes |
|---|---|---|
| Python reference (numpy + numba) | 22 s | LUT enabled, default config |
| **spektrafilm-rs (f64 CPU)** | **14 s** | **35 % faster than Python** |

What gets it there:

- **PCHIP LUTs** for the spectral integrations (enlarger + scanner) — same approximation Python uses, same accuracy budget.
- **`vForce vvpow`** (macOS only) for `10^x` on the spectral chain — Accelerate's SIMD pow, bit-identical to libm `pow(10, x)`.
- **Accelerate BLAS dgemm** (macOS only) for the spectral reductions — a single `cblas_dgemm` per contraction, parallelised internally by Accelerate. (It is not safe to call concurrently from multiple threads, so the matmul is never split across rayon.)
- **Parallelised hot per-pixel loops** in the printing and scanning post-stages.

GPU preview path uses wgpu compute shaders (`crates/spektrafilm-shaders/wgsl/`). All shaders are f32 (WGSL has no f64); the GPU path drives the live preview while the export reaches for f64 CPU. End-to-end preview render: ~250 ms at 6 MP, ~700 ms at 16 MP on Apple Silicon.

## Layout

```
crates/
  spektrafilm-math/    f64 reference math (spectral, interp, PCHIP, RNG, matrix multiplication, vForce bindings)
  spektrafilm-model/   stochastic + physical models (grain, halation, DIR couplers, glare)
  spektrafilm-core/    pipeline orchestration, profiles, stage definitions
  spektrafilm-gpu/     ComputeBackend trait + CPU (rayon, plus Accelerate on macOS) and wgpu backends
  spektrafilm-shaders/ WGSL compute shaders
  spektrafilm-image-io/ RAW decoding, image load and save for the CLI and the GUI
  spektrafilm-cli/     `spektrafilm` (process, list-profiles, export-lut) + `decode_raw_gui`
  spektrafilm-gui/     egui/eframe preview (wgpu renderer, Metal-backed on macOS)
data/
  profiles/            film + paper JSON profiles (spectral sensitivities, density curves, etc.)
  luts/                Hanatos2025 spectral basis + standard observer CMFs (.npy)
  filters/             neutral-print enlarger filter database
scripts/parity/        Python ↔ Rust comparison harness (spektra_compare.py, etc.)
tests/reference/       renders of the Python reference for the parity tests
```

## Credits

The Rust port is the work of [turbasvin](https://github.com/turbasvin) — [turbasvin/spektrafilm-rs](https://github.com/turbasvin/spektrafilm-rs). This fork is based on that project.

Original Python implementation by Andrea Volpato — [andreavolpato/spektrafilm](https://github.com/andreavolpato/spektrafilm). All spectral data, film/paper profiles, and pipeline architecture come from there. This port owes its existence to Andrea and its work.

The spectral-upsampling LUT (`hanatos2025_*`) is named after [Johannes Hanatos](https://github.com/hanatos), author of [vkdt](https://github.com/hanatos/vkdt), who provided the upstream Python project with the LUT files and sample code that drive the RGB → spectrum step.

PCHIP 3D LUT, MT19937 binomial sampler, and CIE 1931 observer constants are ported from numpy / scipy / scikit-image / colour-science.

Claude code for being this awesome.

## License

- **Code:** `GPL-3.0-only`. See [LICENSE](LICENSE) for the full text.
- **Film and paper profiles in `data/`:** CC BY-SA 4.0, by Andrea Volpato. See [data/SPEKTRAFILM_LICENSE.txt](data/SPEKTRAFILM_LICENSE.txt) for the full text.
