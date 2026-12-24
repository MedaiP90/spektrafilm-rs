# Changelog

This file lists the changes of this fork. The fork starts from
[turbasvin/spektrafilm-rs](https://github.com/turbasvin/spektrafilm-rs)
version 0.1.2, commit `9dd59b0`.

## 0.2.0-inverso.1

The Python reference did not change since version 0.1.2-inverso.1.

### Changes that can break a caller

- `measure_autoexposure_ev` takes the enum `AutoExposureMethod` in place of `&str`:

  ```rust
  use spektrafilm_core::params::AutoExposureMethod;

  let ev = measure_autoexposure_ev(&image, &metering_matrix(color_space), AutoExposureMethod::CenterWeighted);
  ```

- The functions that gave a `String` as the error now give an enum: `spektrafilm_core::Error` or `spektrafilm_math::Error`. The enums are `#[non_exhaustive]`, so a `match` needs a `_` arm. These functions changed:
  - `Pipeline::new_with_source`, `Pipeline::new_with_spectral`, and `Pipeline::with_params`
  - `InputGamutCompress::build`, `enlarger_filtered_illuminant_f64`, `compute_preflash_raw`, and `morph_density_curves`
  - `load_spectra_lut_from` and `load_arctic2026alpha02_lut_from`
  - `find_color_space` and `find_illuminant`, which give `spektrafilm_math::Error`

  Example for a caller:

  ```rust
  #[derive(Debug, thiserror::Error)]
  pub enum PrintError {
      #[error("film simulation failed")]
      Engine(#[from] spektrafilm_core::Error),
  }

  let pipeline = Pipeline::new_with_source(film, print, params, &EmbeddedSource)?;
  ```

- `spektrafilm_core::Error` replaces `ProfileError` and `DataError`. `spektrafilm_math::Error` replaces `NpyError`. This changes `load_profile`, `load_profile_by_name`, `load_profile_from`, `list_profiles`, `ListedProfile::info`, the trait `DataSource`, and `load_npy_f32`. A custom `DataSource` must return `Error::ReadData`:

  | Before | Now |
  |---|---|
  | `DataError { path, source }`, `ProfileError::Io(path, source)` | `Error::ReadData { path, source }` |
  | `ProfileError::Parse(path, source)` | `Error::ParseProfile { path, source }` |
  | `ProfileError::Validation(reason)` | `Error::InvalidProfile { reason }` |
  | `NpyError::Io(source)` | `Error::ReadNpy { source }` |
  | `NpyError::BadMagic` | `Error::NotNpy` |
  | `NpyError::Parse(reason)` | `Error::InvalidNpy { reason }` |

- The text of an error does not contain the text of its source any more. Thus `load_profile_from(...)` with `error.to_string()` gives the path of the file, but not the reason. To show the full reason, follow `std::error::Error::source`, or use `format!("{:#}", anyhow::Error::from(error))`.
- These fields of `RuntimeParams` are enums in place of strings. The enums are in `spektrafilm_core::params`. Each enum has the constant `ALL` for menus, and `to_string` gives the name in the parameter files.

  | Field | Enum |
  |---|---|
  | `camera.auto_exposure_method` | `AutoExposureMethod` |
  | `camera.diffusion_filter.filter_family`, `enlarger.diffusion_filter.filter_family` | `DiffusionFilterFamily` |
  | `settings.rgb_to_raw_method` | `RgbToRawMethod` |
  | `io.input_gamut_compress.algorithm` | `InputGamutAlgorithm` |
  | `io.output_gamut_compress.algorithm` | `OutputGamutAlgorithm` |

  ```rust
  use spektrafilm_core::params::{OutputGamutAlgorithm, RuntimeParams};

  let mut params = RuntimeParams::default();
  params.io.output_gamut_compress.algorithm = OutputGamutAlgorithm::Oklch;
  ```

- The names in the JSON parameter files did not change. But an unknown name in one of these fields is now an error when the file loads. The error shows the name and the permitted names. Before, an unknown metering method gave 0 EV, an unknown filter family disabled the diffusion filter, and an unknown output gamut algorithm (also `jzazbz`, which this port does not have) disabled the compression.
- `InputGamutCompress::build` takes `InputGamutAlgorithm` in place of `&str`.
- `diffusion::DiffusionFilter` has no lifetime parameter any more, and its field `family` is a `DiffusionFilterFamily`.
- `HalationGpuParams`: `scatter_core_px`, `scatter_tail_px`, and `halation_first_sigma_px` now have one value for each channel. The fields `halation_amount` and `halation_strength_avg` do not exist any more, because no backend used them.
- `GamutGpuParams` has two new fields, `rgb_to_xyz` and `xyz_to_rgb`, with the matrices of the output color space.
- These items had no production use and do not exist any more:
  - `spektrafilm-gpu`: the type `Lut3D` and the `ComputeBackend` methods `colorspace_convert`, `cctf_encode_srgb`, `cctf_decode_srgb`, `table_lookup`, and `lut3d_interp`. A custom backend must remove these methods.
  - `spektrafilm-model`: the modules `emulsion` and `illuminants` with all their functions (no replacement), `glare::add_glare` (use `add_glare_with_amount`), `density_curves::interpolate_density`, and `density_curves::interpolate_exposure_to_density` (use `interpolate_exposure_to_density_f64`).
  - `spektrafilm-math`:
    - the module `stats` with all its functions (no replacement)
    - `lut::trilinear_3d` and `lut::bicubic_2d` (use `bicubic_2d_f64`)
    - `interp::{interp_uniform, interp_uniform_3ch, fast_interp_image, fast_interp_image_perchannel}` (use the `_f64` versions of the image functions)
    - `colorspace::{CAT02_FORWARD, CAT02_INVERSE, SRGB_WHITE_XY, rgb_to_rgb_matrix, mat3_mul, xy_to_xyz}` (use `xy_to_xyz_f64`)
    - `spectral::{xyz_to_xy, rgb_to_tc_b, hanatos2025_rgb_to_raw_with_matrix}` (use `xyz_to_xy_f64` and `hanatos2025_rgb_to_raw`)
    - `ImageBuf::{par_pixels, par_rows, par_rows_mut}`, `numpy_rng::GaussRng::from_mt`, and `precision::{ONE, pow10}`
  - `spektrafilm-core`:
    - `data::{LOG_EXPOSURE_MIN, LOG_EXPOSURE_MAX, LOG_EXPOSURE_LEN}`
    - `enlarger::{enlarger_filtered_illuminant, ILLUMINANT_TH_KG3_DEFAULT_FILTERS}` (use the `_f64` versions)
    - `Profile::{is_film, is_printing, log_sensitivity_f32}` and `Pipeline::print_illuminant_slice`
    - `spectral_service::{load_spectra_lut, load_arctic2026alpha02_lut}` (use the versions with the `_from` ending) and `spectral_service::compute_midgray_normalization`
    - `stages::filming::process` (use `expose` and `develop`), `stages::printing::process` (use `process_with_calibration`), and `stages::scanning::process` (use `scan`)
- These duplicate items do not exist any more:
  - `spektrafilm-core`: `mallett::apply` (use `spektrafilm_math::matrix::matrix_vector_product`)
  - `spektrafilm-math`: `colorspace::chromatic_adaptation_matrix` and `spectral::illuminant_xyz` (use the `_f64` versions)
- `diffusion::apply_halation_um` and `couplers::compute_exposure_correction` do not have the argument `backend` any more, because they did not use it.
- `lut::bicubic_2d_f64` returns `[f64; 3]` in place of a `Vec`. The argument `channels` does not exist any more, because the table always has 3 channels.
- `Pipeline::new` does not exist any more, because it skipped the spectral upsampling and the print calibration. Use `Pipeline::new_with_spectral` or `Pipeline::new_with_source`.
- `couplers::compute_curves_before_dir` is private now. Use `couplers::prepare_dir_couplers`, which returns the new struct `PreparedDirCouplers`.
- These functions take a struct in place of a long list of arguments:
  - The `ComputeBackend` methods `print_spectral` and `scan_spectral`, and `cpu_backend::{print_spectral_cpu, scan_spectral_cpu}`, take `PrintExposure` and `SpectralScan`. A custom backend that has these methods must change them.
  - `stages::printing::{expose_calibrated, process_with_calibration}` take `PrintInputs`.
  - `diffusion::apply_halation_um` takes `Halation`, and `grain::apply_grain_to_density` takes `Grain`. `HalationParams::to_model` and `GrainParams::to_model` make them.
  - `couplers::apply_density_correction` takes `DensityCorrection`, and `couplers::compute_exposure_correction` takes `CouplerDiffusion`.
- Some public functions with the same work are now one function:

  | Before | Now |
  |---|---|
  | `density_curves::normalize_density_curves_f64` | `density_curves::normalize_density_curves`, for `f32` and `f64` |
  | `density_curves::max_density_f64` | `density_curves::max_density`, for `f32` and `f64` |

- `export-lut` accepts only a `--size` from 2 to 256.
- **Save…** in the GUI gives an error for an unknown file extension. Before, it wrote a PNG file.

### Changes in the image

- `export-lut` made LUTs with wrong colors, because it did not use the spectral upsampling and the print calibration. For example, the gray points of a Kodak Portra 400 LUT were too dark and green. The LUTs now use the same calibration as a render. Glare, lens blur, and the unsharp mask are off, because a LUT maps each color alone. Make your old LUT files again.
- The GUI now rounds the pixel values of a saved image as the command line tool does: a tie goes to the even number. Some pixels change by one level.
- On Linux and Windows, the CPU path uses a faster function for powers of 10. The last bits of the result can change. macOS still uses Accelerate.

### Speed

The CPU path is faster with the default parameters, but a little slower with the enlarger and scanner tables. These are the median times of 5 renders of a 3000x2000 image with Kodak Portra 400, on Linux with a Core i7-10710U (12 threads) and the f32 build:

| Parameters | 0.1.2-inverso.1 | 0.2.0-inverso.1 |
|---|---|---|
| Default | 7.8 s | 6.9 s |
| `use_enlarger_lut` and `use_scanner_lut` on | 3.4 s | 3.6 s |

The printing and scanning stages are faster. The film exposure stage needs about 0.12 s more, and the DIR couplers need about 0.06 s more.

### Added

- The crate `spektrafilm-image-io` loads RAW, TIFF, and PNG files, and saves TIFF, PNG, and JPEG files. The command line tool and the GUI use it.
- **Save…** in the GUI can write JPEG files.
- `RuntimeParams::ignored_non_default_names` lists the parameters that the engine ignores and whose value is not the default. The engine logs one warning with these names when it builds a pipeline. `Pipeline::with_params` does not log it.
- `WgpuBackend::from_device` uses the wgpu device of the application. Its documentation lists the necessary limits.
- `WgpuBackend::error_reporter` returns a `GpuErrorReporter`. The application calls it from its own GPU error handlers, so that the backend can continue on the CPU after a failure.
- `GpuError::LimitTooLow` gives the limit name, the necessary value, and the present value.
- The GPU backends now make Display P3 and Adobe RGB images with the gamut compression methods `cam16ucs`, `oklch`, and `oklrab`. Before, the CPU made them. A 24 megapixel render on a GeForce GTX 1650 with wgpu now takes about 1.5 s (before, about 17 s).

### Fixed

- Halation on the wgpu backend now agrees with the CPU. Before, it used one Gaussian for the scatter tail (the CPU uses a sum of three), the mean blur width of the three channels, and a different filter for large blurs.
- The DIR coupler blur on the wgpu backend now also uses the sum of three Gaussians for its tail.
- A coupler `diffusion_size_um` of 0 now also disables the tail of the blur on the GPU backends, as on the CPU.
- `interp_1d` gives NaN for a NaN input. Before, it panicked. A caller does not need a change.
- The CUDA backend no longer reads after the end of a table. If the length of a table or of the image data is incorrect, the backend logs a warning and the CPU does the work.
- The CUDA backend keeps the values outside 0 to 1 when the output gamut compression is on. Before, it cut them off before the compression.
- If the CUDA or NVRTC library is not installed, the engine uses a different backend. Before, it panicked.
- A density curve gamma of 0 on the CUDA backend now keeps the shape of the curves, as on the wgpu backend.

The CUDA corrections were compiled, but not tested on a CUDA device.

### Known limits

See [Known limits](README.md#known-limits) in the README.

## 0.1.2-inverso.1

The Python reference is
[andreavolpato/spektrafilm](https://github.com/andreavolpato/spektrafilm)
version 0.3.4, commit `3bb2c2d`.

### Changes that can break a caller

**Pipeline**

- `Pipeline::new` and `Pipeline::with_params` now return a `Result`.
- The fields `film`, `print`, and `params` of `Pipeline` are now methods. Use `Pipeline::with_params` to change the parameters.
- An unknown light source or color space name is now an error. Before, the engine used a different light source or color space and gave no message.

**Command line tool**

- The tool now stops with an error if it cannot build the pipeline, for example if the spectral table is missing. Before, `process` wrote a warning and rendered with a simplified path and default parameters.

**Lower-level functions**

- These functions now return a `Result`:
  - `enlarger_filtered_illuminant`, `enlarger_filtered_illuminant_f64`, and `compute_preflash_raw`
  - `stages::filming::process` and `stages::printing::process`
  - `gaussian_blur_gpu`, `gaussian_blur_multi_gpu`, and `run_film_chain` of `WgpuBackend`
- These functions now take one structure with the inputs:
  - `ColorReference::compute` takes `ColorReferenceInputs`.
  - `stages::filming::expose` takes `ExposeInputs`.
  - `stages::scanning::scan` and `stages::scanning::process` take `ScanInputs`.
- Functions that took the name of a color space now take the `ColorSpace` enum. This includes one method of the `ComputeBackend` trait, so a custom backend must change. Use `find_color_space` to get the value from a name.
- `find_illuminant` replaces `select_illuminant_f64`.
- `ColorSpace` replaces `colorspace_to_xyz`, `colorspace_white_xyz`, and their `_f64` versions. `metering_matrix` replaces `input_colorspace_to_xyz`.

**Build**

- The minimum Rust version is now 1.88 (before, 1.85).
- The GPU backend and the GUI now use wgpu 27 (before, wgpu 24).

### Changes in the image

- Fujifilm Provia 100F and Velvia 100 now use their own DIR coupler values. Before, they used the general slide film values.
- Direct film scans no longer get viewing glare. Before, the glare made the deep shadows too bright. Prints do not change.
- Kodak Vision3 200T and 500T now use tungsten light for the exposure. Before, they used daylight and had a strong blue cast.
- Prints on Kodak 2383 and 2393 now use the cinema projector light for viewing.
- The ProPhoto RGB input matrix now has the same values as the Python reference. The colors of ProPhoto RGB images change a little.

### Added

- `Display P3` and `Adobe RGB (1998)` for the output, also with gamut compression. Set `io.output_cctf_encoding` to `false` and encode the image yourself, because the pipeline has only the sRGB curve.
- `Display P3` and `Adobe RGB (1998)` for the input. The input must be linear.
- The Cargo feature `embedded-data` of `spektrafilm-core`. It puts the profiles, the neutral filter database, and the default spectral table in the binary (about 12.5 MB). Use `EmbeddedSource` with `Pipeline::new_with_source`. The `arctic2026alpha02` method still needs the data folder. The profiles have the license CC BY-SA 4.0, so your application must show this license and the credit to Andrea Volpato.
- `list_profiles` lists all films and papers. `ProfileInfo::output_path` tells if a film needs a print, and on which stock, or a direct scan.
- Tests that compare 20 color films with the Python reference, and the GPU with the CPU. They run on GitHub for Linux, Windows, and macOS.

### Fixed

- After a GPU failure, the wgpu backend writes a warning and finishes the render on the CPU. Before, the render stopped with a panic.
- The fast GPU render now works on Windows with DirectX 12. Before, the shaders used more invocations for each workgroup than wgpu permits there.

### Build and licenses

- The Linux build no longer downloads and compiles OpenBLAS. The CPU path uses the same pure Rust loop as on Windows. macOS still uses Accelerate.
- The license identifier of the crates is now `GPL-3.0-only`. The CC BY-SA 4.0 license of the film and paper profiles is now in `data/`.

### Known limits

See [Known limits](README.md#known-limits) in the README.
