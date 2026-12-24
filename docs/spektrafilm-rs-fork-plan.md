# Fork plan: spektrafilm-rs for Inverso

**Date:** 2026-12-23
**Upstream:** <https://github.com/turbasvin/spektrafilm-rs>, commit `9dd59b0` (version 0.1.2)
**Reference:** <https://github.com/andreavolpato/spektrafilm>, commit `3bb2c2d` (version 0.3.4, Python)

## 1. Goal

Make a fork that Inverso can use as a library. The fork must:

- give the same colors as the Python reference
- build on Linux without OpenBLAS
- use wgpu 27, the same version as Inverso
- give correct output in sRGB, Display P3, and Adobe RGB

Do not add new film features in this plan.

## 2. Summary of the tasks

| Task | Content | Status of the change |
|---|---|---|
| F-01 | Prepare the fork | To do |
| F-02 | Remove OpenBLAS on Linux | Tested |
| F-03 | Correct Provia and Velvia | Tested |
| F-04 | Remove glare from direct film scans | Tested |
| F-05 | Move to wgpu 27 | Tested on Linux with a software GPU |
| F-06 | Add parity tests | To do |
| F-07 | Load the data from memory | To do |
| F-08 | Add continuous integration (CI) | To do |
| F-09 | Tag the first version | To do |
| F-10 | Correct halation on the GPU | Optional |
| F-11 | Use the GPU device of the application | Optional |
| F-12 | Add the tungsten and projector light sources | Tested |
| F-13 | Add Display P3 and Adobe RGB output | Tested |

"Tested" means that the change was made on a copy of the code, compiled, and compared. See section 5 for the results and the limits.

F-04 and F-12 are not in the original request. They correct wrong colors in the port. Without them, 6 color films do not agree with Python: 4 slide films and 2 tungsten films. The two cinema print films are also wrong.

**Order:** F-01, F-02, F-03, F-04, F-05, F-12, F-13, F-06, F-07, F-08, F-09. The IDs F-12 and F-13 are new, so the other IDs did not change. Make one commit for each task.

**Patch file:** `spektrafilm-rs-fork.patch` contains the code of F-02, F-03, F-04, F-05, F-12, and F-13. Apply it to commit `9dd59b0`:

```sh
git apply --check spektrafilm-rs-fork.patch
git apply spektrafilm-rs-fork.patch
cargo check --workspace
```

The patch does not contain `Cargo.lock`, because Cargo updates that file automatically. The patch also contains small format changes. Use it as one block, or as a reference for the separate commits.

## 3. Tasks

### F-01 Prepare the fork

1. Fork the repository on GitHub.
2. Make a branch with the name `inverso` from `develop`. `develop` is commit `9dd59b0` plus documents, with no code change.
3. Add the original repository as the remote `upstream`.
4. In the root `Cargo.toml`, change the license to `GPL-3.0-only`. The present value `GPL-3.0` is an obsolete SPDX identifier. The license checks of Inverso accept only `GPL-3.0-only` and `GPL-3.0-or-later`.
5. In the root `Cargo.toml`, set `rust-version = "1.88"`. The new `eframe` version in F-05 needs Rust 1.88.
6. Copy `SPEKTRAFILM_LICENSE.txt` from the Python repository into `data/`. The profiles have the license CC BY-SA 4.0, not GPL-3.0.
7. Edit the main `README.md` to show that this is a patched fork:
   - Put a notice immediately below the title. It says that this repository is a patched fork, links to the original `turbasvin/spektrafilm-rs`, and gives the base commit.
   - Add a "Fork changes" section. List each change of this plan when it is in the code.
   - Keep the credits of the original project and of the Python project.

**Done when:** `cargo metadata` runs with no error, the two licenses are clear in the README, and the first lines of the README say that this is a patched fork.

### F-02 Remove OpenBLAS on Linux

**Problem:** on Linux, `openblas-src` downloads and compiles OpenBLAS. The build needs the network and more build tools.

**Solution:** the code already has a pure Rust path, which the Windows build uses. Use this path on all systems except macOS. macOS keeps the Accelerate framework, which is part of the system.

1. In `crates/spektrafilm-core/Cargo.toml`, delete the full section that starts with this line:

   ```toml
   [target.'cfg(all(not(target_os = "macos"), not(target_os = "windows")))'.dependencies]
   ```

2. Delete the same section in `crates/spektrafilm-gpu/Cargo.toml`.
3. Change the conditions in these two files:
   - `crates/spektrafilm-core/src/spectral_service.rs`
   - `crates/spektrafilm-gpu/src/cpu_backend.rs`

   | Old condition | New condition |
   |---|---|
   | `#[cfg(not(target_os = "windows"))]` | `#[cfg(target_os = "macos")]` |
   | `#[cfg(target_os = "windows")]` | `#[cfg(not(target_os = "macos"))]` |

4. Correct the comments and the README text about OpenBLAS.
5. Run `cargo tree -i openblas-src --target x86_64-unknown-linux-gnu`. The package must not be in the dependency tree.

**Done when:** a clean Linux build runs with no download except the Cargo packages.

**Possible improvement:** the Rust path is a simple loop. If the export is too slow, measure the `matrixmultiply` crate as a replacement. This plan did not measure that crate.

### F-03 Correct Provia and Velvia

**Problem:** Python uses special coupler values for two slide films. The port uses the general slide values for all slide films. Before F-03, the error was up to 13 levels of 255 for Provia and up to 8 for Velvia.

**File:** `crates/spektrafilm-core/src/pipeline.rs`, function `apply_film_specific_params`.

Add this code immediately after the general slide values, in the `if film.is_positive()` block:

```rust
let dir = &mut params.film_render.dir_couplers;
match film.info.stock.as_deref() {
    Some("fujifilm_velvia_100") => {
        dir.gamma_samelayer_rgb = [0.108, 0.072, 0.054];
        dir.gamma_interlayer_r_to_gb = [0.108, 0.054];
        dir.gamma_interlayer_g_to_rb = [0.072, 0.054];
        dir.gamma_interlayer_b_to_rg = [0.054, 0.054];
    }
    Some("fujifilm_provia_100f") => {
        dir.gamma_samelayer_rgb = [0.156, 0.104, 0.078];
        dir.gamma_interlayer_r_to_gb = [0.156, 0.078];
        dir.gamma_interlayer_g_to_rb = [0.104, 0.078];
        dir.gamma_interlayer_b_to_rg = [0.078, 0.078];
    }
    _ => {}
}
```

The values come from `_apply_film_specifics` in the Python file `runtime/params_builder.py`. The test used equal values, written as a factor of the general values (0.9 for Velvia, 1.3 for Provia).

**Done when:** a unit test reads the coupler values of each slide film and compares them with the table in Python.

### F-04 Remove glare from direct film scans

**Problem:** Python adds viewing glare only to a print. The port also adds glare to a direct film scan, because `film_render.glare` is on by default. Deep shadows of slides are too bright. In the test, a value of 1 in Python was 8 in the port.

1. In `crates/spektrafilm-core/src/stages/scanning.rs`, function `scan`, use only the print glare:

   ```rust
   // A direct film scan gets no glare, as in Python.
   let glare = &params.print_render.glare;
   if !params.io.scan_film && glare.active && glare.percent > 0.0 {
   ```

2. In `crates/spektrafilm-core/src/pipeline.rs`, make the same change for the GPU path:

   ```rust
   let glare_params = &self.params.print_render.glare;
   let glare = if !self.params.io.scan_film
       && glare_params.active
       && glare_params.percent > 0.0
   {
   ```

3. Correct the comments that tell about `film_render.glare`.
4. Keep the field `film_render.glare` in the parameters. Old parameter files then continue to load.

**Done when:** the four slide films agree with Python with the default glare setting.

### F-05 Move to wgpu 27

**Problem:** Inverso pins `wgpu = "=27.0.1"`, because iced 0.14 uses that version. The port uses wgpu 24. Two versions make the binary larger, and they cannot share a GPU device.

1. In the root `Cargo.toml`, change these versions:

   | Package | Old | New |
   |---|---|---|
   | `wgpu` | `24` | `27.0.1` |
   | `eframe` | `0.31` | `0.33` |
   | `egui` | `0.31` | `0.33` |

   `eframe` 0.33 uses wgpu 27. Do not use a newer `eframe` version without a check of its wgpu version.

2. In `crates/spektrafilm-gpu/src/wgpu_backend.rs`, correct the 7 compile errors:

   | Location | Change |
   |---|---|
   | `request_adapter` in `WgpuBackend::new` | The function now returns a `Result`. Change `}))?;` to `})).ok()?;`. |
   | `DeviceDescriptor` (2 fields) | Add `experimental_features: wgpu::ExperimentalFeatures::disabled()` and `trace: wgpu::Trace::Off`. |
   | `request_device` | Delete the second argument, `None`. |
   | `device.poll` (4 locations) | Change `wgpu::Maintain::Wait` to `wgpu::PollType::wait_indefinitely()`. The function now returns a `Result`. |

3. In `crates/spektrafilm-gui/src/main.rs`, add the same two fields to `eframe::wgpu::DeviceDescriptor`.
4. Handle the `Result` of `device.poll`. The test used `.expect("GPU device poll")`. For Inverso, a GPU failure must not stop the application. **Decision:** write a warning and finish the render on the CPU. Also remove the `unwrap` calls on the results of the buffer mapping, because they can panic after the same failure.
5. Run `cargo tree -d` and make sure that only one version of `wgpu` and `naga` is in the tree.

The WGSL shaders needed no change in the test.

**Done when:**
- `cargo check --workspace` runs with no error.
- The GPU output of wgpu 27 agrees with the output of wgpu 24.
- The GUI opens and shows a preview on Linux, Windows, and macOS.

### F-06 Add parity tests

The parity scripts of upstream contain a path to the computer of its author. They do not run in CI.

1. Make a small test image: 64 × 48 pixels, a gray ramp, and random colors. **Decision:** a size of 480 × 320 adds approximately 110 MB to Git and tests nothing more, because each pixel is independent.
2. Render it one time with Python for each film. Use these settings:
   - Input: linear sRGB. Output: linear sRGB, Display P3, and Adobe RGB.
   - Auto exposure off.
   - Grain, halation, glare, and all blurs off.
3. Save the Python output as `f32` files in `tests/reference/`. Write the Python version and commit in a text file.
4. Write a Rust test that renders each film on the CPU and compares the result.
5. Write a second test that compares the GPU with the CPU, with halation off.

| Test | Limit (levels of 255) |
|---|---|
| CPU against Python, maximum | 0.05 |
| GPU against CPU, mean | 0.2 |
| GPU against CPU, maximum | 4 |

Do not make reference files for Tri-X, Double-X, and Kodak 2302. Their profiles are not in the Python commit of this plan. The project accepts a possible difference for these films.

**Done when:** `cargo test --workspace` runs all tests and finds an error if you remove F-03, F-04, F-12, or F-13.

### F-07 Load the data from memory

**Problem:** the engine reads its data from a folder. Inverso has four package types: AppImage, MSI, DMG, and a command line archive. A data folder needs different path code for each type.

**Solution:** put the necessary files in the binary. Inverso needs about 12.5 MB:

| Data | Size |
|---|---|
| `data/profiles/` | 6.3 MB |
| `data/luts/spectral_upsampling/irradiance_xy_tc.npy` | 6.0 MB |
| `data/filters/` | 0.2 MB |

1. Add a trait `DataSource` with one function that gives the bytes for a relative path.
2. Add two types: `DirSource` for a folder and `EmbeddedSource` for data in the binary.
3. Put `EmbeddedSource` behind a Cargo feature, `embedded-data`.
4. Keep the present functions that use a folder. They call `DirSource`.
5. Add a function that lists all films and papers with their name, `type`, and `target_print`.
6. Add a function that gives the correct output path of a film. Use the `type` field, not `target_print`:

   | Film | `type` | Output path |
   |---|---|---|
   | Color negative | `negative` | Print on the paper in `target_print` |
   | Double-X 5222 | `negative`, no `target_print` | Print on Kodak 2302 |
   | Provia, Velvia, Ektachrome, Kodachrome | `positive` | Direct scan |
   | Tri-X 7266 (a reversal film) | `positive` | Direct scan |

   A print of a `positive` film gives an inverted image. The test showed this result with Tri-X on Kodak 2302.

**Done when:** a test renders one image with `EmbeddedSource` in an empty folder.

### F-08 Add continuous integration

Upstream has only a release workflow, for Windows and macOS.

1. Add `ci.yml` with these jobs:
   - `cargo test --workspace` on Linux, Windows, and macOS
   - `cargo check` for the target `x86_64-apple-darwin`, because Inverso makes a universal macOS binary
2. On Linux, install `mesa-vulkan-drivers`. This package gives a software GPU, and the GPU tests can run.
3. Do not make Clippy warnings an error at first. `spektrafilm-core` alone has 219 warnings.
4. Do not add a `cargo fmt` job in this task, because the code of that time fails that check. **Later decision:** a full reformat and large diffs are permitted, because the fork does not merge upstream code again (see section 4).

**Done when:** all jobs pass on the `inverso` branch.

### F-09 Tag the first version

1. Set the version to `0.1.2-inverso.1`.
2. Write the changes in `CHANGELOG.md`.
3. In `release.yml`, exclude the tags `v*-inverso.*`. If not, the tag publishes a GitHub release with packages. **Decision:** publish only the tag.
4. Make the tag `v0.1.2-inverso.1`.
5. In Inverso, use this tag. Do not use a branch name, because a branch can change:

   ```toml
   spektrafilm-core = { git = "https://github.com/MedaiP90/spektrafilm-rs", tag = "v0.1.2-inverso.1" }
   ```

**Done when:** an empty Rust project can use the tag as a dependency on the three systems.

### F-10 Correct halation on the GPU (optional)

**Problem:** with halation on, the GPU result was up to 22 levels different from the CPU result. The mean difference was 0.17, and 1% of the pixels had a difference of more than 2. With halation off, the maximum was 2.6. The test image has hard color edges, so it is a difficult case.

1. Compare the blur steps `scatter_core` and `scatter_tail` in `wgpu_backend.rs` with `diffusion.rs`.
2. Examine the reduced image size that the GPU uses for large blurs.
3. Correct the difference, or write it in the README as a known limit.

Inverso can use the CPU for the export. Thus this task does not stop the Inverso work.

### F-11 Use the GPU device of the application (optional)

`WgpuBackend::new` opens its own GPU device. Inverso already has one.

1. Add a function `WgpuBackend::from_device(device, queue)`.
2. Make sure that the device of Inverso has the necessary limits. The per-pixel shaders use up to 1024 invocations for each workgroup, and fewer if the device limit is lower (768 on DirectX 12). The default limit is 256.
3. If a limit is too low, return an error. Do not stop the program.

Do this task only if the CPU preview of Inverso is too slow.

### F-12 Add the tungsten and projector light sources

**Problem:** the port knows only the light sources D50, D55, and D65. For an unknown name, it uses daylight and gives no message. Two names in the profiles are unknown:

| Name | Used by | Effect in the port |
|---|---|---|
| `T` (tungsten) | Vision3 200T and Vision3 500T, exposure | A neutral mid-gray becomes 0, 104, 163. Python gives 115, 116, 116. |
| `K75P` (cinema projector) | Kodak 2383 and Kodak 2393, viewing | Small color errors in all prints on these films |

1. Add the two spectra as tables with 81 values to `crates/spektrafilm-math/src/spectral.rs`. The patch contains the values. They come from `standard_illuminant('T')` and `standard_illuminant('K75P')` in Python.
2. Add the two names to each function that selects a light source:
   - `select_illuminant` and `select_illuminant_f64` in `pipeline.rs`
   - `select_illuminant` and `select_illuminant_f64` in `stages/scanning.rs`
   - `select_illuminant` in `stages/filming.rs`
   - the viewing light source of the GPU path in `pipeline.rs`
3. Replace these functions with one function in `spectral.rs`. The patch does not do this step.
4. Return an error for an unknown name. Never use a different light source silently. This includes `enlarger_filtered_illuminant_f64` in `enlarger.rs`. The patch does not do this step. **Decision:** `Pipeline::new`, `Pipeline::with_params`, and `Pipeline::new_with_spectral` all return a `Result`.
5. In the command line tool, stop with an error if the pipeline cannot be built. Now it renders with a simplified path and default parameters. The patch does not do this step.

**Done when:** a neutral gray input gives a neutral gray output for each color film on its default path.

### F-13 Add Display P3 and Adobe RGB output

**Problem:** for an unknown output color space, the port uses the sRGB matrix and gives no message. A "Display P3" image then has wrong colors. The gamut compression also works only for sRGB.

1. Add the matrices of `Display P3` and `Adobe RGB (1998)` to `crates/spektrafilm-math/src/colorspace.rs`. Use the same names as Python.
2. Add the two names to each function that selects an output matrix or a white point.
3. In `gamut_compression.rs`, add an enum for the output color space. It selects the matrices. The table cache must use the color space as a part of its key.
4. Keep the output linear for these spaces. The port encodes only with the sRGB curve. Set `output_cctf_encoding` to `false`, and let Inverso encode the image.
5. In the GPU path, return `None` for these spaces. The CPU then does the work, because the GPU shader contains only the sRGB matrices.
6. Return an error for an unknown output color space, in the same way as F-12. The patch does not do this step.

**Possible improvement:** send the matrices to `gamut_compress.wgsl` as parameters. Then the GPU can also make these spaces.

**Done when:** all color films agree with Python in the three color spaces.

## 4. Upstream

**Decision:** the fork is independent. This decision replaces the first plan, which sent changes to upstream and looked at upstream each month.

- Do not merge upstream code again.
- The plan has no pull requests to upstream any more.
- The fork can take new film and paper profiles. Thus the profile file format must stay compatible.

If a new version of a profile replaces an old one, the look of old Inverso projects can change. Write the data version in each Inverso project file.

## 5. Test results

The tests ran on Linux x86_64 with 2 CPU cores and Rust 1.97. All values are levels of 255.

**CPU against Python, all effects off, after all tested tasks**

The test used 3011 colors: a gray ramp and random saturated colors.

| Group | Color spaces | Mean | Maximum |
|---|---|---|---|
| 11 still negative films on their default paper | All three | 0.00 | 0.00 |
| 5 cinema negative films on Kodak 2383 | All three | 0.00 | 0.00 |
| 4 slide films, direct scan | All three | 0.00 | 0.00 |
| Portra 400 on Kodak 2383, Kodak 2393, and Crystal Archive | All three | 0.00 | 0.00 |

All values are below 0.005.

**GPU, software Vulkan driver**

| Comparison | Mean | Maximum |
|---|---|---|
| wgpu 24 against wgpu 27, Portra 400 | 0.000 | 0.006 |
| wgpu 27 against CPU, Portra 400, halation off | 0.125 | 2.63 |
| wgpu 27 against CPU, Velvia 100, halation off | 0.055 | 1.81 |
| wgpu 27 against CPU, Provia 100F, halation off | 0.074 | 1.67 |

For Display P3 and Adobe RGB, the CPU makes the image, also with the GPU selected.

The 74 unit tests of upstream passed after all changes.

**Not tested**

The project owner tests Windows, macOS, a real GPU, and the GUI window after the implementation.

- Windows and macOS
- A real GPU
- The window of the GUI (it compiles, but it was not opened)
- Tri-X, Double-X, and Kodak 2302 against Python. In a direct scan, Tri-X gives a mid-gray of 195, but the other films give about 116. **Decision:** accept this difference. Do not correct it in the fork.
- Grain, halation, and glare against Python
- The CUDA backend

## 6. Risks

| Risk | Action |
|---|---|
| Upstream has one author and 4 commits. It can stop. | The fork contains all necessary code and data. |
| The Python reference changes fast. | Pin the reference commit. Update it only with new reference files. |
| A new iced version uses a new wgpu version. | Update the fork and Inverso together. Dependabot must not update wgpu. |
| A real GPU driver gives a different result. | The CPU is the reference. Test on at least one GPU of each brand. |
