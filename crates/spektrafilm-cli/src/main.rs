use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, anyhow};
use clap::{Parser, Subcommand};
use spektrafilm_core::data_source::DirSource;
use spektrafilm_core::params::RuntimeParams;
use spektrafilm_core::pipeline::Pipeline;
use spektrafilm_core::profile::{self, ListedProfile, Profile};
use spektrafilm_math::image::ImageBuf;

#[derive(Parser)]
#[command(
    name = "spektrafilm",
    about = "Physically-based spectral film emulation"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Process an image through the film simulation pipeline.
    Process {
        /// Input image (TIFF, PNG, or camera RAW).
        input: PathBuf,
        /// Output image path.
        #[arg(short, long)]
        output: PathBuf,
        /// Film stock name (e.g. kodak_portra_400).
        #[arg(long)]
        film: String,
        /// Paper stock name (e.g. fujifilm_crystal_archive_typeii).
        /// If omitted and --scan-film is not set, uses the film's target_print.
        #[arg(long)]
        paper: Option<String>,
        /// Scan film directly (skip printing stage).
        #[arg(long)]
        scan_film: bool,
        /// Print per-stage timing information.
        #[arg(long)]
        timings: bool,
        /// Path to JSON params file for overrides.
        #[arg(long)]
        params: Option<PathBuf>,
        /// Dump the raw f64 output buffer (HxWx3, row-major, channel-interleaved)
        /// before sRGB encoding/clipping. Used for bit-exact parity comparison.
        #[arg(long)]
        raw_out: Option<PathBuf>,
        /// Run the pipeline N times in the same process. Each iteration is
        /// timed individually so you can see cold-start vs warm-cache speed.
        /// Default: 1 (no repetition).
        #[arg(long, default_value = "1")]
        iters: usize,
        /// Path to the data directory.
        #[arg(long, default_value = "data")]
        data_dir: PathBuf,
    },
    /// List available film and paper profiles.
    ListProfiles {
        /// Path to the data directory.
        #[arg(long, default_value = "data")]
        data_dir: PathBuf,
    },
    /// Export a 3D CUBE LUT for use in other software.
    ExportLut {
        /// Film stock name.
        #[arg(long)]
        film: String,
        /// Paper stock name.
        #[arg(long)]
        paper: Option<String>,
        /// LUT cube size (e.g. 33, 65).
        #[arg(long, default_value = "33", value_parser = clap::value_parser!(u32).range(2..=256))]
        size: u32,
        /// Output .cube file path.
        #[arg(short, long)]
        output: PathBuf,
        /// Path to the data directory.
        #[arg(long, default_value = "data")]
        data_dir: PathBuf,
    },
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();

    match cli.command {
        Commands::Process {
            input,
            output,
            film,
            paper,
            scan_film,
            timings,
            params: params_file,
            raw_out,
            iters,
            data_dir,
        } => {
            cmd_process(
                &input,
                &output,
                &film,
                paper.as_deref(),
                scan_film,
                timings,
                params_file.as_deref(),
                raw_out.as_deref(),
                iters,
                &data_dir,
            )?;
        }
        Commands::ListProfiles { data_dir } => {
            cmd_list_profiles(&data_dir);
        }
        Commands::ExportLut {
            film,
            paper,
            size,
            output,
            data_dir,
        } => {
            cmd_export_lut(&film, paper.as_deref(), size, &output, &data_dir)?;
        }
    }

    Ok(())
}

/// Load the film profile and the print profile, and give the name of the print
/// profile. Without `paper_name`, it is the target print of the film.
fn load_film_and_print(
    data_dir: &Path,
    film_name: &str,
    paper_name: Option<&str>,
) -> Result<(Profile, Profile, String)> {
    let film = profile::load_profile_by_name(data_dir, film_name)
        .with_context(|| format!("loading film profile: {film_name}"))?;
    let print_stock = paper_name
        .or(film.info.target_print.as_deref())
        .map(str::to_string)
        .context("no paper specified and film has no target_print — use --paper, or --scan-film with `process`")?;
    let print = profile::load_profile_by_name(data_dir, &print_stock)
        .with_context(|| format!("loading print profile: {print_stock}"))?;
    Ok((film, print, print_stock))
}

#[allow(clippy::too_many_arguments)]
fn cmd_process(
    input: &Path,
    output: &Path,
    film_name: &str,
    paper_name: Option<&str>,
    scan_film: bool,
    show_timings: bool,
    params_file: Option<&Path>,
    raw_out: Option<&Path>,
    iters: usize,
    data_dir: &Path,
) -> Result<()> {
    let total_start = Instant::now();

    // Load profiles
    let t = Instant::now();
    // A film scan has no paper: the film profile takes its place.
    let paper_name = if scan_film {
        Some(film_name)
    } else {
        paper_name
    };
    let (film, print, _) = load_film_and_print(data_dir, film_name, paper_name)?;
    eprintln!("Profiles loaded: {} ms", t.elapsed().as_millis());

    // Load params (defaults + optional overrides)
    let mut params = if let Some(pf) = params_file {
        let f = std::fs::File::open(pf)
            .with_context(|| format!("opening params file: {}", pf.display()))?;
        serde_json::from_reader(std::io::BufReader::new(f))
            .with_context(|| "parsing params file")?
    } else {
        RuntimeParams::default()
    };
    params.io.scan_film = scan_film;

    // Auto-detect input color space from file extension
    if spektrafilm_image_io::loads_as_linear_srgb(input) {
        // PNG and RAW both deliver linear sRGB after our loader's
        // sRGB-decode (PNG) or disabled-basecurve+gamma (RAW) step.
        // Tell the pipeline so it doesn't decode gamma a second time.
        params.io.input_color_space = "sRGB".to_string();
        params.io.input_cctf_decoding = false;
    }

    // Load image
    let t = Instant::now();
    let image = spektrafilm_image_io::load_image(input)?;
    eprintln!(
        "Image loaded: {}x{} ({} MP), {} ms",
        image.width,
        image.height,
        (image.pixel_count() as f64 / 1e6 * 10.0).round() / 10.0,
        t.elapsed().as_millis()
    );

    // Select backend
    let backend = spektrafilm_gpu::select_backend();
    eprintln!("Backend: {}", backend.name());

    // Run pipeline (with full Hanatos2025 spectral upsampling)
    let t = Instant::now();
    let pipeline = Pipeline::new_with_spectral(film, print, params, data_dir)
        .map_err(|e| anyhow!("cannot build the pipeline: {e}"))?;
    let result = if iters > 1 {
        // Warm-cache bench: process the image `iters` times in the same backend
        // instance. The first iteration pays shader-compile cost; subsequent ones
        // hit the cache and reflect "GUI live preview" performance.
        let mut last = pipeline.process(image.clone(), backend.as_ref());
        let iter1_ms = t.elapsed().as_millis();
        eprintln!("Pipeline (iter 1): {} ms (cold)", iter1_ms);
        for i in 2..=iters {
            let ti = Instant::now();
            last = pipeline.process(image.clone(), backend.as_ref());
            eprintln!(
                "Pipeline (iter {}): {} ms (warm)",
                i,
                ti.elapsed().as_millis()
            );
        }
        last
    } else {
        let r = pipeline.process(image, backend.as_ref());
        eprintln!("Pipeline: {} ms", t.elapsed().as_millis());
        r
    };

    // Save output
    let t = Instant::now();
    spektrafilm_image_io::save_image(&result, output)?;
    eprintln!(
        "Saved: {} ({}x{}), {} ms",
        output.display(),
        result.width,
        result.height,
        t.elapsed().as_millis()
    );

    // Optional raw f64 dump for bit-exact parity comparison.
    if let Some(p) = raw_out {
        use std::io::Write;
        let buf: Vec<f64> = result.data.iter().map(|&v| v as f64).collect();
        let bytes = bytemuck_cast_f64_to_bytes(&buf);
        let mut f = std::fs::File::create(p)
            .with_context(|| format!("creating raw_out file: {}", p.display()))?;
        f.write_all(bytes)?;
        eprintln!("raw f64 buffer: {} ({} values)", p.display(), buf.len());
    }

    if show_timings {
        eprintln!("Total: {} ms", total_start.elapsed().as_millis());
    }

    Ok(())
}

fn bytemuck_cast_f64_to_bytes(v: &[f64]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn cmd_list_profiles(data_dir: &Path) {
    let Ok(profiles) = profile::list_profiles(&DirSource::new(data_dir)) else {
        eprintln!(
            "Profile directory not found: {}",
            data_dir.join("profiles").display()
        );
        return;
    };
    for ListedProfile { stock, info } in &profiles {
        if let Ok(info) = info {
            let display_name = info.name.as_deref().unwrap_or(stock);
            let film_type = &info.film_type;
            let support = &info.support;
            println!("{stock:<40} {display_name:<30} ({film_type}, {support})");
        } else {
            println!("{stock}");
        }
    }
}

fn cmd_export_lut(
    film_name: &str,
    paper_name: Option<&str>,
    size: u32,
    output: &Path,
    data_dir: &Path,
) -> Result<()> {
    let (film, print, print_stock) = load_film_and_print(data_dir, film_name, paper_name)?;

    let backend = spektrafilm_gpu::select_backend();
    let pipeline = Pipeline::new_with_spectral(film, print, lut_params(), data_dir)
        .map_err(|e| anyhow!("cannot build the pipeline: {e}"))?;

    eprintln!("Generating {size}x{size}x{size} CUBE LUT...");
    let rendered = pipeline.process(lut_grid_image(size), backend.as_ref());

    let mut cube_data = format!(
        "# Created by spektrafilm-rs\nTITLE \"spektrafilm {film_name} → {print_stock}\"\nLUT_3D_SIZE {size}\n\n"
    );
    for px in rendered.pixels() {
        cube_data.push_str(&format!("{:.6} {:.6} {:.6}\n", px[0], px[1], px[2]));
    }

    std::fs::write(output, &cube_data)
        .with_context(|| format!("writing CUBE file: {}", output.display()))?;
    eprintln!("LUT saved: {}", output.display());
    Ok(())
}

/// Parameters for a LUT. A LUT maps each color alone, so all effects that are
/// random or that mix adjacent pixels are off.
fn lut_params() -> RuntimeParams {
    let mut params = RuntimeParams::default();
    params.camera.auto_exposure = false;
    params.camera.lens_blur_um = 0.0;
    params.film_render.grain.active = false;
    params.film_render.halation.active = false;
    params.film_render.dir_couplers.active = false;
    params.print_render.glare.active = false;
    params.scanner.lens_blur = 0.0;
    params.scanner.unsharp_mask = [0.0, 0.0];
    params
}

/// One pixel for each LUT point, in the order of a CUBE file: red changes
/// fastest, then green, then blue.
fn lut_grid_image(size: u32) -> ImageBuf {
    let level = |i: u32| spektrafilm_math::precision::from_f32(i as f32 / (size - 1) as f32);
    let mut data = Vec::with_capacity((size as usize).pow(3) * 3);
    for blue in 0..size {
        for green in 0..size {
            for red in 0..size {
                data.extend([level(red), level(green), level(blue)]);
            }
        }
    }
    ImageBuf::from_data(size, size * size, data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use spektrafilm_gpu::cpu_backend::CpuBackend;

    #[test]
    fn lut_grid_changes_red_first() {
        let grid = lut_grid_image(2);

        assert_eq!(grid.pixel_count(), 8);
        assert_eq!(grid.data[3..6], [1.0, 0.0, 0.0]);
        assert_eq!(grid.data[6..9], [0.0, 1.0, 0.0]);
        assert_eq!(grid.data[12..15], [0.0, 0.0, 1.0]);
    }

    /// Without the print calibration, mid-gray becomes dark and gets a color cast.
    #[test]
    fn lut_pipeline_keeps_mid_gray_neutral() {
        let data_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let film = profile::load_profile_by_name(&data_dir, "kodak_portra_400").unwrap();
        let print = profile::load_profile_by_name(&data_dir, "kodak_portra_endura").unwrap();
        let pipeline = Pipeline::new_with_spectral(film, print, lut_params(), &data_dir).unwrap();
        let gray = spektrafilm_math::precision::from_f64(spektrafilm_math::spectral::MID_GRAY);

        let output = pipeline.process(ImageBuf::from_data(1, 1, vec![gray; 3]), &CpuBackend);

        for value in output.data {
            assert!((0.40..0.55).contains(&value), "mid-gray became {value}");
        }
    }
}
