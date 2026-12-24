use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, anyhow};
use clap::{Args, Parser, Subcommand};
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
    Process(ProcessArgs),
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

// Not a doc comment: clap would show it in the help text.
// The arguments of `process`.
#[derive(Args)]
struct ProcessArgs {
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
        Commands::Process(args) => cmd_process(&args)?,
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

fn cmd_process(args: &ProcessArgs) -> Result<()> {
    let total_start = Instant::now();

    let inputs = load_process_inputs(args)?;
    let result = run_process(inputs, args)?;
    save_process_result(&result, args)?;

    if args.timings {
        eprintln!("Total: {} ms", total_start.elapsed().as_millis());
    }
    Ok(())
}

/// All that `process` reads from disk.
struct ProcessInputs {
    film: Profile,
    print: Profile,
    params: RuntimeParams,
    image: ImageBuf,
}

fn load_process_inputs(args: &ProcessArgs) -> Result<ProcessInputs> {
    let t = Instant::now();
    // A film scan has no paper: the film profile takes its place.
    let paper_name = if args.scan_film {
        Some(args.film.as_str())
    } else {
        args.paper.as_deref()
    };
    let (film, print, _) = load_film_and_print(&args.data_dir, &args.film, paper_name)?;
    eprintln!("Profiles loaded: {} ms", t.elapsed().as_millis());

    let params = load_params(args)?;

    let t = Instant::now();
    let image = spektrafilm_image_io::load_image(&args.input)?;
    eprintln!(
        "Image loaded: {}x{} ({} MP), {} ms",
        image.width,
        image.height,
        (image.pixel_count() as f64 / 1e6 * 10.0).round() / 10.0,
        t.elapsed().as_millis()
    );

    Ok(ProcessInputs {
        film,
        print,
        params,
        image,
    })
}

/// The parameters from the `--params` file, or the defaults. The command line and
/// the input format replace some of the values.
fn load_params(args: &ProcessArgs) -> Result<RuntimeParams> {
    let mut params = if let Some(path) = &args.params {
        let file = std::fs::File::open(path)
            .with_context(|| format!("opening params file: {}", path.display()))?;
        serde_json::from_reader(std::io::BufReader::new(file)).context("parsing params file")?
    } else {
        RuntimeParams::default()
    };
    params.io.scan_film = args.scan_film;

    if spektrafilm_image_io::loads_as_linear_srgb(&args.input) {
        // PNG and RAW both deliver linear sRGB after our loader's
        // sRGB-decode (PNG) or disabled-basecurve+gamma (RAW) step.
        // Tell the pipeline so it doesn't decode gamma a second time.
        params.io.input_color_space = "sRGB".to_string();
        params.io.input_cctf_decoding = false;
    }
    Ok(params)
}

/// Build the pipeline and process the image `--iters` times. The first time
/// includes the pipeline build and the shader compilation. The subsequent times
/// show the speed with a warm cache.
fn run_process(inputs: ProcessInputs, args: &ProcessArgs) -> Result<ImageBuf> {
    let backend = spektrafilm_gpu::select_backend();
    eprintln!("Backend: {}", backend.name());

    let ProcessInputs {
        film,
        print,
        params,
        image,
    } = inputs;
    let t = Instant::now();
    let pipeline = Pipeline::new_with_spectral(film, print, params, &args.data_dir)
        .map_err(|e| anyhow!("cannot build the pipeline: {e}"))?;
    if args.iters <= 1 {
        let result = pipeline.process(image, backend.as_ref());
        eprintln!("Pipeline: {} ms", t.elapsed().as_millis());
        return Ok(result);
    }

    let mut result = pipeline.process(image.clone(), backend.as_ref());
    eprintln!("Pipeline (iter 1): {} ms (cold)", t.elapsed().as_millis());
    for i in 2..=args.iters {
        let t = Instant::now();
        result = pipeline.process(image.clone(), backend.as_ref());
        eprintln!("Pipeline (iter {i}): {} ms (warm)", t.elapsed().as_millis());
    }
    Ok(result)
}

fn save_process_result(result: &ImageBuf, args: &ProcessArgs) -> Result<()> {
    let t = Instant::now();
    spektrafilm_image_io::save_image(result, &args.output)?;
    eprintln!(
        "Saved: {} ({}x{}), {} ms",
        args.output.display(),
        result.width,
        result.height,
        t.elapsed().as_millis()
    );

    if let Some(path) = &args.raw_out {
        write_raw_f64(result, path)?;
    }
    Ok(())
}

/// Write the pixel values as raw f64, for a bit-exact parity comparison.
fn write_raw_f64(image: &ImageBuf, path: &Path) -> Result<()> {
    let values: Vec<f64> = image.data.iter().map(|&v| v as f64).collect();
    std::fs::write(path, bytemuck_cast_f64_to_bytes(&values))
        .with_context(|| format!("creating raw_out file: {}", path.display()))?;
    eprintln!(
        "raw f64 buffer: {} ({} values)",
        path.display(),
        values.len()
    );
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
