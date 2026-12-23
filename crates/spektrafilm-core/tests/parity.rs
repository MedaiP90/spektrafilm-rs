//! Compare the renders of the engine with the Python reference, and the GPU with the CPU.
//!
//! `scripts/parity/make_reference.py` makes the files in `tests/reference/`.
//! Never make these files with this engine.

use std::env;
use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;

use rayon::prelude::*;
use spektrafilm_core::params::RuntimeParams;
use spektrafilm_core::pipeline::Pipeline;
use spektrafilm_core::profile::{Profile, load_profile, load_profile_by_name};
use spektrafilm_gpu::ComputeBackend;
use spektrafilm_gpu::cpu_backend::CpuBackend;
use spektrafilm_gpu::wgpu_backend::WgpuBackend;
use spektrafilm_math::image::ImageBuf;
use spektrafilm_math::precision::{from_f32, to_f64};
use tracing_subscriber::util::SubscriberInitExt;

const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;
const COLOR_FILM_COUNT: usize = 20;

/// File name suffix and engine name of each output color space.
const OUTPUT_SPACES: [(&str, &str); 3] = [
    ("srgb", "sRGB"),
    ("display_p3", "Display P3"),
    ("adobe_rgb", "Adobe RGB (1998)"),
];

const GPU_FILMS: [&str; 3] = [
    "kodak_portra_400",
    "fujifilm_velvia_100",
    "fujifilm_provia_100f",
];

/// When this variable is set, a missing GPU is a failure and not a skipped test.
const REQUIRE_GPU_VARIABLE: &str = "SPEKTRAFILM_REQUIRE_GPU";

// All limits are levels of 255.
const CPU_MAX_LIMIT: f64 = 0.05;
const GPU_MEAN_LIMIT: f64 = 0.2;
const GPU_MAX_LIMIT: f64 = 4.0;

/// Difference between two images, in levels of 255.
struct Difference {
    mean: f64,
    max: f64,
}

impl Difference {
    /// A value that is not a number gives an infinite difference.
    fn between(actual: &ImageBuf, expected: &ImageBuf) -> Self {
        assert_eq!(actual.data.len(), expected.data.len(), "image sizes differ");
        let mut sum = 0.0;
        let mut max: f64 = 0.0;
        for (a, b) in actual.data.iter().zip(&expected.data) {
            let level = (to_f64(*a) - to_f64(*b)).abs() * 255.0;
            let level = if level.is_nan() { f64::INFINITY } else { level };
            sum += level;
            max = max.max(level);
        }
        Self {
            mean: sum / actual.data.len() as f64,
            max,
        }
    }
}

fn repository_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn data_dir() -> PathBuf {
    repository_dir().join("data")
}

fn read_image(file_name: &str) -> ImageBuf {
    let path = repository_dir().join("tests/reference").join(file_name);
    let bytes = fs::read(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    let data = bytes
        .as_chunks()
        .0
        .iter()
        .map(|value| from_f32(f32::from_le_bytes(*value)))
        .collect();
    ImageBuf::from_data(WIDTH, HEIGHT, data)
}

/// Names of the color films, without the print materials.
fn color_films() -> Vec<String> {
    let mut films = Vec::new();
    for entry in fs::read_dir(data_dir().join("profiles")).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|extension| extension != "json") {
            continue;
        }
        let profile = load_profile(&path).unwrap();
        if profile.is_filming() && profile.is_color() {
            films.push(profile.info.stock.expect("each film has a stock name"));
        }
    }
    films.sort();
    films
}

/// The same settings as `render` in `make_reference.py`.
fn reference_params(film: &Profile, output_space: &str) -> RuntimeParams {
    let mut params = RuntimeParams::default();
    params.io.scan_film = film.info.target_print.is_none();
    params.io.input_color_space = "sRGB".into();
    params.io.input_cctf_decoding = false;
    params.io.output_color_space = output_space.into();
    params.io.output_cctf_encoding = false;
    params.camera.auto_exposure = false;
    params.camera.lens_blur_um = 0.0;
    params.enlarger.lens_blur = 0.0;
    params.scanner.lens_blur = 0.0;
    params.scanner.unsharp_mask = [0.0, 0.0];
    params.film_render.grain.active = false;
    params.film_render.halation.active = false;
    params.film_render.glare.active = false;
    params.print_render.glare.active = false;
    // A size of 0 also disables the exponential tail of the coupler blur.
    params.film_render.dir_couplers.diffusion_size_um = 0.0;
    params
}

fn reference_pipeline(film: &str, output_space: &str) -> Pipeline {
    let film = load_profile_by_name(&data_dir(), film).unwrap();
    let print = match &film.info.target_print {
        Some(stock) => load_profile_by_name(&data_dir(), stock).unwrap(),
        None => film.clone(),
    };
    let params = reference_params(&film, output_space);
    Pipeline::new_with_spectral(film, print, params, &data_dir()).unwrap()
}

#[test]
fn cpu_matches_python_reference() {
    let films = color_films();
    assert_eq!(films.len(), COLOR_FILM_COUNT, "unexpected films: {films:?}");
    let input = read_image("input.f32");

    let results: Vec<(String, f64)> = films
        .par_iter()
        .flat_map(|film| OUTPUT_SPACES.par_iter().map(move |space| (film, space)))
        .map(|(film, (suffix, output_space))| {
            let expected = read_image(&format!("{film}.{suffix}.f32"));
            let output = reference_pipeline(film, output_space).process(input.clone(), &CpuBackend);
            let difference = Difference::between(&output, &expected);
            (format!("{film}, {output_space}"), difference.max)
        })
        .collect();

    let largest = results.iter().map(|(_, max)| *max).fold(0.0, f64::max);
    println!("largest CPU difference from Python: {largest:.6} levels");
    let failures: Vec<String> = results
        .iter()
        .filter(|(_, max)| *max > CPU_MAX_LIMIT)
        .map(|(case, max)| format!("{case}: maximum difference {max:.4} levels"))
        .collect();
    assert!(
        failures.is_empty(),
        "{} of {} renders are above {CPU_MAX_LIMIT} levels:\n{}",
        failures.len(),
        results.len(),
        failures.join("\n")
    );
}

#[test]
fn gpu_matches_cpu() {
    // The backend reports the cause of a GPU failure only as a log message.
    let _log_guard = tracing_subscriber::fmt().with_test_writer().set_default();

    let Some(gpu) = WgpuBackend::new() else {
        assert!(
            env::var_os(REQUIRE_GPU_VARIABLE).is_none(),
            "no GPU is available, but {REQUIRE_GPU_VARIABLE} is set"
        );
        // Cargo hides the output of `eprintln!` when a test passes.
        writeln!(io::stderr(), "SKIPPED gpu_matches_cpu: no GPU is available").unwrap();
        return;
    };
    let input = read_image("input.f32");

    for film in GPU_FILMS {
        let pipeline = reference_pipeline(film, "sRGB");
        let expected = pipeline.process(input.clone(), &CpuBackend);
        // `process` continues on the CPU after a GPU failure, which hides the failure.
        let output = pipeline
            .process_resident_borrowed(&input, &gpu)
            .unwrap_or_else(|| panic!("{film}, sRGB: the {} render failed", gpu.name()));

        let Difference { mean, max } = Difference::between(&output, &expected);
        println!("{film}, sRGB: GPU mean {mean:.4}, maximum {max:.4} levels");
        assert!(
            mean <= GPU_MEAN_LIMIT && max <= GPU_MAX_LIMIT,
            "{film}, sRGB: mean difference {mean:.4} (limit {GPU_MEAN_LIMIT}), \
             maximum difference {max:.4} (limit {GPU_MAX_LIMIT}) levels"
        );
    }
}
