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

/// Each pixel of the test image becomes a square of this size, which gives hard
/// color edges with space for the blurs.
const BLUR_TEST_SCALE: u32 = 8;
/// A small film format gives the pixel size of a crop from a large photo (about
/// 8 um). The blurs then have a width of many pixels.
const BLUR_TEST_FILM_FORMAT_MM: f32 = 4.0;

/// When this variable is set, a missing GPU is a failure and not a skipped test.
const REQUIRE_GPU_VARIABLE: &str = "SPEKTRAFILM_REQUIRE_GPU";

// All limits are levels of 255.
const CPU_MAX_LIMIT: f64 = 0.05;
const GPU_MEAN_LIMIT: f64 = 0.2;
const GPU_MAX_LIMIT: f64 = 4.0;
const SAME_GPU_MAX_LIMIT: f64 = 0.01;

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
    adjusted_pipeline(film, output_space, |_| {})
}

/// The reference pipeline with some changed settings.
fn adjusted_pipeline(
    film: &str,
    output_space: &str,
    adjust: impl Fn(&mut RuntimeParams),
) -> Pipeline {
    let film = load_profile_by_name(&data_dir(), film).unwrap();
    let print = match &film.info.target_print {
        Some(stock) => load_profile_by_name(&data_dir(), stock).unwrap(),
        None => film.clone(),
    };
    let mut params = reference_params(&film, output_space);
    adjust(&mut params);
    Pipeline::new_with_spectral(film, print, params, &data_dir()).unwrap()
}

/// Make each pixel a square of `scale` x `scale` pixels.
fn enlarge(image: &ImageBuf, scale: u32) -> ImageBuf {
    let (width, height) = (image.width * scale, image.height * scale);
    let mut data = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            let start = ((y / scale * image.width + x / scale) * 3) as usize;
            data.extend_from_slice(&image.data[start..start + 3]);
        }
    }
    ImageBuf::from_data(width, height, data)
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

/// Compare the GPU with the CPU for each film in `GPU_FILMS`.
fn assert_gpu_matches_cpu(test: &str, input: &ImageBuf, adjust: impl Fn(&mut RuntimeParams)) {
    // The backend reports the cause of a GPU failure only as a log message.
    let _log_guard = tracing_subscriber::fmt().with_test_writer().set_default();

    let Some(gpu) = WgpuBackend::new() else {
        assert!(
            env::var_os(REQUIRE_GPU_VARIABLE).is_none(),
            "no GPU is available, but {REQUIRE_GPU_VARIABLE} is set"
        );
        #[expect(
            clippy::explicit_write,
            reason = "Cargo hides the output of `eprintln!` when a test passes"
        )]
        writeln!(io::stderr(), "SKIPPED {test}: no GPU is available").unwrap();
        return;
    };

    for film in GPU_FILMS {
        for (_, output_space) in OUTPUT_SPACES {
            let pipeline = adjusted_pipeline(film, output_space, &adjust);
            let expected = pipeline.process(input.clone(), &CpuBackend);
            // `process` continues on the CPU after a GPU failure, which hides the failure.
            let output = pipeline
                .process_resident_borrowed(input, &gpu)
                .unwrap_or_else(|| {
                    panic!("{film}, {output_space}: the {} render failed", gpu.name())
                });

            let Difference { mean, max } = Difference::between(&output, &expected);
            println!("{film}, {output_space}: GPU mean {mean:.4}, maximum {max:.4} levels");
            assert!(
                mean <= GPU_MEAN_LIMIT && max <= GPU_MAX_LIMIT,
                "{film}, {output_space}: mean difference {mean:.4} (limit {GPU_MEAN_LIMIT}), \
                 maximum difference {max:.4} (limit {GPU_MAX_LIMIT}) levels"
            );
        }
    }
}

#[test]
fn gpu_matches_cpu() {
    assert_gpu_matches_cpu("gpu_matches_cpu", &read_image("input.f32"), |_| {});
}

#[test]
fn gpu_matches_cpu_with_halation() {
    let input = enlarge(&read_image("input.f32"), BLUR_TEST_SCALE);
    assert_gpu_matches_cpu("gpu_matches_cpu_with_halation", &input, |params| {
        params.camera.film_format_mm = BLUR_TEST_FILM_FORMAT_MM;
        params.film_render.halation.active = true;
    });
}

#[test]
fn gpu_matches_cpu_with_coupler_diffusion() {
    let input = enlarge(&read_image("input.f32"), BLUR_TEST_SCALE);
    let default_size_um = RuntimeParams::default()
        .film_render
        .dir_couplers
        .diffusion_size_um;
    assert_gpu_matches_cpu("gpu_matches_cpu_with_coupler_diffusion", &input, |params| {
        params.camera.film_format_mm = BLUR_TEST_FILM_FORMAT_MM;
        params.film_render.dir_couplers.diffusion_size_um = default_size_um;
    });
}

#[test]
fn gpu_matches_cpu_with_lens_blur_and_sharpening() {
    let input = enlarge(&read_image("input.f32"), BLUR_TEST_SCALE);
    assert_gpu_matches_cpu(
        "gpu_matches_cpu_with_lens_blur_and_sharpening",
        &input,
        |params| {
            params.camera.film_format_mm = BLUR_TEST_FILM_FORMAT_MM;
            params.camera.lens_blur_um = 15.0;
            params.scanner.lens_blur = 1.5;
            params.scanner.unsharp_mask = [1.0, 0.7];
        },
    );
}

/// The default limits of wgpu are lower than the limits that `WgpuBackend::new` requests.
#[test]
fn application_device_gives_the_same_image() {
    let Some(own_device) = WgpuBackend::new() else {
        writeln!(io::stderr(), "SKIPPED: no GPU is available").unwrap();
        return;
    };
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .unwrap();
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let application_device = WgpuBackend::from_device(device, queue).unwrap();
    let input = enlarge(&read_image("input.f32"), BLUR_TEST_SCALE);

    for film in GPU_FILMS {
        // The default effects and the highlight boost add shaders to the chain.
        let pipeline = adjusted_pipeline(film, "sRGB", |params| {
            let defaults = RuntimeParams::default();
            params.film_render = defaults.film_render;
            params.film_render.halation.boost_ev = 1.0;
            params.print_render = defaults.print_render;
            params.scanner = defaults.scanner;
        });
        let expected = pipeline
            .process_resident_borrowed(&input, &own_device)
            .unwrap();
        let output = pipeline
            .process_resident_borrowed(&input, &application_device)
            .unwrap();

        let Difference { max, .. } = Difference::between(&output, &expected);
        assert!(
            max <= SAME_GPU_MAX_LIMIT,
            "{film}: maximum difference {max:.4} levels"
        );
    }
}
