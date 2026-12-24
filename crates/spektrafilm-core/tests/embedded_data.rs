//! Tests of the data in the binary against the files in `data/`.
#![cfg(feature = "embedded-data")]

use std::env;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use spektrafilm_core::Error;
use spektrafilm_core::data_source::{DataSource, DirSource, EmbeddedSource};
use spektrafilm_core::neutral_filters::NeutralFilters;
use spektrafilm_core::params::{RgbToRawMethod, RuntimeParams};
use spektrafilm_core::pipeline::Pipeline;
use spektrafilm_core::profile::load_profile_from;
use spektrafilm_gpu::cpu_backend::CpuBackend;
use spektrafilm_math::image::ImageBuf;
use spektrafilm_math::precision::from_f64;

const FILM: &str = "kodak_portra_400";
const PRINT: &str = "kodak_portra_endura";
const IMAGE_SIZE: u32 = 16;

fn dir_source() -> DirSource {
    DirSource::new(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data"))
}

fn pipeline(source: &dyn DataSource, params: RuntimeParams) -> Result<Pipeline, Error> {
    let film = load_profile_from(source, FILM).unwrap();
    let print = load_profile_from(source, PRINT).unwrap();
    Pipeline::new_with_source(film, print, params, source)
}

/// A color gradient, so that the render uses many cells of the spectral table.
fn gradient() -> ImageBuf {
    let size = f64::from(IMAGE_SIZE);
    let mut data = Vec::new();
    for y in 0..IMAGE_SIZE {
        for x in 0..IMAGE_SIZE {
            let (red, green) = (f64::from(x) / size, f64::from(y) / size);
            data.extend([red, green, 1.0 - red].map(from_f64));
        }
    }
    ImageBuf::from_data(IMAGE_SIZE, IMAGE_SIZE, data)
}

fn render(source: &dyn DataSource) -> ImageBuf {
    let mut params = RuntimeParams::default();
    // Random effects are not part of this comparison.
    params.film_render.grain.active = false;
    params.film_render.glare.active = false;
    params.print_render.glare.active = false;
    pipeline(source, params)
        .unwrap()
        .process(gradient(), &CpuBackend)
}

fn enter_empty_folder() {
    let folder = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("empty_working_folder");
    fs::create_dir_all(&folder).unwrap();
    assert_eq!(
        fs::read_dir(&folder).unwrap().count(),
        0,
        "folder is not empty"
    );
    env::set_current_dir(folder).unwrap();
}

#[test]
fn render_in_an_empty_folder_is_equal_to_the_render_with_the_data_folder() {
    let expected = render(&dir_source());
    enter_empty_folder();

    let actual = render(&EmbeddedSource);

    assert!(actual.data == expected.data, "the renders are different");
}

#[test]
fn embedded_profiles_are_the_profiles_of_the_data_folder() {
    assert_eq!(
        EmbeddedSource.profile_stocks().unwrap(),
        dir_source().profile_stocks().unwrap(),
        "update the table of embedded files in data_source.rs"
    );
}

#[test]
fn embedded_neutral_filter_database_is_not_empty() {
    let filters = NeutralFilters::load_from(&EmbeddedSource);

    assert!(filters.lookup(PRINT, "TH-KG3", FILM).is_some());
}

#[test]
fn arctic_upsampling_gives_a_clear_error_with_embedded_data() {
    let mut params = RuntimeParams::default();
    params.settings.rgb_to_raw_method = RgbToRawMethod::Arctic2026alpha02;

    let error = pipeline(&EmbeddedSource, params).err().unwrap();

    assert!(
        matches!(
            &error,
            Error::ReadData { path, source }
                if path.ends_with("arctic2026alpha02/reflectance_xy_tc.npy")
                    && source.kind() == ErrorKind::NotFound
        ),
        "{error}"
    );
}
