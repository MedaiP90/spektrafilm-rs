use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

use image::codecs::jpeg::JpegEncoder;
use image::{ExtendedColorType, ImageEncoder, ImageFormat};
use rayon::prelude::*;
use spektrafilm_math::image::ImageBuf;
use spektrafilm_math::precision::from_f64;

use crate::{Error, lowercase_extension};

/// The extensions that `save_image` accepts, in lowercase.
pub const OUTPUT_EXTENSIONS: [&str; 5] = ["png", "tif", "tiff", "jpg", "jpeg"];

/// The default of the `image` crate is 75, which loses too much for an export.
const JPEG_QUALITY: u8 = 95;

/// Tell if `save_image` accepts the extension of `path`.
pub fn has_output_extension(path: &Path) -> bool {
    OUTPUT_EXTENSIONS.contains(&lowercase_extension(path).as_str())
}

/// Save an image as 16-bit TIFF, 8-bit PNG, or 8-bit JPEG. The extension
/// selects the format. The values must already have their gamma encoding.
///
/// # Errors
///
/// Returns an error if the extension is unknown or if the file cannot be written.
pub fn save_image(image: &ImageBuf, path: &Path) -> Result<(), Error> {
    let extension = lowercase_extension(path);
    match extension.as_str() {
        "tif" | "tiff" => save_tiff(image, path),
        "png" => save_png(image, path),
        "jpg" | "jpeg" => save_jpeg(image, path),
        _ => Err(Error::UnsupportedOutput { extension }),
    }
}

/// Convert the values to integers from 0 to `max`. A tie goes to the even
/// number, as `np.round` does. `f64::round` does not agree with numpy there.
fn quantize<T: Send>(
    image: &ImageBuf,
    max: f64,
    narrow: impl Fn(f64) -> T + Sync + Send,
) -> Vec<T> {
    let max = from_f64(max);
    image
        .data
        .par_iter()
        .map(|v| narrow((v.clamp(0.0, 1.0) * max).round_ties_even() as f64))
        .collect()
}

fn to_u8(image: &ImageBuf) -> Vec<u8> {
    quantize(image, 255.0, |v| v as u8)
}

fn save_tiff(image: &ImageBuf, path: &Path) -> Result<(), Error> {
    let data = quantize(image, 65535.0, |v| v as u16);
    image::ImageBuffer::<image::Rgb<u16>, _>::from_raw(image.width, image.height, data)
        .expect("the image size agrees with its data length")
        .save_with_format(path, ImageFormat::Tiff)
        .map_err(|source| save_error(path, source))
}

fn save_png(image: &ImageBuf, path: &Path) -> Result<(), Error> {
    image::ImageBuffer::<image::Rgb<u8>, _>::from_raw(image.width, image.height, to_u8(image))
        .expect("the image size agrees with its data length")
        .save_with_format(path, ImageFormat::Png)
        .map_err(|source| save_error(path, source))
}

fn save_jpeg(image: &ImageBuf, path: &Path) -> Result<(), Error> {
    let file = File::create(path).map_err(|source| Error::Create {
        path: path.to_path_buf(),
        source,
    })?;
    JpegEncoder::new_with_quality(BufWriter::new(file), JPEG_QUALITY)
        .write_image(
            &to_u8(image),
            image.width,
            image.height,
            ExtendedColorType::Rgb8,
        )
        .map_err(|source| save_error(path, source))
}

fn save_error(path: &Path, source: image::ImageError) -> Error {
    Error::Save {
        path: path.to_path_buf(),
        source,
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use spektrafilm_math::precision::{Scalar, srgb_decode};

    use super::*;
    use crate::load_image;

    /// A file in the temporary folder that goes away with the test.
    struct TempFile(PathBuf);

    impl TempFile {
        fn new(name: &str) -> Self {
            let name = format!("spektrafilm-image-io-{}-{name}", std::process::id());
            Self(std::env::temp_dir().join(name))
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// A 2x1 image with values that are exact at the bit depth `max`.
    fn image_at_depth(max: f64) -> ImageBuf {
        let levels = [0.0, 1.0, 51.0, 128.0, 200.0, max];
        ImageBuf::from_data(2, 1, levels.map(|level| from_f64(level / max)).to_vec())
    }

    fn assert_close(actual: &[Scalar], expected: &[Scalar]) {
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(expected) {
            assert!((a - e).abs() < from_f64(1e-6), "{actual:?} != {expected:?}");
        }
    }

    #[test]
    fn tiff_round_trip_keeps_the_values() {
        let file = TempFile::new("round-trip.tif");
        let image = image_at_depth(65535.0);
        save_image(&image, &file.0).unwrap();
        let loaded = load_image(&file.0).unwrap();
        assert_eq!((loaded.width, loaded.height), (2, 1));
        assert_close(&loaded.data, &image.data);
    }

    #[test]
    fn png_round_trip_decodes_the_srgb_gamma() {
        let file = TempFile::new("round-trip.png");
        let image = image_at_depth(255.0);
        save_image(&image, &file.0).unwrap();
        let loaded = load_image(&file.0).unwrap();
        let expected: Vec<Scalar> = image.data.iter().map(|&v| srgb_decode(v)).collect();
        assert_eq!((loaded.width, loaded.height), (2, 1));
        assert_close(&loaded.data, &expected);
    }

    #[test]
    fn quantize_rounds_a_tie_to_the_even_number() {
        // 0.3 * 255 is 76.5.
        let image = ImageBuf::from_data(1, 1, vec![from_f64(0.3); 3]);
        assert_eq!(to_u8(&image), [76; 3]);
    }

    #[test]
    fn unknown_output_extension_is_an_error_and_writes_no_file() {
        let file = TempFile::new("image.webp");
        let result = save_image(&image_at_depth(255.0), &file.0);
        assert!(
            matches!(result, Err(Error::UnsupportedOutput { extension }) if extension == "webp")
        );
        assert!(!file.0.exists());
        assert!(!has_output_extension(&file.0));
    }
}
