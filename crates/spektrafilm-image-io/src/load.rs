use std::path::Path;

use rawler::imgop::develop::{Intermediate, ProcessingStep, RawDevelop};
use rayon::prelude::*;
use spektrafilm_math::image::ImageBuf;
use spektrafilm_math::precision::{Scalar, from_f32, srgb_decode};

use crate::{Error, lowercase_extension};

/// The camera RAW extensions that `load_image` sends to `rawler`, in lowercase.
const RAW_EXTENSIONS: [&str; 30] = [
    "dng", "cr2", "cr3", "nef", "nrw", "arw", "srf", "sr2", "raf", "orf", "rw2", "pef", "ptx",
    "srw", "x3f", "iiq", "3fr", "ari", "bay", "crw", "dcr", "drf", "erf", "fff", "k25", "kdc",
    "mef", "mos", "mrw", "rwl",
];

/// The extensions that `load_image` accepts that are not camera RAW.
const STANDARD_EXTENSIONS: [&str; 3] = ["png", "tif", "tiff"];

/// All extensions that `load_image` accepts, in lowercase.
pub fn input_extensions() -> Vec<&'static str> {
    [&STANDARD_EXTENSIONS[..], &RAW_EXTENSIONS].concat()
}

/// Tell if the extension of `path` is a camera RAW extension.
fn is_raw(path: &Path) -> bool {
    RAW_EXTENSIONS.contains(&lowercase_extension(path).as_str())
}

/// Tell if `load_image` gives linear sRGB for `path`. This is true for PNG,
/// after the sRGB decode, and for RAW. The pipeline must then not decode the
/// gamma again.
pub fn loads_as_linear_srgb(path: &Path) -> bool {
    lowercase_extension(path) == "png" || is_raw(path)
}

/// Load a TIFF, PNG, or camera RAW file. The extension selects the decoder.
///
/// # Errors
///
/// Returns an error if the extension is unknown or if the file cannot be decoded.
pub fn load_image(path: &Path) -> Result<ImageBuf, Error> {
    if is_raw(path) {
        return load_raw(path);
    }
    let extension = lowercase_extension(path);
    match extension.as_str() {
        "tif" | "tiff" => load_standard(path, from_f32),
        "png" => load_standard(path, |v| srgb_decode(from_f32(v))),
        _ => Err(Error::UnsupportedInput { extension }),
    }
}

fn load_standard(
    path: &Path,
    to_linear: impl Fn(f32) -> Scalar + Sync + Send,
) -> Result<ImageBuf, Error> {
    let rgb = decode_no_limits(path)?.to_rgb32f();
    let (width, height) = rgb.dimensions();
    let data = rgb.into_raw().into_par_iter().map(to_linear).collect();
    Ok(ImageBuf::from_data(width, height, data))
}

/// Decode an image with the decoder's memory limits disabled. The
/// `image` crate caps allocation at 512 MiB by default, which rejects
/// large float TIFFs (a 60 MP 32-bit RGB frame alone is ~720 MiB). We
/// trust local files, so lift the cap.
fn decode_no_limits(path: &Path) -> Result<image::DynamicImage, Error> {
    let open_error = |source| Error::Open {
        path: path.to_path_buf(),
        source,
    };
    let mut reader = image::ImageReader::open(path)
        .map_err(open_error)?
        .with_guessed_format()
        .map_err(open_error)?;
    reader.no_limits();
    reader.decode().map_err(|source| Error::Decode {
        path: path.to_path_buf(),
        source,
    })
}

/// Decode a camera RAW file and return a **linear** image in sRGB primaries.
///
/// `RawDevelop::default()` already covers rescale → demosaic → crop → white
/// balance → camera→sRGB matrix. We drop the final `SRgb` gamma step, because
/// the pipeline applies its own sRGB encoding at the very end.
///
/// `rawler` does not support the "lossy DNG" files of Lightroom
/// (`ljpeg sof.precision 8`).
///
/// # Errors
///
/// Returns an error if `rawler` cannot decode or develop the file.
pub fn load_raw(path: &Path) -> Result<ImageBuf, Error> {
    let raw_error = |error: &dyn std::fmt::Debug| Error::Raw {
        message: format!("{error:?}"),
    };
    let raw = rawler::decode_file(path).map_err(|e| raw_error(&e))?;
    let mut develop = RawDevelop::default();
    develop
        .steps
        .retain(|step| !matches!(step, ProcessingStep::SRgb));
    let intermediate = develop
        .develop_intermediate(&raw)
        .map_err(|e| raw_error(&e))?;
    Ok(to_image_buf(intermediate))
}

fn to_image_buf(intermediate: Intermediate) -> ImageBuf {
    match intermediate {
        Intermediate::Monochrome(pixels) => {
            rgb_image(pixels.width, pixels.height, &pixels.data, |v| [*v; 3])
        }
        Intermediate::ThreeColor(pixels) => {
            rgb_image(pixels.width, pixels.height, &pixels.data, |px| *px)
        }
        Intermediate::FourColor(pixels) => {
            rgb_image(pixels.width, pixels.height, &pixels.data, |px| {
                [px[0], px[1], px[2]]
            })
        }
    }
}

/// Build an image from RAW pixels. Negative values become 0.
fn rgb_image<P: Sync>(
    width: usize,
    height: usize,
    pixels: &[P],
    to_rgb: impl Fn(&P) -> [f32; 3] + Sync + Send,
) -> ImageBuf {
    let data = pixels
        .par_iter()
        .flat_map_iter(|pixel| to_rgb(pixel).map(|v| from_f32(v.max(0.0))))
        .collect();
    ImageBuf::from_data(width as u32, height as u32, data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uppercase_raw_extension_selects_the_raw_decoder() {
        let path = Path::new("missing.CR2");
        assert!(is_raw(path));
        assert!(loads_as_linear_srgb(path));
        assert!(matches!(load_image(path), Err(Error::Raw { .. })));
    }

    #[test]
    fn unknown_input_extension_is_an_error() {
        let result = load_image(Path::new("image.webp"));
        assert!(
            matches!(result, Err(Error::UnsupportedInput { extension }) if extension == "webp")
        );
    }
}
