//! Load and save image files for the command line tool and the GUI.
//!
//! The engine crates must not depend on this crate, because an application
//! that uses the engine can have its own RAW decoder.

mod load;
mod save;

pub use load::{input_extensions, load_image, load_raw, loads_as_linear_srgb};
pub use save::{OUTPUT_EXTENSIONS, has_output_extension, save_image};

use std::path::{Path, PathBuf};

/// The reason why an image file cannot be loaded or saved.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    #[error("unsupported image format: .{extension} (supported: tiff, png, raw)")]
    UnsupportedInput { extension: String },
    #[error("unsupported output format: .{extension} (supported: tiff, png, jpg)")]
    UnsupportedOutput { extension: String },
    #[error("opening image: {}", path.display())]
    Open {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("decoding image: {}", path.display())]
    Decode {
        path: PathBuf,
        source: image::ImageError,
    },
    #[error("RAW decode failed: {message}")]
    Raw { message: String },
    #[error("creating image: {}", path.display())]
    Create {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("saving image: {}", path.display())]
    Save {
        path: PathBuf,
        source: image::ImageError,
    },
}

/// The extension of `path` in lowercase, or an empty text.
fn lowercase_extension(path: &Path) -> String {
    path.extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or("")
        .to_lowercase()
}
