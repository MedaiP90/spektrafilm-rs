pub mod colorspace;
pub mod fft_conv;
pub mod gaussian;
pub mod gemm;
pub mod image;
pub mod interp;
pub mod lut;
pub mod matrix;
pub mod npy;
pub mod numpy_rng;
pub mod pchip3d;
pub mod precision;
pub mod spectral;
pub mod timing;
pub mod vforce;

pub use precision::Scalar;

/// The reason why a function of this crate fails.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    #[error("unknown color space: {name:?}")]
    UnknownColorSpace { name: String },
    #[error("unknown light source: {name:?}")]
    UnknownIlluminant { name: String },
    #[error("cannot read the .npy data")]
    ReadNpy { source: std::io::Error },
    #[error("not a .npy file")]
    NotNpy,
    #[error("invalid .npy file: {reason}")]
    InvalidNpy { reason: String },
}

// `#[from]` of thiserror gives code that Clippy rejects (`redundant_field_names`).
impl From<std::io::Error> for Error {
    fn from(source: std::io::Error) -> Self {
        Self::ReadNpy { source }
    }
}
