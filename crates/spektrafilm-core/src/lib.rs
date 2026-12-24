pub mod color_reference;
pub mod data;
pub mod data_source;
pub mod enlarger;
pub mod gamut_compression;
pub mod input_gamut;
pub mod mallett;
pub mod neutral_filters;
pub mod params;
pub mod pipeline;
pub mod print_morph;
pub mod profile;
pub mod spectral_service;
pub mod stages;

/// The reason why the engine cannot load its data or build a pipeline.
///
/// The text of an error does not contain the text of its source. Use
/// [`std::error::Error::source`] to show the full reason.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The name of a color space or of a light source is unknown.
    #[error(transparent)]
    Math(#[from] spektrafilm_math::Error),
    #[error("cannot read {path}")]
    ReadData {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("cannot parse profile {path}")]
    ParseProfile {
        path: String,
        #[source]
        source: serde_json::Error,
    },
    #[error("invalid profile: {reason}")]
    InvalidProfile { reason: &'static str },
    #[error("cannot load spectral table {path}")]
    LoadSpectralTable {
        path: String,
        #[source]
        source: spektrafilm_math::Error,
    },
    #[error("spectral table {path} must have the shape (N, N, {wavelengths}), got {shape:?}")]
    SpectralTableShape {
        path: String,
        wavelengths: usize,
        shape: Vec<usize>,
    },
    #[error("knee {name} must be {permitted}, got {value}")]
    InvalidGamutKnee {
        name: &'static str,
        permitted: &'static str,
        value: f32,
    },
    #[error(
        "unsupported density_curves_model type {model_type:?} (expected \"cdfs\"/\"norm_cdfs\")"
    )]
    UnsupportedDensityCurvesModel { model_type: String },
    #[error("invalid density_curves_model: {reason}")]
    InvalidDensityCurvesModel { reason: String },
    #[error("{name} must be {permitted}, got {value}")]
    InvalidPrintCurvesMorph {
        name: &'static str,
        permitted: &'static str,
        value: f64,
    },
}
