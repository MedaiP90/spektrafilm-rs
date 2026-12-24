/// Film and paper profile loading from JSON.
///
/// Mirrors Python `profiles/io.py`. Profiles contain spectral sensitivity data,
/// density curves, and metadata for each film stock and paper type.
use serde::Deserialize;
use std::path::Path;

use crate::data_source::{DataError, DataSource, DirSource, profile_path};

/// The print film for negative films that name no print stock (Double-X).
const DEFAULT_PRINT_STOCK: &str = "kodak_2302";

#[derive(Debug, Clone, Deserialize)]
pub struct Profile {
    pub metadata: ProfileMetadata,
    pub info: ProfileInfo,
    pub data: ProfileData,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ProfileMetadata {
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub copyright: String,
    #[serde(default)]
    pub created: String,
    #[serde(default)]
    pub license: String,
    #[serde(default)]
    pub citation: String,
    #[serde(default)]
    pub datasource: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ProfileInfo {
    pub stock: Option<String>,
    pub name: Option<String>,
    #[serde(rename = "type", default = "default_negative")]
    pub film_type: String,
    #[serde(default = "default_film")]
    pub support: String,
    #[serde(default = "default_filming")]
    pub stage: String,
    #[serde(rename = "use", default = "default_still")]
    pub usage: String,
    #[serde(default = "default_weak")]
    pub antihalation: String,
    pub target_print: Option<String>,
    #[serde(default = "default_color")]
    pub channel_model: String,
    #[serde(default = "default_status_m")]
    pub densitometer: String,
    #[serde(default = "default_log_sens")]
    pub log_sensitivity_density_over_min: f64,
    #[serde(default = "default_d55")]
    pub reference_illuminant: String,
    #[serde(default = "default_d50")]
    pub viewing_illuminant: String,
}

fn default_negative() -> String {
    "negative".into()
}
fn default_film() -> String {
    "film".into()
}
fn default_filming() -> String {
    "filming".into()
}
fn default_still() -> String {
    "still".into()
}
fn default_weak() -> String {
    "weak".into()
}
fn default_color() -> String {
    "color".into()
}
fn default_status_m() -> String {
    "status_M".into()
}
fn default_log_sens() -> f64 {
    0.2
}
fn default_d55() -> String {
    "D55".into()
}
fn default_d50() -> String {
    "D50".into()
}

#[derive(Debug, Clone, Deserialize)]
pub struct ProfileData {
    #[serde(default)]
    pub wavelengths: Vec<f64>,
    #[serde(default, deserialize_with = "deser_zero_matrix")]
    pub log_sensitivity: Vec<Vec<f64>>,
    #[serde(default, deserialize_with = "deser_zero_vec")]
    pub hanatos2025_adaptation_window_params: Vec<f64>,
    #[serde(default, deserialize_with = "deser_zero_matrix")]
    pub hanatos2025_adaptation_surface_params: Vec<Vec<f64>>,
    /// NaN-preserving: null values mean "no data at this wavelength"
    #[serde(default, deserialize_with = "deser_nullable_matrix")]
    pub channel_density: Vec<Vec<f64>>,
    /// NaN-preserving base+fog as stored in the JSON: one row per wavelength,
    /// with 1 column for colour profiles or N columns (one per development
    /// time) for B&W families. `base_density` below holds the resolved column.
    #[serde(
        rename = "base_density",
        default,
        deserialize_with = "deser_base_density_rows"
    )]
    pub base_density_rows: Vec<Vec<f64>>,
    /// Resolved base+fog spectrum (the selected development-time column of
    /// `base_density_rows`). `load_profile` selects the default column;
    /// `resolve_for_render` re-selects it from the chosen development time.
    #[serde(skip)]
    pub base_density: Vec<f64>,
    /// NaN-preserving
    #[serde(default, deserialize_with = "deser_nullable_vec")]
    pub midscale_neutral_density: Vec<f64>,
    #[serde(default)]
    pub log_exposure: Vec<f64>,
    #[serde(default, deserialize_with = "deser_zero_matrix")]
    pub density_curves: Vec<Vec<f64>>,
    #[serde(default, deserialize_with = "deser_zero_tensor")]
    pub density_curves_layers: Vec<Vec<Vec<f64>>>,
    /// Parametric fit of the density curves (sum-of-CDFs per channel), used by
    /// the print-curve morph. Absent on older profiles. On B&W profiles the
    /// first axis indexes development time instead of channels.
    #[serde(default)]
    pub density_curves_model: Option<DensityCurvesModel>,
    /// Development-time family axis (minutes), one entry per density-curves
    /// column on B&W profiles. Empty for colour profiles.
    #[serde(default, deserialize_with = "deser_zero_vec")]
    pub development_time: Vec<f64>,
}

/// Sum-of-CDFs parametric model of a profile's density curves.
///
/// `centers`, `amplitudes`, `sigmas` are each `[n_channels][n_layers]`. Each
/// channel's density is `sum_i amplitudes[i] * Phi((x - centers[i]) / sigmas[i])`,
/// where `Phi` is the (sign-flipped for positive stocks) standard-normal CDF.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct DensityCurvesModel {
    #[serde(default)]
    pub model_type: String,
    #[serde(default)]
    pub centers: Vec<Vec<f64>>,
    #[serde(default)]
    pub amplitudes: Vec<Vec<f64>>,
    #[serde(default)]
    pub sigmas: Vec<Vec<f64>>,
}

impl DensityCurvesModel {
    pub fn n_channels(&self) -> usize {
        self.centers.len()
    }
    pub fn n_layers(&self) -> usize {
        self.centers.first().map_or(0, Vec::len)
    }
}

/// Deserialize with null → 0.0 (for data that must be finite: sensitivity, density curves).
/// Whole-field `null` (B&W profiles null out unused fields) reads as empty.
fn deser_zero_vec<'de, D>(deserializer: D) -> Result<Vec<f64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let v: Option<Vec<Option<f64>>> = Deserialize::deserialize(deserializer)?;
    Ok(v.unwrap_or_default()
        .into_iter()
        .map(|x| x.unwrap_or(0.0))
        .collect())
}
fn deser_zero_matrix<'de, D>(deserializer: D) -> Result<Vec<Vec<f64>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let v: Option<Vec<Vec<Option<f64>>>> = Deserialize::deserialize(deserializer)?;
    Ok(v.unwrap_or_default()
        .into_iter()
        .map(|row| row.into_iter().map(|x| x.unwrap_or(0.0)).collect())
        .collect())
}
fn deser_zero_tensor<'de, D>(deserializer: D) -> Result<Vec<Vec<Vec<f64>>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let v: Option<Vec<Vec<Vec<Option<f64>>>>> = Deserialize::deserialize(deserializer)?;
    Ok(v.unwrap_or_default()
        .into_iter()
        .map(|m| {
            m.into_iter()
                .map(|r| r.into_iter().map(|x| x.unwrap_or(0.0)).collect())
                .collect()
        })
        .collect())
}

/// Deserialize with null → NaN (for spectral data where null means "no measurement").
/// Whole-field `null` reads as empty.
fn deser_nullable_vec<'de, D>(deserializer: D) -> Result<Vec<f64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let v: Option<Vec<Option<f64>>> = Deserialize::deserialize(deserializer)?;
    Ok(v.unwrap_or_default()
        .into_iter()
        .map(|x| x.unwrap_or(f64::NAN))
        .collect())
}

/// Deserialize a Vec<Vec<f64>> where elements may be null.
/// For channel_density, null means "no data at this wavelength" — we use NaN
/// to propagate this correctly through spectral calculations (matching Python).
fn deser_nullable_matrix<'de, D>(deserializer: D) -> Result<Vec<Vec<f64>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let v: Option<Vec<Vec<Option<f64>>>> = Deserialize::deserialize(deserializer)?;
    Ok(v.unwrap_or_default()
        .into_iter()
        .map(|row| row.into_iter().map(|x| x.unwrap_or(f64::NAN)).collect())
        .collect())
}

/// Base+fog density: accepts both the colour shape (1-D, one value per
/// wavelength) and the B&W development-time family shape (n_wl × N rows).
/// Normalized to one row per wavelength; nulls → NaN.
fn deser_base_density_rows<'de, D>(deserializer: D) -> Result<Vec<Vec<f64>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Row {
        One(Option<f64>),
        Many(Vec<Option<f64>>),
    }
    let v: Option<Vec<Row>> = Deserialize::deserialize(deserializer)?;
    Ok(v.unwrap_or_default()
        .into_iter()
        .map(|r| match r {
            Row::One(x) => vec![x.unwrap_or(f64::NAN)],
            Row::Many(xs) => xs.into_iter().map(|x| x.unwrap_or(f64::NAN)).collect(),
        })
        .collect())
}

impl Profile {
    pub fn is_negative(&self) -> bool {
        self.info.film_type == "negative"
    }
    pub fn is_positive(&self) -> bool {
        self.info.film_type == "positive"
    }
    pub fn is_paper(&self) -> bool {
        self.info.support == "paper"
    }
    pub fn is_color(&self) -> bool {
        self.info.channel_model == "color"
    }
    pub fn is_bw(&self) -> bool {
        self.info.channel_model == "bw"
    }
    pub fn is_filming(&self) -> bool {
        self.info.stage == "filming"
    }

    /// Get density curves as [N][3] f64 array for calibration precision.
    pub fn density_curves_f64(&self) -> Vec<[f64; 3]> {
        rows_to_channels(&self.data.density_curves)
    }

    /// Get log_exposure as f64 slice.
    pub fn log_exposure_f64(&self) -> Vec<f64> {
        self.data.log_exposure.clone()
    }

    /// Get density curves as [N][3] f32 array for fast interpolation.
    pub fn density_curves_f32(&self) -> Vec<[f32; 3]> {
        self.data
            .density_curves
            .iter()
            .map(|row| {
                [
                    row.get(0).copied().unwrap_or(0.0) as f32,
                    row.get(1).copied().unwrap_or(0.0) as f32,
                    row.get(2).copied().unwrap_or(0.0) as f32,
                ]
            })
            .collect()
    }

    /// Get log_exposure as f32 slice.
    pub fn log_exposure_f32(&self) -> Vec<f32> {
        self.data.log_exposure.iter().map(|&v| v as f32).collect()
    }

    /// Get log_sensitivity as [81][3] f64 array (precision-preserving).
    pub fn log_sensitivity_f64(&self) -> Vec<[f64; 3]> {
        rows_to_channels(&self.data.log_sensitivity)
    }

    /// Get the linear sensitivity `10^log_sensitivity` for each wavelength.
    /// A result that is not a number becomes 0, as `np.nan_to_num` does.
    pub fn sensitivity_f64(&self) -> Vec<[f64; 3]> {
        self.log_sensitivity_f64()
            .iter()
            .map(|row| {
                row.map(|log_value| {
                    let value = 10.0f64.powf(log_value);
                    if value.is_nan() { 0.0 } else { value }
                })
            })
            .collect()
    }

    /// Get the dye density of each channel for each wavelength.
    /// NaN stays NaN, because it means "no data at this wavelength".
    pub fn channel_density_f64(&self) -> Vec<[f64; 3]> {
        rows_to_channels(&self.data.channel_density)
    }
}

/// Convert profile rows to three channels. A channel that a row does not have
/// becomes 0.
fn rows_to_channels(rows: &[Vec<f64>]) -> Vec<[f64; 3]> {
    rows.iter()
        .map(|row| std::array::from_fn(|channel| row.get(channel).copied().unwrap_or(0.0)))
        .collect()
}

/// The way from a developed film to the final image.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OutputPath {
    /// Print the film on the paper or print film with this stock.
    Print { stock: String },
    /// Scan the film without a print.
    DirectScan,
}

impl ProfileInfo {
    /// Tell if the profile is a paper or a print film.
    ///
    /// `support` alone is not sufficient, because print films have the support `film`.
    pub fn is_print_material(&self) -> bool {
        self.support == "paper" || self.stage == "printing"
    }

    /// Give the correct output path of a film. The result has no meaning for a print material.
    ///
    /// A print of a positive film gives an inverted image, so the film type decides first.
    pub fn output_path(&self) -> OutputPath {
        if self.film_type == "positive" {
            return OutputPath::DirectScan;
        }
        let stock = self.target_print.as_deref().unwrap_or(DEFAULT_PRINT_STOCK);
        OutputPath::Print {
            stock: stock.to_owned(),
        }
    }
}

/// One profile in the list of a data source.
#[derive(Debug)]
pub struct ListedProfile {
    /// The key that loads the profile.
    pub stock: String,
    /// The name, the type, and the print stock, or the reason why the profile does not load.
    pub info: Result<ProfileInfo, ProfileError>,
}

/// List all films and papers of a data source, in the order of their stocks.
///
/// A damaged profile stays in the list with its error.
/// Use [`ProfileInfo::is_print_material`] to separate the films from the papers.
///
/// # Errors
///
/// Returns an error if the source cannot list its profiles.
pub fn list_profiles(source: &dyn DataSource) -> Result<Vec<ListedProfile>, DataError> {
    let stocks = source.profile_stocks()?;
    Ok(stocks
        .into_iter()
        .map(|stock| ListedProfile {
            info: load_profile_from(source, &stock).map(|profile| profile.info),
            stock,
        })
        .collect())
}

/// Load a profile from a JSON file on disk.
pub fn load_profile(path: &Path) -> Result<Profile, ProfileError> {
    let path_name = path.display().to_string();
    match std::fs::read(path) {
        Ok(bytes) => parse_profile(&bytes, path_name),
        Err(e) => Err(ProfileError::Io(path_name, e)),
    }
}

/// Parse and check the JSON text of a profile. `path_name` is for the error message.
fn parse_profile(json: &[u8], path_name: String) -> Result<Profile, ProfileError> {
    let mut profile: Profile =
        serde_json::from_slice(json).map_err(|e| ProfileError::Parse(path_name, e))?;
    validate_profile(&profile)?;
    // Resolve the default base+fog column so the field is usable straight
    // after load. `resolve_for_render` re-selects it for B&W development-time
    // families when a specific time is requested.
    let idx = development_time_index(&profile.data.development_time, None);
    profile.data.base_density = base_density_column(&profile.data.base_density_rows, idx);
    Ok(profile)
}

/// Load a profile by stock name from a data directory.
pub fn load_profile_by_name(data_dir: &Path, stock: &str) -> Result<Profile, ProfileError> {
    load_profile_from(&DirSource::new(data_dir), stock)
}

/// Load a profile by stock name from a data source.
///
/// # Errors
///
/// Returns an error if the profile is missing, is not valid JSON, or has inconsistent data.
pub fn load_profile_from(source: &dyn DataSource, stock: &str) -> Result<Profile, ProfileError> {
    let path = profile_path(stock);
    let bytes = source
        .read(&path)
        .map_err(|e| ProfileError::Io(e.path, e.source))?;
    parse_profile(&bytes, path)
}

/// Index into a development-time family: nearest entry to `requested` by
/// absolute difference, or the floor-middle entry when unset. Mirrors
/// Python `select_development_time` (`None` → `(N-1)//2`, else nearest).
/// Public so the GUI's picker resolves the selection identically.
pub fn development_time_index(times: &[f64], requested: Option<f64>) -> usize {
    if times.len() <= 1 {
        return 0;
    }
    match requested {
        Some(t) => times
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                (*a - t)
                    .abs()
                    .partial_cmp(&(*b - t).abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(i, _)| i)
            .unwrap_or(0),
        None => (times.len() - 1) / 2,
    }
}

/// Extract one column of the per-wavelength base-density rows (clamping the
/// index for single-column colour profiles).
fn base_density_column(rows: &[Vec<f64>], idx: usize) -> Vec<f64> {
    rows.iter()
        .map(|row| {
            let i = idx.min(row.len().saturating_sub(1));
            row.get(i).copied().unwrap_or(f64::NAN)
        })
        .collect()
}

/// Resolve a profile for rendering: collapse a B&W development-time family
/// to the requested time and broadcast the single channel onto the engine's
/// 3-channel layout. Colour profiles pass through untouched.
///
/// Mirrors upstream's `select_development_time` (nearest entry; default the
/// floor-middle of the family) followed by its `n_channels == 1` semantics:
/// the engine runs the same per-channel math on identical replicated
/// channels, while `channel_density` becomes `[dye, 0, 0]` so every spectral
/// integration computes exactly the upstream single-channel
/// `density · dye_spectrum` (the G/B lanes carry no spectral weight).
pub fn resolve_for_render(mut profile: Profile, development_time: Option<f64>) -> Profile {
    if !profile.is_bw() {
        return profile;
    }
    let idx = development_time_index(&profile.data.development_time, development_time);
    let d = &mut profile.data;

    // 1. Collapse the development-time family (columns of density_curves,
    //    base_density, and rows of the curves model) to the chosen entry.
    for row in &mut d.density_curves {
        let i = idx.min(row.len().saturating_sub(1));
        *row = vec![row.get(i).copied().unwrap_or(0.0)];
    }
    d.base_density = base_density_column(&d.base_density_rows, idx);
    d.base_density_rows = d.base_density.iter().map(|&v| vec![v]).collect();
    if let Some(model) = &mut d.density_curves_model {
        let pick = |m: &[Vec<f64>]| -> Vec<Vec<f64>> {
            m.get(idx.min(m.len().saturating_sub(1)))
                .cloned()
                .map(|row| vec![row])
                .unwrap_or_default()
        };
        model.centers = pick(&model.centers);
        model.amplitudes = pick(&model.amplitudes);
        model.sigmas = pick(&model.sigmas);
    }
    // Layers are n_le × n_layers × n_times on B&W families (upstream slices
    // `[:, :, idx]`). Unconsumed by the runtime today, but collapse anyway so
    // no future consumer reads the stale family.
    for layer_row in &mut d.density_curves_layers {
        for layer in layer_row.iter_mut() {
            let i = idx.min(layer.len().saturating_sub(1));
            *layer = vec![layer.get(i).copied().unwrap_or(0.0)];
        }
    }
    if !d.development_time.is_empty() {
        let i = idx.min(d.development_time.len() - 1);
        d.development_time = vec![d.development_time[i]];
    }

    // 2. Broadcast the single channel to the 3-channel engine layout.
    for row in &mut d.log_sensitivity {
        let s = row.first().copied().unwrap_or(0.0);
        *row = vec![s, s, s];
    }
    for row in &mut d.density_curves {
        let v = row.first().copied().unwrap_or(0.0);
        *row = vec![v, v, v];
    }
    for row in &mut d.channel_density {
        let c = row.first().copied().unwrap_or(f64::NAN);
        *row = vec![c, 0.0, 0.0];
    }
    if let Some(model) = &mut d.density_curves_model {
        let bcast = |m: &mut Vec<Vec<f64>>| {
            if let Some(row) = m.first().cloned() {
                *m = vec![row.clone(), row.clone(), row];
            }
        };
        bcast(&mut model.centers);
        bcast(&mut model.amplitudes);
        bcast(&mut model.sigmas);
    }
    profile
}

fn validate_profile(profile: &Profile) -> Result<(), ProfileError> {
    let data = &profile.data;
    if data.log_exposure.is_empty() {
        return Err(ProfileError::Validation("log_exposure is empty".into()));
    }
    if data.density_curves.len() != data.log_exposure.len() {
        return Err(ProfileError::Validation(
            "density_curves length must match log_exposure length".into(),
        ));
    }
    if profile.is_bw() {
        // B&W: one sensitivity/dye channel; density-curve columns index the
        // development-time family (validated against its length when present).
        if data.log_sensitivity.iter().any(|r| r.len() != 1) {
            return Err(ProfileError::Validation(
                "bw profile log_sensitivity must have exactly 1 channel".into(),
            ));
        }
        if data.channel_density.iter().any(|r| r.len() != 1) {
            return Err(ProfileError::Validation(
                "bw profile channel_density must have exactly 1 channel".into(),
            ));
        }
        let n_times = data.development_time.len().max(1);
        if data.density_curves.iter().any(|r| r.len() != n_times) {
            return Err(ProfileError::Validation(
                "bw profile density_curves columns must match development_time length".into(),
            ));
        }
        if data
            .base_density_rows
            .iter()
            .any(|r| r.len() != 1 && r.len() != n_times)
        {
            return Err(ProfileError::Validation(
                "bw profile base_density columns must be 1 or match development_time".into(),
            ));
        }
    }
    Ok(())
}

#[derive(Debug, thiserror::Error)]
pub enum ProfileError {
    #[error("loading profile {0}: {1}")]
    Io(String, std::io::Error),
    #[error("parsing profile {0}: {1}")]
    Parse(String, serde_json::Error),
    #[error("invalid profile: {0}")]
    Validation(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each film in `data/profiles/` with its print stock. `None` is a direct scan.
    const FILM_OUTPUTS: &[(&str, Option<&str>)] = &[
        ("fujifilm_c200", Some("fujifilm_crystal_archive_typeii")),
        ("fujifilm_pro_400h", Some("fujifilm_crystal_archive_typeii")),
        ("fujifilm_provia_100f", None),
        ("fujifilm_velvia_100", None),
        ("fujifilm_xtra_400", Some("fujifilm_crystal_archive_typeii")),
        ("kodak_doublex", Some("kodak_2302")),
        ("kodak_ektachrome_100", None),
        ("kodak_ektar_100", Some("kodak_portra_endura")),
        ("kodak_gold_200", Some("kodak_portra_endura")),
        ("kodak_kodachrome_64", None),
        ("kodak_portra_160", Some("kodak_portra_endura")),
        ("kodak_portra_400", Some("kodak_portra_endura")),
        ("kodak_portra_800", Some("kodak_portra_endura")),
        ("kodak_portra_800_push1", Some("kodak_portra_endura")),
        ("kodak_portra_800_push2", Some("kodak_portra_endura")),
        ("kodak_trix", None),
        ("kodak_ultramax_400", Some("kodak_portra_endura")),
        ("kodak_verita_200d", Some("kodak_2383")),
        ("kodak_vision3_200t", Some("kodak_2383")),
        ("kodak_vision3_250d", Some("kodak_2383")),
        ("kodak_vision3_500t", Some("kodak_2383")),
        ("kodak_vision3_50d", Some("kodak_2383")),
    ];

    const PRINT_MATERIALS: &[&str] = &[
        "fujifilm_crystal_archive_typeii",
        "kodak_2302",
        "kodak_2383",
        "kodak_2393",
        "kodak_ektacolor_edge",
        "kodak_endura_premier",
        "kodak_portra_endura",
        "kodak_supra_endura",
        "kodak_ultra_endura",
    ];

    /// The information of all profiles in `data/profiles/`: films, then print materials.
    fn listed_films_and_prints() -> (Vec<ProfileInfo>, Vec<ProfileInfo>) {
        let data_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
        list_profiles(&DirSource::new(data_dir))
            .unwrap()
            .into_iter()
            .map(|listed| listed.info.unwrap())
            .partition(|info| !info.is_print_material())
    }

    #[test]
    fn each_film_has_the_correct_output_path() {
        let (films, _) = listed_films_and_prints();

        let actual: Vec<_> = films
            .iter()
            .map(|film| (film.stock.clone().unwrap(), film.output_path()))
            .collect();

        let expected: Vec<_> = FILM_OUTPUTS
            .iter()
            .map(|(film, print)| {
                let output_path = match print {
                    Some(stock) => OutputPath::Print {
                        stock: (*stock).to_owned(),
                    },
                    None => OutputPath::DirectScan,
                };
                ((*film).to_owned(), output_path)
            })
            .collect();
        assert_eq!(actual, expected);
    }

    #[test]
    fn list_separates_print_materials_from_films() {
        let (_, prints) = listed_films_and_prints();

        let stocks: Vec<_> = prints
            .iter()
            .map(|info| info.stock.as_deref().unwrap())
            .collect();

        assert_eq!(stocks, PRINT_MATERIALS);
    }

    #[test]
    fn missing_profile_gives_an_error_with_its_path() {
        let error = load_profile_by_name(Path::new("no_such_folder"), "missing").unwrap_err();

        let path = Path::new("no_such_folder")
            .join("profiles")
            .join("missing.json");
        assert!(
            error.to_string().contains(&path.display().to_string()),
            "{error}"
        );
    }

    fn data_profile(name: &str) -> Option<Profile> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join(format!("data/profiles/{name}.json"));
        if !path.exists() {
            eprintln!("Skipping test — profile not found at {}", path.display());
            return None;
        }
        Some(load_profile(&path).unwrap())
    }

    /// B&W profiles carry whole-field nulls, single-channel arrays, and a
    /// development-time family — all of which the loader must accept.
    #[test]
    fn loads_bw_development_time_family() {
        let Some(p) = data_profile("kodak_doublex") else {
            return;
        };
        assert!(p.is_bw());
        assert_eq!(p.data.development_time, vec![4.0, 5.0, 6.5, 9.0, 12.0]);
        assert!(p.data.log_sensitivity.iter().all(|r| r.len() == 1));
        assert!(p.data.density_curves.iter().all(|r| r.len() == 5));
        assert!(p.data.base_density_rows.iter().all(|r| r.len() == 5));
        // load_profile resolves the default (floor-middle) base column.
        assert_eq!(p.data.base_density.len(), 81);
        // Whole-field nulls parse as empty.
        assert!(p.data.midscale_neutral_density.is_empty());
        assert!(p.data.hanatos2025_adaptation_window_params.is_empty());
    }

    /// Resolving collapses the family to the requested (nearest) time and
    /// broadcasts the single channel to the 3-channel engine layout with the
    /// `[dye, 0, 0]` spectral encoding.
    #[test]
    fn resolve_bw_selects_time_and_broadcasts() {
        let Some(p) = data_profile("kodak_doublex") else {
            return;
        };
        // 10.0 is nearest to 9.0 (index 3).
        let want_curve: Vec<f64> = p.data.density_curves.iter().map(|r| r[3]).collect();
        let r = resolve_for_render(p, Some(10.0));
        assert_eq!(r.data.development_time, vec![9.0]);
        assert!(
            r.data
                .log_sensitivity
                .iter()
                .all(|row| row.len() == 3 && row[0] == row[1] && row[1] == row[2])
        );
        for (row, want) in r.data.density_curves.iter().zip(&want_curve) {
            assert_eq!(row.len(), 3);
            assert_eq!(row[0], *want);
            assert_eq!(row[0], row[1]);
            assert_eq!(row[1], row[2]);
        }
        // Spectral dye encoding: [dye, 0, 0] so every integration computes
        // the upstream single-channel density · dye_spectrum.
        assert!(
            r.data
                .channel_density
                .iter()
                .all(|row| row.len() == 3 && row[1] == 0.0 && row[2] == 0.0)
        );
        let model = r.data.density_curves_model.as_ref().unwrap();
        assert_eq!(model.n_channels(), 3);
        assert_eq!(model.centers[0], model.centers[1]);
    }

    /// The spectral conversions must keep the three meanings of a missing value
    /// apart: a NaN density, a NaN sensitivity, and a channel that is not there.
    #[test]
    fn spectral_conversions_handle_missing_values() {
        let Some(mut p) = data_profile("kodak_portra_400") else {
            return;
        };
        p.data.log_sensitivity = vec![vec![2.0, f64::NAN, 0.0], vec![1.0]];
        p.data.channel_density = vec![vec![0.5, f64::NAN, 0.25], vec![0.75]];

        assert_eq!(p.sensitivity_f64(), [[100.0, 0.0, 1.0], [10.0, 1.0, 1.0]]);
        let density = p.channel_density_f64();
        assert!(density[0][1].is_nan());
        assert_eq!([density[0][0], density[0][2]], [0.5, 0.25]);
        assert_eq!(density[1], [0.75, 0.0, 0.0]);
    }

    /// Colour profiles pass through `resolve_for_render` untouched.
    #[test]
    fn resolve_is_identity_for_colour() {
        let Some(p) = data_profile("kodak_gold_200") else {
            return;
        };
        let before = p.data.density_curves.clone();
        let r = resolve_for_render(p, Some(5.0));
        assert!(!r.is_bw());
        assert_eq!(r.data.density_curves, before);
    }

    #[test]
    fn test_load_kodak_portra_400() {
        // This test requires the data directory to be present
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("data/profiles/kodak_portra_400.json");
        if !path.exists() {
            eprintln!("Skipping test — profile not found at {}", path.display());
            return;
        }
        let profile = load_profile(&path).unwrap();
        assert_eq!(profile.info.stock.as_deref(), Some("kodak_portra_400"));
        assert_eq!(profile.info.film_type, "negative");
        assert_eq!(profile.info.support, "film");
        assert_eq!(profile.data.wavelengths.len(), 81);
        assert_eq!(profile.data.log_exposure.len(), 256);
        assert_eq!(profile.data.density_curves.len(), 256);
    }
}
