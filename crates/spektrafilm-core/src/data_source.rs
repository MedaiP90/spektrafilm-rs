//! Access to the data files of the engine: profiles, spectral tables, and filters.

use std::borrow::Cow;
use std::fs;
use std::io;
use std::path::PathBuf;

const PROFILES_DIR: &str = "profiles";
const PROFILE_EXTENSION: &str = ".json";

/// Gives the content of the data files, from a folder or from memory.
///
/// All paths are relative to the root of the data. They always use `/`, also on Windows.
pub trait DataSource {
    /// Give the bytes of the file at `path`.
    ///
    /// # Errors
    ///
    /// Returns an error that contains the path if the file is missing or not readable.
    fn read(&self, path: &str) -> Result<Cow<'_, [u8]>, DataError>;

    /// Give the stock of each profile in the source, in alphabetical order.
    ///
    /// The stock is the file name without `.json`.
    ///
    /// # Errors
    ///
    /// Returns an error if the source cannot list its profiles.
    fn profile_stocks(&self) -> Result<Vec<String>, DataError>;
}

/// A data file or folder that the engine cannot read.
#[derive(Debug, thiserror::Error)]
#[error("cannot read {path}: {source}")]
pub struct DataError {
    pub path: String,
    pub source: io::Error,
}

/// Reads the data files from a folder.
#[derive(Clone, Debug)]
pub struct DirSource {
    root: PathBuf,
}

impl DirSource {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    fn full_path(&self, path: &str) -> PathBuf {
        let mut full_path = self.root.clone();
        // Windows does not accept `/` in paths that start with `\\?\`.
        full_path.extend(path.split('/'));
        full_path
    }
}

impl DataSource for DirSource {
    fn read(&self, path: &str) -> Result<Cow<'_, [u8]>, DataError> {
        let full_path = self.full_path(path);
        match fs::read(&full_path) {
            Ok(bytes) => Ok(Cow::Owned(bytes)),
            Err(source) => Err(DataError {
                path: full_path.display().to_string(),
                source,
            }),
        }
    }

    fn profile_stocks(&self) -> Result<Vec<String>, DataError> {
        let profiles_dir = self.full_path(PROFILES_DIR);
        let entries = fs::read_dir(&profiles_dir).map_err(|source| DataError {
            path: profiles_dir.display().to_string(),
            source,
        })?;
        let mut stocks: Vec<String> = entries
            .flatten()
            .filter_map(|entry| {
                let file_name = entry.file_name();
                let stock = file_name.to_string_lossy();
                stock.strip_suffix(PROFILE_EXTENSION).map(str::to_owned)
            })
            .collect();
        stocks.sort();
        Ok(stocks)
    }
}

/// Give the path of a profile in a data source.
pub(crate) fn profile_path(stock: &str) -> String {
    format!("{PROFILES_DIR}/{stock}{PROFILE_EXTENSION}")
}

#[cfg(feature = "embedded-data")]
pub use embedded::EmbeddedSource;

#[cfg(feature = "embedded-data")]
mod embedded {
    use std::borrow::Cow;
    use std::io;

    use super::{DataError, DataSource, PROFILE_EXTENSION, PROFILES_DIR};

    /// Make a table of relative paths and file contents from the `data` folder.
    macro_rules! embed_files {
        ($($path:literal),* $(,)?) => {
            &[$((
                $path,
                include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/", $path)),
            )),*]
        };
    }

    static EMBEDDED_FILES: &[(&str, &[u8])] = embed_files![
        "filters/neutral_print_filters.json",
        "luts/spectral_upsampling/irradiance_xy_tc.npy",
        "profiles/fujifilm_c200.json",
        "profiles/fujifilm_crystal_archive_typeii.json",
        "profiles/fujifilm_pro_400h.json",
        "profiles/fujifilm_provia_100f.json",
        "profiles/fujifilm_velvia_100.json",
        "profiles/fujifilm_xtra_400.json",
        "profiles/kodak_2302.json",
        "profiles/kodak_2383.json",
        "profiles/kodak_2393.json",
        "profiles/kodak_doublex.json",
        "profiles/kodak_ektachrome_100.json",
        "profiles/kodak_ektacolor_edge.json",
        "profiles/kodak_ektar_100.json",
        "profiles/kodak_endura_premier.json",
        "profiles/kodak_gold_200.json",
        "profiles/kodak_kodachrome_64.json",
        "profiles/kodak_portra_160.json",
        "profiles/kodak_portra_400.json",
        "profiles/kodak_portra_800.json",
        "profiles/kodak_portra_800_push1.json",
        "profiles/kodak_portra_800_push2.json",
        "profiles/kodak_portra_endura.json",
        "profiles/kodak_supra_endura.json",
        "profiles/kodak_trix.json",
        "profiles/kodak_ultra_endura.json",
        "profiles/kodak_ultramax_400.json",
        "profiles/kodak_verita_200d.json",
        "profiles/kodak_vision3_200t.json",
        "profiles/kodak_vision3_250d.json",
        "profiles/kodak_vision3_500t.json",
        "profiles/kodak_vision3_50d.json",
    ];

    /// Reads the data files from the binary, so that the application needs no data folder.
    ///
    /// The source does not contain the table of the `arctic2026alpha02` upsampling method,
    /// because the table is large. That method gives an error with this source.
    ///
    /// # License
    ///
    /// The film and paper profiles are the work of Andrea Volpato. Their license is
    /// CC BY-SA 4.0, not the license of the code. An application that uses this source
    /// must show this license and this credit to its users, with a link to
    /// <https://github.com/andreavolpato/spektrafilm>. The full text is in
    /// `data/SPEKTRAFILM_LICENSE.txt`.
    #[derive(Clone, Copy, Debug, Default)]
    pub struct EmbeddedSource;

    impl DataSource for EmbeddedSource {
        fn read(&self, path: &str) -> Result<Cow<'_, [u8]>, DataError> {
            EMBEDDED_FILES
                .iter()
                .find(|(embedded_path, _)| *embedded_path == path)
                .map(|(_, bytes)| Cow::Borrowed(*bytes))
                .ok_or_else(|| DataError {
                    path: path.to_owned(),
                    source: io::Error::new(
                        io::ErrorKind::NotFound,
                        "the embedded data does not contain this file",
                    ),
                })
        }

        fn profile_stocks(&self) -> Result<Vec<String>, DataError> {
            let mut stocks: Vec<String> = EMBEDDED_FILES
                .iter()
                .filter_map(|(path, _)| {
                    path.strip_prefix(PROFILES_DIR)?
                        .strip_prefix('/')?
                        .strip_suffix(PROFILE_EXTENSION)
                })
                .map(str::to_owned)
                .collect();
            stocks.sort();
            Ok(stocks)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MISSING_PATH: &str = "profiles/missing.json";

    #[test]
    fn dir_source_gives_the_full_path_of_a_missing_file() {
        let source = DirSource::new("no_such_folder");

        let error = source.read(MISSING_PATH).unwrap_err().to_string();

        let full_path = PathBuf::from("no_such_folder")
            .join("profiles")
            .join("missing.json");
        assert!(error.contains(&full_path.display().to_string()), "{error}");
    }

    #[cfg(feature = "embedded-data")]
    #[test]
    fn embedded_source_gives_the_path_of_a_missing_file() {
        let error = EmbeddedSource.read(MISSING_PATH).unwrap_err().to_string();

        assert!(error.contains(MISSING_PATH), "{error}");
    }
}
