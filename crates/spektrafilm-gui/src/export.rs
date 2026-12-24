//! Writes the result to disk: saves the preview render, or runs the f64 CLI as a
//! child process for the export.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use eframe::egui;
use spektrafilm_core::params::RuntimeParams;

use crate::App;

/// One in-flight f64 export. The worker thread owns the child
/// process and polls `cancel` in its wait loop. On completion the
/// worker sends `Ok((outcome, elapsed_seconds, output_filename))` or the error.
/// The join handle is held so we can `join()` after consuming the
/// message and on `on_exit` to drain the worker before the process dies.
pub(super) struct ExportJob {
    rx: mpsc::Receiver<Result<(ExportOutcome, f32, String)>>,
    pub(super) handle: Option<JoinHandle<()>>,
    pub(super) cancel: Arc<AtomicBool>,
    started_at: Instant,
}

/// How an export without an error ended.
#[derive(Debug, PartialEq)]
enum ExportOutcome {
    Finished,
    Cancelled,
}

/// The files, profiles, and parameters of one f64 export.
struct ExportRequest {
    cli_path: PathBuf,
    input: PathBuf,
    output: PathBuf,
    film: String,
    paper: String,
    params: RuntimeParams,
    data_dir: PathBuf,
}

impl App {
    /// Open a save dialog and write the most recent rendered output to
    /// disk. Suggested filename is the input stem + the chosen film
    /// stock + the chosen extension; default extension is PNG (8-bit
    /// sRGB-encoded, matching what's on screen).
    pub(super) fn save_dialog(&mut self) {
        let Some(out) = self.output_image.clone() else {
            self.status = "Nothing to save yet — load an image first.".into();
            return;
        };
        let default_name = match &self.image_path {
            Some(p) => {
                let stem = p
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("spektrafilm");
                format!("{stem}_{}_spektra.png", self.film_name)
            }
            None => "spektrafilm.png".into(),
        };
        let Some(path) = pick_output_path(default_name) else {
            return;
        };
        let t = Instant::now();
        match spektrafilm_image_io::save_image(&out, &path).map_err(anyhow::Error::from) {
            Ok(()) => {
                self.status = format!(
                    "Saved {} in {:.0} ms",
                    path.file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("(file)"),
                    t.elapsed().as_secs_f32() * 1000.0
                );
            }
            Err(e) => {
                self.status = format!("Save error: {e:#}");
            }
        }
    }

    /// Export the current frame by subprocessing the f64-built
    /// `spektrafilm` CLI. The GUI runs the pipeline at f32 on the GPU
    /// for fast iteration; export re-runs the pipeline at f64 (CPU)
    /// using the same params and writes a standard PNG/TIFF/JPEG.
    ///
    /// The f64 CLI is located via, in order: `$SPEKTRAFILM_F64_CLI`,
    /// then `spektrafilm-f64` on `PATH`, then `target/release/spektrafilm-f64`
    /// relative to `CARGO_MANIFEST_DIR`. Build it with
    /// `cargo build --release --features precision-f64 -p spektrafilm-cli`
    /// and either rename / symlink it to `spektrafilm-f64` or set the env var.
    pub(super) fn export_dialog(&mut self, ctx: &egui::Context) {
        let Some(input_path) = self.image_path.clone() else {
            self.status = "Load an image before exporting.".into();
            return;
        };
        let cli_path = match locate_f64_cli() {
            Ok(p) => p,
            Err(e) => {
                self.status = format!("Export: {e:#}");
                return;
            }
        };
        let stem = input_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("spektrafilm");
        let default_name = format!("{stem}_{}_spektra_f64.png", self.film_name);
        let Some(out_path) = pick_output_path(default_name) else {
            return;
        };

        // Spawn the export on a worker thread so the egui event loop
        // keeps drawing. The cancel flag is shared with the worker so
        // the Cancel button (and `on_exit`) can kill the child cleanly
        // instead of letting it orphan after the GUI window closes.
        //
        // Enlarger + scanner LUTs are toggled on for the export only.
        // The GUI preview runs on wgpu (fast at full spectral
        // integration; LUT round-trip via CPU PCHIP would only slow
        // it down), but the f64 CPU export gets a 5-10× speedup from
        // the LUT path — matching Python's typical export config.
        let mut params = self.params.clone();
        params.settings.use_enlarger_lut = true;
        params.settings.use_scanner_lut = true;
        let request = ExportRequest {
            cli_path,
            input: input_path,
            output: out_path,
            film: self.film_name.clone(),
            paper: self.print_name.clone(),
            params,
            data_dir: self.data_dir.clone(),
        };
        let (tx, rx) = mpsc::channel();
        let ctx_for_worker = ctx.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_for_worker = Arc::clone(&cancel);
        let started_at = Instant::now();
        let handle = std::thread::Builder::new()
            .name("spektrafilm-export".into())
            .spawn(move || {
                let res = run_f64_export(&request, &cancel_for_worker);
                let name = request
                    .output
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("(file)")
                    .to_string();
                let msg = res.map(|outcome| (outcome, started_at.elapsed().as_secs_f32(), name));
                let _ = tx.send(msg);
                ctx_for_worker.request_repaint();
            })
            .expect("OS thread spawn");
        self.status = "Exporting at f64 (CPU)…".into();
        self.export_job = Some(ExportJob {
            rx,
            handle: Some(handle),
            cancel,
            started_at,
        });
    }

    /// Request cancellation of the in-flight export. The worker thread
    /// observes the flag in its `try_wait` poll loop and SIGKILLs the
    /// child; `poll_export_job` then drains the resulting error message
    /// on the next `update()` tick.
    pub(super) fn cancel_export(&mut self) {
        let Some(job) = self.export_job.as_ref() else {
            return;
        };
        if !job.cancel.swap(true, Ordering::SeqCst) {
            self.status = "Cancelling export…".into();
        }
    }

    /// Called once per `update()`. If the export is still in-flight,
    /// refreshes the status with elapsed time and requests a repaint a
    /// second from now (so the timer ticks without us busy-looping).
    /// If the job finished, drains the result into the status bar and
    /// joins the worker thread.
    pub(super) fn poll_export_job(&mut self, ctx: &egui::Context) {
        let Some(job) = self.export_job.as_mut() else {
            return;
        };
        let msg = match job.rx.try_recv() {
            Ok(m) => m,
            Err(mpsc::TryRecvError::Empty) => {
                let secs = job.started_at.elapsed().as_secs();
                self.status = if job.cancel.load(Ordering::SeqCst) {
                    format!("Cancelling export… ({secs}s)")
                } else {
                    format!("Exporting at f64 (CPU)… ({secs}s)")
                };
                ctx.request_repaint_after(Duration::from_secs(1));
                return;
            }
            Err(mpsc::TryRecvError::Disconnected) => {
                self.status = "Export error: worker thread vanished".into();
                self.export_job = None;
                return;
            }
        };
        if let Some(h) = job.handle.take() {
            let _ = h.join();
        }
        self.export_job = None;
        self.status = match msg {
            Ok((ExportOutcome::Cancelled, ..)) => "Export cancelled.".into(),
            Ok((ExportOutcome::Finished, secs, name)) => {
                format!("Exported (f64 CPU) {name} in {secs:.1} s")
            }
            Err(e) => format!("Export error: {e:#}"),
        };
    }
}

/// Ask for an output path until its extension is one that `save_image` accepts.
/// The dialog opens again with `.png` at the end of the name. Thus the dialog,
/// not this function, asks before it replaces a file.
fn pick_output_path(mut file_name: String) -> Option<PathBuf> {
    let mut title = "Save image";
    let mut folder: Option<PathBuf> = None;
    loop {
        let mut dialog = rfd::FileDialog::new()
            .set_title(title)
            .add_filter("Image", &spektrafilm_image_io::OUTPUT_EXTENSIONS)
            .set_file_name(&file_name);
        if let Some(folder) = &folder {
            dialog = dialog.set_directory(folder);
        }
        let path = dialog.save_file()?;
        if spektrafilm_image_io::has_output_extension(&path) {
            return Some(path);
        }
        title = "Use a PNG, TIFF, or JPEG extension";
        file_name = format!("{}.png", path.file_name()?.to_string_lossy());
        folder = path.parent().map(Path::to_path_buf);
    }
}

/// Locate the f64-built `spektrafilm` CLI binary. Search order:
///   1. `$SPEKTRAFILM_F64_CLI` — explicit override, full path.
///   2. `spektrafilm-f64` next to the running GUI executable (release
///      builds: both binaries live in `target/release/`).
///   3. `spektrafilm-f64` on `$PATH`.
///   4. `target/release/spektrafilm-f64` relative to `CARGO_MANIFEST_DIR`
///      (handy when running via `cargo run`).
///
/// Returns a path that exists and is executable, or an explanatory
/// error pointing to the build command.
fn locate_f64_cli() -> Result<PathBuf> {
    if let Ok(p) = std::env::var("SPEKTRAFILM_F64_CLI") {
        let path = PathBuf::from(&p);
        if path.is_file() {
            return Ok(path);
        }
        bail!("SPEKTRAFILM_F64_CLI points at {p} but no such file");
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        for name in f64_cli_names() {
            let p = dir.join(name);
            if p.is_file() {
                return Ok(p);
            }
        }
    }
    for name in f64_cli_names() {
        if let Some(p) = which_on_path(name) {
            return Ok(p);
        }
    }
    if let Ok(manifest) = std::env::var("CARGO_MANIFEST_DIR") {
        for name in f64_cli_names() {
            let p = PathBuf::from(&manifest)
                .join("..")
                .join("..")
                .join("target")
                .join("release")
                .join(name);
            if p.is_file() {
                return Ok(p);
            }
        }
    }
    bail!(
        "no f64 CLI found. Build it with \
         `cargo build --release --features precision-f64 -p spektrafilm-cli`, \
         rename `target/release/spektrafilm` to `spektrafilm-f64`, \
         and either put it on PATH or set $SPEKTRAFILM_F64_CLI."
    )
}

fn f64_cli_names() -> &'static [&'static str] {
    if cfg!(windows) {
        &["spektrafilm-f64.exe", "spektrafilm-f64"]
    } else {
        &["spektrafilm-f64"]
    }
}

/// Minimal PATH lookup so we don't pull in the `which` crate for one call.
fn which_on_path(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// RAII guard so the params tempfile is unlinked on every code path
/// (early `?` return, panic during `Command::output`, normal exit).
/// Without this, a failed `serde_json::to_writer` or a panic mid-spawn
/// would leak user-state JSON into the OS temp dir.
struct TempPath(PathBuf);

impl Drop for TempPath {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Run the f64 CLI as a child process. Writes the current
/// `RuntimeParams` to a temp JSON file, invokes
/// `spektrafilm-f64 process …`, polls for completion while watching
/// `cancel`, and surfaces the CLI's stderr verbatim on failure. If
/// `cancel` is set the child is SIGKILLed and `ExportOutcome::Cancelled` is
/// returned — this prevents the orphan-process / system-freeze bug
/// where closing the GUI mid-export left the CPU pipeline running.
fn run_f64_export(request: &ExportRequest, cancel: &AtomicBool) -> Result<ExportOutcome> {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let temp = TempPath(std::env::temp_dir().join(format!(
        "spektrafilm-export-{}-{nanos}.json",
        std::process::id()
    )));
    {
        let f = std::fs::File::create(&temp.0)
            .with_context(|| format!("creating params tempfile {}", temp.0.display()))?;
        serde_json::to_writer(std::io::BufWriter::new(f), &request.params)
            .context("serializing params to JSON")?;
    }

    let mut cmd = std::process::Command::new(&request.cli_path);
    // Force the CPU backend: the wgpu shaders run f32 even in a
    // precision-f64 build (WGSL has no f64). Letting the child default
    // to GPU would silently demote the export back to f32 math.
    cmd.env("SPEKTRAFILM_BACKEND", "cpu")
        .arg("process")
        .arg(&request.input)
        .arg("-o")
        .arg(&request.output)
        .arg("--film")
        .arg(&request.film)
        .arg("--paper")
        .arg(&request.paper)
        .arg("--params")
        .arg(&temp.0)
        .arg("--data-dir")
        .arg(&request.data_dir)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    if request.params.io.scan_film {
        cmd.arg("--scan-film");
    }

    let mut child = cmd
        .spawn()
        .with_context(|| format!("spawning {}", request.cli_path.display()))?;

    // Poll loop. 100 ms is responsive to a Cancel click without
    // burning CPU while the export grinds through CPU f64 math.
    let status = loop {
        if let Some(s) = child.try_wait().context("waiting for f64 CLI")? {
            break s;
        }
        if cancel.load(Ordering::SeqCst) {
            let _ = child.kill();
            let _ = child.wait();
            return Ok(ExportOutcome::Cancelled);
        }
        std::thread::sleep(Duration::from_millis(100));
    };

    // The child has exited; piped buffers are drained safely.
    let mut stderr_buf = String::new();
    if let Some(mut s) = child.stderr.take() {
        use std::io::Read;
        let _ = s.read_to_string(&mut stderr_buf);
    }

    if !status.success() {
        let trimmed = stderr_buf.trim();
        let code = status
            .code()
            .map(|c| c.to_string())
            .unwrap_or_else(|| "(signal)".into());
        bail!(
            "f64 CLI exited {code} — {}",
            if trimmed.is_empty() {
                "(no stderr)"
            } else {
                trimmed
            }
        );
    }
    Ok(ExportOutcome::Finished)
}

#[cfg(all(test, unix))]
mod tests {
    use std::fs;
    use std::os::unix::fs::PermissionsExt;

    use super::*;

    /// Run an export with a shell script in place of the f64 CLI.
    fn export_with(script: &str, cancel: bool) -> Result<ExportOutcome> {
        let cli = TempPath(
            std::env::temp_dir().join(format!("spektrafilm-export-test-{}.sh", std::process::id())),
        );
        fs::write(&cli.0, format!("#!/bin/sh\n{script}\n")).unwrap();
        fs::set_permissions(&cli.0, fs::Permissions::from_mode(0o755)).unwrap();
        let request = ExportRequest {
            cli_path: cli.0.clone(),
            input: "in.png".into(),
            output: "out.png".into(),
            film: "film".into(),
            paper: "paper".into(),
            params: RuntimeParams::default(),
            data_dir: "data".into(),
        };
        run_f64_export(&request, &AtomicBool::new(cancel))
    }

    /// The text of a failure must not make it look like a cancelled export.
    #[test]
    fn only_the_cancel_flag_gives_a_cancelled_export() {
        let cancelled = export_with("exec sleep 30", true).unwrap();
        assert_eq!(cancelled, ExportOutcome::Cancelled);

        let error = export_with("echo 'job cancelled' >&2; exit 1", false).unwrap_err();
        assert!(error.to_string().contains("job cancelled"), "{error}");
    }
}
