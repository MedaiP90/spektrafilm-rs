//! The wgpu device of the backend: setup, limits, and errors.

use super::compute_pass::TILE_SIZE;
use super::{GpuError, WgpuBackend};

/// Largest number of invocations per workgroup of the per-pixel shaders.
const MAX_WORKGROUP_SIZE: u32 = 1024;

/// Invocations per workgroup of the shaders with a fixed size: 256 in
/// `max_reduce.wgsl`, and 16×16 in the blur shaders.
const MIN_WORKGROUP_SIZE: u32 = 256;

/// Largest number of storage buffers of one shader (`scan_spectral.wgsl`).
const MAX_STORAGE_BUFFERS: u32 = 8;

/// Errors that wgpu gives to callbacks and not to the function that failed.
#[derive(Default)]
struct DeviceErrors {
    /// shortcut: this list only grows, add a limit if failures become frequent.
    messages: Vec<String>,
    is_lost: bool,
}

/// Gives the errors of a wgpu device to its [`WgpuBackend`], which then
/// finishes the render on the CPU. Clones report to the same backend.
#[derive(Clone, Default)]
pub struct GpuErrorReporter {
    errors: std::sync::Arc<std::sync::Mutex<DeviceErrors>>,
}

impl GpuErrorReporter {
    /// Call this from the handler of `wgpu::Device::on_uncaptured_error`.
    pub fn report_error(&self, error: &wgpu::Error) {
        self.lock_errors().messages.push(error.to_string());
    }

    /// Call this from the callback of `wgpu::Device::set_device_lost_callback`.
    /// The backend then does all work on the CPU.
    pub fn report_device_lost(&self, reason: wgpu::DeviceLostReason, message: &str) {
        let mut errors = self.lock_errors();
        errors.is_lost = true;
        errors
            .messages
            .push(format!("device lost ({reason:?}): {message}"));
    }

    fn lock_errors(&self) -> std::sync::MutexGuard<'_, DeviceErrors> {
        self.errors
            .lock()
            .expect("no thread panics while it holds the lock")
    }
}

/// The limits that `WgpuBackend::new` requests from the adapter.
fn necessary_limits(adapter_limits: &wgpu::Limits) -> wgpu::Limits {
    // The default `Limits` cap storage buffer bindings at 128 MB,
    // which a 6-channel ≥ 14 MP image exceeds (image_bytes =
    // width × height × 3 × 4). Bump every relevant limit up to the
    // adapter's hardware ceiling so we can render arbitrary
    // megapixel counts (within RAM).
    let mut limits = wgpu::Limits::default();
    limits.max_storage_buffer_binding_size = adapter_limits.max_storage_buffer_binding_size;
    limits.max_buffer_size = adapter_limits.max_buffer_size;
    limits.max_compute_workgroups_per_dimension =
        adapter_limits.max_compute_workgroups_per_dimension;
    limits.max_bind_groups = adapter_limits.max_bind_groups.max(limits.max_bind_groups);
    // Our per-pixel shaders use large workgroups so the dispatch grid
    // stays under the 65535-per-dimension limit even for 30+ MP images.
    // The default Limits cap workgroup invocations at 256, so we have to
    // lift that here too. DirectX 12 allows only 768 in wgpu.
    limits.max_compute_invocations_per_workgroup =
        adapter_limits.max_compute_invocations_per_workgroup;
    limits.max_compute_workgroup_size_x = adapter_limits.max_compute_workgroup_size_x;
    limits.max_compute_workgroup_size_y = adapter_limits.max_compute_workgroup_size_y;
    limits.max_compute_workgroup_size_z = adapter_limits.max_compute_workgroup_size_z;
    limits
}

impl WgpuBackend {
    /// Open the most powerful GPU. Use [`WgpuBackend::from_device`] to share the
    /// device of the application.
    pub fn new() -> Option<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..Default::default()
        });

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok()?;

        let adapter_info = adapter.get_info();
        // MAPPABLE_PRIMARY_BUFFERS lets the input/output STORAGE buffers also
        // be MAP_WRITE / MAP_READ, so they map directly for a zero-copy
        // upload/readback. On unified-memory GPUs this skips the slow
        // Private↔Shared staging blits (~0.5 GB/s) that otherwise dominate the
        // per-frame cost. No-op (falls back to the blit path) if unsupported.
        let opt_feats = if adapter_info.device_type == wgpu::DeviceType::IntegratedGpu {
            wgpu::Features::MAPPABLE_PRIMARY_BUFFERS & adapter.features()
        } else {
            wgpu::Features::empty()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("spektrafilm"),
            required_features: opt_feats,
            required_limits: necessary_limits(&adapter.limits()),
            memory_hints: wgpu::MemoryHints::Performance,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            trace: wgpu::Trace::Off,
        }))
        .ok()?;

        let backend = Self::from_device(device, queue)
            .inspect_err(|error| {
                tracing::warn!(
                    adapter = adapter_info.name,
                    error = error as &dyn std::error::Error,
                    "the GPU cannot run the shaders"
                );
            })
            .ok()?;

        backend.install_error_callbacks();
        tracing::info!(
            adapter = adapter_info.name,
            backend = ?adapter_info.backend,
            "wgpu backend initialized"
        );
        Some(backend)
    }

    /// Without these callbacks, wgpu panics on an error and does not report a
    /// lost device.
    fn install_error_callbacks(&self) {
        let uncaptured = self.error_reporter();
        self.device
            .on_uncaptured_error(std::sync::Arc::new(move |error: wgpu::Error| {
                uncaptured.report_error(&error);
            }));
        let lost = self.error_reporter();
        self.device
            .set_device_lost_callback(move |reason, message| {
                lost.report_device_lost(reason, &message);
            });
    }

    /// Use a device that the application opened. No optional feature is necessary.
    ///
    /// # Limits
    ///
    /// `wgpu::Limits::default()` is sufficient. The device must have at least:
    ///
    /// | Limit | Value |
    /// |---|---|
    /// | `max_compute_invocations_per_workgroup` | 256 |
    /// | `max_compute_workgroup_size_x` | 256 |
    /// | `max_compute_workgroup_size_y` | 16 |
    /// | `max_storage_buffers_per_shader_stage` | 8 |
    ///
    /// Three limits set the largest image. A larger image goes to the CPU:
    ///
    /// - `max_storage_buffer_binding_size` and `max_buffer_size`: 12 bytes for
    ///   each pixel. The default limits permit about 11 megapixels.
    /// - `max_compute_workgroups_per_dimension`: one workgroup processes as many
    ///   pixels as the first two limits of the table permit, with a maximum of
    ///   1024. The highlight boost needs three times as many workgroups.
    ///
    /// For large images, request the limits of the adapter.
    ///
    /// # Errors of the device
    ///
    /// wgpu keeps only one error handler and one lost device callback for each
    /// device. This function does not replace them. Call the
    /// [`WgpuBackend::error_reporter`] from both, before the first render.
    /// Without this, a GPU failure can give a wrong image and no message.
    ///
    /// wgpu does not call the handler for an error in an error scope, and all
    /// threads share the scopes of a device. Do not have an open error scope on
    /// this device while the backend renders.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::LimitTooLow`] if a limit of the table is too low.
    pub fn from_device(device: wgpu::Device, queue: wgpu::Queue) -> Result<Self, GpuError> {
        let limits = device.limits();
        for (name, required, available) in [
            (
                "max_compute_invocations_per_workgroup",
                MIN_WORKGROUP_SIZE,
                limits.max_compute_invocations_per_workgroup,
            ),
            (
                "max_compute_workgroup_size_x",
                MIN_WORKGROUP_SIZE,
                limits.max_compute_workgroup_size_x,
            ),
            (
                "max_compute_workgroup_size_y",
                TILE_SIZE,
                limits.max_compute_workgroup_size_y,
            ),
            (
                "max_storage_buffers_per_shader_stage",
                MAX_STORAGE_BUFFERS,
                limits.max_storage_buffers_per_shader_stage,
            ),
        ] {
            check_limit(name, required.into(), available.into())?;
        }
        let workgroup_size = MAX_WORKGROUP_SIZE
            .min(limits.max_compute_invocations_per_workgroup)
            .min(limits.max_compute_workgroup_size_x);

        Ok(Self {
            device,
            queue,
            workgroup_size,
            pipeline_cache: Default::default(),
            error_reporter: GpuErrorReporter::default(),
        })
    }

    /// The handle that gives the errors of the device to this backend. See
    /// [`WgpuBackend::from_device`].
    pub fn error_reporter(&self) -> GpuErrorReporter {
        self.error_reporter.clone()
    }

    /// Make sure that the device can bind a storage buffer of `bytes`.
    pub(super) fn check_buffer_size(&self, bytes: u64) -> Result<(), GpuError> {
        let limits = self.device.limits();
        check_limit(
            "max_storage_buffer_binding_size",
            bytes,
            limits.max_storage_buffer_binding_size.into(),
        )?;
        check_limit("max_buffer_size", bytes, limits.max_buffer_size)
    }

    /// Make sure that one dispatch of a per-pixel shader can process `items`.
    pub(super) fn check_dispatch_size(&self, items: u64) -> Result<(), GpuError> {
        check_limit(
            "max_compute_workgroups_per_dimension",
            items.div_ceil(self.workgroup_size.into()),
            self.device
                .limits()
                .max_compute_workgroups_per_dimension
                .into(),
        )
    }

    /// Start a GPU operation. Give the returned error count to `check_errors`
    /// and `read_back`.
    pub(super) fn begin_operation(&self) -> Result<usize, GpuError> {
        let errors = self.error_reporter.lock_errors();
        if errors.is_lost {
            return Err(GpuError::Device("the device is lost".into()));
        }
        Ok(errors.messages.len())
    }

    /// Return the first error that wgpu reported after `begin_operation`.
    /// A parallel operation can also cause it. Then both operations go to the
    /// CPU, which is slower but correct.
    pub(super) fn check_errors(&self, errors_before: usize) -> Result<(), GpuError> {
        match self
            .error_reporter
            .lock_errors()
            .messages
            .get(errors_before)
        {
            Some(message) => Err(GpuError::Device(message.clone())),
            None => Ok(()),
        }
    }
}

fn check_limit(name: &'static str, required: u64, available: u64) -> Result<(), GpuError> {
    if available < required {
        return Err(GpuError::LimitTooLow {
            name,
            required,
            available,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::image_bytes;
    use super::super::tests::{assert_operations_match_cpu, test_image};
    use super::*;

    #[test]
    fn lost_device_falls_back_to_cpu() {
        let Some(backend) = WgpuBackend::new() else {
            eprintln!("no GPU adapter available; skipping");
            return;
        };
        backend.device.destroy();

        assert!(backend.gaussian_blur_gpu(&test_image(), 2.0).is_err());
        assert_operations_match_cpu(&backend);
    }

    #[test]
    fn uncaptured_error_fails_only_the_current_operation() {
        let Some(backend) = WgpuBackend::new() else {
            eprintln!("no GPU adapter available; skipping");
            return;
        };
        let errors_before = backend.begin_operation().unwrap();
        let too_large = backend.device.limits().max_buffer_size + 4;
        let buffer = backend.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("too_large"),
            size: too_large,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        assert!(matches!(
            backend.read_back(&[&buffer], errors_before),
            Err(GpuError::Device(_))
        ));
        assert!(backend.gaussian_blur_gpu(&test_image(), 2.0).is_ok());
    }

    /// A device of the application, without the setup of `WgpuBackend::new`.
    fn application_device(limits: wgpu::Limits) -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
        let descriptor = wgpu::DeviceDescriptor {
            required_limits: limits,
            ..Default::default()
        };
        Some(pollster::block_on(adapter.request_device(&descriptor)).unwrap())
    }

    #[test]
    fn low_limit_gives_an_error() {
        let low_limits = [
            (
                "max_compute_invocations_per_workgroup",
                256,
                wgpu::Limits {
                    max_compute_invocations_per_workgroup: 128,
                    ..Default::default()
                },
            ),
            (
                "max_storage_buffers_per_shader_stage",
                8,
                wgpu::Limits {
                    max_storage_buffers_per_shader_stage: 4,
                    ..Default::default()
                },
            ),
        ];
        for (expected_name, expected_value, limits) in low_limits {
            let Some((device, queue)) = application_device(limits) else {
                eprintln!("no GPU adapter available; skipping");
                return;
            };
            let Err(GpuError::LimitTooLow {
                name,
                required,
                available,
            }) = WgpuBackend::from_device(device, queue)
            else {
                panic!("{expected_name} is too low, but there is no error");
            };
            assert_eq!((name, required), (expected_name, expected_value));
            assert!(available < required);
        }
    }

    #[test]
    fn too_large_image_falls_back_to_cpu() {
        let image = test_image();
        let limits = wgpu::Limits {
            max_storage_buffer_binding_size: image_bytes(&image) as u32 - 4,
            ..Default::default()
        };
        let Some((device, queue)) = application_device(limits) else {
            eprintln!("no GPU adapter available; skipping");
            return;
        };
        // No reporter is connected, so a wgpu error would panic here.
        let backend = WgpuBackend::from_device(device, queue).unwrap();

        assert!(matches!(
            backend.gaussian_blur_gpu(&image, 2.0),
            Err(GpuError::LimitTooLow { .. })
        ));
        assert_operations_match_cpu(&backend);
    }

    #[test]
    fn from_device_keeps_the_error_handler_of_the_application() {
        let Some((device, queue)) = application_device(wgpu::Limits::default()) else {
            eprintln!("no GPU adapter available; skipping");
            return;
        };
        let (sender, receiver) = std::sync::mpsc::channel();
        device.on_uncaptured_error(std::sync::Arc::new(move |error: wgpu::Error| {
            sender.send(error).unwrap();
        }));
        let backend = WgpuBackend::from_device(device, queue).unwrap();
        let errors_before = backend.begin_operation().unwrap();
        let _too_large = backend.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("too_large"),
            size: backend.device.limits().max_buffer_size + 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let error = receiver.try_recv().expect("the application gets the error");
        assert!(backend.check_errors(errors_before).is_ok());
        backend.error_reporter().report_error(&error);
        assert!(backend.check_errors(errors_before).is_err());
    }

    #[test]
    fn reported_device_loss_moves_the_work_to_the_cpu() {
        let Some((device, queue)) = application_device(wgpu::Limits::default()) else {
            eprintln!("no GPU adapter available; skipping");
            return;
        };
        let backend = WgpuBackend::from_device(device, queue).unwrap();
        backend
            .error_reporter()
            .report_device_lost(wgpu::DeviceLostReason::Unknown, "test");

        assert!(backend.gaussian_blur_gpu(&test_image(), 2.0).is_err());
        assert_operations_match_cpu(&backend);
    }
}
