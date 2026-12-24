/// wgpu compute backend — dispatches WGSL shaders on GPU via Metal/Vulkan/DX12.

#[cfg(feature = "wgpu-backend")]
use std::borrow::Cow;

#[cfg(feature = "wgpu-backend")]
use spektrafilm_math::image::ImageBuf;

#[cfg(feature = "wgpu-backend")]
mod couplers;
#[cfg(feature = "wgpu-backend")]
mod device;
#[cfg(feature = "wgpu-backend")]
mod diffusion;
#[cfg(feature = "wgpu-backend")]
mod film_chain;
#[cfg(feature = "wgpu-backend")]
mod gamut;
#[cfg(feature = "wgpu-backend")]
mod gaussian_blur;
#[cfg(feature = "wgpu-backend")]
mod gaussian_mixture;
#[cfg(feature = "wgpu-backend")]
mod glare;
#[cfg(feature = "wgpu-backend")]
mod grain;
#[cfg(feature = "wgpu-backend")]
mod halation;
#[cfg(feature = "wgpu-backend")]
mod highlight_boost;
#[cfg(feature = "wgpu-backend")]
mod inplace_unary;
#[cfg(feature = "wgpu-backend")]
mod lens_blur;
#[cfg(feature = "wgpu-backend")]
mod operations;
#[cfg(feature = "wgpu-backend")]
mod unsharp;

#[cfg(feature = "wgpu-backend")]
pub use device::GpuErrorReporter;

/// A GPU failure. The caller then does the same work on the CPU.
#[cfg(feature = "wgpu-backend")]
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum GpuError {
    #[error("wgpu reported an error: {0}")]
    Device(String),
    #[error("failed to wait for the GPU")]
    Poll(#[from] wgpu::PollError),
    #[error("wgpu panicked while it waited for the GPU")]
    PollPanic,
    #[error("failed to map the readback buffer")]
    Map(#[from] wgpu::BufferAsyncError),
    #[error("wgpu dropped the readback callback")]
    CallbackDropped(#[from] std::sync::mpsc::RecvError),
    #[error("the device limit {name} is too low: {required} is necessary, {available} is available")]
    LimitTooLow {
        /// Name of the field in `wgpu::Limits`.
        name: &'static str,
        required: u64,
        available: u64,
    },
}

/// Borrow a `&[Scalar]` as `&[f32]` for GPU upload.
/// Zero-copy in f32 mode; allocates a converted Vec in f64 mode.
#[cfg(all(feature = "wgpu-backend", not(feature = "precision-f64")))]
#[inline]
fn scalars_to_f32(v: &[spektrafilm_math::precision::Scalar]) -> std::borrow::Cow<'_, [f32]> {
    std::borrow::Cow::Borrowed(v)
}

#[cfg(all(feature = "wgpu-backend", feature = "precision-f64"))]
#[inline]
fn scalars_to_f32(v: &[spektrafilm_math::precision::Scalar]) -> std::borrow::Cow<'static, [f32]> {
    std::borrow::Cow::Owned(v.iter().map(|&s| s as f32).collect())
}

/// Convert a `Vec<f32>` from GPU readback into `Vec<Scalar>`.
/// Zero-copy (identity) in f32 mode; allocates in f64 mode.
#[cfg(all(feature = "wgpu-backend", not(feature = "precision-f64")))]
#[inline]
fn f32_to_scalars(v: Vec<f32>) -> Vec<spektrafilm_math::precision::Scalar> {
    v
}

/// Sanitize NaN values in spectral inputs before GPU upload.
///
/// **Why this exists**: profile JSON has NaN values for `channel_density` /
/// `base_density` at UV/IR wavelengths where the dye/base density isn't
/// measured. Python's `density_to_light` zeros NaN values out (correctly
/// excluding those wavelengths from the einsum). WGSL on Metal compiles with
/// fast-math semantics and optimizes away `x != x` NaN checks, so we cannot
/// rely on in-shader NaN handling. We sanitize CPU-side instead:
///
/// - `channel_density` NaN → 0
/// - `base_density` NaN OR any of its row in channel_density is NaN → +1000
///   (so `pow(10, -1000) ≈ 0` zeros the whole wavelength's contribution)
///
/// This preserves Python's wavelength-skipping semantics exactly.
#[cfg(feature = "wgpu-backend")]
fn sanitize_spectral_inputs(
    channel_density: &[[f64; 3]],
    base_density: &[f64],
    n_wl: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut cd = Vec::with_capacity(n_wl * 3);
    let mut bd = Vec::with_capacity(n_wl);
    for wl in 0..n_wl {
        let r = channel_density[wl][0];
        let g = channel_density[wl][1];
        let b = channel_density[wl][2];
        let base = if wl < base_density.len() {
            base_density[wl]
        } else {
            f64::NAN
        };
        let row_has_nan = r.is_nan() || g.is_nan() || b.is_nan() || base.is_nan();
        cd.push(if r.is_nan() { 0.0 } else { r as f32 });
        cd.push(if g.is_nan() { 0.0 } else { g as f32 });
        cd.push(if b.is_nan() { 0.0 } else { b as f32 });
        bd.push(if row_has_nan { 1000.0 } else { base as f32 });
    }
    (cd, bd)
}

#[cfg(all(feature = "wgpu-backend", feature = "precision-f64"))]
#[inline]
fn f32_to_scalars(v: Vec<f32>) -> Vec<spektrafilm_math::precision::Scalar> {
    v.into_iter().map(|x| x as f64).collect()
}

#[cfg(feature = "wgpu-backend")]
pub struct WgpuBackend {
    device: wgpu::Device,
    queue: wgpu::Queue,
    /// Invocations per workgroup of the per-pixel shaders on this device.
    workgroup_size: u32,
    /// Cache compiled compute pipelines keyed by shader source pointer.
    /// `&'static str` is fine because all our shader sources come from `include_str!`.
    pipeline_cache: std::sync::Mutex<std::collections::HashMap<usize, CachedPipeline>>,
    error_reporter: GpuErrorReporter,
}

#[cfg(feature = "wgpu-backend")]
struct CachedPipeline {
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

#[cfg(feature = "wgpu-backend")]
impl WgpuBackend {
    /// Create a buffer and upload its contents. The wgpu function with the
    /// same name maps the buffer, and that panics if wgpu could not create it.
    fn create_buffer_init(&self, desc: &wgpu::util::BufferInitDescriptor<'_>) -> wgpu::Buffer {
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: desc.label,
            size: desc.contents.len() as u64,
            usage: desc.usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&buffer, 0, desc.contents);
        buffer
    }

    /// Wait until the GPU completes the submitted work.
    fn wait_for_gpu(&self) -> Result<(), GpuError> {
        // wgpu 27 panics here if the device is lost during the wait. It holds
        // no lock at that point, so it is safe to continue after the panic.
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.device.poll(wgpu::PollType::wait_indefinitely())
        }))
        .map_err(|_| GpuError::PollPanic)??;
        Ok(())
    }

    /// Map the buffers after a submit, wait one time, and copy their contents.
    fn read_back(
        &self,
        buffers: &[&wgpu::Buffer],
        errors_before: usize,
    ) -> Result<Vec<Vec<f32>>, GpuError> {
        self.check_errors(errors_before)?;
        let (tx, rx) = std::sync::mpsc::channel();
        for buffer in buffers {
            let tx = tx.clone();
            buffer.map_async(wgpu::MapMode::Read, .., move |result| {
                // The receiver is gone only if this function returned early.
                let _ = tx.send(result);
            });
        }
        // Without this, `recv` would block if wgpu dropped a callback.
        drop(tx);
        self.wait_for_gpu()?;
        for _ in buffers {
            rx.recv()??;
        }
        self.check_errors(errors_before)?;

        let contents = buffers
            .iter()
            .map(|buffer| {
                let contents = bytemuck::cast_slice(&buffer.get_mapped_range(..)).to_vec();
                buffer.unmap();
                contents
            })
            .collect();
        Ok(contents)
    }

    /// Write a warning if `result` is a failure. `None` tells the caller to
    /// use the CPU.
    fn ok_or_warn<T>(&self, operation: &str, result: Result<T, GpuError>) -> Option<T> {
        match result {
            Ok(value) => Some(value),
            Err(error) => {
                tracing::warn!(
                    operation,
                    error = &error as &dyn std::error::Error,
                    "GPU operation failed, continuing on the CPU"
                );
                // The cache can hold a pipeline that wgpu failed to compile.
                self.pipeline_cache.lock().unwrap().clear();
                None
            }
        }
    }

    /// Values for the `override` declarations of a shader. The blur and reduce
    /// shaders have a fixed workgroup size and no declaration.
    fn shader_constants(&self, shader_source: &str) -> Vec<(&'static str, f64)> {
        if shader_source.contains("override WORKGROUP_SIZE") {
            vec![("WORKGROUP_SIZE", f64::from(self.workgroup_size))]
        } else {
            Vec::new()
        }
    }

    /// Get or compile + cache a pipeline keyed by shader source pointer.
    /// All shader sources come from `include_str!` so the pointer is stable.
    fn get_or_compile_pipeline<F>(
        &self,
        shader_source: &'static str,
        layout_entries_fn: F,
    ) -> std::sync::MutexGuard<'_, std::collections::HashMap<usize, CachedPipeline>>
    where
        F: FnOnce() -> Vec<wgpu::BindGroupLayoutEntry>,
    {
        let key = shader_source.as_ptr() as usize;
        let mut cache = self.pipeline_cache.lock().unwrap();
        if !cache.contains_key(&key) {
            let shader = self
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("compute_shader"),
                    source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(shader_source)),
                });
            let entries = layout_entries_fn();
            let bind_group_layout =
                self.device
                    .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                        label: Some("compute_layout"),
                        entries: &entries,
                    });
            let pipeline_layout =
                self.device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("compute_pipeline_layout"),
                        bind_group_layouts: &[&bind_group_layout],
                        push_constant_ranges: &[],
                    });
            let pipeline = self
                .device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("compute_pipeline"),
                    layout: Some(&pipeline_layout),
                    module: &shader,
                    entry_point: Some("main"),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &self.shader_constants(shader_source),
                        ..Default::default()
                    },
                    cache: None,
                });
            cache.insert(
                key,
                CachedPipeline {
                    bind_group_layout,
                    pipeline,
                },
            );
        }
        cache
    }

    fn storage_buffer(&self, label: &str, data: &[f32]) -> wgpu::Buffer {
        self.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::STORAGE,
        })
    }

    fn uniform_buffer<T: bytemuck::Pod>(&self, label: &str, params: &T) -> wgpu::Buffer {
        self.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::bytes_of(params),
            usage: wgpu::BufferUsages::UNIFORM,
        })
    }

    /// Get-or-compile a pipeline by shader source + binding layout. Cached by
    /// shader source pointer.
    fn cached_pipeline(
        &self,
        shader_source: &'static str,
        binding_types: &[wgpu::BufferBindingType],
    ) -> CachedPipelineRef {
        let entries: Vec<wgpu::BindGroupLayoutEntry> = binding_types
            .iter()
            .enumerate()
            .map(|(i, &ty)| wgpu::BindGroupLayoutEntry {
                binding: i as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let entries_for_compile = entries;
        let mut cache = self.pipeline_cache.lock().unwrap();
        let key = shader_source.as_ptr() as usize;
        if !cache.contains_key(&key) {
            let shader = self
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("compute_shader"),
                    source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(shader_source)),
                });
            let bind_group_layout =
                self.device
                    .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                        label: Some("compute_layout"),
                        entries: &entries_for_compile,
                    });
            let pipeline_layout =
                self.device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("compute_pipeline_layout"),
                        bind_group_layouts: &[&bind_group_layout],
                        push_constant_ranges: &[],
                    });
            let pipeline = self
                .device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("compute_pipeline"),
                    layout: Some(&pipeline_layout),
                    module: &shader,
                    entry_point: Some("main"),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &self.shader_constants(shader_source),
                        ..Default::default()
                    },
                    cache: None,
                });
            cache.insert(
                key,
                CachedPipeline {
                    bind_group_layout,
                    pipeline,
                },
            );
        }
        // Drop the guard but the underlying Arc keeps the entries alive.
        // Return cloned handles.
        let cached = cache.get(&key).unwrap();
        CachedPipelineRef {
            pipeline: cached.pipeline.clone(),
            layout: cached.bind_group_layout.clone(),
        }
    }
}

#[cfg(feature = "wgpu-backend")]
#[derive(Clone)]
struct CachedPipelineRef {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

#[cfg(feature = "wgpu-backend")]
fn pixel_count(image: &ImageBuf) -> u64 {
    u64::from(image.width) * u64::from(image.height)
}

/// Size of `image` on the GPU, with three `f32` values for each pixel.
#[cfg(feature = "wgpu-backend")]
fn image_bytes(image: &ImageBuf) -> u64 {
    pixel_count(image) * 3 * size_of::<f32>() as u64
}

#[cfg(feature = "wgpu-backend")]
fn narrow_to_f32(values: &[f64]) -> Vec<f32> {
    values.iter().map(|&v| v as f32).collect()
}

/// Flatten per-channel rows to f32. NaN becomes 0, because Metal compiles
/// shaders without NaN support.
#[cfg(feature = "wgpu-backend")]
fn flatten_without_nan(rows: &[[f64; 3]]) -> Vec<f32> {
    rows.iter()
        .flatten()
        .map(|&v| if v.is_nan() { 0.0 } else { v as f32 })
        .collect()
}

/// Convert a row-major matrix to the std140 layout of a WGSL `mat3x3`: three
/// columns, each padded to a vec4.
#[cfg(feature = "wgpu-backend")]
fn std140_columns(m: &[[f64; 3]; 3]) -> [[f32; 4]; 3] {
    [0, 1, 2].map(|c| [m[0][c] as f32, m[1][c] as f32, m[2][c] as f32, 0.0])
}

#[cfg(feature = "wgpu-backend")]
struct DispatchJob {
    _params_buf: wgpu::Buffer,
    pipeline: CachedPipelineRef,
    bg: wgpu::BindGroup,
}

/// Detects whether a 1D sequence is uniformly spaced (within tight tolerance).
#[cfg(feature = "wgpu-backend")]
fn is_uniform(xs: &[f64]) -> bool {
    if xs.len() < 3 {
        return true;
    }
    let step = (xs[xs.len() - 1] - xs[0]) / (xs.len() as f64 - 1.0);
    let tol = step.abs() * 1e-9 + 1e-12;
    for i in 1..xs.len() {
        let expected = xs[0] + (i as f64) * step;
        if (xs[i] - expected).abs() > tol {
            return false;
        }
    }
    true
}

#[cfg(all(test, feature = "wgpu-backend"))]
mod tests {
    use super::*;
    use crate::{ComputeBackend, cpu_backend};
    use spektrafilm_math::precision::from_f32;

    pub(super) fn test_image() -> ImageBuf {
        let data = (0..16 * 16 * 3)
            .map(|i| from_f32((i % 7) as f32 / 7.0))
            .collect();
        ImageBuf::from_data(16, 16, data)
    }

    pub(super) fn assert_operations_match_cpu(backend: &WgpuBackend) {
        let image = test_image();
        let cpu = cpu_backend::CpuBackend;
        let (exposure, curves) = ([0.0, 0.5, 1.0], [[0.0; 3], [0.4; 3], [2.0; 3]]);

        assert_eq!(
            backend.gaussian_blur(&image, 2.0).data,
            cpu.gaussian_blur(&image, 2.0).data
        );
        let blurred = backend.gaussian_blur_multi(&image, &[1.0, 2.0]);
        let expected = cpu.gaussian_blur_multi(&image, &[1.0, 2.0]);
        assert_eq!(blurred.len(), expected.len());
        for (blurred, expected) in blurred.iter().zip(&expected) {
            assert_eq!(blurred.data, expected.data);
        }
        assert_eq!(
            backend
                .density_curve_interp(&image, &exposure, &curves, 1.0)
                .data,
            cpu.density_curve_interp(&image, &exposure, &curves, 1.0)
                .data
        );
    }

    /// DirectX 12 allows only 768 invocations. The image has more pixels than
    /// one workgroup, so a wrong dispatch count leaves pixels without a result.
    #[test]
    fn smaller_workgroups_give_the_same_result() {
        let Some(mut backend) = WgpuBackend::new() else {
            eprintln!("no GPU adapter available; skipping");
            return;
        };
        let data = (0..100 * 70 * 3)
            .map(|i| from_f32((i % 97) as f32 / 97.0))
            .collect();
        let image = ImageBuf::from_data(100, 70, data);
        let (exposure, curves) = ([0.0, 0.5, 1.0], [[0.1; 3], [0.4; 3], [2.0; 3]]);
        let expected = backend.density_curve_interp(&image, &exposure, &curves, 1.0);

        backend.workgroup_size = 256;
        backend.pipeline_cache.lock().unwrap().clear();
        let errors_before = backend.begin_operation().unwrap();
        let output = backend.density_curve_interp(&image, &exposure, &curves, 1.0);

        assert!(backend.check_errors(errors_before).is_ok());
        assert_eq!(output.data, expected.data);
    }
}
