//! The full film chain with one upload and one readback.

use spektrafilm_math::image::ImageBuf;

use super::couplers::build_dir_state;
use super::diffusion::build_diffusion_state;
use super::gamut::build_gamut_state;
use super::glare::build_glare_state;
use super::grain::build_grain_state;
use super::highlight_boost::build_highlight_boost_state;
use super::inplace_unary::{
    build_linear_to_log_state, build_log_to_linear_state, build_post_scan_state,
};
use super::lens_blur::build_simple_blur_state;
use super::unsharp::build_unsharp_state;
use super::{
    GpuError, WgpuBackend, f32_to_scalars, flatten_without_nan, image_bytes, is_uniform,
    narrow_to_f32, pixel_count, sanitize_spectral_inputs, scalars_to_f32, std140_columns,
};

impl WgpuBackend {
    /// GPU-resident pipeline: runs the front pass (hanatos LUT lookup or
    /// mallett matmul), highlight boost, camera diffusion/lens blur,
    /// halation, density curves, DIR, grain, print spectral, enlarger
    /// diffusion, scan spectral, glare, gamut compression, scanner lens blur,
    /// and unsharp as a single command buffer with ping-pong image storage.
    /// Only one upload at the start and one readback at the end.
    pub fn run_film_chain(&self, p: &crate::FilmChainParams<'_>) -> Result<ImageBuf, GpuError> {
        self.check_buffer_size(image_bytes(p.image))?;
        // The highlight boost processes each channel value and not each pixel.
        let items_per_pixel = if p.highlight_boost.is_some() { 3 } else { 1 };
        self.check_dispatch_size(pixel_count(p.image) * items_per_pixel)?;
        let errors_before = self.begin_operation()?;
        let t_start = std::time::Instant::now();
        let images = self.upload_chain_images(p.image, errors_before)?;

        // Each stage creates its own buffers. The encoder keeps them alive
        // until the GPU completes the work.
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.encode_exposure(&mut encoder, p, &images);
        self.encode_development(&mut encoder, p, &images);
        // For scan_film, the scan pass consumes the film density already in
        // buf_a.
        if !p.scan_film {
            self.encode_printing(&mut encoder, p, &images);
        }
        self.encode_scanning(&mut encoder, p, &images);
        if let Some(readback) = images.readback.as_ref() {
            encoder.copy_buffer_to_buffer(&images.buf_b, 0, readback, 0, images.size_bytes());
        }
        // Everything since function entry: CPU-side param prep, buffer
        // creation/uploads, and command encoding.
        let cpu_setup_ms = t_start.elapsed().as_secs_f32() * 1000.0;
        self.queue.submit(Some(encoder.finish()));

        // Single sync point at the end. Map buf_b directly on the zero-copy
        // path, or the staging buffer otherwise.
        let map_target = images.readback.as_ref().unwrap_or(&images.buf_b);
        let out_f32 = self.read_back(&[map_target], errors_before)?.remove(0);
        let gpu_wait_and_readback_ms = t_start.elapsed().as_secs_f32() * 1000.0 - cpu_setup_ms;
        tracing::debug!(
            cpu_setup_ms = format!("{cpu_setup_ms:.1}"),
            gpu_wait_and_readback_ms = format!("{gpu_wait_and_readback_ms:.1}"),
            "film chain timings"
        );
        Ok(ImageBuf::from_data(
            images.width,
            images.height,
            f32_to_scalars(out_f32),
        ))
    }

    /// Create the image buffers of the film chain and upload the input to
    /// `buf_a`.
    fn upload_chain_images(
        &self,
        image: &ImageBuf,
        errors_before: usize,
    ) -> Result<ChainImages, GpuError> {
        // The dominant per-frame cost was the input upload:
        // `queue.write_buffer` stages CPU→GPU through a slow (~0.5 GB/s) blit
        // on unified-memory GPUs. With MAPPABLE_PRIMARY_BUFFERS we create
        // buf_a already mapped (MAP_WRITE) and memcpy the input straight into
        // its (shared) memory — no staging. buf_b gets MAP_READ, so it can be
        // mapped directly for a zero-copy readback.
        let mappable = self
            .device
            .features()
            .contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS);
        let (map_write, map_read) = if mappable {
            (wgpu::BufferUsages::MAP_WRITE, wgpu::BufferUsages::MAP_READ)
        } else {
            (wgpu::BufferUsages::empty(), wgpu::BufferUsages::empty())
        };
        let image_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let input_f32 = scalars_to_f32(&image.data);
        let input_bytes: &[u8] = bytemuck::cast_slice(&input_f32);
        let create_image_buffer = |label, usage, mapped_at_creation| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: input_bytes.len() as u64,
                usage,
                mapped_at_creation,
            })
        };

        let buf_a = create_image_buffer("img_a", image_usage | map_write, mappable);
        if mappable {
            // The map below panics if wgpu could not create the buffer.
            self.check_errors(errors_before)?;
            buf_a
                .slice(..)
                .get_mapped_range_mut()
                .copy_from_slice(input_bytes);
            buf_a.unmap();
        } else {
            self.queue.write_buffer(&buf_a, 0, input_bytes);
        }
        let buf_b = create_image_buffer("img_b", image_usage | map_read, false);
        // Skipping this on the mappable path also avoids allocating another
        // full-image buffer per frame.
        let readback = (!mappable).then(|| {
            create_image_buffer(
                "readback",
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                false,
            )
        });

        Ok(ChainImages {
            width: image.width,
            height: image.height,
            buf_a,
            buf_b,
            readback,
        })
    }

    /// Camera stage: buf_a (rgb in) → buf_b (raw film exposure). The optional
    /// passes follow the CPU filming order.
    fn encode_exposure(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        p: &crate::FilmChainParams<'_>,
        images: &ChainImages,
    ) {
        let (width, height, n_pixels) = (images.width, images.height, images.n_pixels());
        self.front_pass(p, images).encode(encoder, n_pixels);
        if let Some(boost) = p.highlight_boost.as_ref() {
            build_highlight_boost_state(&self.device, boost, n_pixels, &images.buf_b, self)
                .encode_passes(encoder, self.workgroup_size);
        }
        if let Some(plan) = p.diffusion.as_ref() {
            build_diffusion_state(&self.device, plan, width, height, &images.buf_b, self)
                .encode_passes(encoder, self.workgroup_size, &images.buf_b);
        }
        self.encode_lens_blur(encoder, images, p.camera_lens_blur_px, "camera_lens");
        // Uses buf_a as blur scratch, because the input RGB image is no longer needed.
        if let Some(halation) = p.halation.as_ref() {
            self.encode_halation(encoder, halation, images);
        }
    }

    /// Film development: buf_b (raw) → buf_a (density_cmy).
    fn encode_development(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        p: &crate::FilmChainParams<'_>,
        images: &ChainImages,
    ) {
        let n_pixels = images.n_pixels();
        // The front pass outputs raw (not log_raw), so a small log10 shader
        // transforms buf_b in place first.
        self.log10_pass(images).encode(encoder, n_pixels);
        self.density_curve_pass(
            "film_density",
            images,
            p.film_log_exposure,
            p.film_density_curves_normalized,
            p.film_gamma,
        )
        .encode(encoder, n_pixels);
        // Mutates buf_b → log_raw_corrected, then re-interpolates
        // `density_curves_0` back into buf_a. buf_a can be the blur mid,
        // because density_cmy is not needed after the matmul.
        if let Some(couplers) = p.dir_couplers.as_ref() {
            build_dir_state(
                &self.device,
                couplers,
                images.width,
                images.height,
                &images.buf_a,
                &images.buf_b,
                self,
            )
            .encode_passes(encoder, couplers, images, self);
        }
        // In place on buf_a. The optional post-blur uses buf_b as mid,
        // because log_raw_corrected is not needed after the DIR stage.
        if let Some(grain) = p.grain.as_ref() {
            build_grain_state(
                &self.device,
                grain,
                images.width,
                images.height,
                &images.buf_a,
                &images.buf_b,
                self,
            )
            .encode_passes(encoder, n_pixels, self.workgroup_size);
        }
    }

    /// Print exposure and development: buf_a (film density) → buf_a (print
    /// density), through buf_b (log_raw_print).
    fn encode_printing(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        p: &crate::FilmChainParams<'_>,
        images: &ChainImages,
    ) {
        let n_pixels = images.n_pixels();
        let buf_b = &images.buf_b;
        self.print_pass(p, images).encode(encoder, n_pixels);
        // The diffusion filter needs linear raw, not log_raw.
        if let Some(plan) = p.enlarger_diffusion.as_ref() {
            let scale = p.print_exposure_scale as f32;
            build_log_to_linear_state(&self.device, n_pixels, scale, buf_b, self)
                .encode_passes(encoder, n_pixels, self.workgroup_size);
            build_diffusion_state(&self.device, plan, images.width, images.height, buf_b, self)
                .encode_passes(encoder, self.workgroup_size, buf_b);
            build_linear_to_log_state(&self.device, n_pixels, buf_b, self)
                .encode_passes(encoder, n_pixels, self.workgroup_size);
        }
        // Raw curves: the print path has no normalization.
        self.density_curve_pass(
            "print_density",
            images,
            p.print_log_exposure,
            p.print_density_curves,
            p.print_gamma,
        )
        .encode(encoder, n_pixels);
    }

    /// Scanner stage: buf_a (density) → buf_b (final rgb). The optional passes
    /// follow the CPU scanning order.
    fn encode_scanning(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        p: &crate::FilmChainParams<'_>,
        images: &ChainImages,
    ) {
        let (width, height, n_pixels) = (images.width, images.height, images.n_pixels());
        let (buf_a, buf_b) = (&images.buf_a, &images.buf_b);
        self.scan_pass(p, images).encode(encoder, n_pixels);
        // buf_a is free after the scan pass consumed the density.
        if let Some(glare) = p.glare.as_ref() {
            build_glare_state(&self.device, glare, width, height, buf_a, buf_b, self)
                .encode_passes(encoder, n_pixels, self.workgroup_size);
        }
        if let Some(gamut) = p.gamut.as_ref() {
            build_gamut_state(&self.device, gamut, buf_b, n_pixels, self).encode_passes(
                encoder,
                n_pixels,
                self.workgroup_size,
            );
        }
        self.encode_lens_blur(encoder, images, p.scanner_lens_blur_px, "scanner_lens");
        if let Some(unsharp) = p.unsharp.as_ref() {
            build_unsharp_state(&self.device, unsharp, width, height, buf_a, buf_b, self)
                .encode_passes(
                    encoder,
                    n_pixels,
                    self.workgroup_size,
                    buf_b,
                    images.size_bytes(),
                );
        }
        // Final clamp + optional sRGB encode. This mirrors
        // Pipeline::apply_post_scan so the resident WGSL path can return
        // display-ready pixels without a CPU full-frame post pass.
        build_post_scan_state(&self.device, n_pixels, p.output_cctf_encoding, buf_b, self)
            .encode_passes(encoder, n_pixels, self.workgroup_size);
    }

    /// Lens blur in place on buf_b, with buf_a as blur mid. No-op without a
    /// positive sigma.
    fn encode_lens_blur(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        images: &ChainImages,
        sigma_px: Option<f32>,
        label: &'static str,
    ) {
        if let Some(sigma) = sigma_px.filter(|sigma| *sigma > 0.0) {
            build_simple_blur_state(
                &self.device,
                sigma,
                images.width,
                images.height,
                &images.buf_b,
                &images.buf_a,
                label,
                self,
            )
            .encode_passes(encoder, &images.buf_b);
        }
    }

    /// RGB → film raw: buf_a → buf_b, with the hanatos LUT lookup or the
    /// mallett matmul.
    fn front_pass(&self, p: &crate::FilmChainParams<'_>, images: &ChainImages) -> ChainPass {
        // Both shaders share this uniform layout; `lut_size` is hanatos-only
        // (0 for mallett, where the field is a pad).
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct FrontParams {
            width: u32,
            height: u32,
            lut_size: u32,
            _pad: u32,
            columns: [[f32; 4]; 3],
        }
        let create_params = |matrix, lut_size| {
            self.uniform_buffer(
                "front_params",
                &FrontParams {
                    width: images.width,
                    height: images.height,
                    lut_size,
                    _pad: 0,
                    columns: std140_columns(matrix),
                },
            )
        };
        match &p.front {
            crate::FrontPass::Hanatos2025 {
                tc_lut,
                rgb_to_adapted_xyz,
            } => self.chain_pass(
                "hanatos",
                include_str!("../../../spektrafilm-shaders/wgsl/hanatos2025_rgb_to_raw.wgsl"),
                &create_params(rgb_to_adapted_xyz, tc_lut.size as u32),
                &[
                    &images.buf_a,
                    &self.storage_buffer("tc_lut", &narrow_to_f32(&tc_lut.data)),
                ],
                &images.buf_b,
            ),
            crate::FrontPass::Mallett2019 { matrix } => self.chain_pass(
                "mallett",
                include_str!("../../../spektrafilm-shaders/wgsl/mallett_rgb_to_raw.wgsl"),
                &create_params(matrix, 0),
                &[&images.buf_a],
                &images.buf_b,
            ),
        }
    }

    /// raw → log_raw in place on buf_b (3 channels per thread).
    fn log10_pass(&self, images: &ChainImages) -> ChainPass {
        // WGSL struct: `n: u32 + _pad: vec3<u32>`. vec3 has 16-byte alignment,
        // so the struct is 32 bytes total. We pad on the Rust side accordingly.
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct Log10Params {
            n_pixels: u32,
            _pad: [u32; 7],
        }
        let params = Log10Params {
            n_pixels: images.n_pixels(),
            _pad: [0; 7],
        };
        self.chain_pass(
            "log10",
            include_str!("../../../spektrafilm-shaders/wgsl/log10_inplace.wgsl"),
            &self.uniform_buffer("log10_params", &params),
            &[],
            &images.buf_b,
        )
    }

    /// Density curve interpolation: buf_b (log_raw) → buf_a (density).
    fn density_curve_pass(
        &self,
        label: &str,
        images: &ChainImages,
        log_exposure: &[f64],
        density_curves: &[[f64; 3]],
        gamma: f64,
    ) -> ChainPass {
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct DensityParams {
            width: u32,
            height: u32,
            k: u32,
            uniform_grid: u32,
            gamma_inv: [f32; 3],
            _pad: f32,
        }
        let params = DensityParams {
            width: images.width,
            height: images.height,
            k: log_exposure.len() as u32,
            uniform_grid: u32::from(is_uniform(log_exposure)),
            gamma_inv: [(1.0 / gamma) as f32; 3],
            _pad: 0.0,
        };
        self.chain_pass(
            label,
            include_str!("../../../spektrafilm-shaders/wgsl/density_curve_interp.wgsl"),
            &self.uniform_buffer("density_params", &params),
            &[
                &images.buf_b,
                &self.storage_buffer("log_exposure", &narrow_to_f32(log_exposure)),
                &self.storage_buffer("density_curves", &flatten_without_nan(density_curves)),
            ],
            &images.buf_a,
        )
    }

    /// Print exposure: buf_a (film density) → buf_b (log_raw_print).
    fn print_pass(&self, p: &crate::FilmChainParams<'_>, images: &ChainImages) -> ChainPass {
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct PrintParams {
            width: u32,
            height: u32,
            n_wavelengths: u32,
            normalization_factor: f32,
            preflash: [f32; 3],
            _pad: f32,
        }
        // With enlarger diffusion, the log-to-linear pass applies the scale.
        let scale_is_separate =
            p.enlarger_diffusion.is_some() && p.print_exposure_scale as f32 != 0.0;
        let normalization_factor = if scale_is_separate {
            p.print_normalization_factor / p.print_exposure_scale
        } else {
            p.print_normalization_factor
        };
        let n_wavelengths = p.film_channel_density.len();
        let params = PrintParams {
            width: images.width,
            height: images.height,
            n_wavelengths: n_wavelengths as u32,
            normalization_factor: normalization_factor as f32,
            preflash: p.preflash.map(|v| v as f32),
            _pad: 0.0,
        };
        let (channel_density, mut base_density) =
            sanitize_spectral_inputs(p.film_channel_density, p.film_base_density, n_wavelengths);
        base_density.resize(n_wavelengths, 0.0);
        self.chain_pass(
            "print",
            include_str!("../../../spektrafilm-shaders/wgsl/print_spectral.wgsl"),
            &self.uniform_buffer("print_params", &params),
            &[
                &images.buf_a,
                &self.storage_buffer("film_cd", &channel_density),
                &self.storage_buffer("film_bd", &base_density),
                &self.storage_buffer("print_illu", &narrow_to_f32(p.print_illuminant)),
                &self.storage_buffer("print_sens", &flatten_without_nan(p.print_sensitivity)),
            ],
            &images.buf_b,
        )
    }

    /// Scan: buf_a (density) → buf_b (rgb, clamped, NOT sRGB-encoded).
    fn scan_pass(&self, p: &crate::FilmChainParams<'_>, images: &ChainImages) -> ChainPass {
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct ScanParams {
            width: u32,
            height: u32,
            n_wavelengths: u32,
            normalization: f32,
            columns: [[f32; 4]; 3],
            bw: [f32; 4],
        }
        // For scan_film we scan the developed film directly, so feed the
        // film's spectral densities; otherwise the print's.
        let (channel_density, base_density) = if p.scan_film {
            (p.film_channel_density, p.film_base_density)
        } else {
            (p.print_channel_density, p.print_base_density)
        };
        let n_wavelengths = channel_density.len();
        // B&W/slide luminance remap (m, q); z=1 enables it in the shader.
        // w=1 skips the shader's [0,1] clamp — required when the gamut
        // compression pass follows (it needs the out-of-gamut values).
        let skip_clamp = if p.gamut.is_some() { 1.0 } else { 0.0 };
        let bw = match p.bw_xyz_remap {
            Some((m, q)) => [m as f32, q as f32, 1.0, skip_clamp],
            None => [1.0, 0.0, 0.0, skip_clamp],
        };
        let params = ScanParams {
            width: images.width,
            height: images.height,
            n_wavelengths: n_wavelengths as u32,
            normalization: p.scan_normalization as f32,
            columns: std140_columns(p.scan_xyz_to_rgb),
            bw,
        };
        let (channel_density, mut base_density) =
            sanitize_spectral_inputs(channel_density, base_density, n_wavelengths);
        base_density.resize(n_wavelengths, 0.0);
        self.chain_pass(
            "scan",
            include_str!("../../../spektrafilm-shaders/wgsl/scan_spectral.wgsl"),
            &self.uniform_buffer("scan_params", &params),
            &[
                &images.buf_a,
                &self.storage_buffer("scan_cd", &channel_density),
                &self.storage_buffer("scan_bd", &base_density),
                &self.storage_buffer("view_illu", &narrow_to_f32(p.viewing_illuminant)),
                &self.storage_buffer("cmf_x", &spektrafilm_math::spectral::CMF_X),
                &self.storage_buffer("cmf_y", &spektrafilm_math::spectral::CMF_Y),
                &self.storage_buffer("cmf_z", &spektrafilm_math::spectral::CMF_Z),
            ],
            &images.buf_b,
        )
    }

    /// Build a pass for a shader that binds, in this order, one uniform
    /// buffer, the read-only `inputs`, and one read-write `output`.
    fn chain_pass(
        &self,
        label: &str,
        shader_source: &'static str,
        params: &wgpu::Buffer,
        inputs: &[&wgpu::Buffer],
        output: &wgpu::Buffer,
    ) -> ChainPass {
        let mut binding_types = vec![wgpu::BufferBindingType::Uniform];
        binding_types.resize(
            1 + inputs.len(),
            wgpu::BufferBindingType::Storage { read_only: true },
        );
        binding_types.push(wgpu::BufferBindingType::Storage { read_only: false });
        let pipe = self.cached_pipeline(shader_source, &binding_types);

        let buffers = std::iter::once(params)
            .chain(inputs.iter().copied())
            .chain(std::iter::once(output));
        let entries: Vec<_> = buffers
            .enumerate()
            .map(|(i, buffer)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &pipe.layout,
            entries: &entries,
        });
        ChainPass {
            pipeline: pipe.pipeline,
            bind_group,
            workgroup_size: self.workgroup_size,
        }
    }

    /// Storage buffer with the size of the images of the film chain.
    pub(super) fn create_image_buffer(&self, label: &str, images: &ChainImages) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: images.size_bytes(),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        })
    }
}

/// The ping-pong image buffers of the film chain (H*W*3 f32 values each).
/// `readback` is `None` when `buf_b` can be mapped directly.
pub(super) struct ChainImages {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) buf_a: wgpu::Buffer,
    pub(super) buf_b: wgpu::Buffer,
    pub(super) readback: Option<wgpu::Buffer>,
}

impl ChainImages {
    pub(super) fn n_pixels(&self) -> u32 {
        self.width * self.height
    }

    pub(super) fn size_bytes(&self) -> u64 {
        self.buf_b.size()
    }

    /// Dispatch grid of the blur shaders, which use 16×16 workgroups.
    pub(super) fn blur_workgroups(&self) -> (u32, u32) {
        (self.width.div_ceil(16), self.height.div_ceil(16))
    }
}

/// One per-pixel compute pass of the film chain.
struct ChainPass {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    workgroup_size: u32,
}

impl ChainPass {
    fn encode(&self, encoder: &mut wgpu::CommandEncoder, n_pixels: u32) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(n_pixels.div_ceil(self.workgroup_size), 1, 1);
    }
}
