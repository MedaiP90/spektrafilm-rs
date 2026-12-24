//! Optional time measurement of the render stages.

use std::time::Instant;

/// Tell if the user set the variable `SPEKTRAFILM_STAGE_TIMINGS`.
pub fn stage_timings_enabled() -> bool {
    std::env::var_os("SPEKTRAFILM_STAGE_TIMINGS").is_some()
}

/// Print the time since `start` to stderr if `enabled` is true.
pub fn print_stage_timing(enabled: bool, stage: &str, start: Instant) {
    if enabled {
        eprintln!("stage {stage}: {} ms", start.elapsed().as_millis());
    }
}
