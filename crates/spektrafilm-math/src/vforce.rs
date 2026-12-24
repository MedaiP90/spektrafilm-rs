//! Powers of 10 for the loops over pixels.
//!
//! On Apple systems, `exp10_inplace` uses vForce (part of the Accelerate
//! framework). `vvpow(y, exp, base, &n)` gets a buffer of 10.0 in `base` and
//! gives the same bits as `10.0f64.powf(x)`. The `base` allocation for each
//! call (64 K f64s = 512 KB at most) is small compared with the work.
//!
//! Other systems calculate `exp(x * ln(10))`, which is faster than `powf`. The
//! last bits can differ from `powf` and thus from Python. For normal values,
//! the relative difference is less than 1e-13.

// SAFETY: the declaration has the parameters of `vvpow` in `vForce.h`.
#[cfg(target_vendor = "apple")]
unsafe extern "C" {
    /// `y[i] = base[i] ^ exp[i]`. Note the order: exponent first, base
    /// second — Apple's vForce convention, not the math one.
    fn vvpow(y: *mut f64, exp: *const f64, base: *const f64, n: *const i32);
}

/// Calculate `10^x`. Infinity and NaN give the same results as `powf`.
#[inline]
pub fn exp10(x: f64) -> f64 {
    #[cfg(target_vendor = "apple")]
    {
        10.0f64.powf(x)
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        (x * std::f64::consts::LN_10).exp()
    }
}

/// Replace each value `x` of `buf` with `10^x`.
#[inline]
pub fn exp10_inplace(buf: &mut [f64]) {
    #[cfg(target_vendor = "apple")]
    {
        // Process in cache-friendly chunks. 64 K f64s is 512 KB —
        // fits in L2 on every Apple Silicon chip and lets the base
        // buffer stay tiny vs the working set.
        const CHUNK: usize = 1 << 16;
        let base = vec![10.0f64; CHUNK.min(buf.len()).max(1)];
        for slice in buf.chunks_mut(CHUNK) {
            let n = slice.len() as i32;
            // SAFETY: `slice` holds `n` values, and `base` holds at least `n`
            // values, because a chunk is not longer than `CHUNK` or `buf`. The
            // call works in place: `y` and `exp` are the same memory.
            unsafe { vvpow(slice.as_mut_ptr(), slice.as_ptr(), base.as_ptr(), &n) };
        }
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        for v in buf.iter_mut() {
            *v = exp10(*v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp10_inplace_agrees_with_powf_for_normal_values() {
        const LIMIT: f64 = 1e-13;
        let exponents: Vec<f64> = (-20_000..=20_000).map(|i| f64::from(i) * 1e-3).collect();
        let mut powers = exponents.clone();
        exp10_inplace(&mut powers);
        for (&x, &power) in exponents.iter().zip(&powers) {
            let expected = 10.0f64.powf(x);
            let difference = ((power - expected) / expected).abs();
            assert!(
                difference < LIMIT,
                "10^{x}: relative difference {difference:e}"
            );
        }
    }

    #[test]
    fn exp10_inplace_keeps_infinity_and_nan() {
        let mut powers = [f64::INFINITY, f64::NEG_INFINITY, f64::NAN];
        exp10_inplace(&mut powers);
        assert_eq!(powers[..2], [f64::INFINITY, 0.0]);
        assert!(powers[2].is_nan());
    }

    #[test]
    fn exp10_agrees_with_exp10_inplace() {
        let mut powers = [-3.25, 0.0, 0.7];
        let expected = powers.map(exp10);
        exp10_inplace(&mut powers);
        assert_eq!(powers, expected);
    }
}
