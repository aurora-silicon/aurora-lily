//! INT8 activation reference shared by the Gemma matrix and grouped expert tests.
//! Each group of 32 values uses its own F32 scale, including after GeGLU.

const I8A_MIN_AMAX: f32 = f32::from_bits(0x0d80_0000);

pub fn splash_quant_group32(src: &[f32]) -> ([i8; 32], f32, f32) {
    assert_eq!(src.len(), 32);
    if src.iter().any(|v| !v.is_finite()) {
        return ([0i8; 32], f32::NAN, f32::NAN);
    }
    let amax = src.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    if amax <= I8A_MIN_AMAX || amax.is_nan() {
        return ([0i8; 32], 0.0, 0.0);
    }
    let sx = amax / 127.0;
    let inv = 127.0 / amax;
    let mut codes = [0i8; 32];
    let mut qsum = 0i32;
    for i in 0..32 {
        let q = (src[i] * inv).clamp(-127.0, 127.0).round_ties_even() as i32;
        codes[i] = q as i8;
        qsum += q;
    }
    (codes, sx, qsum as f32)
}

pub fn splash_dequant_row(row: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(row.len());
    for g in row.chunks_exact(32) {
        let (q, sx, _) = splash_quant_group32(g);
        for c in q {
            out.push(sx * c as f32);
        }
    }
    out
}
