//! Probabilities from logits and what is chosen by them (DiffusionGemma): the
//! reference the GPU kernels are checked against.

/// One row of `Backend::soften`: its likeliest token, the drawn one, and its
/// entropy.
pub fn soften(x: &mut [f32], temperature: f32, draw: f32) -> (u32, u32, f32) {
    let mut best = 0;
    for (i, v) in x.iter().enumerate() {
        if *v > x[best] {
            best = i;
        }
    }
    let max = x[best];
    let mut total = 0.0f64;
    for v in x.iter_mut() {
        *v = (*v - max) / temperature;
        total += f64::from(v.exp());
    }
    let (log_total, scale) = (total.ln() as f32, (1.0 / total) as f32);
    let (mut entropy, mut sum, mut drawn) = (0.0f64, 0.0f64, None);
    for (i, v) in x.iter_mut().enumerate() {
        let log = *v;
        *v = log.exp() * scale;
        if *v > 0.0 {
            entropy -= f64::from(*v) * f64::from(log - log_total);
        }
        sum += f64::from(*v);
        if drawn.is_none() && sum > f64::from(draw) {
            drawn = Some(i);
        }
    }
    (best as u32, drawn.unwrap_or(best) as u32, entropy as f32)
}

/// One row of `Backend::mix_table`.
pub fn mix_table(x: &[f32], table: &[f32], out: &mut [f32]) {
    out.fill(0.0);
    for (p, row) in x.iter().zip(table.chunks_exact(out.len())) {
        out.iter_mut().zip(row).for_each(|(o, v)| *o += p * v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logits_become_probabilities() {
        // e^0 : e^ln 3 at temperature 1; at a half the odds are squared.
        let ln3 = 3.0f32.ln();
        for (t, p) in [(1.0, 0.75f32), (0.5, 0.9)] {
            let mut x = [0.0, ln3];
            let (best, drawn, entropy) = soften(&mut x, t, 0.5);
            assert!((x[1] - p).abs() < 1e-6 && (x[0] - (1.0 - p)).abs() < 1e-6);
            assert_eq!((best, drawn), (1, 1));
            let want = -p * p.ln() - (1.0 - p) * (1.0 - p).ln();
            assert!((entropy - want).abs() < 1e-6, "{entropy} {want}");
        }
        // The draw falls on the first token up to its share.
        for (draw, token) in [(0.0, 0), (0.24, 0), (0.26, 1), (1.0, 1)] {
            assert_eq!(soften(&mut [0.0, ln3], 1.0, draw).1, token, "{draw}");
        }
        // The first of equals.
        assert_eq!(soften(&mut [1.0, 2.0, 2.0], 1.0, 0.0).0, 1);
        let mut out = [0.0; 2];
        mix_table(&[0.25, 0.75], &[4.0, 8.0, 0.0, 4.0], &mut out);
        assert_eq!(out, [1.0, 5.0]);
    }
}
