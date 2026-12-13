//! Pixel fidelity metrics for equal-sized PNGs (RGB; not aesthetic quality).
//! Gaussian SSIM matches the historical reference's 11x11 valid window.
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn gaussian() -> [f64; 11] {
    let mut g = std::array::from_fn(|i| (-((i as f64 - 5.0).powi(2)) / 4.5).exp());
    let sum: f64 = g.iter().sum();
    for x in &mut g {
        *x /= sum;
    }
    g
}

fn smooth(values: &[f64], width: usize, height: usize, g: &[f64; 11]) -> Vec<f64> {
    let w = width - 10;
    let mut horizontal = vec![0.; w * height];
    for y in 0..height {
        for x in 0..w {
            horizontal[y * w + x] = (0..11).map(|i| g[i] * values[y * width + x + i]).sum();
        }
    }
    let mut out = vec![0.; w * (height - 10)];
    for y in 0..height - 10 {
        for x in 0..w {
            out[y * w + x] = (0..11).map(|i| g[i] * horizontal[(y + i) * w + x]).sum();
        }
    }
    out
}

fn ssim(a: &[u8], b: &[u8], width: usize, height: usize) -> f64 {
    if a == b {
        return 1.;
    }
    let g = gaussian();
    let c1 = (0.01f64 * 255.).powi(2);
    let c2 = (0.03f64 * 255.).powi(2);
    let mut total = 0.;
    for channel in 0..3 {
        let a: Vec<f64> = a.chunks_exact(3).map(|p| f64::from(p[channel])).collect();
        let b: Vec<f64> = b.chunks_exact(3).map(|p| f64::from(p[channel])).collect();
        let u = smooth(&a, width, height, &g);
        let v = smooth(&b, width, height, &g);
        let aa = smooth(
            &a.iter().map(|x| x * x).collect::<Vec<_>>(),
            width,
            height,
            &g,
        );
        let bb = smooth(
            &b.iter().map(|x| x * x).collect::<Vec<_>>(),
            width,
            height,
            &g,
        );
        let ab = smooth(
            &a.iter().zip(&b).map(|(x, y)| x * y).collect::<Vec<_>>(),
            width,
            height,
            &g,
        );
        for i in 0..u.len() {
            let (x, y) = (u[i], v[i]);
            total += (2. * x * y + c1) * (2. * (ab[i] - x * y) + c2)
                / ((x * x + y * y + c1) * (aa[i] - x * x + bb[i] - y * y + c2));
        }
    }
    total / (3 * (width - 10) * (height - 10)) as f64
}

fn compare(reference: &Path, candidate: &Path) -> Result<serde_json::Value> {
    let a = image::open(reference)?.to_rgb8();
    let b = image::open(candidate)?.to_rgb8();
    let (w, h) = a.dimensions();
    if (w, h) != b.dimensions() || w < 11 || h < 11 {
        return Err("images must have equal dimensions of at least 11x11".into());
    }
    let a = a.as_raw();
    let b = b.as_raw();
    let mut squared = 0u64;
    let mut exact = 0usize;
    let mut max = 0u8;
    for (&x, &y) in a.iter().zip(b) {
        let d = x.abs_diff(y);
        squared += u64::from(d) * u64::from(d);
        exact += usize::from(d == 0);
        max = max.max(d);
    }
    let exact_pixels = a
        .chunks_exact(3)
        .zip(b.chunks_exact(3))
        .filter(|(x, y)| x == y)
        .count();
    let mse = squared as f64 / a.len() as f64;
    let psnr = (mse > 0.).then(|| 10. * (255f64.powi(2) / mse).log10());
    Ok(serde_json::json!({
        "width":w,"height":h,"rmse":mse.sqrt(),"psnr_db":psnr,
        "ssim_rgb":ssim(a,b,w as usize,h as usize),
        "exact_channel_fraction":exact as f64/a.len() as f64,
        "exact_pixel_fraction":exact_pixels as f64/(a.len()/3) as f64,
        "max_abs":max
    }))
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() == 2 && args[0] == "--rgb" {
        use std::io::Write;
        let img = image::open(Path::new(&args[1]))?.to_rgb8();
        std::io::stdout().lock().write_all(img.as_raw())?;
        return Ok(());
    }
    if args.len() != 2 {
        return Err("Usage: image_compare REFERENCE.png CANDIDATE.png".into());
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&compare(Path::new(&args[0]), Path::new(&args[1]))?)?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn identical_is_exact() {
        let a = vec![73; 16 * 16 * 3];
        assert_eq!(ssim(&a, &a, 16, 16), 1.);
    }
    #[test]
    fn constants_match_closed_form() {
        let a = vec![20; 16 * 16 * 3];
        let b = vec![40; 16 * 16 * 3];
        let c1 = (0.01f64 * 255.).powi(2);
        let expected = (2. * 20. * 40. + c1) / (20f64.powi(2) + 40f64.powi(2) + c1);
        assert!((ssim(&a, &b, 16, 16) - expected).abs() < 1e-10);
    }
}
