use ideogram46::{prompt, sampler, schedule, text, vae};
use std::{env, path::Path};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().collect();
    if matches!(args.get(1).map(String::as_str), Some("--version" | "-V")) {
        println!("ideogram46 {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    if args.len() == 1 || matches!(args.get(1).map(String::as_str), Some("--help" | "-h")) {
        println!("ideogram46 {} — native Apple Silicon inference\n\nUsage:\n  ideogram46 generate MODEL PROMPT WIDTH HEIGHT STEPS SEED OUTPUT.png\n  ideogram46 denoise MODEL PROMPT WIDTH HEIGHT STEPS SEED LATENT.bin\n  ideogram46 decode MODEL WIDTH HEIGHT LATENT.bin OUTPUT.png\n  ideogram46 encode-text MODEL PROMPT OUTPUT\n  ideogram46 inspect MODEL PROMPT WIDTH HEIGHT STEPS", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    if args.get(1).map(String::as_str) == Some("generate") {
        if args.len() != 9 {
            return Err(
                "Usage: ideogram46 generate MODEL PROMPT WIDTH HEIGHT STEPS SEED OUTPUT.png".into(),
            );
        }
        if env::var_os("IDEOGRAM_TRACE_CONDITIONING_ONLY").is_some()
            || env::var_os("IDEOGRAM_TRACE_LIMIT").is_some()
        {
            return Err("partial trace is only supported by the denoise diagnostic".into());
        }
        return objc::rc::autoreleasepool(|| -> Result<(), Box<dyn std::error::Error>> {
            let model = Path::new(&args[2]);
            let (width, height, steps, seed) = (
                args[4].parse()?,
                args[5].parse()?,
                args[6].parse()?,
                args[7].parse()?,
            );
            schedule::timesteps(width, height, steps)?;
            let x = prompt::inputs(model, &args[3], width, height)?;
            let features = text::encode(model, &x.ids)?;
            let z = sampler::denoise(model, &x, features, width, height, steps, seed)?;
            vae::decode(model, &z, width, height, Path::new(&args[8]))?;
            Ok(())
        });
    }
    if args.get(1).map(String::as_str) == Some("decode") {
        if args.len() != 7 {
            return Err("Usage: ideogram46 decode MODEL WIDTH HEIGHT LATENT.bin OUTPUT.png".into());
        }
        let (width, height): (usize, usize) = (args[3].parse()?, args[4].parse()?);
        let tokens = (width / 16)
            .checked_mul(height / 16)
            .filter(|&n| n > 0 && n <= 65536)
            .ok_or("invalid latent size")?;
        if width % 16 != 0 || height % 16 != 0 {
            return Err("invalid latent size".into());
        }
        let expected = tokens * 128 * 4;
        if std::fs::metadata(&args[5])?.len() != expected as u64 {
            return Err("invalid latent size".into());
        }
        let raw = std::fs::read(&args[5])?;
        if raw.len() != expected {
            return Err("invalid latent size".into());
        }
        let z = unsafe {
            mlx_rs::Array::from_raw_data(
                raw.as_ptr().cast(),
                &[1, tokens as i32, 128],
                mlx_rs::Dtype::Float32,
            )
        };
        vae::decode(Path::new(&args[2]), &z, width, height, Path::new(&args[6]))?;
        return Ok(());
    }
    if args.get(1).map(String::as_str) == Some("denoise") {
        if args.len() != 9 {
            return Err(
                "Usage: ideogram46 denoise MODEL PROMPT WIDTH HEIGHT STEPS SEED LATENT".into(),
            );
        }
        return objc::rc::autoreleasepool(|| -> Result<(), Box<dyn std::error::Error>> {
            let model = Path::new(&args[2]);
            let (width, height, steps, seed) = (
                args[4].parse()?,
                args[5].parse()?,
                args[6].parse()?,
                args[7].parse()?,
            );
            schedule::timesteps(width, height, steps)?;
            let x = prompt::inputs(model, &args[3], width, height)?;
            let features = text::encode(model, &x.ids)?;
            let z = sampler::denoise(model, &x, features, width, height, steps, seed)?;
            sampler::write_latent(&z, Path::new(&args[8]))?;
            Ok(())
        });
    }
    if args.get(1).map(String::as_str) == Some("encode-text") {
        if args.len() != 5 {
            return Err("Usage: ideogram46 encode-text MODEL PROMPT OUTPUT".into());
        }
        let model = Path::new(&args[2]);
        let x = prompt::inputs(model, &args[3], 16, 16)?;
        text::write(model, &x.ids, Path::new(&args[4]))?;
        return Ok(());
    }
    if args.get(1).map(String::as_str) == Some("inspect") {
        if args.len() != 7 {
            return Err("Usage: ideogram46 inspect MODEL PROMPT WIDTH HEIGHT STEPS".into());
        }
        let (width, height, steps) = (args[4].parse()?, args[5].parse()?, args[6].parse()?);
        let x = prompt::inputs(Path::new(&args[2]), &args[3], width, height)?;
        println!(
            "{}",
            serde_json::json!({"ids":x.ids,"positions":x.positions,"indicator":x.indicator,"grid":x.grid,"timesteps":schedule::timesteps(width,height,steps)?})
        );
        return Ok(());
    }
    Err("Usage: ideogram46 <generate|denoise|decode|encode-text|inspect> ...".into())
}
