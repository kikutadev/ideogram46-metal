//! Repeated real-input DiT benchmark using the native trace format.
use ideogram46::dit::Engine;
use serde_json::json;
use std::{fs, path::Path, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 7 {
        return Err("Usage: dit_bench MODEL TRACE_DIR LAYERS TRIALS OUTPUT.bin LABEL".into());
    }
    let model = Path::new(&args[1]);
    let dir = Path::new(&args[2]);
    let layers: usize = args[3].parse()?;
    let trials: usize = args[4].parse()?;
    if !(1..=34).contains(&layers) || trials == 0 {
        return Err("invalid layers/trials".into());
    }
    let h = fs::read(dir.join("step-0-h.bin"))?;
    let mods = fs::read(dir.join("step-0-mods.bin"))?;
    const HIDDEN: usize = 4608;
    const MOD_BYTES: usize = 4 * HIDDEN * 2;
    if h.len() % (HIDDEN * 2) != 0 || mods.len() != 34 * MOD_BYTES {
        return Err("invalid trace dimensions".into());
    }
    let n = h.len() / (HIDDEN * 2);
    let mods: Vec<_> = mods
        .chunks_exact(MOD_BYTES)
        .take(layers)
        .map(|m| m.to_vec())
        .collect();
    objc::rc::autoreleasepool(|| -> Result<(), Box<dyn std::error::Error>> {
        let mut engine = Engine::in_memory(
            model,
            n,
            &fs::read(dir.join("co.bin"))?,
            &fs::read(dir.join("si.bin"))?,
            &fs::read(dir.join("table.bin"))?,
        )?;
        let mut reference: Option<Vec<u8>> = None;
        let mut rows = Vec::with_capacity(trials);
        for i in 0..=trials {
            let start = Instant::now();
            let (out, gpu_ms, read_ms) = engine.step(&h, &mods)?;
            let wall_ms = start.elapsed().as_secs_f64() * 1000.;
            if let Some(ref r) = reference {
                if r.as_slice() != out {
                    return Err("non-deterministic repeated output".into());
                }
            } else {
                reference = Some(out.to_vec());
            }
            if i > 0 {
                rows.push(json!({"gpu_ms":gpu_ms,"wall_ms":wall_ms,"read_ms":read_ms}));
            }
        }
        fs::write(&args[5], reference.unwrap())?;
        println!(
            "{}",
            json!({"label":args[6],"tokens":n,"layers":layers,"trials":rows})
        );
        Ok(())
    })
}
