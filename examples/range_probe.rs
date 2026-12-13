//! Determine whether power-of-two scaled BF16 values can be encoded
//! losslessly as FP16. No change to the checkpoint or production arithmetic.
#[path = "../src/checkpoint.rs"]
#[allow(dead_code)]
mod checkpoint;
use checkpoint::Checkpoint;
use serde_json::json;
use std::{fs, path::Path};

#[derive(Clone, Copy)]
struct Range {
    min_lsb: i32,
    max_msb: i32,
    nonzero: u64,
    nonfinite: u64,
}
impl Range {
    fn new() -> Self {
        Self {
            min_lsb: i32::MAX,
            max_msb: i32::MIN,
            nonzero: 0,
            nonfinite: 0,
        }
    }
    fn observe(&mut self, b: u16) {
        let x = b & 0x7fff;
        if x == 0 {
            return;
        }
        let exp = (x >> 7) as i32;
        if exp == 255 {
            self.nonfinite += 1;
            return;
        }
        let sig = if exp == 0 { x & 127 } else { 128 + (x & 127) };
        let base = if exp == 0 { -133 } else { exp - 134 };
        self.min_lsb = self.min_lsb.min(base + sig.trailing_zeros() as i32);
        self.max_msb = self.max_msb.max(base + (15 - sig.leading_zeros()) as i32);
        self.nonzero += 1;
    }
    fn report(&self) -> serde_json::Value {
        let lo = -24 - self.min_lsb;
        let hi = 15 - self.max_msb;
        json!({"nonzero":self.nonzero,"nonfinite":self.nonfinite,"min_lsb":self.min_lsb,"max_msb":self.max_msb,
           "scale_min_power":lo,"scale_max_power":hi,"lossless_scaled_half":self.nonfinite==0 && self.nonzero>0 && lo<=hi})
    }
}
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}
fn round_bf16(v: f32) -> u16 {
    let b = v.to_bits();
    ((b.wrapping_add(0x7fff + ((b >> 16) & 1))) >> 16) as u16
}
fn u16s(raw: &[u8]) -> impl Iterator<Item = u16> + '_ {
    raw.chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args().collect();
    if a.len() != 3 {
        return Err("Usage: range_probe MODEL TRACE_DIR".into());
    }
    let cp = Checkpoint::open(Path::new(&a[1]))?;
    let mut data = Vec::new();
    for name in ["step-0-h.bin", "step-0-hidden.bin"] {
        let raw = fs::read(Path::new(&a[2]).join(name))?;
        let mut r = Range::new();
        for b in u16s(&raw) {
            r.observe(b)
        }
        data.push(json!({"tensor":name,"range":r.report()}));
    }
    for layer in 0..4 {
        for name in ["feed_forward.w1", "feed_forward.w3", "feed_forward.w2"] {
            let k = format!("layers.{layer}.{name}");
            let (_, _, w) = cp.tensor(&format!("{k}.weight"))?;
            let (_, _, s) = cp.tensor(&format!("{k}.scales"))?;
            let (_, _, b) = cp.tensor(&format!("{k}.biases"))?;
            let mut r = Range::new();
            let mut local = [0u64; 65];
            for ((codes, sc), bi) in w.chunks_exact(64).zip(u16s(&s)).zip(u16s(&b)) {
                let sc = bf16_to_f32(sc);
                let bi = bf16_to_f32(bi);
                let mut group = Range::new();
                for &q in codes {
                    let v = round_bf16(q as f32 * sc + bi);
                    r.observe(v);
                    group.observe(v);
                }
                if group.nonzero > 0 {
                    let span = (group.max_msb - group.min_lsb).clamp(0, 64) as usize;
                    local[span] += 1;
                }
            }
            data.push(json!({"tensor":k,"range":r.report(),"group_exponent_span_histogram":local.to_vec()}));
        }
    }
    println!("{}", serde_json::to_string_pretty(&data)?);
    Ok(())
}
