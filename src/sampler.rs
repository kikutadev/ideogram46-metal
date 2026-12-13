//! Native text-to-image conditioning and diffusion. No filesystem IPC.
use crate::{checkpoint::Checkpoint, dit::Engine, prompt::Inputs, schedule, tensor};
use mlx_rs::{nn, ops, ops::indexing::TryIndexOp, Array, Dtype};
use std::{path::Path, time::Instant};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const D: i32 = 4608;
const BF: Dtype = Dtype::Bfloat16;
fn f(v: f32) -> Array {
    Array::from_f32(v)
}
fn bf(v: f32) -> mlx_rs::error::Result<Array> {
    Ok(f(v).as_dtype(BF)?)
}
fn with_bits<T>(a: &Array, f: impl FnOnce(&[u8]) -> Result<T>) -> Result<T> {
    let a = a.view::<u16>()?.contiguous()?;
    a.eval()?;
    let values = a.try_as_slice::<u16>()?;
    // The evaluated MLX array owns the contiguous storage for the entire call.
    let raw = unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * 2) };
    f(raw)
}
fn bits(a: &Array) -> Result<Vec<u8>> {
    with_bits(a, |raw| Ok(raw.to_vec()))
}
struct Linear {
    w: Array,
    s: Array,
    b: Array,
    bias: Array,
}
impl Linear {
    fn load(cp: &Checkpoint, k: &str) -> Result<Self> {
        let read = |suffix| tensor::tensor(cp, &format!("{k}.{suffix}"));
        let w = read("weight")?;
        let (s, b) = tensor::quant_params(cp, k, &w)?;
        Ok(Self {
            w,
            s,
            b,
            bias: read("bias")?,
        })
    }
    fn run(&self, x: &Array) -> mlx_rs::error::Result<Array> {
        Ok(tensor::linear(x, &self.w, &self.s, &self.b)?.add(&self.bias)?)
    }
}
fn rotary(cp: &Checkpoint, inputs: &Inputs) -> Result<(Array, Array)> {
    let inv = tensor::rotary(cp, 256)?;
    if inv.size() != 128 {
        return Err("invalid DiT rotary frequencies".into());
    }
    let n = inputs.positions.len() as i32;
    let selected: Vec<f32> = inputs
        .positions
        .iter()
        .flat_map(|pos| {
            (0..128).map(move |i| {
                let axis = if i < 60 && i % 3 == 1 {
                    1
                } else if i < 60 && i % 3 == 2 {
                    2
                } else {
                    0
                };
                pos[axis] as f32
            })
        })
        .collect();
    let x = Array::from_slice(&selected, &[1, n, 128]).multiply(inv)?;
    let emb = ops::concatenate(&[&x, &x], -1)?;
    Ok((emb.cos()?.as_dtype(BF)?, emb.sin()?.as_dtype(BF)?))
}
fn timestep(t: &Array, a: &Linear, b: &Linear, c: &Linear) -> mlx_rs::error::Result<Array> {
    let t = t.as_dtype(BF)?.as_dtype(Dtype::Float32)?.multiply(f(1e4))?;
    let freq = Array::from_slice(&(0..D / 2).map(|i| i as f32).collect::<Vec<_>>(), &[D / 2])
        .multiply(f(-(1e4f64.ln() / ((D / 2 - 1) as f64)) as f32))?
        .exp()?;
    let angle = t.reshape(&[1, 1])?.multiply(freq)?;
    let e = ops::concatenate(&[angle.sin()?, angle.cos()?], -1)?.as_dtype(BF)?;
    let e = b.run(&nn::silu(a.run(&e)?)?)?.reshape(&[1, 1, D])?;
    Ok(nn::silu(c.run(&e)?)?)
}
fn finish(
    h: &Array,
    adaln: &Array,
    z: &Array,
    dt: &Array,
    cond: i32,
    modulation: &Linear,
    linear: &Linear,
) -> mlx_rs::error::Result<Array> {
    let x = h.as_dtype(Dtype::Float32)?;
    let centered = x.subtract(x.mean_axis(-1, true)?)?;
    let norm = centered
        .multiply(
            centered
                .square()?
                .mean_axis(-1, true)?
                .add(f(1e-6))?
                .rsqrt()?,
        )?
        .as_dtype(BF)?;
    let scale = modulation.run(&nn::silu(adaln)?)?.add(bf(1.)?)?;
    let velocity = linear
        .run(&norm.multiply(scale)?)?
        .as_dtype(Dtype::Float32)?
        .try_index((.., cond.., ..))?;
    Ok(z.add(velocity.multiply(dt)?)?)
}
pub fn denoise(
    model: &Path,
    inputs: &Inputs,
    features: Array,
    width: usize,
    height: usize,
    steps: usize,
    seed: u64,
) -> Result<Array> {
    let cp = Checkpoint::open(model)?;
    let cond = inputs.ids.len() as i32;
    let n = inputs.positions.len() as i32;
    let img = n - cond;
    let (co, si) = rotary(&cp, inputs)?;
    let table = Array::from_slice(&(0..65536).map(|i| i as u16).collect::<Vec<_>>(), &[65536])
        .view_dtype(BF)?;
    let table = bits(&nn::silu(table)?)?;
    let trace = std::env::var_os("IDEOGRAM_TRACE_DIR").map(std::path::PathBuf::from);
    let dump = |name: &str, raw: &[u8]| -> Result<()> {
        if let Some(dir) = &trace {
            std::fs::write(dir.join(name), raw)?;
        }
        Ok(())
    };
    if trace.is_some() {
        dump("co.bin", &bits(&co)?)?;
        dump("si.bin", &bits(&si)?)?;
        dump("table.bin", &table)?;
    }
    let mut engine = Engine::in_memory(model, n as usize, &bits(&co)?, &bits(&si)?, &table)?;
    drop((co, si, table));
    let projected = Linear::load(&cp, "llm_cond_proj")?.run(&tensor::norm(
        &features.as_dtype(BF)?,
        &tensor::tensor(&cp, "llm_cond_norm.weight")?,
    )?)?;
    let llm = ops::concatenate(&[projected, ops::zeros_dtype(&[1, img, D], BF)?], 1)?;
    llm.eval()?;
    let mask_ids: Vec<i32> = inputs
        .indicator
        .iter()
        .map(|&i| if i == 2 { 1 } else { 0 })
        .collect();
    let ids = Array::from_slice(&mask_ids, &[1, n]);
    let im = ids.as_dtype(BF)?.reshape(&[1, n, 1])?;
    let image = tensor::tensor(&cp, "embed_image_indicator.weight")?.take_axis(&ids, 0)?;
    let reference = tensor::tensor(&cp, "reference_latent_indicator.weight")?
        .take_axis(ops::zeros::<i32>(&[1, n])?, 0)?;
    let pad = ops::zeros::<f32>(&[1, cond, 128])?;
    let input = Linear::load(&cp, "input_proj")?;
    let final_mod = Linear::load(&cp, "final_layer.adaln_modulation")?;
    let final_linear = Linear::load(&cp, "final_layer.linear")?;
    let ts = schedule::timesteps(width, height, steps)?;
    let a = Linear::load(&cp, "t_embedding.mlp_in")?;
    let b = Linear::load(&cp, "t_embedding.mlp_out")?;
    let c = Linear::load(&cp, "adaln_proj")?;
    let mut adaln = Vec::with_capacity(steps);
    // The reference compiles the complete time embedding together with begin().
    // Preserve MLX's fusion and scalar handling instead of evaluating eagerly.
    let mut compiled_time = mlx_rs::transforms::compile::compile(
        |v: &[Array]| -> mlx_rs::error::Result<Vec<Array>> {
            let layer = |i: usize| Linear {
                w: v[i].clone(),
                s: v[i + 1].clone(),
                b: v[i + 2].clone(),
                bias: v[i + 3].clone(),
            };
            Ok(vec![timestep(&v[0], &layer(1), &layer(5), &layer(9))?])
        },
        None,
    );
    for pair in &ts {
        let t = Array::from_slice(&[pair[0]], &[1]);
        let e = compiled_time(&[
            t,
            a.w.clone(),
            a.s.clone(),
            a.b.clone(),
            a.bias.clone(),
            b.w.clone(),
            b.s.clone(),
            b.b.clone(),
            b.bias.clone(),
            c.w.clone(),
            c.s.clone(),
            c.b.clone(),
            c.bias.clone(),
        ])?
        .remove(0);
        e.eval()?;
        adaln.push(e);
    }
    drop(compiled_time);
    drop((a, b, c, features));
    // Each layer's timestep modulation is independent of the latent and is
    // exactly the same QMM shape as the reference. Read each weight once,
    // not once per diffusion step. Only the tiny BF16 results stay resident.
    let mut mods = vec![Vec::with_capacity(34); steps];
    for i in 0..34 {
        let w = Linear::load(&cp, &format!("layers.{i}.adaln_modulation"))?;
        for (j, e) in adaln.iter().enumerate() {
            mods[j].push(bits(&w.run(e)?)?);
        }
    }
    drop(cp);
    let mut z = engine.normal_noise(seed, img)?;
    z.eval()?;
    if let Some(dir) = &trace {
        write_latent(&z, &dir.join("noise.bin"))?;
    }
    if trace.is_some() {
        dump("adaln.bin", &bits(&adaln[0])?)?;
        dump("mod.bin", &mods[0][0])?;
        for j in 0..steps {
            dump(&format!("step-{j}-adaln.bin"), &bits(&adaln[j])?)?;
            let all: Vec<u8> = mods[j].iter().flatten().copied().collect();
            dump(&format!("step-{j}-mods.bin"), &all)?;
        }
    }
    if trace.is_some() && std::env::var_os("IDEOGRAM_TRACE_CONDITIONING_ONLY").is_some() {
        return Ok(z);
    }
    mlx_rs::memory::clear_cache()?;
    // Match the reference's compiled final/latent update. Pass every array
    // explicitly: captured arrays are not supported by mlx-rs compile.
    let mut compiled_finish = mlx_rs::transforms::compile::compile(
        move |a: &[Array]| -> mlx_rs::error::Result<Vec<Array>> {
            let m = Linear {
                w: a[4].clone(),
                s: a[5].clone(),
                b: a[6].clone(),
                bias: a[7].clone(),
            };
            let l = Linear {
                w: a[8].clone(),
                s: a[9].clone(),
                b: a[10].clone(),
                bias: a[11].clone(),
            };
            Ok(vec![finish(&a[0], &a[1], &a[2], &a[3], cond, &m, &l)?])
        },
        None,
    );
    let limit = if trace.is_some() {
        std::env::var("IDEOGRAM_TRACE_LIMIT")
            .ok()
            .map(|s| s.parse::<usize>())
            .transpose()?
            .unwrap_or(steps)
            .min(steps)
    } else {
        steps
    };
    for (j, pair) in ts.iter().take(limit).enumerate() {
        let t = Instant::now();
        let x = ops::concatenate(&[&pad, &z], 1)?
            .as_dtype(BF)?
            .multiply(&im)?;
        let h = input
            .run(&x)?
            .multiply(&im)?
            .add(&llm)?
            .add(&image)?
            .add(&reference)?;
        // Borrow MLX storage through the synchronous transfer into the Metal
        // input buffer; skip the extra 36 MiB Vec allocation at 1024 square.
        let h_words = h.view::<u16>()?.contiguous()?;
        h_words.eval()?;
        let h_words = h_words.try_as_slice::<u16>()?;
        let hbits =
            unsafe { std::slice::from_raw_parts(h_words.as_ptr().cast::<u8>(), h_words.len() * 2) };
        if j == 0 {
            dump("h.bin", hbits)?;
        }
        if trace.is_some() {
            dump(&format!("step-{j}-h.bin"), hbits)?;
        }
        let (h, gpu_ms, read_ms) = engine.step(hbits, &mods[j])?;
        if trace.is_some() {
            dump(&format!("step-{j}-hidden.bin"), h)?;
        }
        if j == 0 {
            dump("hidden.bin", h)?;
        }
        let h = unsafe { Array::from_raw_data(h.as_ptr().cast(), &[1, n, D], BF) };
        z = compiled_finish(&[
            h,
            adaln[j].clone(),
            z,
            f(pair[1] - pair[0]),
            final_mod.w.clone(),
            final_mod.s.clone(),
            final_mod.b.clone(),
            final_mod.bias.clone(),
            final_linear.w.clone(),
            final_linear.s.clone(),
            final_linear.b.clone(),
            final_linear.bias.clone(),
        ])?
        .remove(0);
        z.eval()?;
        if let Some(dir) = &trace {
            write_latent(&z, &dir.join(format!("step-{j}-latent.bin")))?;
        }
        if j == 0 {
            if let Some(dir) = &trace {
                write_latent(&z, &dir.join("latent.bin"))?;
            }
        }
        eprintln!(
            "step {}/{}: {:.3}s (DiT GPU {:.3}s, weight reads {:.3}s)",
            j + 1,
            steps,
            t.elapsed().as_secs_f64(),
            gpu_ms / 1000.,
            read_ms / 1000.
        );
    }
    drop(engine);
    mlx_rs::memory::clear_cache()?;
    Ok(z)
}
pub fn write_latent(z: &Array, out: &Path) -> Result<()> {
    use std::io::Write;
    let z = z.contiguous()?;
    let values = z.try_as_slice::<f32>()?;
    let mut file = std::fs::File::create(out)?;
    file.write_all(unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * 4)
    })?;
    Ok(())
}
