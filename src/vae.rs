//! Flux2 VAE decoder. Full-image FP32 group statistics, BF16 norm/SiLU,
//! FP32 checkpoint convolution and bounded strips with one-row halos.
use crate::{
    checkpoint::Checkpoint,
    latent_stats::{LATENT_SCALE, LATENT_SHIFT},
    tensor,
};
use mlx_rs::{fast, nn, ops, ops::indexing::TryIndexOp, Array, Dtype};
use std::path::Path;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const ROWS: i32 = 16;
const GROUPS: i32 = 32;
fn f(v: f32) -> Array {
    Array::from_f32(v)
}
fn eval(a: Array) -> Result<Array> {
    a.eval()?;
    Ok(a)
}
struct Conv {
    w: Array,
    b: Array,
}
impl Conv {
    fn load(cp: &Checkpoint, key: &str) -> Result<Self> {
        let mut w = tensor::tensor(cp, &format!("{key}.weight"))?;
        if cp.diffusers_layout() {
            w = w.transpose_axes(&[0, 2, 3, 1])?.as_dtype(Dtype::Float32)?;
        }
        Ok(Self {
            w,
            b: tensor::tensor(cp, &format!("{key}.bias"))?.as_dtype(Dtype::Float32)?,
        })
    }
    fn run(&self, x: &Array, pad: i32) -> Result<Array> {
        Ok(ops::conv2d(x, &self.w, None, Some((pad, pad)), None, None)?.add(&self.b)?)
    }
    fn rows(
        &self,
        source: impl FnOnce(i32, i32) -> Result<Array>,
        a: i32,
        b: i32,
        height: i32,
    ) -> Result<Array> {
        let x = source((a - 1).max(0), (b + 1).min(height))?;
        let x = ops::pad(
            &x,
            &[
                (0, 0),
                ((a == 0) as i32, (b == height) as i32),
                (1, 1),
                (0, 0),
            ],
            None,
            None,
        )?;
        self.run(&x, 0)
    }
}
struct Norm {
    w: Array,
    b: Array,
}
impl Norm {
    fn load(cp: &Checkpoint, key: &str) -> Result<Self> {
        Ok(Self {
            w: tensor::tensor(cp, &format!("{key}.weight"))?.as_dtype(Dtype::Float32)?,
            b: tensor::tensor(cp, &format!("{key}.bias"))?.as_dtype(Dtype::Float32)?,
        })
    }
    fn silu(&self, x: &Array, mean: &Array, inv: &Array) -> Result<Array> {
        let s = x.shape();
        let x = x
            .as_dtype(Dtype::Float32)?
            .reshape(&[s[0], s[1], s[2], GROUPS, s[3] / GROUPS])?;
        let y = x
            .subtract(mean.reshape(&[1, 1, 1, GROUPS, 1])?)?
            .multiply(inv.reshape(&[1, 1, 1, GROUPS, 1])?)?;
        let y = y
            .reshape(s)?
            .multiply(&self.w)?
            .add(&self.b)?
            .as_dtype(Dtype::Bfloat16)?;
        Ok(nn::silu(y)?)
    }
    fn full(&self, x: &Array) -> Result<Array> {
        let s = x.shape();
        let c = s[3];
        let y = x
            .as_dtype(Dtype::Float32)?
            .reshape(&[1, -1, GROUPS, c / GROUPS])?
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[1, GROUPS, -1])?;
        let y = fast::layer_norm(y, None, None, 1e-6)?;
        let y = y
            .reshape(&[1, GROUPS, -1, c / GROUPS])?
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(s)?;
        Ok(self
            .w
            .multiply(y)?
            .add(&self.b)?
            .as_dtype(Dtype::Bfloat16)?)
    }
}
struct Strips {
    parts: Vec<Option<Array>>,
    h: i32,
    w: i32,
    c: i32,
}
impl Strips {
    fn split(x: Array) -> Result<Self> {
        let s = x.shape();
        let (h, w, c) = (s[1], s[2], s[3]);
        let parts = (0..h)
            .step_by(ROWS as usize)
            .map(|a| {
                Ok(Some(eval(x.try_index((
                    ..,
                    a..(a + ROWS).min(h),
                    ..,
                    ..,
                ))?)?))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { parts, h, w, c })
    }
    fn new(parts: Vec<Option<Array>>, h: i32) -> Result<Self> {
        let s = parts
            .first()
            .and_then(Option::as_ref)
            .ok_or("empty strips")?
            .shape();
        Ok(Self {
            h,
            w: s[2],
            c: s[3],
            parts,
        })
    }
    fn gather(&self, a: i32, b: i32) -> Result<Array> {
        let mut out = vec![];
        for i in a / ROWS..=(b - 1) / ROWS {
            let p = self.parts[i as usize].as_ref().ok_or("released row used")?;
            out.push(p.try_index((
                ..,
                (a - i * ROWS).max(0)..(b - i * ROWS).min(p.shape()[1]),
                ..,
                ..,
            ))?);
        }
        if out.len() == 1 {
            Ok(out.remove(0))
        } else {
            Ok(ops::concatenate(&out, 1)?)
        }
    }
    fn join(&self) -> Result<Array> {
        self.gather(0, self.h).and_then(eval)
    }
    fn stats(&self) -> Result<(Array, Array)> {
        let mut total = ops::zeros::<f32>(&[1, GROUPS])?;
        for p in &self.parts {
            let p = p
                .as_ref()
                .ok_or("missing stats row")?
                .as_dtype(Dtype::Float32)?
                .reshape(&[1, -1, GROUPS, self.c / GROUPS])?;
            total = eval(total.add(p.sum_axes(&[1, 3], false)?)?)?;
        }
        let count = f((self.h * self.w * self.c / GROUPS) as f32);
        let mean = eval(total.divide(&count)?)?;
        let mut squares = ops::zeros::<f32>(&[1, GROUPS])?;
        for p in &self.parts {
            let p = p
                .as_ref()
                .ok_or("missing stats row")?
                .as_dtype(Dtype::Float32)?
                .reshape(&[1, -1, GROUPS, self.c / GROUPS])?;
            let d = p.subtract(mean.reshape(&[1, 1, GROUPS, 1])?)?;
            squares = eval(squares.add(d.multiply(&d)?.sum_axes(&[1, 3], false)?)?)?;
        }
        Ok((mean, eval(squares.divide(count)?.add(f(1e-6))?.rsqrt()?)?))
    }
}
fn resnet(cp: &Checkpoint, key: &str, mut x: Strips) -> Result<Strips> {
    let n1 = Norm::load(cp, &format!("{key}.norm1"))?;
    let n2 = Norm::load(cp, &format!("{key}.norm2"))?;
    let c1 = Conv::load(cp, &format!("{key}.conv1"))?;
    let c2 = Conv::load(cp, &format!("{key}.conv2"))?;
    let shortcut = if c1.w.shape()[0] != x.c {
        Some(Conv::load(cp, &format!("{key}.conv_shortcut"))?)
    } else {
        None
    };
    let shrink = shortcut.is_some() && c1.w.shape()[0] < x.c;
    let (mean, inv) = x.stats()?;
    let mut out = vec![];
    for (i, a) in (0..x.h).step_by(ROWS as usize).enumerate() {
        let b = (a + ROWS).min(x.h);
        out.push(Some(eval(c1.rows(
            |a, b| n1.silu(&x.gather(a, b)?, &mean, &inv),
            a,
            b,
            x.h,
        )?)?));
        if shrink && i > 0 {
            let p = x.parts[i - 1].take().ok_or("missing shortcut row")?;
            x.parts[i - 1] = Some(eval(shortcut.as_ref().unwrap().run(&p, 0)?)?);
        }
    }
    if shrink {
        let i = x.parts.len() - 1;
        let p = x.parts[i].take().ok_or("missing last shortcut row")?;
        x.parts[i] = Some(eval(shortcut.as_ref().unwrap().run(&p, 0)?)?);
    }
    let mut h = Strips::new(out, x.h)?;
    let (mean, inv) = h.stats()?;
    let mut out = vec![];
    for (i, a) in (0..x.h).step_by(ROWS as usize).enumerate() {
        let b = (a + ROWS).min(x.h);
        let residual = x.parts[i].take().ok_or("missing residual row")?;
        let residual = if let Some(c) = &shortcut {
            if shrink {
                residual
            } else {
                c.run(&residual, 0)?
            }
        } else {
            residual
        };
        let y = c2
            .rows(|a, b| n2.silu(&h.gather(a, b)?, &mean, &inv), a, b, x.h)?
            .add(residual)?;
        out.push(Some(eval(y)?));
        if i > 0 {
            h.parts[i - 1] = None;
        }
    }
    Strips::new(out, x.h)
}
fn upsample(cp: &Checkpoint, key: &str, mut x: Strips) -> Result<Strips> {
    let conv = Conv::load(cp, key)?;
    let height = x.h * 2;
    let mut out = vec![];
    let mut released = 0;
    for a in (0..height).step_by(ROWS as usize) {
        let b = (a + ROWS).min(height);
        let y = conv.rows(
            |a, b| {
                let ia = a / 2;
                let ib = (b + 1) / 2;
                let slab = x.gather(ia, ib)?.reshape(&[1, ib - ia, 1, x.w, 1, x.c])?;
                let y = ops::broadcast_to(slab, &[1, ib - ia, 2, x.w, 2, x.c])?.reshape(&[
                    1,
                    2 * (ib - ia),
                    2 * x.w,
                    x.c,
                ])?;
                Ok(y.try_index((.., a - 2 * ia..b - 2 * ia, .., ..))?)
            },
            a,
            b,
            height,
        )?;
        out.push(Some(eval(y)?));
        let limit = if b == height { x.h } else { (b - 1) / 2 };
        while released < x.parts.len() && (((released + 1) as i32) * ROWS).min(x.h) <= limit {
            x.parts[released] = None;
            released += 1;
        }
    }
    Strips::new(out, height)
}
fn attention(cp: &Checkpoint, key: &str, x: Strips) -> Result<Strips> {
    let full = x.join()?;
    drop(x);
    let n = Norm::load(cp, &format!("{key}.group_norm"))?.full(&full)?;
    let s = full.shape();
    let (h, w, c) = (s[1], s[2], s[3]);
    let linear = |name: &str, a: &Array| -> Result<Array> {
        let name = if cp.diffusers_layout() && name == "to_out" {
            "to_out.0"
        } else {
            name
        };
        let p = format!("{key}.{name}");
        let w = tensor::tensor(cp, &format!("{p}.weight"))?.as_dtype(Dtype::Float32)?;
        let b = tensor::tensor(cp, &format!("{p}.bias"))?.as_dtype(Dtype::Float32)?;
        Ok(ops::addmm(&b, a, w.transpose()?, None, None)?)
    };
    let proj = |name: &str| -> Result<Array> {
        Ok(linear(name, &n)?
            .reshape(&[1, h * w, 1, c])?
            .transpose_axes(&[0, 2, 1, 3])?)
    };
    let (q, k, v) = (proj("to_q")?, proj("to_k")?, proj("to_v")?);
    mlx_rs::transforms::eval([&q, &k, &v])?;
    let mut parts = vec![];
    for i in (0..h * w).step_by(512) {
        let chunk = q.try_index((.., .., i..(i + 512).min(h * w), ..))?;
        parts.push(eval(fast::scaled_dot_product_attention(
            &chunk,
            &k,
            &v,
            1.0 / (c as f32).sqrt(),
            None,
            None,
        )?)?);
    }
    let y = ops::concatenate(&parts, 2)?
        .transpose_axes(&[0, 2, 1, 3])?
        .reshape(&[1, h, w, c])?;
    Strips::split(eval(full.add(linear("to_out", &y)?)?)?)
}
pub fn decode(model: &Path, z: &Array, width: usize, height: usize, out: &Path) -> Result<()> {
    let cp = Checkpoint::open_dir(&model.join("vae"))?;
    let (gh, gw) = ((height / 16) as i32, (width / 16) as i32);
    if z.shape() != [1, gh * gw, 128] {
        return Err("invalid latent shape".into());
    }
    let z = z
        .multiply(Array::from_slice(&LATENT_SCALE, &[128]))?
        .add(Array::from_slice(&LATENT_SHIFT, &[128]))?;
    // Equivalent to NCHW unpatchification followed by NHWC conversion.
    let x = z
        .reshape(&[1, gh, gw, 2, 2, 32])?
        .transpose_axes(&[0, 1, 3, 2, 4, 5])?
        .reshape(&[1, gh * 2, gw * 2, 32])?;
    let x = Conv::load(&cp, "post_quant_conv")?.run(&x, 0)?;
    let x = Conv::load(&cp, "decoder.conv_in")?.run(&x, 1)?;
    let mut x = Strips::split(eval(x)?)?;
    x = resnet(&cp, "decoder.mid_block.resnets.0", x)?;
    x = attention(&cp, "decoder.mid_block.attentions.0", x)?;
    x = resnet(&cp, "decoder.mid_block.resnets.1", x)?;
    for i in 0..4 {
        for j in 0..3 {
            x = resnet(&cp, &format!("decoder.up_blocks.{i}.resnets.{j}"), x)?;
        }
        if i < 3 {
            x = upsample(&cp, &format!("decoder.up_blocks.{i}.upsamplers.0.conv"), x)?;
        }
    }
    let norm = Norm::load(&cp, "decoder.conv_norm_out")?;
    let conv = Conv::load(&cp, "decoder.conv_out")?;
    let (mean, inv) = x.stats()?;
    let mut rgb = Vec::with_capacity(width * height * 3);
    for (i, a) in (0..x.h).step_by(ROWS as usize).enumerate() {
        let y = conv.rows(
            |a, b| norm.silu(&x.gather(a, b)?, &mean, &inv),
            a,
            (a + ROWS).min(x.h),
            x.h,
        )?;
        let y = ops::clip(&y, (&f(-1.), &f(1.)))?
            .add(f(1.))?
            .multiply(f(127.5))?
            .round(None)?
            .as_dtype(Dtype::Uint8)?
            .contiguous()?;
        y.eval()?;
        rgb.extend_from_slice(y.try_as_slice::<u8>()?);
        if i > 0 {
            x.parts[i - 1] = None;
        }
    }
    image::save_buffer(
        out,
        &rgb,
        width as u32,
        height as u32,
        image::ColorType::Rgb8,
    )?;
    Ok(())
}
