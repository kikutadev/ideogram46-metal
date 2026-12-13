//! Stream the Qwen3-VL text tower from BF16 or affine Q8 weights.
use crate::{
    checkpoint::Checkpoint,
    tensor::{self, norm, tensor},
};
use mlx_rs::{fast, nn, ops, ops::indexing::TryIndexOp, Array, Dtype};
use std::{cell::RefCell, collections::HashMap, io, path::Path};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const TAPS: [usize; 13] = [1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 36];
/// A lazy MLX Load primitive reads directly into its allocator, avoiding the
/// intermediate CPU Vec and second copy for every projection. Removing each
/// array from the map before evaluation prevents the full tower staying live.
struct TextWeights<'a> {
    cp: &'a Checkpoint,
    lazy: Option<RefCell<HashMap<String, Array>>>,
}
impl<'a> TextWeights<'a> {
    fn new(cp: &'a Checkpoint, dir: &Path, lazy: bool) -> Result<Self> {
        let arrays = if lazy {
            let mut arrays = HashMap::new();
            for name in cp.shard_names() {
                for (key, value) in Array::load_safetensors(dir.join(name))? {
                    if arrays.insert(key.clone(), value).is_some() {
                        return Err(format!("duplicate tensor {key}").into());
                    }
                }
            }
            Some(RefCell::new(arrays))
        } else {
            None
        };
        Ok(Self { cp, lazy: arrays })
    }
    fn take(&self, key: &str) -> Result<Array> {
        if let Some(arrays) = &self.lazy {
            let mut arrays = arrays.borrow_mut();
            arrays
                .remove(key)
                .or_else(|| arrays.remove(&format!("language_model.{key}")))
                .ok_or_else(|| format!("missing or already consumed tensor {key}").into())
        } else {
            tensor(self.cp, key)
        }
    }
    fn linear(&self, k: &str, x: &Array) -> Result<Array> {
        let w = self.take(&format!("{k}.weight"))?;
        let (s, b) = match w.dtype() {
            Dtype::Bfloat16 => {
                return Ok(x.matmul(w.transpose()?)?);
            }
            Dtype::Uint32 => (
                self.take(&format!("{k}.scales"))?,
                self.take(&format!("{k}.biases"))?,
            ),
            _ => return Err(format!("unsupported linear weight dtype at {k}").into()),
        };
        Ok(tensor::linear(x, &w, &s, &b)?)
    }
}
fn rope(x: &Array, co: &Array, si: &Array) -> Result<Array> {
    let a = x.try_index((.., .., .., ..64))?;
    let b = x.try_index((.., .., .., 64..))?;
    let rotated = ops::concatenate(&[b.negative()?, a], -1)?;
    Ok(x.multiply(co)?.add(rotated.multiply(si)?)?)
}
fn expand_kv(x: &Array, n: i32) -> Result<Array> {
    Ok(
        ops::broadcast_to(x.reshape(&[1, 8, 1, n, 128])?, &[1, 8, 4, n, 128])?
            .reshape(&[1, 32, n, 128])?,
    )
}
pub fn encode(model: &Path, ids: &[u32]) -> Result<Array> {
    let cp = Checkpoint::open_dir(&model.join("text_encoder"))?;
    let n = i32::try_from(ids.len())?;
    if n < 1 || n > 2048 {
        return Err("invalid text token count".into());
    }
    mlx_rs::memory::set_cache_limit(128 * 1024 * 1024)?;
    let raw = cp.embedding_rows("embed_tokens.weight", ids, 4096)?;
    let mut h =
        unsafe { Array::from_raw_data(raw.as_ptr().cast(), &[1, n, 4096], Dtype::Bfloat16) };
    drop(raw);
    let inv = tensor::rotary(&cp, 128)?.reshape(&[1, 1, 64])?;
    let pos = Array::from_slice(&(0..n).map(|x| x as f32).collect::<Vec<_>>(), &[1, n, 1]);
    let f = pos.multiply(inv)?;
    let a = ops::concatenate(&[&f, &f], -1)?;
    let co = a
        .cos()?
        .as_dtype(Dtype::Bfloat16)?
        .reshape(&[1, 1, n, 128])?;
    let si = a
        .sin()?
        .as_dtype(Dtype::Bfloat16)?
        .reshape(&[1, 1, n, 128])?;
    let mask = Array::from_slice(
        &(0..n)
            .flat_map(|i| (0..n).map(move |j| if j > i { f32::NEG_INFINITY } else { 0. }))
            .collect::<Vec<_>>(),
        &[1, 1, n, n],
    )
    .as_dtype(Dtype::Bfloat16)?;
    let weights = TextWeights::new(
        &cp,
        &model.join("text_encoder"),
        std::env::var_os("IDEOGRAM_TEXT_EAGER").is_none(),
    )?;
    let mut taps = Vec::with_capacity(13);
    for i in 0..36 {
        let p = format!("layers.{i}");
        let x = norm(&h, &weights.take(&format!("{p}.input_layernorm.weight"))?)?;
        let proj = |name: &str| weights.linear(&format!("{p}.self_attn.{name}_proj"), &x);
        let q = norm(
            &proj("q")?.reshape(&[1, n, 32, 128])?,
            &weights.take(&format!("{p}.self_attn.q_norm.weight"))?,
        )?
        .transpose_axes(&[0, 2, 1, 3])?;
        let k = norm(
            &proj("k")?.reshape(&[1, n, 8, 128])?,
            &weights.take(&format!("{p}.self_attn.k_norm.weight"))?,
        )?
        .transpose_axes(&[0, 2, 1, 3])?;
        let v = proj("v")?
            .reshape(&[1, n, 8, 128])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let q = rope(&q, &co, &si)?.as_dtype(Dtype::Float32)?;
        let k = expand_kv(&rope(&k, &co, &si)?, n)?.as_dtype(Dtype::Float32)?;
        let v = expand_kv(&v, n)?.as_dtype(Dtype::Float32)?;
        let y = fast::scaled_dot_product_attention(&q, &k, &v, 1.0 / 128f32.sqrt(), &mask, None)?
            .as_dtype(Dtype::Bfloat16)?
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[1, n, 4096])?;
        h = h.add(weights.linear(&format!("{p}.self_attn.o_proj"), &y)?)?;
        let x = norm(
            &h,
            &weights.take(&format!("{p}.post_attention_layernorm.weight"))?,
        )?;
        let gate = nn::silu(weights.linear(&format!("{p}.mlp.gate_proj"), &x)?)?;
        let up = weights.linear(&format!("{p}.mlp.up_proj"), &x)?;
        h = h.add(weights.linear(&format!("{p}.mlp.down_proj"), &gate.multiply(up)?)?)?;
        h.eval()?;
        if TAPS.contains(&(i + 1)) {
            taps.push(h.clone());
        }
    }
    let out = ops::stack(&taps, 1)?
        .transpose_axes(&[0, 2, 3, 1])?
        .reshape(&[1, n, 53248])?
        .as_dtype(Dtype::Float32)?;
    out.eval()?;
    Ok(out)
}
pub fn write(model: &Path, ids: &[u32], out: &Path) -> Result<()> {
    use std::io::Write;
    let a = encode(model, ids)?;
    let values = a.try_as_slice::<f32>()?;
    let mut f = io::BufWriter::new(std::fs::File::create(out)?);
    // Apple Silicon is little endian. MLX output is contiguous after eval.
    let bytes =
        unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * 4) };
    f.write_all(bytes)?;
    f.flush()?;
    Ok(())
}
