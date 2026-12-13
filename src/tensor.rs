//! Shared tensor loading and reference RMS normalization.
use crate::checkpoint::Checkpoint;
use mlx_rs::{Array, Dtype};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub(crate) fn tensor(cp: &Checkpoint, k: &str) -> Result<Array> {
    let (dtype, shape, raw) = cp.tensor(k)?;
    let shape = shape
        .into_iter()
        .map(i32::try_from)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let dtype = match dtype.as_str() {
        "BF16" => Dtype::Bfloat16,
        "U32" => Dtype::Uint32,
        "F32" => Dtype::Float32,
        _ => return Err("unsupported dtype".into()),
    };
    // MLX copies the supplied bytes; shape and byte length validated by Checkpoint.
    Ok(unsafe { Array::from_raw_data(raw.as_ptr().cast(), &shape, dtype) })
}
pub(crate) fn norm(x: &Array, w: &Array) -> Result<Array> {
    let f = x.as_dtype(Dtype::Float32)?;
    let v = f
        .square()?
        .mean_axis(-1, true)?
        .add(Array::from_f32(1e-6))?
        .rsqrt()?;
    Ok(w.as_dtype(Dtype::Float32)?
        .multiply(f.multiply(v)?)?
        .as_dtype(x.dtype())?)
}
/// Prefer saved frequencies; upstream PyTorch rotary buffers are not
/// persistent, so reconstruct from the architecture's head dimension.
pub(crate) fn rotary(cp: &Checkpoint, head_dim: i32) -> Result<Array> {
    if cp.contains("rotary_emb.inv_freq") {
        return tensor(cp, "rotary_emb.inv_freq");
    }
    let exponent = Array::from_slice(
        &(0..head_dim / 2)
            .map(|i| 2.0 * i as f32 / head_dim as f32)
            .collect::<Vec<_>>(),
        &[head_dim / 2],
    );
    Ok(Array::from_f32(1.).divide(Array::from_f32(5_000_000.).power(exponent)?)?)
}

/// Both checkpoint formats preserve the projection's BF16 output.
pub(crate) fn linear(x: &Array, w: &Array, s: &Array, b: &Array) -> mlx_rs::error::Result<Array> {
    use mlx_rs::ops::{quantized_matmul, QuantizedMatmulOptions};
    if w.dtype() == Dtype::Bfloat16 {
        x.matmul(w.transpose()?)
    } else {
        Ok(quantized_matmul(
            x,
            w,
            s,
            Some(b),
            QuantizedMatmulOptions {
                transpose: true,
                group_size: Some(64),
                bits: Some(8),
                ..Default::default()
            },
        )?)
    }
}
pub(crate) fn quant_params(cp: &Checkpoint, key: &str, w: &Array) -> Result<(Array, Array)> {
    match w.dtype() {
        Dtype::Bfloat16 => {
            // Fixed arity for the compiled sampler, unused in the dense branch.
            let dummy = Array::from_f32(0.);
            Ok((dummy.clone(), dummy))
        }
        Dtype::Uint32 => Ok((
            tensor(cp, &format!("{key}.scales"))?,
            tensor(cp, &format!("{key}.biases"))?,
        )),
        _ => Err(format!("unsupported linear weight dtype at {key}").into()),
    }
}
