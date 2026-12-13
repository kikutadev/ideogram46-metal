use std::{io, path::Path};
use tokenizers::Tokenizer;

pub struct Inputs {
    pub ids: Vec<u32>,
    pub positions: Vec<[i32; 3]>,
    pub indicator: Vec<i32>,
    pub grid: [usize; 2],
}
pub fn inputs(model: &Path, prompt: &str, width: usize, height: usize) -> io::Result<Inputs> {
    let invalid = |s: &str| io::Error::new(io::ErrorKind::InvalidInput, s);
    if width == 0 || height == 0 || width % 16 != 0 || height % 16 != 0 {
        return Err(invalid("dimensions must be positive multiples of 16"));
    }
    let grid = [height / 16, width / 16];
    let nimg = grid[0]
        .checked_mul(grid[1])
        .filter(|&n| n <= 65536)
        .ok_or_else(|| invalid("image too large"))?;
    let tok = Tokenizer::from_file(model.join("tokenizer/tokenizer.json"))
        .map_err(|e| io::Error::other(e.to_string()))?;
    let formatted = format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n");
    let encoded = tok
        .encode(formatted, false)
        .map_err(|e| io::Error::other(e.to_string()))?;
    let ids = encoded.get_ids().to_vec();
    if ids.is_empty() || ids.len() > 2048 {
        return Err(invalid("prompt exceeds supported token count"));
    }
    if ids.len() + nimg > 65536 {
        return Err(invalid("combined text and image token count exceeds 65536"));
    }
    let mut positions: Vec<_> = (0..ids.len()).map(|i| [i as i32; 3]).collect();
    positions.extend((0..nimg).map(|i| {
        [
            65536,
            65536 + (i / grid[1]) as i32,
            65536 + (i % grid[1]) as i32,
        ]
    }));
    let mut indicator = vec![3; ids.len()];
    indicator.resize(positions.len(), 2);
    Ok(Inputs {
        ids,
        positions,
        indicator,
        grid,
    })
}
