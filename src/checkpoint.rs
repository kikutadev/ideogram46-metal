use serde_json::Value;
use std::{
    collections::HashMap,
    fs::File,
    io::{self, Read},
    os::unix::fs::FileExt,
    path::Path,
};

fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

struct Shard {
    file: File,
    base: u64,
    size: u64,
    header: Value,
}
pub struct Checkpoint {
    index: HashMap<String, String>,
    shards: HashMap<String, Shard>,
    diffusers_layout: bool,
}
impl Checkpoint {
    pub fn open(root: &Path) -> io::Result<Self> {
        Self::open_dir(&root.join("transformer"))
    }
    pub fn open_dir(root: &Path) -> io::Result<Self> {
        let indexed = [
            "model.safetensors.index.json",
            "diffusion_pytorch_model.safetensors.index.json",
        ]
        .into_iter()
        .find(|n| root.join(n).is_file());
        let (mut index, names, diffusers_layout): (HashMap<String, String>, Vec<String>, bool) =
            if let Some(file) = indexed {
                let json: Value = serde_json::from_reader(File::open(root.join(file))?)?;
                let index: HashMap<String, String> =
                    serde_json::from_value(json["weight_map"].clone())?;
                let names = index.values().cloned().collect();
                (index, names, file.starts_with("diffusion_"))
            } else {
                let name = ["model.safetensors", "diffusion_pytorch_model.safetensors"]
                    .into_iter()
                    .find(|n| root.join(n).is_file())
                    .ok_or_else(|| invalid("missing safetensors checkpoint"))?;
                (
                    HashMap::new(),
                    vec![name.to_owned()],
                    name.starts_with("diffusion_"),
                )
            };
        let mut shards = HashMap::new();
        for name in &names {
            if shards.contains_key(name) {
                continue;
            }
            if Path::new(name).file_name().and_then(|s| s.to_str()) != Some(name) {
                return Err(invalid("unsafe shard path"));
            }
            let mut file = File::open(root.join(name))?;
            let size = file.metadata()?.len();
            let mut raw = [0; 8];
            file.read_exact(&mut raw)?;
            let len = u64::from_le_bytes(raw);
            if len == 0 || len > 100_000_000 || len > size.saturating_sub(8) {
                return Err(invalid("invalid header length"));
            }
            let mut header = vec![0; len as usize];
            file.read_exact(&mut header)?;
            shards.insert(
                name.clone(),
                Shard {
                    file,
                    base: len + 8,
                    size,
                    header: serde_json::from_slice(&header)?,
                },
            );
        }
        if indexed.is_none() {
            for (name, shard) in &shards {
                for key in shard
                    .header
                    .as_object()
                    .ok_or_else(|| invalid("invalid header"))?
                    .keys()
                {
                    if key != "__metadata__" {
                        index.insert(key.clone(), name.clone());
                    }
                }
            }
        }
        Ok(Self {
            index,
            shards,
            diffusers_layout,
        })
    }
    pub(crate) fn shard_names(&self) -> impl Iterator<Item = &str> {
        self.shards.keys().map(String::as_str)
    }
    pub fn diffusers_layout(&self) -> bool {
        self.diffusers_layout
    }
    fn resolve(&self, name: &str) -> io::Result<(&Shard, &Value)> {
        // Original Qwen3-VL stores the text tower under language_model.
        let prefix = format!("language_model.{name}");
        let (key, shard_name) = if let Some(s) = self.index.get(name) {
            (name, s)
        } else if let Some(s) = self.index.get(&prefix) {
            (prefix.as_str(), s)
        } else {
            return Err(invalid(format!("missing {name}")));
        };
        let shard = self
            .shards
            .get(shard_name)
            .ok_or_else(|| invalid("missing shard"))?;
        let info = shard
            .header
            .get(key)
            .ok_or_else(|| invalid("missing tensor header"))?;
        Ok((shard, info))
    }
    /// Storage order for an exact DiT tensor key. Offset is within the shard.
    pub(crate) fn location(&self, name: &str) -> io::Result<(&str, u64)> {
        let shard = self
            .index
            .get(name)
            .ok_or_else(|| invalid(format!("missing {name}")))?;
        let (_, info) = self.resolve(name)?;
        let offset = info["data_offsets"][0]
            .as_u64()
            .ok_or_else(|| invalid("invalid tensor offset"))?;
        Ok((shard.as_str(), offset))
    }
    pub fn contains(&self, name: &str) -> bool {
        self.resolve(name).is_ok()
    }
    pub fn dtype(&self, name: &str) -> io::Result<&str> {
        self.resolve(name)?.1["dtype"]
            .as_str()
            .ok_or_else(|| invalid("missing dtype"))
    }
    pub fn embedding_rows(&self, name: &str, ids: &[u32], width: usize) -> io::Result<Vec<u8>> {
        let (shard, info) = self.resolve(name)?;
        let shape: Vec<usize> = serde_json::from_value(info["shape"].clone())?;
        let off: [u64; 2] = serde_json::from_value(info["data_offsets"].clone())?;
        if shape.len() != 2
            || shape[1] != width
            || info["dtype"] != "BF16"
            || off[1].checked_sub(off[0])
                != shape[0]
                    .checked_mul(width)
                    .and_then(|n| n.checked_mul(2))
                    .map(|n| n as u64)
            || off[1] > shard.size - shard.base
            || ids.iter().any(|&i| i as usize >= shape[0])
        {
            return Err(invalid("invalid embedding"));
        }
        let mut raw = vec![0; ids.len() * width * 2];
        for (&id, row) in ids.iter().zip(raw.chunks_exact_mut(width * 2)) {
            shard
                .file
                .read_exact_at(row, shard.base + off[0] + id as u64 * width as u64 * 2)?;
        }
        Ok(raw)
    }
    pub fn tensor(&self, name: &str) -> io::Result<(String, Vec<usize>, Vec<u8>)> {
        let (shard, info) = self.resolve(name)?;
        let dtype = info["dtype"]
            .as_str()
            .ok_or_else(|| invalid("missing dtype"))?
            .to_owned();
        let shape: Vec<usize> = serde_json::from_value(info["shape"].clone())?;
        let item = match dtype.as_str() {
            "BF16" => 2,
            "U32" | "F32" => 4,
            _ => return Err(invalid("unsupported dtype")),
        };
        let count = shape
            .iter()
            .try_fold(item, |n: usize, &x| n.checked_mul(x))
            .ok_or_else(|| invalid("size overflow"))?;
        if count as u64 > shard.size - shard.base {
            return Err(invalid("tensor too large"));
        }
        let mut raw = vec![0; count];
        self.read(name, &dtype, &shape, &mut raw)?;
        Ok((dtype, shape, raw))
    }
    pub fn read(&self, name: &str, dtype: &str, shape: &[usize], dst: &mut [u8]) -> io::Result<()> {
        let (shard, info) = self.resolve(name)?;
        let actual: Vec<usize> = serde_json::from_value(info["shape"].clone())?;
        let offsets: [u64; 2] = serde_json::from_value(info["data_offsets"].clone())?;
        let item = match dtype {
            "U32" | "F32" => 4,
            "BF16" => 2,
            _ => return Err(invalid("unsupported dtype")),
        };
        let bytes = shape
            .iter()
            .try_fold(item, |n: usize, &x| n.checked_mul(x))
            .ok_or_else(|| invalid("size overflow"))?;
        if info["dtype"].as_str() != Some(dtype)
            || actual != shape
            || bytes != dst.len()
            || offsets[1].checked_sub(offsets[0]) != Some(bytes as u64)
            || offsets[1] > shard.size - shard.base
        {
            return Err(invalid(format!("invalid tensor {name}")));
        }
        shard.file.read_exact_at(dst, shard.base + offsets[0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reads_unindexed_original_text_tower() -> io::Result<()> {
        use std::io::Write;
        let dir =
            std::env::temp_dir().join(format!("ideogram46-checkpoint-{}", std::process::id()));
        struct Cleanup(std::path::PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        std::fs::create_dir(&dir)?;
        let _cleanup = Cleanup(dir.clone());
        let header = br#"{"language_model.embed_tokens.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}"#;
        let mut f = File::create(dir.join("model.safetensors"))?;
        f.write_all(&(header.len() as u64).to_le_bytes())?;
        f.write_all(header)?;
        f.write_all(&[0, 0, 128, 63, 0, 64, 64, 64])?;
        drop(f);
        let cp = Checkpoint::open_dir(&dir)?;
        assert_eq!(cp.dtype("embed_tokens.weight")?, "BF16");
        assert_eq!(
            cp.embedding_rows("embed_tokens.weight", &[1], 2)?,
            [0, 64, 64, 64]
        );
        assert!(cp.embedding_rows("embed_tokens.weight", &[2], 2).is_err());
        assert!(!cp.contains("rotary_emb.inv_freq"));
        assert!(!cp.diffusers_layout());
        let mut raw = [0; 8];
        cp.read("embed_tokens.weight", "BF16", &[2, 2], &mut raw)?;
        assert_eq!(raw, [0, 0, 128, 63, 0, 64, 64, 64]);
        Ok(())
    }
    #[test]
    fn reads_diffusers_index() -> io::Result<()> {
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!("ideogram46-sharded-{}", std::process::id()));
        struct Cleanup(std::path::PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        std::fs::create_dir(&dir)?;
        let _cleanup = Cleanup(dir.clone());
        let header = br#"{"weight":{"dtype":"BF16","shape":[1,2],"data_offsets":[0,4]}}"#;
        let mut f = File::create(dir.join("diffusion_pytorch_model-00001-of-00001.safetensors"))?;
        f.write_all(&(header.len() as u64).to_le_bytes())?;
        f.write_all(header)?;
        f.write_all(&[0, 64, 128, 64])?;
        drop(f);
        std::fs::write(
            dir.join("diffusion_pytorch_model.safetensors.index.json"),
            br#"{"weight_map":{"weight":"diffusion_pytorch_model-00001-of-00001.safetensors"}}"#,
        )?;
        let cp = Checkpoint::open_dir(&dir)?;
        assert!(cp.diffusers_layout());
        assert_eq!(
            cp.tensor("weight")?,
            ("BF16".to_owned(), vec![1, 2], vec![0, 64, 128, 64])
        );
        Ok(())
    }
    #[test]
    fn reads_decoded_bf16_fixture() -> io::Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/dense-fixture");
        if !root.exists() {
            return Ok(());
        }
        let cp = Checkpoint::open(&root)?;
        let key = "layers.0.attention.to_q.weight";
        assert_eq!(cp.dtype(key)?, "BF16");
        let (dtype, shape, raw) = cp.tensor(key)?;
        assert_eq!(dtype, "BF16");
        assert_eq!(shape, [4608, 4608]);
        assert_eq!(raw.len(), 4608 * 4608 * 2);
        assert!(raw.iter().any(|&v| v != 0));
        Ok(())
    }
    #[test]
    fn reads_real_packed_checkpoint() -> io::Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/8bit");
        if !root.exists() {
            return Ok(());
        }
        let cp = Checkpoint::open(&root)?;
        let key = "layers.0.attention.to_q.weight";
        let mut buf = vec![0; 4608 * 4608];
        cp.read(key, "U32", &[4608, 1152], &mut buf)?;
        assert!(buf.iter().any(|&x| x != 0));
        assert!(cp.read(key, "BF16", &[4608, 1152], &mut buf).is_err());
        assert!(cp.read(key, "U32", &[1], &mut buf).is_err());
        assert!(cp.read("missing", "U32", &[1], &mut buf).is_err());
        let mut second = vec![0; buf.len()];
        cp.read(key, "U32", &[4608, 1152], &mut second)?;
        assert_eq!(buf, second);
        Ok(())
    }
}
