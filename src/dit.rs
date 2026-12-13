use crate::checkpoint::Checkpoint;
use metal::*;
use objc::{msg_send, sel, sel_impl};
use std::{
    collections::{HashMap, VecDeque},
    io,
    path::Path,
    time::Instant,
};

const D: usize = 4608;
const F: usize = 12288;
const HEADS: usize = 18;
const HD: usize = 256;
const CHUNK: usize = 512;
const GROUP: usize = 6;
const LAYERS: usize = 34;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn err(s: &str) -> io::Error {
    io::Error::other(s)
}
fn size(w: usize, h: usize, d: usize) -> MTLSize {
    MTLSize {
        width: w as u64,
        height: h as u64,
        depth: d as u64,
    }
}
fn alloc(dev: &DeviceRef, bytes: usize) -> Buffer {
    dev.new_buffer(bytes as u64, MTLResourceOptions::StorageModeShared)
}
// Only CPU writes an idle slot; command completion precedes every refill.
fn fill(b: &mut Buffer, f: impl FnOnce(&mut [u8]) -> io::Result<()>) -> io::Result<()> {
    let bytes =
        unsafe { std::slice::from_raw_parts_mut(b.contents().cast::<u8>(), b.length() as usize) };
    f(bytes)
}
struct Weight {
    data: Buffer,
    quant: Option<(Buffer, Buffer)>,
    rows: usize,
    cols: usize,
}
impl Weight {
    fn new(dev: &DeviceRef, rows: usize, cols: usize, packed: bool) -> Self {
        Self {
            data: alloc(dev, rows * cols * if packed { 1 } else { 2 }),
            quant: packed.then(|| (alloc(dev, rows * cols / 32), alloc(dev, rows * cols / 32))),
            rows,
            cols,
        }
    }
    fn read(&mut self, cp: &Checkpoint, key: &str) -> io::Result<()> {
        if let Some((scales, biases)) = &mut self.quant {
            fill(&mut self.data, |b| {
                cp.read(
                    &format!("{key}.weight"),
                    "U32",
                    &[self.rows, self.cols / 4],
                    b,
                )
            })?;
            fill(scales, |b| {
                cp.read(
                    &format!("{key}.scales"),
                    "BF16",
                    &[self.rows, self.cols / 64],
                    b,
                )
            })?;
            fill(biases, |b| {
                cp.read(
                    &format!("{key}.biases"),
                    "BF16",
                    &[self.rows, self.cols / 64],
                    b,
                )
            })
        } else {
            fill(&mut self.data, |b| {
                cp.read(&format!("{key}.weight"), "BF16", &[self.rows, self.cols], b)
            })
        }
    }
}
const PROJ: [(&str, usize, usize); 7] = [
    ("attention.to_q", D, D),
    ("attention.to_k", D, D),
    ("attention.to_v", D, D),
    ("attention.to_out.0", D, D),
    ("feed_forward.w1", F, D),
    ("feed_forward.w3", F, D),
    ("feed_forward.w2", D, F),
];
const NORMS: [(&str, usize); 6] = [
    ("attention_norm1", D),
    ("attention_norm2", D),
    ("ffn_norm1", D),
    ("ffn_norm2", D),
    ("attention.norm_q", HD),
    ("attention.norm_k", HD),
];
struct Slot {
    w: Vec<Weight>,
    norms: Vec<Buffer>,
    modulation: Buffer,
}
impl Slot {
    fn new(dev: &DeviceRef, packed: bool) -> Self {
        Self {
            w: PROJ
                .iter()
                .map(|&(_, r, c)| Weight::new(dev, r, c, packed))
                .collect(),
            norms: NORMS.iter().map(|&(_, n)| alloc(dev, n * 2)).collect(),
            modulation: alloc(dev, 8 * D),
        }
    }
    fn read(&mut self, cp: &Checkpoint, i: usize, mods: &[Vec<u8>]) -> io::Result<()> {
        let p = format!("layers.{i}.");
        // Follow the actual shard and byte offsets, including layers split
        // across shard boundaries. Keep every GPU binding unchanged.
        let mut order = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        if cp.diffusers_layout() && self.w[0].quant.is_none() {
            let mut locations = Vec::with_capacity(order.len());
            for (key, _, _) in PROJ {
                locations.push(cp.location(&format!("{p}{key}.weight"))?);
            }
            for (key, _) in NORMS {
                locations.push(cp.location(&format!("{p}{key}.weight"))?);
            }
            order.sort_unstable_by_key(|&i| locations[i]);
        }
        for i in order {
            if i < PROJ.len() {
                let (key, _, _) = PROJ[i];
                self.w[i].read(cp, &format!("{p}{key}"))?;
            } else {
                let j = i - PROJ.len();
                let (key, n) = NORMS[j];
                fill(&mut self.norms[j], |dst| {
                    cp.read(&format!("{p}{key}.weight"), "BF16", &[n], dst)
                })?;
            }
        }
        self.update_modulation(i, mods)
    }
    fn update_modulation(&mut self, i: usize, mods: &[Vec<u8>]) -> io::Result<()> {
        let m = mods.get(i).ok_or_else(|| err("missing modulation"))?;
        fill(&mut self.modulation, |dst| {
            if dst.len() != m.len() {
                return Err(err("invalid modulation size"));
            }
            dst.copy_from_slice(m);
            Ok(())
        })
    }
}
struct Commands<'a> {
    queue: &'a CommandQueueRef,
    cb: CommandBuffer,
    e: ComputeCommandEncoder,
    pending: VecDeque<CommandBuffer>,
    gpu_ms: f64,
}
impl<'a> Commands<'a> {
    fn new(queue: &'a CommandQueueRef) -> Self {
        let cb = queue.new_command_buffer().to_owned();
        let e = cb.new_compute_command_encoder().to_owned();
        Self {
            queue,
            cb,
            e,
            pending: VecDeque::new(),
            gpu_ms: 0.,
        }
    }
    fn wait(cb: &CommandBufferRef) -> f64 {
        cb.wait_until_completed();
        assert_eq!(
            cb.status(),
            MTLCommandBufferStatus::Completed,
            "Metal command failed"
        );
        unsafe {
            let start: f64 = msg_send![cb, GPUStartTime];
            let end: f64 = msg_send![cb, GPUEndTime];
            (end - start) * 1000.
        }
    }
    fn cut(&mut self) {
        self.e.end_encoding();
        self.cb.commit();
        self.pending.push_back(self.cb.clone());
        if self.pending.len() >= 2 {
            self.gpu_ms += Self::wait(&self.pending.pop_front().unwrap());
        }
        self.cb = self.queue.new_command_buffer().to_owned();
        self.e = self.cb.new_compute_command_encoder().to_owned();
    }
    fn finish(mut self) -> f64 {
        self.e.end_encoding();
        self.cb.commit();
        for cb in self.pending {
            self.gpu_ms += Self::wait(&cb);
        }
        self.gpu_ms + Self::wait(&self.cb)
    }
    fn barrier(&self) {
        unsafe {
            let _: () = msg_send![&*self.e, memoryBarrierWithScope: 1u64];
        }
    }
}
pub struct Engine {
    dev: Device,
    queue: CommandQueue,
    pipes: HashMap<&'static str, ComputePipelineState>,
    cp: Checkpoint,
    valid: usize,
    n: usize,
    rows: usize,
    initial: Buffer,
    co: Buffer,
    si: Buffer,
    table: Buffer,
    norm: Buffer,
    tmp: Buffer,
    q: Buffer,
    k: Buffer,
    vt: Buffer,
    res: Buffer,
    out: [Buffer; 2],
    gate: Buffer,
    up: Buffer,
    slots: Option<[Slot; 2]>,
    dense_tile: String,
}
impl Engine {
    fn build(valid: usize, model: &Path) -> Result<Self> {
        if valid == 0 || valid > 65536 {
            return Err(err("invalid token count").into());
        }
        let n = valid.div_ceil(64) * 64;
        let rows = n.min(512);
        let dev = Device::system_default().ok_or_else(|| err("Metal unavailable"))?;
        let queue = dev.new_command_queue();
        let opts = CompileOptions::new();
        opts.set_language_version(MTLLanguageVersion::V3_1);
        opts.set_fast_math_enabled(false);
        let source = concat!(
            include_str!("../kernels/gemm.metal"),
            "\n",
            include_str!("../kernels/block.metal"),
            "\n",
            include_str!("../kernels/noise.metal")
        );
        let lib = dev
            .new_library_with_source(source, &opts)
            .map_err(|e| err(&e))?;
        let mut pipes = HashMap::new();
        for name in [
            "packed64",
            "packed128x64_4sg",
            "gemm64",
            "gemm128",
            "dense64_8sg",
            "dense128_8sg",
            "pv_tail16",
            "norm_scale",
            "norm_residual",
            "norm_rope",
            "transpose_v",
            "merge_heads",
            "swiglu_lut",
            "masked_softmax_reference",
            "noise_erfinv",
        ] {
            let fun = lib.get_function(name, None).map_err(|e| err(&e))?;
            pipes.insert(
                name,
                dev.new_compute_pipeline_state_with_function(&fun)
                    .map_err(|e| err(&e))?,
            );
        }
        let cp = Checkpoint::open(model)?;
        let b = |count| alloc(&dev, count * 2);
        let initial = b(n * D);
        let co = b(n * HD);
        let si = b(n * HD);
        let table = b(65536);
        let packed = match cp.dtype("layers.0.attention.to_q.weight")? {
            "U32" => true,
            "BF16" => false,
            _ => return Err(err("unsupported projection dtype").into()),
        };
        let slots = Some([Slot::new(&dev, packed), Slot::new(&dev, packed)]);
        Ok(Self {
            queue,
            pipes,
            cp,
            valid,
            n,
            rows,
            initial,
            co,
            si,
            table,
            norm: b(n * D),
            tmp: b(n * D),
            q: b(n * D),
            k: b(n * D),
            vt: b(n * D),
            res: b(n * D),
            out: [b(n * D), b(n * D)],
            gate: b((rows * F).max(GROUP * CHUNK * n)),
            up: b(rows * F),
            slots,
            dense_tile: std::env::var("IDEOGRAM_DENSE_TILE").unwrap_or_else(|_| "8sg128".into()),
            dev,
        })
    }
    fn dispatch(
        &self,
        c: &Commands,
        name: &str,
        buffers: &[(&Buffer, usize)],
        ints: &[u32],
        grid: MTLSize,
        threads: usize,
        groups: bool,
    ) {
        c.e.set_compute_pipeline_state(&self.pipes[name]);
        for (i, (b, o)) in buffers.iter().enumerate() {
            c.e.set_buffer(i as u64, Some(b), *o as u64);
        }
        for (i, v) in ints.iter().enumerate() {
            c.e.set_bytes((buffers.len() + i) as u64, 4, (v as *const u32).cast());
        }
        if groups {
            c.e.dispatch_thread_groups(grid, size(threads, 1, 1));
        } else {
            c.e.dispatch_threads(grid, size(threads, 1, 1));
        }
        c.barrier();
    }
    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &self,
        c: &mut Commands,
        a: &Buffer,
        ao: usize,
        b: &Buffer,
        bo: usize,
        out: &Buffer,
        oo: usize,
        m: usize,
        cols: usize,
        depth: usize,
        g: usize,
        ast: usize,
        bst: usize,
        cst: usize,
        w: Option<&Weight>,
        pv: bool,
    ) {
        let tile = if g == 1 { m.min(1024) } else { m };
        for start in (0..m).step_by(tile) {
            let count = tile.min(m - start);
            let kernel = if pv {
                "pv_tail16"
            } else if g > 1 {
                "gemm64"
            } else if w.is_none() {
                if self.dense_tile == "control" {
                    if count % 128 == 0 {
                        "gemm128"
                    } else {
                        "gemm64"
                    }
                } else if count % 128 == 0 {
                    "dense128_8sg"
                } else {
                    "dense64_8sg"
                }
            } else if count % 128 == 0 {
                "packed128x64_4sg"
            } else {
                "packed64"
            };
            let row_tile = match kernel {
                "packed128x64_4sg" | "gemm128" | "dense128_8sg" => 128,
                _ => 64,
            };
            let col_tile = 64;
            let threads = if kernel.ends_with("_8sg") { 256 } else { 128 };
            c.e.set_compute_pipeline_state(&self.pipes[kernel]);
            for (i, (buf, offset)) in [
                (a, ao + start * depth * 2),
                (b, bo),
                (out, oo + start * cols * 2),
            ]
            .into_iter()
            .enumerate()
            {
                c.e.set_buffer(i as u64, Some(buf), offset as u64);
            }
            let shape = [
                count as u32,
                cols as u32,
                depth as u32,
                ast as u32,
                bst as u32,
                cst as u32,
            ];
            c.e.set_bytes(3, 24, shape.as_ptr().cast());
            if let Some((scales, biases)) = w.and_then(|w| w.quant.as_ref()) {
                c.e.set_buffer(4, Some(scales), 0);
                c.e.set_buffer(5, Some(biases), 0);
            }
            if pv {
                let v = self.valid as u32;
                c.e.set_bytes(4, 4, (&v as *const u32).cast());
            }
            c.e.dispatch_thread_groups(
                size(cols / col_tile, count / row_tile, g),
                size(threads, 1, 1),
            );
            c.barrier();
            if start + count < m {
                c.cut();
            }
        }
    }
    fn project(
        &self,
        c: &mut Commands,
        a: &Buffer,
        ao: usize,
        w: &Weight,
        out: &Buffer,
        oo: usize,
        m: usize,
    ) {
        self.gemm(
            c,
            a,
            ao,
            &w.data,
            0,
            out,
            oo,
            m,
            w.rows,
            w.cols,
            1,
            0,
            0,
            0,
            w.quant.as_ref().map(|_| w),
            false,
        );
    }
    fn layer(&self, i: usize, s: &Slot) -> f64 {
        let mut c = Commands::new(&self.queue);
        let n = self.n;
        let h = if i == 0 {
            &self.initial
        } else {
            &self.out[(i - 1) % 2]
        };
        let dst = &self.out[i % 2];
        let w = &s.w;
        let ns = &s.norms;
        let md = &s.modulation;
        let rows = size(n, 1, 1);
        let elems = size(n * D, 1, 1);
        let norm = &self.norm;
        let tmp = &self.tmp;
        let q = &self.q;
        let k = &self.k;
        let vt = &self.vt;
        self.dispatch(
            &c,
            "norm_scale",
            &[(h, 0), (&ns[0], 0), (md, 0), (norm, 0)],
            &[D as u32, 2],
            rows,
            1024,
            true,
        );
        self.project(&mut c, norm, 0, &w[0], tmp, 0, n);
        self.dispatch(
            &c,
            "norm_rope",
            &[(tmp, 0), (&ns[4], 0), (&self.co, 0), (&self.si, 0), (q, 0)],
            &[n as u32, 1, 2],
            size(n * HEADS, 1, 1),
            32,
            true,
        );
        c.cut();
        self.project(&mut c, norm, 0, &w[1], tmp, 0, n);
        self.dispatch(
            &c,
            "norm_rope",
            &[(tmp, 0), (&ns[5], 0), (&self.co, 0), (&self.si, 0), (k, 0)],
            &[n as u32, 0, 2],
            size(n * HEADS, 1, 1),
            32,
            true,
        );
        c.cut();
        self.project(&mut c, norm, 0, &w[2], tmp, 0, n);
        self.dispatch(
            &c,
            "transpose_v",
            &[(tmp, 0), (vt, 0)],
            &[n as u32],
            elems,
            256,
            false,
        );
        c.cut();
        for hh in (0..HEADS).step_by(GROUP) {
            let g = GROUP.min(HEADS - hh);
            let off = hh * n * HD * 2;
            for start in (0..n).step_by(CHUNK) {
                let m = CHUNK.min(n - start);
                let o = off + start * HD * 2;
                self.gemm(
                    &mut c,
                    q,
                    o,
                    k,
                    off,
                    &self.gate,
                    0,
                    m,
                    n,
                    HD,
                    g,
                    n * HD,
                    n * HD,
                    m * n,
                    None,
                    false,
                );
                self.dispatch(
                    &c,
                    "masked_softmax_reference",
                    &[(&self.gate, 0)],
                    &[n as u32, self.valid as u32],
                    size(m * g, 1, 1),
                    1024.min(self.valid.div_ceil(128) * 32),
                    true,
                );
                self.gemm(
                    &mut c,
                    &self.gate,
                    0,
                    vt,
                    off,
                    q,
                    o,
                    m,
                    HD,
                    n,
                    g,
                    m * n,
                    n * HD,
                    n * HD,
                    None,
                    true,
                );
                if start + m < n {
                    c.cut();
                }
            }
            c.cut();
        }
        self.dispatch(
            &c,
            "merge_heads",
            &[(q, 0), (norm, 0)],
            &[n as u32],
            elems,
            256,
            false,
        );
        self.project(&mut c, norm, 0, &w[3], tmp, 0, n);
        self.dispatch(
            &c,
            "norm_residual",
            &[(tmp, 0), (&ns[1], 0), (md, D * 2), (h, 0), (&self.res, 0)],
            &[D as u32, 2],
            rows,
            1024,
            true,
        );
        self.dispatch(
            &c,
            "norm_scale",
            &[(&self.res, 0), (&ns[2], 0), (md, 4 * D), (norm, 0)],
            &[D as u32, 2],
            rows,
            1024,
            true,
        );
        c.cut();
        for start in (0..n).step_by(self.rows) {
            let m = self.rows.min(n - start);
            let off = start * D * 2;
            self.project(&mut c, norm, off, &w[4], &self.gate, 0, m);
            c.cut();
            self.project(&mut c, norm, off, &w[5], &self.up, 0, m);
            self.dispatch(
                &c,
                "swiglu_lut",
                &[
                    (&self.gate, 0),
                    (&self.up, 0),
                    (&self.gate, 0),
                    (&self.table, 0),
                ],
                &[],
                size(m * F, 1, 1),
                256,
                false,
            );
            c.cut();
            self.project(&mut c, &self.gate, 0, &w[6], tmp, off, m);
            self.dispatch(
                &c,
                "norm_residual",
                &[
                    (tmp, off),
                    (&ns[3], 0),
                    (md, 6 * D),
                    (&self.res, off),
                    (dst, off),
                ],
                &[D as u32, 2],
                size(m, 1, 1),
                1024,
                true,
            );
            if start + m < n {
                c.cut();
            }
        }
        c.finish()
    }
    fn compute(&mut self, mods: &[Vec<u8>]) -> Result<(f64, f64)> {
        let [mut a, mut b] = self.slots.take().ok_or_else(|| err("missing slots"))?;
        let t_read = Instant::now();
        a.read(&self.cp, 0, mods)?;
        let mut reads = t_read.elapsed().as_secs_f64() * 1000.;
        let mut gpu = 0.;
        for i in 0..mods.len() {
            let (ms, read) = std::thread::scope(|scope| {
                let next = if i + 1 < mods.len() {
                    Some(scope.spawn(|| {
                        let t = Instant::now();
                        b.read(&self.cp, i + 1, mods)?;
                        Ok::<_, io::Error>(t.elapsed().as_secs_f64() * 1000.)
                    }))
                } else {
                    None
                };
                let ms = objc::rc::autoreleasepool(|| self.layer(i, &a));
                let read = match next {
                    Some(j) => j.join().map_err(|_| err("prefetch thread panicked"))??,
                    None => 0.,
                };
                Ok::<_, io::Error>((ms, read))
            })?;
            gpu += ms;
            reads += read;
            std::mem::swap(&mut a, &mut b);
        }
        self.slots = Some([a, b]);
        Ok((gpu, reads))
    }
    pub fn in_memory(
        model: &Path,
        valid: usize,
        co: &[u8],
        si: &[u8],
        table: &[u8],
    ) -> Result<Self> {
        let mut e = Self::build(valid, model)?;
        Self::copy_padded(&mut e.co, co)?;
        Self::copy_padded(&mut e.si, si)?;
        Self::copy_padded(&mut e.table, table)?;
        Ok(e)
    }
    fn copy_padded(buffer: &mut Buffer, src: &[u8]) -> io::Result<()> {
        fill(buffer, |dst| {
            if src.len() > dst.len() {
                return Err(err("input exceeds buffer"));
            }
            dst[..src.len()].copy_from_slice(src);
            dst[src.len()..].fill(0);
            Ok(())
        })
    }
    pub fn normal_noise(&self, seed: u64, tokens: i32) -> Result<mlx_rs::Array> {
        use mlx_rs::{random, Array, Dtype};
        let shape = [1, tokens, 128];
        random::seed(seed)?;
        let u = random::uniform::<_, f32>(f32::from_bits(0xbf7fffff), 1.0f32, &shape[..], None)?;
        u.eval()?;
        let values = u.try_as_slice::<f32>()?;
        let bytes = (values.len() * 4) as u64;
        let a = self.dev.new_buffer_with_data(
            values.as_ptr().cast(),
            bytes,
            MTLResourceOptions::StorageModeShared,
        );
        let b = alloc(&self.dev, bytes as usize);
        let cb = self.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.pipes["noise_erfinv"]);
        enc.set_buffer(0, Some(&a), 0);
        enc.set_buffer(1, Some(&b), 0);
        enc.dispatch_threads(size(values.len(), 1, 1), size(256, 1, 1));
        enc.end_encoding();
        cb.commit();
        Commands::wait(cb);
        // Keep the FP32 multiply separate, matching MLX normal().
        let e = unsafe { Array::from_raw_data(b.contents().cast(), &shape, Dtype::Float32) };
        Ok(e.multiply(Array::from_f32(std::f32::consts::SQRT_2))?)
    }
    pub fn step(&mut self, h: &[u8], mods: &[Vec<u8>]) -> Result<(&[u8], f64, f64)> {
        if h.len() != self.valid * D * 2 || mods.is_empty() || mods.len() > LAYERS {
            return Err(err("invalid step inputs").into());
        }
        Self::copy_padded(&mut self.initial, h)?;
        let (gpu_ms, read_ms) = self.compute(mods)?;
        let out = &self.out[(mods.len() - 1) % 2];
        // The GPU has completed; borrow the shared buffer until the next
        // mutable engine call. MLX copies this slice into its own array.
        Ok((
            unsafe { std::slice::from_raw_parts(out.contents().cast::<u8>(), self.valid * D * 2) },
            gpu_ms,
            read_ms,
        ))
    }
}
