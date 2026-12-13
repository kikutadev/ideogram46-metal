//! Compare the three FP32 operations of the seeded normal distribution.
use mlx_rs::{ops, random, Array};
use std::path::Path;
fn write(a: &Array, path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    a.eval()?;
    let values = a.try_as_slice::<f32>()?;
    let bytes: Vec<u8> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(path, bytes)?;
    Ok(())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args_os()
        .nth(1)
        .ok_or("output directory required")?;
    let dir = Path::new(&dir);
    let source = std::env::args_os()
        .nth(2)
        .map(std::fs::read_to_string)
        .transpose()?;
    let dev = metal::Device::system_default().ok_or("Metal unavailable")?;
    let queue = dev.new_command_queue();
    for n in [1024, 4096] {
        let shape = [1, n, 128];
        random::seed(42)?;
        let u = random::uniform::<_, f32>(f32::from_bits(0xbf7fffff), 1.0f32, &shape[..], None)?;
        let e = ops::erfinv(&u)?;
        if let Some(source) = &source {
            u.eval()?;
            let values = u.try_as_slice::<f32>()?;
            let bytes = (values.len() * 4) as u64;
            let a = dev.new_buffer_with_data(
                values.as_ptr().cast(),
                bytes,
                metal::MTLResourceOptions::StorageModeShared,
            );
            let b = dev.new_buffer(bytes, metal::MTLResourceOptions::StorageModeShared);
            for (name, log, fast) in [
                ("safe", "metal::log", false),
                ("precise", "metal::precise::log", false),
                ("fastlog", "metal::fast::log", false),
                ("fastmath", "metal::log", true),
            ] {
                let code = source.replace("metal::log(t)", &format!("{log}(t)"));
                let opts = metal::CompileOptions::new();
                opts.set_language_version(metal::MTLLanguageVersion::V3_1);
                opts.set_fast_math_enabled(fast);
                let lib = dev.new_library_with_source(&code, &opts)?;
                let f = lib.get_function("probe", None)?;
                let ps = dev.new_compute_pipeline_state_with_function(&f)?;
                let cb = queue.new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&ps);
                enc.set_buffer(0, Some(&a), 0);
                enc.set_buffer(1, Some(&b), 0);
                enc.dispatch_threads(
                    metal::MTLSize::new(values.len() as u64, 1, 1),
                    metal::MTLSize::new(256, 1, 1),
                );
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                assert_eq!(cb.status(), metal::MTLCommandBufferStatus::Completed);
                let raw = unsafe {
                    std::slice::from_raw_parts(b.contents().cast::<u8>(), bytes as usize)
                };
                std::fs::write(dir.join(format!("{n}-{name}.bin")), raw)?;
            }
        }
        let z = e.multiply(Array::from_f32(std::f32::consts::SQRT_2))?;
        random::seed(42)?;
        let normal = random::normal::<f32>(&shape[..], None, None, None)?;
        for (name, a) in [
            ("uniform", u),
            ("erfinv", e),
            ("product", z),
            ("normal", normal),
        ] {
            write(&a, &dir.join(format!("{n}-{name}.bin")))?;
        }
    }
    Ok(())
}
