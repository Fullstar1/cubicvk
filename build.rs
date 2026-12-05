//! Compiles the GLSL 450 shaders in `shaders/` to SPIR-V at build time.
//!
//! Compiler search order: `glslc` (shaderc), `glslangValidator`, `glslang` (current
//! KhronosGroup release archives ship only `glslang`), looking in `$VULKAN_SDK/bin`
//! first and then `PATH`.
//!
//! If no compiler is installed, the committed prebuilt SPIR-V in
//! `shaders/prebuilt/*.spv.hex` is used instead, so `cargo build` works out of the box
//! on any machine or CI runner. After editing a shader, refresh the fallback with:
//!
//!     CUBICVK_UPDATE_PREBUILT_SPIRV=1 cargo build

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const SHADERS: &[&str] = &[
    "voxel.vert",
    "voxel.frag",
    "line.vert",
    "line.frag",
    "hud.vert",
    "hud.frag",
];
const SPIRV_MAGIC: u32 = 0x0723_0203;

enum Compiler {
    Glslc(PathBuf),
    Glslang(PathBuf),
}

fn find_executable(name: &str) -> Option<PathBuf> {
    let exe_name = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };

    if let Some(sdk) = env::var_os("VULKAN_SDK") {
        for bin_dir in ["bin", "Bin"] {
            let candidate = Path::new(&sdk).join(bin_dir).join(&exe_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    env::var_os("PATH").and_then(|paths| {
        env::split_paths(&paths)
            .map(|dir| dir.join(&exe_name))
            .find(|candidate| candidate.is_file())
    })
}

fn locate_compiler() -> Option<Compiler> {
    if let Some(path) = find_executable("glslc") {
        return Some(Compiler::Glslc(path));
    }
    ["glslangValidator", "glslang"]
        .iter()
        .find_map(|name| find_executable(name))
        .map(Compiler::Glslang)
}

/// Targets Vulkan 1.0 / SPIR-V 1.0 so the shaders load on every Vulkan driver.
fn compile(compiler: &Compiler, src: &Path, out: &Path) -> Result<(), String> {
    let mut cmd = match compiler {
        Compiler::Glslc(bin) => {
            let mut cmd = Command::new(bin);
            cmd.args(["--target-env=vulkan1.0", "-O"]);
            cmd
        }
        Compiler::Glslang(bin) => {
            let mut cmd = Command::new(bin);
            cmd.args(["-V", "--target-env", "vulkan1.0"]);
            cmd
        }
    };
    cmd.arg(src).arg("-o").arg(out);

    let output = cmd
        .output()
        .map_err(|err| format!("failed to run shader compiler on {}: {err}", src.display()))?;
    if !output.status.success() {
        return Err(format!(
            "shader compilation failed for {}:\n{}\n{}",
            src.display(),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(())
}

/// FNV-1a 64-bit hash of the shader source with `\r` removed (git autocrlf safe), used to
/// detect a prebuilt SPIR-V fallback that no longer matches its GLSL source.
fn source_hash(source: &str) -> u64 {
    source
        .bytes()
        .filter(|&byte| byte != b'\r')
        .fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        })
}

fn read_prebuilt(path: &Path) -> Result<(u64, Vec<u8>), String> {
    let text = fs::read_to_string(path)
        .map_err(|err| format!("cannot read prebuilt SPIR-V {}: {err}", path.display()))?;
    let mut hash = 0;
    let mut bytes = Vec::new();
    for line in text.lines().map(str::trim) {
        if let Some(value) = line.strip_prefix("# source-fnv1a64:") {
            hash = u64::from_str_radix(value.trim(), 16).unwrap_or(0);
            continue;
        }
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        for word in line.split_whitespace() {
            let word = u32::from_str_radix(word, 16)
                .map_err(|err| format!("bad SPIR-V word {word:?} in {}: {err}", path.display()))?;
            bytes.extend_from_slice(&word.to_le_bytes());
        }
    }
    if bytes.len() < 20 || bytes[..4] != SPIRV_MAGIC.to_le_bytes() {
        return Err(format!("{} does not contain valid SPIR-V", path.display()));
    }
    Ok((hash, bytes))
}

fn write_prebuilt(path: &Path, name: &str, hash: u64, spirv: &[u8]) -> Result<(), String> {
    let mut text = format!(
        "# Prebuilt SPIR-V for shaders/{name} (Vulkan 1.0). Auto-generated, do not edit.\n\
         # Used by build.rs only when no GLSL compiler (glslc / glslangValidator) is installed.\n\
         # Regenerate: CUBICVK_UPDATE_PREBUILT_SPIRV=1 cargo build\n\
         # source-fnv1a64: {hash:016x}\n"
    );
    for (i, word) in spirv.chunks_exact(4).enumerate() {
        let word = u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
        let _ = write!(text, "{word:08x}");
        text.push(if i % 8 == 7 { '\n' } else { ' ' });
    }
    if !text.ends_with('\n') {
        text.push('\n');
    }
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir).map_err(|err| format!("cannot create {}: {err}", dir.display()))?;
    }
    fs::write(path, text).map_err(|err| format!("cannot write {}: {err}", path.display()))
}

fn main() {
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");
    println!("cargo:rerun-if-env-changed=PATH");
    println!("cargo:rerun-if-env-changed=CUBICVK_UPDATE_PREBUILT_SPIRV");

    let manifest_dir =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR not set"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let compiler = locate_compiler();
    let update_prebuilt = env::var_os("CUBICVK_UPDATE_PREBUILT_SPIRV").is_some();

    if compiler.is_none() {
        println!(
            "cargo:warning=No GLSL compiler (glslc / glslangValidator / glslang) found; \
             using prebuilt SPIR-V from shaders/prebuilt/"
        );
    }

    for name in SHADERS {
        let src_path = manifest_dir.join("shaders").join(name);
        let hex_path = manifest_dir
            .join("shaders")
            .join("prebuilt")
            .join(format!("{name}.spv.hex"));
        let out_path = out_dir.join(format!("{name}.spv"));
        println!("cargo:rerun-if-changed={}", src_path.display());
        println!("cargo:rerun-if-changed={}", hex_path.display());

        let source = fs::read_to_string(&src_path)
            .unwrap_or_else(|err| panic!("cannot read {}: {err}", src_path.display()));
        let hash = source_hash(&source);

        if let Some(compiler) = &compiler {
            compile(compiler, &src_path, &out_path).unwrap_or_else(|err| panic!("{err}"));
            if update_prebuilt {
                let spirv = fs::read(&out_path).expect("compiled SPIR-V missing");
                write_prebuilt(&hex_path, name, hash, &spirv).unwrap_or_else(|err| panic!("{err}"));
            } else if matches!(read_prebuilt(&hex_path), Ok((prebuilt_hash, _)) if prebuilt_hash != hash)
            {
                println!(
                    "cargo:warning=shaders/prebuilt/{name}.spv.hex is out of date; refresh it with \
                     CUBICVK_UPDATE_PREBUILT_SPIRV=1 cargo build"
                );
            }
            continue;
        }

        let (prebuilt_hash, bytes) = read_prebuilt(&hex_path).unwrap_or_else(|err| {
            panic!(
                "{err}\nNo GLSL compiler was found either. Install glslc (shaderc) or \
                 glslangValidator (Vulkan SDK / glslang-tools)."
            )
        });
        if prebuilt_hash != hash {
            println!(
                "cargo:warning=shaders/{name} changed since its prebuilt SPIR-V was generated; \
                 install glslc or glslangValidator to compile the new version"
            );
        }
        fs::write(&out_path, bytes)
            .unwrap_or_else(|err| panic!("cannot write {}: {err}", out_path.display()));
    }
}
