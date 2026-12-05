use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

const SHADERS: &[&str] = &[
    "shaders/voxel.vert",
    "shaders/voxel.frag",
    "shaders/line.vert",
    "shaders/line.frag",
];

enum Compiler {
    Glslc(PathBuf),
    GlslangValidator(PathBuf),
}

fn find_executable(name: &str) -> Option<PathBuf> {
    let exe_name = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };

    // 1. Prefer VULKAN_SDK/bin when present
    if let Ok(sdk) = env::var("VULKAN_SDK") {
        let candidate = Path::new(&sdk).join("bin").join(&exe_name);
        if candidate.is_file() {
            return Some(candidate);
        }
        let candidate_upper = Path::new(&sdk).join("Bin").join(&exe_name);
        if candidate_upper.is_file() {
            return Some(candidate_upper);
        }
    }

    // 2. Search PATH
    if let Ok(path_var) = env::var("PATH") {
        for dir in env::split_paths(&path_var) {
            let candidate = dir.join(&exe_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    None
}

fn locate_compiler() -> Compiler {
    if let Some(p) = find_executable("glslc") {
        return Compiler::Glslc(p);
    }
    if let Some(p) = find_executable("glslangValidator") {
        return Compiler::GlslangValidator(p);
    }
    panic!(
        "No GLSL-to-SPIR-V compiler found! Install either `glslc` (shaderc) or \
         `glslangValidator` (glslang-tools / Vulkan SDK), or push to GitHub to build via \
         .github/workflows/build.yml."
    );
}

fn main() {
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");
    println!("cargo:rerun-if-env-changed=PATH");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let compiler = locate_compiler();

    for shader in SHADERS {
        println!("cargo:rerun-if-changed={shader}");
        let file_name = Path::new(shader)
            .file_name()
            .expect("invalid shader path")
            .to_string_lossy();
        let out_path = out_dir.join(format!("{file_name}.spv"));

        let output = match &compiler {
            Compiler::Glslc(bin) => Command::new(bin)
                .args(["--target-env=vulkan1.2", "-O", shader, "-o"])
                .arg(&out_path)
                .output(),
            Compiler::GlslangValidator(bin) => Command::new(bin)
                .args(["-V", "--target-env", "vulkan1.2", shader, "-o"])
                .arg(&out_path)
                .output(),
        }
        .unwrap_or_else(|err| panic!("failed to invoke shader compiler on {shader}: {err}"));

        if !output.status.success() {
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            panic!("Shader compilation failed for {shader}:\n{stdout}\n{stderr}");
        }
    }
}
