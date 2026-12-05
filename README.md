# CUBICVK — Rust + Vulkan Cubic-Chunk Voxel Engine

A clean, modular Minecraft-inspired voxel game built from scratch in **Rust** using raw **Vulkan (`ash` 0.38)**, **`winit` 0.30**, and **true `16×16×16` cubic chunks** instead of pillar chunks.

## Why Cubic Chunks (`16×16×16`) Instead of Pillar Chunks (`16×384×16`)?

| Metric | Pillar Chunk (Classic) | CubicVK (`16×16×16`) |
| --- | --- | --- |
| Voxels per chunk | `98,304` (16×384×16) | `4,096` (16×16×16) — **24× smaller** |
| Single block edit remesh | Up to entire column | **1 cube** (plus face neighbor if on `0` or `15`) |
| Vertical build/dig limit | Hardcoded (`-64..320`) | Virtually unbounded (`i32` `cy` coords) |
| Empty sky / deep solid memory | Allocated inside column | **0 vertices, 0 GPU buffers** |
| Vertical frustum culling | Limited | Full 3D 6-plane AABB culling |

## Features
- **Flat layered terrain**: Grass (`y = 0`), Dirt (`y = -1..-3`), and infinite downward Stone (`y <= -4`), plus a starter cutaway pit and watchtower crossing the `y = 15 → 16` (`cy = 0 → 1`) vertical chunk seam.
- **9 basic blocks** with procedurally generated 16×16 pixel textures uploaded to a Vulkan `VK_IMAGE_VIEW_TYPE_2D_ARRAY` (zero atlas bleeding, zero external asset files!). **Glass is connectable**: each pane's edge frame is generated per-face from the actual in-plane voxel neighbors (16 edge-frame variants, layers 19–34), so a large glass wall reads as one continuous pane with a frame only on its outer perimeter instead of colliding frames on every pane.
- **Face-culled + baked 4-corner Ambient Occlusion mesher** with cross-chunk border sampling across all 26 neighbors and AO-aware diagonal flipping.
- **Amanatides–Woo fast 3D DDA raycaster** for accurate block breaking & building.
### High-refresh smoothness
- Camera position is interpolated between the last completed 60 Hz physics tick and the current one, fixing judder on 120/144/165 Hz displays.
- Remeshing is never done in bulk: at most 1 chunk synchronously per edit and 2 per frame in the main loop, with pure-sky cubes skipped entirely.

- **Vulkan renderer (`ash` 0.38)**: dynamic library loading (no C++ SDK link step required), swapchain recreation on resize, `D32_SFLOAT` depth buffering, staging buffer transfers, per-cubic-chunk vertex/index buffers, embedded SPIR-V shaders, and a dedicated wireframe pipeline for targeted block outlines and the toggleable `[G]` 16³ cubic chunk grid.

## Controls
- `W A S D` — Move
- `Mouse` — Look (click window to lock cursor, `Esc` to release)
- `Space` — Jump (double-tap `Space` or press `F` to toggle Fly Mode)
- `Shift` — Sprint (when walking) / Descend (when flying)
- `Left Click` — Break targeted block
- `Right Click` or `E` — Place selected block
- `Middle Click` or `Q` — Pick targeted block
- `1`–`9` or `Scroll` — Select hotbar block
- `G` — Toggle `16×16×16` cubic chunk boundary wireframe visualizer (remeshed cubes flash orange!)
- `R` — Reset world to pure flat terrain

## Building Exclusively in GitHub Actions (Zero Local Setup!)

You do **not** need Rust or Vulkan installed locally:

1. Create a new empty repository on GitHub.
2. Upload/push this project folder (ensure `.github/workflows/build.yml` is at the root).
3. Open the **Actions** tab on GitHub — the **Build CubicVK** workflow runs automatically on every push (or click **Run workflow** manually).
4. Once green, scroll to **Artifacts** and download your ready-to-run binary:
   - `cubicvk-windows-x86_64.zip` (`cubicvk.exe`)
   - `cubicvk-linux-x86_64.tar.gz` (`cubicvk`)
   - `cubicvk-macos-arm64.tar.gz` (`cubicvk`)
5. Tag a commit (e.g. `git tag v0.1.0 && git push --tags`) to automatically publish a **GitHub Release** with all 3 binaries attached!

> **Runtime requirement**: any GPU driver with Vulkan **1.0+** (Windows: `vulkan-1.dll`, Linux: `libvulkan1`, macOS: MoltenVK — the macOS archive ships `libMoltenVK.dylib` next to the binary, or `brew install molten-vk vulkan-loader`).

## Shaders: compiler optional

`build.rs` compiles `shaders/*.vert|frag` to SPIR-V 1.0 with the first tool it finds: `glslc`, `glslangValidator` or `glslang` (in `$VULKAN_SDK/bin`, then `PATH`). If none is installed, it embeds the committed **prebuilt SPIR-V** from `shaders/prebuilt/*.spv.hex` (byte-identical to glslang output) and prints a warning, so `cargo build` works on any machine and CI never depends on a compiler download. If a shader changes without a compiler available, the build warns that the fallback is stale. After editing shaders, refresh it with:

```sh
CUBICVK_UPDATE_PREBUILT_SPIRV=1 cargo build
```

`Cargo.lock` is committed, so CI builds the exact crate versions that were verified with `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test` and `cargo build --release`.
