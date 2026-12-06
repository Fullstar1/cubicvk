# FACET — Rust + Vulkan Cubic-Chunk Voxel Engine

A clean, modular Minecraft-inspired voxel game built from scratch in **Rust** using raw **Vulkan (`ash` 0.38)**, **`winit` 0.30**, and **true `16×16×16` cubic chunks** instead of pillar chunks.

## Why Cubic Chunks (`16×16×16`) Instead of Pillar Chunks (`16×384×16`)?

| Metric | Pillar Chunk (Classic) | Facet (`16×16×16`) |
| --- | --- | --- |
| Voxels per chunk | `98,304` (16×384×16) | `4,096` (16×16×16) — **24× smaller** |
| Single block edit remesh | Up to entire column | **1 cube** (plus face neighbor if on `0` or `15`) |
| Vertical build/dig limit | Hardcoded (`-64..320`) | Virtually unbounded (`i32` `cy` coords) |
| Empty sky / deep solid memory | Allocated inside column | **0 vertices, 0 GPU buffers** |
| Vertical frustum culling | Limited | Full 3D 6-plane AABB culling |

## Features
- **Flat layered terrain**: Grass (`y = 0`), Dirt (`y = -1..-3`), and infinite downward Stone (`y <= -4`), plus a starter cutaway pit and watchtower crossing the `y = 15 → 16` (`cy = 0 → 1`) vertical chunk seam.
- **9 core blocks** with procedurally generated 16×16 pixel textures uploaded to a Vulkan `VK_IMAGE_VIEW_TYPE_2D_ARRAY` (zero atlas bleeding, zero external asset files). **Glass is connectable**: each pane's edge frame is generated per-face from neighboring blocks (16 edge-frame variants). The included Copperworks mod adds two more blocks.
- **Face-culled + baked 4-corner Ambient Occlusion mesher** with cross-chunk border sampling across all 26 neighbors and AO-aware diagonal flipping.
- **Amanatides–Woo fast 3D DDA raycaster** for accurate block breaking & building.
- **Native in-window UI**: a minimal Vulkan HUD with a nine-slot, paginated hotbar, selected block and symbolic ID, FPS, coordinates, chunk information, crosshair, and a clickable pause/help/mods overlay. It uses one HUD draw call and a tiny public-domain `font8x8` bitmap font: no GUI toolkit or font atlas.
- **Data-driven mods**: built-ins and JSON mod blocks share one immutable prototype registry; mod dependencies are sorted before registration. Block physics, AO, texture layers, connected glass, names and hotbar placement use the registry. See [MODDING.md](MODDING.md) for the format, example, limits and scripting roadmap.
- **High-refresh smoothness**: camera position interpolates between 60 Hz simulation ticks. Chunk uploads write to host-visible buffers without per-edit queue stalls; background remeshing uses a 3 ms frame budget.

- **Vulkan renderer (`ash` 0.38)**: dynamic library loading (no C++ SDK link step required), swapchain recreation on resize, depth buffering, per-cubic-chunk vertex/index buffers, embedded SPIR-V shaders, and a dedicated wireframe pipeline for targeted block outlines and the toggleable `[G]` 16³ cubic chunk grid.

## Controls
- `W A S D` — Move
- `Mouse` — Look (click window to lock cursor)
- `Space` — Jump (double-tap `Space` or press `F` to toggle Fly Mode)
- `Shift` — Crouch (camera lowers; grounded only) / Descend (when flying)
- `Ctrl` — Sprint (when walking forward)
- `Left Click` — Break targeted block
- `Right Click` or `E` — Place selected block
- `Middle Click` or `Q` — Pick targeted block
- `1`–`9` or `Scroll` — Select hotbar block (scroll beyond the eleven built-in blocks to reach mod blocks on page 2; number keys select within the current page)
- `G` — Toggle `16×16×16` cubic chunk boundary wireframe visualizer (remeshed cubes flash orange!)
- `Esc` — Pause/resume (releases/locks cursor). The pause menu has clickable Resume, Reset Flat, Controls, Mods and Quit buttons.
- `F1` — Controls; `F2` — Loaded mods (restart to reload)
- `R` — Reset world to pure flat terrain while playing

## Building Exclusively in GitHub Actions (Zero Local Setup!)

You do **not** need Rust or Vulkan installed locally:

1. Create a new empty repository on GitHub.
2. Upload/push this project folder (ensure `.github/workflows/build.yml` is at the root).
3. Open the **Actions** tab on GitHub — the **Build Facet** workflow runs automatically on every push (or click **Run workflow** manually).
4. Once green, scroll to **Artifacts** and download your ready-to-run binary:
   - `cubicvk-windows-x86_64.zip` (`cubicvk.exe`)
   - `cubicvk-linux-x86_64.tar.gz` (`cubicvk`)
   - `cubicvk-macos-arm64.tar.gz` (`cubicvk`)
5. Tag a commit in the short two-part form (e.g. `git tag v0.16 && git push --tags`) to automatically publish a **GitHub Release** with all 3 binaries attached!

> **Runtime requirement**: any GPU driver with Vulkan **1.0+** (Windows: `vulkan-1.dll`, Linux: `libvulkan1`, macOS: MoltenVK — the macOS archive ships `libMoltenVK.dylib` next to the binary, or `brew install molten-vk vulkan-loader`).

## Shaders: compiler optional

`build.rs` compiles all six shaders (voxel, line and HUD) to SPIR-V 1.0 with the first tool it finds: `glslc`, `glslangValidator` or `glslang` (in `$VULKAN_SDK/bin`, then `PATH`). If none is installed, it embeds the committed **prebuilt SPIR-V** from `shaders/prebuilt/*.spv.hex` and prints a warning, so `cargo build` works without a compiler download. If a shader changes without a compiler available, the build warns that the fallback is stale. After editing shaders, refresh it with:

```sh
CUBICVK_UPDATE_PREBUILT_SPIRV=1 cargo build
```

`Cargo.lock` is committed, so CI builds the exact crate versions that were verified with `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test` and `cargo build --release`.
