# CubicVK Mods: Data-Stage Foundation

The native game loads JSON block prototypes **once at startup** before creating the
world or Vulkan textures. It then freezes a `BlockRegistry`. The world, mesher,
raycaster, hotbar, collision and texture generator all use this registry; no mod
needs to patch the engine. This is the first step toward Factorio-style content
mods, not a claim that scripting, recipes or hot reload exist yet.

## Try the Included Mod

The release archive includes `mods/copperworks/`. It adds **Copper Bricks** and
**Smoked Glass**. Start the game and scroll past the original nine hotbar blocks
to page 2; press `1` or `2` on that page to select them. Smoked Glass connects to
other Smoked Glass but not to ordinary glass. Press `F2` to see loaded mods.
Moving `copperworks/` outside `mods/` disables it on the next launch.

## Create a Mod

Put a directory next to the executable:

```
cubicvk[.exe]
mods/
  my_mod/
    manifest.json
    blocks.json
```

`manifest.json`:

```json
{
  "id": "my_mod",
  "title": "My Mod",
  "version": "0.1.0",
  "dependencies": ["cubicvk"]
}
```

`blocks.json`:

```json
{
  "blocks": [
    {
      "id": "blue_brick",
      "name": "Blue Brick",
      "color": "#428dcc",
      "pattern": "bricks",
      "solid": true,
      "transparent": false,
      "emissive": false,
      "hotbar": true
    },
    {
      "id": "blue_glass",
      "name": "Blue Glass",
      "color": "#99d9ff",
      "pattern": "glass",
      "transparent": true,
      "connect_group": "my_mod:blue_glass"
    }
  ]
}
```

The folder name must equal the manifest's `id`. Identifiers use lowercase ASCII
letters, digits, `-` and `_` (1-48 characters). A block's stable *symbolic* key is
`<mod-id>:<block-id>`, such as `my_mod:blue_brick`; the same registry handles
built-ins (`cubicvk:grass`). `connect_group` is an optional namespaced key for
transparent blocks. Two blocks with the same group share a continuous frame.
Their different colors/patterns are still rendered independently. `pattern` is
`mottled`, `bricks`, `planks` or `glass`; the engine generates a 16x16 pixel layer
from `#RRGGBB` on launch. All boolean properties except `transparent` and
`emissive` default to `true`; `solid` and `hotbar` default to true.

You may set `CUBICVK_MODS_DIR` to load a different `mods/` directory. When unset,
the game checks `mods/` beside the executable, then the current working directory
(for `cargo run`). Every subdirectory must contain both JSON files. Dependencies
are sorted deterministically before registration, with clear errors for missing
mods, cycles, duplicate block keys or invalid content. Core IDs 0-9 are always
reserved. Missing mod directories simply load core-only gameplay.

## Architecture and Future Mod APIs

- **Data stage now:** JSON manifest + block prototypes, dependency sorting,
  immutable registry, texture generation and hotbar placement. No runtime code
  executes from a mod; malformed packs fail fast with an actionable error.
- **Later:** a versioned prototype schema, more content types (recipes, items,
  world generation, entities), a deterministic and sandboxed data-stage scripting
  API, and separately scheduled runtime event hooks. Do not run arbitrary native
  plugins or unsandboxed scripts on the render thread.
- **Save compatibility:** runtime `BlockId(u16)` indices depend on the mod set and
  are *not* stable save IDs. A future save format must serialize the symbolic key
  palette per chunk, then remap it on load; missing mods need an explicit
  placeholder/migration path. Worlds currently live in memory only.
- **Texture constraints:** one layer per custom block; connected glass reserves
  another 16 edge-mask variants. Total layers are limited to 1024 and checked
  against the GPU's `maxImageArrayLayers` at startup. PNG files and custom shader
  injection are deliberately not part of this initial, safe content API.