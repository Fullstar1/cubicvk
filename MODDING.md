# Facet Mods: Data-Stage Foundation

The native game loads JSON block prototypes **once at startup** before creating the
world or Vulkan textures. It then freezes a `BlockRegistry`. The world, mesher,
raycaster, hotbar, collision and texture generator all use this registry; no mod
needs to patch the engine. This is the first step toward Factorio-style content
mods, not a claim that scripting, recipes or hot reload exist yet — the mods
overlay (`F2`) says it outright: restart to reload.

## Try the Included Mod

The release archive includes `mods/copperworks/`. It adds **Copper Bricks** and
**Smoked Glass**. The built-in hotbar now holds eleven blocks — the original
nine plus Slab and Stairs. Scroll past them to page 2: Slab and Stairs take the
first two slots there and copperworks the next two, so press `3` or `4` on that
page to select Copper Bricks or Smoked Glass. Smoked Glass connects to other
Smoked Glass but not to ordinary glass. Press `F2` to see loaded mods with their
versions and block counts. Moving `copperworks/` outside `mods/` disables it on
the next launch.

## Create a Mod

Put a directory next to the executable:

```
cubicvk[.exe]
mods/
  my_mod/
    manifest.json
    blocks.json
    neon.png          (optional — see Custom Textures)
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

Both files are strict JSON: unknown keys are a hard error, not ignored.

The folder name must equal the manifest's `id`. Identifiers use lowercase ASCII
letters, digits, `-` and `_` (1-48 characters); the `cubicvk` namespace is
reserved for the core game. `title` must be 1-64 characters and `version` 1-32.
A block's stable *symbolic* key is `<mod-id>:<block-id>`, such as
`my_mod:blue_brick`; the same registry handles built-ins (`cubicvk:grass`).

Block fields:

- `id`, `name`, `color` — required. Color is `#RRGGBB`.
- `pattern` — `mottled` (default), `bricks`, `planks` or `glass`; the engine
  generates a 16x16 pixel layer from the color on launch.
- `solid` and `hotbar` default to `true`; `transparent` and `emissive` default
  to `false`. `hotbar: true` appends the block after the built-ins, in load
  order.
- `connect_group` — optional namespaced key for transparent blocks (below).
- `texture` — optional PNG file in the mod folder (Custom Textures).
- `shape` — `cube` (default), `slab` or `stairs`. The engine picks which half
  of the cell a slab fills and which way stairs face when the block is placed,
  and it drives collision, the selection outline, breaking one half at a time,
  and the hotbar/hand models.

Core prototypes occupy IDs 0-11 (Air through Stairs) and are always reserved;
mod blocks start at ID 12 in dependency order. Registration stops with an
actionable error on duplicate keys, invalid content, missing dependencies,
dependency cycles or a u16 ID overflow.

The game is called **Facet**, but the reserved namespace and every built-in
symbolic key stay `cubicvk` (`cubicvk:grass`, `dependencies: ["cubicvk"]`) so
existing mods keep working.

## Custom Textures

A block may ship a PNG that replaces its procedural pattern for every face:

```json
{ "id": "neon", "name": "Neon", "color": "#ff00ff", "texture": "neon.png" }
```

- The file sits directly in the mod folder, next to `manifest.json`, and the
  value must be a plain `name.png` — no directories, backslashes or `..`.
- Exactly 16x16 pixels. RGB, RGBA, grayscale and grayscale+alpha PNGs are
  accepted; palette and 16-bit PNGs are expanded/stripped automatically.
- One texture covers the whole block; there are no per-face or per-variant
  files yet.
- `texture` and `connect_group` cannot be combined — connected glass still
  uses generated layers.
- The pixels feed the LAN content hash: multiplayer peers need byte-identical
  texture files, not merely the same block list.

## Connected glass

`connect_group` is an optional namespaced key for transparent blocks. Two
blocks with the same group share a continuous frame; their different
colors/patterns are still rendered independently. The group requires
`transparent: true` and both halves of the key must be valid identifiers. A
connected block reserves 17 texture-array layers (one base layer plus 16 edge
masks); a plain block reserves 1.

## Loading and limits

You may set `FACET_MODS_DIR` to load a different `mods/` directory
(`CUBICVK_MODS_DIR` is still accepted as a legacy alias). When unset, the game
checks `mods/` beside the executable, then the current working directory (for
`cargo run`). Every subdirectory must contain both JSON files;
a missing directory simply loads core-only gameplay. `dependencies` are sorted
deterministically before registration, with clear errors for missing mods,
cycles, duplicate block keys or invalid content — the `cubicvk` dependency is
satisfied by the core game itself. The texture array is capped at 1024 layers,
enforced while registering.

## Multiplayer requires identical mods

On connect, both sides exchange a digest of the registry: ids, keys, behaviour
flags, texture data, hotbar order and mod versions. A mismatch — or a protocol
version mismatch — rejects the peer with an explicit reason instead of letting
the worlds desynchronise. In practice, LAN peers must run the same game build
with byte-identical mod folders.

## Shapes

A mod block may declare `"shape": "slab"` or `"shape": "stairs"`; the default
is `"cube"`. Slabs and stairs behave like the built-ins: you place them by
clicking a face, a bottom slab stacks into a double slab when you click its
top, a vertical slab fills the rest of its cell when you click its open face
(both halves together are one solid block), stairs can be flipped upside down
against a ceiling, and breaking removes only the half you aimed at — a
horizontal double splits top/bottom by aim height, and a vertical double
splits back into the wall panel you did not aim at. The per-block `data` byte
that records which half and which way the block faces is chosen by the engine
at placement time — mods do not set it (the engine keeps a separate bit so a
`-X`-facing wall panel is never mistaken for a horizontal double), and there is
no `shape`-independent `oriented` key yet (that stays engine-side for logs).
`connect_group` still requires a cube shape.

## Custom shaders

The six GLSL modules in `shaders/` are compiled to SPIR-V at build time, but
the game loads them from disk first when present: drop a compiled module at
`shaders/<name>.spv` next to the executable (`glslangValidator -V voxel.frag`
or `glslc -o shaders/voxel.frag.spv shaders/voxel.frag`) and it replaces the
embedded one on the next launch. Valid files carry the SPIR-V magic; anything
else is ignored with a warning and the built-in module stays. The voxel
fragment shader's push-constant `params` carries `x` = alpha cutoff,
`y` = shadows (the directional sun term) and `z` = soft shadows (ambient
occlusion) — keep that layout if you rewrite it, or the toggles and glass
alpha-test break.

## Interface textures

Two optional PNGs skin the menus: `ui/panel.png` behind modal panels and
`ui/button.png` behind buttons, both next to the executable. Any size is
accepted and nearest-sampled down to the game's 16x16 pixel-art layer; the
state colour tints the button skin so hover and accent still read. Missing
files keep the flat fills, so the game runs unchanged without them.

## Settings and world files

`settings.cfg` (key=value, written next to the executable) stores the graphics
choices: `render_distance` (2-64 chunks), `shadows` and `soft_shadows`,
`max_fps` (30-240), `vsync` and `ui_scale` (2.0-4.0). The host's SAVE WORLD
button writes every chunk — loaded plus stashed edits — to `world.dat`
(versioned binary, magic `CVKW`), and LOAD WORLD swaps the world for that file
and re-syncs connected clients. Both files are plain game data, not mod API.

## Architecture and Future Mod APIs

- **Data stage now:** JSON manifest + block prototypes, optional PNG textures,
  dependency sorting, immutable registry, texture generation and hotbar
  placement. No runtime code executes from a mod; malformed packs fail fast
  with an actionable error.
- **Later:** exposing `oriented` (horizontal logs) to mods, a versioned
  prototype schema, more content types (recipes, items, world generation,
  entities), a deterministic and sandboxed data-stage scripting API, and
  separately scheduled runtime event hooks. Do not run arbitrary native
  plugins or unsandboxed scripts on the render thread.
- **Save compatibility:** runtime `BlockId(u16)` indices depend on the mod set
  and are *not* stable save IDs. A future save format must serialize the
  symbolic key palette per chunk — plus the per-block `data` byte that selects
  slab halves, stair facing and log axis — then remap it on load; missing mods
  need an explicit placeholder/migration path. Worlds currently live in memory
  only.
- **Texture limits:** one layer per plain block, 17 for a connected block, 1024
  layers in total — all enforced at registration. Custom shader injection is
  deliberately not part of this content API.
