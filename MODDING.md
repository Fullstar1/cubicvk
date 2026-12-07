# Facet Mods: Data-Stage Foundation

The native game loads JSON block prototypes **once at startup** before creating the
world or Vulkan textures. It then freezes a `BlockRegistry`. The world, mesher,
raycaster, hotbar, collision and texture generator all use this registry; no mod
needs to patch the engine. This is the first step toward Factorio-style content
mods, not a claim that scripting, recipes or hot reload exist yet — the mods
overlay (`F2`) says it outright: restart to reload.

## Try the Included Mod

The release archive includes `mods/copperworks/`. It adds **Copper Bricks** and
**Smoked Glass**. The built-in hotbar now holds thirteen blocks — the original
nine plus Slab, Vertical Slab, Stairs and Door. Scroll past them to page 2:
Vertical Slab, Stairs and Door take the first three slots there and copperworks
the next two, so press `4` or `5` on that page to select Copper Bricks or
Smoked Glass. Smoked Glass connects to other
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
      "texture": "blue_brick.png",
      "solid": true,
      "transparent": false,
      "emissive": false,
      "hotbar": true
    },
    {
      "id": "blue_glass",
      "name": "Blue Glass",
      "color": "#99d9ff",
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
- `pattern` — removed. It is still accepted so old mod JSON loads, but it is
  ignored: procedural patterns are gone. Art comes from `texture` PNG files
  (Custom Textures); a block without one renders in its flat `color`.
- `solid` and `hotbar` default to `true`; `transparent` and `emissive` default
  to `false`. `hotbar: true` appends the block after the built-ins, in load
  order.
- `connect_group` — optional namespaced key for transparent blocks (below).
- `texture` — optional PNG file in the mod folder; covers every face that has
  no face-specific file (Custom Textures).
- `texture_top`, `texture_side`, `texture_bottom` — optional per-face PNG
  overrides for blocks whose faces differ (the base `cubicvk:grass` uses
  `grass_top.png` / `grass_side.png` / `dirt.png`).
- `oriented` — `true` stores the placement axis in `data` (logs).
- `shape` — `cube` (default), `slab`, `stairs` or `door`. The engine picks
  which half of the cell a slab fills and which way stairs or a door face when
  the block is placed, and it drives collision, the selection outline, breaking
  one half at a time, and the hotbar/hand models.

Air stays engine-side (ID 0). Every other core block — grass through
vertical slab (IDs 1-13) — is declared by the shipped base mod
`mods/cubicvk/`, which loads first; mod blocks start at ID 14 in dependency
order. These core IDs currently have to remain in their existing order: terrain,
saves and several engine features still depend on them. A `blocks.json` may end with a `"hotbar": ["grass", ...]` array that
sets the exact slot order contributed by that file (the base mod uses it
because the hotbar order differs from id order). Registration stops with an
actionable error on duplicate keys, invalid content, missing dependencies,
dependency cycles or a u16 ID overflow.

The game is called **Facet**, and its base mod owns the reserved namespace
`cubicvk` (`cubicvk:grass`, `dependencies: ["cubicvk"]`) so existing mods
keep working.

## Custom Textures

A block may ship PNGs that become its textures (blocks without any render in
their flat `color`; the base blocks ship theirs in `mods/cubicvk/`):

```json
{ "id": "neon", "name": "Neon", "color": "#ff00ff", "texture": "neon.png" }
```

- Each file sits directly in the mod folder, next to `manifest.json`, and the
  value must be a plain `name.png` — no directories, backslashes or `..`.
- Exactly 16x16 pixels. RGB, RGBA, grayscale and grayscale+alpha PNGs are
  accepted; palette and 16-bit PNGs are expanded/stripped automatically.
- `texture` covers every face; `texture_top` / `texture_side` /
  `texture_bottom` override it per face. The same file used by several faces
  or blocks is shared when the same composition is used.
- `texture_tint_top`, `texture_tint_side`, `texture_tint_bottom` — optional
  `#RRGGBB` multipliers for the respective base face texture. White keeps the
  original RGB; alpha is unchanged. `color` remains the fallback flat colour
  and does not tint PNGs.
- `texture_overlay_top`, `texture_overlay_side`, `texture_overlay_bottom` —
  optional PNGs composited over the corresponding base face using their alpha.
  `texture_overlay_tint_top`, `texture_overlay_tint_side`, and
  `texture_overlay_tint_bottom` multiply only the overlay RGB. A tint or overlay
  requires a base texture on that face; an overlay tint also requires its overlay.
  Tints and overlays cannot be used with `connect_group`.
- Faces are composed once at startup, not drawn as coplanar layers. They appear
  consistently in the world, hand and hotbar. Colors are fixed per block in
  JSON; biome-based or runtime tint changes are not implemented. Identical
  compositions share an array layer; different tints or overlays use separate
  layers and count toward the 1024-layer limit.

For example, the included grass uses:

```json
{
  "texture_top": "grass_top.png",
  "texture_tint_top": "#7fb238",
  "texture_side": "grass_side.png",
  "texture_overlay_side": "grass_side_overlay.png",
  "texture_overlay_tint_side": "#7fb238",
  "texture_bottom": "dirt.png"
}
```

- `texture` may be combined with `connect_group`: the file becomes the block's
  own face, while the sixteen edge-frame variants stay engine-generated.
- The pixels feed the LAN content hash: multiplayer peers need byte-identical
  texture files, not merely the same block list.

## Connected glass

`connect_group` is an optional namespaced key for transparent blocks. Two
blocks with the same group share a continuous frame; their different
colors are still rendered independently. The group requires
`transparent: true` and both halves of the key must be valid identifiers. A
connected block reserves its base layer plus 16 edge masks; a plain block
reserves one layer per distinct texture file (or a single flat layer).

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

A mod block may declare `"shape": "slab"`, `"shape": "vertical_slab"`,
`"shape": "stairs"` or `"shape": "door"`; the default is `"cube"`. Slabs and
stairs behave like the built-ins: you place them by clicking a face, a bottom
slab stacks into a double slab when you click its top, and stairs can be
flipped upside down against a ceiling. Plain slabs only ever lie flat (floor
or ceiling); standing panels are the separate `vertical_slab` item — mounted
flush against a wall you click, or standing on a floor/ceiling with its flat
face turned toward you — and clicking the open face of a lone panel completes
the solid double (both halves together are one solid block). The per-block
`data` byte that records which half and which way the block faces is chosen by
the engine at placement time — mods do not set it (the engine keeps a separate
bit so a `-X`-facing wall panel is never mistaken for a horizontal double), and
there is no `shape`-independent `oriented` key yet (that stays engine-side for
logs). `connect_group` still requires a cube shape. Breaking removes only the
half you aimed at: a horizontal double takes the top or bottom half from the
face you hit (side faces use the entry height), while vertical panels — the
dedicated shape or a legacy data-flagged cell — break whole and never leave a
leftover panel behind.

A door is a 3/16-thick leaf that lives on the edge of its cell, Minecraft
style: the low two bits of `data` hold the facing (0-3, picked by the engine
from the face you click), bit `0b100` swings the leaf open, bit `0b1000`
selects the hinge (set = viewer right, clear = viewer left — the half of the
clicked face the player aimed at when placing), bit `0b1_0000` (`DOOR_NEAR`)
marks a floor/ceiling placement whose leaf hugs the edge nearest the player,
and bit `0b10_0000` (`DOOR_UPPER`) marks the upper cell of a two-tall door.
Closed, a wall door sits flush against the cell boundary opposite the facing
direction (against its wall) and a `DOOR_NEAR` door against the player's
edge; open, it swings about its hinge edge to lie against the side wall,
spanning the full passage so only the hinge strip still blocks. Placement
puts the door in the cell beyond the clicked face — against a wall the leaf
takes the wall's facing, on a floor or ceiling it turns to face the player —
and claims the cell above for the upper leaf, refusing the placement when
that cell is occupied. Clicking a placed door with the place key toggles the
swing of both halves at once (the same host broadcast as a placement; the
hinge bit is kept), and breaking removes both halves of the door.

## Custom shaders

The six GLSL modules in `shaders/` are compiled to SPIR-V at build time, but
the game loads them from disk first when present: drop a compiled module at
`shaders/<name>.spv` next to the executable (`glslangValidator -V voxel.frag`
or `glslc -o shaders/voxel.frag.spv shaders/voxel.frag`) and it replaces the
embedded one on the next launch. Valid files carry the SPIR-V magic; anything
else is ignored with a warning and the built-in module stays. The voxel
fragment shader's push-constant `params` carries `x` = alpha cutoff,
`y` = the directional sun term (always on), `z` = reserved (zero) and `w` = the
texture layer of the sky sun billboard (drawn fullbright and fog-free) — keep
that layout if you rewrite it, or the glass alpha-test and sun break. Vertex
light is a Minecraft-style level field (0-15): sky columns fall straight down
and are cut dead by any block overhead, emissive blocks flood their neighbours,
and light spreads six directions at -1 per block — vertical shadows only, no
directional cast shadows.

## Interface textures

Two optional PNGs skin the menus: `ui/panel.png` behind modal panels and
`ui/button.png` behind buttons, both next to the executable. Any size is
accepted and nearest-sampled down to the game's 16x16 pixel-art layer; the
state colour tints the button skin so hover and accent still read. Missing
files keep the flat fills, so the game runs unchanged without them.

## Settings and world files

`settings.cfg` (key=value, written next to the executable) stores the graphics
choices: `render_distance` (2-64 chunks), `max_fps` (30-240), `vsync` and
`ui_scale` (2.0-4.0). Retired keys (`shadow_quality`, `shadows`,
`soft_shadows`) from older files are ignored. Over the main-menu panorama the streaming radius and
fog clamp to 8 chunks no matter what the slider says. One unified SETTINGS
menu (pause menu, main menu or `F1`) stacks those graphics rows over the
controls reference — the separate CONTROLS button is gone. Sliders snap to
their divisions (one tick per chunk, five FPS per tick, one whole UI-scale
unit from 2 to 4) and follow a press-and-drag from tick to tick. The interface keeps a constant
share of the window height, so a given `ui_scale` looks the same at every
resolution, and the fog range and far plane follow `render_distance` instead
of a fixed radius.

Local worlds autosave into `worlds/slot1.dat` .. `worlds/slot7.dat` when you
leave the world or quit the game (versioned binary, magic `CVKW`). Version 2
adds a terrain header — a kind byte (`0` flat, `1` seeded hills) plus the
SplitMix64 hill seed — so pristine voxels regenerate identically after a
reload; version 1 files (the old flat worlds) still load and decode as flat
terrain. Only the chunks that differ from freshly generated terrain are
stored — pristine voxels stream back from the generator on load, so even a
render distance of 64 saves edits instead of gigabytes (older full-world
files shrink to this on their next load-and-save). The seed also travels to
LAN peers in the protocol's `Welcome` and `WorldReset` frames (protocol
version 4), so every player regenerates the same hills from pristine chunks;
`BlockEdit` frames carry the acting player's id for the arm-swing animation. The seven-slot WORLDS menu loads a file
on entry or starts a fresh world when the slot is empty, and every slot that
holds a save carries a DELETE button (a second click confirms). A client
never writes the host's world. Both files are plain game data, not mod API.

## Architecture and Future Mod APIs

- **Data stage now:** JSON manifest + block prototypes, optional PNG textures,
  dependency sorting, immutable registry, texture generation and hotbar
  placement. No runtime code executes from a mod; malformed packs fail fast
  with an actionable error.
- **Later:** exposing `oriented` (horizontal logs) to mods, a versioned
  prototype schema, more content types (recipes, items, world generation,
  entities), a deterministic and sandboxed data-stage scripting API, and
  separately scheduled runtime event hooks. Seeded world generation will draw
  from the in-house SplitMix64 generator (`src/rng.rs`) — same seed, same
  world on every platform — never from OS randomness. Do not run arbitrary native
  plugins or unsandboxed scripts on the render thread.
- **Save compatibility:** runtime `BlockId(u16)` indices depend on the mod set
  and are *not* stable save IDs. A future save format must serialize the
  symbolic key palette per chunk — plus the per-block `data` byte that selects
  slab halves, stair facing and log axis — then remap it on load; missing mods
  need an explicit placeholder/migration path. Worlds currently persist as raw
  `BlockId` indices per chunk in the slot files above, so the same mod-set
  caveat applies to every load.
- **Texture limits:** one layer per plain block, 17 for a connected block, 1024
  layers in total — all enforced at registration. Custom shader injection is
  deliberately not part of this content API.
