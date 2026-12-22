<p align="center">
  <img src="docs/splash.png" alt="deerpunk-gold — a deer with glowing eyes on a wall of eyes, in a 1998 engine screenshot" width="896">
</p>

<h1 align="center">deerpunk-gold</h1>

<p align="center"><b>GoldSrc assets for the <a href="../deerpunk">deerpunk</a> engine.</b><br>
BSP30 maps · WAD3 textures · <code>.spr</code> sprites · studiomdl v10 <code>.mdl</code> models</p>

---

A gamelib adds deerpunk-gold as ordinary crates and can load a Half-Life-era
gamedir: the engine resolves `bsp://` and `sprite://` URIs, the game spawns
brush entities, and the physics world gets the map's collision.

deerpunk-gold has one job — **turn GoldSrc data into engine data**:

- it never draws, never schedules frames and never reads a loading screen;
- it holds no game policy: classnames mean nothing here beyond the GoldSrc
  conventions every map shares (`trigger_*` is not solid, `wad` lists the WADs);
- it owns no state: every cache, build or bookkeeping is a plain struct the
  caller stores wherever it wants, ideally an ECS component.

## Crates

| Crate | Role | Contents |
|---|---|---|
| `gold-common` | shared | helpers used across crates |
| `gold-bsp-common` | format · data · components | BSP30 lumps, entities lump, brush geometry, lightmaps + lightstyles, PVS, WAD3, the `bsp://` loader, physics **shape generation**, `BspModel` |
| `gold-bsp-client` | client conversion | brush materials, world mesh upload, leaf-PVS masks, map colliders on the map's entities |
| `gold-spr-common` | format · data · components | sprite parser, `sprite://` loader, `GoldSprite` |
| `gold-spr-client` | client conversion | `GoldSprite` → engine `Sprite3D` |
| `gold-mdl-common` | format · data · components | studiomdl v10 reader, `StudioModel`, `StudioAnim` |
| `gold-mdl-client` | client conversion | skinned mesh, materials, animation clips, baked light |

`*-common` is what both sides of a game link. `*-client` turns the parsed data
into meshes, materials and components for the client world.

## How a map becomes a world

```mermaid
flowchart LR
  bsp[.bsp + .wad] -->|bsp-common| data[entities lump · meshes · lightmap · PVS · brush volumes]
  data -->|bsp-client| vis[meshes + materials<br/>on worldspawn and BspModel entities]
  data -->|bsp-common<br/>generate_shapes| phys[PhysCollider<br/>on worldspawn and BspModel entities]
  data -->|bsp-common| sv[server: spawn entities<br/>trace · kill height]
```

Collision is not a separate object: the worldspawn entity carries the
worldspawn volumes, each brush entity carries its own submodel's volumes.

## Usage

```rust
// gamelib init — client and server
gold_bsp_common::register_bsp_loader(api)?;
gold_spr_common::register_sprite_loader(api)?;

// data (either side)
let entities = gold_bsp_common::map_entities(&bsp_path)?;          // entities lump
let visual   = gold_bsp_common::world_visual(&bsp_path)?;          // mesh groups + lightmap
let volumes  = gold_bsp_common::map_brush_convexes_by_model(&bsp_path)?;
let shapes   = gold_bsp_common::generate_shapes(api, &volumes[&0], &bsp_path);
let model    = gold_mdl_common::load(&mdl_path)?;

// client conversion — the game decides when each step runs
let mut build = gold_bsp_client::BspBuild::new(visual, styles);
let ok = gold_bsp_client::upload_world(api, &mut build, &mut pvs, &mut brush_groups, slab_batch, "map");
// Use the same solid-brush marker as the server, not every visible BSP model.
gold_bsp_client::ensure_map_colliders(
    api, &mut colliders, Some(worldspawn_entity), &bsp_path,
    |marker: MyBrushCollider| marker.category,
);
gold_spr_client::ensure(api, &mut sprite_state);
gold_mdl_client::ensure_entity(api, &mut anims, &mut light, &mut uploaded, e, path, body, skin, fp_hide, player_frame);
```

Resource URIs the loaders serve:

| URI | Payload |
|---|---|
| `bsp://maps/<map>.bsp#mesh:N` | render mesh of BSP model `N` |
| `bsp://maps/<map>.bsp#tex:<name>` | one miptex texture from the map's WADs |
| `bsp://maps/<map>.bsp#lightmap:world` | lightmap atlas |
| `bsp://maps/<map>.bsp#lightstyles` | lightstyle animation texture |
| `sprite://<name>.spr#fN` | frame `N` of a sprite |

WADs come from the worldspawn `wad` key: each file name is looked up in the
map's parent directory (the gamedir root), then beside the map, then in the
working directory. A map without the key loads no WADs and its textures fall
back to white.

## Rules of the house

- Engine access goes through `deerpunk-engine-sdk` only. The single exception
  is `deerpunk-engine-common` + `inventory` in the three `*-common` crates that
  declare components: the `game_component` macro emits those paths itself.
- No `static` / `thread_local!` state. Pass state in, get state back.
- English only in code, comments and logs. Log tags: `[gold-bsp]`, `[gold-mdl]`, `[gold-spr]`.
- Nothing game-specific lives here, and nothing GoldSrc-specific belongs in a game.

## Tests

```sh
cargo test                                   # synthetic fixtures only
GOLD_GAMEDIR=/path/to/gamedir cargo test     # + real assets from a gamedir
```

Tests that need real maps, WADs, sprites or models read `GOLD_GAMEDIR` and
skip when it is unset.
