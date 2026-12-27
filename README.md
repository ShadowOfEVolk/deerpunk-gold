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

## Run the railway example

Keep the engine checkout next to this repository at `../deerpunk`. Install
Half-Life in Steam. Point `gamedir/valve` at your installation's `valve`
folder (on Windows, `mklink /J gamedir\valve "D:\SteamLibrary\steamapps\common\Half-Life\valve"`
from cmd), or pass the folder directly:

```sh
cargo run
cargo run -- -game valve +map c0a0
cargo run -- -game "D:/SteamLibrary/steamapps/common/Half-Life/valve" +map c0a0
```

The launcher builds the example's server and client, then runs the DeerPunk
host. `gamedir/example/gameinfo.txt` selects the default base folder and map.
`-game` accepts a sibling of `example`, a path to a mod with `maps/`, or
an installation containing `valve/maps/`. `GOLD_GAMEDIR` sets the default
when `-game` is omitted. Without `+map`, the selected game's `startmap`
is read from `liblist.gam` or `gameinfo.txt`. Use unpacked BSP30 maps and
WAD3 files. External game data stays outside version control; external
DLLs, configs and game code are not loaded.

Mouse looks around. WASD walks inside the moving car and out onto the
platform once the door opens. Space jumps, Ctrl crouches and Shift slows movement.
Tab toggles free flight (WASD, Q/E, Shift
to accelerate); Escape pauses. The example interprets
train paths, movers, landmark transitions and scripted entities, not an
arbitrary mod's full game rules.

For the separate campaign gamelibs, keep `../deerpunk-halflife` alongside
both repositories. Run `cargo run --manifest-path ../deerpunk-halflife/Cargo.toml`.
The campaign opens at the main menu; `+map NAME` goes straight into play.
Starting a map directly gives you an empty inventory. Level transitions
carry your equipment unless the map explicitly strips it.

For a local two-player duel, run these in separate terminals, host first:

```sh
cargo run --manifest-path ../deerpunk-halflife/Cargo.toml -- --duel-host +map crossfire
cargo run --manifest-path ../deerpunk-halflife/Cargo.toml -- --duel-join +map crossfire
```

Both processes need the same mounted map and an up-to-date engine.
Before starting the second command, send `frame.resume` to the headless
host's WebSocket inspector (`127.0.0.1:9017`). Send `duel_bot 1` with
`cmd.execute` to engage the opponent; `duel_bot 0` stops it. Both players
start with an MP5, pistol and crowbar. Death respawns the player after two
seconds. The score shows your frags first. Saves and campaign commands
are unavailable in a duel.

Use `+map sandbox` at launch or `map sandbox` in the console to open a
flat practice area without a BSP. If the mounted game has a real
`sandbox.bsp`, it takes precedence. Use `ent_create monster_zombie 256 0 0`
or `ent_create weapon_shotgun` to place a monster or pickup. Without
coordinates, placement follows your aim. Models still come from the
mounted game. Class files live in `../deerpunk-halflife/gamedir/hl/prefabs`;
restart after editing defaults. Map properties override class defaults.
To add a variant, copy a prefab and set `GameClass.name` to the new
filename stem. Keep `NpcProfile.profile` for the same Lua behavior or
select another profile from `scripts/npc/profiles.lua`. For a weapon or
ammo pickup, `PickupGrant.name` selects the lowercase inventory key from
`scripts/weapons.lua`. Neither variant needs a class-name prefix.

Escape opens the pause menu. Use the mouse or arrows and Enter. Press E
when the use prompt appears, hold it at chargers, and press Space to jump.
Movement is predicted locally and corrected by the server. Use `cl_predict 0`
to compare against the server view. Run by default; hold Shift to walk
and Ctrl to crouch. Health is visible
without a suit. The console command `impulse 101` grants equipment, weapons,
full ammunition, health and armor. After death, press fire, jump or use
after the fall, or wait four seconds to return to the last checkpoint.
With a long jump module and suit, crouch and jump while moving forward.
Swim by looking up or down and moving forward, or hold Space to rise and
Ctrl to dive. Hold Space and swim toward a low ledge to climb out.
Surface within 12 seconds to avoid drowning damage.
Look up or down and move forward to climb a ladder. Use E on an available
ally to toggle following. Walk over a weapon to collect it. Use number
keys or the wheel to switch, mouse buttons to fire, and R to reload.
Press E in a train or turret control zone to take control, and E again
to release it. Use W/S to adjust train speed; aim a turret with the mouse
and fire with the primary button. Repeat a number to cycle within its slot.
Mouse 2 fires the pistol rapidly, launches a rifle grenade, fires both
shotgun barrels, toggles the crossbow scope or rocket guidance, charges the
gauss gun, or fires a straight hornet. Release a charged shot before overload.
Hold mouse 1 to pull a grenade pin; the fuse runs while held. Release to
throw. For remote charges, mouse 1 throws the first charge, mouse 2 adds
more, and mouse 1 detonates them. Aim at a nearby surface to plant a mine.
Impact marks and map decals use `decals.wad` from the game folder.
Keep `r_gbuffer 1` enabled for decals on opaque surfaces.

Use F6 to quicksave and F9 to quickload, or use the pause menu. The main
menu offers Load quicksave when the slot exists. Console `save NAME` and
`load NAME` use named slots (1–32 ASCII letters, digits, `_` or `-`).
Saves live in `../deerpunk-halflife/gamedir/hl/saves` unless `GOLD_SAVE_DIR`
is set. Load with the same mounted maps and game rules. DeerPunk saves
are not GoldSrc `.sav` files. Map-triggered checkpoints remain in memory.
Version 9 saves include dynamically created entities, in-progress weapon
actions, projectiles and pending melee strikes. Older slots and slots made
with different prefabs, NPC scripts or weapon scripts cannot be loaded.

These libraries target DeerPunk, not the native `hl.exe` plugin ABI.

To list the entity classes in a mounted campaign and training maps, run
`cargo run --manifest-path ../deerpunk-halflife/Cargo.toml -p hl-server --example entity_audit -- gamedir/valve`.
Append a map prefix to narrow the report. Classes are grouped by first
appearance. The listed spawn flags come from the maps, not a guarantee
that every flag or game rule is supported.

In either client, `map NAME` starts a fresh session in the mounted maps
folder. Spatial WAVs follow the camera. `room_type -1` selects acoustics
from the map, `room_type 0` disables DSP, and `room_type 1` through
`room_type 28` force a preset. `s_volume` controls overall gain.
Campaign audio triggers look for `media/trackNN.mp3` or `media/trackNN.wav`
in the mounted folder. Otherwise they index the other MP3/WAV files in
filename order starting at track 2. No audio is downloaded.

## Libraries

The format crates have one job — **turn GoldSrc data into engine data**:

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
| `gold-game` | simulation | BSP movers, triggers, player movement and landmark transfers |
| `gold-game-client` | presentation | map scene, camera, effects, WAV playback and titles |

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
- Keep game policy in gamelibs, shared mechanics in `gold-game` and `gold-game-client`, and neither in the format crates.

## Tests

```sh
cargo test                                   # synthetic fixtures only
GOLD_GAMEDIR=/path/to/gamedir cargo test     # + real assets from a gamedir
```

Tests that need real maps, WADs, sprites or models read `GOLD_GAMEDIR` and
skip when it is unset.
