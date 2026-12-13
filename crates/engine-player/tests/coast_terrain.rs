//! HL2_DIR-gated integration test: the terrain heightfield safety net
//! at the reported `d2_coast_01` fall-through position.
//!
//! The player fell through the displacement surface at a coast cliff
//! to the old brush floor (z=256). Placed below the terrain surface
//! at that XY, the player must end up on the terrain, never at 256.
//! Skips cleanly when `HL2_DIR` is unset or the map is absent.
use engine_core::collision::{CollisionQuery, Hull, Trace};
use engine_player::{MoveInput, PlayerController};
use engine_world::CollisionWorld;
use glam::Vec3;

/// Adapter exposing `CollisionWorld::terrain_height_at` through the
/// `CollisionQuery::terrain_height` trait the player clamp reads.
/// (Until `engine-world` overrides that trait method itself, a raw
/// `CollisionWorld` reports no terrain height to the controller.)
struct TerrainQueryWorld<'a>(&'a CollisionWorld);

impl CollisionQuery for TerrainQueryWorld<'_> {
    fn sweep(&self, hull: Hull, start: Vec3, end: Vec3) -> Trace {
        self.0.sweep(hull, start, end)
    }
    fn terrain_height(&self, x: f32, y: f32) -> Option<f32> {
        self.0.terrain_height_at(x, y)
    }
}

fn hl2_maps_dir() -> Option<std::path::PathBuf> {
    let root = std::path::PathBuf::from(std::env::var_os("HL2_DIR")?);
    [
        root.join("hl2").join("maps"),
        root.join("maps"),
        root.clone(),
    ]
    .into_iter()
    .find(|cand| cand.is_dir())
}

#[test]
fn coast_player_never_falls_through_terrain() {
    let Some(maps) = hl2_maps_dir() else {
        eprintln!("skipping: HL2_DIR unset");
        return;
    };
    let path = maps.join("d2_coast_01.bsp");
    if !path.exists() {
        eprintln!("skipping: {} not found", path.display());
        return;
    }
    let bytes = std::fs::read(&path).expect("read coast");
    let world = CollisionWorld::from_bytes(&bytes).expect("collision world builds");

    // Reported fall-through XY (`pos=(-9640.69,-173.79,256.03)`).
    let (x, y) = (-9640.69f32, -173.79f32);
    let h = world
        .terrain_height_at(x, y)
        .expect("terrain must cover the F2 point");
    eprintln!("coast terrain height at ({x},{y}) = {h}");
    let world = TerrainQueryWorld(&world);

    // Below the terrain surface, above the old brush floor at z=256.
    let mut player = PlayerController::new(Vec3::new(x, y, 400.0));
    for _ in 0..240 {
        player.step(&MoveInput::default(), 1.0 / 120.0, &world);
    }
    eprintln!(
        "coast final pos={:?} vel={:?} on_ground={}",
        player.state.position, player.state.velocity, player.state.on_ground
    );
    assert!(
        player.state.position.z >= h - 0.05,
        "fell through terrain: final z {} < terrain height {h}",
        player.state.position.z
    );
    assert!(
        player.state.position.z > 300.0,
        "ended near old brush floor z=256: {:?}",
        player.state.position
    );
    assert!(player.state.on_ground, "must end grounded on terrain");
}
