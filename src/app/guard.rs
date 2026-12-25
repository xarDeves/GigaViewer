//! Guard-band tile selection and directional priority ordering.

use eframe::egui::{Rect, vec2};

use crate::app::camera::Camera;
use crate::pyramid::{Pyramid, TILE, TileKey};

const GUARD_MARGIN_X_FRAC: f32 = 0.45;
const GUARD_MARGIN_Y_FRAC: f32 = 0.45;
const GUARD_MARGIN_X_MIN: f32 = 256.0;
const GUARD_MARGIN_X_MAX: f32 = 720.0;
const GUARD_MARGIN_Y_MIN: f32 = 192.0;
const GUARD_MARGIN_Y_MAX: f32 = 560.0;

/// Inclusive range of loaded/visible tiles at one LOD.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileRange {
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
}

impl TileRange {
    pub fn new(x0: u32, y0: u32, x1: u32, y1: u32) -> Self {
        Self { x0, y0, x1, y1 }
    }
}

/// Returns guard-band tiles around `visible` at `display_level`, excluding
/// visible/loaded tiles and ordered by pan direction: tiles ahead of the pan
/// first, then perpendicular neighbors, then trailing tiles.
pub fn compute_guard_tiles(
    pyramid: &Pyramid,
    camera: &Camera,
    rect: Rect,
    display_level: u32,
    visible: TileRange,
    is_loaded: impl Fn(TileKey) -> bool,
) -> Vec<TileKey> {
    let lv = pyramid.level(display_level);
    let margin_x =
        (rect.width() * GUARD_MARGIN_X_FRAC).clamp(GUARD_MARGIN_X_MIN, GUARD_MARGIN_X_MAX);
    let margin_y =
        (rect.height() * GUARD_MARGIN_Y_FRAC).clamp(GUARD_MARGIN_Y_MIN, GUARD_MARGIN_Y_MAX);
    let expanded = rect.expand2(vec2(margin_x, margin_y));
    let tile_scale = (1u64 << display_level.min(63)) as f64;
    let tile_px = TILE as f64 * tile_scale;
    let rect_center = rect.center();
    let x_min = camera.center[0] + (expanded.left() - rect_center.x) as f64 / camera.zoom;
    let x_max = camera.center[0] + (expanded.right() - rect_center.x) as f64 / camera.zoom;
    let y_min = camera.center[1] + (expanded.top() - rect_center.y) as f64 / camera.zoom;
    let y_max = camera.center[1] + (expanded.bottom() - rect_center.y) as f64 / camera.zoom;

    let tx0 = (x_min.max(0.0) / tile_px).floor().max(0.0) as i64;
    let tx1 =
        ((x_max.min(pyramid.width as f64) / tile_px).ceil() as i64 - 1).min(lv.tiles_x as i64 - 1);
    let ty0 = (y_min.max(0.0) / tile_px).floor().max(0.0) as i64;
    let ty1 =
        ((y_max.min(pyramid.height as f64) / tile_px).ceil() as i64 - 1).min(lv.tiles_y as i64 - 1);
    if tx0 > tx1 || ty0 > ty1 {
        return Vec::new();
    }

    let vx0 = visible.x0 as i64;
    let vy0 = visible.y0 as i64;
    let vx1 = visible.x1 as i64;
    let vy1 = visible.y1 as i64;
    let mut items: Vec<(i64, i64, i64, TileKey)> = Vec::new();
    for ty in ty0..=ty1 {
        for tx in tx0..=tx1 {
            if tx >= vx0 && tx <= vx1 && ty >= vy0 && ty <= vy1 {
                continue;
            }
            let key = TileKey::new(display_level, tx as u32, ty as u32);
            if is_loaded(key) {
                continue;
            }
            let ox = if tx < vx0 {
                tx - vx0
            } else if tx > vx1 {
                tx - vx1
            } else {
                0
            };
            let oy = if ty < vy0 {
                ty - vy0
            } else if ty > vy1 {
                ty - vy1
            } else {
                0
            };
            items.push((ox, oy, tx * tx + ty * ty, key));
        }
    }

    let dir_len =
        (camera.pan_dir[0] * camera.pan_dir[0] + camera.pan_dir[1] * camera.pan_dir[1]).sqrt();
    if dir_len > 0.2 {
        let dx = camera.pan_dir[0];
        let dy = camera.pan_dir[1];
        items.sort_by_key(|(ox, oy, _, key)| {
            let fx = *ox as f32;
            let fy = *oy as f32;
            let ahead = fx * dx + fy * dy;
            let lateral = (fx * -dy + fy * dx).abs();
            let ring = ox.abs().max(oy.abs());
            let bucket: i32 = if ahead > 0.25 {
                0 // ahead of the pan
            } else if ahead >= -0.25 {
                1 // sideways
            } else {
                2 // behind
            };
            let ahead_key = -((ahead * 8.0) as i32);
            let lateral_key = (lateral * 8.0) as i32;
            (
                bucket,
                ring,
                lateral_key,
                ahead_key,
                key.level,
                key.tx,
                key.ty,
            )
        });
    } else {
        items.sort_by_key(|(ox, oy, distance, key)| {
            (ox.abs().max(oy.abs()), *distance, key.level, key.tx, key.ty)
        });
    }
    items.into_iter().map(|(_, _, _, key)| key).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use eframe::egui::{Pos2, vec2};

    fn setup() -> (Pyramid, Camera, Rect, TileRange) {
        let pyramid = Pyramid::new(1024, 1024, 93).unwrap();
        let rect = Rect::from_min_size(Pos2::ZERO, vec2(320.0, 320.0));
        let mut camera = Camera::default();
        camera.prepare(1024.0, 1024.0, rect, 1.0);
        camera.zoom = 1.0;
        camera.fit_mode = false;
        // View covers the center four tiles (indices 1..=2); the guard band
        // reaches out to the full 4x4 grid.
        let visible = TileRange::new(1, 1, 2, 2);
        (pyramid, camera, rect, visible)
    }

    #[test]
    fn guard_band_excludes_visible_and_loaded_tiles() {
        let (pyramid, camera, rect, visible) = setup();
        let guard = compute_guard_tiles(&pyramid, &camera, rect, 0, visible, |_| false);
        assert!(!guard.is_empty());
        for key in &guard {
            assert!(
                !(key.tx >= visible.x0
                    && key.tx <= visible.x1
                    && key.ty >= visible.y0
                    && key.ty <= visible.y1),
                "visible tile {key:?} leaked into guard band"
            );
        }
        // 4x4 grid total, 4 visible tiles, 12 guard candidates on the default view.
        assert_eq!(guard.len(), 12);
        let filtered = compute_guard_tiles(&pyramid, &camera, rect, 0, visible, |key| {
            key.tx == 0 && key.ty == 1
        });
        assert_eq!(filtered.len(), guard.len() - 1);
        assert!(!filtered.contains(&TileKey::new(0, 0, 1)));
    }

    #[test]
    fn directional_order_prioritizes_the_leading_side() {
        let (pyramid, mut camera, rect, visible) = setup();
        camera.pan_dir = [1.0, 0.0];
        let guard = compute_guard_tiles(&pyramid, &camera, rect, 0, visible, |_| false);
        let first_right = guard.iter().position(|k| k.tx > visible.x1).unwrap();
        let first_left = guard.iter().position(|k| k.tx < visible.x0).unwrap();
        assert!(first_right < first_left);
        // The nearest tile directly ahead comes first.
        assert_eq!(guard[0], TileKey::new(0, 3, 1));

        // Vertical pan direction prefers the row above/below depending on sign.
        camera.pan_dir = [0.0, -1.0];
        let guard_up = compute_guard_tiles(&pyramid, &camera, rect, 0, visible, |_| false);
        assert_eq!(guard_up[0], TileKey::new(0, 1, 0));
    }

    #[test]
    fn guard_band_is_empty_when_view_covers_whole_image() {
        let pyramid = Pyramid::new(300, 300, 93).unwrap();
        let rect = Rect::from_min_size(Pos2::ZERO, vec2(256.0, 256.0));
        let mut camera = Camera::default();
        camera.prepare(300.0, 300.0, rect, 1.0);
        let guard = compute_guard_tiles(
            &pyramid,
            &camera,
            rect,
            0,
            TileRange::new(0, 0, 1, 1),
            |_| false,
        );
        assert!(guard.is_empty());
    }
}
