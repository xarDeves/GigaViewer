//! Camera state and zoom/pan math for the image viewport.
//!
//! `zoom` is measured in screen points per full-resolution image pixel. The
//! camera center is stored in full-resolution image coordinates.

use eframe::egui::{Pos2, Rect, pos2};

const FIT_PADDING: f64 = 26.0;
/// Maximum magnification: 16 physical screen pixels per source pixel.
const MAX_MAGNIFICATION: f64 = 16.0;
/// Allow zooming out to half of fit or half of native 1:1, whichever is smaller.
const MIN_ZOOM_FACTOR: f64 = 0.5;
const NATIVE_TOLERANCE: f64 = 0.06;

#[derive(Clone, Debug)]
pub struct Camera {
    pub center: [f64; 2],
    pub zoom: f64,
    pub fit_mode: bool,
    /// Smoothed recent camera movement in screen space (+x = moving right,
    /// +y = moving down), used to order guard-band prefetch tiles.
    pub pan_dir: [f32; 2],
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            center: [0.0, 0.0],
            zoom: 1.0,
            fit_mode: true,
            pan_dir: [0.0, 0.0],
        }
    }
}

impl Camera {
    pub fn fit_zoom(image_w: f64, image_h: f64, rect: Rect) -> f64 {
        let avail_w = (rect.width() as f64 - 2.0 * FIT_PADDING).max(40.0);
        let avail_h = (rect.height() as f64 - 2.0 * FIT_PADDING).max(40.0);
        (avail_w / image_w.max(1.0))
            .min(avail_h / image_h.max(1.0))
            .max(1e-9)
    }

    pub fn native_zoom(ppp: f32) -> f64 {
        1.0 / ppp.max(1e-6) as f64
    }

    pub fn min_zoom(image_w: f64, image_h: f64, rect: Rect, ppp: f32) -> f64 {
        Self::fit_zoom(image_w, image_h, rect)
            .min(Self::native_zoom(ppp))
            .max(1e-9)
            * MIN_ZOOM_FACTOR
    }

    pub fn max_zoom(image_w: f64, image_h: f64, rect: Rect, ppp: f32) -> f64 {
        Self::fit_zoom(image_w, image_h, rect).max(MAX_MAGNIFICATION / ppp.max(1e-6) as f64)
    }

    /// Applies the fit view to the image, resetting pan state.
    pub fn apply_fit(&mut self, image_w: f64, image_h: f64, rect: Rect) {
        self.fit_mode = true;
        self.zoom = Self::fit_zoom(image_w, image_h, rect);
        self.center = [image_w * 0.5, image_h * 0.5];
        self.pan_dir = [0.0, 0.0];
    }

    /// Clamps zoom and center so the viewport stays over the image.
    pub fn clamp(&mut self, image_w: f64, image_h: f64, rect: Rect, ppp: f32) {
        let min_zoom = Self::min_zoom(image_w, image_h, rect, ppp);
        let max_zoom = Self::max_zoom(image_w, image_h, rect, ppp);
        self.zoom = self.zoom.clamp(min_zoom, max_zoom);
        let half_w = rect.width() as f64 * 0.5 / self.zoom;
        let half_h = rect.height() as f64 * 0.5 / self.zoom;
        if half_w * 2.0 >= image_w {
            self.center[0] = image_w * 0.5;
        } else {
            self.center[0] = self.center[0].clamp(half_w, image_w - half_w);
        }
        if half_h * 2.0 >= image_h {
            self.center[1] = image_h * 0.5;
        } else {
            self.center[1] = self.center[1].clamp(half_h, image_h - half_h);
        }
    }

    /// Preserves physical magnification when the window moves to a monitor
    /// with a different pixels-per-point scale. Zoom is stored in points per
    /// image pixel, so a free camera is rescaled by `old_ppp / new_ppp`.
    pub fn rescale_for_ppp(&mut self, old_ppp: f32, new_ppp: f32) {
        if self.fit_mode || old_ppp <= 0.0 || new_ppp <= 0.0 {
            return;
        }
        self.zoom *= old_ppp as f64 / new_ppp as f64;
    }

    /// Re-applies fit mode or clamps a free camera for the current viewport.
    pub fn prepare(&mut self, image_w: f64, image_h: f64, rect: Rect, ppp: f32) {
        if self.fit_mode {
            self.apply_fit(image_w, image_h, rect);
        } else {
            self.clamp(image_w, image_h, rect, ppp);
        }
    }

    pub fn image_to_view(&self, rect: Rect, x: f64, y: f64) -> Pos2 {
        let c = rect.center();
        pos2(
            c.x + ((x - self.center[0]) * self.zoom) as f32,
            c.y + ((y - self.center[1]) * self.zoom) as f32,
        )
    }

    pub fn view_to_image(&self, rect: Rect, p: Pos2) -> [f64; 2] {
        let c = rect.center();
        [
            self.center[0] + (p.x - c.x) as f64 / self.zoom,
            self.center[1] + (p.y - c.y) as f64 / self.zoom,
        ]
    }

    /// True when the image is displayed at approximately native 1:1 size.
    pub fn is_native(&self, ppp: f32) -> bool {
        (self.zoom * ppp as f64 - 1.0).abs() < NATIVE_TOLERANCE
    }

    /// Multiplies zoom by `factor` keeping the image point under `anchor`
    /// fixed. Returns false when the zoom was clamped and did not change.
    pub fn zoom_about(
        &mut self,
        image_w: f64,
        image_h: f64,
        rect: Rect,
        anchor: Pos2,
        factor: f64,
        ppp: f32,
    ) -> bool {
        if !(factor.is_finite() && factor > 0.0) {
            return false;
        }
        let min_zoom = Self::min_zoom(image_w, image_h, rect, ppp);
        let max_zoom = Self::max_zoom(image_w, image_h, rect, ppp);
        let new_zoom = (self.zoom * factor).clamp(min_zoom, max_zoom);
        if (new_zoom - self.zoom).abs() < 1e-12 {
            return false;
        }
        let before = self.view_to_image(rect, anchor);
        self.zoom = new_zoom;
        let c = rect.center();
        self.center[0] = before[0] - (anchor.x - c.x) as f64 / self.zoom;
        self.center[1] = before[1] - (anchor.y - c.y) as f64 / self.zoom;
        self.fit_mode = false;
        self.clamp(image_w, image_h, rect, ppp);
        true
    }

    /// Pans the camera by a screen-space camera movement (e.g. arrow keys).
    pub fn pan_camera_screen(
        &mut self,
        image_w: f64,
        image_h: f64,
        rect: Rect,
        ppp: f32,
        dx_points: f32,
        dy_points: f32,
    ) -> bool {
        let before = self.center;
        self.center[0] += dx_points as f64 / self.zoom;
        self.center[1] += dy_points as f64 / self.zoom;
        self.clamp(image_w, image_h, rect, ppp);
        self.finish_pan(before)
    }

    /// Pans the camera by a content drag delta in screen points.
    pub fn pan_content_screen(
        &mut self,
        image_w: f64,
        image_h: f64,
        rect: Rect,
        ppp: f32,
        drag_x: f32,
        drag_y: f32,
    ) -> bool {
        let before = self.center;
        self.center[0] -= drag_x as f64 / self.zoom;
        self.center[1] -= drag_y as f64 / self.zoom;
        self.clamp(image_w, image_h, rect, ppp);
        self.finish_pan(before)
    }

    fn finish_pan(&mut self, before: [f64; 2]) -> bool {
        let dx = self.center[0] - before[0];
        let dy = self.center[1] - before[1];
        if dx == 0.0 && dy == 0.0 {
            return false;
        }
        self.fit_mode = false;
        self.note_pan((dx * self.zoom) as f32, (dy * self.zoom) as f32);
        true
    }

    fn note_pan(&mut self, dx: f32, dy: f32) {
        let len = (dx * dx + dy * dy).sqrt();
        if len < 1e-4 {
            return;
        }
        let nx = dx / len;
        let ny = dy / len;
        let mut bx = self.pan_dir[0] * 0.35 + nx * 0.65;
        let mut by = self.pan_dir[1] * 0.35 + ny * 0.65;
        let blend_len = (bx * bx + by * by).sqrt();
        if blend_len > 1e-4 {
            bx /= blend_len;
            by /= blend_len;
            if bx.abs() < 0.05 {
                bx = 0.0;
            }
            if by.abs() < 0.05 {
                by = 0.0;
            }
            self.pan_dir = [bx, by];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eframe::egui::vec2;

    fn view_rect() -> Rect {
        Rect::from_min_size(Pos2::ZERO, vec2(1000.0, 600.0))
    }

    #[test]
    fn fit_mode_centers_and_scales_image() {
        let rect = view_rect();
        let mut camera = Camera::default();
        camera.prepare(4000.0, 2000.0, rect, 1.0);
        assert!(camera.fit_mode);
        assert_eq!(camera.center, [2000.0, 1000.0]);
        let expected = ((1000.0_f64 - 52.0) / 4000.0).min((600.0_f64 - 52.0) / 2000.0);
        assert!((camera.zoom - expected).abs() < 1e-9);
        // Image corners map inside the viewport with padding.
        let tl = camera.image_to_view(rect, 0.0, 0.0);
        let br = camera.image_to_view(rect, 4000.0, 2000.0);
        assert!(tl.x >= 25.0 && tl.y >= 25.0 && br.x <= 975.0 && br.y <= 575.0);
    }

    #[test]
    fn zoom_about_keeps_anchor_fixed_and_is_clamped() {
        let rect = view_rect();
        let mut camera = Camera::default();
        camera.prepare(4000.0, 3000.0, rect, 1.0);
        camera.zoom_about(4000.0, 3000.0, rect, rect.center(), 2.0, 1.0);
        let anchor = pos2(300.0, 200.0);
        let before = camera.view_to_image(rect, anchor);
        assert!(camera.zoom_about(4000.0, 3000.0, rect, anchor, 1.5, 1.0));
        let after = camera.view_to_image(rect, anchor);
        assert!((before[0] - after[0]).abs() < 1e-6);
        assert!((before[1] - after[1]).abs() < 1e-6);
        assert!(!camera.fit_mode);
        // Zooming out beyond the minimum clamps and reports no change.
        for _ in 0..200 {
            camera.zoom_about(4000.0, 3000.0, rect, anchor, 0.5, 1.0);
        }
        assert!((camera.zoom - Camera::min_zoom(4000.0, 3000.0, rect, 1.0)).abs() < 1e-9);
        assert!(!camera.zoom_about(4000.0, 3000.0, rect, anchor, 0.5, 1.0));
    }

    #[test]
    fn small_image_can_reach_native_one_to_one() {
        let rect = view_rect();
        let mut camera = Camera::default();
        camera.prepare(100.0, 100.0, rect, 1.5);
        let native = Camera::native_zoom(1.5);
        assert!(camera.zoom > native, "fit zooms small images in");
        assert!(Camera::min_zoom(100.0, 100.0, rect, 1.5) <= native);
        let target_factor = native / camera.zoom;
        assert!(camera.zoom_about(100.0, 100.0, rect, rect.center(), target_factor, 1.5));
        assert!((camera.zoom - native).abs() < 1e-9);
        assert!(camera.is_native(1.5));
    }

    #[test]
    fn panning_at_fit_does_not_leave_fit_mode() {
        let rect = view_rect();
        let mut camera = Camera::default();
        camera.prepare(4000.0, 3000.0, rect, 1.0);
        assert!(!camera.pan_camera_screen(4000.0, 3000.0, rect, 1.0, 100.0, 0.0));
        assert!(camera.fit_mode);
        assert!(!camera.pan_content_screen(4000.0, 3000.0, rect, 1.0, 50.0, 50.0));
        assert!(camera.fit_mode);
    }

    #[test]
    fn ppp_change_preserves_physical_magnification() {
        let rect = view_rect();
        let mut camera = Camera::default();
        camera.prepare(4000.0, 3000.0, rect, 1.0);
        camera.zoom_about(4000.0, 3000.0, rect, rect.center(), 4.0, 1.0);
        let physical = camera.zoom * 1.0;
        camera.rescale_for_ppp(1.0, 2.0);
        assert!((camera.zoom * 2.0 - physical).abs() < 1e-9);
        camera.prepare(4000.0, 3000.0, rect, 2.0);
        assert!((camera.zoom * 2.0 - physical).abs() < 1e-9);
        // Fit mode always recomputes zoom, so it must not be rescaled.
        camera.apply_fit(4000.0, 3000.0, rect);
        let fit = camera.zoom;
        camera.rescale_for_ppp(2.0, 1.0);
        assert_eq!(camera.zoom, fit);
    }

    #[test]
    fn pan_direction_tracks_camera_movement() {
        let rect = view_rect();
        let mut camera = Camera::default();
        camera.prepare(4000.0, 3000.0, rect, 1.0);
        camera.zoom_about(4000.0, 3000.0, rect, rect.center(), 4.0, 1.0);
        assert!(camera.pan_camera_screen(4000.0, 3000.0, rect, 1.0, 100.0, 0.0));
        assert!(camera.pan_dir[0] > 0.9 && camera.pan_dir[1].abs() < 0.1);
        camera.zoom = 8.0;
        // Dragging content right moves the camera left.
        assert!(camera.pan_content_screen(4000.0, 3000.0, rect, 1.0, 100.0, 0.0));
        assert!(camera.pan_dir[0] < 0.1);
    }
}
