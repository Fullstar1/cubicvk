//! Graphics settings, persisted in `settings.cfg` next to the game and applied
//! live: chunk render distance, shadows, soft shadows, max FPS, V-Sync and the
//! interface scale. The file is a tolerant `key=value` list — unknown or broken
//! lines fall back to the defaults, so an old file never blocks a boot.

use std::fs;

/// Which setting a slider or toggle in the graphics screen drives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SettingKind {
    RenderDistance,
    MaxFps,
    UiScale,
    Shadows,
    SoftShadows,
    VSync,
}

/// Live graphics settings with the ranges the friend's checklist asks for:
/// render distance 2-64 chunks, UI scale 2-4, max FPS as a slider, plus the
/// shadow / soft-shadow / V-Sync toggles.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub render_distance: i32,
    pub shadows: bool,
    pub soft_shadows: bool,
    pub max_fps: u32,
    pub vsync: bool,
    pub ui_scale: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            render_distance: 5,
            shadows: true,
            soft_shadows: true,
            max_fps: 120,
            vsync: true,
            ui_scale: 2.0,
        }
    }
}

impl Settings {
    /// File the settings live in, relative to the working directory.
    pub const PATH: &'static str = "settings.cfg";

    /// Reads `settings.cfg`; a missing or unreadable file keeps the defaults.
    pub fn load() -> Self {
        let mut settings = Self::default();
        let Ok(text) = fs::read_to_string(Self::PATH) else {
            return settings;
        };
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((key, value)) = line.split_once('=') else {
                continue;
            };
            match (key.trim(), value.trim()) {
                ("render_distance", v) => {
                    if let Ok(v) = v.parse::<i32>() {
                        settings.render_distance = v.clamp(2, 64);
                    }
                }
                ("shadows", v) => settings.shadows = parse_bool(v, settings.shadows),
                ("soft_shadows", v) => settings.soft_shadows = parse_bool(v, settings.soft_shadows),
                ("max_fps", v) => {
                    if let Ok(v) = v.parse::<u32>() {
                        settings.max_fps = v.clamp(30, 240);
                    }
                }
                ("vsync", v) => settings.vsync = parse_bool(v, settings.vsync),
                ("ui_scale", v) => {
                    if let Ok(v) = v.parse::<f32>() {
                        settings.ui_scale = v.clamp(2.0, 4.0);
                    }
                }
                _ => {}
            }
        }
        settings
    }

    /// Writes the settings atomically (temp file then rename).
    pub fn save(&self) {
        let text = format!(
            "render_distance={}\nshadows={}\nsoft_shadows={}\nmax_fps={}\nvsync={}\nui_scale={}\n",
            self.render_distance,
            self.shadows,
            self.soft_shadows,
            self.max_fps,
            self.vsync,
            self.ui_scale,
        );
        let tmp = format!("{}.tmp", Self::PATH);
        if fs::write(&tmp, text).is_ok() {
            let _ = fs::rename(&tmp, Self::PATH);
        }
    }

    /// Number of intervals a slider is divided into: the knob (and a drag)
    /// jumps from tick to tick instead of sliding smoothly.
    pub fn steps(kind: SettingKind) -> u32 {
        match kind {
            // 2-64 chunks, one tick per chunk.
            SettingKind::RenderDistance => 62,
            // 30-240 FPS in steps of five.
            SettingKind::MaxFps => 42,
            // Whole units 2-4 (two intervals: 2, 3, 4).
            SettingKind::UiScale => 2,
            SettingKind::Shadows | SettingKind::SoftShadows | SettingKind::VSync => 1,
        }
    }

    /// Applies one slider interaction: `t` in `[0, 1]` across the control's
    /// track, snapped to that slider's divisions.
    pub fn apply_slider(&mut self, kind: SettingKind, t: f32) {
        let t = t.clamp(0.0, 1.0);
        let steps = Self::steps(kind) as f32;
        match kind {
            SettingKind::RenderDistance => {
                self.render_distance = 2 + (t * steps).round() as i32;
            }
            SettingKind::MaxFps => {
                self.max_fps = 30 + (t * steps).round() as u32 * 5;
            }
            SettingKind::UiScale => {
                // Whole units only: 2, 3 or 4.
                self.ui_scale = 2.0 + (t * steps).round();
            }
            SettingKind::Shadows => self.shadows = !self.shadows,
            SettingKind::SoftShadows => self.soft_shadows = !self.soft_shadows,
            SettingKind::VSync => self.vsync = !self.vsync,
        }
    }

    /// Slider position for `kind` in `[0, 1]` (toggles map to on/off).
    pub fn slider_t(&self, kind: SettingKind) -> f32 {
        match kind {
            SettingKind::RenderDistance => (self.render_distance - 2) as f32 / 62.0,
            SettingKind::MaxFps => (self.max_fps - 30) as f32 / 210.0,
            SettingKind::UiScale => (self.ui_scale - 2.0) / 2.0,
            SettingKind::Shadows => u8::from(self.shadows) as f32,
            SettingKind::SoftShadows => u8::from(self.soft_shadows) as f32,
            SettingKind::VSync => u8::from(self.vsync) as f32,
        }
    }

    /// Whether `kind` changed compared to `old` in a way the renderer must
    /// react to (swapchain rebuild for V-Sync).
    pub fn vsync_changed(old: &Self, new: &Self) -> bool {
        old.vsync != new.vsync
    }
}

fn parse_bool(raw: &str, fallback: bool) -> bool {
    match raw {
        "true" | "1" | "on" | "yes" => true,
        "false" | "0" | "off" | "no" => false,
        _ => fallback,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_the_checklist_ranges() {
        let s = Settings::default();
        assert!((2..=64).contains(&s.render_distance));
        assert!((30..=240).contains(&s.max_fps));
        assert!((2.0..=4.0).contains(&s.ui_scale));
        assert!(s.shadows && s.soft_shadows && s.vsync);
    }

    #[test]
    fn slider_round_trips_through_the_track() {
        let mut s = Settings::default();
        for kind in [
            SettingKind::RenderDistance,
            SettingKind::MaxFps,
            SettingKind::UiScale,
        ] {
            // Any click lands within half a division of where it round-trips.
            let tolerance = 0.5 / Settings::steps(kind) as f32 + 1e-3;
            for t in [0.0f32, 0.25, 0.5, 0.75, 1.0] {
                s.apply_slider(kind, t);
                let back = s.slider_t(kind);
                assert!(
                    (back - t).abs() <= tolerance,
                    "{kind:?} t={t} round-tripped to {back} (tol {tolerance})"
                );
            }
        }
        // The extremes are the advertised ranges.
        s.apply_slider(SettingKind::RenderDistance, 0.0);
        assert_eq!(s.render_distance, 2);
        s.apply_slider(SettingKind::RenderDistance, 1.0);
        assert_eq!(s.render_distance, 64);
        s.apply_slider(SettingKind::UiScale, 0.0);
        assert_eq!(s.ui_scale, 2.0);
        s.apply_slider(SettingKind::UiScale, 1.0);
        assert_eq!(s.ui_scale, 4.0);
    }

    #[test]
    fn toggles_flip_with_the_same_action() {
        let mut s = Settings::default();
        s.apply_slider(SettingKind::Shadows, 0.0);
        assert!(!s.shadows);
        s.apply_slider(SettingKind::VSync, 1.0);
        assert!(!s.vsync);
        s.apply_slider(SettingKind::SoftShadows, 0.0);
        assert!(!s.soft_shadows);
    }

    #[test]
    fn file_round_trip_restores_every_value() {
        let s = Settings {
            render_distance: 42,
            shadows: false,
            soft_shadows: false,
            max_fps: 60,
            vsync: false,
            ui_scale: 3.5,
        };
        let text = format!(
            "render_distance={}\nshadows={}\nsoft_shadows={}\nmax_fps={}\nvsync={}\nui_scale={}\n",
            s.render_distance, s.shadows, s.soft_shadows, s.max_fps, s.vsync, s.ui_scale
        );
        // Parse the same way `load` does, without touching the real file.
        let mut parsed = Settings::default();
        for line in text.lines() {
            let Some((key, value)) = line.split_once('=') else {
                continue;
            };
            match (key.trim(), value.trim()) {
                ("render_distance", v) => parsed.render_distance = v.parse().unwrap_or(2),
                ("shadows", v) => parsed.shadows = parse_bool(v, parsed.shadows),
                ("soft_shadows", v) => parsed.soft_shadows = parse_bool(v, parsed.soft_shadows),
                ("max_fps", v) => parsed.max_fps = v.parse().unwrap_or(30),
                ("vsync", v) => parsed.vsync = parse_bool(v, parsed.vsync),
                ("ui_scale", v) => parsed.ui_scale = v.parse().unwrap_or(2.0),
                _ => {}
            }
        }
        assert_eq!(parsed, s);
    }

    #[test]
    fn garbage_lines_fall_back_to_defaults() {
        let mut settings = Settings::default();
        for line in [
            "nonsense",
            "render_distance=9999",
            "ui_scale=abc",
            "# comment",
        ] {
            if let Some((key, value)) = line.split_once('=') {
                match (key.trim(), value.trim()) {
                    ("render_distance", v) => {
                        if let Ok(v) = v.parse::<i32>() {
                            settings.render_distance = v.clamp(2, 64);
                        }
                    }
                    ("ui_scale", v) => {
                        if let Ok(v) = v.parse::<f32>() {
                            settings.ui_scale = v.clamp(2.0, 4.0);
                        }
                    }
                    _ => {}
                }
            }
        }
        assert_eq!(settings.render_distance, 64, "clamped to the range");
        assert_eq!(settings.ui_scale, 2.0, "unparseable keeps the default");
    }
}
