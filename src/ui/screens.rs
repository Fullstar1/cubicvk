//! Game screens: every menu, panel and HUD layout the game ships, built on
//! the [`Painter`](super::Painter) widgets. Phase two of the interface
//! library adds mod-defined screens next to these.

use super::*;
use crate::net::LanState;
#[cfg(test)]
use crate::prototype::BlockShape;
use crate::world::chunk::world_to_chunk;
use crate::world::shape::representative_data;

/// The same build produces both GPU vertices and hit-test targets, so mouse actions and
/// render layout cannot drift apart on resize or high-DPI displays.
pub fn build_ui(
    physical_width: u32,
    physical_height: u32,
    // Window scale, kept for call-site stability; the interface size itself
    // follows `Settings::ui_scale` (2-4) so the slider owns it.
    _scale_factor: f32,
    hover: Option<(f32, f32)>,
    model: &UiModel<'_>,
) -> UiFrame {
    let mut painter = Painter::new(
        physical_width,
        physical_height,
        model.settings.ui_scale,
        hover,
    );
    painter.ui_layers = model.ui_layers;
    if painter.width < 280.0 || painter.height < 180.0 {
        return painter.frame;
    }

    // The main-menu panorama runs without the gameplay HUD.
    let hub = model.screen == UiScreen::MainMenu;
    if !hub {
        let chunk = world_to_chunk(model.player.pos.floor().as_ivec3());
        painter.rect(12.0, 12.0, 254.0_f32.min(painter.width - 24.0), 59.0, PANEL);
        painter.rect(12.0, 12.0, 3.0, 59.0, ORANGE);
        painter.text(24.0, 20.0, "FACET", 2.0, INK);
        painter.text(156.0, 22.0, &format!("{} FPS", model.fps), 1.3, GREEN);
        painter.text(
            24.0,
            42.0,
            &format!(
                "XYZ {:.1} {:.1} {:.1}",
                model.player.pos.x, model.player.pos.y, model.player.pos.z
            ),
            1.2,
            MUTED,
        );
        painter.text(
            24.0,
            57.0,
            &format!(
                "CHUNK {} {} {}  |  {} GPU",
                chunk.x, chunk.y, chunk.z, model.gpu_chunks
            ),
            1.0,
            MUTED,
        );

        if painter.width > 630.0 {
            let label = if model.show_grid {
                "G GRID ON"
            } else {
                "G GRID"
            };
            let right = painter.width - 166.0;
            painter.rect(right - 8.0, 12.0, 162.0, 29.0, PANEL);
            painter.text(
                right,
                19.0,
                label,
                1.35,
                if model.show_grid { GREEN } else { MUTED },
            );
            painter.text(right + 100.0, 19.0, "F1", 1.35, ORANGE);
            painter.frame.buttons.push(Button {
                rect: Rect {
                    x: right - 8.0,
                    y: 12.0,
                    w: 85.0,
                    h: 29.0,
                },
                action: UiAction::ToggleGrid,
                slider: None,
            });
            if model.player.flying {
                painter.rect(right - 8.0, 47.0, 72.0, 22.0, [0.08, 0.29, 0.31, 0.84]);
                painter.text(right, 50.0, "FLYING", 1.15, GREEN);
            }
        }
    }

    if model.screen == UiScreen::Playing {
        let cx = painter.width * 0.5;
        let cy = painter.height * 0.5;
        painter.rect(cx - 1.0, cy - 9.0, 2.0, 18.0, [0.08, 0.12, 0.17, 0.85]);
        painter.rect(cx - 9.0, cy - 1.0, 18.0, 2.0, [0.08, 0.12, 0.17, 0.85]);
        painter.rect(cx - 1.0, cy - 7.0, 2.0, 14.0, INK);
        painter.rect(cx - 7.0, cy - 1.0, 14.0, 2.0, INK);
    }

    let hotbar = &model.registry.hotbar;
    if !hub {
        let page = model.player.selected_slot / 9;
        let visible = hotbar.len().saturating_sub(page * 9).min(9);
        let slot = if painter.width < 660.0 { 37.0 } else { 46.0 };
        let gap = 4.0;
        let width = visible as f32 * (slot + gap) + 14.0;
        let hx = (painter.width - width) * 0.5;
        let hy = painter.height - slot - 24.0;
        painter.rect(hx, hy - 7.0, width, slot + 14.0, PANEL);
        for offset in 0..visible {
            let idx = page * 9 + offset;
            let id = hotbar[idx];
            let proto = model.registry.get(id);
            let rect = Rect {
                x: hx + 7.0 + offset as f32 * (slot + gap),
                y: hy,
                w: slot,
                h: slot,
            };
            let active = model.player.selected_slot == idx;
            painter.rect(
                rect.x,
                rect.y,
                rect.w,
                rect.h,
                if active {
                    [0.24, 0.19, 0.16, 0.97]
                } else {
                    [0.10, 0.16, 0.22, 0.85]
                },
            );
            painter.outline(
                rect,
                if active { 2.0 } else { 1.0 },
                if active {
                    ORANGE
                } else {
                    [0.24, 0.34, 0.41, 0.83]
                },
            );
            painter.block_icon(
                rect.x + slot / 2.0,
                rect.y + slot / 2.0 + 3.0,
                proto.layers,
                proto.transparent,
                proto.shape,
                representative_data(proto.shape),
            );
            painter.text(
                rect.x + 4.0,
                rect.y + 3.0,
                &(offset + 1).to_string(),
                1.0,
                if active { ORANGE } else { MUTED },
            );
            painter.frame.buttons.push(Button {
                rect,
                action: UiAction::SelectSlot(idx),
                slider: None,
            });
        }

        let selected = model
            .registry
            .get(model.player.selected_block(model.registry));
        let selection = if hotbar.len() > 9 {
            format!(
                "{}  |  PAGE {}/{}  SCROLL",
                selected.name,
                page + 1,
                hotbar.len().div_ceil(9)
            )
        } else {
            selected.name.clone()
        };
        painter.center_text(painter.width * 0.5, hy - 45.0, &selected.key, 1.0, MUTED);
        painter.center_text(painter.width * 0.5, hy - 30.0, &selection, 1.7, INK);
    }

    if let Some(hit) = model.target {
        let name = &model.registry.get(hit.block_id).name;
        painter.center_text(
            painter.width * 0.5,
            painter.height * 0.5 + 22.0,
            name,
            1.4,
            INK,
        );
    }

    for (x, y, name) in &model.nametags {
        painter.center_text(*x, *y, name, 1.3, INK);
    }

    if model.screen != UiScreen::Playing {
        let body_h = match (&model.screen, &model.lan.state) {
            (UiScreen::MainMenu, _) => 300.0,
            (UiScreen::Paused, LanState::Playing { .. }) => 320.0,
            (UiScreen::Paused, _) => 380.0,
            (UiScreen::Host, _) => 300.0,
            (UiScreen::Join, LanState::Joining { .. }) => 420.0,
            (UiScreen::Settings, _) => 670.0,
            (UiScreen::Worlds, _) => 460.0,
            (UiScreen::Mods, _) => 350.0,
            _ => 0.0,
        };
        let subtitle = match (&model.screen, &model.lan.state) {
            (UiScreen::MainMenu, _) => "SINGLEPLAYER / JOIN A FRIEND",
            (UiScreen::Host, _) => "LAN SERVER / START OR STOP THE LOCAL WORLD",
            (UiScreen::Join, LanState::Joining { .. }) => "BROWSE LAN OR ENTER AN IP ADDRESS",
            (UiScreen::Settings, _) => "SETTINGS / GRAPHICS AND CONTROLS",
            (UiScreen::Paused, LanState::Playing { .. }) => "PAUSED / CONNECTED AS CLIENT",
            (UiScreen::Paused, _) => "PAUSED / WORLD SIMULATION STOPPED",
            (UiScreen::Mods, _) => "DATA-STAGE PROTOTYPES / RESTART TO RELOAD",
            (UiScreen::Worlds, _) => "WORLDS / ONE SAVE PER SLOT",
            _ => "",
        };
        let (x, y, w) = painter.modal_base("FACET", subtitle, body_h);
        let pad = 27.0;
        let bw = (w - pad * 2.0 - 10.0) * 0.5;
        let button_rect = |col: usize, row_y: f32| Rect {
            x: x + pad + col as f32 * (bw + 10.0),
            y: row_y,
            w: bw,
            h: 40.0,
        };

        match (&model.screen, &model.lan.state) {
            (UiScreen::MainMenu, _) => {
                if model.lan.status.is_empty() {
                    painter.text(
                        x + pad,
                        y + 89.0,
                        &format!("{} CUBES LOADED", model.chunk_count),
                        1.5,
                        MUTED,
                    );
                    painter.text(
                        x + pad,
                        y + 112.0,
                        &format!(
                            "{} MODS / {} BLOCKS",
                            model.registry.mods.len(),
                            hotbar.len()
                        ),
                        1.5,
                        MUTED,
                    );
                } else {
                    // Kick / disconnect reasons land here as wrapped lines.
                    painter.text_wrapped(
                        x + pad,
                        y + 89.0,
                        &model.lan.status,
                        1.35,
                        ORANGE,
                        w - pad * 2.0,
                        2,
                    );
                }
                painter.button(
                    button_rect(0, y + 150.0),
                    "SINGLEPLAYER",
                    UiAction::Singleplayer,
                    true,
                );
                painter.button(
                    button_rect(1, y + 150.0),
                    "JOIN FRIEND",
                    UiAction::Join,
                    false,
                );
                painter.button(
                    Rect {
                        x: x + pad,
                        y: y + 198.0,
                        w: w - pad * 2.0,
                        h: 40.0,
                    },
                    "SETTINGS",
                    UiAction::OpenSettings,
                    false,
                );
                painter.button(
                    Rect {
                        x: x + pad,
                        y: y + 246.0,
                        w: w - pad * 2.0,
                        h: 40.0,
                    },
                    "QUIT GAME",
                    UiAction::Quit,
                    false,
                );
            }
            (UiScreen::Paused, LanState::Playing { .. }) => {
                painter.text_wrapped(
                    x + pad,
                    y + 84.0,
                    &model.lan.status,
                    1.5,
                    MUTED,
                    w - pad * 2.0,
                    2,
                );
                painter.button(button_rect(0, y + 130.0), "RESUME", UiAction::Resume, true);
                painter.button(button_rect(1, y + 130.0), "MODS", UiAction::Mods, false);
                painter.button(
                    Rect {
                        x: x + pad,
                        y: y + 178.0,
                        w: w - pad * 2.0,
                        h: 40.0,
                    },
                    "SETTINGS",
                    UiAction::OpenSettings,
                    false,
                );
                painter.button(
                    Rect {
                        x: x + pad,
                        y: y + 226.0,
                        w: w - pad * 2.0,
                        h: 40.0,
                    },
                    "EXIT WORLD",
                    UiAction::ExitWorld,
                    false,
                );
                painter.center_text(x + w * 0.5, y + 278.0, "ESC TO RESUME", 1.1, MUTED);
            }
            (UiScreen::Paused, LanState::None) | (UiScreen::Paused, LanState::Hosting { .. }) => {
                painter.text(
                    x + pad,
                    y + 89.0,
                    &format!("{} CUBES LOADED", model.chunk_count),
                    1.5,
                    MUTED,
                );
                painter.text(
                    x + pad,
                    y + 112.0,
                    &format!(
                        "{} MODS / {} BLOCKS",
                        model.registry.mods.len(),
                        hotbar.len()
                    ),
                    1.5,
                    MUTED,
                );
                painter.button(button_rect(0, y + 150.0), "RESUME", UiAction::Resume, true);
                painter.button(button_rect(1, y + 150.0), "HOST", UiAction::OpenHost, false);
                painter.button(button_rect(0, y + 198.0), "JOIN", UiAction::Join, false);
                painter.button(
                    button_rect(1, y + 198.0),
                    "RESET FLAT",
                    UiAction::Reset,
                    false,
                );
                painter.button(button_rect(0, y + 246.0), "MODS", UiAction::Mods, false);
                painter.button(
                    button_rect(1, y + 246.0),
                    "SETTINGS",
                    UiAction::OpenSettings,
                    false,
                );
                painter.button(
                    button_rect(0, y + 294.0),
                    "EXIT WORLD",
                    UiAction::ExitWorld,
                    false,
                );
                painter.button(
                    button_rect(1, y + 294.0),
                    "QUIT GAME",
                    UiAction::Quit,
                    false,
                );
                painter.center_text(x + w * 0.5, y + 346.0, "ESC TO RESUME", 1.1, MUTED);
            }
            (UiScreen::Host, _) => {
                painter.text_wrapped(
                    x + pad,
                    y + 84.0,
                    &model.lan.status,
                    1.5,
                    MUTED,
                    w - pad * 2.0,
                    2,
                );
                let names = model.lan.player_names();
                let players = format!("Players ({}): {}", names.len(), names.join(", "));
                painter.text_wrapped(x + pad, y + 132.0, &players, 1.35, INK, w - pad * 2.0, 2);
                // One tab, one server switch: start when stopped, stop when live.
                if model.lan.is_hosting() {
                    painter.button(
                        button_rect(0, y + 196.0),
                        "STOP HOSTING",
                        UiAction::StopHost,
                        false,
                    );
                } else {
                    painter.button(
                        button_rect(0, y + 196.0),
                        "START SERVER",
                        UiAction::Host,
                        true,
                    );
                }
                painter.button(
                    button_rect(1, y + 196.0),
                    "RESUME GAME",
                    UiAction::Resume,
                    true,
                );
                painter.button(
                    Rect {
                        x: x + pad,
                        y: y + 244.0,
                        w: w - pad * 2.0,
                        h: 36.0,
                    },
                    "BACK",
                    UiAction::Back,
                    false,
                );
            }
            (
                UiScreen::Join,
                LanState::Joining {
                    servers,
                    selected,
                    manual_ip,
                    error,
                    ..
                },
            ) => {
                if let Some(err) = error {
                    painter.text_wrapped(x + pad, y + 80.0, err, 1.3, ORANGE, w - pad * 2.0, 2);
                } else {
                    painter.text_wrapped(
                        x + pad,
                        y + 80.0,
                        &model.lan.status,
                        1.3,
                        MUTED,
                        w - pad * 2.0,
                        2,
                    );
                }
                painter.text(x + pad, y + 112.0, "DISCOVERED SERVERS", 1.2, MUTED);
                for (index, server) in servers.iter().enumerate().take(6) {
                    let ly = y + 134.0 + index as f32 * 18.0;
                    let row = Rect {
                        x: x + pad,
                        y: ly - 2.0,
                        w: w - pad * 2.0,
                        h: 16.0,
                    };
                    let hovered = painter.hover.is_some_and(|(hx, hy)| row.contains(hx, hy));
                    if hovered {
                        painter.rect(row.x, row.y, row.w, row.h, [0.19, 0.29, 0.40, 0.98]);
                    } else if Some(index) == *selected {
                        painter.rect(row.x, row.y, row.w, row.h, [0.12, 0.18, 0.25, 0.96]);
                    }
                    painter.text(
                        x + pad,
                        ly,
                        &format!("{}  @  {}", server.name, server.addr),
                        1.2,
                        INK,
                    );
                    painter.frame.buttons.push(Button {
                        rect: row,
                        action: UiAction::SelectServer(index),
                        slider: None,
                    });
                }
                if servers.is_empty() {
                    painter.text(x + pad, y + 134.0, "none found — press SCAN", 1.2, MUTED);
                }
                painter.text(x + pad, y + 246.0, "MANUAL IP", 1.2, MUTED);
                let field = Rect {
                    x: x + pad,
                    y: y + 262.0,
                    w: (w - pad * 2.0).min(260.0),
                    h: 22.0,
                };
                painter.rect(field.x, field.y, field.w, field.h, [0.09, 0.14, 0.20, 0.96]);
                painter.outline(field, 1.0, [0.19, 0.30, 0.40, 0.93]);
                painter.text(field.x + 6.0, field.y + 3.0, manual_ip, 1.4, INK);
                painter.text(
                    field.x + 6.0 + manual_ip.len() as f32 * 11.2,
                    field.y + 3.0,
                    "_",
                    1.4,
                    INK,
                );
                painter.button(button_rect(0, y + 296.0), "SCAN", UiAction::Scan, false);
                painter.button(
                    button_rect(1, y + 296.0),
                    "CONNECT",
                    UiAction::Connect,
                    true,
                );
                painter.button(
                    Rect {
                        x: x + pad,
                        y: y + 340.0,
                        w: w - pad * 2.0,
                        h: 36.0,
                    },
                    "BACK",
                    UiAction::Back,
                    false,
                );
            }
            (UiScreen::Settings, _) => {
                use crate::settings::SettingKind;
                let control_w = 150.0;
                let control_x = x + w - pad - control_w;
                let dist_track = Rect {
                    x: control_x,
                    y: y + 96.0,
                    w: control_w,
                    h: 24.0,
                };
                painter.text(x + pad, y + 101.0, "RENDER DISTANCE", 1.35, MUTED);
                let dist_value = format!("{} CHUNKS", model.settings.render_distance);
                painter.text(control_x - 96.0, y + 101.0, &dist_value, 1.35, INK);
                let dist_t = model.settings.slider_t(SettingKind::RenderDistance);
                painter.slider(dist_track, SettingKind::RenderDistance, dist_t);
                let fps_track = Rect {
                    x: control_x,
                    y: y + 140.0,
                    w: control_w,
                    h: 24.0,
                };
                painter.text(x + pad, y + 145.0, "MAX FPS", 1.35, MUTED);
                let fps_value = format!("{} FPS", model.settings.max_fps);
                painter.text(control_x - 96.0, y + 145.0, &fps_value, 1.35, INK);
                let fps_t = model.settings.slider_t(SettingKind::MaxFps);
                painter.slider(fps_track, SettingKind::MaxFps, fps_t);
                let scale_track = Rect {
                    x: control_x,
                    y: y + 184.0,
                    w: control_w,
                    h: 24.0,
                };
                painter.text(x + pad, y + 189.0, "UI SCALE", 1.35, MUTED);
                let scale_value = format!("{:.0}X", model.settings.ui_scale);
                painter.text(control_x - 96.0, y + 189.0, &scale_value, 1.35, INK);
                let scale_t = model.settings.slider_t(SettingKind::UiScale);
                painter.slider(scale_track, SettingKind::UiScale, scale_t);
                // Three shadow stops on one track: none / simple / soft.
                let quality_track = Rect {
                    x: control_x,
                    y: y + 234.0,
                    w: control_w,
                    h: 24.0,
                };
                painter.text(x + pad, y + 239.0, "SHADOWS", 1.35, MUTED);
                let quality_label = match model.settings.shadow_quality {
                    0 => "OFF",
                    1 => "SIMPLE",
                    _ => "SOFT",
                };
                painter.text(control_x - 96.0, y + 239.0, quality_label, 1.35, INK);
                let quality_t = model.settings.slider_t(SettingKind::ShadowQuality);
                painter.slider(quality_track, SettingKind::ShadowQuality, quality_t);
                let vsync_btn = Rect {
                    x: control_x + control_w - 90.0,
                    y: y + 278.0,
                    w: 90.0,
                    h: 32.0,
                };
                painter.text(x + pad, y + 287.0, "V-SYNC", 1.35, MUTED);
                let vsync_label = if model.settings.vsync { "ON" } else { "OFF" };
                painter.button(
                    vsync_btn,
                    vsync_label,
                    UiAction::Setting(SettingKind::VSync),
                    model.settings.vsync,
                );
                // The controls reference shares the unified settings screen.
                let rows = [
                    ("MOVE", "W A S D"),
                    ("LOOK", "MOUSE"),
                    ("BREAK / PLACE", "LEFT / RIGHT OR E"),
                    ("PICK BLOCK", "MIDDLE OR Q"),
                    ("HOTBAR", "1-9 / SCROLL"),
                    ("JUMP / FLY", "SPACE / F"),
                    ("CROUCH / SPRINT", "SHIFT / CTRL"),
                    ("CHUNK GRID", "G"),
                    ("MODS", "F2"),
                    ("PAUSE / RESUME", "ESC"),
                ];
                painter.text(x + pad, y + 378.0, "CONTROLS", 1.4, MUTED);
                for (index, (key, value)) in rows.iter().enumerate() {
                    let ly = y + 404.0 + index as f32 * 21.0;
                    painter.text(x + pad, ly, key, 1.15, MUTED);
                    painter.text(x + pad + 168.0, ly, value, 1.15, INK);
                }
                let back = Rect {
                    x: x + pad,
                    y: y + 616.0,
                    w: w - pad * 2.0,
                    h: 36.0,
                };
                painter.button(back, "BACK", UiAction::Back, false);
            }
            (UiScreen::Worlds, _) => {
                for (index, (label, has_save)) in model.world_slots.iter().enumerate() {
                    let row_y = y + 84.0 + index as f32 * 44.0;
                    let delete_w = if *has_save { 74.0 } else { 0.0 };
                    let slot_w = w - pad * 2.0 - if *has_save { delete_w + 8.0 } else { 0.0 };
                    painter.button(
                        Rect {
                            x: x + pad,
                            y: row_y,
                            w: slot_w,
                            h: 38.0,
                        },
                        &format!("SLOT {} - {}", index + 1, label),
                        UiAction::WorldSlot(index as u8),
                        false,
                    );
                    if *has_save {
                        let confirm = model.delete_pending == Some(index as u8);
                        painter.button(
                            Rect {
                                x: x + pad + slot_w + 8.0,
                                y: row_y,
                                w: delete_w,
                                h: 38.0,
                            },
                            if confirm { "SURE?" } else { "DELETE" },
                            UiAction::DeleteSlot(index as u8),
                            confirm,
                        );
                    }
                }
                painter.button(
                    Rect {
                        x: x + pad,
                        y: y + 406.0,
                        w: w - pad * 2.0,
                        h: 36.0,
                    },
                    "BACK",
                    UiAction::Back,
                    false,
                );
            }
            (UiScreen::Mods, _) => {
                if model.registry.mods.is_empty() {
                    painter.text(x + pad, y + 94.0, "NO MODS LOADED", 1.6, INK);
                    painter.text(
                        x + pad,
                        y + 122.0,
                        "ADD MOD FOLDERS NEXT TO THE GAME",
                        1.2,
                        MUTED,
                    );
                } else {
                    for (index, manifest) in model.registry.mods.iter().take(6).enumerate() {
                        let ly = y + 86.0 + index as f32 * 31.0;
                        painter.rect(x + pad, ly, 4.0, 22.0, GREEN);
                        painter.text(x + pad + 13.0, ly + 1.0, &manifest.title, 1.55, INK);
                        painter.text(
                            x + pad + 13.0,
                            ly + 15.0,
                            &format!(
                                "{}  V{}  {} BLOCKS",
                                manifest.id, manifest.version, manifest.block_count
                            ),
                            1.0,
                            MUTED,
                        );
                    }
                    if model.registry.mods.len() > 6 {
                        painter.text(
                            x + pad,
                            y + 275.0,
                            "MORE MODS LOADED; SEE GAME LOG",
                            1.1,
                            MUTED,
                        );
                    }
                }
                painter.button(button_rect(0, y + 284.0), "BACK", UiAction::Back, false);
                painter.button(button_rect(1, y + 284.0), "RESUME", UiAction::Resume, true);
                painter.center_text(
                    x + w * 0.5,
                    y + 330.0,
                    "MODS LOAD AT GAME START",
                    1.0,
                    MUTED,
                );
            }
            // Paused while joining and Join without a live browser fall here.
            (UiScreen::Paused, _) | (UiScreen::Join, _) => {}
            (UiScreen::Playing, _) => {}
        }
    }

    // Version stamp in the bottom-left corner of every screen.
    let version_size = 1.15;
    painter.text(
        12.0,
        painter.height - version_size * 12.0 - 8.0,
        model.version,
        version_size,
        MUTED,
    );

    painter.frame
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prototype::BlockRegistry;

    fn test_frame(screen: UiScreen) -> UiFrame {
        let registry = BlockRegistry::builtin();
        let player = Player::new();
        build_ui(
            1280,
            720,
            1.0,
            None,
            &UiModel {
                screen,
                version: "test",
                player: &player,
                registry: &registry,
                target: None,
                fps: 120,
                chunk_count: 300,
                gpu_chunks: 96,
                show_grid: false,
                lan: &LanSession::none(),
                settings: &crate::settings::Settings::default(),
                ui_layers: None,
                nametags: Vec::new(),
                world_slots: Default::default(),
                delete_pending: None,
            },
        )
    }

    #[test]
    fn pause_buttons_are_clickable_and_game_stays_visible_under_hud() {
        let frame = test_frame(UiScreen::Paused);
        assert!(!frame.vertices.is_empty());
        assert!(frame.vertices.len().is_multiple_of(6));
        assert!(frame.buttons.iter().any(|b| b.action == UiAction::Quit));
        let resume = frame
            .buttons
            .iter()
            .find(|b| b.action == UiAction::Resume)
            .unwrap();
        assert_eq!(
            frame.action_at(
                (resume.rect.x + 5.0) * frame.scale,
                (resume.rect.y + 5.0) * frame.scale
            ),
            Some(UiAction::Resume)
        );
    }

    #[test]
    fn main_menu_offers_singleplayer_join_and_quit() {
        let frame = test_frame(UiScreen::MainMenu);
        let has = |action: UiAction| frame.buttons.iter().any(|b| b.action == action);
        assert!(has(UiAction::Singleplayer), "singleplayer entry");
        assert!(has(UiAction::Join), "join a friend");
        assert!(has(UiAction::Quit), "quit the game");
        assert!(has(UiAction::OpenSettings), "the unified settings entry");
        assert!(!has(UiAction::ExitWorld), "no world to exit from the hub");
    }

    #[test]
    fn world_menu_lists_seven_slots() {
        let frame = test_frame(UiScreen::Worlds);
        let slots: Vec<_> = frame
            .buttons
            .iter()
            .filter(|b| matches!(b.action, UiAction::WorldSlot(_)))
            .collect();
        assert_eq!(slots.len(), 7, "one button per save slot");
        assert!(frame.buttons.iter().any(|b| b.action == UiAction::Back));
    }

    #[test]
    fn delete_buttons_only_appear_for_slots_that_exist() {
        let registry = BlockRegistry::builtin();
        let player = Player::new();
        let frame = build_ui(
            1280,
            720,
            1.0,
            None,
            &UiModel {
                screen: UiScreen::Worlds,
                version: "test",
                player: &player,
                registry: &registry,
                target: None,
                fps: 120,
                chunk_count: 300,
                gpu_chunks: 96,
                show_grid: false,
                lan: &LanSession::none(),
                settings: &crate::settings::Settings::default(),
                ui_layers: None,
                nametags: Vec::new(),
                // Only the first three slots hold a save.
                world_slots: std::array::from_fn(|i| (format!("WORLD {i}"), i < 3)),
                delete_pending: Some(1),
            },
        );
        let deletes: Vec<_> = frame
            .buttons
            .iter()
            .filter(|b| matches!(b.action, UiAction::DeleteSlot(_)))
            .collect();
        assert_eq!(deletes.len(), 3, "one delete button per existing save");
        assert!(
            deletes.iter().any(|b| b.action == UiAction::DeleteSlot(1)),
            "the pending slot keeps its button (label flips to SURE?)"
        );
        assert!(
            !deletes.iter().any(|b| b.action == UiAction::DeleteSlot(3)),
            "empty slots offer no delete"
        );
    }

    #[test]
    fn host_panel_starts_and_stops_the_server() {
        // Not hosting yet: the tab offers START SERVER (the menu's HOST button
        // only opens this tab and never starts anything by itself).
        let frame = test_frame(UiScreen::Host);
        let has = |action: UiAction| frame.buttons.iter().any(|b| b.action == action);
        assert!(has(UiAction::Host), "start the local server");
        assert!(!has(UiAction::StopHost), "nothing to stop yet");
        assert!(has(UiAction::Resume), "back to the game");
    }

    #[test]
    fn settings_screen_wires_sliders_and_toggles() {
        let frame = test_frame(UiScreen::Settings);
        let sliders: Vec<_> = frame
            .buttons
            .iter()
            .filter(|b| b.slider.is_some())
            .collect();
        assert_eq!(
            sliders.len(),
            4,
            "distance, fps, ui-scale and shadow-quality tracks"
        );
        assert!(
            sliders
                .iter()
                .any(|b| b.slider == Some(crate::settings::SettingKind::ShadowQuality)),
            "the three-way shadow stop rides a slider"
        );
        let has = |action: UiAction| frame.buttons.iter().any(|b| b.action == action);
        assert!(has(UiAction::Setting(crate::settings::SettingKind::VSync)));
        // A click at 3/4 across the render-distance track asks for that ratio.
        let want = crate::settings::SettingKind::RenderDistance;
        let track = sliders
            .iter()
            .find(|b| b.slider == Some(want))
            .expect("render distance track");
        let px = (track.rect.x + track.rect.w * 0.75) * frame.scale;
        let py = (track.rect.y + track.rect.h * 0.5) * frame.scale;
        assert_eq!(
            frame.action_at(px, py),
            Some(UiAction::SettingValue(want, 0.75))
        );
    }

    #[test]
    fn nametags_render_as_extra_hud_text() {
        let registry = BlockRegistry::builtin();
        let player = Player::new();
        let build = |nametags: Vec<(f32, f32, String)>| {
            build_ui(
                1280,
                720,
                1.0,
                None,
                &UiModel {
                    screen: UiScreen::Playing,
                    version: "test",
                    player: &player,
                    registry: &registry,
                    target: None,
                    fps: 60,
                    chunk_count: 1,
                    gpu_chunks: 1,
                    show_grid: false,
                    lan: &LanSession::none(),
                    settings: &crate::settings::Settings::default(),
                    ui_layers: None,
                    nametags,
                    world_slots: Default::default(),
                    delete_pending: None,
                },
            )
        };
        let base = build(Vec::new());
        // Painter coordinates are physical / ui_scale; the default ui_scale
        // is 2, so place the tag well inside the 640-wide painter space.
        let tagged = build(vec![(320.0, 60.0, "Steve".to_owned())]);
        // Five glyphs of "Steve", two triangles each, on top of the base HUD.
        assert_eq!(
            tagged.vertices.len() - base.vertices.len(),
            5 * 6,
            "one text quad per glyph"
        );
    }

    #[test]
    fn hotbar_buttons_match_registry_slots_and_dpi_hit_testing() {
        let registry = BlockRegistry::builtin();
        let player = Player::new();
        let frame = build_ui(
            2560,
            1440,
            2.0,
            None,
            &UiModel {
                screen: UiScreen::Playing,
                version: "test",
                player: &player,
                registry: &registry,
                target: None,
                fps: 144,
                chunk_count: 400,
                gpu_chunks: 78,
                show_grid: false,
                lan: &LanSession::none(),
                settings: &crate::settings::Settings::default(),
                ui_layers: None,
                nametags: Vec::new(),
                world_slots: Default::default(),
                delete_pending: None,
            },
        );
        let slots: Vec<_> = frame
            .buttons
            .iter()
            .filter(|b| matches!(b.action, UiAction::SelectSlot(_)))
            .collect();
        assert_eq!(slots.len(), 9);
        let last = slots[8];
        assert_eq!(
            frame.action_at(
                (last.rect.x + 8.0) * frame.scale,
                (last.rect.y + 8.0) * frame.scale
            ),
            Some(UiAction::SelectSlot(8))
        );
    }

    #[test]
    fn icon_models_use_isometric_proportions() {
        let (cx, cy) = (40.0, 40.0);
        let corners = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
        ];
        let (mut min_x, mut max_x) = (f32::MAX, f32::MIN);
        let (mut min_y, mut max_y) = (f32::MAX, f32::MIN);
        for p in corners {
            let [x, y] = icon_project(cx, cy, p);
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
        let ratio = (max_y - min_y) / (max_x - min_x);
        assert!(
            (1.10..=1.20).contains(&ratio),
            "cube silhouette should be ~15% taller than wide, got {ratio}"
        );
    }

    #[test]
    fn stair_icon_paints_the_step_face_over_the_lower_top() {
        let faces = icon_faces(BlockShape::Stairs, 0, [7, 7, 7]);
        // The lower box's top (y = 0.5 across the whole cell) must paint before
        // the step's front face (z = 0.5, y in [0.5, 1]), or the step is seen
        // through the lower box as if it were transparent.
        let lower_top = faces
            .iter()
            .position(|f| f.corners.iter().all(|c| (c[1] - 0.5).abs() < 1e-6))
            .expect("the lower box has a top face at y = 0.5");
        let step_front = faces
            .iter()
            .position(|f| {
                f.corners.iter().all(|c| (c[2] - 0.5).abs() < 1e-6)
                    && f.corners.iter().any(|c| (c[1] - 1.0).abs() < 1e-6)
            })
            .expect("the step has a front face at z = 0.5");
        assert!(
            lower_top < step_front,
            "lower top (#{lower_top}) must paint before the step front (#{step_front})"
        );
    }

    #[test]
    fn hotbar_icons_sample_each_blocks_top_and_side_texture_layers() {
        let registry = BlockRegistry::builtin();
        let player = Player::new();
        let frame = build_ui(
            1280,
            720,
            1.0,
            None,
            &UiModel {
                screen: UiScreen::Playing,
                version: "test",
                player: &player,
                registry: &registry,
                target: None,
                fps: 60,
                chunk_count: 0,
                gpu_chunks: 0,
                show_grid: false,
                lan: &LanSession::none(),
                settings: &crate::settings::Settings::default(),
                ui_layers: None,
                nametags: Vec::new(),
                world_slots: Default::default(),
                delete_pending: None,
            },
        );
        // Hotbar icons are the only textured HUD quads: three faces of six vertices each,
        // emitted in slot order (top face, left face, right face).
        let textured: Vec<HudVertex> = frame
            .vertices
            .iter()
            .filter(|vertex| vertex.layer >= 0.0)
            .copied()
            .collect();
        assert_eq!(textured.len(), 9 * 18);
        for (slot, id) in registry.hotbar.iter().take(9).enumerate() {
            let proto = registry.get(*id);
            let icon = &textured[slot * 18..slot * 18 + 18];
            assert!(
                icon[..6].iter().all(|v| v.layer == proto.layers[0] as f32),
                "slot {slot}: top face must sample layer {}",
                proto.layers[0]
            );
            assert!(
                icon[6..].iter().all(|v| v.layer == proto.layers[2] as f32),
                "slot {slot}: side faces must sample layer {}",
                proto.layers[2]
            );
            // Face shading is kept as a tint, and every face spans the whole unit square
            // so the 16x16 texture is neither cropped nor stretched.
            assert_eq!(icon[0].color[0], 1.0);
            assert_eq!(icon[6].color[0], 0.72);
            assert_eq!(icon[12].color[0], 0.52);
            const FACE_UVS: [[f32; 2]; 6] = [
                [0.0, 0.0],
                [1.0, 0.0],
                [1.0, 1.0],
                [0.0, 0.0],
                [1.0, 1.0],
                [0.0, 1.0],
            ];
            for face in icon.chunks(6) {
                for (v, uv) in face.iter().zip(FACE_UVS) {
                    assert_eq!(v.uv, uv, "slot {slot}: face corner uv");
                }
            }
        }
    }
}

