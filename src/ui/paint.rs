//! Painting core: the immediate-mode [`Painter`] that turns rectangles, text
//! glyphs and block icons into one [`UiFrame`] of GPU vertices plus hit-test
//! targets. Game screens compose it through the widgets in this module;
//! higher-level layout lives in `super::screens`.

use bytemuck::{Pod, Zeroable};
use font8x8::{UnicodeFonts, BASIC_FONTS};

use crate::prototype::BlockShape;
use crate::world::shape::shape_boxes;

use super::{UiAction, UiLayerIds, INK, MUTED, NO_TEXTURE, ORANGE, SOLID};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct HudVertex {
    pub pos: [f32; 2],
    pub uv: [f32; 2],
    pub color: [f32; 4],
    pub glyph: [u32; 2],
    /// Layer of the block texture array to sample across `uv`, or `NO_TEXTURE` to treat
    /// `uv` as glyph coordinates and `color` as a flat colour.
    pub layer: f32,
}

#[derive(Clone, Copy)]

pub(crate) struct Rect {
    pub(crate) x: f32,
    pub(crate) y: f32,
    pub(crate) w: f32,
    pub(crate) h: f32,
}

impl Rect {
    pub(crate) fn contains(self, x: f32, y: f32) -> bool {
        x >= self.x && x < self.x + self.w && y >= self.y && y < self.y + self.h
    }
}

#[derive(Clone, Copy)]

pub(crate) struct Button {
    pub(crate) rect: Rect,
    pub(crate) action: UiAction,
    /// Set on slider tracks: the click's horizontal ratio becomes the value.
    pub(crate) slider: Option<crate::settings::SettingKind>,
}

/// All content is rebuilt into one host-visible frame-local buffer on each redraw.
pub struct UiFrame {
    pub vertices: Vec<HudVertex>,
    pub(crate) buttons: Vec<Button>,
    pub(crate) scale: f32,
}

impl UiFrame {
    /// Position is in physical pixels as reported by winit::WindowEvent::CursorMoved.
    pub fn action_at(&self, px: f32, py: f32) -> Option<UiAction> {
        let x = px / self.scale;
        let y = py / self.scale;
        self.buttons
            .iter()
            .rev()
            .find(|button| button.rect.contains(x, y))
            .map(|button| match button.slider {
                Some(kind) => {
                    let t = ((x - button.rect.x) / button.rect.w).clamp(0.0, 1.0);
                    UiAction::SettingValue(kind, t)
                }
                None => button.action,
            })
    }

    /// Physical-pixel geometry of the slider under `(px, py)`: `(kind, left,
    /// width)` for a press-and-drag that keeps re-applying the value.
    pub fn slider_drag_at(
        &self,
        px: f32,
        py: f32,
    ) -> Option<(crate::settings::SettingKind, f32, f32)> {
        let x = px / self.scale;
        let y = py / self.scale;
        for button in self.buttons.iter().rev() {
            if let Some(kind) = button.slider {
                if button.rect.contains(x, y) {
                    return Some((kind, button.rect.x * self.scale, button.rect.w * self.scale));
                }
            }
        }
        None
    }
}


pub(crate) struct Painter {
    pub(crate) frame: UiFrame,
    pub(crate) width: f32,
    pub(crate) height: f32,
    pub(crate) hover: Option<(f32, f32)>,
    /// Interface skins; `None` slots draw the flat fills instead.
    pub(crate) ui_layers: Option<UiLayerIds>,
}

impl Painter {
    pub(crate) fn new(width: u32, height: u32, ui_scale: f32, hover: Option<(f32, f32)>) -> Self {
        // The interface keeps a constant share of the window: the "2x" setting
        // is 2.5x smaller than a raw multiplier at 1080p and grows with the
        // window height, so every resolution gets the same relative size.
        let scale = (ui_scale * height as f32 / 2700.0).clamp(0.2, 8.0);
        Self {
            frame: UiFrame {
                vertices: Vec::with_capacity(2400),
                buttons: Vec::new(),
                scale,
            },
            width: width as f32 / scale,
            height: height as f32 / scale,
            hover: hover.map(|(x, y)| (x / scale, y / scale)),
            ui_layers: None,
        }
    }

    fn vertex(
        &self,
        pos: [f32; 2],
        uv: [f32; 2],
        color: [f32; 4],
        glyph: [u32; 2],
        layer: f32,
    ) -> HudVertex {
        HudVertex {
            pos: [pos[0] * self.frame.scale, pos[1] * self.frame.scale],
            uv,
            color,
            glyph,
            layer,
        }
    }

    fn quad(&mut self, rect: Rect, color: [f32; 4], glyph: [u32; 2]) {
        self.quad_layer(rect, color, glyph, NO_TEXTURE);
    }

    /// One quad with an explicit texture layer: `NO_TEXTURE` keeps the flat
    /// colour / packed-glyph path; a real layer samples `u_textures` across
    /// `uv` (used by the optional interface skins).
    fn quad_layer(&mut self, rect: Rect, color: [f32; 4], glyph: [u32; 2], layer: f32) {
        let x = rect.x;
        let y = rect.y;
        let r = x + rect.w;
        let b = y + rect.h;
        let a = self.vertex([x, y], [0.0, 0.0], color, glyph, layer);
        let c = self.vertex([r, y], [1.0, 0.0], color, glyph, layer);
        let d = self.vertex([r, b], [1.0, 1.0], color, glyph, layer);
        let e = self.vertex([x, b], [0.0, 1.0], color, glyph, layer);
        self.frame.vertices.extend_from_slice(&[a, c, d, a, d, e]);
    }

    pub(crate) fn rect(&mut self, x: f32, y: f32, w: f32, h: f32, color: [f32; 4]) {
        if w > 0.0 && h > 0.0 {
            self.quad(Rect { x, y, w, h }, color, SOLID);
        }
    }

    pub(crate) fn outline(&mut self, rect: Rect, thickness: f32, color: [f32; 4]) {
        self.rect(rect.x, rect.y, rect.w, thickness, color);
        self.rect(
            rect.x,
            rect.y + rect.h - thickness,
            rect.w,
            thickness,
            color,
        );
        self.rect(rect.x, rect.y, thickness, rect.h, color);
        self.rect(
            rect.x + rect.w - thickness,
            rect.y,
            thickness,
            rect.h,
            color,
        );
    }

    pub(crate) fn text(&mut self, x: f32, y: f32, text: &str, size: f32, color: [f32; 4]) {
        let advance = 8.0 * size;
        for (index, letter) in text.chars().enumerate() {
            let char_x = x + index as f32 * advance;
            if char_x + advance > self.width - 4.0 {
                break;
            }
            let char = if letter.is_ascii() { letter } else { '?' };
            let bytes = BASIC_FONTS.get(char).unwrap_or([0; 8]);
            let glyph = [
                u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
                u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            ];
            if glyph != [0, 0] {
                self.quad(
                    Rect {
                        x: char_x,
                        y,
                        w: advance,
                        h: advance,
                    },
                    color,
                    glyph,
                );
            }
        }
    }

    pub(crate) fn center_text(
        &mut self,
        center_x: f32,
        y: f32,
        text: &str,
        size: f32,
        color: [f32; 4],
    ) {
        let x = (center_x - text.chars().count() as f32 * 4.0 * size).max(5.0);
        self.text(x, y, text, size, color);
    }

    /// Word-wraps `text` inside `max_w` for at most `max_lines` lines; the
    /// last line ends with "..." when the text was clipped. Returns the y
    /// coordinate below the drawn lines.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn text_wrapped(
        &mut self,
        x: f32,
        y: f32,
        text: &str,
        size: f32,
        color: [f32; 4],
        max_w: f32,
        max_lines: usize,
    ) -> f32 {
        let advance = 8.0 * size;
        let max_chars = ((max_w / advance).floor() as usize).max(4);
        let mut lines: Vec<String> = Vec::new();
        let mut current = String::new();
        for word in text.split_whitespace() {
            let candidate = if current.is_empty() {
                word.to_owned()
            } else {
                format!("{current} {word}")
            };
            if candidate.chars().count() <= max_chars {
                current = candidate;
                continue;
            }
            if !current.is_empty() {
                lines.push(std::mem::take(&mut current));
            }
            // A single word longer than the line is hard-split.
            let mut rest = word;
            while rest.chars().count() > max_chars {
                let cut = rest
                    .char_indices()
                    .nth(max_chars)
                    .map(|(i, _)| i)
                    .unwrap_or(rest.len());
                let (head, tail) = rest.split_at(cut);
                lines.push(head.to_owned());
                rest = tail;
            }
            current = rest.to_owned();
        }
        if !current.is_empty() {
            lines.push(current);
        }
        let mut next_y = y;
        let total = lines.len();
        for (index, line) in lines.iter().take(max_lines).enumerate() {
            let mut line = line.clone();
            if index + 1 == max_lines && total > max_lines {
                while line.chars().count() > 3 && line.len() + 3 > max_chars {
                    line.pop();
                }
                line.push_str("...");
            }
            self.text(x, next_y, &line, size, color);
            next_y += advance * 1.35;
        }
        next_y
    }

    pub(crate) fn button(&mut self, rect: Rect, label: &str, action: UiAction, accent: bool) {
        let hover = self.hover.is_some_and(|(x, y)| rect.contains(x, y));
        // The optional ui/button.png skin replaces the flat fill; the state
        // colour tints it so hover / accent still read.
        let bg = if accent {
            if hover {
                [0.98, 0.60, 0.30, 0.98]
            } else {
                [0.93, 0.48, 0.19, 0.98]
            }
        } else if hover {
            [0.19, 0.29, 0.40, 0.98]
        } else {
            [0.12, 0.18, 0.25, 0.96]
        };
        match self.ui_layers.and_then(|ids| ids.button) {
            Some(layer) => self.quad_layer(rect, bg, SOLID, layer),
            None => self.rect(rect.x, rect.y, rect.w, rect.h, bg),
        }
        let fg = if accent { [0.06, 0.09, 0.13, 1.0] } else { INK };
        // Long labels are clipped with an ellipsis instead of spilling over
        // the button edges.
        let max_chars = (((rect.w - 10.0) / 16.0).floor() as usize).max(4);
        let clipped;
        let label = if label.chars().count() > max_chars {
            clipped = {
                let mut out: String = label.chars().take(max_chars.saturating_sub(3)).collect();
                out.push_str("...");
                out
            };
            clipped.as_str()
        } else {
            label
        };
        self.center_text(
            rect.x + rect.w / 2.0,
            rect.y + (rect.h - 16.0) / 2.0,
            label,
            2.0,
            fg,
        );
        self.frame.buttons.push(Button {
            rect,
            action,
            slider: None,
        });
    }

    /// Horizontal slider: track, filled up to `t`, knob on top. The whole
    /// track is one click target and the click's ratio becomes the value.
    pub(crate) fn slider(&mut self, rect: Rect, kind: crate::settings::SettingKind, t: f32) {
        let t = t.clamp(0.0, 1.0);
        let hover = self.hover.is_some_and(|(x, y)| rect.contains(x, y));
        let track = Rect {
            x: rect.x,
            y: rect.y + rect.h * 0.34,
            w: rect.w,
            h: rect.h * 0.32,
        };
        self.rect(track.x, track.y, track.w, track.h, [0.07, 0.11, 0.16, 0.98]);
        let fill = if hover {
            [0.93, 0.52, 0.15, 1.0]
        } else {
            [0.78, 0.40, 0.11, 1.0]
        };
        self.rect(track.x, track.y, track.w * t, track.h, fill);
        // Division ticks: the knob jumps from tick to tick, and the marks show
        // where those stops are.
        let steps = crate::settings::Settings::steps(kind);
        let stride = steps.div_ceil(21).max(1);
        let mut step = 0;
        while step <= steps {
            let tick_x = track.x + track.w * (step as f32 / steps as f32);
            self.rect(
                tick_x - 0.5,
                track.y,
                1.0,
                track.h,
                [0.45, 0.55, 0.65, 0.95],
            );
            step += stride;
        }
        self.rect(
            rect.x + rect.w * t - 4.0,
            rect.y + rect.h * 0.1,
            8.0,
            rect.h * 0.8,
            INK,
        );
        self.frame.buttons.push(Button {
            rect,
            action: UiAction::Setting(kind),
            slider: Some(kind),
        });
    }

    /// Isometric block icon for the hotbar: the prototype's real shape boxes, not a
    /// full cube, so slabs and stairs show their actual silhouette. The top face shows
    /// the prototype's top texture layer and both side faces its side layer, shaded
    /// 1.0 / 0.72 / 0.52 so the silhouette stays readable at slot size.
    pub(crate) fn block_icon(
        &mut self,
        cx: f32,
        cy: f32,
        layers: [u32; 3],
        transparent: bool,
        shape: BlockShape,
        data: u8,
    ) {
        let alpha = if transparent { 0.78 } else { 1.0 };
        for face in icon_faces(shape, data, layers) {
            let color = [face.rgb[0], face.rgb[1], face.rgb[2], alpha];
            self.parallelogram(
                icon_project(cx, cy, face.corners[0]),
                icon_project(cx, cy, face.corners[1]),
                icon_project(cx, cy, face.corners[2]),
                icon_project(cx, cy, face.corners[3]),
                color,
                face.layer,
            );
        }
    }

    /// Maps the unit square (uv 0..1) affinely onto the parallelogram `a b c d`, listed
    /// clockwise from its top-left corner. With `NO_TEXTURE` it is a flat colour fill.
    fn parallelogram(
        &mut self,
        a: [f32; 2],
        b: [f32; 2],
        c: [f32; 2],
        d: [f32; 2],
        color: [f32; 4],
        layer: f32,
    ) {
        // Triangles a-b-c and a-c-d; each corner carries its unit-square uv.
        let p = self.vertex(a, [0.0, 0.0], color, SOLID, layer);
        let q = self.vertex(b, [1.0, 0.0], color, SOLID, layer);
        let r = self.vertex(c, [1.0, 1.0], color, SOLID, layer);
        let s = self.vertex(d, [0.0, 1.0], color, SOLID, layer);
        self.frame.vertices.extend_from_slice(&[p, q, r, p, r, s]);
    }

    pub(crate) fn modal_base(
        &mut self,
        heading: &str,
        subtitle: &str,
        panel_h: f32,
    ) -> (f32, f32, f32) {
        self.rect(
            0.0,
            0.0,
            self.width,
            self.height,
            [0.015, 0.027, 0.05, 0.60],
        );
        let panel_w = (self.width - 24.0).min(470.0);
        let panel_h = panel_h.min(self.height - 20.0);
        let x = (self.width - panel_w) * 0.5;
        let y = (self.height - panel_h) * 0.5;
        let panel = Rect {
            x,
            y,
            w: panel_w,
            h: panel_h,
        };
        match self.ui_layers.and_then(|ids| ids.panel) {
            Some(layer) => {
                self.quad_layer(panel, [0.035, 0.063, 0.11, 0.97], SOLID, layer);
            }
            None => self.rect(x, y, panel_w, panel_h, [0.035, 0.063, 0.11, 0.97]),
        }
        self.outline(
            Rect {
                x,
                y,
                w: panel_w,
                h: panel_h,
            },
            1.0,
            [0.19, 0.30, 0.40, 0.93],
        );
        self.rect(x, y, 4.0, 68.0_f32.min(panel_h), ORANGE);
        self.center_text(x + panel_w * 0.5, y + 16.0, heading, 2.5, INK);
        self.center_text(x + panel_w * 0.5, y + 45.0, subtitle, 1.2, MUTED);
        (x, y, panel_w)
    }
}

/// One quad of a hotbar icon model before projection: four block-local corners,
/// the outward normal used to order faces far-to-near, the tint and the layer.
pub(crate) struct IconFace {
    pub(crate) corners: [[f32; 3]; 4],
    pub(crate) normal: [f32; 3],
    pub(crate) rgb: [f32; 3],
    pub(crate) layer: f32,
}

/// True-isometric projection of block-local coordinates into slot pixels around
/// `(cx, cy)`. The diamond runs at tan(30°) and heights scale by 1/cos(30°), so
/// a unit cube's silhouette is ~15% taller than wide instead of squashed flat.
pub(crate) fn icon_project(cx: f32, cy: f32, p: [f32; 3]) -> [f32; 2] {
    const H: f32 = 10.0; // half the silhouette width in pixels
    const SLOPE: f32 = 0.577_350_26; // tan 30°
    const LIFT: f32 = 1.154_700_5; // 1 / cos 30°
    [
        cx + (p[0] - p[2]) * H,
        cy + (p[0] + p[2]) * H * SLOPE - p[1] * H * LIFT,
    ]
}

/// Visible faces of the icon model — top (+Y), south (+Z, screen-left) and
/// east (+X, screen-right) of every box; the back faces would render behind the
/// model — in painter order. There is no depth buffer, so faces go far-to-near
/// along the view axis, ties broken by the face's plane offset: a nearer
/// parallel face still paints last, which keeps the stair's step front covering
/// the lower box's top instead of being seen through it.
pub(crate) fn icon_faces(shape: BlockShape, data: u8, layers: [u32; 3]) -> Vec<IconFace> {
    let mut faces = Vec::new();
    for box_ in shape_boxes(shape, data).into_iter().flatten() {
        let (x0, y0, z0) = (box_.min[0], box_.min[1], box_.min[2]);
        let (x1, y1, z1) = (box_.max[0], box_.max[1], box_.max[2]);
        faces.push(IconFace {
            corners: [[x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1]],
            normal: [0.0, 1.0, 0.0],
            rgb: [1.0, 1.0, 1.0],
            layer: layers[0] as f32,
        });
        faces.push(IconFace {
            corners: [[x0, y1, z1], [x1, y1, z1], [x1, y0, z1], [x0, y0, z1]],
            normal: [0.0, 0.0, 1.0],
            rgb: [0.72, 0.72, 0.72],
            layer: layers[2] as f32,
        });
        faces.push(IconFace {
            corners: [[x1, y1, z1], [x1, y1, z0], [x1, y0, z0], [x1, y0, z1]],
            normal: [1.0, 0.0, 0.0],
            rgb: [0.52, 0.52, 0.52],
            layer: layers[2] as f32,
        });
    }
    let depth = |f: &IconFace| {
        let mut mid = [0.0f32; 3];
        for corner in f.corners {
            for (axis, m) in mid.iter_mut().enumerate() {
                *m += corner[axis] * 0.25;
            }
        }
        let sum = mid[0] + mid[1] + mid[2];
        let plane = mid[0] * f.normal[0] + mid[1] * f.normal[1] + mid[2] * f.normal[2];
        (sum, plane)
    };
    faces.sort_by(|a, b| {
        let (sa, pa) = depth(a);
        let (sb, pb) = depth(b);
        sa.total_cmp(&sb).then_with(|| pa.total_cmp(&pb))
    });
    faces
}

