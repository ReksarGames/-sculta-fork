//! `look`: one image an agent can see — the model from one or more views, or the model next to a
//! reference picture (reference crop | model render | overlay) with a silhouette IoU.
//!
//! Panels come from the look renderer (`render::look`: textures, outlines, AO, part highlight,
//! labels, wire, grid, `refimage()` planes). Without a reference, named views are orthographic
//! and `34` / `az,el` perspective unless `ortho` says otherwise; `view=sheet` is a contact sheet.
//! With a reference, views are orthographic and the model is either fitted onto the reference
//! silhouette's bounding box (`align=bbox`) or placed by a stored per-view calibration
//! (`<ref>.calib.json`: crop + model-to-pixel transform), so size errors show up as misfit.
//! The model panel then uses that exact transform (`px_per_unit` + look-at point), and the
//! silhouette mask is rasterised here with the same projection, independent of shading.

use crate::anim::{Animation, TIME_SLACK};
use crate::math::Vec3;
use crate::render::look::{hold_camera, parse_view, sheet_tiles, view_basis, RenderOptions, DEFAULT_SHEET};
use crate::{PolyMesh, Scene};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Align {
    /// Use the calibration for this view when it exists (and the crop agrees), else fit the bbox.
    Auto,
    Bbox,
    Calib,
    /// Look for the camera near the view, angles and perspective, whose silhouette fits best.
    Fit,
}

/// The `sheet` value that draws one tile per part or group instead of one per view.
pub const PARTS_SHEET: &str = "parts";

/// Reference sheets for `look`, read by the shared preview decoder (`render::png_decode`).
pub mod png {
    /// Decoded image, RGBA 8-bit, row-major.
    pub struct Rgba {
        pub w: usize,
        pub h: usize,
        pub px: Vec<[u8; 4]>,
    }

    pub fn decode(bytes: &[u8]) -> Result<Rgba, String> {
        let i = crate::render::png_decode::decode_png(bytes)?;
        Ok(Rgba { w: i.width, h: i.height, px: i.rgba.chunks_exact(4).map(|p| [p[0], p[1], p[2], p[3]]).collect() })
    }
}

#[derive(Clone, Debug)]
pub struct LookOptions {
    pub views: Vec<String>,
    /// Highlighted (and framed) part; drawn alone with `isolate`. The IoU uses only this part.
    pub part: Option<String>,
    pub isolate: bool,
    /// Contact-sheet tiles (`view=sheet` uses [`DEFAULT_SHEET`]).
    pub sheet: Option<String>,
    /// Sheet tile px; `None` = `size`, at most [`SHEET_TILE`].
    pub tile: Option<usize>,
    /// Renderer settings passed through (`ortho`, `highlight`, `wire`, `labels`, ...).
    pub render: RenderOptions,
    pub zoom: f64,
    pub size: usize,
    pub reference: Option<PathBuf>,
    pub crops: Vec<[u32; 4]>,
    pub calib: Option<PathBuf>,
    pub save_calib: bool,
    pub align: Align,
    pub overlay_only: bool,
    pub thresh: f64,
    pub fill_holes: bool,
    /// Show the scene as this clip has it at `time` seconds.
    pub anim: Option<String>,
    pub time: Option<f64>,
    /// Clips played before `anim`, each stopped at its second.
    pub before: Vec<(String, f64)>,
    /// Only the numbers (IoU + miss regions): no shaded panels, `png` is empty (`schnapps check`).
    pub text_only: bool,
}

impl Default for LookOptions {
    fn default() -> Self {
        Self {
            views: vec!["34".into()],
            part: None,
            isolate: false,
            sheet: None,
            tile: None,
            render: RenderOptions { info: false, ..RenderOptions::default() },
            zoom: 1.0,
            size: 512,
            reference: None,
            crops: Vec::new(),
            calib: None,
            save_calib: false,
            align: Align::Auto,
            overlay_only: false,
            thresh: 15.0,
            fill_holes: true,
            anim: None,
            time: None,
            before: Vec::new(),
            text_only: false,
        }
    }
}

/// Option names accepted by [`LookOptions::set`] (CLI `--ref-crop` = `ref_crop`).
pub const LOOK_KEYS: &[&str] = &[
    "view", "part", "isolate", "sheet", "zoom", "size", "ref", "ref_crop", "calib", "save_calib", "align", "compare", "thresh",
    "fill_holes", "ortho", "focus", "highlight", "wire", "labels", "grid", "refs", "no_ref", "textures", "no_tex", "outline",
    "ao", "bg", "hide", "colliders", "cols", "tile", "anim", "time",
];

/// Default contact-sheet tile px (a 6-view sheet is 3x2 tiles = 960x640).
pub const SHEET_TILE: usize = 320;

/// Keys handed to [`RenderOptions::set`].
const RENDER_KEYS: &[&str] = &["ortho", "focus", "highlight", "wire", "labels", "grid", "refs", "no_ref", "textures", "no_tex", "outline", "ao", "bg", "hide", "colliders", "cols"];

/// One-line help shared by the CLI and the MCP schema.
pub const LOOK_HELP: &str = "view: 34 (front-left 3/4)|front|back|left|right|top|iso|AZ,EL|sheet (several: ';'); \
part: highlight + frame this part (isolate: draw it alone); sheet: contact-sheet tiles, or `parts` for one tile per part or top group; zoom: no-ref framing; \
size: panel/tile width px (64..1024); ref: reference PNG; ref_crop: X,Y,W,H per view (';'-separated); \
calib: calibration JSON (default <ref>.calib.json); save_calib: store this call's transform per view; \
align: auto|bbox|calib|fit (fit: a photo or perspective 3/4 picture, the camera is searched near the view); compare: full|overlay; thresh: reference background distance (default 15); \
fill_holes: true|false; renderer: ortho, focus, highlight, wire, labels, grid, no_ref (hide refimage planes), no_tex, \
outline, ao, bg (white|grey|black|RRGGBB); hide: leave these parts out (A,B; * = any text); colliders: draw collider nodes too; cols: panels/tiles per row (default up to 3); \
 tile: sheet tile px (default min(size, 320)); anim, time: the pose of this anim() clip at this second (repeat both to pose one clip after another)";

fn parse_bool(key: &str, v: &str) -> Result<bool, String> {
    match v.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Ok(true),
        "false" | "0" | "no" | "off" => Ok(false),
        _ => Err(format!("look: '{key}' must be true or false, got '{v}'")),
    }
}

fn parse_num(key: &str, v: &str) -> Result<f64, String> {
    v.trim().parse::<f64>().ok().filter(|n| n.is_finite()).ok_or_else(|| format!("look: '{key}' must be a number, got '{v}'"))
}

/// Azimuth/elevation of a look view (the renderer's views: `34` = front-left 3/4, `az,el`;
/// a bare azimuth keeps the default elevation).
pub fn view_angles(view: &str) -> Result<(f64, f64), String> {
    let (az, el, _) = parse_view(view)?;
    Ok((az, el.unwrap_or(RenderOptions::default().el)))
}

fn parse_crop(s: &str) -> Result<[u32; 4], String> {
    let n: Vec<u32> = s.split(',').map(|x| x.trim().parse::<u32>()).collect::<Result<_, _>>()
        .map_err(|_| format!("look: ref_crop '{s}': expected X,Y,W,H in whole pixels"))?;
    match n[..] {
        [x, y, w, h] if w > 0 && h > 0 => Ok([x, y, w, h]),
        _ => Err(format!("look: ref_crop '{s}': expected X,Y,W,H with W,H > 0")),
    }
}

impl LookOptions {
    /// Set one option from its text value; CLI flags and MCP arguments both go through here.
    pub fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
        let list = |s: &str| -> Vec<String> {
            s.split([';', '|']).flat_map(|p| p.split_whitespace()).map(str::to_string).collect()
        };
        match key {
            "view" => {
                let views = list(value);
                if views.is_empty() {
                    return Err("look: 'view' is empty".into());
                }
                for v in &views {
                    if v.eq_ignore_ascii_case("sheet") {
                        if views.len() > 1 {
                            return Err("look: view 'sheet' cannot be combined with other views (use sheet=\"34,left,...\")".into());
                        }
                    } else {
                        view_angles(v)?;
                    }
                }
                self.views = views;
            }
            "part" => self.part = Some(value.trim().to_string()).filter(|s| !s.is_empty()),
            "isolate" => self.isolate = parse_bool(key, value)?,
            "sheet" => {
                let v = value.trim();
                self.sheet = match v.to_ascii_lowercase().as_str() {
                    "false" | "0" | "no" | "off" | "" => None,
                    "true" | "1" | "yes" | "on" => Some(DEFAULT_SHEET.to_string()),
                    PARTS_SHEET => Some(PARTS_SHEET.to_string()),
                    _ => {
                        for t in sheet_tiles(v) {
                            parse_view(t)?;
                        }
                        Some(v.to_string())
                    }
                };
            }
            // MCP arrays arrive ';'-joined; renderer lists are ','-separated.
            k if RENDER_KEYS.contains(&k) => self.render.set(k, &value.replace(';', ",")).map_err(|e| format!("look: {e}"))?,
            "zoom" => {
                self.zoom = parse_num(key, value)?;
                if self.zoom <= 0.0 {
                    return Err(format!("look: 'zoom' must be > 0, got {value}"));
                }
            }
            "size" => {
                let n = parse_num(key, value)?;
                if n.fract() != 0.0 || !(64.0..=1024.0).contains(&n) {
                    return Err(format!("look: 'size' must be a whole number 64..1024, got {value}"));
                }
                self.size = n as usize;
            }
            "tile" => {
                let n = parse_num(key, value)?;
                if n.fract() != 0.0 || !(64.0..=1024.0).contains(&n) {
                    return Err(format!("look: 'tile' must be a whole number 64..1024, got {value}"));
                }
                self.tile = Some(n as usize);
            }
            "ref" => self.reference = Some(PathBuf::from(value.trim())),
            "ref_crop" => self.crops = value.split(';').filter(|s| !s.trim().is_empty()).map(parse_crop).collect::<Result<_, _>>()?,
            "calib" => self.calib = Some(PathBuf::from(value.trim())),
            "save_calib" => self.save_calib = parse_bool(key, value)?,
            "align" => {
                self.align = match value.trim() {
                    "auto" => Align::Auto,
                    "bbox" => Align::Bbox,
                    "calib" => Align::Calib,
                    "fit" => Align::Fit,
                    _ => return Err(format!("look: 'align' must be auto|bbox|calib|fit, got '{value}'")),
                }
            }
            "compare" => {
                self.overlay_only = match value.trim() {
                    "full" => false,
                    "overlay" => true,
                    _ => return Err(format!("look: 'compare' must be full|overlay, got '{value}'")),
                }
            }
            "thresh" => {
                self.thresh = parse_num(key, value)?;
                if self.thresh < 0.0 {
                    return Err("look: 'thresh' must be >= 0".into());
                }
            }
            "fill_holes" => self.fill_holes = parse_bool(key, value)?,
            "anim" => {
                if let Some(first) = self.anim.replace(value.trim().to_string()) {
                    let t = self.time.take().ok_or_else(|| format!("look: give the time of '{first}' before the next anim"))?;
                    self.before.push((first, t));
                }
            }
            "time" => self.time = Some(parse_num(key, value)?),
            _ => return Err(format!("look: unknown option '{key}' (valid: {})", LOOK_KEYS.join(", "))),
        }
        Ok(())
    }

    /// Calibration file: `calib`, else `<ref>.calib.json`.
    pub fn calib_path(&self) -> Option<PathBuf> {
        self.calib.clone().or_else(|| {
            self.reference.as_ref().map(|r| {
                let mut s = r.as_os_str().to_owned();
                s.push(".calib.json");
                PathBuf::from(s)
            })
        })
    }
}

pub struct LookOutput {
    pub png: Vec<u8>,
    pub text: String,
    /// (view, IoU) per compared view.
    pub ious: Vec<(String, f64)>,
    /// Per compared view: where the largest red (missing) and blue (extra) areas are.
    pub misses: Vec<String>,
}

/// View frame: model point p lands on pixel (ox + p·right·s, oy − p·up·s).
#[derive(Clone, Copy)]
struct View {
    right: Vec3,
    up: Vec3,
    back: Vec3,
    /// Perspective: the look-at point and the eye's distance from it. The scale holds at that point.
    eye: Option<(Vec3, f64)>,
}

impl View {
    /// The look renderer's camera basis, so mask and shaded panel share one projection.
    fn new(az_deg: f64, el_deg: f64) -> Self {
        let (right, up, back) = view_basis(az_deg, el_deg);
        Self { right, up, back, eye: None }
    }

    /// Place of `p` on the view plane, model units.
    fn project(&self, p: Vec3) -> [f64; 2] {
        let Some((c, dist)) = self.eye else { return [p.dot(self.right), p.dot(self.up)] };
        let d = p - c;
        let k = dist / (dist - d.dot(self.back)).max(1e-6 * dist);
        [c.dot(self.right) + d.dot(self.right) * k, c.dot(self.up) + d.dot(self.up) * k]
    }

    /// (u_min, u_max, v_min, v_max) of the mesh on the view plane.
    fn extents(&self, mesh: &PolyMesh) -> [f64; 4] {
        let mut e = [f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY];
        for &p in &mesh.verts {
            let [u, v] = self.project(p);
            e = [e[0].min(u), e[1].max(u), e[2].min(v), e[3].max(v)];
        }
        e
    }

    /// Look-at point that puts world origin at pixel (ox, oy) with `s` pixels per unit in a
    /// `w` x `h` orthographic image (the renderer centres the look-at point).
    fn look_at(&self, w: usize, h: usize, t: Transform) -> [f64; 3] {
        (self.right * ((w as f64 * 0.5 - t.ox) / t.s) + self.up * ((t.oy - h as f64 * 0.5) / t.s)).to_array()
    }
}

/// Model-to-pixel transform of one view: `s` px per unit, world origin at (ox, oy).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform {
    pub s: f64,
    pub ox: f64,
    pub oy: f64,
}

impl Transform {
    fn scaled(self, k: f64) -> Self {
        Self { s: self.s * k, ox: self.ox * k, oy: self.oy * k }
    }
}

/// Fit projected extents `e` into the pixel box [x0,y0,x1,y1], aspect kept, centred.
fn fit_box(e: [f64; 4], b: [f64; 4]) -> Transform {
    let (uw, vh) = ((e[1] - e[0]).max(1e-9), (e[3] - e[2]).max(1e-9));
    let s = ((b[2] - b[0]) / uw).min((b[3] - b[1]) / vh);
    let (uc, vc) = ((e[0] + e[1]) * 0.5, (e[2] + e[3]) * 0.5);
    Transform { s, ox: (b[0] + b[2]) * 0.5 - uc * s, oy: (b[1] + b[3]) * 0.5 + vc * s }
}

/// Filled silhouette of the mesh (pixel centres inside a triangle).
fn raster_mask(mesh: &PolyMesh, view: &View, w: usize, h: usize, t: Transform) -> Vec<bool> {
    let mut m = vec![false; w * h];
    let pts: Vec<[f64; 2]> = mesh.verts.iter().map(|&p| view.project(p)).map(|[u, v]| [t.ox + u * t.s, t.oy - v * t.s]).collect();
    for fi in 0..mesh.faces.len() {
        for tri in mesh.triangulate_face(fi) {
            let [a, b, c] = tri.map(|i| pts[i]);
            let area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            if area.abs() < 1e-12 {
                continue;
            }
            let x0 = a[0].min(b[0]).min(c[0]).floor().max(0.0) as usize;
            let y0 = a[1].min(b[1]).min(c[1]).floor().max(0.0) as usize;
            let x1 = (a[0].max(b[0]).max(c[0]).ceil().max(0.0) as usize).min(w);
            let y1 = (a[1].max(b[1]).max(c[1]).ceil().max(0.0) as usize).min(h);
            let edge = |p: [f64; 2], q: [f64; 2], x: f64, y: f64| ((q[0] - p[0]) * (y - p[1]) - (q[1] - p[1]) * (x - p[0])) * area.signum();
            for y in y0..y1 {
                for x in x0..x1 {
                    let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
                    if edge(a, b, px, py) >= 0.0 && edge(b, c, px, py) >= 0.0 && edge(c, a, px, py) >= 0.0 {
                        m[y * w + x] = true;
                    }
                }
            }
        }
    }
    m
}

fn crop_image(img: &png::Rgba, c: [u32; 4]) -> Result<png::Rgba, String> {
    let [x, y, w, h] = c.map(|v| v as usize);
    if x + w > img.w || y + h > img.h {
        return Err(format!("look: ref_crop {x},{y},{w},{h} is outside the {}x{} reference", img.w, img.h));
    }
    let px = (y..y + h).flat_map(|r| img.px[r * img.w + x..r * img.w + x + w].iter().copied()).collect();
    Ok(png::Rgba { w, h, px })
}

/// Object mask of a reference crop: alpha when it has transparency, else distance from the
/// median border colour > `thresh`, closed 3x3, holes filled unless `fill_holes` is false.
pub fn reference_mask(img: &png::Rgba, thresh: f64, fill_holes: bool) -> Vec<bool> {
    let (w, h) = (img.w, img.h);
    if img.px.iter().any(|p| p[3] < 250) {
        return img.px.iter().map(|p| p[3] > 127).collect();
    }
    let border: Vec<[u8; 4]> = (0..w).flat_map(|x| [img.px[x], img.px[(h - 1) * w + x]])
        .chain((0..h).flat_map(|y| [img.px[y * w], img.px[y * w + w - 1]])).collect();
    let bg: [f64; 3] = std::array::from_fn(|c| {
        let mut v: Vec<u8> = border.iter().map(|p| p[c]).collect();
        v.sort_unstable();
        v[v.len() / 2] as f64
    });
    let fg: Vec<bool> = img.px.iter().map(|p| {
        (0..3).map(|c| (p[c] as f64 - bg[c]).powi(2)).sum::<f64>().sqrt() > thresh
    }).collect();
    let morph = |m: &[bool], any: bool| -> Vec<bool> {
        (0..w * h).map(|i| {
            let (x, y) = ((i % w) as i64, (i / w) as i64);
            let mut hits = (-1..=1).flat_map(|dy| (-1..=1).map(move |dx| (x + dx, y + dy)))
                .filter(|&(xx, yy)| xx >= 0 && yy >= 0 && xx < w as i64 && yy < h as i64)
                .map(|(xx, yy)| m[yy as usize * w + xx as usize]);
            if any { hits.any(|b| b) } else { hits.all(|b| b) }
        }).collect()
    };
    let closed = morph(&morph(&fg, true), false);
    if !fill_holes {
        return closed;
    }
    fill_enclosed(&closed, w, h)
}

/// The mask with its holes filled: everything the border does not reach through empty pixels.
fn fill_enclosed(closed: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut reached = vec![false; w * h];
    let mut stack: Vec<usize> = (0..w * h).filter(|&i| {
        let (x, y) = (i % w, i / w);
        (x == 0 || y == 0 || x == w - 1 || y == h - 1) && !closed[i]
    }).collect();
    for &i in &stack {
        reached[i] = true;
    }
    while let Some(i) = stack.pop() {
        let (x, y) = (i % w, i / w);
        let mut push = |j: usize| {
            if !closed[j] && !reached[j] {
                reached[j] = true;
                stack.push(j);
            }
        };
        if x > 0 { push(i - 1); }
        if x + 1 < w { push(i + 1); }
        if y > 0 { push(i - w); }
        if y + 1 < h { push(i + w); }
    }
    reached.iter().map(|r| !r).collect()
}

fn mask_bbox(m: &[bool], w: usize) -> Option<[f64; 4]> {
    let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    for (i, _) in m.iter().enumerate().filter(|(_, &v)| v) {
        let (x, y) = ((i % w) as f64, (i / w) as f64);
        b = [b[0].min(x), b[1].min(y), b[2].max(x + 1.0), b[3].max(y + 1.0)];
    }
    b[0].is_finite().then_some(b)
}

fn resize(img: &png::Rgba, w: usize, h: usize) -> png::Rgba {
    let px = (0..w * h).map(|i| {
        let fx = ((i % w) as f64 + 0.5) * img.w as f64 / w as f64 - 0.5;
        let fy = ((i / w) as f64 + 0.5) * img.h as f64 / h as f64 - 0.5;
        let (x0, y0) = (fx.floor().max(0.0) as usize, fy.floor().max(0.0) as usize);
        let (x1, y1) = ((x0 + 1).min(img.w - 1), (y0 + 1).min(img.h - 1));
        let (tx, ty) = ((fx - x0 as f64).clamp(0.0, 1.0), (fy - y0 as f64).clamp(0.0, 1.0));
        let at = |x: usize, y: usize| img.px[y * img.w + x];
        std::array::from_fn(|c| {
            let top = at(x0, y0)[c] as f64 * (1.0 - tx) + at(x1, y0)[c] as f64 * tx;
            let bot = at(x0, y1)[c] as f64 * (1.0 - tx) + at(x1, y1)[c] as f64 * tx;
            (top * (1.0 - ty) + bot * ty).round() as u8
        })
    }).collect();
    png::Rgba { w, h, px }
}

fn resize_mask(m: &[bool], sw: usize, sh: usize, w: usize, h: usize) -> Vec<bool> {
    (0..w * h).map(|i| m[((i / w) * sh / h) * sw + (i % w) * sw / w]).collect()
}

/// Reference edges for the overlay: mask outline plus strong luminance edges (Sobel).
fn reference_edges(img: &png::Rgba, mask: &[bool]) -> Vec<bool> {
    let (w, h) = (img.w, img.h);
    let lum: Vec<f64> = img.px.iter().map(|p| 0.299 * p[0] as f64 + 0.587 * p[1] as f64 + 0.114 * p[2] as f64).collect();
    (0..w * h).map(|i| {
        let (x, y) = (i % w, i / w);
        if x == 0 || y == 0 || x + 1 == w || y + 1 == h {
            return mask[i];
        }
        let l = |dx: isize, dy: isize| lum[(y as isize + dy) as usize * w + (x as isize + dx) as usize];
        let gx = l(1, -1) + 2.0 * l(1, 0) + l(1, 1) - l(-1, -1) - 2.0 * l(-1, 0) - l(-1, 1);
        let gy = l(-1, 1) + 2.0 * l(0, 1) + l(1, 1) - l(-1, -1) - 2.0 * l(0, -1) - l(1, -1);
        let outline = mask[i] && (!mask[i - 1] || !mask[i + 1] || !mask[i - w] || !mask[i + w]);
        outline || (mask[i] && (gx * gx + gy * gy).sqrt() > 320.0)
    }).collect()
}

pub fn iou(a: &[bool], b: &[bool]) -> f64 {
    let (mut i, mut u) = (0usize, 0usize);
    for (&x, &y) in a.iter().zip(b) {
        i += (x && y) as usize;
        u += (x || y) as usize;
    }
    if u == 0 { 1.0 } else { i as f64 / u as f64 }
}

/// RGB canvas with a tiny 3x5 bitmap font for labels.
pub struct Canvas {
    pub w: usize,
    pub h: usize,
    pub rgb: Vec<u8>,
}

const BG: [u8; 3] = [34, 36, 40];
const INK: [u8; 3] = [235, 235, 235];
const MISSING: [u8; 3] = [235, 40, 40];
const EXTRA: [u8; 3] = [50, 110, 255];
const EDGE: [u8; 3] = [60, 255, 120];
const HEADER: usize = 22;
const GAP: usize = 6;

fn glyph(ch: char) -> &'static str {
    match ch.to_ascii_uppercase() {
        '0' => "111101101101111", '1' => "010110010010111", '2' => "111001111100111", '3' => "111001111001111",
        '4' => "101101111001001", '5' => "111100111001111", '6' => "111100111101111", '7' => "111001010010010",
        '8' => "111101111101111", '9' => "111101111001111", 'A' => "010101111101101", 'B' => "110101110101110",
        'C' => "011100100100011", 'D' => "110101101101110", 'E' => "111100110100111", 'F' => "111100110100100",
        'G' => "011100101101011", 'H' => "101101111101101", 'I' => "111010010010111", 'J' => "001001001101010",
        'K' => "101101110101101", 'L' => "100100100100111", 'M' => "101111111101101", 'N' => "110101101101101",
        'O' => "010101101101010", 'P' => "110101110100100", 'Q' => "010101101110011", 'R' => "110101110101101",
        'S' => "011100010001110", 'T' => "111010010010010", 'U' => "101101101101111", 'V' => "101101101101010",
        'W' => "101101111111101", 'X' => "101101010101101", 'Y' => "101101010010010", 'Z' => "111001010100111",
        '.' => "000000000000010", ',' => "000000000010100", ':' => "000010000010000", '-' => "000000111000000",
        '=' => "000111000111000", '%' => "101001010100101", '/' => "001001010100100", '+' => "000010111010000",
        '(' => "010100100100010", ')' => "010001001001010", '_' => "000000000000111", '|' => "010010010010010",
        _ => "000000000000000",
    }
}

impl Canvas {
    pub fn new(w: usize, h: usize) -> Self {
        Self { w, h, rgb: BG.iter().copied().cycle().take(w * h * 3).collect() }
    }
    fn set(&mut self, x: usize, y: usize, c: [u8; 3]) {
        if x < self.w && y < self.h {
            let i = (y * self.w + x) * 3;
            self.rgb[i..i + 3].copy_from_slice(&c);
        }
    }
    fn get(&self, x: usize, y: usize) -> [u8; 3] {
        let i = (y * self.w + x) * 3;
        [self.rgb[i], self.rgb[i + 1], self.rgb[i + 2]]
    }
    pub fn text(&mut self, x: usize, y: usize, s: &str, c: [u8; 3]) {
        for (n, ch) in s.chars().enumerate() {
            for (k, bit) in glyph(ch).bytes().enumerate() {
                if bit == b'1' {
                    for d in 0..4 {
                        self.set(x + n * 8 + (k % 3) * 2 + d % 2, y + (k / 3) * 2 + d / 2, c);
                    }
                }
            }
        }
    }
    fn blit(&mut self, x: usize, y: usize, src: &Canvas) {
        for sy in 0..src.h {
            for sx in 0..src.w {
                self.set(x + sx, y + sy, src.get(sx, sy));
            }
        }
    }
    fn from_rgba(img: &png::Rgba) -> Self {
        Self { w: img.w, h: img.h, rgb: img.px.iter().flat_map(|p| [p[0], p[1], p[2]]).collect() }
    }
    fn from_image(img: &crate::render::look::Image) -> Self {
        Self { w: img.width, h: img.height, rgb: img.rgba.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect() }
    }
    pub fn png(&self) -> Vec<u8> {
        crate::render::encode_png_rgb(self.w, self.h, self.rgb.clone())
    }
}

fn mix(a: [u8; 3], b: [u8; 3], t: f64) -> [u8; 3] {
    std::array::from_fn(|i| (a[i] as f64 * (1.0 - t) + b[i] as f64 * t).round() as u8)
}

/// Overlay panel: model render, red = reference only (missing), blue = model only (extra),
/// reference edges on top in green.
pub fn overlay(render: &Canvas, model: &[bool], refm: &[bool], edges: &[bool]) -> Canvas {
    let mut out = Canvas { w: render.w, h: render.h, rgb: render.rgb.clone() };
    for i in 0..out.w * out.h {
        let (x, y) = (i % out.w, i / out.w);
        let base = out.get(x, y);
        let c = match (model[i], refm[i]) {
            (false, true) => mix(base, MISSING, 0.65),
            (true, false) => mix(base, EXTRA, 0.65),
            (false, false) => mix(base, BG, 0.5),
            (true, true) => base,
        };
        out.set(x, y, if edges[i] { EDGE } else { c });
    }
    out
}

/// One row: header labels over equally sized panels.
pub fn compose_row(panels: &[(String, Canvas)]) -> Canvas {
    let w = panels.iter().map(|(_, c)| c.w).sum::<usize>() + GAP * (panels.len().saturating_sub(1));
    let h = HEADER + panels.iter().map(|(_, c)| c.h).max().unwrap_or(0);
    let mut out = Canvas::new(w, h);
    let mut x = 0;
    for (label, c) in panels {
        out.text(x + 4, 6, label, INK);
        out.blit(x, HEADER, c);
        x += c.w + GAP;
    }
    out
}

pub fn stack_rows(rows: &[Canvas]) -> Canvas {
    let w = rows.iter().map(|r| r.w).max().unwrap_or(1);
    let h = rows.iter().map(|r| r.h).sum::<usize>() + GAP * rows.len().saturating_sub(1);
    let mut out = Canvas::new(w, h.max(1));
    let mut y = 0;
    for r in rows {
        out.blit(0, y, r);
        y += r.h + GAP;
    }
    out
}

fn tri_count(mesh: &PolyMesh) -> usize {
    mesh.faces.iter().map(|f| f.verts.len().saturating_sub(2)).sum()
}

fn summary(scene: &Scene, mesh: &PolyMesh, part: Option<&str>) -> String {
    let bb = mesh.aabb();
    let (s, lo, hi) = (bb.size(), bb.min, bb.max);
    let mut parts: Vec<(String, usize)> = match part {
        Some(p) => vec![(p.to_string(), tri_count(mesh))],
        None => scene.part_names().into_iter().filter_map(|n| scene.get_part(&n).ok().map(|m| (n, tri_count(m)))).collect(),
    };
    parts.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let list: Vec<String> = parts.iter().take(24).map(|(n, t)| format!("{n} {t}")).collect();
    let more = if parts.len() > 24 { format!(", +{} more", parts.len() - 24) } else { String::new() };
    format!(
        "look {}: bbox {:.4} x {:.4} x {:.4} {} (X,Y,Z; min {:.4},{:.4},{:.4} max {:.4},{:.4},{:.4})\ntris {}: {}{more}",
        part.unwrap_or("scene"), s.x, s.y, s.z, scene.unit, lo.x, lo.y, lo.z, hi.x, hi.y, hi.z, tri_count(mesh), list.join(", ")
    )
}

/// Renderer options for one panel: `part` highlighted and framed unless isolated.
fn panel_options(o: &LookOptions, w: usize, h: usize) -> RenderOptions {
    let mut r = o.render.clone();
    (r.width, r.height) = (w, h);
    if let (Some(p), false) = (&o.part, o.isolate) {
        if r.highlight.is_empty() {
            r.highlight = vec![p.clone()];
        }
        if r.focus.is_empty() {
            r.focus = vec![p.clone()];
        }
    }
    r
}

/// The camera around (`az`, `el`) whose silhouette of `mesh` fits `rmask` (`w` wide) best: angles and
/// how strong the perspective is (model radius over eye distance, 0 = orthographic).
fn fit_view(mesh: &PolyMesh, az: f64, el: f64, rmask: &[bool], w: usize, fill_holes: bool) -> ([f64; 3], View) {
    let h = rmask.len() / w;
    let k = (160.0 / w.max(h) as f64).min(1.0);
    let (sw, sh) = (((w as f64 * k) as usize).max(1), ((h as f64 * k) as usize).max(1));
    let small = resize_mask(rmask, w, h, sw, sh);
    let bb = mesh.aabb();
    let r = mesh.verts.iter().map(|&p| (p - bb.center()).len()).fold(1e-9, f64::max);
    let view = |[az, el, q]: [f64; 3]| View { eye: (q > 0.0).then(|| (bb.center(), r / q)), ..View::new(az, el) };
    let score = |c: [f64; 3]| {
        let v = view(c);
        let Some(b) = mask_bbox(&small, sw) else { return 0.0 };
        let m = raster_mask(mesh, &v, sw, sh, fit_box(v.extents(mesh), b));
        iou(&if fill_holes { fill_enclosed(&m, sw, sh) } else { m }, &small)
    };
    let mut best = ([az, el, 0.0], score([az, el, 0.0]));
    let try_at = |c: [f64; 3], best: &mut ([f64; 3], f64)| {
        let c = [c[0], c[1].clamp(-89.0, 89.0), c[2].clamp(0.0, 0.8)];
        let s = score(c);
        if s > best.1 + 1e-6 {
            *best = (c, s);
            return true;
        }
        false
    };
    for da in [-30.0, -15.0, 0.0, 15.0, 30.0] {
        for de in [-15.0, 0.0, 15.0] {
            for q in [0.0, 0.3] {
                try_at([az + da, el + de, q], &mut best);
            }
        }
    }
    let mut step = 1.0;
    while step > 0.03 {
        let mut better = false;
        for d in [[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 0.15], [8.0, 0.0, 0.15], [0.0, 8.0, 0.15], [8.0, 8.0, 0.0]] {
            for sign in [step, -step] {
                let c = best.0;
                better |= try_at([c[0] + d[0] * sign, c[1] + d[1] * sign, c[2] + d[2] * sign], &mut best);
            }
        }
        if !better {
            step *= 0.5;
        }
    }
    (best.0, view(best.0))
}

/// Model panel from the look renderer. With `fixed`, the camera has exactly
/// that model-to-pixel transform (the projection `raster_mask` uses); else it frames itself.
fn shaded(scene: &Scene, o: &LookOptions, v: &str, w: usize, h: usize, fixed: Option<(&View, Transform)>, notes: &mut Vec<String>) -> Result<Canvas, String> {
    let mut r = panel_options(o, w, h);
    r.set_view(v)?;
    match fixed {
        Some((view, t)) => {
            r.ortho = Some(view.eye.is_none());
            r.target = Some(view.look_at(w, h, t));
            if let Some((c, dist)) = view.eye {
                r.target = Some(c.to_array());
                r.distance = Some(dist);
                r.center_px = Some([t.ox + c.dot(view.right) * t.s, t.oy - c.dot(view.up) * t.s]);
            }
            r.px_per_unit = Some(t.s);
            r.focus.clear();
        }
        None => r.zoom = o.zoom,
    }
    let img = scene.look_with(&r, None, o.part.as_deref().filter(|_| o.isolate)).map_err(|e| e.to_string())?;
    for n in &img.notes {
        if !notes.contains(n) {
            notes.push(n.clone());
        }
    }
    Ok(Canvas::from_image(&img))
}

fn calib_entry(calib: &Value, view: &str) -> Option<([u32; 4], Transform)> {
    let e = calib.get("views")?.get(view)?;
    let c = e.get("crop")?.as_array()?;
    let crop: Vec<u32> = c.iter().filter_map(|v| v.as_u64().map(|n| n as u32)).collect();
    let o = e.get("origin_px")?.as_array()?;
    let t = Transform { s: e.get("px_per_unit")?.as_f64()?, ox: o.first()?.as_f64()?, oy: o.get(1)?.as_f64()? };
    (crop.len() == 4 && t.s > 0.0).then(|| ([crop[0], crop[1], crop[2], crop[3]], t))
}

/// Most frames of one [`look_video`].
const MAX_FRAMES: f64 = 20_000.0;

/// Clip `name`, with the parts that only the clips of `o.before` move left where those stopped.
fn clip_of(scene: &Scene, o: &LookOptions, name: &str) -> Result<Animation, String> {
    let find = |n: &str| scene.animation(n).cloned().map_err(|e| format!("look: {e}"));
    let mut last: Option<(Animation, f64)> = None;
    let after = |clip: Animation, last: &Option<(Animation, f64)>| match last {
        Some((before, t)) => clip.after(before, *t),
        None => clip,
    };
    for (n, t) in &o.before {
        let clip = after(find(n)?, &last);
        check_time(&clip, *t)?;
        last = Some((clip, *t));
    }
    Ok(after(find(name)?, &last))
}

fn check_time(clip: &Animation, t: f64) -> Result<(), String> {
    let length = clip.length();
    if !(0.0..=length + TIME_SLACK).contains(&t) {
        return Err(format!("look: time {t} is outside animation '{}' (0..{length} s)", clip.name));
    }
    Ok(())
}

/// Draw every frame of clip `o.anim` and hand it to `emit`; returns a one-line summary.
///
/// The camera of each view is held for the whole clip: it fits all poses, so nothing leaves the
/// picture and the scale never changes. `orbit` turns it by that many degrees from first to last
/// frame. A clip that does not loop gets one more frame, so its last pose is shown.
pub fn look_video(scene: &Scene, o: &LookOptions, fps: f64, orbit: f64, mut emit: impl FnMut(&Canvas) -> Result<(), String>) -> Result<String, String> {
    let name = o.anim.as_deref().ok_or("look: a video needs anim=<clip>")?;
    let clip = &clip_of(scene, o, name)?;
    if o.reference.is_some() || o.sheet.is_some() || o.views.iter().any(|v| v.eq_ignore_ascii_case("sheet")) || o.time.is_some() {
        return Err("look: a video takes views, not ref, sheet or time".into());
    }
    if !(fps.is_finite() && fps > 0.0 && orbit.is_finite()) {
        return Err(format!("look: fps must be above 0 and orbit a number of degrees, got {fps} and {orbit}"));
    }
    let length = clip.length();
    let steps = (length * fps).round().max(1.0);
    if steps > MAX_FRAMES {
        return Err(format!("look: {steps} frames is too many (at most {MAX_FRAMES}); lower the fps"));
    }
    let frames = steps as usize + usize::from(!clip.looped);
    let turned = |i: usize| orbit * i as f64 / steps;

    let only = o.part.as_deref().filter(|_| o.isolate);
    let mut cameras = Vec::new();
    for v in &o.views {
        let mut r = panel_options(o, o.size, o.size);
        r.set_view(v)?;
        // A reference plane is placed by the model's bounds, which change with the pose.
        (r.zoom, r.refs) = (o.zoom, false);
        let framed = |n: &str| !r.hides(n, only) && only.is_none_or(|p| p == n) && (r.focus.is_empty() || r.focus.iter().any(|f| f == n));
        let pts = scene.clip_extent(clip, framed);
        let sweep: Vec<f64> = (0..if orbit == 0.0 { 1 } else { frames }).map(|i| r.az + turned(i)).collect();
        hold_camera(&mut r, &pts, &sweep).map_err(|e| format!("look: {e}"))?;
        cameras.push(r);
    }
    let mut stage = scene.clone();
    let mut size = (0, 0);
    for i in 0..frames {
        let t = (i as f64 / fps).min(length);
        scene.pose_into(&mut stage, clip, t);
        let mut panels = Vec::new();
        for (v, held) in o.views.iter().zip(&cameras) {
            let r = RenderOptions { az: held.az + turned(i), ..held.clone() };
            let img = stage.look_with(&r, None, only).map_err(|e| e.to_string())?;
            panels.push((format!("{v}  {name} {t:.2} s"), Canvas::from_image(&img)));
        }
        let rows: Vec<Canvas> = panels.chunks(o.render.sheet_cols(panels.len())).map(compose_row).collect();
        let frame = stack_rows(&rows);
        size = (frame.w, frame.h);
        emit(&frame)?;
    }
    Ok(format!("anim '{name}': {frames} frames of {}x{} at {fps} fps, clip {length} s{}", size.0, size.1, if orbit == 0.0 { String::new() } else { format!(", orbit {orbit} deg") }))
}

/// Render the look image. Reads the reference (and calibration) from disk; writes the
/// calibration only when `save_calib` is set.
pub fn look(scene: &Scene, o: &LookOptions) -> Result<LookOutput, String> {
    let Some(name) = &o.anim else {
        return if o.time.is_some() { Err("look: 'time' needs 'anim'".into()) } else { look_still(scene, o, "") };
    };
    let clip = clip_of(scene, o, name)?;
    let length = clip.length();
    let t = o.time.ok_or_else(|| format!("look: animation '{name}' needs a time, 0..{length} s"))?;
    check_time(&clip, t)?;
    let mut posed = scene.clone();
    scene.pose_into(&mut posed, &clip, t);
    let mut out = look_still(&posed, o, &format!("  {name} {t} s"))?;
    let before: String = o.before.iter().map(|(n, t)| format!(" after '{n}' at {t} s")).collect();
    out.text = format!("anim '{name}' at {t} of {length} s{before}\n{}", out.text);
    Ok(out)
}

/// The renderer's parts (minus `hide` and colliders; turned Z-up in a Y-up scene), so the IoU mask matches.
fn seen_mesh(scene: &Scene, o: &LookOptions) -> Result<PolyMesh, String> {
    let mut mesh: Option<PolyMesh> = None;
    for (n, m) in scene.view_parts(&o.render, o.part.as_deref()).map_err(|e| e.to_string())? {
        if o.part.as_deref().is_none_or(|p| p == n) {
            match &mut mesh {
                None => mesh = Some((*m).clone()),
                Some(a) => a.append_mesh(&m),
            }
        }
    }
    let mesh = match (mesh, o.part.as_deref()) {
        (Some(m), _) => m,
        (None, Some(p)) => {
            scene.merged_mesh(Some(p)).map_err(|e| e.to_string())?;
            return Err(format!("look: part '{p}' is hidden"));
        }
        (None, None) => return Err("look: nothing to render (empty mesh)".into()),
    };
    if mesh.faces.is_empty() {
        return Err("look: nothing to render (empty mesh)".into());
    }
    Ok(mesh)
}

/// `mesh` of the renderer back in the script's axes.
fn authored(scene: &Scene, mesh: &PolyMesh) -> PolyMesh {
    let mut m = mesh.clone();
    if scene.export_settings.y_up {
        m.verts.iter_mut().for_each(|v| *v = Vec3::new(v.x, v.z, -v.y));
    }
    m
}

/// One model of [`look_tiles`]: `scene` without the parts `hide`.
pub struct Tile<'a> {
    pub label: String,
    pub scene: &'a Scene,
    pub hide: Vec<String>,
}

/// Several models in one picture, each framed on its own: a tile per model and view.
pub fn look_tiles(tiles: &[Tile], o: &LookOptions) -> Result<LookOutput, String> {
    if o.reference.is_some() || o.anim.is_some() || o.part.is_some() || o.sheet.as_deref().is_some_and(|s| s != PARTS_SHEET) {
        return Err("look: several models in one picture do not go with 'ref', 'anim', 'part' or a sheet of views; give the views with 'view'".into());
    }
    let size = o.tile.unwrap_or(o.size.min(SHEET_TILE));
    let (mut lines, mut notes, mut panels) = (Vec::new(), Vec::new(), Vec::new());
    for t in tiles {
        let mut one = o.clone();
        one.render.hide.extend(t.hide.iter().cloned());
        let mesh = authored(t.scene, &seen_mesh(t.scene, &one).map_err(|e| format!("{}: {e}", t.label))?);
        let s = mesh.aabb().size();
        lines.push(format!("{}: {:.4} x {:.4} x {:.4} {}, tris {}", t.label, s.x, s.y, s.z, t.scene.unit, tri_count(&mesh)));
        for v in &o.views {
            let label = if o.views.len() > 1 { format!("{} {v}", t.label) } else { t.label.clone() };
            panels.push((label, shaded(t.scene, &one, v, size, size, None, &mut notes)?));
        }
    }
    let cols = match o.views.len() {
        1 => o.render.sheet_cols(panels.len()),
        n => o.render.cols.unwrap_or(n),
    };
    let rows: Vec<Canvas> = panels.chunks(cols.max(1)).map(compose_row).collect();
    lines.extend(notes.iter().map(|n| format!("note: {n}")));
    Ok(LookOutput { png: stack_rows(&rows).png(), text: lines.join("\n"), ious: Vec::new(), misses: Vec::new() })
}

/// `caption` goes after the view name above each panel.
fn look_still(scene: &Scene, o: &LookOptions, caption: &str) -> Result<LookOutput, String> {
    if o.sheet.as_deref() == Some(PARTS_SHEET) {
        let names: Vec<String> = scene.view_parts(&o.render, None).map_err(|e| e.to_string())?.into_iter().map(|(n, _)| n).collect();
        let model = |n: &str| scene.part_group(n).and_then(|g| g.split('/').next()).unwrap_or(n).to_string();
        let mut tiles: Vec<Tile> = Vec::new();
        for n in &names {
            let label = model(n);
            if !tiles.iter().any(|t| t.label == label) {
                let hide = names.iter().filter(|m| model(m) != label).cloned().collect();
                tiles.push(Tile { label, scene, hide });
            }
        }
        return look_tiles(&tiles, o);
    }
    let mesh = seen_mesh(scene, o)?;
    let y_up = scene.export_settings.y_up;
    let mut lines = vec![summary(scene, &authored(scene, &mesh), o.part.as_deref())];
    if y_up {
        lines.push("axes: y_up (bbox in script coordinates, +Y up, front +Z)".into());
    }
    let refs = scene.refimages().len();
    if refs > 0 {
        lines.push(format!("refimage planes: {refs} ({})", if o.render.refs { "shown; no_ref=true hides" } else { "hidden" }));
    }
    let mut notes = Vec::new();
    let mut ious = Vec::new();
    let mut misses = Vec::new();
    let mut rows = Vec::new();
    let sheet = o.sheet.clone().or_else(|| (o.views.len() == 1 && o.views[0].eq_ignore_ascii_case("sheet")).then(|| DEFAULT_SHEET.to_string()));
    let Some(ref_path) = &o.reference else {
        if o.save_calib || !o.crops.is_empty() {
            return Err("look: save_calib / ref_crop need 'ref'".into());
        }
        if let Some(tiles) = sheet {
            let tile = o.tile.unwrap_or(o.size.min(SHEET_TILE));
            let mut r = panel_options(o, tile, tile);
            r.zoom = o.zoom;
            r.info = true;
            let img = scene.look_with(&r, Some(&tiles), o.part.as_deref().filter(|_| o.isolate)).map_err(|e| e.to_string())?;
            lines.extend(img.notes.iter().map(|n| format!("note: {n}")));
            lines.push(format!("sheet {} ({} cols, {tile} px tiles)", tiles, r.sheet_cols(sheet_tiles(&tiles).len())));
            return Ok(LookOutput { png: img.to_png(), text: lines.join("\n"), ious, misses: Vec::new() });
        }
        let mut panels = Vec::new();
        for v in &o.views {
            let (az, el) = view_angles(v)?;
            let mut r = o.render.clone();
            r.set_view(v)?;
            let proj = if r.ortho.unwrap_or(r.named_view.is_some()) { "ortho" } else { "persp" };
            panels.push((format!("{v}  az {az:.0} el {el:.0} {proj}{caption}"), shaded(scene, o, v, o.size, o.size, None, &mut notes)?));
        }
        let cols = o.render.sheet_cols(panels.len());
        rows.extend(panels.chunks(cols).map(compose_row));
        lines.extend(notes.iter().map(|n| format!("note: {n}")));
        let png = stack_rows(&rows).png();
        return Ok(LookOutput { png, text: lines.join("\n"), ious, misses: Vec::new() });
    };
    if sheet.is_some() {
        return Err("look: a contact sheet cannot be compared with 'ref'; give orthographic views instead".into());
    }

    if o.save_calib && o.align == Align::Fit {
        return Err("look: a found camera is not stored; leave out save_calib with align=fit".into());
    }
    let img = png::decode(&std::fs::read(ref_path).map_err(|e| format!("look: read {}: {e}", ref_path.display()))?)
        .map_err(|e| format!("look: {}: {e}", ref_path.display()))?;
    if !o.crops.is_empty() && o.crops.len() != o.views.len() {
        return Err(format!("look: {} ref_crop box(es) for {} view(s); give one per view or none", o.crops.len(), o.views.len()));
    }
    let calib_path = o.calib_path();
    let mut calib: Value = match calib_path.as_deref().filter(|p| p.exists()) {
        Some(p) => serde_json::from_slice(&std::fs::read(p).map_err(|e| format!("look: read {}: {e}", p.display()))?)
            .map_err(|e| format!("look: calibration {}: {e}", p.display()))?,
        None if o.align == Align::Calib => {
            return Err(format!("look: align=calib but no calibration file {}", calib_path.as_deref().map(Path::display).map(|d| d.to_string()).unwrap_or_default()))
        }
        None => json!({ "views": {} }),
    };
    let mut fitted: Vec<(&String, f64)> = Vec::new();
    for (i, v) in o.views.iter().enumerate() {
        let (az, el) = view_angles(v)?;
        let mut view = View::new(az, el);
        let stored = if matches!(o.align, Align::Bbox | Align::Fit) { None } else { calib_entry(&calib, v) };
        let given = o.crops.get(i).copied();
        let use_calib = match (o.align, stored) {
            (Align::Calib, None) => return Err(format!("look: no calibration for view '{v}' in the calibration file")),
            (Align::Calib, Some(_)) => true,
            (_, Some((c, _))) => given.is_none_or(|g| g == c),
            _ => false,
        };
        let crop = given.or(stored.map(|s| s.0)).unwrap_or([0, 0, img.w as u32, img.h as u32]);
        let refc = crop_image(&img, crop)?;
        let rmask = reference_mask(&refc, o.thresh, o.fill_holes);
        let rbox = mask_bbox(&rmask, refc.w).ok_or_else(|| format!("look: reference crop for '{v}' has no object pixels (raise contrast or lower thresh)"))?;
        let opaque = refc.px.iter().all(|p| p[3] >= 250);
        let (mut found, mut from) = (String::new(), v.clone());
        if o.align == Align::Fit {
            let ([az, el, q], v) = fit_view(&mesh, az, el, &rmask, refc.w, o.fill_holes && opaque);
            view = v;
            from = format!("{az},{el}");
            found = format!(" | camera found: az {az:.1} el {el:.1}, ");
            found += &if q > 0.0 { format!("perspective, eye {:.1} model radii away", 1.0 / q) } else { "orthographic".into() };
        }
        let t = match stored.filter(|_| use_calib) {
            Some((_, t)) => t,
            None => fit_box(view.extents(&mesh), rbox),
        };
        if o.save_calib {
            calib["views"][v.as_str()] = json!({ "crop": crop, "px_per_unit": t.s, "origin_px": [t.ox, t.oy], "view": [az, el] });
        }
        // Display scale: panel width = size, height capped by the renderer's 2048 limit.
        let k = (o.size as f64 / refc.w as f64).min(2048.0 / refc.h as f64);
        let (w, h) = (((refc.w as f64 * k).round() as usize).max(1), ((refc.h as f64 * k).round() as usize).max(1));
        let td = t.scaled(k);
        let mut mmask = raster_mask(&mesh, &view, w, h, td);
        // Holes were filled in an opaque reference: fill them in the model too, or every real
        // opening reads as missing.
        if o.fill_holes && opaque {
            mmask = fill_enclosed(&mmask, w, h);
        }
        let rmask_d = resize_mask(&rmask, refc.w, refc.h, w, h);
        let score = iou(&mmask, &rmask_d);
        let union = mmask.iter().zip(&rmask_d).filter(|(a, b)| **a || **b).count().max(1) as f64;
        let missing = rmask_d.iter().zip(&mmask).filter(|(r, m)| **r && !**m).count() as f64 / union * 100.0;
        let extra = mmask.iter().zip(&rmask_d).filter(|(m, r)| **m && !**r).count() as f64 / union * 100.0;
        let how = match o.align {
            Align::Fit => "camera",
            _ if use_calib => "calib",
            _ => "bbox",
        };
        misses.push(miss_regions(&mmask, &rmask_d, w, &view, y_up));
        if !o.text_only {
            let model_img = shaded(scene, o, &from, w, h, Some((&view, td)), &mut notes)?;
            let ref_disp = resize(&refc, w, h);
            let ov = overlay(&model_img, &mmask, &rmask_d, &reference_edges(&ref_disp, &rmask_d));
            let ov_label = format!("overlay IoU {score:.3}");
            let panels = if o.overlay_only {
                vec![(format!("{v} {ov_label}"), ov)]
            } else {
                vec![(format!("reference {v}"), Canvas::from_rgba(&ref_disp)), (format!("model ({how} fit)"), model_img), (ov_label, ov)]
            };
            rows.push(compose_row(&panels));
        }
        lines.push(format!(
            "{v}: IoU {score:.3} | align {how}, {:.4} px/{}, origin px {:.1},{:.1} | crop {},{},{},{} | red missing {missing:.1}% blue extra {extra:.1}% of union{found}",
            t.s, scene.unit, t.ox, t.oy, crop[0], crop[1], crop[2], crop[3]
        ));
        ious.push((v.clone(), score));
        if !use_calib && o.align != Align::Fit {
            fitted.push((v, t.s));
        }
    }
    let by_scale = |a: &&(&String, f64), b: &&(&String, f64)| a.1.total_cmp(&b.1);
    if let (Some(lo), Some(hi)) = (fitted.iter().min_by(by_scale), fitted.iter().max_by(by_scale)) {
        if hi.1 > lo.1 * 1.05 {
            notes.push(format!(
                "bbox fit scales each view on its own: {} at {:.4} px/{u}, {} at {:.4}; if the reference draws them at one scale, \
the model's proportions are off by {:.0}% although each IoU may look fine",
                lo.0, lo.1, hi.0, hi.1, (hi.1 / lo.1 - 1.0) * 100.0, u = scene.unit
            ));
        }
    }
    if o.save_calib {
        let p = calib_path.ok_or("look: no calibration path")?;
        let body = serde_json::to_string_pretty(&calib).map_err(|e| e.to_string())?;
        std::fs::write(&p, body).map_err(|e| format!("look: write {}: {e}", p.display()))?;
        lines.push(format!("calibration saved: {}", p.display()));
    }
    lines.extend(notes.iter().map(|n| format!("note: {n}")));
    lines.push("overlay: red = reference only (missing on model), blue = model only (extra), green = reference edges".into());
    let png = if o.text_only { Vec::new() } else { stack_rows(&rows).png() };
    Ok(LookOutput { png, text: lines.join("\n"), ious, misses })
}

/// Coarse 3x3 cells of the union box with the most red (reference only) and blue (model only)
/// pixels, named by image position and the script axis that way, e.g.
/// `missing top-right (+Y +Z) 4.1%, extra bottom (-Y) 1.2%` (percent of the union).
fn miss_regions(model: &[bool], refm: &[bool], w: usize, view: &View, y_up: bool) -> String {
    let union: Vec<bool> = model.iter().zip(refm).map(|(a, b)| *a || *b).collect();
    let Some([x0, y0, x1, y1]) = mask_bbox(&union, w) else { return String::new() };
    let total = union.iter().filter(|u| **u).count().max(1) as f64;
    let (mut miss, mut extra) = ([0usize; 9], [0usize; 9]);
    for (i, (&m, &r)) in model.iter().zip(refm).enumerate() {
        if m == r {
            continue;
        }
        let (x, y) = ((i % w) as f64 + 0.5, (i / w) as f64 + 0.5);
        let cx = (((x - x0) / (x1 - x0) * 3.0) as usize).min(2);
        let cy = (((y - y0) / (y1 - y0) * 3.0) as usize).min(2);
        if r { miss[cy * 3 + cx] += 1 } else { extra[cy * 3 + cx] += 1 }
    }
    // Script axis of an image direction (the view is Z-up; a y_up script has Y up, front +Z).
    let axis = |d: Vec3| {
        let d = if y_up { Vec3::new(d.x, d.z, -d.y) } else { d };
        let (i, c) = [d.x, d.y, d.z].into_iter().enumerate().max_by(|a, b| a.1.abs().total_cmp(&b.1.abs())).unwrap_or((0, 0.0));
        format!("{}{}", if c < 0.0 { '-' } else { '+' }, ['X', 'Y', 'Z'][i])
    };
    let name = |cell: usize| {
        let (row, col) = (cell / 3, cell % 3);
        let pos = match (["top", "", "bottom"][row], ["left", "", "right"][col]) {
            ("", "") => "center".to_string(),
            (r, "") => r.to_string(),
            ("", c) => c.to_string(),
            (r, c) => format!("{r}-{c}"),
        };
        let mut dirs = Vec::new();
        if row != 1 {
            dirs.push(axis(if row == 0 { view.up } else { view.up * -1.0 }));
        }
        if col != 1 {
            dirs.push(axis(if col == 2 { view.right } else { view.right * -1.0 }));
        }
        if dirs.is_empty() { pos } else { format!("{pos} ({})", dirs.join(" ")) }
    };
    let mut out = Vec::new();
    for (label, cells) in [("missing", miss), ("extra", extra)] {
        let (cell, n) = cells.iter().copied().enumerate().max_by_key(|c| c.1).unwrap_or((0, 0));
        let pct = n as f64 / total * 100.0;
        if pct >= 0.5 {
            out.push(format!("{label} {} {pct:.1}%", name(cell)));
        }
    }
    out.join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_parse_and_reject() {
        let mut o = LookOptions::default();
        o.set("view", "left; 30,20 | 34").unwrap();
        assert_eq!(o.views, ["left", "30,20", "34"]);
        o.set("ref_crop", "30,637,463,243;1,2,3,4").unwrap();
        assert_eq!(o.crops, [[30, 637, 463, 243], [1, 2, 3, 4]]);
        o.set("compare", "overlay").unwrap();
        assert!(o.overlay_only);
        o.set("fill_holes", "false").unwrap();
        assert!(!o.fill_holes);
        o.set("align", "calib").unwrap();
        assert_eq!(o.align, Align::Calib);
        o.set("ref", "a/sheet.png").unwrap();
        assert_eq!(o.calib_path().unwrap(), PathBuf::from("a/sheet.png.calib.json"));
        assert!(o.set("view", "sideways").is_err());
        assert!(o.set("ref_crop", "1,2,0,4").is_err());
        assert!(o.set("size", "12").is_err());
        assert!(o.set("zoom", "-1").is_err());
        assert!(o.set("camera", "x").unwrap_err().contains("valid: view"));
        assert_eq!(view_angles("34").unwrap(), (-35.0, 20.0));
        o.set("highlight", "a;b").unwrap();
        o.set("wire", "true").unwrap();
        o.set("no_ref", "true").unwrap();
        assert_eq!(o.render.highlight, ["a", "b"]);
        assert!(o.render.wireframe && !o.render.refs);
        o.set("view", "sheet").unwrap();
        assert!(o.set("view", "sheet;left").is_err());
        o.set("sheet", "34,left").unwrap();
        assert_eq!(o.sheet.as_deref(), Some("34,left"));
        assert!(o.set("sheet", "34,sideways").is_err());
    }

    #[test]
    fn colliders_are_drawn_on_request_and_hide_takes_masks() {
        let mut scene = Scene::new();
        for name in ["Lid", "Lid_col-convcolonly", "Base_col-colonly", "Hook-convcol"] {
            scene.set_part(name, crate::primitives::make_box(1.0, 1.0, 1.0, 1)).unwrap();
        }
        let drawn = |set: &[(&str, &str)], only: Option<&str>| {
            let mut o = LookOptions::default();
            set.iter().for_each(|(k, v)| o.set(k, v).unwrap());
            scene.view_parts(&o.render, only).map(|p| p.into_iter().map(|(n, _)| n).collect::<Vec<_>>().join(" ")).map_err(|e| e.to_string())
        };
        // `-convcol` keeps its mesh in game, so it stays in view.
        assert_eq!(drawn(&[], None).unwrap(), "Lid Hook-convcol");
        assert_eq!(drawn(&[("colliders", "true")], None).unwrap().split(' ').count(), 4);
        assert_eq!(drawn(&[("highlight", "Lid_col-convcolonly")], None).unwrap(), "Lid Lid_col-convcolonly Hook-convcol");
        assert_eq!(drawn(&[], Some("Base_col-colonly")).unwrap(), "Lid Base_col-colonly Hook-convcol");
        assert_eq!(drawn(&[("colliders", "true"), ("hide", "*_col*,H*k-*")], None).unwrap(), "Lid");
        assert_eq!(drawn(&[("hide", "Lid_col-convcolonly")], None).unwrap(), "Lid Hook-convcol");
        assert!(drawn(&[("hide", "*x*")], None).unwrap_err().contains("unknown part '*x*'"));
        assert!(drawn(&[("hide", "*")], None).unwrap_err().contains("every part is hidden"));
    }

    #[test]
    fn hide_cols_tile_and_y_up() {
        let mut scene = Scene::new();
        scene.set_part("a", crate::primitives::make_box(1.0, 3.0, 1.0, 1)).unwrap();
        let mut b = crate::primitives::make_box(1.0, 1.0, 1.0, 2);
        b.verts.iter_mut().for_each(|p| p.x += 3.0);
        scene.set_part("b", b).unwrap();
        let dims_in = |scene: &Scene, o: &LookOptions| {
            let r = look(scene, o).unwrap();
            let img = png::decode(&r.png).unwrap();
            (img.w, img.h, r.text)
        };
        let dims = |o: &LookOptions| dims_in(&scene, o);
        let mut o = LookOptions::default();
        o.set("size", "64").unwrap();
        o.set("view", "sheet").unwrap();
        assert_eq!((dims(&o).0, dims(&o).1), (192, 128), "6 tiles, 3 per row, tile = size");
        o.set("cols", "2").unwrap();
        o.set("tile", "80").unwrap();
        assert_eq!((dims(&o).0, dims(&o).1), (160, 240));
        // Several views wrap at `cols` too.
        let mut v = LookOptions::default();
        v.set("size", "64").unwrap();
        v.set("view", "front;left;top;right").unwrap();
        v.set("cols", "2").unwrap();
        let (w, h, _) = dims(&v);
        assert!(w < 3 * 64 && h > 2 * 64, "2x2 panels: {w}x{h}");
        // hide: the bbox and image leave the part out; unknown or all-hidden is an error.
        v.set("hide", "b").unwrap();
        assert!(dims(&v).2.contains("bbox 1.0000 x 3.0000 x 1.0000"), "{}", dims(&v).2);
        v.set("hide", "nope").unwrap();
        assert!(look(&scene, &v).is_err());
        v.set("hide", "a,b").unwrap();
        assert!(look(&scene, &v).is_err());
        // y_up: the renderer turns the scene Z-up (Y height becomes Z), the text keeps script axes.
        scene.export_settings.y_up = true;
        v.set("hide", "b").unwrap();
        let parts = scene.view_parts(&v.render, None).unwrap();
        let bb = parts[0].1.aabb();
        assert!((bb.size().z - 3.0).abs() < 1e-9 && (bb.size().y - 1.0).abs() < 1e-9);
        let text = dims_in(&scene, &v).2;
        assert!(text.contains("bbox 1.0000 x 3.0000 x 1.0000") && text.contains("axes: y_up"), "{text}");
    }

    fn rgba(w: usize, h: usize, f: impl Fn(usize, usize) -> [u8; 4]) -> png::Rgba {
        png::Rgba { w, h, px: (0..w * h).map(|i| f(i % w, i / w)).collect() }
    }

    #[test]
    fn reference_mask_fills_holes_only_when_asked() {
        // Grey background, white ring 20..80 with a background-coloured hole 40..60.
        let img = rgba(100, 100, |x, y| {
            let ring = (20..80).contains(&x) && (20..80).contains(&y);
            let hole = (40..60).contains(&x) && (40..60).contains(&y);
            if ring && !hole { [255, 255, 255, 255] } else { [60, 60, 60, 255] }
        });
        let filled = reference_mask(&img, 15.0, true);
        let open = reference_mask(&img, 15.0, false);
        assert!(filled[50 * 100 + 50] && !open[50 * 100 + 50]);
        assert!(filled[30 * 100 + 30] && open[30 * 100 + 30] && !filled[5 * 100 + 5]);
        assert_eq!(mask_bbox(&filled, 100), Some([20.0, 20.0, 80.0, 80.0]));
    }

    #[test]
    fn fit_box_maps_extents_onto_box() {
        let t = fit_box([-1.0, 1.0, -0.5, 0.5], [10.0, 20.0, 110.0, 70.0]);
        assert!((t.s - 50.0).abs() < 1e-9);
        // u=-1 -> x=10, v=+0.5 -> y=20 (image y down).
        assert!((t.ox + -1.0 * t.s - 10.0).abs() < 1e-9 && (t.oy - 0.5 * t.s - 20.0).abs() < 1e-9);
    }

    #[test]
    fn compose_and_overlay_colours() {
        let render = Canvas::new(4, 1);
        let ov = overlay(&render, &[true, false, true, false], &[true, true, false, false], &[false; 4]);
        assert_eq!(ov.get(0, 0), BG);
        assert_eq!(ov.get(1, 0), mix(BG, MISSING, 0.65));
        assert_eq!(ov.get(2, 0), mix(BG, EXTRA, 0.65));
        let row = compose_row(&[("A".into(), Canvas::new(10, 5)), ("B".into(), Canvas::new(10, 7))]);
        assert_eq!((row.w, row.h), (10 + GAP + 10, HEADER + 7));
        assert_ne!(row.get(6, 6), BG, "label ink drawn");
        let png_bytes = stack_rows(&[row, Canvas::new(3, 3)]).png();
        let back = png::decode(&png_bytes).unwrap();
        assert_eq!((back.w, back.h), (26, HEADER + 7 + GAP + 3));
    }

    #[test]
    fn look_against_a_reference_of_itself_scores_high() {
        let mut scene = Scene::new();
        let mut cube = crate::primitives::make_box(2.0, 1.0, 1.0, 1);
        cube.verts.iter_mut().for_each(|p| p.z += 3.0);
        scene.set_part("box", cube).unwrap();
        let dir = std::env::temp_dir().join(format!("schnapps-look-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // Reference: a 2:1 white rectangle on grey, with margin, inside a larger sheet.
        let sheet = rgba(300, 200, |x, y| if (120..220).contains(&x) && (80..130).contains(&y) { [240, 240, 240, 255] } else { [70, 70, 70, 255] });
        let rgb: Vec<u8> = sheet.px.iter().flat_map(|p| [p[0], p[1], p[2]]).collect();
        let ref_path = dir.join("sheet.png");
        std::fs::write(&ref_path, crate::render::encode_png_rgb(300, 200, rgb)).unwrap();
        let mut o = LookOptions::default();
        o.set("view", "front").unwrap();
        o.set("ref", ref_path.to_str().unwrap()).unwrap();
        o.set("ref_crop", "100,60,140,90").unwrap();
        o.set("size", "280").unwrap();
        o.set("save_calib", "true").unwrap();
        let out = look(&scene, &o).unwrap();
        assert!(out.ious[0].1 > 0.95, "{}", out.text);
        assert!(out.text.contains("tris 12: box 12"), "{}", out.text);
        let img = png::decode(&out.png).unwrap();
        assert_eq!(img.w, 3 * 280 + 2 * GAP);
        // Calibration round trip: the stored transform reproduces the fit.
        let mut o2 = LookOptions::default();
        o2.set("view", "front").unwrap();
        o2.set("ref", ref_path.to_str().unwrap()).unwrap();
        o2.set("align", "calib").unwrap();
        o2.set("size", "280").unwrap();
        let out2 = look(&scene, &o2).unwrap();
        assert!(out2.text.contains("align calib"), "{}", out2.text);
        assert!((out2.ious[0].1 - out.ious[0].1).abs() < 1e-9);

        // A frame against a reference of a frame: the opening is not missing material. The right
        // view of the same sheet is drawn wider than the model is deep: the fit hides it, the note tells.
        let frame = crate::boolean::boolean_op(
            &crate::primitives::make_box(1.0, 1.0, 1.0, 1),
            &crate::primitives::make_box(0.5, 2.0, 0.5, 2),
            crate::boolean::BoolOp::Difference,
            None,
            3,
        )
        .unwrap();
        let mut scene = Scene::new();
        scene.set_part("frame", frame).unwrap();
        let sheet = rgba(300, 120, |x, y| {
            let hole = (35..85).contains(&x) && (35..85).contains(&y);
            let front = (10..110).contains(&x) && (10..110).contains(&y) && !hole;
            let right = (160..220).contains(&x) && (20..80).contains(&y);
            if front || right { [240, 240, 240, 255] } else { [70, 70, 70, 255] }
        });
        let rgb: Vec<u8> = sheet.px.iter().flat_map(|p| [p[0], p[1], p[2]]).collect();
        std::fs::write(&ref_path, crate::render::encode_png_rgb(300, 120, rgb)).unwrap();
        let mut o = LookOptions::default();
        o.set("view", "front;right").unwrap();
        o.set("ref", ref_path.to_str().unwrap()).unwrap();
        o.set("ref_crop", "0,0,120,120;140,0,100,100").unwrap();
        o.set("align", "bbox").unwrap();
        let out = look(&scene, &o).unwrap();
        assert!(out.ious[0].1 > 0.95, "{}", out.text);
        assert!(out.text.contains("note: bbox fit scales each view on its own: right at 60"), "{}", out.text);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn fit_finds_the_camera_of_a_perspective_picture() {
        let mut m = crate::primitives::make_box(2.0, 1.0, 0.6, 1);
        let mut top = crate::primitives::make_box(0.5, 0.5, 0.8, 1);
        top.verts.iter_mut().for_each(|p| *p = *p + Vec3::new(0.6, 0.0, 0.7));
        m.append_mesh(&top);
        let c = m.aabb().center();
        let shot = View { eye: Some((c, 3.0)), ..View::new(-48.0, 27.0) };
        let (w, h) = (240, 200);
        let photo = raster_mask(&m, &shot, w, h, fit_box(shot.extents(&m), [20.0, 20.0, 220.0, 180.0]));
        let px = |v: &View| iou(&raster_mask(&m, v, w, h, fit_box(v.extents(&m), mask_bbox(&photo, w).unwrap())), &photo);
        assert!(px(&View::new(-35.0, 20.0)) < 0.9, "the plain view does not fit");
        let ([az, el, q], v) = fit_view(&m, -35.0, 20.0, &photo, w, true);
        assert!(px(&v) > 0.97, "az {az} el {el} q {q}: {}", px(&v));
        assert!((az + 48.0).abs() < 4.0 && (el - 27.0).abs() < 4.0 && q > 0.15, "az {az} el {el} q {q}");
        // Through `look`: the model panel shows the found camera, not the view that was asked for.
        let mut scene = Scene::new();
        scene.set_part("a", m).unwrap();
        let file = std::env::temp_dir().join(format!("schnapps-look-fit-{}.png", std::process::id()));
        let rgb = photo.iter().flat_map(|&on| [if on { 240 } else { 40 }; 3]).collect();
        std::fs::write(&file, crate::render::encode_png_rgb(w, h, rgb)).unwrap();
        let mut o = LookOptions::default();
        for (k, val) in [("ref", file.to_str().unwrap()), ("align", "fit"), ("size", "240"), ("bg", "white"), ("outline", "false"), ("ao", "false")] {
            o.set(k, val).unwrap();
        }
        o.render.scale_bar = false;
        let out = look(&scene, &o).unwrap();
        std::fs::remove_file(&file).ok();
        assert!(out.ious[0].1 > 0.97 && out.text.contains("camera found: az -4"), "{}", out.text);
        let img = png::decode(&out.png).unwrap();
        let panel: Vec<bool> = (0..w * h).map(|i| img.px[(i / w + HEADER) * img.w + w + GAP + i % w][..3].iter().any(|&c| c < 250)).collect();
        assert!(iou(&panel, &photo) > 0.95, "{}", iou(&panel, &photo));
    }

    #[test]
    fn the_shaded_panel_shares_the_found_camera() {
        // The mask and the renderer must put a corner on the same pixel, off centre and in perspective.
        let mut scene = Scene::new();
        let m = crate::primitives::make_box(1.0, 1.0, 1.0, 1);
        scene.set_part("a", m.clone()).unwrap();
        let v = View { eye: Some((m.aabb().center(), 3.0)), ..View::new(-30.0, 20.0) };
        let t = Transform { s: 60.0, ox: 90.0, oy: 70.0 };
        let mut o = LookOptions::default();
        for (k, val) in [("bg", "white"), ("outline", "false"), ("ao", "false")] {
            o.set(k, val).unwrap();
        }
        o.render.scale_bar = false;
        let img = shaded(&scene, &o, "-30,20", 200, 160, Some((&v, t)), &mut Vec::new()).unwrap();
        let drawn: Vec<bool> = img.rgb.chunks(3).map(|p| p.iter().any(|&c| c < 250)).collect();
        assert!(iou(&drawn, &raster_mask(&m, &v, 200, 160, t)) > 0.97);
    }

    #[test]
    fn one_tile_per_model() {
        let mut scene = Scene::new();
        for n in ["a", "b", "c"] {
            scene.set_part(n, crate::primitives::make_box(1.0, 1.0, 1.0, 1)).unwrap();
        }
        scene.set_part_group("b", "pair").unwrap();
        scene.set_part_group("c", "pair/deep").unwrap();
        let mut o = LookOptions::default();
        o.set("sheet", "parts").unwrap();
        o.set("tile", "64").unwrap();
        let out = look(&scene, &o).unwrap();
        assert_eq!(out.text.lines().map(|l| l.split(':').next().unwrap()).collect::<Vec<_>>(), ["a", "pair"], "{}", out.text);
        assert_eq!(png::decode(&out.png).unwrap().w, 2 * 64 + GAP);
        let tile = |label: &str| Tile { label: label.into(), scene: &scene, hide: Vec::new() };
        o.set("view", "34;left").unwrap();
        let out = look_tiles(&[tile("x"), tile("y"), tile("z")], &o).unwrap();
        let img = png::decode(&out.png).unwrap();
        assert_eq!((img.w, img.h), (2 * 64 + GAP, 3 * (64 + HEADER) + 2 * GAP));
        o.set("part", "a").unwrap();
        assert!(look(&scene, &o).is_err());
    }
}
