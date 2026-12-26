//! "Eyes" renderer: deterministic CPU preview of a whole scene with textures, any camera,
//! outlines, screen-space AO, wireframe, part highlight, labels, ground grid, scale bar,
//! reference image planes and multi-view contact sheets.
//!
//! Colour handling follows glTF: material colours, `COLOR_0` and base-colour textures are
//! stored/authored as sRGB and converted to linear, multiplied and lit in linear light, and
//! the result is encoded back to sRGB. Units: positions are model units; `meters_per_unit`
//! only labels the scale bar.

use super::font;
use super::png_decode::{decode_png, png_size, Rgba8};
use crate::export::{linear_to_srgb, srgb_to_linear};
use crate::math::{Aabb, Vec3};
use crate::mesh::{PolyMesh, Texture};
use std::collections::HashMap;

/// One named part to draw.
pub struct LookPart<'a> {
    pub name: &'a str,
    pub mesh: &'a PolyMesh,
}

/// A viewport-only reference image plane (`refimage(...)`), aligned to an orthographic view.
#[derive(Debug, Clone)]
pub struct RefImage {
    /// `front|back|left|right|top|bottom`.
    pub view: String,
    pub image: Texture,
    /// Crop rectangle in image pixels `(x, y, w, h)`, y down.
    pub crop: [f64; 4],
    /// Plane width and height in model units (the crop maps onto it).
    pub size: [f64; 2],
    /// Plane centre in model units; `None` = the model's bounding-box centre, pushed out to the
    /// view's camera side of the model.
    pub center: Option<[f64; 3]>,
    pub opacity: f32,
    /// Draw only where no model surface is (behind the model); `false` overlays it on top.
    pub behind: bool,
    /// In-plane rotation of the image, degrees counter-clockwise as seen in its view
    /// (`size` stays the crop's own width x height).
    pub rot: f64,
    /// Mirror the image left-right (e.g. a LEFT drawing on the right view).
    pub flip: bool,
}

/// Size of a reference plane: explicit model-unit size (`w` or `h` may be 0 = keep aspect),
/// or image pixels per model unit.
#[derive(Debug, Clone, Copy)]
pub enum RefSize {
    Size(f64, f64),
    PxPerUnit(f64),
}

impl RefImage {
    pub fn new(
        view: &str,
        image: Texture,
        crop: Option<[f64; 4]>,
        size: RefSize,
        center: Option<[f64; 3]>,
        opacity: f32,
        behind: bool,
    ) -> Result<Self, String> {
        let view = view.trim().to_ascii_lowercase();
        if !matches!(view.as_str(), "front" | "back" | "left" | "right" | "top" | "bottom") {
            return Err(format!("refimage: view '{view}' must be front|back|left|right|top|bottom"));
        }
        if image.mime != "image/png" {
            return Err("refimage: only PNG images are supported".into());
        }
        let (iw, ih) = png_size(&image.data)?;
        let crop = crop.unwrap_or([0.0, 0.0, iw as f64, ih as f64]);
        if !(crop.iter().all(|v| v.is_finite()) && crop[2] > 0.0 && crop[3] > 0.0) {
            return Err("refimage: crop must be (x, y, w, h) with w, h > 0".into());
        }
        let aspect = crop[2] / crop[3];
        let size = match size {
            RefSize::Size(w, h) if w > 0.0 && h > 0.0 => [w, h],
            RefSize::Size(w, h) if w > 0.0 && h == 0.0 => [w, w / aspect],
            RefSize::Size(w, h) if w == 0.0 && h > 0.0 => [h * aspect, h],
            RefSize::PxPerUnit(s) if s > 0.0 && s.is_finite() => [crop[2] / s, crop[3] / s],
            _ => return Err("refimage: give size=(w, h) in metres (one may be 0) or scale=px_per_m > 0".into()),
        };
        if !(opacity.is_finite() && (0.0..=1.0).contains(&opacity)) {
            return Err("refimage: opacity must be 0..1".into());
        }
        Ok(Self { view, image, crop, size, center, opacity, behind, rot: 0.0, flip: false })
    }

    /// World corners top-left, top-right, bottom-right, bottom-left as seen in the plane's own
    /// view; `model` is the scene bounding box used when no centre was given.
    pub fn corners(&self, model: &Aabb) -> [Vec3; 4] {
        let (az, el) = named_view(&self.view).unwrap_or((0.0, 0.0));
        let (right, up, back) = view_basis(az, el);
        let c = match self.center {
            Some(c) => Vec3::from_array(c),
            None if model.is_valid() => {
                let half = model.size() * 0.5;
                let reach = half.x * back.x.abs() + half.y * back.y.abs() + half.z * back.z.abs();
                model.center() + back * (reach + 0.1 * model.size().len())
            }
            None => Vec3::ZERO,
        };
        let (s, c_) = self.rot.to_radians().sin_cos();
        let (right, up) = (right * c_ + up * s, up * c_ - right * s);
        let right = if self.flip { -right } else { right };
        let (r, u) = (right * (self.size[0] * 0.5), up * (self.size[1] * 0.5));
        [c - r + u, c + r + u, c + r - u, c - r - u]
    }
}

/// Camera and overlay settings. `Default` is a 768 px perspective 3/4 view with textures,
/// outlines, AO, refs, a scale bar and an info line.
#[derive(Debug, Clone)]
pub struct RenderOptions {
    pub width: usize,
    pub height: usize,
    /// Azimuth in degrees: 0 looks from -Y (front), 90 from +X (right), -90 from -X (left).
    pub az: f64,
    /// Elevation in degrees, up positive (90 = top view).
    pub el: f64,
    /// `None`: orthographic for named views, perspective for `az,el`.
    pub ortho: Option<bool>,
    /// Set by [`RenderOptions::set_view`] for named views (front, left, ...).
    pub named_view: Option<String>,
    /// > 1 moves closer.
    pub zoom: f64,
    /// Look-at point in model units; `None` centres the framed parts.
    pub target: Option<[f64; 3]>,
    /// Parts to frame (empty = whole scene).
    pub focus: Vec<String>,
    /// Parts drawn normally while the rest are greyed out; hidden parts show through in orange.
    pub highlight: Vec<String>,
    pub textures: bool,
    pub outline: bool,
    /// Flat backdrop colour (sRGB 0..1); `None` = the light vertical gradient.
    pub bg: Option<[f32; 3]>,
    pub ao: bool,
    pub wireframe: bool,
    pub labels: bool,
    pub grid: bool,
    pub scale_bar: bool,
    pub refs: bool,
    /// Top-left line with the view and options.
    pub info: bool,
    pub title: Option<String>,
    pub meters_per_unit: f64,
    /// Orthographic with `target`: exact scale in pixels per model unit (no fitting, no zoom),
    /// so the image matches an external projection pixel for pixel (`look`'s IoU mask).
    pub px_per_unit: Option<f64>,
    /// Perspective with `target`: exact eye distance in model units (no fitting, no zoom). The
    /// focal length then follows `px_per_unit` (the scale at the target), when that is set.
    pub distance: Option<f64>,
    /// Pixel of the look-at point; `None` = the middle of the image.
    pub center_px: Option<[f64; 2]>,
    /// Parts left out of the image (the inverse of `focus`/`isolate`); `*` stands for any text.
    pub hide: Vec<String>,
    /// Draw collider-only nodes; otherwise only one named by `focus`, `highlight` or `isolate` is.
    pub colliders: bool,
    /// Contact-sheet columns; `None` = [`sheet_cols`].
    pub cols: Option<usize>,
}

/// `name` matches `mask`, where `*` stands for any text.
pub(crate) fn like(mask: &str, name: &str) -> bool {
    let Some((head, rest)) = mask.split_once('*') else { return mask == name };
    let Some(tail) = name.strip_prefix(head) else { return false };
    tail.char_indices().map(|(i, _)| i).chain([tail.len()]).any(|i| like(rest, &tail[i..]))
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            width: 768,
            height: 768,
            az: 35.0,
            el: 20.0,
            ortho: None,
            named_view: None,
            zoom: 1.0,
            target: None,
            focus: Vec::new(),
            highlight: Vec::new(),
            textures: true,
            outline: true,
            bg: None,
            ao: true,
            wireframe: false,
            labels: false,
            grid: false,
            scale_bar: true,
            refs: true,
            info: true,
            title: None,
            meters_per_unit: 1.0,
            px_per_unit: None,
            distance: None,
            center_px: None,
            hide: Vec::new(),
            colliders: false,
            cols: None,
        }
    }
}

/// Named view directions: `(az, el)` in degrees.
fn named_view(v: &str) -> Option<(f64, f64)> {
    Some(match v {
        "front" | "f" => (0.0, 0.0),
        "back" | "b" => (180.0, 0.0),
        "right" | "r" => (90.0, 0.0),
        "left" | "l" => (-90.0, 0.0),
        "top" | "t" => (0.0, 90.0),
        "bottom" | "under" => (0.0, -90.0),
        "iso" | "hero" => (35.0, 30.0),
        // The "3/4" view as on most reference sheets: front-left (eye at -X, -Y, so the model's
        // front and its left side show), in perspective. `iso`/`hero` stay front-right. Assumes
        // the model faces -Y (the `front` view, glTF +Z); a +Y-forward model wants "-145,20".
        "34" | "3/4" => (-35.0, 20.0),
        _ => return None,
    })
}

/// A parsed view: `front|back|left|right|top|bottom|iso`, `"az,el"`, `"az:el"` or `"az"`
/// (degrees, negatives allowed). Returns `(az, el or None, named)`.
pub fn parse_view(view: &str) -> Result<(f64, Option<f64>, bool), String> {
    let v = view.trim().to_ascii_lowercase();
    if let Some((az, el)) = named_view(&v) {
        return Ok((az, Some(el), !matches!(v.as_str(), "34" | "3/4")));
    }
    let nums: Result<Vec<f64>, _> = v.split([',', ':', '/']).map(|x| x.trim().parse::<f64>()).collect();
    match nums.as_deref() {
        Ok([az]) if az.is_finite() => Ok((*az, None, false)),
        Ok([az, el]) if az.is_finite() && el.is_finite() => Ok((*az, Some(el.clamp(-90.0, 90.0)), false)),
        _ => Err(format!(
            "view '{view}': expected front|back|left|right|top|bottom|iso or \"az,el\" degrees (e.g. -125,18)"
        )),
    }
}

fn parse_bool(key: &str, v: &str) -> Result<bool, String> {
    match v.trim().to_ascii_lowercase().as_str() {
        "" | "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => Err(format!("{key}: expected true/false, got '{v}'")),
    }
}

fn parse_num(key: &str, v: &str) -> Result<f64, String> {
    v.trim().parse::<f64>().ok().filter(|x| x.is_finite()).ok_or_else(|| format!("{key}: expected a number, got '{v}'"))
}

fn parse_bg(v: &str) -> Result<Option<[f32; 3]>, String> {
    let v = v.trim().to_ascii_lowercase();
    let hex = match v.as_str() {
        "default" => return Ok(None),
        "white" => "ffffff",
        "black" => "000000",
        "grey" | "gray" => "808080",
        h => h.trim_start_matches('#'),
    };
    let rgb = u32::from_str_radix(hex, 16).ok().filter(|_| hex.len() == 6);
    let rgb = rgb.ok_or_else(|| format!("bg: expected white, grey, black, RRGGBB or default, got '{v}'"))?;
    Ok(Some([16, 8, 0].map(|s| ((rgb >> s) & 255) as f32 / 255.0)))
}

fn parse_list(v: &str) -> Vec<String> {
    v.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()
}

impl RenderOptions {
    /// Apply a view string (see [`parse_view`]). Named views also select orthographic
    /// projection unless `ortho` was set explicitly.
    pub fn set_view(&mut self, view: &str) -> Result<(), String> {
        let (az, el, named) = parse_view(view)?;
        self.az = az;
        if let Some(el) = el {
            self.el = el;
        }
        self.named_view = named.then(|| view.trim().to_ascii_lowercase());
        Ok(())
    }

    /// Set one option by name from text: the shared vocabulary of CLI flags (`--key value`)
    /// and MCP arguments. Keys: `size`, `width`, `height`, `view`, `az`, `el`, `ortho`,
    /// `persp`, `zoom`, `target` ("x,y,z"), `focus`/`highlight`/`hide` ("A,B"), `colliders`, `cols`, `textures`, `outline`,
    /// `ao`, `bg` (white, grey, black, RRGGBB), `wire`/`wireframe`, `labels`, `grid`, `scale_bar`, `refs`, `info`, `title`.
    /// Boolean keys accept an empty value as true.
    pub fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
        let key = key.trim_start_matches('-').replace('-', "_");
        let px = |v: &str| -> Result<usize, String> {
            let n = parse_num(&key, v)?;
            if !(16.0..=4096.0).contains(&n) {
                return Err(format!("{key}: pixels must be 16..4096"));
            }
            Ok(n as usize)
        };
        match key.as_str() {
            "size" => {
                self.width = px(value)?;
                self.height = self.width;
            }
            "width" => self.width = px(value)?,
            "height" => self.height = px(value)?,
            "view" => self.set_view(value)?,
            "az" => {
                self.az = parse_num(&key, value)?;
                self.named_view = None;
            }
            "el" => {
                self.el = parse_num(&key, value)?.clamp(-90.0, 90.0);
                self.named_view = None;
            }
            "ortho" => self.ortho = Some(parse_bool(&key, value)?),
            "persp" | "perspective" => self.ortho = Some(!parse_bool(&key, value)?),
            "zoom" => {
                let z = parse_num(&key, value)?;
                if z <= 0.0 {
                    return Err("zoom must be > 0".into());
                }
                self.zoom = z;
            }
            "target" => {
                let p: Vec<f64> = value.split(',').map(|x| parse_num(&key, x)).collect::<Result<_, _>>()?;
                let [x, y, z] = p[..] else { return Err("target: expected x,y,z".into()) };
                self.target = Some([x, y, z]);
            }
            "focus" | "part" => self.focus = parse_list(value),
            "highlight" => self.highlight = parse_list(value),
            "hide" => self.hide = parse_list(value),
            "colliders" => self.colliders = parse_bool(&key, value)?,
            "cols" => {
                let n = parse_num(&key, value)?;
                if n.fract() != 0.0 || !(1.0..=8.0).contains(&n) {
                    return Err("cols: expected a whole number 1..8".into());
                }
                self.cols = Some(n as usize);
            }
            "textures" | "tex" => self.textures = parse_bool(&key, value)?,
            "no_tex" | "no_textures" => self.textures = !parse_bool(&key, value)?,
            "outline" | "edges" => self.outline = parse_bool(&key, value)?,
            "bg" | "background" => self.bg = parse_bg(value)?,
            "no_outline" => self.outline = !parse_bool(&key, value)?,
            "ao" => self.ao = parse_bool(&key, value)?,
            "wire" | "wireframe" => self.wireframe = parse_bool(&key, value)?,
            "labels" => self.labels = parse_bool(&key, value)?,
            "grid" => self.grid = parse_bool(&key, value)?,
            "scale_bar" | "scale" => self.scale_bar = parse_bool(&key, value)?,
            "refs" | "ref" => self.refs = parse_bool(&key, value)?,
            "no_ref" | "no_refs" => self.refs = !parse_bool(&key, value)?,
            "info" => self.info = parse_bool(&key, value)?,
            "title" => self.title = Some(value.to_string()),
            _ => return Err(format!("unknown render option '{key}'")),
        }
        Ok(())
    }

    /// True when `name` stays out of an image of these options, or of the part `only`.
    pub(crate) fn hides(&self, name: &str, only: Option<&str>) -> bool {
        let named = || only == Some(name) || self.focus.iter().chain(&self.highlight).any(|n| n == name);
        self.hide.iter().any(|mask| like(mask, name)) || (name.ends_with("colonly") && !self.colliders && !named())
    }

    /// Columns of a sheet with `n` tiles: `cols` when set, else [`sheet_cols`].
    pub fn sheet_cols(&self, n: usize) -> usize {
        self.cols.map_or(sheet_cols(n), |c| c.clamp(1, n.max(1)))
    }

    pub(crate) fn is_ortho(&self) -> bool {
        self.ortho.unwrap_or(self.named_view.is_some())
    }

    fn view_label(&self) -> String {
        let proj = if self.is_ortho() { "ORTHO" } else { "PERSP" };
        match &self.named_view {
            Some(n) => format!("{} {proj}", n.to_ascii_uppercase()),
            None => format!("AZ {} EL {} {proj}", fmt_num(self.az), fmt_num(self.el)),
        }
    }
}

fn fmt_num(v: f64) -> String {
    if (v - v.round()).abs() < 1e-9 { format!("{}", v.round() as i64) } else { format!("{v:.1}") }
}

/// A rendered RGBA8 image (opaque), rows top to bottom, plus notes (e.g. textures that could
/// not be decoded).
#[derive(Debug, Clone)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
    pub notes: Vec<String>,
}

impl Image {
    pub fn to_png(&self) -> Vec<u8> {
        let rgb = self.rgba.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
        super::encode_png_rgb(self.width, self.height, rgb)
    }
}

/// Camera basis `(right, up, back)` for an azimuth/elevation; `back` points to the eye.
pub fn view_basis(az_deg: f64, el_deg: f64) -> (Vec3, Vec3, Vec3) {
    let (az, el) = (az_deg.to_radians(), el_deg.to_radians());
    let back = Vec3::new(az.sin() * el.cos(), -az.cos() * el.cos(), el.sin()).normalized();
    // Straight up/down: keep +Y (rotated by azimuth) as screen up, like a plan view.
    let up_ref = if el_deg.abs() > 89.9 { Vec3::new(-az.sin(), az.cos(), 0.0) * el.signum() } else { Vec3::Z };
    let right = up_ref.cross(back).normalized();
    let up = back.cross(right).normalized();
    (right, up, back)
}

struct Cam {
    w: usize,
    h: usize,
    /// Pixel of the look-at point.
    mid: [f64; 2],
    right: Vec3,
    up: Vec3,
    back: Vec3,
    /// Look-at point.
    c: Vec3,
    ortho: bool,
    /// Ortho: pixels per model unit. Persp: focal length in pixels.
    k: f64,
    eye: Vec3,
    near: f64,
}

impl Cam {
    /// Screen x, y (pixels) and view depth (model units; larger = farther), or `None` behind
    /// the near plane.
    fn project(&self, p: Vec3) -> Option<[f64; 3]> {
        let [cx, cy] = self.mid;
        if self.ortho {
            let d = p - self.c;
            Some([cx + d.dot(self.right) * self.k, cy - d.dot(self.up) * self.k, -d.dot(self.back)])
        } else {
            let d = p - self.eye;
            let z = -d.dot(self.back);
            if z < self.near {
                return None;
            }
            Some([cx + d.dot(self.right) / z * self.k, cy - d.dot(self.up) / z * self.k, z])
        }
    }

    /// Model units covered by one pixel at view depth `z`.
    fn pixel_size(&self, z: f64) -> f64 {
        if self.ortho { 1.0 / self.k } else { z.max(self.near) / self.k }
    }

    /// Ray origin and direction through pixel centre `(x, y)`.
    fn ray(&self, x: f64, y: f64) -> (Vec3, Vec3) {
        let (sx, sy) = (x + 0.5 - self.mid[0], self.mid[1] - (y + 0.5));
        if self.ortho {
            (self.c + self.right * (sx / self.k) + self.up * (sy / self.k) + self.back * 1e6, -self.back)
        } else {
            (self.eye, (self.right * (sx / self.k) + self.up * (sy / self.k) - self.back).normalized())
        }
    }
}

/// Hold the camera for a sequence of images: `target` and scale that keep `pts` in view from every
/// azimuth in `az`. A single azimuth is centred on what it sees, a sweep on the middle of `pts`.
pub(crate) fn hold_camera(o: &mut RenderOptions, pts: &[Vec3], az: &[f64]) -> Result<(), String> {
    if az.len() > 1 {
        let mut bb = Aabb::empty();
        pts.iter().for_each(|&p| bb.include(p));
        o.target = Some(bb.center().to_array());
    }
    let mut best: Option<Cam> = None;
    for &az in az {
        let cam = build_camera(&RenderOptions { az, ..o.clone() }, pts)?;
        let wider = |b: &Cam| if cam.ortho { cam.k < b.k } else { (cam.eye - cam.c).len() > (b.eye - b.c).len() };
        if best.as_ref().is_none_or(wider) {
            best = Some(cam);
        }
    }
    let cam = best.ok_or("no camera angle")?;
    o.target = Some(cam.c.to_array());
    if cam.ortho {
        o.px_per_unit = Some(cam.k);
    } else {
        o.distance = Some((cam.eye - cam.c).len());
    }
    Ok(())
}

fn build_camera(o: &RenderOptions, pts: &[Vec3]) -> Result<Cam, String> {
    if pts.is_empty() {
        return Err("nothing to render".into());
    }
    if !(o.zoom.is_finite() && o.zoom > 0.0) {
        return Err("zoom must be > 0".into());
    }
    let (right, up, back) = view_basis(o.az, o.el);
    let mut bb = Aabb::empty();
    pts.iter().for_each(|&p| bb.include(p));
    let (w, h) = (o.width, o.height);
    let mid = o.center_px.unwrap_or([w as f64 * 0.5, h as f64 * 0.5]);
    let ortho = o.is_ortho();
    let mut c = o.target.map(Vec3::from_array).unwrap_or_else(|| bb.center());
    if let (true, Some(_), Some(k)) = (ortho, o.target, o.px_per_unit) {
        if !(k.is_finite() && k > 0.0) {
            return Err("px_per_unit must be > 0".into());
        }
        return Ok(Cam { w, h, mid, right, up, back, c, ortho, k, eye: c + back * 1e6, near: 0.0 });
    }
    if ortho {
        let (mut x0, mut x1, mut y0, mut y1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
        for &p in pts {
            let d = p - c;
            let (x, y) = (d.dot(right), d.dot(up));
            (x0, x1, y0, y1) = (x0.min(x), x1.max(x), y0.min(y), y1.max(y));
        }
        if o.target.is_none() {
            c = c + right * ((x0 + x1) * 0.5) + up * ((y0 + y1) * 0.5);
            (x1, y1) = ((x1 - x0) * 0.5, (y1 - y0) * 0.5);
        } else {
            (x1, y1) = (x1.max(-x0), y1.max(-y0));
        }
        let ext = |half: f64, px: usize| (px as f64 * 0.5) / (half.max(1e-9) * 1.1);
        let k = ext(x1, w).min(ext(y1, h)) * o.zoom;
        Ok(Cam { w, h, mid, right, up, back, c, ortho, k, eye: c + back * 1e6, near: 0.0 })
    } else {
        let r = pts.iter().map(|&p| (p - c).len()).fold(0.0, f64::max).max(1e-6);
        let fov_y = 30f64.to_radians();
        let f = (h as f64 * 0.5) / (fov_y * 0.5).tan();
        let persp = |c: Vec3, dist: f64| Cam { w, h, mid, right, up, back, c, ortho, k: f, eye: c + back * dist, near: (dist * 1e-3).max(1e-9) };
        if let (Some(_), Some(dist)) = (o.target, o.distance) {
            return Ok(Cam { k: o.px_per_unit.map_or(f, |s| s * dist), ..persp(c, dist) });
        }
        // Start from the bounding sphere in the narrower image side, then tighten to the
        // projected bounds (and recentre on them unless a target was given).
        let half_ang = ((w.min(h) as f64 * 0.5) / f).atan();
        let mut dist = r / half_ang.sin();
        let (tw, th) = (w as f64 * 0.5 / f, h as f64 * 0.5 / f);
        for _ in 0..4 {
            let eye = c + back * dist;
            let (mut u0, mut u1, mut v0, mut v1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
            for &p in pts {
                let d = p - eye;
                let z = (-d.dot(back)).max(dist * 0.05);
                let (u, v) = (d.dot(right) / z, d.dot(up) / z);
                (u0, u1, v0, v1) = (u0.min(u), u1.max(u), v0.min(v), v1.max(v));
            }
            let (hu, hv) = if o.target.is_none() {
                c = c + right * ((u0 + u1) * 0.5 * dist) + up * ((v0 + v1) * 0.5 * dist);
                ((u1 - u0) * 0.5, (v1 - v0) * 0.5)
            } else {
                (u1.max(-u0), v1.max(-v0))
            };
            let ratio = (hu / tw).max(hv / th) / 0.85;
            // Keep the eye outside the bounding sphere.
            dist = (dist * ratio).max(r * 1.05);
        }
        Ok(persp(c, dist / o.zoom))
    }
}

/// A triangle ready to raster: world corners, corner normals, UVs, linear RGB (material factor
/// times `COLOR_0`), texture slots, linear emissive and owning part.
struct Tri {
    p: [Vec3; 3],
    n: [Vec3; 3],
    uv: [[f32; 2]; 3],
    rgb: [[f32; 3]; 3],
    tex: Option<usize>,
    emis: [f32; 3],
    emis_tex: Option<usize>,
    metallic: f32,
    roughness: f32,
    /// Coverage: material alpha, lowered by `transmission` (glass); < 1 is drawn blended.
    alpha: f32,
    part: u16,
}

/// Triangles at or above this alpha are opaque (z-buffered, outlined, AO).
const OPAQUE: f32 = 0.999;

struct Tex {
    img: Rgba8,
    clamp: [bool; 2],
}

fn srgb_lut() -> [f32; 256] {
    std::array::from_fn(|i| srgb_to_linear(i as f32 / 255.0))
}

impl Tex {
    /// Bilinear sample in linear light; `uv` with v up (Schnapps's convention).
    fn sample(&self, uv: [f32; 2], lut: &[f32; 256]) -> [f32; 3] {
        let (w, h) = (self.img.width, self.img.height);
        let x = uv[0] * w as f32 - 0.5;
        let y = (1.0 - uv[1]) * h as f32 - 0.5;
        let wrap = |i: i64, n: usize, clamp: bool| -> usize {
            if clamp { i.clamp(0, n as i64 - 1) as usize } else { i.rem_euclid(n as i64) as usize }
        };
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let mut out = [0.0f32; 3];
        for (dy, wy) in [(0, 1.0 - fy), (1, fy)] {
            for (dx, wx) in [(0, 1.0 - fx), (1, fx)] {
                let xi = wrap(x0 as i64 + dx, w, self.clamp[0]);
                let yi = wrap(y0 as i64 + dy, h, self.clamp[1]);
                let o = (yi * w + xi) * 4;
                for k in 0..3 {
                    out[k] += lut[usize::from(self.img.rgba[o + k])] * wx * wy;
                }
            }
        }
        out
    }
}

/// Decode each distinct texture once; returns its slot.
struct TexCache {
    slots: Vec<Tex>,
    by_ptr: HashMap<usize, Option<usize>>,
    notes: Vec<String>,
}

impl TexCache {
    fn get(&mut self, t: &Texture) -> Option<usize> {
        let key = t.data.as_ptr() as usize;
        if let Some(&s) = self.by_ptr.get(&key) {
            return s;
        }
        let slot = if t.mime == "image/png" {
            match decode_png(&t.data) {
                Ok(img) => {
                    // glTF wrap: 33071 = clamp to edge; repeat otherwise.
                    // shortcut: mirrored repeat (33648) samples as repeat; fine for previews.
                    let clamp = [t.sampler[2] == 33071, t.sampler[3] == 33071];
                    self.slots.push(Tex { img, clamp });
                    Some(self.slots.len() - 1)
                }
                Err(e) => {
                    self.notes.push(format!("texture '{}' not shown: {e}", t.name));
                    None
                }
            }
        } else {
            self.notes.push(format!("texture '{}' not shown: preview decodes PNG only (JPEG drawn with its factor colour)", t.name));
            None
        };
        self.by_ptr.insert(key, slot);
        slot
    }
}

fn collect_tris(parts: &[LookPart<'_>], textures: bool, cache: &mut TexCache) -> Vec<Tri> {
    let mut tris = Vec::new();
    for (pi, part) in parts.iter().enumerate() {
        let m = part.mesh;
        let (normals, offs) = m.compute_corner_normals_flat();
        for (fi, f) in m.faces.iter().enumerate() {
            let mat = m.materials.get(usize::from(f.mat_id));
            let base = mat.map_or([0.66, 0.75, 0.86], |m| [m.color[0], m.color[1], m.color[2]]).map(srgb_to_linear);
            let alpha = mat.map_or(1.0, |m| {
                let a = if m.color[3].is_finite() { m.color[3].clamp(0.0, 1.0) } else { 1.0 };
                a * (1.0 - 0.75 * m.transmission.clamp(0.0, 1.0))
            });
            let (tex, emis, emis_tex, metallic, roughness) = match mat {
                Some(m) => (
                    if textures { m.base_color_tex.as_ref().and_then(|t| cache.get(t)) } else { None },
                    m.emissive.map(|c| srgb_to_linear(c) * m.emissive_strength.max(0.0)),
                    if textures { m.emissive_tex.as_ref().and_then(|t| cache.get(t)) } else { None },
                    m.metallic,
                    m.roughness,
                ),
                None => (None, [0.0; 3], None, 0.0, 0.6),
            };
            let has_uv = f.uvs.len() == f.verts.len();
            let has_col = f.colors.len() == f.verts.len();
            for t in m.triangulate_face_corners(fi) {
                let corner = |k: usize| t[k];
                tris.push(Tri {
                    p: std::array::from_fn(|k| m.verts[f.verts[corner(k)]]),
                    n: std::array::from_fn(|k| normals[offs[fi] + corner(k)]),
                    uv: std::array::from_fn(|k| if has_uv { f.uvs[corner(k)] } else { [0.0, 0.0] }),
                    rgb: std::array::from_fn(|k| {
                        if has_col {
                            let c = f.colors[corner(k)];
                            std::array::from_fn(|j| base[j] * srgb_to_linear(if c[j].is_finite() { c[j] } else { 1.0 }))
                        } else {
                            base
                        }
                    }),
                    tex: if has_uv { tex } else { None },
                    emis,
                    emis_tex: if has_uv { emis_tex } else { None },
                    metallic,
                    roughness,
                    alpha,
                    part: pi as u16,
                });
            }
        }
    }
    tris
}

const NONE: u32 = u32::MAX;

struct Raster {
    depth: Vec<f32>,
    id: Vec<u32>,
    /// Perspective-correct barycentric weights of corners 1 and 2.
    bary: Vec<[f32; 2]>,
}

/// Z-buffer raster of `tris` (only those `keep` accepts) into a fresh buffer.
fn raster(cam: &Cam, tris: &[Tri], keep: impl Fn(&Tri) -> bool) -> Raster {
    let (w, h) = (cam.w, cam.h);
    let mut r = Raster { depth: vec![f32::INFINITY; w * h], id: vec![NONE; w * h], bary: vec![[0.0; 2]; w * h] };
    for (ti, t) in tris.iter().enumerate() {
        if !keep(t) {
            continue;
        }
        raster_tri(cam, t, |i, z, b| {
            if z < r.depth[i] {
                r.depth[i] = z;
                r.id[i] = ti as u32;
                r.bary[i] = b;
            }
        });
    }
    r
}

/// Visit each pixel `t` covers: `f(pixel, view depth, barycentrics of corners 1 and 2)`.
fn raster_tri(cam: &Cam, t: &Tri, mut f: impl FnMut(usize, f32, [f32; 2])) {
    let (w, h) = (cam.w, cam.h);
    // shortcut: a triangle crossing the near plane is dropped, not clipped; only matters
    // with the camera inside the model (very high zoom).
    let Some(s) = (|| Some([cam.project(t.p[0])?, cam.project(t.p[1])?, cam.project(t.p[2])?]))() else {
        return;
    };
    let area = (s[1][0] - s[0][0]) * (s[2][1] - s[0][1]) - (s[1][1] - s[0][1]) * (s[2][0] - s[0][0]);
    if area.abs() < 1e-12 {
        return;
    }
    let x0 = s.iter().map(|p| p[0]).fold(f64::MAX, f64::min).floor().max(0.0) as i64;
    let x1 = s.iter().map(|p| p[0]).fold(f64::MIN, f64::max).ceil().min(w as f64 - 1.0) as i64;
    let y0 = s.iter().map(|p| p[1]).fold(f64::MAX, f64::min).floor().max(0.0) as i64;
    let y1 = s.iter().map(|p| p[1]).fold(f64::MIN, f64::max).ceil().min(h as f64 - 1.0) as i64;
    let inv = 1.0 / area;
    let iz = [1.0 / s[0][2], 1.0 / s[1][2], 1.0 / s[2][2]];
    for y in y0..=y1 {
        let py = y as f64 + 0.5;
        for x in x0..=x1 {
            let px = x as f64 + 0.5;
            let e0 = ((s[2][0] - s[1][0]) * (py - s[1][1]) - (s[2][1] - s[1][1]) * (px - s[1][0])) * inv;
            let e1 = ((s[0][0] - s[2][0]) * (py - s[2][1]) - (s[0][1] - s[2][1]) * (px - s[2][0])) * inv;
            let e2 = 1.0 - e0 - e1;
            // Inclusive edges: neighbours may both cover a shared-edge pixel; the z-test
            // picks one, so there are never holes.
            if e0 < -1e-9 || e1 < -1e-9 || e2 < -1e-9 {
                continue;
            }
            let (b, z) = if cam.ortho {
                ([e0, e1, e2], e0 * s[0][2] + e1 * s[1][2] + e2 * s[2][2])
            } else {
                let q = [e0 * iz[0], e1 * iz[1], e2 * iz[2]];
                let sum = q[0] + q[1] + q[2];
                ([q[0] / sum, q[1] / sum, q[2] / sum], 1.0 / sum)
            };
            f(y as usize * w + x as usize, z as f32, [b[1] as f32, b[2] as f32]);
        }
    }
}

const BG_TOP: [f32; 3] = [0.74, 0.77, 0.81];
const BG_BOTTOM: [f32; 3] = [0.89, 0.90, 0.91];
const ACCENT: [f32; 3] = [1.0, 0.45, 0.05];

fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t)
}

fn to_u8(c: [f32; 3]) -> [u8; 3] {
    c.map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8)
}

/// Render the parts with the given options. `refs` are reference planes (shown unless
/// `o.refs` is false).
pub fn render_look(parts: &[LookPart<'_>], refs: &[RefImage], o: &RenderOptions) -> Result<Image, String> {
    let mut cache = TexCache { slots: Vec::new(), by_ptr: HashMap::new(), notes: Vec::new() };
    let tris = collect_tris(parts, o.textures, &mut cache);
    let lut = srgb_lut();
    let part_on = |names: &[String]| -> Vec<bool> { parts.iter().map(|p| names.iter().any(|n| n == p.name)).collect() };
    for n in o.focus.iter().chain(&o.highlight) {
        if !parts.iter().any(|p| p.name == n) {
            let known: Vec<&str> = parts.iter().map(|p| p.name).collect();
            return Err(format!("unknown part '{n}' (parts: {})", known.join(", ")));
        }
    }
    let focus = part_on(&o.focus);
    let hl = part_on(&o.highlight);
    let any_hl = hl.iter().any(|&b| b);

    let mut model_bb = Aabb::empty();
    parts.iter().for_each(|p| p.mesh.verts.iter().for_each(|&v| model_bb.include(v)));
    let ref_corners: Vec<[Vec3; 4]> = if o.refs { refs.iter().map(|r| r.corners(&model_bb)).collect() } else { Vec::new() };
    let mut pts: Vec<Vec3> = Vec::new();
    for (pi, p) in parts.iter().enumerate() {
        if o.focus.is_empty() || focus[pi] {
            pts.extend_from_slice(&p.mesh.verts);
        }
    }
    if o.focus.is_empty() {
        ref_corners.iter().for_each(|c| pts.extend_from_slice(c));
    }
    let cam = build_camera(o, &pts)?;
    let (w, h) = (cam.w, cam.h);
    let r = raster(&cam, &tris, |t| t.alpha >= OPAQUE);

    // Shading (deferred: once per visible pixel).
    let mut color = vec![[0f32; 3]; w * h];
    let mut normal = vec![Vec3::ZERO; w * h];
    let key = (cam.right * -0.35 + cam.up * 0.75 + cam.back * 0.6).normalized();
    let fill = (cam.right * 0.7 - cam.up * 0.1 + cam.back * 0.45).normalized();
    // Linear colour and shading normal of `t` at barycentrics `[b1, b2]`.
    let shade = |t: &Tri, [b1, b2]: [f32; 2]| -> ([f32; 3], Vec3) {
        let b0 = 1.0 - b1 - b2;
        let (b0d, b1d, b2d) = (f64::from(b0), f64::from(b1), f64::from(b2));
        let p = t.p[0] * b0d + t.p[1] * b1d + t.p[2] * b2d;
        let view = if cam.ortho { cam.back } else { (cam.eye - p).normalized() };
        let mut n = (t.n[0] * b0d + t.n[1] * b1d + t.n[2] * b2d).normalized();
        if n.dot(view) < 0.0 {
            n = -n;
        }
        let uv = [
            t.uv[0][0] * b0 + t.uv[1][0] * b1 + t.uv[2][0] * b2,
            t.uv[0][1] * b0 + t.uv[1][1] * b1 + t.uv[2][1] * b2,
        ];
        let mut albedo: [f32; 3] = std::array::from_fn(|k| t.rgb[0][k] * b0 + t.rgb[1][k] * b1 + t.rgb[2][k] * b2);
        if let Some(s) = t.tex {
            let c = cache.slots[s].sample(uv, &lut);
            albedo = std::array::from_fn(|k| albedo[k] * c[k]);
        }
        let ghost = any_hl && !hl[usize::from(t.part)];
        if ghost {
            let l = 0.3 * albedo[0] + 0.59 * albedo[1] + 0.11 * albedo[2];
            albedo = [0.35 + 0.3 * l; 3];
        }
        let nz = n.z as f32;
        let hemi = 0.20 + 0.14 * (nz * 0.5 + 0.5);
        let dif = n.dot(key).max(0.0) as f32 * 0.85;
        let fil = n.dot(fill).max(0.0) as f32 * 0.22;
        let half = (key + view).normalized();
        let rough = t.roughness.clamp(0.04, 1.0);
        let shine = (1.0 - rough).powi(2);
        let spec = shine * (n.dot(half).max(0.0) as f32).powf(8.0 + 90.0 * (1.0 - rough)) * 0.6;
        let metal = if ghost { 0.0 } else { t.metallic.clamp(0.0, 1.0) };
        let mut c: [f32; 3] = std::array::from_fn(|k| {
            let spec_c = spec * (1.0 - metal + metal * albedo[k]);
            albedo[k] * (hemi + (dif + fil) * (1.0 - 0.45 * metal)) + spec_c
        });
        if !ghost {
            let mut e = t.emis;
            if let Some(s) = t.emis_tex {
                let et = cache.slots[s].sample(uv, &lut);
                e = std::array::from_fn(|k| e[k] * et[k]);
            }
            c = std::array::from_fn(|k| c[k] + e[k]);
        }
        (c, n)
    };
    for y in 0..h {
        let bg = o.bg.unwrap_or_else(|| mix3(BG_TOP, BG_BOTTOM, y as f32 / h as f32)).map(srgb_to_linear);
        for x in 0..w {
            let i = y * w + x;
            let ti = r.id[i];
            if ti == NONE {
                color[i] = bg;
                continue;
            }
            (color[i], normal[i]) = shade(&tris[ti as usize], r.bary[i]);
        }
    }

    // Screen-space AO: neighbours nearer to the camera than the surface darken it.
    if o.ao {
        let radius = (w.min(h) as f64 * 0.012).max(3.0);
        let dirs: [(f64, f64); 8] = std::array::from_fn(|k| {
            let a = k as f64 * std::f64::consts::TAU / 8.0 + 0.3;
            (a.cos(), a.sin())
        });
        let mut ao = vec![1f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if r.id[i] == NONE {
                    continue;
                }
                let d0 = f64::from(r.depth[i]);
                let pw = cam.pixel_size(d0);
                let mut occ = 0.0;
                for (k, &(dx, dy)) in dirs.iter().enumerate() {
                    for s in [0.5, 1.0] {
                        let s = s * radius * if k % 2 == 0 { 1.0 } else { 0.7 };
                        let (nx, ny) = ((x as f64 + dx * s) as i64, (y as f64 + dy * s) as i64);
                        if nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 {
                            continue;
                        }
                        let dn = f64::from(r.depth[ny as usize * w + nx as usize]);
                        let lateral = s * pw;
                        let dz = d0 - dn;
                        if dz > 0.05 * lateral && dz < 4.0 * lateral {
                            occ += (dz / lateral).min(1.0);
                        }
                    }
                }
                ao[i] = 1.0 - 0.55 * (occ / 16.0) as f32;
            }
        }
        for i in 0..w * h {
            if r.id[i] != NONE {
                color[i] = color[i].map(|c| c * ao[i]);
            }
        }
    }

    // Ghosted parts fade toward the background.
    if any_hl {
        for y in 0..h {
            let bg = o.bg.unwrap_or_else(|| mix3(BG_TOP, BG_BOTTOM, y as f32 / h as f32)).map(srgb_to_linear);
            for x in 0..w {
                let i = y * w + x;
                if r.id[i] != NONE && !hl[usize::from(tris[r.id[i] as usize].part)] {
                    color[i] = mix3(color[i], bg, 0.45);
                }
            }
        }
    }

    // Transparent triangles (alpha / transmission): far to near, blended over what is behind,
    // hidden by nearer opaque surfaces.
    // shortcut: sorted per triangle, not per pixel; intersecting glass can show order errors.
    let mut glass: Vec<(f64, usize)> = tris
        .iter()
        .enumerate()
        .filter(|(_, t)| t.alpha < OPAQUE && t.alpha > 0.0)
        .map(|(ti, t)| (-((t.p[0] + t.p[1] + t.p[2]) * (1.0 / 3.0) - cam.eye).dot(cam.back), ti))
        .collect();
    glass.sort_by(|a, b| b.0.total_cmp(&a.0));
    for &(_, ti) in &glass {
        let t = &tris[ti];
        raster_tri(&cam, t, |i, z, b| {
            if z < r.depth[i] {
                let (c, _) = shade(t, b);
                color[i] = mix3(color[i], c, t.alpha);
            }
        });
    }

    // To display sRGB; overlays below work in display space.
    let mut rgb: Vec<u8> = color.iter().flat_map(|c| to_u8(c.map(linear_to_srgb))).collect();
    let blend = |rgb: &mut [u8], i: usize, c: [u8; 3], a: f32| {
        for k in 0..3 {
            let d = f32::from(rgb[i * 3 + k]);
            rgb[i * 3 + k] = (d + (f32::from(c[k]) - d) * a).round() as u8;
        }
    };

    // Depth-tested 3D lines (grid, wireframe).
    let line3 = |rgb: &mut [u8], a: Vec3, b: Vec3, c: [u8; 3], alpha: f32, bias: f64| {
        let (Some(pa), Some(pb)) = (cam.project(a), cam.project(b)) else { return };
        let steps = (pb[0] - pa[0]).abs().max((pb[1] - pa[1]).abs()).ceil().clamp(1.0, 8192.0) as usize;
        for s in 0..=steps {
            let t = s as f64 / steps as f64;
            let (x, y) = (pa[0] + (pb[0] - pa[0]) * t, pa[1] + (pb[1] - pa[1]) * t);
            // Perspective: 1/z is linear in screen space.
            let z = if cam.ortho { pa[2] + (pb[2] - pa[2]) * t } else { 1.0 / (1.0 / pa[2] + (1.0 / pb[2] - 1.0 / pa[2]) * t) };
            if x < 0.0 || y < 0.0 || x >= w as f64 || y >= h as f64 {
                continue;
            }
            let i = y as usize * w + x as usize;
            if z <= f64::from(r.depth[i]) + bias * cam.pixel_size(z) {
                blend(rgb, i, c, alpha);
            }
        }
    };

    if o.grid && model_bb.is_valid() {
        let ext = model_bb.size().x.max(model_bb.size().y) * 1.4;
        let step = nice_step(ext / 10.0);
        let (cx, cy) = ((model_bb.center().x / step).round() * step, (model_bb.center().y / step).round() * step);
        let n = (ext / step / 2.0).ceil() as i64 + 1;
        let z = model_bb.min.z;
        for k in -n..=n {
            let major = k % 5 == 0;
            let (col, al) = if major { ([90, 95, 105], 0.55) } else { ([120, 125, 135], 0.3) };
            let v = k as f64 * step;
            let e = n as f64 * step;
            line3(&mut rgb, Vec3::new(cx + v, cy - e, z), Vec3::new(cx + v, cy + e, z), col, al, 1.5);
            line3(&mut rgb, Vec3::new(cx - e, cy + v, z), Vec3::new(cx + e, cy + v, z), col, al, 1.5);
        }
    }

    // Reference planes behind the model (on background pixels only).
    let draw_ref = |rgb: &mut [u8], ri: usize, behind: bool| {
        let rf = &refs[ri];
        let corners = ref_corners[ri];
        let Ok(img) = decode_png(&rf.image.data) else { return };
        let Some(sc) = corners.iter().map(|&c| cam.project(c)).collect::<Option<Vec<_>>>() else { return };
        let x0 = sc.iter().map(|p| p[0]).fold(f64::MAX, f64::min).floor().max(0.0) as usize;
        let x1 = sc.iter().map(|p| p[0]).fold(f64::MIN, f64::max).ceil().min(w as f64 - 1.0);
        let y0 = sc.iter().map(|p| p[1]).fold(f64::MAX, f64::min).floor().max(0.0) as usize;
        let y1 = sc.iter().map(|p| p[1]).fold(f64::MIN, f64::max).ceil().min(h as f64 - 1.0);
        if x1 < 0.0 || y1 < 0.0 {
            return;
        }
        let (o0, ex, ey) = (corners[0], corners[1] - corners[0], corners[3] - corners[0]);
        let nrm = ex.cross(ey);
        let (exl, eyl) = (ex.len_sq(), ey.len_sq());
        for y in y0..=y1 as usize {
            for x in x0..=x1 as usize {
                let i = y * w + x;
                if behind && r.id[i] != NONE {
                    continue;
                }
                let (ro, rd) = cam.ray(x as f64, y as f64);
                let den = rd.dot(nrm);
                if den.abs() < 1e-12 {
                    continue;
                }
                let hit = ro + rd * ((o0 - ro).dot(nrm) / den);
                let (u, v) = ((hit - o0).dot(ex) / exl, (hit - o0).dot(ey) / eyl);
                if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
                    continue;
                }
                let ix = (rf.crop[0] + u * rf.crop[2]).floor().clamp(0.0, img.width as f64 - 1.0) as usize;
                let iy = (rf.crop[1] + v * rf.crop[3]).floor().clamp(0.0, img.height as f64 - 1.0) as usize;
                let p = &img.rgba[(iy * img.width + ix) * 4..][..4];
                blend(rgb, i, [p[0], p[1], p[2]], rf.opacity * f32::from(p[3]) / 255.0);
            }
        }
    };
    for (ri, rf) in refs.iter().enumerate().take(ref_corners.len()) {
        if rf.behind {
            draw_ref(&mut rgb, ri, true);
        }
    }

    // Outlines: silhouettes (part or depth change, background) dark, creases lighter.
    if o.outline {
        let mut mark = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let a = r.id[i];
                for (nx, ny) in [(x + 1, y), (x, y + 1), (x.wrapping_sub(1), y), (x, y.wrapping_sub(1))] {
                    if nx >= w || ny >= h {
                        continue;
                    }
                    let j = ny * w + nx;
                    let b = r.id[j];
                    if a == NONE {
                        if b != NONE {
                            mark[i] = 2;
                        }
                        continue;
                    }
                    if b == NONE || tris[a as usize].part != tris[b as usize].part {
                        mark[i] = 2;
                        break;
                    }
                    let (da, db) = (f64::from(r.depth[i]), f64::from(r.depth[j]));
                    if da - db > 6.0 * cam.pixel_size(da) {
                        mark[i] = 2;
                        break;
                    }
                    if normal[i].dot(normal[j]) < 0.82 && da <= db {
                        mark[i] = mark[i].max(1);
                    }
                }
            }
        }
        for i in 0..w * h {
            match mark[i] {
                2 => blend(&mut rgb, i, [25, 27, 32], 0.85),
                1 => blend(&mut rgb, i, [25, 27, 32], 0.4),
                _ => {}
            }
        }
    }

    if o.wireframe {
        for t in &tris {
            if any_hl && !hl[usize::from(t.part)] {
                continue;
            }
            for k in 0..3 {
                line3(&mut rgb, t.p[k], t.p[(k + 1) % 3], [20, 70, 200], 0.55, 2.0);
            }
        }
    }

    // Highlighted parts: orange X-ray where hidden, orange contour.
    if any_hl {
        let hr = raster(&cam, &tris, |t| hl[usize::from(t.part)]);
        let accent = to_u8(ACCENT);
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if hr.id[i] == NONE {
                    continue;
                }
                let top_hl = r.id[i] != NONE && hl[usize::from(tris[r.id[i] as usize].part)];
                if !top_hl {
                    blend(&mut rgb, i, accent, 0.4);
                }
                let edge = [(x + 1, y), (x, y + 1), (x.wrapping_sub(1), y), (x, y.wrapping_sub(1))]
                    .iter()
                    .any(|&(nx, ny)| nx >= w || ny >= h || hr.id[ny * w + nx] == NONE);
                if edge {
                    blend(&mut rgb, i, accent, 1.0);
                }
            }
        }
    }

    for (ri, rf) in refs.iter().enumerate().take(ref_corners.len()) {
        if !rf.behind {
            draw_ref(&mut rgb, ri, false);
        }
    }

    let scale = (w.min(h) / 420).max(1);
    let label_box = |rgb: &mut [u8], x: i64, y: i64, text: &str, fg: [u8; 3], bg: [u8; 3]| {
        let (tw, th) = font::text_size(text, scale);
        let pad = 2 * scale as i64;
        for yy in (y - pad).max(0)..(y + th as i64 + pad).min(h as i64) {
            for xx in (x - pad).max(0)..(x + tw as i64 + pad).min(w as i64) {
                blend(rgb, yy as usize * w + xx as usize, bg, 0.78);
            }
        }
        font::draw_text(rgb, w, h, x as i32, y as i32, text, scale, fg);
    };

    if o.labels {
        let mut placed: Vec<[i64; 4]> = Vec::new();
        for (pi, p) in parts.iter().enumerate() {
            if any_hl && !hl[pi] || p.mesh.verts.is_empty() {
                continue;
            }
            let c = p.mesh.verts.iter().fold(Vec3::ZERO, |a, &v| a + v) / p.mesh.verts.len() as f64;
            let Some(s) = cam.project(c) else { continue };
            if s[0] < 0.0 || s[1] < 0.0 || s[0] >= w as f64 || s[1] >= h as f64 {
                continue;
            }
            let text = p.name.to_ascii_uppercase();
            let (tw, th) = font::text_size(&text, scale);
            let (tw, th, pad) = (tw as i64, th as i64, 3 * scale as i64);
            let (sx, sy) = (s[0] as i64, s[1] as i64);
            let mut spot = None;
            'search: for shift in 0..12 {
                let dy = shift * (th + pad);
                for (ox, oy) in [(pad, -th - pad - dy), (pad, pad + dy), (-tw - pad, -th - pad - dy), (-tw - pad, pad + dy)] {
                    let bx = (sx + ox).clamp(pad, w as i64 - tw - pad);
                    let by = (sy + oy).clamp(pad, h as i64 - th - pad);
                    let rect = [bx - pad, by - pad, bx + tw + pad, by + th + pad];
                    if !placed.iter().any(|q| rect[0] < q[2] && q[0] < rect[2] && rect[1] < q[3] && q[1] < rect[3]) {
                        spot = Some((bx, by, rect));
                        break 'search;
                    }
                }
            }
            let Some((bx, by, rect)) = spot else { continue };
            placed.push(rect);
            // Dot at the centroid.
            for yy in sy - scale as i64..=sy + scale as i64 {
                for xx in sx - scale as i64..=sx + scale as i64 {
                    if xx >= 0 && yy >= 0 && xx < w as i64 && yy < h as i64 {
                        blend(&mut rgb, yy as usize * w + xx as usize, [255, 255, 255], 1.0);
                    }
                }
            }
            label_box(&mut rgb, bx, by, &text, [255, 255, 255], [20, 22, 28]);
        }
    }

    if o.scale_bar {
        let z = if cam.ortho { 0.0 } else { (cam.c - cam.eye).len() };
        let upp = cam.pixel_size(z);
        let len_u = nice_step(upp * w as f64 * 0.2);
        let len_px = (len_u / upp).round() as i64;
        let (x0, y0) = (12 * scale as i64, h as i64 - 14 * scale as i64);
        let metres = len_u * o.meters_per_unit;
        let txt = format!("{}{} M", if cam.ortho { "" } else { "~" }, fmt_metres(metres));
        let th = scale as i64 * 2;
        for yy in y0..y0 + th {
            for xx in x0..x0 + len_px {
                if xx >= 0 && yy >= 0 && xx < w as i64 && yy < h as i64 {
                    blend(&mut rgb, yy as usize * w + xx as usize, [20, 22, 28], 1.0);
                }
            }
        }
        for xx in [x0, x0 + len_px - 1] {
            for yy in y0 - 3 * scale as i64..y0 + th {
                if xx >= 0 && yy >= 0 && xx < w as i64 && yy < h as i64 {
                    blend(&mut rgb, yy as usize * w + xx as usize, [20, 22, 28], 1.0);
                }
            }
        }
        let (_, tth) = font::text_size(&txt, scale);
        font::draw_text(&mut rgb, w, h, (x0 + len_px + 6 * scale as i64) as i32, (y0 + th / 2 - tth as i64 / 2) as i32, &txt, scale, [20, 22, 28]);
    }

    if o.info || o.title.is_some() {
        let mut txt = o.title.clone().unwrap_or_else(|| o.view_label());
        if o.title.is_some() && o.info {
            txt = format!("{} - {}", txt, o.view_label());
        }
        if !o.focus.is_empty() {
            txt.push_str(&format!(" FOCUS {}", o.focus.join(",")));
        }
        label_box(&mut rgb, 6 * scale as i64, 6 * scale as i64, &txt.to_ascii_uppercase(), [255, 255, 255], [20, 22, 28]);
    }

    let rgba = rgb.chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 255]).collect();
    Ok(Image { width: w, height: h, rgba, notes: cache.notes })
}

/// 1, 2 or 5 times a power of ten, at most `v`.
fn nice_step(v: f64) -> f64 {
    if !(v.is_finite() && v > 0.0) {
        return 1.0;
    }
    let p = 10f64.powf(v.log10().floor());
    [5.0, 2.0, 1.0].into_iter().map(|m| m * p).find(|&s| s <= v * 1.0000001).unwrap_or(p)
}

fn fmt_metres(m: f64) -> String {
    let s = format!("{m:.6}");
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

/// Contact sheet: one tile per view in `tiles` (separated by `,`, or by `;` when a tile is
/// itself `az,el`), each `o.width` x `o.height`, labelled; up to 3 columns.
/// A tile is a named view, `az:el`, `az,el` (with `;`) or a bare azimuth (keeps `o.el`).
/// Default contact sheet: the reference-sheet views.
pub const DEFAULT_SHEET: &str = "34,front,left,right,back,top";

/// The tile specs of a sheet string (see [`render_sheet`]).
pub fn sheet_tiles(tiles: &str) -> Vec<&str> {
    if tiles.contains(';') { tiles.split(';') } else { tiles.split(',') }.map(str::trim).filter(|s| !s.is_empty()).collect()
}

/// Columns of a sheet with `n` tiles: 2x2 for four, else up to 3 per row.
pub fn sheet_cols(n: usize) -> usize {
    if n == 4 { 2 } else { n.clamp(1, 3) }
}

/// A comma list with two numbers in a row reads as two azimuths, though `145,20` alone is one view.
fn sheet_pair_note(specs: &[&str]) -> Option<String> {
    let number = |s: &str| named_view(s).is_none() && s.parse::<f64>().is_ok();
    let pair = specs.windows(2).find(|w| number(w[0]) && number(w[1]))?;
    let (a, b) = (pair[0], pair[1]);
    Some(format!("sheet: {a} and {b} are two tiles (azimuths); for one view at azimuth {a}, elevation {b} write {a}:{b}"))
}

pub fn render_sheet(parts: &[LookPart<'_>], refs: &[RefImage], tiles: &str, o: &RenderOptions) -> Result<Image, String> {
    let specs = sheet_tiles(tiles);
    if specs.is_empty() {
        return Err("sheet: no views given".into());
    }
    let cols = o.sheet_cols(specs.len());
    let rows = specs.len().div_ceil(cols);
    let (tw, th) = (o.width, o.height);
    let (sw, sh) = (tw * cols, th * rows);
    let mut rgba = vec![255u8; sw * sh * 4];
    let mut notes: Vec<String> = sheet_pair_note(&specs).into_iter().collect();
    for (k, spec) in specs.iter().enumerate() {
        let mut to = o.clone();
        to.set_view(spec)?;
        let img = render_look(parts, refs, &to)?;
        for n in img.notes {
            if !notes.contains(&n) {
                notes.push(n);
            }
        }
        let (ox, oy) = ((k % cols) * tw, (k / cols) * th);
        for y in 0..th {
            let src = &img.rgba[y * tw * 4..(y + 1) * tw * 4];
            let dst = ((oy + y) * sw + ox) * 4;
            rgba[dst..dst + tw * 4].copy_from_slice(src);
        }
        // 1 px tile border.
        for y in 0..th {
            for x in [0, tw - 1] {
                let d = ((oy + y) * sw + ox + x) * 4;
                rgba[d..d + 3].copy_from_slice(&[60, 62, 68]);
            }
        }
        for x in 0..tw {
            for y in [0, th - 1] {
                let d = ((oy + y) * sw + ox + x) * 4;
                rgba[d..d + 3].copy_from_slice(&[60, 62, 68]);
            }
        }
    }
    Ok(Image { width: sw, height: sh, rgba, notes })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::Material;

    #[test]
    fn a_flat_background_fills_the_frame() {
        let m = cube(Vec3::ZERO, 1.0);
        let parts = [LookPart { name: "a", mesh: &m }];
        let mut o = RenderOptions { width: 64, height: 64, info: false, scale_bar: false, ..RenderOptions::default() };
        o.set("bg", "#204060").unwrap();
        let img = render_look(&parts, &[], &o).unwrap();
        assert_eq!((&img.rgba[..3], &img.rgba[64 * 63 * 4..][..3]), (&[32, 64, 96][..], &[32, 64, 96][..]));
        assert!(o.set("bg", "sky").unwrap_err().contains("RRGGBB"));
    }

    #[test]
    fn a_sheet_says_when_two_numbers_became_two_tiles() {
        let note = |t: &str| sheet_pair_note(&sheet_tiles(t));
        assert!(note("145,20,left").unwrap().contains("write 145:20"));
        assert!(note("34,20,left").is_none() && note("145,20;left").is_none() && note("145:20,left").is_none());
    }

    fn cube(at: Vec3, s: f64) -> PolyMesh {
        let mut m = crate::primitives::make_box(s, s, s, 0);
        for v in &mut m.verts {
            *v = *v + at;
        }
        m
    }

    #[test]
    fn view_parsing_accepts_negatives_and_names() {
        assert_eq!(parse_view("-125,18").unwrap(), (-125.0, Some(18.0), false));
        assert_eq!(parse_view(" -125:18 ").unwrap(), (-125.0, Some(18.0), false));
        assert_eq!(parse_view("34").unwrap(), (-35.0, Some(20.0), false));
        // 34 shows the front and the model's left (-X) side.
        let (_, _, b) = view_basis(-35.0, 20.0);
        assert!(b.x < 0.0 && b.y < 0.0);
        assert_eq!(parse_view("-40").unwrap(), (-40.0, None, false));
        assert_eq!(parse_view("LEFT").unwrap(), (-90.0, Some(0.0), true));
        assert!(parse_view("sideways").is_err());
        let mut o = RenderOptions::default();
        o.set("--view", "left").unwrap();
        assert!(o.is_ortho());
        o.set("az", "-125").unwrap();
        assert!(!o.is_ortho());
        assert_eq!(o.az, -125.0);
        o.set("ortho", "").unwrap();
        assert!(o.is_ortho());
        assert!(o.set("bogus", "1").is_err());
    }

    #[test]
    fn basis_matches_named_views() {
        let (r, u, b) = view_basis(0.0, 0.0);
        assert!((b - Vec3::new(0.0, -1.0, 0.0)).len() < 1e-9 && (r - Vec3::X).len() < 1e-9 && (u - Vec3::Z).len() < 1e-9);
        let (r, u, b) = view_basis(-90.0, 0.0); // left: eye at -X, +Y (muzzle) to screen left
        assert!((b - Vec3::new(-1.0, 0.0, 0.0)).len() < 1e-9 && (r - Vec3::new(0.0, -1.0, 0.0)).len() < 1e-9 && (u - Vec3::Z).len() < 1e-9);
        let (r, u, b) = view_basis(0.0, 90.0);
        assert!((b - Vec3::Z).len() < 1e-9 && (r - Vec3::X).len() < 1e-9 && (u - Vec3::Y).len() < 1e-9);
    }

    #[test]
    fn colour_management_follows_gltf() {
        // A mid-grey sRGB material lit only by ambient must not come back as the linear value.
        assert!((srgb_to_linear(0.5) - 0.214).abs() < 0.01);
        assert!((linear_to_srgb(srgb_to_linear(0.5)) - 0.5).abs() < 1e-4);
        let lut = srgb_lut();
        assert!((lut[128] - srgb_to_linear(128.0 / 255.0)).abs() < 1e-6);
    }

    #[test]
    fn texture_sampling_is_bilinear_with_v_up() {
        // 2x1 image: left black, right white; v is up so rows do not matter here.
        let img = Rgba8 { width: 2, height: 2, rgba: vec![0, 0, 0, 255, 255, 255, 255, 255, 255, 0, 0, 255, 0, 255, 0, 255] };
        let t = Tex { img, clamp: [true, true] };
        let lut = srgb_lut();
        // v = 0.75 -> top row; u = 0.25 -> black texel centre, 0.75 -> white texel centre.
        assert_eq!(t.sample([0.25, 0.75], &lut), [0.0, 0.0, 0.0]);
        assert_eq!(t.sample([0.75, 0.75], &lut), [1.0, 1.0, 1.0]);
        let mid = t.sample([0.5, 0.75], &lut);
        assert!((mid[0] - 0.5).abs() < 1e-6, "bilinear between texels in linear light: {mid:?}");
        // v = 0.25 -> bottom row: red then green.
        assert_eq!(t.sample([0.25, 0.25], &lut), [1.0, 0.0, 0.0]);
        assert_eq!(t.sample([0.75, 0.25], &lut), [0.0, 1.0, 0.0]);
    }

    #[test]
    fn textured_face_shows_texture_and_render_is_deterministic() {
        let mut m = cube(Vec3::ZERO, 1.0);
        // Red 1x1 texture on every face.
        let png = crate::render::encode_png_rgb(1, 1, vec![255, 0, 0]);
        let tex = Texture { name: "red".into(), mime: "image/png", data: png.into(), sampler: [0; 4], uri: None };
        m.materials = vec![Material { color: [1.0, 1.0, 1.0, 1.0], base_color_tex: Some(tex), ..Material::default() }];
        for f in &mut m.faces {
            f.mat_id = 0;
            f.uvs = vec![[0.5, 0.5]; f.verts.len()];
        }
        let parts = [LookPart { name: "Cube", mesh: &m }];
        let mut o = RenderOptions { width: 96, height: 96, info: false, scale_bar: false, ..RenderOptions::default() };
        o.set_view("front").unwrap();
        let a = render_look(&parts, &[], &o).unwrap();
        let px = &a.rgba[(48 * 96 + 48) * 4..][..3];
        assert!(px[0] > 120 && px[1] < 40 && px[2] < 40, "centre pixel should be red, got {px:?}");
        o.labels = true;
        o.wireframe = true;
        o.grid = true;
        o.highlight = vec!["Cube".into()];
        let b = render_look(&parts, &[], &o).unwrap();
        let c = render_look(&parts, &[], &o).unwrap();
        assert_eq!(b.rgba, c.rgba);
        assert!(render_look(&parts, &[], &RenderOptions { focus: vec!["Nope".into()], ..o.clone() }).is_err());
    }

    #[test]
    fn outline_and_labels_change_pixels_deterministically() {
        let a = cube(Vec3::ZERO, 1.0);
        let b = cube(Vec3::new(1.5, 0.0, 0.0), 1.0);
        let parts = [LookPart { name: "A", mesh: &a }, LookPart { name: "B", mesh: &b }];
        let base = RenderOptions { width: 128, height: 128, outline: false, info: false, scale_bar: false, ..RenderOptions::default() };
        let plain = render_look(&parts, &[], &base).unwrap();
        let outlined = render_look(&parts, &[], &RenderOptions { outline: true, ..base.clone() }).unwrap();
        let labelled = render_look(&parts, &[], &RenderOptions { labels: true, ..base.clone() }).unwrap();
        assert_ne!(plain.rgba, outlined.rgba);
        assert_ne!(plain.rgba, labelled.rgba);
        assert_eq!(labelled.rgba, render_look(&parts, &[], &RenderOptions { labels: true, ..base.clone() }).unwrap().rgba);
        let sheet = render_sheet(&parts, &[], "34,left,front,top,back", &base).unwrap();
        assert_eq!((sheet.width, sheet.height), (384, 256));
        let sheet2 = render_sheet(&parts, &[], "-125,18;front", &base).unwrap();
        assert_eq!((sheet2.width, sheet2.height), (256, 128));
        let quad = render_sheet(&parts, &[], "front;right;top;34", &base).unwrap();
        assert_eq!((quad.width, quad.height), (256, 256));
    }

    #[test]
    fn transparent_material_shows_what_is_behind() {
        let paint = |m: &mut PolyMesh, color: [f32; 4], transmission: f32| {
            m.materials = vec![Material { color, transmission, ..Material::default() }];
            m.faces.iter_mut().for_each(|f| f.mat_id = 0);
        };
        let mut back = cube(Vec3::ZERO, 1.0);
        paint(&mut back, [1.0, 0.0, 0.0, 1.0], 0.0);
        let mut pane = cube(Vec3::new(0.0, -1.5, 0.0), 1.0); // in front: the front view looks from -Y
        let mut o = RenderOptions { width: 64, height: 64, info: false, scale_bar: false, outline: false, ao: false, ..RenderOptions::default() };
        o.set_view("front").unwrap();
        let centre = |pane: &PolyMesh| {
            let parts = [LookPart { name: "back", mesh: &back }, LookPart { name: "pane", mesh: pane }];
            let img = render_look(&parts, &[], &o).unwrap();
            [img.rgba[(32 * 64 + 32) * 4], img.rgba[(32 * 64 + 32) * 4 + 2]]
        };
        paint(&mut pane, [0.0, 0.0, 1.0, 1.0], 0.0);
        let [r, b] = centre(&pane);
        assert!(r < 30 && b > 100, "opaque pane hides the red cube: r {r} b {b}");
        paint(&mut pane, [0.0, 0.0, 1.0, 0.4], 0.0);
        let [r, b] = centre(&pane);
        assert!(r > 80 && b > 40, "alpha 0.4 pane blends blue over red: r {r} b {b}");
        paint(&mut pane, [0.0, 0.0, 1.0, 1.0], 1.0);
        let [r, _] = centre(&pane);
        assert!(r > 80, "transmission=1 glass shows the red cube: r {r}");
    }

    #[test]
    fn sheet_cols_override() {
        let a = cube(Vec3::ZERO, 1.0);
        let parts = [LookPart { name: "A", mesh: &a }];
        let mut o = RenderOptions { width: 64, height: 64, info: false, scale_bar: false, ..RenderOptions::default() };
        o.set("cols", "2").unwrap();
        let sheet = render_sheet(&parts, &[], DEFAULT_SHEET, &o).unwrap();
        assert_eq!((sheet.width, sheet.height), (128, 192));
        assert_eq!(o.sheet_cols(1), 1);
        assert!(o.set("cols", "0").is_err() && o.set("cols", "2.5").is_err());
    }

    #[test]
    fn fixed_ortho_scale_maps_points_exactly() {
        // 1 m cube at the origin, 40 px per unit, look-at (0.5, *, 0) -> cube spans x 40..80.
        let m = cube(Vec3::ZERO, 1.0);
        let parts = [LookPart { name: "C", mesh: &m }];
        let mut o = RenderOptions { width: 120, height: 120, info: false, scale_bar: false, outline: false, ao: false, ..RenderOptions::default() };
        o.set_view("front").unwrap();
        o.target = Some([1.0, 0.0, 0.0]);
        o.px_per_unit = Some(40.0);
        let img = render_look(&parts, &[], &o).unwrap();
        let bg = img.rgba[(60 * 120 + 118) * 4];
        let xs: Vec<usize> = (0..120).filter(|&x| img.rgba[(60 * 120 + x) * 4] != bg).collect();
        let lo = m.verts.iter().map(|v| v.x).fold(f64::MAX, f64::min);
        let hi = m.verts.iter().map(|v| v.x).fold(f64::MIN, f64::max);
        let (x0, x1) = (60.0 + (lo - 1.0) * 40.0, 60.0 + (hi - 1.0) * 40.0);
        assert!((xs[0] as f64 - x0).abs() <= 1.0 && (*xs.last().unwrap() as f64 + 1.0 - x1).abs() <= 1.0, "{xs:?} vs {x0}..{x1}");
    }

    #[test]
    fn ref_plane_placement_and_scale() {
        // 200x100 px image, crop 100x50 at (50, 25), 0.5 m wide -> 0.25 m tall; left view.
        let png = crate::render::encode_png_rgb(200, 100, vec![128; 200 * 100 * 3]);
        let tex = Texture { name: "ref".into(), mime: "image/png", data: png.into(), sampler: [0; 4], uri: None };
        let r = RefImage::new("left", tex.clone(), Some([50.0, 25.0, 100.0, 50.0]), RefSize::Size(0.5, 0.0), Some([0.0, 1.0, 2.0]), 0.5, true).unwrap();
        assert_eq!(r.size, [0.5, 0.25]);
        let c = r.corners(&Aabb::empty());
        // Left view: screen right = -Y, up = +Z; top-left corner at +Y, +Z.
        assert!((c[0] - Vec3::new(0.0, 1.25, 2.125)).len() < 1e-9, "{:?}", c[0]);
        assert!((c[2] - Vec3::new(0.0, 0.75, 1.875)).len() < 1e-9, "{:?}", c[2]);
        let s = RefImage::new("top", tex.clone(), None, RefSize::PxPerUnit(400.0), None, 1.0, false).unwrap();
        assert_eq!(s.size, [0.5, 0.25]);
        // Default centre: model centre pushed to the view's camera side (+Z for top).
        let mut bb = Aabb::empty();
        bb.include(Vec3::new(-1.0, -1.0, 0.0));
        bb.include(Vec3::new(1.0, 1.0, 1.0));
        let cs = s.corners(&bb);
        assert!(cs.iter().all(|p| p.z > 1.0));
        let mut t = RefImage::new("top", tex.clone(), None, RefSize::Size(2.0, 1.0), Some([0.0, 0.0, 0.0]), 1.0, true).unwrap();
        t.rot = -90.0; // image left edge -> +Y (screen up in the top view)
        let ct = t.corners(&Aabb::empty());
        assert!((ct[0] - Vec3::new(0.5, 1.0, 0.0)).len() < 1e-9 && (ct[3] - Vec3::new(-0.5, 1.0, 0.0)).len() < 1e-9, "{ct:?}");
        assert!(RefImage::new("iso", tex, None, RefSize::Size(1.0, 1.0), None, 0.5, true).is_err());
    }

    #[test]
    fn ref_plane_matches_model_in_its_ortho_view() {
        // Image: white with a black 50x50 square in the middle of a 100x100 image; the plane is
        // 2 m wide, so the square covers a 1 m cube centred at the origin exactly.
        let mut px = vec![255u8; 100 * 100 * 3];
        for y in 25..75 {
            for x in 25..75 {
                px[(y * 100 + x) * 3..][..3].copy_from_slice(&[0, 0, 0]);
            }
        }
        let tex = Texture { name: "sq".into(), mime: "image/png", data: crate::render::encode_png_rgb(100, 100, px).into(), sampler: [0; 4], uri: None };
        let r = RefImage::new("front", tex, None, RefSize::Size(2.0, 2.0), Some([0.0, 0.0, 0.0]), 1.0, false).unwrap();
        let m = cube(Vec3::ZERO, 1.0);
        let parts = [LookPart { name: "C", mesh: &m }];
        let mut o = RenderOptions { width: 200, height: 200, info: false, scale_bar: false, outline: false, focus: vec!["C".into()], ..RenderOptions::default() };
        o.set_view("front").unwrap();
        let with = render_look(&parts, std::slice::from_ref(&r), &o).unwrap();
        let without = render_look(&parts, std::slice::from_ref(&r), &RenderOptions { refs: false, ..o.clone() }).unwrap();
        // Find the cube's screen extent in the plain render and the black square's in the overlay.
        let dark = |img: &Image, x: usize, y: usize| img.rgba[(y * 200 + x) * 4] < 20;
        let row = 100;
        let sq: Vec<usize> = (0..200).filter(|&x| dark(&with, x, row)).collect();
        let bgc = without.rgba[(row * 200 + 2) * 4];
        let cube_px: Vec<usize> = (0..200).filter(|&x| without.rgba[(row * 200 + x) * 4] != bgc).collect();
        assert!(!sq.is_empty() && !cube_px.is_empty());
        assert!((sq[0] as i64 - cube_px[0] as i64).abs() <= 1 && (*sq.last().unwrap() as i64 - *cube_px.last().unwrap() as i64).abs() <= 1,
            "square {}..{} vs cube {}..{}", sq[0], sq.last().unwrap(), cube_px[0], cube_px.last().unwrap());
    }
}
