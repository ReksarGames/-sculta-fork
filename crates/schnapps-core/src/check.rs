//! `schnapps check`: one compact text report after an eval, so an agent iterates without images —
//! exported GLB re-inspected (watertight per node), triangles per part against a budget and a
//! target, lint counts + worst findings, collisions of `anim()` clips, bbox, and silhouette IoU per view with the region
//! that misses most (the `look` comparison, numbers only).

use crate::invariants::{LintOptions, LintSeverity, MeshInvariants};
use crate::look::{look, LookOptions};
use crate::{Observation, PolyMesh, Scene};
use std::collections::BTreeMap;
use std::path::PathBuf;

#[derive(Clone, Debug, Default)]
pub struct CheckOptions {
    /// Reference comparison (`ref`, `ref_crop`, `view`, ...); `None` = no IoU.
    pub look: Option<LookOptions>,
    /// Triangle budget per part; a key `A+B` is the sum of parts A and B.
    pub budget: Vec<(String, usize)>,
    /// Overall triangle target (min, max).
    pub target: Option<(usize, usize)>,
    /// Export the scene here before checking (any scene format; a GLB is re-read and checked).
    pub out: Option<PathBuf>,
    /// Also return a PNG: the reference comparison with `look`, else a contact sheet.
    pub render: bool,
    /// Parts left out of the IoU silhouettes and the PNG (still counted in tris, lint and export).
    pub hide: Vec<String>,
}

pub struct CheckOutput {
    pub text: String,
    pub png: Option<Vec<u8>>,
}

/// `Head=3000, Grip+GripStrap=2500` or one `Name=N` / `Name N` per line (`#` comments).
pub fn parse_budget(s: &str) -> Result<Vec<(String, usize)>, String> {
    let mut out = Vec::new();
    for item in s.split([',', '\n', ';']) {
        let item = item.split('#').next().unwrap_or("").trim();
        if item.is_empty() {
            continue;
        }
        let (k, v) = item
            .split_once(['=', ':', ' ', '\t'])
            .ok_or_else(|| format!("budget: '{item}': expected Name=TRIS"))?;
        let n = v.trim().replace('_', "").parse::<usize>().map_err(|_| format!("budget: '{item}': '{}' is not a triangle count", v.trim()))?;
        out.push((k.trim().replace(' ', ""), n));
    }
    Ok(out)
}

/// `14000` or `13000-15000`.
pub fn parse_target(s: &str) -> Result<(usize, usize), String> {
    let num = |t: &str| t.trim().replace('_', "").parse::<usize>().map_err(|_| format!("target_tris: '{s}': expected N or MIN-MAX"));
    let (lo, hi) = match s.split_once('-') {
        Some((a, b)) => (num(a)?, num(b)?),
        None => (num(s)?, num(s)?),
    };
    if lo > hi || hi == 0 {
        return Err(format!("target_tris: '{s}': expected 0 < MIN <= MAX"));
    }
    Ok((lo, hi))
}

fn tris(m: &PolyMesh) -> usize {
    m.faces.iter().map(|f| f.verts.len().saturating_sub(2)).sum()
}

/// Run every check on an evaluated scene. Errors only for an export or reference failure.
/// `obs` = the eval just run (its time and warnings head the report); `None` checks a scene as is.
pub fn check(scene: &Scene, obs: Option<&Observation>, o: &CheckOptions) -> Result<CheckOutput, String> {
    let mut lines = Vec::new();
    if let Some(obs) = obs {
        lines.push(format!("eval ok: {} parts, {:.0} ms", obs.parts.len(), obs.elapsed_ms));
        lines.extend(obs.warnings.iter().take(3).map(|w| format!("warn: {}", w.lines().next().unwrap_or(""))));
        if obs.warnings.len() > 3 {
            lines.push(format!("warn: +{} more", obs.warnings.len() - 3));
        }
    }

    // Parts as exported: the file written with `out`, else the scene GLB in memory.
    let glb = match &o.out {
        Some(p) => {
            scene.export_scene_path(p).map_err(|e| format!("export {}: {e}", p.display()))?;
            p.extension().is_some_and(|e| e.eq_ignore_ascii_case("glb")).then(|| std::fs::read(p).map_err(|e| format!("read {}: {e}", p.display()))).transpose()?
        }
        None => None,
    };
    let glb = match glb {
        Some(b) => b,
        None => scene.export_scene_glb_bytes(true).map_err(|e| format!("GLB export: {e}"))?,
    };
    let nodes = crate::import::read_glb_parts(&glb, None)?;
    let mut part_tris: BTreeMap<String, usize> = BTreeMap::new();
    let mut part_area: BTreeMap<String, f64> = BTreeMap::new();
    let mut bad = Vec::new();
    let scene_parts = scene.part_names();
    for (node, mesh) in &nodes {
        // Instance nodes `Bolts_0..N` count as their `inst(name=Bolts)`.
        let name = match node.rsplit_once('_') {
            Some((base, n)) if !scene_parts.contains(node) && !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()) => base.to_string(),
            _ => node.clone(),
        };
        let name = &name;
        *part_tris.entry(name.clone()).or_default() += tris(mesh);
        let s = mesh.aabb().size();
        *part_area.entry(name.clone()).or_default() += 2.0 * (s.x * s.y + s.y * s.z + s.z * s.x);
        let inv = MeshInvariants::compute(mesh);
        if !(inv.watertight && inv.consistent_winding) {
            // Bad already in the scene, or broken only by the export?
            let src = scene.get_part(name).ok().map(|m| MeshInvariants::compute(m)).filter(|i| i.watertight && i.consistent_winding);
            // The scene's own mesh has the script's coordinates; the read-back one is Z-up.
            let place = if src.is_some() { None } else { scene.get_part(name).ok().and_then(|m| crate::boolean::diagnose_bad_edges(m)) };
            bad.push(format!(
                "{name} (NM={} B={}{}{})",
                inv.non_manifold_edges,
                inv.boundary_edges,
                if src.is_some() { ", export only" } else { "" },
                place.map_or(String::new(), |p| format!(", {p}"))
            ));
        }
    }
    let total: usize = part_tris.values().sum();
    let what = o.out.as_ref().map_or("scene GLB".to_string(), |p| p.display().to_string());
    lines.push(if bad.is_empty() {
        format!("export {what}: {} nodes, all watertight", nodes.len())
    } else {
        format!("export {what}: {} nodes, NOT watertight: {}", nodes.len(), bad.join(", "))
    });

    // Triangles: total vs target, budget rows, then the rest by size.
    let mut tri_line = format!("tris {total}");
    let mut hint = None;
    if let Some((lo, hi)) = o.target {
        let rel = |t: usize| (total as f64 - t as f64) / t as f64 * 100.0;
        if total < lo {
            tri_line.push_str(&format!(" target {lo}-{hi}: UNDER {:.0}%", -rel(lo)));
            if total as f64 <= lo as f64 * 0.9 {
                // Large parts with few triangles = flat / simple: most room for P1/P2 detail.
                let mut coarse: Vec<(&String, f64)> = part_tris.iter().map(|(n, t)| (n, part_area[n] / (*t).max(1) as f64)).collect();
                coarse.sort_by(|a, b| b.1.total_cmp(&a.1));
                let names: Vec<&str> = coarse.iter().take(3).map(|c| c.0.as_str()).collect();
                hint = Some(format!("hint: under target by {:.0}% — add P1/P2 detail on: {}", -rel(lo), names.join(", ")));
            }
        } else if total > hi {
            tri_line.push_str(&format!(" target {lo}-{hi}: OVER {:.0}%", rel(hi)));
            let mut heavy: Vec<(&String, &usize)> = part_tris.iter().collect();
            heavy.sort_by(|a, b| b.1.cmp(a.1));
            let names: Vec<&str> = heavy.iter().take(3).map(|c| c.0.as_str()).collect();
            hint = Some(format!("hint: over target by {:.0}% — heaviest: {}", rel(hi), names.join(", ")));
        } else {
            tri_line.push_str(&format!(" target {lo}-{hi}: ok"));
        }
    }
    lines.push(tri_line);
    let mut used = Vec::new();
    if !o.budget.is_empty() {
        let mut rows = Vec::new();
        for (key, limit) in &o.budget {
            let mut sum = 0;
            for n in key.split('+') {
                match part_tris.get(n) {
                    Some(t) => sum += t,
                    None => {
                        // Not a part: a group name or path stands for the parts under it.
                        let under = |g: &str| format!("/{g}/").contains(&format!("/{}/", n.trim_matches('/')));
                        let members: Vec<String> =
                            part_tris.keys().filter(|p| scene.part_group(p).is_some_and(under)).cloned().collect();
                        if members.is_empty() {
                            rows.push(format!("{n}=? (no such part or group)"));
                        }
                        sum += members.iter().map(|m| part_tris[m]).sum::<usize>();
                        used.extend(members);
                    }
                }
                used.push(n.to_string());
            }
            let flag = if sum > *limit { format!(" OVER +{:.0}%", (sum - limit) as f64 / *limit as f64 * 100.0) } else { String::new() };
            rows.push(format!("{key} {sum}/{limit}{flag}"));
        }
        lines.push(format!("budget: {}", rows.join(", ")));
    }
    let mut rest: Vec<(&String, &usize)> = part_tris.iter().filter(|(n, _)| !used.contains(n)).collect();
    rest.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
    if !rest.is_empty() {
        let shown: Vec<String> = rest.iter().take(12).map(|(n, t)| format!("{n} {t}")).collect();
        let more = if rest.len() > 12 { format!(", +{} more", rest.len() - 12) } else { String::new() };
        lines.push(format!("{}: {}{more}", if o.budget.is_empty() { "parts" } else { "unbudgeted" }, shown.join(", ")));
    }
    lines.extend(hint);

    // Bbox in script coordinates (the renderer's parts, turned back from Z-up).
    let parts = scene.view_parts(&crate::render::look::RenderOptions { colliders: true, ..Default::default() }, None).map_err(|e| e.to_string())?;
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for (_, m) in &parts {
        for v in &m.verts {
            let p = if scene.export_settings.y_up { [v.x, v.z, -v.y] } else { [v.x, v.y, v.z] };
            for i in 0..3 {
                lo[i] = lo[i].min(p[i]);
                hi[i] = hi[i].max(p[i]);
            }
        }
    }
    lines.push(format!(
        "bbox {:.4} x {:.4} x {:.4} {} (min {:.4},{:.4},{:.4} max {:.4},{:.4},{:.4})",
        hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], scene.unit, lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]
    ));

    // Lint: counts per type, then the five worst (WARN first).
    let rep = scene.lint(LintOptions::default());
    let found: Vec<_> = rep.findings.iter().filter(|f| f.code != "EMPTY_SCENE").collect();
    if found.is_empty() {
        lines.push("lint: clean".into());
    } else {
        let mut counts: BTreeMap<(bool, &str), usize> = BTreeMap::new();
        for f in &found {
            *counts.entry((f.severity != LintSeverity::Warn, f.code.as_str())).or_default() += 1;
        }
        let c: Vec<String> = counts.iter().map(|((info, code), n)| format!("{}|{code} x{n}", if *info { "INFO" } else { "WARN" })).collect();
        lines.push(format!("lint: {}", c.join(", ")));
        let mut worst = found.clone();
        worst.sort_by_key(|f| f.severity != LintSeverity::Warn);
        for f in worst.iter().take(5) {
            let msg: String = f.message.chars().take(160).collect::<String>().trim_end_matches([';', ' ']).to_string();
            lines.push(format!("  [{}|{}] {}: {msg}", f.severity.as_str(), f.code, f.part));
        }
    }

    // Moving parts: what each clip drives into its neighbours.
    let flexible = scene.flexible_parts();
    if !scene.animations().is_empty() && !flexible.is_empty() {
        lines.push(format!("flexible, not checked for collisions: {}", flexible.join(", ")));
    }
    for clip in scene.animations() {
        let found = scene.clip_hits(&clip.name).map_err(|e| e.to_string())?;
        let head = format!("anim '{}' {} s:", clip.name, clip.length());
        let unit = scene.unit;
        lines.push(match (found.hits.len(), found.coarse.len()) {
            (0, 0) => format!("{head} nothing collides"),
            (0, _) => format!("{head} no collision found, but not every step was checked"),
            (n, _) => format!("{head} {n} pair(s) collide, deepest first"),
        });
        lines.push(format!("  moves: {}", clip.tracks.iter().map(|t| t.range()).collect::<Vec<_>>().join(", ")));
        lines.extend(found.hits.iter().take(4).map(|h| match h.drag {
            None if h.rest > 0.0 => format!("  {}<->{}: modelled {:.4} {unit} into each other, {:.4} deep at {:.2} s, deeper from {:.2} s", h.a, h.b, h.rest, h.depth, h.time, h.from),
            None => format!("  {}<->{}: {:.4} {unit} deep at {:.2} s, from {:.2} s", h.a, h.b, h.depth, h.time, h.from),
            Some(d) => format!("  {}<->{}: modelled {:.4} {unit} into each other and dragged {d:.4} along by {:.2} s", h.a, h.b, h.rest, h.time),
        }));
        lines.extend(found.coarse.iter().take(4).map(|(a, b, gap)| {
            format!("  {a}<->{b}: moves too far to check every step, looked at every {gap:.4} {unit} only; split the clip or look at a video")
        }));
    }

    // Silhouette IoU per view against the reference, numbers only.
    let mut png = None;
    if let Some(lo) = &o.look {
        let mut lo = lo.clone();
        lo.text_only = !o.render;
        lo.render.hide.extend(o.hide.iter().cloned());
        let res = look(scene, &lo)?;
        for ((v, score), miss) in res.ious.iter().zip(&res.misses) {
            lines.push(format!("iou {v} {score:.3}{}{miss}", if miss.is_empty() { "" } else { " — " }));
        }
        lines.extend(res.text.lines().filter(|l| l.starts_with("note: bbox fit")).map(str::to_string));
        if o.render {
            png = Some(res.png);
        }
    } else if o.render {
        let mut lo = LookOptions::default();
        lo.set("view", "sheet")?;
        lo.render.hide = o.hide.clone();
        png = Some(look(scene, &lo)?.png);
    }
    Ok(CheckOutput { text: lines.join("\n"), png })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_budget_and_target() {
        let b = parse_budget("Head=3000, Grip+GripStrap=2_500\n# note\nNeck 600").unwrap();
        assert_eq!(b, [("Head".into(), 3000), ("Grip+GripStrap".into(), 2500), ("Neck".into(), 600)]);
        assert!(parse_budget("Head").is_err() && parse_budget("Head=x").is_err());
        assert_eq!(parse_target("13000-15000").unwrap(), (13000, 15000));
        assert_eq!(parse_target("14000").unwrap(), (14000, 14000));
        assert!(parse_target("15000-13000").is_err() && parse_target("a").is_err());
    }

    #[test]
    fn reports_tris_budget_hint_and_iou() {
        let mut scene = Scene::new();
        scene.set_part("Big", crate::primitives::make_box(2.0, 2.0, 2.0, 1)).unwrap();
        let mut small = crate::primitives::make_box(0.2, 0.2, 0.2, 1);
        small.verts.iter_mut().for_each(|p| p.x += 2.0);
        scene.set_part("Small", small).unwrap();
        let obs = Observation { ok: true, boolean_approximate: false, elapsed_ms: 1.0, parts: Default::default(), diff: String::new(), warnings: vec![], sections: vec![], chord_features: vec![], text: String::new() };
        let o = CheckOptions { budget: vec![("Big".into(), 10)], target: Some((1000, 2000)), ..Default::default() };
        let t = check(&scene, Some(&obs), &o).unwrap().text;
        assert!(t.contains("all watertight"), "{t}");
        assert!(t.contains("tris 24 target 1000-2000: UNDER 98%"), "{t}");
        assert!(t.contains("budget: Big 12/10 OVER +20%") && t.contains("unbudgeted: Small 12"), "{t}");
        assert!(t.contains("add P1/P2 detail on: Big, Small"), "{t}");
        // A group name stands for its parts.
        scene.set_part_group("Big", "Cab/Door").unwrap();
        scene.set_part_group("Small", "Cab").unwrap();
        let o = CheckOptions { budget: vec![("Cab".into(), 30), ("Cab/Door".into(), 12), ("Roof".into(), 5)], ..Default::default() };
        let t = check(&scene, Some(&obs), &o).unwrap().text;
        assert!(t.contains("Cab 24/30, Cab/Door 12/12, Roof=? (no such part or group)") && !t.contains("unbudgeted"), "{t}");
        assert!(t.contains("bbox 3.1000 x 2.0000 x 2.0000"), "{t}");

        // Reference = a square silhouette; the wider model fitted onto it leaves red/blue cells.
        let dir = std::env::temp_dir().join(format!("schnapps_check_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (w, h) = (120usize, 60usize);
        let rgb = (0..w * h).flat_map(|i| [if (10..50).contains(&(i % w)) && (10..50).contains(&(i / w)) { 255 } else { 0 }; 3]).collect();
        let refp = dir.join("ref.png");
        std::fs::write(&refp, crate::look::Canvas { w, h, rgb }.png()).unwrap();
        let mut lo = LookOptions::default();
        lo.set("ref", refp.to_str().unwrap()).unwrap();
        lo.set("view", "front").unwrap();
        let o = CheckOptions { look: Some(lo.clone()), render: false, ..Default::default() };
        let r = check(&scene, Some(&obs), &o).unwrap();
        assert!(r.png.is_none());
        let iou = r.text.lines().find(|l| l.starts_with("iou front")).unwrap_or_else(|| panic!("{}", r.text)).to_string();
        assert!(iou.contains(" — missing ") || iou.contains(" — extra "), "{iou}");
        // hide: the cube alone fits the square silhouette better; tris still count the hidden part.
        let score = |t: &str| t.lines().find(|l| l.starts_with("iou front")).unwrap()[10..15].parse::<f64>().unwrap();
        let o = CheckOptions { look: Some(lo), hide: vec!["Small".into()], ..Default::default() };
        let h = check(&scene, Some(&obs), &o).unwrap().text;
        assert!(score(&h) > score(&r.text) && h.contains("tris 24"), "{h}\n{}", r.text);
        let o = CheckOptions { hide: vec!["Nope".into()], render: true, ..Default::default() };
        assert!(check(&scene, None, &o).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
