//! Transactional multi-part modeling scene with O(1) copy-on-write snapshots,
//! automatic topological invariant checks, and a compact (~100-token) LLM observation channel.

use crate::anim::{base_name, Animation, ClipHit, ClipHits, Motion, Track};
use crate::import::GlbImportWarnings;
use crate::boolean::{
    boolean_op_certified, tool_nudge_warning, with_tool_nudge_report, BoolOp, OverlapCheck, ToolNudge,
    BOOLEAN_APPROXIMATE_CODE,
};
use crate::export_opts::{
    export_mesh_with_options, export_mesh_with_options_named, write_glb_bytes_opts_named, ExportSettings, GlbOptions,
};
use crate::features::{extract_features, MeshFeatures};
use crate::instancing::{GlbSceneOptions, SceneExportNode, Trs};
use crate::invariants::{DisplayVolume, MeshInvariants};
use crate::math::{Aabb, Vec3};
use crate::mesh::{Pivot, PolyMesh};
use crate::ops;
use crate::primitives;
use crate::selector::{EdgeSelector, FaceSelector};
use crate::units::Unit;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::path::Path;
use std::sync::{Arc, OnceLock};
use thiserror::Error;

/// What to do about overlapping shells. Only `mirror`, `array` and `radial` take `union=`.
const OVERLAP_HINT: &str = "Split the shells into separate parts or use union=true with mirror, array or radial.";

#[derive(Debug, Error)]
pub enum SceneError {
    #[error("unknown part '{0}' (existing parts: {1})")]
    UnknownPart(String, String),
    #[error("unknown checkpoint '{0}'{1}")]
    UnknownCheckpoint(String, String),
    #[error("no checkpoints saved (save one with tx checkpoint, or use undo)")]
    NoCheckpoints,
    #[error("nothing to undo")]
    NothingToUndo,
    #[error("scene has no parts to export")]
    EmptyScene,
    #[error("operation failed: {0}")]
    OpFailed(String),
    #[error("invariant violation on '{part}': {reason} (auto-rolled back)")]
    InvariantViolation { part: String, reason: String },
}

#[derive(Debug)]
struct CachedPart {
    mesh: Arc<PolyMesh>,
    inv: MeshInvariants,
    certs: (bool, bool),
    overlap: OnceLock<OverlapCheck>,
    self_ix: OnceLock<OverlapCheck>,
    sealed_cavities: OnceLock<usize>,
    features: OnceLock<MeshFeatures>,
    bad_edges: OnceLock<Option<String>>,
}

impl CachedPart {
    fn new(
        mesh: Arc<PolyMesh>,
        inv: MeshInvariants,
        certs: (bool, bool),
        overlap: Option<OverlapCheck>,
        self_ix: Option<OverlapCheck>,
    ) -> Self {
        let overlap_cell = OnceLock::new();
        if let Some(ov) = overlap {
            let _ = overlap_cell.set(ov);
        }
        let self_ix_cell = OnceLock::new();
        if let Some(si) = self_ix {
            let _ = self_ix_cell.set(si);
        }
        Self {
            mesh,
            inv,
            certs,
            overlap: overlap_cell,
            self_ix: self_ix_cell,
            sealed_cavities: OnceLock::new(),
            features: OnceLock::new(),
            bad_edges: OnceLock::new(),
        }
    }

    fn features(&self) -> &MeshFeatures {
        self.features.get_or_init(|| extract_features(&self.mesh))
    }

    fn overlap_check(&self) -> OverlapCheck {
        *self.overlap.get_or_init(|| {
            if self.inv.components > 1 && !self.mesh.glued {
                crate::boolean::check_overlapping_components(&self.mesh)
            } else {
                OverlapCheck::Clear
            }
        })
    }

    fn sealed_cavities(&self) -> usize {
        *self.sealed_cavities.get_or_init(|| crate::boolean::count_sealed_cavities(&self.mesh))
    }

    fn self_ix_check(&self) -> OverlapCheck {
        *self.self_ix.get_or_init(|| {
            if self.mesh.glued {
                return OverlapCheck::Clear;
            }
            crate::boolean::check_self_intersections(
                &self.mesh,
                crate::boolean::SELF_INTERSECTION_BUDGET,
            )
        })
    }
}

/// Lightweight scene-graph instance sharing an immutable `Arc<PolyMesh>` prototype with a TRS transform.
#[derive(Debug, Clone)]
pub struct SceneInstance {
    pub name: String,
    pub mesh: Arc<PolyMesh>,
    pub trs: Trs,
    pub group: Option<String>,
}

/// World bounds allow the contact sweep to skip most pairs without copying instance geometry.
struct ContactMesh<'a> {
    name: &'a str,
    source: &'a PolyMesh,
    transform: Option<Trs>,
    bounds: Aabb,
    transformed: std::cell::OnceCell<PolyMesh>,
}

impl ContactMesh<'_> {
    fn mesh(&self) -> &PolyMesh {
        match self.transform {
            Some(trs) => self
                .transformed
                .get_or_init(|| trs.transform_mesh(self.source)),
            None => self.source,
        }
    }
}

#[derive(Debug, Clone)]
struct SceneSnapshot {
    boolean_approximate: bool,
    parts: BTreeMap<String, Arc<CachedPart>>,
    part_groups: BTreeMap<String, String>,
    group_pivots: BTreeMap<String, Pivot>,
    group_frames: Arc<crate::import::GroupFrames>,
    instances: BTreeMap<String, Vec<SceneInstance>>,
    occluders: BTreeMap<String, Arc<PolyMesh>>,
    refimages: BTreeMap<String, crate::render::look::RefImage>,
    animations: Vec<Animation>,
    collider_parts: BTreeMap<String, String>,
    scalars: BTreeMap<String, f64>,
    consumed_operands: BTreeSet<String>,
    part_order: Vec<String>,
    op_counter: u32,
    unit: Unit,
    export_settings: ExportSettings,
    /// Monotonic checkpoint save order (0 for undo/tx snapshots; >0 for saved checkpoints).
    saved_seq: u64,
}

#[derive(Debug, Clone, Default)]
struct SceneHistory {
    snapshots: BTreeMap<String, SceneSnapshot>,
    undo_stack: Vec<SceneSnapshot>,
}

/// Full transactional savepoint for `eval_script`, isolated from `undo_stack` and `snapshots`
/// so in-script `undo()`, `rollback()`, and `checkpoint()` cannot corrupt error recovery.
#[derive(Debug, Clone)]
pub struct SceneTransaction {
    pre_snapshot: SceneSnapshot,
    pre_revision: u64,
    pre_warnings: Vec<String>,
    pre_notes: Vec<String>,
    history: Box<SceneHistory>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Observation {
    pub ok: bool,
    /// True if this session has accepted a known perturbed Boolean. False is not an exactness proof.
    #[serde(default)]
    pub boolean_approximate: bool,
    pub elapsed_ms: f64,
    pub parts: BTreeMap<String, MeshInvariants>,
    pub diff: String,
    pub warnings: Vec<String>,
    pub text: String,
}

#[derive(Debug, Clone)]
pub struct Scene {
    parts: BTreeMap<String, Arc<CachedPart>>,
    part_groups: BTreeMap<String, String>,
    group_pivots: BTreeMap<String, Pivot>,
    group_frames: Arc<crate::import::GroupFrames>,
    instances: BTreeMap<String, Vec<SceneInstance>>,
    /// Bake-only occluders (`occluder()`): cast AO in `bake_ao`/`bake_ao_tex`, never exported or refined.
    occluders: BTreeMap<String, Arc<PolyMesh>>,
    /// Viewport-only reference image planes (`refimage()`), one per view: drawn by the look
    /// renderer, never exported, baked or linted.
    refimages: BTreeMap<String, crate::render::look::RefImage>,
    animations: Vec<Animation>,
    /// The part each `collider()` node was made for, until `parent()` puts it elsewhere.
    collider_parts: BTreeMap<String, String>,
    scalars: BTreeMap<String, f64>,
    consumed_operands: BTreeSet<String>,
    /// Live part names in assignment order, newest last.
    part_order: Vec<String>,
    history: Box<SceneHistory>,
    op_counter: u32,
    revision: u64,
    last_rendered_rev: u64,
    last_exported_rev: u64,
    /// Length unit of model coordinates (default metre); declared/converted by unit-aware exporters.
    pub unit: Unit,
    /// glTF export defaults (pivot, auto-smooth), set by `pivot(...)` / `smooth(...)` statements or CLI flags.
    pub export_settings: ExportSettings,
    pub strict_manifold: bool,
    // Conservative scene-wide provenance, restored with undo and checkpoints.
    boolean_approximate: bool,
    pub allow_fs_import: bool,
    pub fs_import_root: Option<std::path::PathBuf>,
    /// Folder of the script being run: relative `load()` / `texture=` paths resolve against it
    /// (not the working directory). `None` keeps them relative to the working directory.
    pub script_dir: Option<std::path::PathBuf>,
    /// Additional allowed root directories for filesystem imports (e.g. repeatable MCP `--root`).
    /// Boxed to keep `Scene` compact in enums (`LoadedGeometry` / `LoadedCadInput`).
    fs_import_roots: Option<Box<[std::path::PathBuf]>>,
    pub max_faces_per_part: usize,
    pub max_statements: usize,
    pub assets: BTreeMap<String, Vec<u8>>,
    pub query_notes: Vec<String>,
    pub eval_warnings: Vec<String>,
}

impl Default for Scene {
    fn default() -> Self {
        Self::new()
    }
}

fn observed_volume_delta(previous: f64, current: f64) -> f64 {
    let delta = current - previous;
    let tolerance = previous.abs().max(current.abs()) * 1e-9;
    if delta.abs() > tolerance {
        delta
    } else {
        0.0
    }
}

impl Scene {
    pub fn new() -> Self {
        Self {
            parts: BTreeMap::new(),
            part_groups: BTreeMap::new(),
            group_pivots: BTreeMap::new(),
            group_frames: Arc::default(),
            instances: BTreeMap::new(),
            occluders: BTreeMap::new(),
            refimages: BTreeMap::new(),
            animations: Vec::new(),
            collider_parts: BTreeMap::new(),
            scalars: BTreeMap::new(),
            consumed_operands: BTreeSet::new(),
            part_order: Vec::new(),
            history: Box::new(SceneHistory::default()),
            op_counter: 0,
            revision: 0,
            last_rendered_rev: u64::MAX,
            last_exported_rev: u64::MAX,
            unit: Unit::default(),
            export_settings: ExportSettings::default(),
            strict_manifold: false,
            boolean_approximate: false,
            allow_fs_import: true,
            fs_import_root: None,
            script_dir: None,
            fs_import_roots: None,
            max_faces_per_part: 200_000,
            max_statements: 4_096,
            assets: BTreeMap::new(),
            query_notes: Vec::new(),
            eval_warnings: Vec::new(),
        }
    }

    /// Monotonic revision counter bumped whenever scene geometry, units, or rollback/undo state mutates.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Change the model unit as a standalone, undoable edit.
    pub fn set_unit(&mut self, unit: Unit) {
        if self.unit != unit {
            self.push_undo();
            self.unit = unit;
            self.revision += 1;
        }
    }

    /// Record that the current scene revision has been visually rendered (e.g. PNG preview).
    pub fn mark_rendered(&mut self) {
        self.last_rendered_rev = self.revision;
    }

    /// Record that the current scene revision has been exported (e.g. GLB/STEP/3MF/STL/OBJ/SVG/BLEND).
    pub fn mark_exported(&mut self) {
        self.last_exported_rev = self.revision;
    }

    /// Revision number of the most recent recorded render, if any.
    pub fn last_rendered_revision(&self) -> Option<u64> {
        (self.last_rendered_rev != u64::MAX).then_some(self.last_rendered_rev)
    }

    /// Revision number of the most recent recorded export, if any.
    pub fn last_exported_revision(&self) -> Option<u64> {
        (self.last_exported_rev != u64::MAX).then_some(self.last_exported_rev)
    }

    /// True if a render was previously recorded and the scene has mutated since then.
    pub fn is_stale_since_render(&self) -> bool {
        self.last_rendered_revision()
            .is_some_and(|r| r < self.revision)
    }

    /// True if an export was previously recorded and the scene has mutated since then.
    pub fn is_stale_since_export(&self) -> bool {
        self.last_exported_revision()
            .is_some_and(|r| r < self.revision)
    }

    /// Configure multiple allowed root directories for filesystem imports (`load()`/`import()`).
    pub fn set_fs_import_roots(&mut self, roots: Vec<std::path::PathBuf>) {
        self.fs_import_roots = if roots.is_empty() {
            None
        } else {
            Some(roots.into_boxed_slice())
        };
    }

    /// Additional allowed root directories for filesystem imports.
    pub fn fs_import_roots(&self) -> &[std::path::PathBuf] {
        self.fs_import_roots.as_deref().unwrap_or(&[])
    }

    /// Compact verification/export freshness summary for agents and supervising Watchers.
    /// When `only_if_stale` is true, returns `None` unless the scene mutated after a prior render or export.
    pub fn sync_status(&self, only_if_stale: bool) -> Option<String> {
        let stale_r = self.is_stale_since_render();
        let stale_e = self.is_stale_since_export();
        if only_if_stale && !stale_r && !stale_e {
            return None;
        }
        let fmt_slot = |label: &str, rev: Option<u64>| match rev {
            None => format!("{label}=none"),
            Some(r) if r == self.revision => format!("{label}=r{r}(ok)"),
            Some(r) => format!("{label}=r{r}(stale)"),
        };
        Some(format!(
            "sync: rev=r{} {} {}",
            self.revision,
            fmt_slot("render", self.last_rendered_revision()),
            fmt_slot("export", self.last_exported_revision()),
        ))
    }

    /// Persist a scalar variable on the scene (participates in transactional checkpoints, rollbacks, and undo).
    pub fn set_scalar(&mut self, name: impl Into<String>, val: f64) {
        self.scalars.insert(name.into(), val);
    }

    /// Look up a persisted scalar variable on the scene.
    pub fn get_scalar(&self, name: &str) -> Option<f64> {
        self.scalars.get(name).copied()
    }

    /// Borrow all persisted scalar variables on the scene.
    pub fn scalars(&self) -> &BTreeMap<String, f64> {
        &self.scalars
    }

    /// Remove all persisted scalar variables from the scene.
    pub fn clear_scalars(&mut self) {
        self.scalars.clear();
    }

    /// Attach an in-memory binary asset (e.g. `.glb`, `.obj`, `.stl`) for zero-disk `load("name")` in servers/WASM.
    pub fn insert_asset(&mut self, name: impl Into<String>, bytes: Vec<u8>) {
        let key = name.into();
        if !self.assets.contains_key(&key) && self.assets.len() >= 32 {
            if let Some(first) = self.assets.keys().next().cloned() {
                self.assets.remove(&first);
            }
        }
        self.assets.insert(key, bytes);
    }

    /// Load a mesh from attached in-memory assets or (if `allow_fs_import`) from disk,
    /// with an optional explicit `yup` override for `.glb` imports.
    pub fn load_asset_mesh_with_opts(
        &self,
        path_or_key: &str,
        yup: Option<bool>,
    ) -> Result<PolyMesh, String> {
        self.load_asset_mesh_with_warnings(path_or_key, yup, &mut GlbImportWarnings::default())
    }

    /// Load a mesh and report discarded GLB texture features.
    pub fn load_asset_mesh_with_warnings(
        &self,
        path_or_key: &str,
        yup: Option<bool>,
        warnings: &mut GlbImportWarnings,
    ) -> Result<PolyMesh, String> {
        let ext = Path::new(path_or_key).extension().and_then(|s| s.to_str());
        let is_glb = ext.map_or(self.assets.contains_key(path_or_key), |e| {
            e.eq_ignore_ascii_case("glb")
        });
        let mut mesh = if is_glb {
            crate::import::read_glb_with_warnings(&self.glb_source(path_or_key)?, yup, warnings)?
        } else if let Some(bytes) = self.assets.get(path_or_key) {
            crate::import::import_mesh_bytes_with_opts(bytes, ext.unwrap_or("glb"), yup)?
        } else {
            crate::import::import_mesh_with_opts(&self.resolve_import_path(path_or_key)?, yup)?
        };
        // glTF positions are always metres (and `.glb` export scales to
        // metres), so convert them back to the scene unit. `.obj`/`.stl`
        // carry no unit and are read as model units, matching their export.
        let k = self.unit.meters_per_unit();
        if is_glb && k != 1.0 {
            let s = 1.0 / k;
            mesh.scale(Vec3::new(s, s, s));
        }
        Ok(mesh)
    }

    fn resolve_import_path(&self, path_or_key: &str) -> Result<std::path::PathBuf, String> {
        let joined;
        let target = match &self.script_dir {
            Some(dir) if Path::new(path_or_key).is_relative() => {
                joined = dir.join(path_or_key);
                joined.as_path()
            }
            _ => Path::new(path_or_key),
        };
        if !self.allow_fs_import {
            if let Some(hint) = target.extension().and_then(|s| s.to_str()).and_then(crate::import::step_import_hint) {
                return Err(format!(
                    "filesystem import disabled in sandboxed mode. {hint}, then attach the GLB as an asset or load it with native schnapps"
                ));
            }
            return Err(format!(
                "filesystem import disabled in sandboxed mode; upload '{path_or_key}' in request assets"
            ));
        }
        let extra_roots = self.fs_import_roots();
        if self.fs_import_root.is_none() && extra_roots.is_empty() {
            return Ok(target.to_owned());
        }
        let canon_file = std::fs::canonicalize(target)
            .map_err(|e| format!("cannot resolve import path '{path_or_key}': {e}"))?;
        if let Some(root) = &self.fs_import_root {
            let canon_root = std::fs::canonicalize(root)
                .map_err(|e| format!("invalid filesystem import root '{}': {e}", root.display()))?;
            if canon_file.starts_with(&canon_root) {
                return Ok(canon_file);
            }
            if extra_roots.is_empty() {
                return Err(format!(
                    "filesystem import path '{path_or_key}' escapes allowed directory '{}'",
                    root.display()
                ));
            }
        }
        for root in extra_roots {
            if let Ok(canon_root) = std::fs::canonicalize(root) {
                if canon_file.starts_with(&canon_root) {
                    return Ok(canon_file);
                }
            }
        }
        let list: Vec<String> = self
            .fs_import_root
            .iter()
            .chain(extra_roots.iter())
            .map(|r| r.display().to_string())
            .collect();
        Err(format!(
            "filesystem import path '{path_or_key}' is outside the allowed --root folder(s): {}",
            list.join(", ")
        ))
    }

    /// Read a GLB as named, static CAD parts. Positions use the current scene's unit.
    pub fn load_glb_parts(
        &self,
        path_or_key: &str,
        yup: Option<bool>,
    ) -> Result<Vec<(String, PolyMesh)>, String> {
        self.load_glb_parts_with_warnings(path_or_key, yup, &mut GlbImportWarnings::default())
    }

    /// Read static parts and report discarded GLB texture features.
    pub fn load_glb_parts_with_warnings(
        &self,
        path_or_key: &str,
        yup: Option<bool>,
        warnings: &mut GlbImportWarnings,
    ) -> Result<Vec<(String, PolyMesh)>, String> {
        Ok(self
            .read_scene_parts(path_or_key, yup, None, warnings)?
            .into_iter()
            .map(|(name, _, mesh)| (name, mesh))
            .collect())
    }

    /// Like [`Scene::load_glb_parts`], plus each part's group path from its ancestor nodes
    /// (see [`crate::import::read_glb_parts_with_groups`]).
    pub fn load_glb_parts_with_groups(
        &self,
        path_or_key: &str,
        yup: Option<bool>,
    ) -> Result<Vec<(String, String, PolyMesh)>, String> {
        self.read_scene_parts(path_or_key, yup, None, &mut GlbImportWarnings::default())
    }

    /// Read a PNG or JPEG for a material texture (an uploaded asset key, or a file under the
    /// import roots). The bytes are embedded unchanged in the GLB, so they are never decoded.
    /// With `embed = false` a file (not an uploaded asset) is referenced by URI instead.
    pub fn load_texture(&self, path: &str, embed: bool) -> Result<crate::mesh::Texture, String> {
        let mut uri = None;
        let bytes: Vec<u8> = match self.assets.get(path) {
            Some(b) => b.to_vec(),
            None => {
                let file = self.resolve_import_path(path)?;
                let bytes = std::fs::read(&file).map_err(|e| format!("cannot read texture '{path}': {e}"))?;
                if !embed {
                    let abs = std::fs::canonicalize(&file).map_err(|e| format!("cannot resolve texture '{path}': {e}"))?;
                    uri = Some(Arc::from(abs.as_path()));
                }
                bytes
            }
        };
        let mime = if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
            "image/png"
        } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
            "image/jpeg"
        } else {
            return Err(format!("texture '{path}' is not a PNG or JPEG (the only images glTF 2.0 core allows)"));
        };
        let name = Path::new(path).file_stem().and_then(|s| s.to_str()).unwrap_or_default().to_string();
        Ok(crate::mesh::Texture { name, mime, data: bytes.into(), sampler: [0; 4], uri })
    }

    fn glb_source(&self, path: &str) -> Result<std::borrow::Cow<'_, [u8]>, String> {
        if let Some(bytes) = self.assets.get(path) {
            return Ok(std::borrow::Cow::Borrowed(bytes));
        }
        crate::import::read_glb_file(&self.resolve_import_path(path)?).map(std::borrow::Cow::Owned)
    }

    fn read_scene_parts(
        &self,
        path_or_key: &str,
        yup: Option<bool>,
        frames: Option<&mut crate::import::GroupFrames>,
        warnings: &mut GlbImportWarnings,
    ) -> Result<Vec<(String, String, PolyMesh)>, String> {
        let bytes = self.glb_source(path_or_key)?;
        let mut parts = crate::import::read_glb_geometry(&bytes, yup, true, frames, warnings)?;
        let scale = 1.0 / self.unit.meters_per_unit();
        if scale != 1.0 {
            for (_, _, mesh) in &mut parts {
                mesh.scale(Vec3::new(scale, scale, scale));
                if let Some(crate::mesh::Pivot::Point(p)) = &mut mesh.pivot {
                    *p = p.map(|c| c * scale);
                }
            }
        }
        Ok(parts)
    }

    /// Place a GLB scene atomically. Optionally retain named rigid parent frames
    /// for scene export, while keeping all editable geometry in world space.
    pub fn import_glb_scene(
        &mut self,
        path: &str,
        yup: Option<bool>,
        keep_frames: bool,
    ) -> Result<Vec<String>, SceneError> {
        self.import_glb_scene_with_warnings(path, yup, keep_frames, &mut GlbImportWarnings::default())
    }

    /// Place a GLB scene and report discarded texture features.
    pub fn import_glb_scene_with_warnings(
        &mut self,
        path: &str,
        yup: Option<bool>,
        keep_frames: bool,
        warnings: &mut GlbImportWarnings,
    ) -> Result<Vec<String>, SceneError> {
        let mut frames = crate::import::GroupFrames::new();
        let parts = self.read_scene_parts(path, yup, keep_frames.then_some(&mut frames), warnings)
            .map_err(SceneError::OpFailed)?;
        for (path, frame) in &mut frames {
            for t in &mut frame.translation {
                *t /= self.unit.meters_per_unit();
            }
            if self.group_frames.get(path).is_some_and(|old| old != frame) {
                return Err(SceneError::OpFailed(format!("conflicting group frame '{path}'")));
            }
        }
        let tx = self.begin_transaction();
        let mut names = Vec::with_capacity(parts.len());
        for (part, group, mesh) in parts {
            let placed = self.set_part(part.clone(), mesh).and_then(|_| {
                if !group.is_empty() || self.part_group(&part).is_some() {
                    self.set_part_group(&part, &group)?;
                }
                Ok(())
            });
            if let Err(err) = placed {
                self.abort_transaction(tx);
                return Err(err);
            }
            // A baked reload owns its incoming paths. Forget only imported
            // frames and their overrides, leaving plain authored groups alone.
            if !keep_frames && !self.group_frames.is_empty() {
                let mut ancestor = Some(group.as_str());
                while let Some(path) = ancestor {
                    if Arc::make_mut(&mut self.group_frames).remove(path).is_some() {
                        self.group_pivots.remove(path);
                    }
                    ancestor = path.rsplit_once('/').map(|(parent, _)| parent);
                }
            }
            names.push(part);
        }
        if !frames.is_empty() {
            Arc::make_mut(&mut self.group_frames).extend(frames);
        }
        Ok(names)
    }

    /// Load a mesh from attached in-memory assets or (if `allow_fs_import`) from disk.
    pub fn load_asset_mesh(&self, path_or_key: &str) -> Result<PolyMesh, String> {
        self.load_asset_mesh_with_opts(path_or_key, None)
    }

    pub fn push_note(&mut self, note: impl Into<String>) {
        self.query_notes.push(note.into());
    }

    pub fn take_notes(&mut self) -> Vec<String> {
        std::mem::take(&mut self.query_notes)
    }

    pub fn push_warning(&mut self, warn: impl Into<String>) {
        self.eval_warnings.push(warn.into());
    }

    pub fn take_warnings(&mut self) -> Vec<String> {
        std::mem::take(&mut self.eval_warnings)
    }

    /// Undo and rollback restore this flag with the corresponding geometry.
    pub fn require_unperturbed_session(&self) -> Result<(), SceneError> {
        if self.strict_manifold && self.boolean_approximate {
            return Err(SceneError::InvariantViolation {
                part: "scene".into(),
                reason: format!(
                    "{BOOLEAN_APPROXIMATE_CODE}: scene history contains a shifted Boolean. Undo it, restore a clean checkpoint or reset the scene."
                ),
            });
        }
        Ok(())
    }

    // A suppressed sliver leaves no shifted geometry. Keep the normal empty-result checks.
    fn check_boolean_nudges(&self, part: &str, events: &[ToolNudge]) -> Result<(), SceneError> {
        if self.strict_manifold && events.iter().any(|e| e.kind.perturbs_result()) {
            if let Some(reason) = tool_nudge_warning(events) {
                return Err(SceneError::InvariantViolation {
                    part: part.into(),
                    reason,
                });
            }
        }
        Ok(())
    }

    /// Called within the language transaction. The caller rolls back on error.
    #[doc(hidden)]
    pub fn accept_boolean_nudges(
        &mut self,
        context: &str,
        part: &str,
        events: &[ToolNudge],
    ) -> Result<(), SceneError> {
        self.check_boolean_nudges(part, events)?;
        self.publish_boolean_nudges(context, events);
        Ok(())
    }

    fn publish_boolean_nudges(&mut self, context: &str, events: &[ToolNudge]) {
        if events.is_empty() {
            return;
        }
        if events.iter().any(|e| e.kind.perturbs_result()) {
            self.boolean_approximate = true;
            if let Some(message) = tool_nudge_warning(events) {
                self.push_warning(format!("{context}: {message}"));
            }
        } else {
            self.push_warning(format!(
                "{context}: Boolean retry discarded a thin sliver and returned an empty result (thin-result suppressions={})",
                events.len()
            ));
        }
    }

    fn set_reported_part(
        &mut self,
        target: &str,
        mesh: PolyMesh,
        certs: Option<(bool, bool)>,
        events: &[ToolNudge],
    ) -> Result<MeshInvariants, SceneError> {
        // Direct Scene calls may have no surrounding transaction.
        self.check_boolean_nudges(target, events)?;
        let inv = self.set_part_certified(target, mesh, certs)?;
        self.publish_boolean_nudges(target, events);
        Ok(inv)
    }

    pub fn clearance(
        &self,
        a: &str,
        b: &str,
    ) -> Result<crate::spatial::ClearanceReport, SceneError> {
        let ma = self.get_part(a)?;
        let mb = self.get_part(b)?;
        Ok(crate::spatial::clearance(ma, mb))
    }

    pub fn section_z(
        &self,
        part: &str,
        z: f64,
    ) -> Result<crate::spatial::SectionReport, SceneError> {
        let m = self.get_part(part)?;
        Ok(crate::spatial::section_z(m, z))
    }

    /// Return lazily compiled, cached geometric features for a named part (or the latest part if `None`).
    pub fn features(&self, part: Option<&str>) -> Result<(&str, &MeshFeatures), SceneError> {
        let target = match part {
            Some(name) if !name.is_empty() => name,
            _ => self.last_part_name().ok_or(SceneError::EmptyScene)?,
        };
        let (key, entry) = self
            .parts
            .get_key_value(target)
            .ok_or_else(|| SceneError::UnknownPart(target.to_string(), self.part_list_str()))?;
        Ok((key.as_str(), entry.features()))
    }

    pub fn render_preview(
        &self,
        path: &Path,
        part_opt: Option<&str>,
        size: usize,
    ) -> Result<(), SceneError> {
        let mesh = self.merged_mesh(part_opt)?;
        crate::render::render_quad_png(&mesh, path, size).map_err(SceneError::OpFailed)
    }

    pub fn render_preview_view(
        &self,
        path: &Path,
        part_opt: Option<&str>,
        size: usize,
        view: &str,
    ) -> Result<(), SceneError> {
        let mesh = self.merged_mesh(part_opt)?;
        crate::render::render_view_png(&mesh, path, size, view).map_err(SceneError::OpFailed)
    }

    /// Render a 2x2 studio quad preview PNG of ALL named parts in the scene combined.
    pub fn render_preview_scene(&self, path: &Path, size: usize) -> Result<(), SceneError> {
        let mesh = self.merged_scene_mesh()?;
        crate::render::render_quad_png(&mesh, path, size).map_err(SceneError::OpFailed)
    }

    /// Render a named view (`quad|front|back|right|left|top|iso`) of ALL named parts in the scene combined.
    pub fn render_preview_scene_view(
        &self,
        path: &Path,
        size: usize,
        view: &str,
    ) -> Result<(), SceneError> {
        let mesh = self.merged_scene_mesh()?;
        crate::render::render_view_png(&mesh, path, size, view).map_err(SceneError::OpFailed)
    }

    /// Render a named view (`quad|front|back|right|left|top|iso`) of a single part (or last modified part) to PNG bytes.
    pub fn render_preview_view_bytes(
        &self,
        part_opt: Option<&str>,
        size: usize,
        view: &str,
    ) -> Result<Vec<u8>, SceneError> {
        let mesh = self.merged_mesh(part_opt)?;
        crate::render::render_view_png_bytes(&mesh, size, view).map_err(SceneError::OpFailed)
    }

    /// Close-up of one part in its scene context: perspective camera framed on `part`'s bounds
    /// from `view` (`"az,el"` degrees or a named view), `zoom` times closer than a full fit.
    pub fn render_focus_bytes(&self, part: &str, size: usize, view: &str, zoom: f64) -> Result<Vec<u8>, SceneError> {
        let bb = self.get_part(part)?.aabb();
        let (az, el) = crate::render::parse_focus_view(view).map_err(SceneError::OpFailed)?;
        let cam = crate::render::focus_camera(&bb, az, el, zoom, size).map_err(SceneError::OpFailed)?;
        let mesh = self.merged_scene_mesh()?;
        crate::render::render_camera_png_bytes(&mesh, &cam).map_err(SceneError::OpFailed)
    }

    /// Render a 2x2 studio quad preview PNG of ALL named parts in the scene directly to in-memory bytes.
    pub fn render_preview_scene_bytes(&self, size: usize) -> Result<Vec<u8>, SceneError> {
        let mesh = self.merged_scene_mesh()?;
        crate::render::render_quad_png_bytes(&mesh, size).map_err(SceneError::OpFailed)
    }

    /// Render a named view (`quad|front|back|right|left|top|iso`) of ALL named parts in the scene to PNG bytes.
    pub fn render_preview_scene_view_bytes(
        &self,
        size: usize,
        view: &str,
    ) -> Result<Vec<u8>, SceneError> {
        let mesh = self.merged_scene_mesh()?;
        crate::render::render_view_png_bytes(&mesh, size, view).map_err(SceneError::OpFailed)
    }

    pub fn export_blueprint_svg(
        &self,
        path: &Path,
        part_opt: Option<&str>,
    ) -> Result<(), SceneError> {
        let mesh = self.merged_mesh(part_opt)?;
        let title = part_opt
            .or_else(|| self.last_part_name())
            .unwrap_or("schnapps_part");
        crate::render::write_blueprint_svg_with_unit(&mesh, title, path, self.unit)
            .map_err(SceneError::OpFailed)
    }

    /// Export a 1200x900 engineering SVG blueprint of ALL named parts in the scene combined.
    pub fn export_blueprint_svg_scene(&self, path: &Path) -> Result<(), SceneError> {
        let mesh = self.merged_scene_mesh()?;
        crate::render::write_blueprint_svg_with_unit(&mesh, "schnapps_scene", path, self.unit)
            .map_err(SceneError::OpFailed)
    }

    /// Render a 1200x900 engineering SVG blueprint of ALL named parts in the scene as a String.
    pub fn export_blueprint_svg_scene_string(&self) -> Result<String, SceneError> {
        let mesh = self.merged_scene_mesh()?;
        crate::render::render_blueprint_svg_string_with_unit(&mesh, "schnapps_scene", self.unit)
            .map_err(SceneError::OpFailed)
    }

    /// Export `mesh` (typically from [`Scene::merged_mesh`]) to in-memory bytes by extension,
    /// using this scene's model unit.
    pub fn export_mesh_bytes(&self, mesh: &PolyMesh, ext: &str) -> Result<Vec<u8>, String> {
        self.require_unperturbed_session().map_err(|e| e.to_string())?;
        let bytes = crate::export_opts::export_mesh_bytes_opts(mesh, ext, &self.glb_options(true))?;
        if ext.trim_start_matches('.').eq_ignore_ascii_case("glb") {
            self.mark_approximate_glb(bytes)
        } else {
            Ok(bytes)
        }
    }

    // The flag belongs to the scene history. Attaching it to a node would
    // wrongly imply that we know which individual parts were affected.
    // A Y-up scene is written as authored (writer `yup` off), which is spec Y-up: say so.
    fn mark_approximate_glb(&self, bytes: Vec<u8>) -> Result<Vec<u8>, String> {
        if !self.boolean_approximate && !self.export_settings.y_up {
            return Ok(bytes);
        }
        crate::export_opts::patch_glb_json(&bytes, |root| {
            if self.boolean_approximate {
                root["asset"]["extras"]["boolean_approximate"] = serde_json::Value::Bool(true);
            }
            if self.export_settings.y_up {
                root["asset"]["extras"]["schnapps_yup"] = serde_json::Value::Bool(true);
            }
        })
    }

    /// Per-node glTF `extras`: the part's validity and size (in model units), its export pivot, and any
    /// attached local OBB `decal_anchors`, so downstream renderers and QA steps can consume them directly.
    fn node_extras(
        &self,
        local_mesh: &PolyMesh,
        inv: &MeshInvariants,
        yup: bool,
    ) -> serde_json::Value {
        let mut schnapps_meta = serde_json::json!({
            "watertight": inv.watertight,
            "non_manifold_edges": inv.non_manifold_edges,
            "components": inv.components,
            "tris": inv.tris,
            "size": inv.size,
            "pivot": local_mesh.pivot.unwrap_or(self.export_settings.pivot).label(),
        });
        if !local_mesh.decal_anchors().is_empty() {
            let mpu = self.unit.meters_per_unit();
            let list: Vec<serde_json::Value> = local_mesh
                .decal_anchors()
                .iter()
                .map(|a| a.to_gltf_json(yup, mpu, None))
                .collect();
            schnapps_meta["decal_anchors"] = serde_json::Value::Array(list);
        }
        serde_json::json!({ "schnapps": schnapps_meta })
    }

    /// glTF writer options for this scene: model unit plus the scene's export settings.
    pub fn glb_options(&self, yup: bool) -> GlbOptions {
        // Y-up scene coordinates are already glTF's: no axis swap.
        GlbOptions::new(yup && !self.export_settings.y_up, self.unit).with_settings(self.export_settings)
    }

    /// Export the selected or last modified part as GLB, preserving its name.
    /// A scene with only instances is exported as a merged mesh.
    pub fn export_part_glb_bytes(&self, part: Option<&str>) -> Result<Vec<u8>, SceneError> {
        self.require_unperturbed_session()?;
        if let Some(name) = part.or_else(|| self.last_part_name()) {
            let mesh = self.get_part(name)?;
            return write_glb_bytes_opts_named(mesh, &self.glb_options(true), name)
                .and_then(|bytes| self.mark_approximate_glb(bytes))
                .map_err(SceneError::OpFailed);
        }
        let mesh = self.merged_scene_mesh()?;
        self.export_mesh_bytes(&mesh, "glb")
            .map_err(SceneError::OpFailed)
    }

    /// Export ALL named scene parts and lightweight instances as a hierarchical glTF 2.0 `.glb`
    /// with automatic O(V) structural/geometric deduplication.
    pub fn export_scene_glb_bytes(&self, yup: bool) -> Result<Vec<u8>, SceneError> {
        let opts = GlbSceneOptions {
            yup,
            ..Default::default()
        };
        self.export_scene_glb_bytes_with_options(opts)
    }

    /// Export ALL named scene parts and lightweight instances with explicit `GlbSceneOptions`
    /// (including opt-in `EXT_mesh_gpu_instancing` via the quantized `int4` packaging policy).
    pub fn export_scene_glb_bytes_with_options(
        &self,
        opts: GlbSceneOptions,
    ) -> Result<Vec<u8>, SceneError> {
        self.require_unperturbed_session()?;
        let mut opts = opts;
        opts.yup &= !self.export_settings.y_up;
        // Each part is written relative to its pivot (its own, else the scene default) and its node
        // is moved there, so world placement is unchanged. Instances keep their prototype's origin.
        let prepared: Vec<(Arc<PolyMesh>, crate::math::Vec3)> = self
            .parts
            .values()
            .map(|entry| crate::export_opts::prepare_part(&entry.mesh, &self.export_settings))
            .collect();
        let groups: Vec<Option<String>> = self.parts.keys().map(|name| self.node_group(name)).collect();
        let mut nodes: Vec<SceneExportNode<'_>> = Vec::with_capacity(
            self.parts.len() + self.instances.values().map(Vec::len).sum::<usize>(),
        );
        for ((name, group), (mesh, pivot)) in self.parts.keys().zip(&groups).zip(&prepared) {
            nodes.push(SceneExportNode {
                name: name.as_str(),
                group: group.as_deref(),
                mesh,
                trs: Trs::from_translation(*pivot),
            });
        }
        for inst_list in self.instances.values() {
            for inst in inst_list {
                nodes.push(SceneExportNode {
                    name: inst.name.as_str(),
                    group: inst.group.as_deref(),
                    mesh: &inst.mesh,
                    trs: inst.trs,
                });
            }
        }
        // Deduplication re-derives each node's transform from a shared prototype, which would move
        // the node origin off the pivot that was asked for, so a scene that uses pivots keeps one
        // mesh per part. Explicit `inst(...)` instances still share their prototype.
        if self.export_settings.pivot != crate::mesh::Pivot::Origin
            || self
                .parts
                .values()
                .any(|e| e.mesh.pivot.is_some() || !e.mesh.decal_anchors().is_empty())
            // Baked uv2 charts are unique per part: a shared prototype would reuse one part's texels.
            || self.parts.values().any(|e| e.mesh.faces.first().is_some_and(|f| !f.uv2.is_empty()))
        {
            opts.deduplicate = false;
        }
        // A part with children (its own path used as a group) becomes their glTF parent: its pivot
        // is their frame, so children are written relative to the parent's origin.
        let part_paths: Vec<(String, crate::math::Vec3)> = self
            .parts
            .keys()
            .zip(&prepared)
            .map(|(name, (_, pivot))| (self.part_node_path(name), *pivot))
            .filter(|(path, _)| self.has_children_under(path) || groups.iter().flatten().any(|g| g == path))
            .collect();
        let mut frames = self.group_transforms();
        for (path, pivot) in &part_paths {
            frames.insert(path.as_str(), Trs::from_translation(*pivot));
        }
        // Clips also need every node on its own pivot.
        if !part_paths.is_empty() || !self.animations.is_empty() {
            opts.deduplicate = false;
        }
        for clip in &self.animations {
            self.check_animation(clip)?;
        }
        let glb = crate::export::write_grouped_scene_glb(&nodes, self.parts.len(), self.unit, opts, &frames, &self.clips_for_file())
            .map_err(SceneError::OpFailed)?;
        let extras: Vec<(&str, serde_json::Value)> = self
            .parts
            .iter()
            .zip(&prepared)
            .map(|((name, entry), (prep_mesh, _))| {
                (
                    name.as_str(),
                    self.node_extras(prep_mesh, &entry.inv, opts.yup),
                )
            })
            .collect();
        let mpu = self.unit.meters_per_unit();
        let asset_decals: Vec<serde_json::Value> = self
            .parts
            .iter()
            .flat_map(|(name, entry)| {
                entry
                    .mesh
                    .decal_anchors()
                    .iter()
                    .map(move |a| a.to_gltf_json(opts.yup, mpu, Some(name.as_str())))
            })
            .collect();
        crate::export_opts::add_glb_provenance_with_decals(&glb, self.unit, &extras, &asset_decals)
            .and_then(|bytes| self.mark_approximate_glb(bytes))
            .map_err(SceneError::OpFailed)
    }

    /// Iterate named parts followed by lightweight instances, including each world placement.
    pub fn placed_nodes(&self) -> impl Iterator<Item = SceneExportNode<'_>> {
        let parts = self.parts.iter().map(|(name, entry)| SceneExportNode {
            name,
            group: self.part_group(name),
            mesh: &entry.mesh,
            trs: Trs::IDENTITY,
        });
        let instances = self
            .instances
            .values()
            .flatten()
            .map(|inst| SceneExportNode {
                name: &inst.name,
                group: inst.group.as_deref(),
                mesh: &inst.mesh,
                trs: inst.trs,
            });
        parts.chain(instances)
    }

    /// Build a new scene of named meshes by mapping every placed vertex in world space.
    /// Instances become independent parts. Groups and the selected named part are preserved.
    pub fn map_world_vertices(&self, map: impl Fn(Vec3) -> Vec3) -> Self {
        let mut out = Self::new();
        // Coordinate changes preserve face counts. Open meshes must remain available for diagnostics.
        out.strict_manifold = false;
        out.max_faces_per_part = 0;
        out.allow_fs_import = self.allow_fs_import;
        out.fs_import_root = self.fs_import_root.clone();
        out.script_dir = self.script_dir.clone();
        out.fs_import_roots = self.fs_import_roots.clone();
        out.max_statements = self.max_statements;
        out.assets = self.assets.clone();
        out.query_notes = self.query_notes.clone();
        out.eval_warnings = self.eval_warnings.clone();
        out.boolean_approximate = self.boolean_approximate;
        out.unit = self.unit;
        // As for part pivots, keep explicit world points and resolve bounds on the mapped geometry.
        out.group_pivots = self.group_pivots.clone();
        out.group_frames = Arc::clone(&self.group_frames);

        for node in self.placed_nodes() {
            let mut mesh = node.world_mesh().into_owned();
            for point in &mut mesh.verts {
                *point = map(*point);
            }
            // An instance's generated name can coincide with an existing named part.
            let mut name = node.name.to_owned();
            let mut suffix = 2;
            while out.parts.contains_key(&name) {
                name = format!("{}_{suffix}", node.name);
                suffix += 1;
            }
            if let Some(group) = node.group {
                out.part_groups.insert(name.clone(), group.to_owned());
            }
            out.set_part(name, mesh)
                .expect("face budget and strict manifold checks are disabled");
        }
        // Keep converted instances as fallbacks behind the original named parts.
        out.part_order.retain(|name| !self.parts.contains_key(name));
        out.part_order.extend_from_slice(&self.part_order);
        out.strict_manifold = self.strict_manifold;
        out.max_faces_per_part = self.max_faces_per_part;
        out
    }

    /// Collect every named scene part and transformed lightweight instance for multi-object export.
    fn collect_scene_meshes(
        &self,
    ) -> Result<Vec<(String, std::borrow::Cow<'_, PolyMesh>)>, SceneError> {
        if self.parts.is_empty() && self.instances.is_empty() {
            return Err(SceneError::EmptyScene);
        }
        Ok(self
            .placed_nodes()
            .map(|node| (node.name.to_owned(), node.world_mesh()))
            .collect())
    }

    /// Export ALL named scene parts and lightweight instances to in-memory bytes by extension
    /// (`glb`, `obj`, `stl`, `3mf`, `step`, `stp`, `png`, `svg`).
    pub fn export_scene_bytes(&self, ext: &str) -> Result<Vec<u8>, SceneError> {
        self.require_unperturbed_session()?;
        match ext.trim_start_matches('.').to_lowercase().as_str() {
            "glb" => self.export_scene_glb_bytes(true),
            "obj" => {
                let meshes = self.collect_scene_meshes()?;
                let refs: Vec<(&str, &PolyMesh)> = meshes
                    .iter()
                    .map(|(n, m)| (n.as_str(), m.as_ref()))
                    .collect();
                crate::export::write_scene_obj_bytes(&refs).map_err(SceneError::OpFailed)
            }
            "3mf" => {
                let meshes = self.collect_scene_meshes()?;
                let refs: Vec<(&str, &PolyMesh)> = meshes
                    .iter()
                    .map(|(n, m)| (n.as_str(), m.as_ref()))
                    .collect();
                crate::export::write_scene_3mf_bytes_with_unit(&refs, self.unit)
                    .map_err(SceneError::OpFailed)
            }
            "stl" => {
                let merged = self.merged_scene_mesh()?;
                crate::export::write_stl_binary_bytes(&merged).map_err(SceneError::OpFailed)
            }
            "step" | "stp" => {
                let meshes = self.collect_scene_meshes()?;
                let refs: Vec<(&str, &PolyMesh)> = meshes
                    .iter()
                    .map(|(n, m)| (n.as_str(), m.as_ref()))
                    .collect();
                crate::export::write_scene_step_bytes_with_unit(&refs, self.unit)
                    .map_err(SceneError::OpFailed)
            }
            "png" => self.render_preview_scene_bytes(512),
            "svg" => self
                .export_blueprint_svg_scene_string()
                .map(String::into_bytes),
            other => Err(SceneError::OpFailed(
                crate::export::unsupported_export_extension(
                    "scene export",
                    other,
                    &["glb", "obj", "stl", "3mf", "step", "stp", "png", "svg"],
                ),
            )),
        }
    }

    /// Export all named scene parts as a multi-part scene file
    /// (`.glb`, `.blend`, `.obj`, `.3mf`, `.stl`, `.step`, `.stp`, `.png`, `.svg`).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn export_scene_path(&self, path: &Path) -> Result<usize, SceneError> {
        self.require_unperturbed_session()?;
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_lowercase())
            .unwrap_or_default();
        match ext.as_str() {
            "blend" => {
                let bytes = self.export_scene_glb_bytes(true)?;
                crate::export::write_blend_from_glb_bytes(&bytes, path)
                    .map_err(SceneError::OpFailed)?;
                let len = std::fs::metadata(path).map(|m| m.len() as usize).unwrap_or(0);
                Ok(len)
            }
            "glb" | "obj" | "3mf" | "stl" | "step" | "stp" | "png" | "svg" => {
                let bytes = crate::export::with_glb_dir(path, || self.export_scene_bytes(&ext))?;
                std::fs::write(path, &bytes).map_err(|e| SceneError::OpFailed(e.to_string()))?;
                if ext == "glb" {
                    self.write_baked_sidecars(path)?;
                }
                Ok(bytes.len())
            }
            _ => Err(SceneError::OpFailed(
                crate::export::unsupported_export_extension(
                    "scene export",
                    &ext,
                    crate::export::SCENE_FILE_FORMATS,
                ),
            )),
        }
    }

    /// After `bake_ao_tex`/`bake_normal`: write `<stem>_ao.png`, `<stem>_wear.png` (uv2 layout) and
    /// `<stem>_normal.png` (uv layout) next to a GLB.
    #[cfg(not(target_arch = "wasm32"))]
    fn write_baked_sidecars(&self, glb: &Path) -> Result<(), SceneError> {
        let mats = self.parts.values().flat_map(|e| e.mesh.materials.iter());
        let mut ao = None;
        let mut wear = None;
        let mut normal = None;
        for m in mats {
            ao = ao.or(m.occlusion_tex.as_ref());
            wear = wear.or(m.wear_tex.as_ref());
            normal = normal.or(m.normal_tex.as_ref());
        }
        let stem = glb.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
        for (tex, suffix) in [(ao, "ao"), (wear, "wear"), (normal, "normal")] {
            if let Some(t) = tex {
                let out = glb.with_file_name(format!("{stem}_{suffix}.png"));
                std::fs::write(&out, &t.data)
                    .map_err(|e| SceneError::OpFailed(format!("write {}: {e}", out.display())))?;
            }
        }
        Ok(())
    }

    pub fn part_names(&self) -> Vec<String> {
        self.parts.keys().cloned().collect()
    }

    fn part_list_str(&self) -> String {
        if self.parts.is_empty() {
            "none".into()
        } else {
            self.part_names().join(", ")
        }
    }

    pub fn get_part(&self, name: &str) -> Result<&Arc<PolyMesh>, SceneError> {
        self.parts
            .get(name)
            .map(|entry| &entry.mesh)
            .ok_or_else(|| SceneError::UnknownPart(name.to_string(), self.part_list_str()))
    }

    /// Return cached `MeshInvariants` for a named part without recomputing.
    pub fn get_invariants(&self, name: &str) -> Result<&MeshInvariants, SceneError> {
        self.parts
            .get(name)
            .map(|entry| &entry.inv)
            .ok_or_else(|| SceneError::UnknownPart(name.to_string(), self.part_list_str()))
    }

    /// Snapshot cached `MeshInvariants` for all named parts without recomputing.
    pub fn invariants_map(&self) -> BTreeMap<String, MeshInvariants> {
        self.parts
            .iter()
            .map(|(name, entry)| (name.clone(), entry.inv.clone()))
            .collect()
    }

    fn capture_snapshot(&self) -> SceneSnapshot {
        SceneSnapshot {
            boolean_approximate: self.boolean_approximate,
            parts: self.parts.clone(),
            part_groups: self.part_groups.clone(),
            group_pivots: self.group_pivots.clone(),
            group_frames: Arc::clone(&self.group_frames),
            instances: self.instances.clone(),
            occluders: self.occluders.clone(),
            refimages: self.refimages.clone(),
            animations: self.animations.clone(),
            collider_parts: self.collider_parts.clone(),
            scalars: self.scalars.clone(),
            consumed_operands: self.consumed_operands.clone(),
            part_order: self.part_order.clone(),
            op_counter: self.op_counter,
            unit: self.unit,
            export_settings: self.export_settings,
            saved_seq: 0,
        }
    }

    fn restore_snapshot(&mut self, snap: SceneSnapshot) {
        self.boolean_approximate = snap.boolean_approximate;
        self.parts = snap.parts;
        self.part_groups = snap.part_groups;
        self.group_pivots = snap.group_pivots;
        self.group_frames = snap.group_frames;
        self.instances = snap.instances;
        self.occluders = snap.occluders;
        self.refimages = snap.refimages;
        self.animations = snap.animations;
        self.collider_parts = snap.collider_parts;
        self.scalars = snap.scalars;
        self.consumed_operands = snap.consumed_operands;
        self.part_order = snap.part_order;
        self.op_counter = snap.op_counter;
        self.unit = snap.unit;
        self.export_settings = snap.export_settings;
    }

    /// Execute `f` inside an isolated transaction: commits on `Ok`, rolls back completely on `Err`.
    pub fn with_transaction<T, E>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<T, E>,
    ) -> Result<T, E> {
        let tx = self.begin_transaction();
        match f(self) {
            Ok(val) => {
                self.commit_transaction(tx);
                Ok(val)
            }
            Err(err) => {
                self.abort_transaction(tx);
                Err(err)
            }
        }
    }

    pub fn begin_transaction(&self) -> SceneTransaction {
        SceneTransaction {
            pre_snapshot: self.capture_snapshot(),
            pre_revision: self.revision,
            pre_warnings: self.eval_warnings.clone(),
            pre_notes: self.query_notes.clone(),
            history: self.history.clone(),
        }
    }

    pub fn commit_transaction(&mut self, tx: SceneTransaction) {
        // Each undo pops a snapshot and advances the revision. Compare with
        // the last state restored by undo, or the starting state for a plain eval.
        let remaining = self.history.undo_stack.len();
        let popped = tx.history.undo_stack.len().saturating_sub(remaining);
        let baseline = tx.history.undo_stack.get(remaining).unwrap_or(&tx.pre_snapshot);
        let settings_changed = self.unit != baseline.unit || self.export_settings != baseline.export_settings;
        let edits = self.revision - tx.pre_revision > popped as u64
            || settings_changed
            || self.scalars != baseline.scalars;

        if self.revision > tx.pre_revision || settings_changed {
            self.revision = tx.pre_revision + 1;
        }
        // Queries and standalone undo calls leave no new frame. An edit
        // following an undo must still be reversible as a single eval.
        if edits {
            // A scripted rollback may already have pushed one or more frames.
            // Commit the whole eval as one edit, even when history was at capacity.
            self.history.undo_stack = tx.history.undo_stack;
            self.history.undo_stack.push(tx.pre_snapshot);
            if self.history.undo_stack.len() > 64 {
                self.history.undo_stack.remove(0);
            }
        }
    }

    pub fn abort_transaction(&mut self, tx: SceneTransaction) {
        self.restore_snapshot(tx.pre_snapshot);
        self.revision = tx.pre_revision;
        self.history = tx.history;
        self.query_notes = tx.pre_notes;
        self.eval_warnings = tx.pre_warnings;
    }

    pub fn push_undo(&mut self) {
        let snap = self.capture_snapshot();
        self.history.undo_stack.push(snap);
        if self.history.undo_stack.len() > 64 {
            self.history.undo_stack.remove(0);
        }
    }

    pub fn checkpoint(&mut self, name: &str) {
        if !self.history.snapshots.contains_key(name) && self.history.snapshots.len() >= 64 {
            if let Some(oldest) = self
                .history
                .snapshots
                .iter()
                .min_by_key(|(k, s)| (s.saved_seq, k.as_str()))
                .map(|(k, _)| k.clone())
            {
                self.history.snapshots.remove(&oldest);
            }
        }
        let next_seq = self
            .history
            .snapshots
            .values()
            .map(|s| s.saved_seq)
            .max()
            .unwrap_or(0)
            + 1;
        let mut snap = self.capture_snapshot();
        snap.saved_seq = next_seq;
        self.history.snapshots.insert(name.to_string(), snap);
    }

    /// Tag of the most recently saved checkpoint, if any.
    pub fn latest_checkpoint_tag(&self) -> Option<&str> {
        self.history
            .snapshots
            .iter()
            .max_by_key(|(k, s)| (s.saved_seq, k.as_str()))
            .map(|(k, _)| k.as_str())
    }

    /// Roll back to the most recently saved checkpoint and return its tag name.
    pub fn rollback_latest(&mut self) -> Result<String, SceneError> {
        let tag = self
            .latest_checkpoint_tag()
            .map(str::to_owned)
            .ok_or(SceneError::NoCheckpoints)?;
        self.rollback(&tag)?;
        Ok(tag)
    }

    pub fn rollback(&mut self, name: &str) -> Result<(), SceneError> {
        let snap = self.history.snapshots.get(name).cloned().ok_or_else(|| {
            let avail = if self.history.snapshots.is_empty() {
                String::new()
            } else {
                let names: Vec<&str> = self.history.snapshots.keys().map(String::as_str).collect();
                format!(" (existing checkpoints: {})", names.join(", "))
            };
            SceneError::UnknownCheckpoint(name.to_string(), avail)
        })?;
        self.push_undo();
        self.restore_snapshot(snap);
        self.revision += 1;
        self.query_notes.clear();
        self.eval_warnings.clear();
        Ok(())
    }

    pub fn undo(&mut self) -> Result<(), SceneError> {
        let snap = self
            .history
            .undo_stack
            .pop()
            .ok_or(SceneError::NothingToUndo)?;
        self.restore_snapshot(snap);
        self.revision += 1;
        self.query_notes.clear();
        self.eval_warnings.clear();
        Ok(())
    }

    pub fn next_op(&mut self) -> u32 {
        self.op_counter += 1;
        self.op_counter
    }

    fn validate_strict_solid(
        name: &str,
        kind_label: &str,
        mesh: &PolyMesh,
        inv: &MeshInvariants,
        si_certified: bool,
    ) -> Result<(Option<OverlapCheck>, Option<OverlapCheck>), SceneError> {
        if mesh.faces.is_empty() {
            let reason = if kind_label == "result" {
                "empty result: no geometry is left (for cut/intersect the tool contains the part, the operands do not overlap, or what remains is thinner than the boolean tolerance)".to_string()
            } else {
                format!("empty {kind_label}")
            };
            return Err(SceneError::InvariantViolation {
                part: name.to_string(),
                reason,
            });
        }
        if !inv.watertight
            || !inv.consistent_winding
            || inv.non_manifold_edges > 0
            || inv.non_manifold_verts > 0
            || inv.nan_verts > 0
        {
            let diag = crate::boolean::diagnose_bad_edges(mesh)
                .map(|d| format!("; {d}"))
                .unwrap_or_default();
            return Err(SceneError::InvariantViolation {
                part: name.to_string(),
                reason: format!(
                    "non-manifold {kind_label} (WT={}, CW={}, NM={}, NMV={}, B={}, NaN={}){diag}",
                    inv.watertight,
                    inv.consistent_winding,
                    inv.non_manifold_edges,
                    inv.non_manifold_verts,
                    inv.boundary_edges,
                    inv.nan_verts
                ),
            });
        }
        if inv.has_negligible_volume() {
            return Err(SceneError::InvariantViolation {
                part: name.to_string(),
                reason: format!(
                    "zero or negligible volume {kind_label} (vol={:.3e}, vol/area^1.5={:.1e}, minimum {:.0e})",
                    inv.signed_volume,
                    inv.compactness(),
                    crate::invariants::MIN_COMPACTNESS
                ),
            });
        }
        if mesh.glued {
            // join() keeps touching/overlapping shells on purpose; the manifold checks above still apply.
            return Ok((Some(OverlapCheck::Clear), None));
        }
        let overlap = if inv.components > 1 {
            crate::boolean::check_overlapping_components(mesh)
        } else {
            OverlapCheck::Clear
        };
        if overlap == OverlapCheck::Overlap {
            return Err(SceneError::InvariantViolation {
                part: name.to_string(),
                reason: format!(
                    "overlapping/self-intersecting multi-shell {kind_label} ({} components overlap). {OVERLAP_HINT}",
                    inv.components
                ),
            });
        }
        if overlap == OverlapCheck::Unverified {
            return Err(SceneError::InvariantViolation {
                part: name.to_string(),
                reason: format!(
                    "shell overlap check exceeded its work budget ({} shells too densely interleaved to verify; union or split the part, or run without --strict)",
                    inv.components
                ),
            });
        }
        if si_certified {
            return Ok((Some(overlap), Some(OverlapCheck::Clear)));
        }
        match crate::boolean::check_self_intersections_with_witness(
            mesh,
            crate::boolean::SELF_INTERSECTION_BUDGET,
        ) {
            (OverlapCheck::Clear, _) => Ok((Some(overlap), Some(OverlapCheck::Clear))),
            (OverlapCheck::Overlap, witness) => {
                let loc = witness
                    .filter(|p| p.is_finite())
                    .map(|p| {
                        format!(
                            " near ({:.3}, {:.3}, {:.3}); reduce bevel/shell/solidify thickness or widen overlap/clearance",
                            p.x, p.y, p.z
                        )
                    })
                    .unwrap_or_default();
                Err(SceneError::InvariantViolation {
                    part: name.to_string(),
                    reason: format!(
                        "self-intersecting surface on {kind_label} (faces of one shell pass through each other){loc}"
                    ),
                })
            }
            (OverlapCheck::Unverified, _) => Err(SceneError::InvariantViolation {
                part: name.to_string(),
                reason: "self-intersection check exceeded its work budget (mesh too dense to verify; simplify or run without --strict)".into(),
            }),
        }
    }

    /// O(1) lookup of `(self_intersection_certified, manifold_certified)` when `arc` is the exact
    /// immutable `Arc<PolyMesh>` currently stored under `name`. Avoids re-hashing unchanged parts.
    #[doc(hidden)]
    pub fn part_certificates_for_arc(&self, name: &str, arc: &Arc<PolyMesh>) -> Option<(bool, bool)> {
        let cp = self.parts.get(name)?;
        Arc::ptr_eq(&cp.mesh, arc).then_some(cp.certs)
    }

    /// The instance set that already exports a node called `name`: a one-member set is
    /// named `set`, a larger one `set_0`, `set_1`, ...
    fn instance_set_with_node<'a>(&'a self, name: &'a str) -> Option<&'a str> {
        if self.instances.get(name).is_some_and(|members| members.len() == 1) {
            return Some(name);
        }
        let (set, index) = name.rsplit_once('_')?;
        let index: usize = index.parse().ok()?;
        let (set, members) = self.instances.get_key_value(set)?;
        // Parsing the suffix narrows the search, but peg_00 is distinct from peg_0.
        (members.get(index)?.name == name).then_some(set.as_str())
    }

    pub fn set_part(&mut self, name: impl Into<String>, mesh: PolyMesh) -> Result<MeshInvariants, SceneError> {
        self.set_part_certified(name, mesh, None)
    }

    /// Insert or replace `name` when the caller just produced `mesh` with known `(si_ok, manifold_ok)`
    /// certificates and has not mutated `mesh` since, avoiding an entry `geometry_fingerprint()` pass.
    #[doc(hidden)]
    pub fn set_part_certified(
        &mut self,
        name: impl Into<String>,
        mut mesh: PolyMesh,
        known_certs: Option<(bool, bool)>,
    ) -> Result<MeshInvariants, SceneError> {
        self.require_unperturbed_session()?;
        let name = name.into();
        if let Some(set) = self.instance_set_with_node(&name) {
            return Err(SceneError::OpFailed(format!(
                "part '{name}' has the name of a node of instance set '{set}'. \
                 Pick another part name or another inst(..., name=)"
            )));
        }
        if self.max_faces_per_part > 0 && mesh.faces.len() > self.max_faces_per_part {
            return Err(SceneError::OpFailed(format!(
                "part '{name}' has {} faces, exceeding safety budget ({})",
                mesh.faces.len(),
                self.max_faces_per_part
            )));
        }
        let mut certs_stamped = known_certs.is_none();
        // One fingerprint pass (or zero when `known_certs` is supplied) answers both certificates.
        let (mut si_ok, mut manifold_ok) = known_certs.unwrap_or_else(|| mesh.certificates());
        let mut inv = MeshInvariants::compute_known(&mesh, manifold_ok);
        if inv.boundary_edges == 0 && inv.signed_volume < 0.0 {
            mesh.flip_winding();
            certs_stamped = false;
            (si_ok, manifold_ok) = if known_certs.is_some() {
                (si_ok, manifold_ok)
            } else {
                mesh.certificates()
            };
            inv = MeshInvariants::compute_known(&mesh, manifold_ok);
        }
        let (final_certs, (cached_overlap, cached_self_ix)) = if self.strict_manifold {
            let checks = Self::validate_strict_solid(&name, "result", &mesh, &inv, si_ok)?;
            // Later booleans on this part then only re-check the faces they create, and later
            // invariant passes skip the edge and vertex-fan checks just made.
            let newly_mf = !manifold_ok
                && inv.watertight
                && inv.boundary_edges == 0
                && inv.non_manifold_edges == 0
                && mesh.faces_have_distinct_verts(0);
            let final_si = si_ok || checks.1 == Some(OverlapCheck::Clear);
            let final_mf = manifold_ok || newly_mf;
            let stamp_si = final_si && (!certs_stamped || !si_ok);
            let stamp_mf = final_mf && (!certs_stamped || newly_mf);
            mesh.add_certificates(stamp_si, stamp_mf);
            ((final_si, final_mf), checks)
        } else {
            if !certs_stamped {
                mesh.add_certificates(si_ok, manifold_ok);
            }
            let ov = if inv.components <= 1 {
                Some(OverlapCheck::Clear)
            } else {
                None
            };
            ((si_ok, manifold_ok), (ov, None))
        };
        if self.parts.contains_key(&name) {
            self.part_order.retain(|part| part != &name);
        }
        self.part_order.push(name.clone());
        self.scalars.remove(&name);
        self.consumed_operands.remove(&name);
        let entry = Arc::new(CachedPart::new(
            Arc::new(mesh),
            inv.clone(),
            final_certs,
            cached_overlap,
            cached_self_ix,
        ));
        self.parts.insert(name, entry);
        self.revision += 1;
        Ok(inv)
    }

    /// Record that `name` was consumed as a boolean or in-place refinement operand of another part.
    /// Consumed helper parts are skipped by default in `Scene::lint` unless `include_consumed_helpers` is set.
    pub fn mark_consumed_operand(&mut self, name: &str) {
        if self.parts.contains_key(name) {
            self.consumed_operands.insert(name.to_string());
        }
    }

    /// Promote a previously consumed helper back to an active scene part.
    pub fn unmark_consumed_operand(&mut self, name: &str) {
        self.consumed_operands.remove(name);
    }

    /// True if `name` has been consumed as a boolean/refinement operand of a downstream part.
    pub fn is_consumed_operand(&self, name: &str) -> bool {
        self.consumed_operands.contains(name)
    }

    /// Sorted names of parts currently in the scene that were consumed as intermediate helpers.
    pub fn consumed_helper_names(&self) -> Vec<&str> {
        self.consumed_operands
            .iter()
            .filter(|n| self.parts.contains_key(n.as_str()))
            .map(String::as_str)
            .collect()
    }

    pub fn last_part_name(&self) -> Option<&str> {
        self.part_order.last().map(String::as_str)
    }

    pub fn remove_part(&mut self, name: &str) -> Result<(), SceneError> {
        let removed_part = self.parts.remove(name).is_some();
        let removed_inst = self.instances.remove(name).is_some();
        let removed_occ = self.occluders.remove(name).is_some();
        self.part_groups.remove(name);
        self.collider_parts.retain(|collider, part| collider != name && part != name);
        self.consumed_operands.remove(name);
        let mut removed = removed_part || removed_inst || removed_occ;
        if !removed {
            let clips = self.animations.len();
            self.animations.retain(|a| base_name(&a.name) != base_name(name));
            removed = self.animations.len() < clips;
        }
        if removed {
            if removed_part {
                self.part_order.retain(|part| part != name);
            }
            self.revision += 1;
            Ok(())
        } else {
            Err(SceneError::UnknownPart(
                name.to_string(),
                self.part_list_str(),
            ))
        }
    }

    /// Attach or replace a named OBB [`crate::mesh::DecalAnchor`] on `part` (or the last modified part
    /// when `part` is `None`) with O(1) invariant preservation and undo support.
    pub fn add_part_decal_anchor(
        &mut self,
        part: Option<&str>,
        anchor: crate::mesh::DecalAnchor,
    ) -> Result<(), SceneError> {
        let target = match part {
            Some(p) => p.to_string(),
            None => self
                .last_part_name()
                .ok_or(SceneError::EmptyScene)?
                .to_string(),
        };
        let entry = Arc::clone(
            self.parts
                .get(&target)
                .ok_or_else(|| SceneError::UnknownPart(target.clone(), self.part_list_str()))?,
        );
        let mut updated = (*entry.mesh).clone();
        updated.add_decal_anchor(anchor);
        let next = CachedPart::new(
            Arc::new(updated),
            entry.inv.clone(),
            entry.certs,
            entry.overlap.get().copied(),
            entry.self_ix.get().copied(),
        );
        self.parts.insert(target, Arc::new(next));
        self.revision += 1;
        Ok(())
    }

    /// Store `mesh` as a bake-only occluder named `name`, replacing a part of that name (the part
    /// leaves the scene: it is no longer exported, rendered or refined).
    pub fn set_occluder(&mut self, name: String, mesh: PolyMesh) {
        if self.parts.contains_key(&name) {
            let _ = self.remove_part(&name);
        }
        self.occluders.insert(name, Arc::new(mesh));
        self.revision += 1;
    }

    /// Add or replace the reference image plane for its view (viewport only).
    pub fn set_refimage(&mut self, r: crate::render::look::RefImage) {
        self.refimages.insert(r.view.clone(), r);
        self.revision += 1;
    }

    /// Reference image planes, by view name.
    pub fn refimages(&self) -> Vec<&crate::render::look::RefImage> {
        self.refimages.values().collect()
    }

    /// Add a clip, or replace the one with its name.
    pub fn set_animation(&mut self, clip: Animation) -> Result<(), SceneError> {
        self.check_animation(&clip)?;
        if let Some(twin) = self.animation(&clip.name).ok().filter(|a| a.name != clip.name) {
            return Err(SceneError::OpFailed(format!("clips '{}' and '{}' are one name in Godot, which drops the ending -loop; rename one", twin.name, clip.name)));
        }
        match self.animations.iter_mut().find(|a| a.name == clip.name) {
            Some(old) => *old = clip,
            None => self.animations.push(clip),
        }
        self.revision += 1;
        Ok(())
    }

    pub fn animations(&self) -> &[Animation] {
        &self.animations
    }

    pub fn animation(&self, name: &str) -> Result<&Animation, SceneError> {
        self.animations.iter().find(|a| base_name(&a.name) == base_name(name)).ok_or_else(|| {
            let known: Vec<&str> = self.animations.iter().map(|a| a.name.as_str()).collect();
            SceneError::OpFailed(format!("unknown animation '{name}' (animations: {})", if known.is_empty() { "none".into() } else { known.join(", ") }))
        })
    }

    /// The scene as clip `name` shows it `t` seconds in, for viewing and checking: moved parts are
    /// moved meshes here, so export the original scene instead.
    pub fn posed(&self, name: &str, t: f64) -> Result<Self, SceneError> {
        let mut out = self.clone();
        self.pose_into(&mut out, self.animation(name)?, t);
        Ok(out)
    }

    /// [`Scene::posed`] into a copy of this scene, replacing only what the clip moves.
    pub(crate) fn pose_into(&self, out: &mut Self, clip: &Animation, t: f64) {
        let own = self.motions(clip, t);
        for (name, entry) in &self.parts {
            if let Some(trs) = carried(&own, &self.node_path(name)) {
                let mut mesh = trs.rigid().transform_mesh(&entry.mesh);
                if trs.scale[0] == 0.0 {
                    // Hidden: a point inside itself draws nothing and leaves the framing alone.
                    let centre = mesh.aabb().center();
                    mesh.verts.fill(centre);
                }
                let bb = mesh.aabb();
                let inv = MeshInvariants {
                    bbox_min: bb.min.to_array(),
                    bbox_max: bb.max.to_array(),
                    size: bb.size().to_array(),
                    ..entry.inv.clone()
                };
                out.parts.insert(name.clone(), Arc::new(CachedPart::new(Arc::new(mesh), inv, entry.certs, None, None)));
            }
        }
        for (name, list) in &self.instances {
            for (to, from) in out.instances.get_mut(name).into_iter().flatten().zip(list) {
                if let Some(trs) = from.group.as_deref().and_then(|g| carried(&own, g)) {
                    to.trs = trs.rigid().compose(&from.trs).unwrap_or(from.trs);
                    to.trs.scale = [0, 1, 2].map(|i| to.trs.scale[i] * trs.scale[i]);
                }
            }
        }
    }

    /// Finds the pivot of a part or group that a clip names.
    fn pivots(&self, clip: &Animation) -> impl Fn(&str) -> Vec3 + '_ {
        let group = |n: &String| !self.parts.contains_key(n);
        let groups = clip.tracks.iter().any(|k| group(&k.part) || matches!(&k.motion, Motion::Aim(at) if group(at)));
        let frames = if groups { self.group_transforms() } else { BTreeMap::new() };
        move |name| match self.parts.get(name) {
            Some(entry) => crate::export_opts::effective_pivot(&entry.mesh, &self.export_settings),
            None => frames.get(name).map_or(Vec3::ZERO, |f| Vec3::from_array(f.translation)),
        }
    }

    /// Own motion of every part and group with a track, by its node path.
    fn motions(&self, clip: &Animation, t: f64) -> BTreeMap<String, Trs> {
        let pivot = self.pivots(clip);
        let mut own: BTreeMap<String, Trs> = clip.tracks.iter().map(|k| (self.part_node_path(&k.part), clip.motion(&k.part, pivot(&k.part), t))).collect();
        for (part, at) in self.aims(clip).unwrap_or_default() {
            let path = self.part_node_path(part);
            let above = path.rsplit_once('/').and_then(|(up, _)| carried(&own, up)).unwrap_or(Trs::IDENTITY);
            let target = carried(&own, &self.part_node_path(at)).unwrap_or(Trs::IDENTITY).rigid();
            let (from, to) = (pivot(part), pivot(at));
            // Neither pivot moves when its own part turns, so two parts may aim at each other.
            let slide = own.get(&path).copied().unwrap_or(Trs::IDENTITY);
            let hub = slide.rigid().apply_point(from);
            let goal = Trs { translation: target.apply_point(to).to_array(), ..target }.relative_to_rigid(&above);
            let [x, y, z, _] = goal.rotation;
            let rotation = crate::anim::shortest_turn(to - from, Vec3::from_array(goal.translation) - hub, Vec3::new(x, y, z));
            let turn = Trs { rotation, ..Trs::IDENTITY };
            own.insert(path, Trs { translation: (hub - turn.apply_point(from)).to_array(), rotation, scale: slide.scale });
        }
        own
    }

    /// The aimed parts of a clip and their targets, each after those that carry it or its target.
    fn aims<'a>(&self, clip: &'a Animation) -> Result<Vec<(&'a str, &'a str)>, String> {
        let aim = |t: &'a Track| match &t.motion {
            Motion::Aim(at) => Some((t.part.as_str(), at.as_str())),
            _ => None,
        };
        let mut left: Vec<(&str, &str)> = clip.tracks.iter().filter_map(aim).collect();
        let mut out = Vec::new();
        while !left.is_empty() {
            let carries = |up: &str, n: &str| {
                let (up, n) = (self.part_node_path(up), self.part_node_path(n));
                up != n && is_under(&n, &up)
            };
            let Some(next) = left.iter().position(|(part, at)| !left.iter().any(|(up, _)| carries(up, part) || carries(up, at))) else {
                let circle: Vec<String> = left.iter().map(|(part, at)| format!("'{part}' at '{at}'")).collect();
                return Err(format!("aim() goes in a circle: {}; a target must not move with the part that aims at it", circle.join(", ")));
            };
            out.push(left.remove(next));
        }
        Ok(out)
    }

    /// The clips as the file gets them: with every aim turned into keys.
    fn clips_for_file(&self) -> Vec<Animation> {
        let mut clips = self.animations.clone();
        for (clip, out) in self.animations.iter().zip(&mut clips) {
            for track in out.tracks.iter_mut().filter(|t| matches!(t.motion, Motion::Aim(_))) {
                let path = self.part_node_path(&track.part);
                track.turned = crate::anim::turn_keys(&clip.moments(), |t| self.motions(clip, t)[&path].rotation);
            }
        }
        clips
    }

    /// True when `clip` moves `part`, itself or with what it hangs on.
    pub fn clip_moves(&self, clip: &Animation, part: &str) -> bool {
        clip.tracks.iter().any(|t| is_under(&self.node_path(part), &self.part_node_path(&t.part)))
    }

    /// Box corners of the parts `keep` accepts at moments all along the clip, in the look
    /// renderer's axes: what one camera has to hold.
    pub(crate) fn clip_extent(&self, clip: &Animation, keep: impl Fn(&str) -> bool) -> Vec<Vec3> {
        let corners = |bb: Aabb| {
            let (a, b) = (bb.min, bb.max);
            [0, 1, 2, 3, 4, 5, 6, 7].map(|i| {
                Vec3::new(if i & 1 == 0 { a.x } else { b.x }, if i & 2 == 0 { a.y } else { b.y }, if i & 4 == 0 { a.z } else { b.z })
            })
        };
        let mut boxes: Vec<(String, [Vec3; 8])> = Vec::new();
        for (name, entry) in self.parts.iter().filter(|(n, _)| keep(n)) {
            boxes.push((self.node_path(name), corners(entry.mesh.aabb())));
        }
        for inst in self.instances.iter().filter(|(n, _)| keep(n)).flat_map(|(_, list)| list) {
            boxes.push((inst.group.clone().unwrap_or_default(), corners(inst.mesh.aabb()).map(|p| inst.trs.apply_point(p))));
        }
        let steps = (clip.length() * 30.0).ceil().clamp(1.0, 300.0);
        let mut pts = Vec::new();
        for i in 0..=steps as usize {
            let own = self.motions(clip, clip.length() * i as f64 / steps);
            for (path, corners) in &boxes {
                match carried(&own, path) {
                    Some(trs) => pts.extend(corners.map(|p| trs.rigid().apply_point(p))),
                    None if i == 0 => pts.extend(corners),
                    None => {}
                }
            }
        }
        if self.export_settings.y_up {
            pts.iter_mut().for_each(|p| *p = y_up_to_z_up(*p));
        }
        pts
    }

    /// Pairs of parts that clip `name` drives into each other deeper than modelled, or drags through
    /// each other as deep as modelled. Depths count from 0.5 mm, or a third of the wall of a thinner
    /// part. Parts that move together are not compared.
    ///
    /// The clip is halved in time until no surface that can touch another one moves more than 1 mm
    /// (a third of a thinner wall) between two looks, so a fast part cannot jump over a thin one.
    pub fn clip_hits(&self, name: &str) -> Result<ClipHits, SceneError> {
        use crate::spatial::{aabb_overlap, seen_from, Pose, Solid};
        /// Most looks at one pair.
        const MAX_LOOKS: usize = 4000;
        let clip = self.animation(name)?;
        let slack = 0.0005 / self.unit.meters_per_unit();
        // Nodes under the same moved part (the nearest one on their path) are rigid to each other.
        let movers: Vec<String> = self.motions(clip, 0.0).into_keys().collect();
        let nodes: Vec<(&str, Option<usize>, Solid)> = self
            .placed_nodes()
            .enumerate()
            .filter(|(_, n)| !is_collider_name(n.name) && !self.consumed_operands.contains(n.name))
            .map(|(i, n)| {
                let path = if i < self.parts.len() { self.node_path(n.name) } else { n.group.unwrap_or_default().to_string() };
                let mover = (0..movers.len()).filter(|&m| is_under(&path, &movers[m])).max_by_key(|&m| movers[m].len());
                (n.name, mover, Solid::new(&n.world_mesh()))
            })
            .collect();
        let still = (Trs::IDENTITY.rotation_mat3(), Vec3::ZERO);
        let mut seen: HashMap<u64, Vec<(Pose, bool)>> = HashMap::new();
        // Pose of node `b` as node `a` sees it at `t`, and whether both are shown.
        let mut pose = |a: Option<usize>, b: Option<usize>, t: f64| -> (Pose, bool) {
            let all = seen.entry(t.to_bits()).or_insert_with(|| {
                let own = self.motions(clip, t);
                let world = movers.iter().map(|m| carried(&own, m).unwrap_or(Trs::IDENTITY));
                world.map(|w| ((w.rotation_mat3(), Vec3::from_array(w.translation)), w.scale[0] > 0.0)).collect()
            });
            let of = |m: Option<usize>| m.map_or((still, true), |m| all[m]);
            let ((a, a_shown), (b, b_shown)) = (of(a), of(b));
            (seen_from(&a, &b), a_shown && b_shown)
        };
        let moments = clip.moments();
        let mut out = ClipHits::default();
        for (i, (name_a, mover_a, a)) in nodes.iter().enumerate() {
            for (name_b, mover_b, b) in &nodes[i + 1..] {
                if mover_a == mover_b {
                    continue;
                }
                let wall = a.wall.min(b.wall);
                let (limit, step) = (slack.min(wall / 3.0), (2.0 * slack).min(wall / 3.0));
                let rest = if a.bb.overlaps(&b.bb, 0.0) { a.depth(b, &still, 0.5 * limit, true) } else { 0.0 };
                let middle = aabb_overlap(&a.bb, &b.bb).center();
                let new = |drag| ClipHit { a: name_a.to_string(), b: name_b.to_string(), from: f64::INFINITY, time: 0.0, depth: 0.0, rest, drag };
                let (mut hit, mut dragged) = (new(None), new(Some(0.0)));
                let mut look = |t: f64, pose: &Pose| {
                    let depth = a.depth(b, pose, 0.5 * limit, rest > 0.0);
                    if depth > rest + limit {
                        hit.from = hit.from.min(t);
                        if depth > hit.depth {
                            (hit.time, hit.depth) = (t, depth);
                        }
                    }
                    // Pulled straight out, a pair is half free before it has moved by its own depth.
                    let moved = (middle.mul_mat3(&pose.0) + pose.1 - middle).len();
                    if rest > limit && depth > 0.5 * rest && moved > rest + limit {
                        dragged.from = dragged.from.min(t);
                        if dragged.drag.is_none_or(|d| moved > d) {
                            (dragged.time, dragged.depth, dragged.drag) = (t, depth, Some(moved));
                        }
                    }
                };
                let (start, shown) = pose(*mover_a, *mover_b, 0.0);
                if shown {
                    look(0.0, &start);
                }
                let mut spans: VecDeque<(f64, f64, bool)> = moments.windows(2).map(|w| (w[0], w[1], true)).collect();
                let (mut looks, mut last, mut gap) = (0, 0.0, 0.0_f64);
                while let Some((t0, t1, whole)) = spans.pop_front() {
                    let t = 0.5 * (t0 + t1);
                    let [(p0, _), (mid, shown), (p1, _)] = [t0, t, t1].map(|t| pose(*mover_a, *mover_b, t));
                    let reach = if shown { a.reach(b, &mid, [&p0, &p1]) } else { 0.0 };
                    if reach == 0.0 {
                        continue;
                    }
                    if looks >= MAX_LOOKS {
                        gap = gap.max(2.0 * reach);
                        continue;
                    }
                    if whole {
                        // Turning points lie on the moments themselves.
                        if t0 != last {
                            look(t0, &p0);
                        }
                        look(t1, &p1);
                        last = t1;
                        looks += 2;
                    }
                    look(t, &mid);
                    looks += 1;
                    if reach > step {
                        spans.extend([(t0, t, false), (t, t1, false)]);
                    }
                }
                out.hits.extend([hit, dragged].into_iter().find(|h| h.from.is_finite()));
                if gap > step {
                    out.coarse.push((name_a.to_string(), name_b.to_string(), gap));
                }
            }
        }
        out.hits.sort_by(|a, b| a.drag.is_some().cmp(&b.drag.is_some()).then((b.depth - b.rest).total_cmp(&(a.depth - a.rest))));
        out.coarse.sort_by(|a, b| b.2.total_cmp(&a.2));
        Ok(out)
    }

    /// Point the clips and colliders at a part's new name. Call it before the old part is removed.
    pub fn rename_part_refs(&mut self, old: &str, new: &str) {
        let renamed = |n: String| if n == old { new.to_string() } else { n };
        self.collider_parts = std::mem::take(&mut self.collider_parts).into_iter().map(|(c, p)| (renamed(c), renamed(p))).collect();
        for track in self.animations.iter_mut().flat_map(|a| &mut a.tracks) {
            if track.part == old {
                track.part = new.to_string();
            }
            if let Motion::Aim(at) = &mut track.motion {
                *at = renamed(std::mem::take(at));
            }
        }
    }

    /// A clip is checked when it is set and again on export: parts can change in between.
    fn check_animation(&self, clip: &Animation) -> Result<(), SceneError> {
        let fail = |why: String| Err(SceneError::OpFailed(format!("animation '{}': {why}", clip.name)));
        if let Err(why) = clip.validate() {
            return fail(why);
        }
        // Whether a part or group has a pivot, and how to give it one.
        let find = |name: &str| -> Result<(bool, String), String> {
            if let Some(entry) = self.parts.get(name) {
                Ok((entry.mesh.pivot.is_some() || self.export_settings.pivot != Pivot::Origin, "| pivot((x, y, z)) to the part".to_string()))
            } else if self.has_children_under(name) {
                if let Some(part) = self.parts.keys().find(|p| self.part_node_path(p) == name) {
                    return Err(format!("'{name}' is the part '{part}'; use its name"));
                }
                let hinged = self.group_pivots.contains_key(name) || self.group_frames.contains_key(name);
                Ok((hinged, format!("pivot=(x, y, z) to group(\"{name}\", ...)")))
            } else if self.instances.contains_key(name) {
                Err(format!("'{name}' is a set of inst() copies, which cannot move one by one; make the moving one a part, or move a group of copies"))
            } else {
                let groups: BTreeSet<&str> = self.placed_nodes().filter_map(|n| n.group).filter(|g| self.parts.keys().all(|p| self.part_node_path(p) != *g)).collect();
                let groups = if groups.is_empty() { String::new() } else { format!("; groups: {}", groups.into_iter().collect::<Vec<_>>().join(", ")) };
                Err(format!("unknown part '{name}' (existing parts: {}{groups})", self.part_list_str()))
            }
        };
        let check = |track: &Track| -> Result<(), String> {
            let name = &track.part;
            let (hinged, add) = find(name)?;
            if !hinged && matches!(track.motion, Motion::Turn(_) | Motion::Aim(_)) {
                return Err(format!("'{name}' has no hinge to turn about; add {add}"));
            }
            if let Motion::Aim(at) = &track.motion {
                let (hinged, add) = find(at)?;
                if !hinged {
                    return Err(format!("'{at}' has no pivot to aim at; add {add}"));
                }
                let pivot = self.pivots(clip);
                if (pivot(name) - pivot(at)).len() < 1e-9 {
                    return Err(format!("'{name}' and '{at}' have the same pivot, so there is no direction to aim along"));
                }
            }
            Ok(())
        };
        clip.tracks.iter().try_for_each(check).and_then(|()| self.aims(clip).map(drop)).or_else(fail)
    }

    /// Named meshes for the look renderer: parts in assignment order, then each instance set
    /// merged into one entry under its name.
    pub fn look_parts(&self) -> Result<Vec<(String, Arc<PolyMesh>)>, SceneError> {
        self.require_unperturbed_session()?;
        let mut out: Vec<(String, Arc<PolyMesh>)> = self
            .part_order
            .iter()
            .filter_map(|n| self.parts.get(n).map(|p| (n.clone(), Arc::clone(&p.mesh))))
            .collect();
        for (name, list) in &self.instances {
            let mut acc: Option<PolyMesh> = None;
            for inst in list {
                let m = inst.trs.transform_mesh(&inst.mesh);
                match &mut acc {
                    None => acc = Some(m),
                    Some(a) => a.append_mesh(&m),
                }
            }
            if let Some(m) = acc {
                out.push((name.clone(), Arc::new(m)));
            }
        }
        if out.is_empty() {
            return Err(SceneError::EmptyScene);
        }
        Ok(out)
    }

    /// [`Scene::look_parts`] as the renderer sees them for `o` and the isolated part `only`: without
    /// colliders and the `hide` parts (a mask that matches nothing is an error) and, in a Y-up scene, turned to Schnapps's Z-up so views match glTF/Godot.
    pub fn view_parts(&self, o: &crate::render::look::RenderOptions, only: Option<&str>) -> Result<Vec<(String, Arc<PolyMesh>)>, SceneError> {
        let mut named = self.look_parts()?;
        for h in &o.hide {
            if !named.iter().any(|(n, _)| crate::render::look::like(h, n)) {
                let all: Vec<&str> = named.iter().map(|(n, _)| n.as_str()).collect();
                return Err(SceneError::UnknownPart(h.clone(), all.join(", ")));
            }
        }
        named.retain(|(n, _)| !o.hides(n, only));
        if named.is_empty() {
            return Err(SceneError::OpFailed("hide: every part is hidden, nothing to draw (collider nodes show with colliders=true)".into()));
        }
        if self.export_settings.y_up {
            for (_, m) in &mut named {
                let mut r = (**m).clone();
                r.verts.iter_mut().for_each(|v| *v = y_up_to_z_up(*v));
                *m = Arc::new(r);
            }
        }
        Ok(named)
    }

    /// Render the scene with the look renderer (textures, any camera, overlays, reference
    /// planes). `o.meters_per_unit` is taken from the scene unit.
    pub fn look(&self, o: &crate::render::look::RenderOptions) -> Result<crate::render::look::Image, SceneError> {
        self.look_with(o, None, None)
    }

    /// Contact sheet of `tiles` (e.g. `"34,left,front,top,back"`), each tile `o.width` x `o.height`.
    pub fn look_sheet(&self, tiles: &str, o: &crate::render::look::RenderOptions) -> Result<crate::render::look::Image, SceneError> {
        self.look_with(o, Some(tiles), None)
    }

    /// [`Scene::look`] / [`Scene::look_sheet`] (with `tiles`), drawing only the part `only`
    /// when given (isolation; the reference planes stay).
    pub fn look_with(
        &self,
        o: &crate::render::look::RenderOptions,
        tiles: Option<&str>,
        only: Option<&str>,
    ) -> Result<crate::render::look::Image, SceneError> {
        use crate::render::look::{render_look, render_sheet, LookPart};
        let mut named = self.view_parts(o, only)?;
        if let Some(p) = only {
            if !named.iter().any(|(n, _)| n == p) {
                let all: Vec<&str> = named.iter().map(|(n, _)| n.as_str()).collect();
                return Err(SceneError::UnknownPart(p.to_string(), all.join(", ")));
            }
            named.retain(|(n, _)| n == p);
        }
        let parts: Vec<LookPart<'_>> = named.iter().map(|(n, m)| LookPart { name: n, mesh: m }).collect();
        let mut refs: Vec<_> = self.refimages.values().cloned().collect();
        if self.export_settings.y_up {
            for r in &mut refs {
                r.center = r.center.map(|c| y_up_to_z_up(Vec3::from_array(c)).to_array());
            }
        }
        let mut o = o.clone();
        o.meters_per_unit = self.unit.meters_per_unit();
        match tiles {
            Some(t) => render_sheet(&parts, &refs, t, &o),
            None => render_look(&parts, &refs, &o),
        }
        .map_err(SceneError::OpFailed)
    }

    /// Names of the bake-only occluders.
    pub fn occluder_names(&self) -> Vec<&str> {
        self.occluders.keys().map(String::as_str).collect()
    }

    /// Set of every mesh of a bake (`names`, then instances, then occluders): what the same nodes
    /// carry in every clip stays together. Without clips all are in set 0; occluders never move.
    fn bake_sets(&self, names: &[String]) -> Vec<usize> {
        let movers: Vec<BTreeMap<String, Trs>> = self.animations.iter().map(|clip| self.motions(clip, 0.0)).collect();
        let mut seen = vec![vec![None; movers.len()]];
        let instances = self.instances.values().flatten().map(|i| i.group.clone().unwrap_or_default());
        let paths = names.iter().map(|n| self.node_path(n)).chain(instances).chain(self.occluders.keys().map(|_| String::new()));
        paths
            .map(|path| {
                let key: Vec<Option<&String>> =
                    movers.iter().map(|own| own.keys().filter(|k| is_under(&path, k)).max_by_key(|k| k.len())).collect();
                seen.iter().position(|k| *k == key).unwrap_or_else(|| {
                    seen.push(key);
                    seen.len() - 1
                })
            })
            .collect()
    }

    /// Bake scene-aware vertex colors into every named part: `ao` multiplies ray-traced AO into RGB,
    /// `wear` writes the edge-wear mask into alpha. Instances occlude but keep their own colors.
    /// Parts that a clip moves apart do not shade each other.
    /// The surface is unchanged (AO refinement only splits edges in place), so certificates carry
    /// over; invariants are recounted for refined parts. Returns the baked part names and the AO
    /// refinement stats (same order; empty without `ao`).
    pub fn bake_parts(
        &mut self,
        ao: Option<&crate::bake::AoParams>,
        wear: Option<&crate::bake::WearParams>,
    ) -> Result<(Vec<String>, crate::bake::AoRefineStats), SceneError> {
        // Collider-only nodes (`collider()`) are invisible in game: neither baked nor occluding,
        // else a hull around a part would cap the rays leaving its own concave surfaces.
        let names: Vec<String> =
            self.parts.keys().filter(|n| !n.ends_with("colonly")).cloned().collect();
        let mut meshes: Vec<PolyMesh> = names.iter().map(|n| (*self.parts[n].mesh).clone()).collect();
        let inst_meshes: Vec<PolyMesh> =
            self.instances.values().flatten().map(|i| i.trs.transform_mesh(&i.mesh)).collect();
        let inst_refs: Vec<&PolyMesh> =
            inst_meshes.iter().chain(self.occluders.values().map(|m| &**m)).collect();
        let sets = self.bake_sets(&names);
        let mut added = crate::bake::AoRefineStats::default();
        if let Some(p) = ao {
            added = crate::bake::bake_ao(&mut meshes, &inst_refs, &sets, p).map_err(SceneError::OpFailed)?;
        }
        if let Some(p) = wear {
            crate::bake::bake_wear(&mut meshes, &inst_refs, &sets, p).map_err(SceneError::OpFailed)?;
        }
        for (name, mesh) in names.iter().zip(meshes) {
            let entry = Arc::clone(&self.parts[name]);
            let inv = if mesh.faces.len() == entry.mesh.faces.len() {
                entry.inv.clone()
            } else {
                crate::invariants::MeshInvariants::compute(&mesh)
            };
            let next = CachedPart::new(
                Arc::new(mesh),
                inv,
                entry.certs,
                entry.overlap.get().copied(),
                entry.self_ix.get().copied(),
            );
            self.parts.insert(name.clone(), Arc::new(next));
        }
        self.revision += 1;
        Ok((names, added))
    }

    /// Give UVs to faces of textured materials that have none (glTF cannot sample an image
    /// without `TEXCOORD_0`, so the image would be dropped): a `uvbox()` projection on just
    /// those faces. Returns `(part, material, faces)` for each fix, to warn about.
    pub fn uvbox_untextured_faces(&mut self) -> Vec<(String, String, usize)> {
        let mut fixed = Vec::new();
        let names: Vec<String> = self.parts.keys().cloned().collect();
        for name in names {
            let entry = Arc::clone(&self.parts[&name]);
            let m = &entry.mesh;
            let bare: Vec<usize> = (0..m.faces.len())
                .filter(|&fi| {
                    let f = &m.faces[fi];
                    f.uvs.len() != f.verts.len()
                        && m.materials.get(f.mat_id as usize).is_some_and(|mat| mat.base_color_tex.is_some())
                })
                .collect();
            if bare.is_empty() {
                continue;
            }
            let mut mesh = (**m).clone();
            for (mi, mat) in mesh.materials.iter().enumerate() {
                let n = bare.iter().filter(|&&fi| mesh.faces[fi].mat_id as usize == mi).count();
                if n > 0 {
                    fixed.push((name.clone(), mat.name.clone(), n));
                }
            }
            crate::uv::uv_box(&mut mesh, [1.0; 2], [0.0; 2], Some(&bare));
            let next = CachedPart::new(
                Arc::new(mesh),
                entry.inv.clone(),
                entry.certs,
                entry.overlap.get().copied(),
                entry.self_ix.get().copied(),
            );
            self.parts.insert(name, Arc::new(next));
        }
        if !fixed.is_empty() {
            self.revision += 1;
        }
        fixed
    }

    /// Texture bake over every named part (`bake_ao_tex`): generated `uv2` atlas, AO as glTF
    /// `occlusionTexture`, wear mask next to the exported GLB. Geometry is unchanged.
    pub fn bake_parts_tex(
        &mut self,
        params: &crate::texbake::TexBakeParams,
    ) -> Result<crate::texbake::TexBakeStats, SceneError> {
        // Collider-only nodes are invisible in game: neither baked nor occluding (see bake_parts).
        let names: Vec<String> =
            self.parts.keys().filter(|n| !n.ends_with("colonly")).cloned().collect();
        if names.is_empty() {
            return Err(SceneError::EmptyScene);
        }
        let mut meshes: Vec<PolyMesh> = names.iter().map(|n| (*self.parts[n].mesh).clone()).collect();
        let inst_meshes: Vec<PolyMesh> =
            self.instances.values().flatten().map(|i| i.trs.transform_mesh(&i.mesh)).collect();
        let inst_refs: Vec<&PolyMesh> =
            inst_meshes.iter().chain(self.occluders.values().map(|m| &**m)).collect();
        let stats = crate::texbake::bake_ao_tex(&mut meshes, &inst_refs, &self.bake_sets(&names), params)
            .map_err(SceneError::OpFailed)?;
        for (name, mesh) in names.iter().zip(meshes) {
            let entry = Arc::clone(&self.parts[name]);
            let next = CachedPart::new(
                Arc::new(mesh),
                entry.inv.clone(),
                entry.certs,
                entry.overlap.get().copied(),
                entry.self_ix.get().copied(),
            );
            self.parts.insert(name.clone(), Arc::new(next));
        }
        self.revision += 1;
        Ok(stats)
    }

    /// Normal-map bake (`bake_normal`): high parts `from` (or occluders) onto low parts `to`, which
    /// get `uvs` (atlas unless `own_uv`) and `normal_tex`. The high parts leave the scene (bake-only).
    pub fn bake_normal_parts(
        &mut self,
        from: &[String],
        to: &[String],
        params: &crate::texbake::NormalBakeParams,
    ) -> Result<crate::texbake::NormalBakeStats, SceneError> {
        if let Some(n) = from.iter().find(|n| to.contains(n)) {
            return Err(SceneError::OpFailed(format!("'{n}' is both the high (from) and the low (to) part")));
        }
        let mut highs = Vec::new();
        for n in from {
            match self.occluders.get(n) {
                Some(m) => highs.push(Arc::clone(m)),
                None => highs.push(Arc::new((**self.get_part(n)?).clone())),
            }
        }
        let mut lows = Vec::new();
        for n in to {
            lows.push((**self.get_part(n)?).clone());
        }
        let refs: Vec<&PolyMesh> = highs.iter().map(|m| &**m).collect();
        let stats = crate::texbake::bake_normal_tex(&mut lows, &refs, params).map_err(SceneError::OpFailed)?;
        for (name, mesh) in to.iter().zip(lows) {
            let entry = Arc::clone(&self.parts[name]);
            let next = CachedPart::new(
                Arc::new(mesh),
                entry.inv.clone(),
                entry.certs,
                entry.overlap.get().copied(),
                entry.self_ix.get().copied(),
            );
            self.parts.insert(name.clone(), Arc::new(next));
        }
        for n in from {
            self.remove_part(n)?;
        }
        self.revision += 1;
        Ok(stats)
    }

    fn group_path(group: &str) -> String {
        group.split('/').map(str::trim).filter(|s| !s.is_empty()).collect::<Vec<_>>().join("/")
    }

    /// Set the export origin of a whole group path, including future descendants.
    pub fn set_group_pivot(&mut self, group: &str, pivot: Pivot) -> Result<(), SceneError> {
        let path = Self::group_path(group);
        if path.is_empty() {
            return Err(SceneError::OpFailed("group pivot requires a non-empty path".into()));
        }
        if let Pivot::Point(p) = pivot {
            if p.iter().any(|v| !(*v as f32).is_finite()) {
                return Err(SceneError::OpFailed("group pivot exceeds glTF coordinate range".into()));
            }
        }
        if pivot == Pivot::Origin {
            self.group_pivots.remove(&path);
        } else {
            self.group_pivots.insert(path, pivot);
        }
        self.revision += 1;
        Ok(())
    }

    // A rotated instance can have a tighter box than its transformed prototype AABB.
    // Visit its vertices once and share the result across all interested ancestors.
    fn group_transforms(&self) -> BTreeMap<&str, Trs> {
        let mut frames: BTreeMap<_, _> = self.group_frames.iter()
            .map(|(path, frame)| (path.as_str(), *frame)).collect();
        if self.group_pivots.is_empty() {
            return frames;
        }
        let mut bounds = BTreeMap::new();
        for node in self.placed_nodes() {
            let mut group = node.group;
            let mut placed = None;
            while let Some(path) = group {
                if matches!(self.group_pivots.get(path), Some(Pivot::Base | Pivot::Center)) {
                    let bb = placed.get_or_insert_with(|| {
                        let mut bb = Aabb::empty();
                        for &v in &node.mesh.verts {
                            bb.include(node.trs.apply_point(v));
                        }
                        bb
                    });
                    if bb.is_valid() {
                        let total = bounds.entry(path).or_insert_with(Aabb::empty);
                        total.include(bb.min);
                        total.include(bb.max);
                    }
                }
                group = path.rsplit_once('/').map(|(parent, _)| parent);
            }
        }
        for (path, pivot) in &self.group_pivots {
            let origin = crate::export_opts::resolve_pivot(*pivot, &self.export_settings, || {
                bounds.get(path.as_str()).copied().unwrap_or_else(Aabb::empty)
            });
            frames.entry(path.as_str()).or_insert(Trs::IDENTITY).translation = [origin.x, origin.y, origin.z];
        }
        frames
    }

    /// Assign a hierarchical slash-separated group path (e.g. `"pavilion/drum"`) to an existing part
    /// or instance set. Used by glTF scene export to build clean parent/child node hierarchies.
    pub fn set_part_group(&mut self, name: &str, group: impl AsRef<str>) -> Result<(), SceneError> {
        let clean = Self::group_path(group.as_ref());
        let mut found = false;
        if self.parts.contains_key(name) {
            // Children parented to this part follow it to its new path.
            let old_path = self.part_node_path(name);
            let new_path = if clean.is_empty() { name.to_string() } else { format!("{clean}/{name}") };
            if old_path != new_path {
                let repath = |g: &mut String| {
                    if let Some(rest) = g.strip_prefix(&old_path) {
                        if rest.is_empty() || rest.starts_with('/') {
                            *g = format!("{new_path}{rest}");
                        }
                    }
                };
                self.part_groups.values_mut().for_each(repath);
                self.instances.values_mut().flatten().filter_map(|i| i.group.as_mut()).for_each(repath);
            }
            self.consumed_operands.remove(name);
            if clean.is_empty() {
                self.part_groups.remove(name);
            } else {
                self.part_groups.insert(name.to_string(), clean.clone());
            }
            found = true;
        }
        if let Some(list) = self.instances.get_mut(name) {
            let grp_opt = if clean.is_empty() { None } else { Some(clean) };
            for inst in list.iter_mut() {
                inst.group = grp_opt.clone();
            }
            found = true;
        }
        if !found {
            return Err(SceneError::UnknownPart(
                name.to_string(),
                self.part_list_str(),
            ));
        }
        self.revision += 1;
        Ok(())
    }

    /// Node path of a part (`group/name`), which is also the group path of its mesh children.
    pub fn part_node_path(&self, name: &str) -> String {
        match self.part_group(name) {
            Some(group) => format!("{group}/{name}"),
            None => name.to_string(),
        }
    }

    /// Record that `collider` is the collision node of `part`: it follows the part when a clip moves it.
    pub fn set_collider_part(&mut self, collider: &str, part: &str) {
        self.collider_parts.insert(collider.to_string(), part.to_string());
    }

    /// Group path a part is written under: its own, or its part's node for the collider of a part
    /// that a clip moves. Without clips the tree is as authored.
    fn node_group(&self, name: &str) -> Option<String> {
        let mut tracks = self.animations.iter().flat_map(|a| &a.tracks);
        if let Some(part) = self.collider_parts.get(name) {
            let path = self.part_node_path(part);
            // A collider with a track of its own is moved by that alone.
            if tracks.clone().any(|t| is_under(&path, &self.part_node_path(&t.part))) && tracks.all(|t| t.part != name) {
                return Some(path);
            }
        }
        self.part_group(name).map(str::to_string)
    }

    /// Path of a part's node in the written tree.
    fn node_path(&self, name: &str) -> String {
        self.node_group(name).map_or_else(|| name.to_string(), |group| format!("{group}/{name}"))
    }

    fn has_children_under(&self, path: &str) -> bool {
        let under = |g: &str| is_under(g, path);
        self.part_groups.values().any(|g| under(g))
            || self.instances.values().flatten().any(|i| i.group.as_deref().is_some_and(under))
    }

    /// Make part `child` a glTF child of part `parent`: its node is written under the parent's mesh
    /// node, relative to the parent's pivot. Regrouping the parent later carries its children along.
    pub fn set_part_parent(&mut self, child: &str, parent: &str) -> Result<(), SceneError> {
        if !self.parts.contains_key(parent) {
            return Err(SceneError::UnknownPart(parent.to_string(), self.part_list_str()));
        }
        let path = self.part_node_path(parent);
        let own = self.part_node_path(child);
        if child == parent || path == own || path.starts_with(&format!("{own}/")) {
            return Err(SceneError::OpFailed(format!("parent: '{parent}' is '{child}' or its descendant")));
        }
        self.set_part_group(child, path)?;
        self.collider_parts.remove(child);
        Ok(())
    }

    /// Copies of the instance set `name`; empty when there is no such set.
    pub fn inst_copies(&self, name: &str) -> &[SceneInstance] {
        self.instances.get(name).map_or(&[], Vec::as_slice)
    }

    /// Look up the hierarchical group path assigned to a named part, if any.
    pub fn part_group(&self, name: &str) -> Option<&str> {
        self.part_groups.get(name).map(String::as_str)
    }

    /// Register a lightweight instanced set sharing ONE `Arc<PolyMesh>` prototype across `transforms`.
    /// Under `strict_manifold`, validates the prototype ONCE (O(1) per instance!).
    pub fn add_instances(
        &mut self,
        name: impl Into<String>,
        mut proto: PolyMesh,
        transforms: Vec<Trs>,
        group: Option<String>,
    ) -> Result<usize, SceneError> {
        self.require_unperturbed_session()?;
        let name = name.into();
        if transforms.is_empty() {
            return Err(SceneError::OpFailed(format!(
                "inst '{name}' requires at least 1 transform"
            )));
        }
        if self.max_faces_per_part > 0 && proto.faces.len() > self.max_faces_per_part {
            return Err(SceneError::OpFailed(format!(
                "instance prototype '{name}' has {} faces, exceeding safety budget ({})",
                proto.faces.len(),
                self.max_faces_per_part
            )));
        }
        let mut inv = MeshInvariants::compute(&proto);
        if inv.boundary_edges == 0 && inv.signed_volume < 0.0 {
            proto.flip_winding();
            inv = MeshInvariants::compute(&proto);
        }
        if self.strict_manifold {
            let _ = Self::validate_strict_solid(&name, "instance prototype", &proto, &inv, false)?;
        }
        let clean_group = group.and_then(|g| {
            let s = Self::group_path(&g);
            if s.is_empty() {
                None
            } else if self.parts.contains_key(&s) && !self.has_children_under(&s) {
                // No such group, but a part: hang the copies on its node, wherever that is.
                Some(self.part_node_path(&s))
            } else {
                Some(s)
            }
        });
        let arc_proto = Arc::new(proto);
        let count = transforms.len();
        let entries: Vec<SceneInstance> = transforms
            .into_iter()
            .enumerate()
            .map(|(i, trs)| SceneInstance {
                name: if count == 1 {
                    name.clone()
                } else {
                    format!("{name}_{i}")
                },
                mesh: Arc::clone(&arc_proto),
                trs,
                group: clean_group.clone(),
            })
            .collect();
        // Check the actual generated names before replacing any existing set.
        for member in &entries {
            let node = &member.name;
            if self.parts.contains_key(node) {
                return Err(SceneError::OpFailed(format!(
                    "inst '{name}' would export a node '{node}', which is already a part. \
                     Pick another name= or rename the part"
                )));
            }
            if let Some(owner) = self.instance_set_with_node(node).filter(|&owner| owner != name) {
                return Err(SceneError::OpFailed(format!(
                    "inst '{name}' would export a node '{node}' already in instance set '{owner}'"
                )));
            }
        }
        self.instances.insert(name, entries);
        self.revision += 1;
        Ok(count)
    }

    /// Total number of lightweight scene instances currently registered across all instance sets.
    pub fn total_instance_count(&self) -> usize {
        self.instances.values().map(Vec::len).sum()
    }

    // --- High-level modeling commands ---

    pub fn add_box(
        &mut self,
        name: &str,
        sx: f64,
        sy: f64,
        sz: f64,
        at: Vec3,
    ) -> Result<MeshInvariants, SceneError> {
        if !sx.is_finite()
            || !sy.is_finite()
            || !sz.is_finite()
            || sx <= 1e-9
            || sy <= 1e-9
            || sz <= 1e-9
        {
            return Err(SceneError::OpFailed(format!(
                "box requires finite dimensions > 1e-9 (sx={sx}, sy={sy}, sz={sz})"
            )));
        }
        let op = self.next_op();
        let mut m = primitives::make_box(sx, sy, sz, op);
        m.translate(at);
        self.set_part(name, m)
    }

    pub fn add_cyl(
        &mut self,
        name: &str,
        r: f64,
        h: f64,
        segs: usize,
        at: Vec3,
        axis: char,
    ) -> Result<MeshInvariants, SceneError> {
        if !r.is_finite() || !h.is_finite() || r <= 1e-9 || h <= 1e-9 {
            return Err(SceneError::OpFailed(format!(
                "cyl requires positive radius and height (r={r}, h={h})"
            )));
        }
        let op = self.next_op();
        let mut m = primitives::make_cylinder(r, h, segs, op);
        match axis.to_ascii_lowercase() {
            'x' => m.rotate_deg(0.0, 90.0, 0.0),
            'y' => m.rotate_deg(90.0, 0.0, 0.0),
            _ => {}
        }
        m.translate(at);
        self.set_part(name, m)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "public Scene primitive constructor API"
    )]
    pub fn add_cone(
        &mut self,
        name: &str,
        r_bot: f64,
        r_top: f64,
        h: f64,
        segs: usize,
        at: Vec3,
        axis: char,
    ) -> Result<MeshInvariants, SceneError> {
        if !h.is_finite()
            || h <= 1e-9
            || !r_bot.is_finite()
            || !r_top.is_finite()
            || r_bot < 0.0
            || r_top < 0.0
            || r_bot.max(r_top) <= 1e-9
        {
            return Err(SceneError::OpFailed(format!(
                "cone requires positive height and at least one positive radius (r0={r_bot}, r1={r_top}, h={h})"
            )));
        }
        let op = self.next_op();
        let mut m = primitives::make_cone(r_bot, r_top, h, segs, op);
        match axis.to_ascii_lowercase() {
            'x' => m.rotate_deg(0.0, 90.0, 0.0),
            'y' => m.rotate_deg(90.0, 0.0, 0.0),
            _ => {}
        }
        m.translate(at);
        self.set_part(name, m)
    }

    pub fn add_sphere(
        &mut self,
        name: &str,
        r: f64,
        u: usize,
        v: usize,
        at: Vec3,
    ) -> Result<MeshInvariants, SceneError> {
        if !r.is_finite() || r <= 1e-9 {
            return Err(SceneError::OpFailed(format!(
                "sphere requires positive radius (r={r})"
            )));
        }
        let op = self.next_op();
        let mut m = primitives::make_sphere(r, u, v, op);
        m.translate(at);
        self.set_part(name, m)
    }

    pub fn add_torus(
        &mut self,
        name: &str,
        major: f64,
        minor: f64,
        maj_s: usize,
        min_s: usize,
        at: Vec3,
    ) -> Result<MeshInvariants, SceneError> {
        primitives::validate_torus_radii(major, minor).map_err(SceneError::OpFailed)?;
        let op = self.next_op();
        let mut m = primitives::make_torus(major, minor, maj_s, min_s, op);
        m.translate(at);
        self.set_part(name, m)
    }

    pub fn add_revolve(
        &mut self,
        name: &str,
        profile: &[(f64, f64)],
        segs: usize,
        at: Vec3,
    ) -> Result<MeshInvariants, SceneError> {
        let op = self.next_op();
        let (mut m, warning) = primitives::make_revolve_with_warning(profile, segs, op)
            .map_err(SceneError::OpFailed)?;
        m.translate(at);
        let inv = self.set_part(name, m)?;
        if let Some(msg) = warning {
            self.push_warning(msg);
        }
        Ok(inv)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "public Scene primitive constructor API"
    )]
    pub fn add_arc_tube(
        &mut self,
        name: &str,
        center: Vec3,
        rx: f64,
        rz: f64,
        start_deg: f64,
        end_deg: f64,
        tube_r: f64,
        arc_segs: usize,
        ring_segs: usize,
    ) -> Result<MeshInvariants, SceneError> {
        let op = self.next_op();
        let m = primitives::make_arc_tube(
            center, rx, rz, start_deg, end_deg, tube_r, arc_segs, ring_segs, op,
        )
        .map_err(SceneError::OpFailed)?;
        self.set_part(name, m)
    }

    pub fn add_tube(
        &mut self,
        name: &str,
        pts: &[Vec3],
        r: f64,
        ring_segs: usize,
        closed: bool,
    ) -> Result<MeshInvariants, SceneError> {
        let op = self.next_op();
        let m =
            primitives::make_tube(pts, r, ring_segs, closed, op).map_err(SceneError::OpFailed)?;
        self.set_part(name, m)
    }

    pub fn add_extrude_2d(
        &mut self,
        name: &str,
        pts: &[(f64, f64)],
        z0: f64,
        z1: f64,
    ) -> Result<MeshInvariants, SceneError> {
        let op = self.next_op();
        let m = primitives::make_extrude_2d(pts, z0, z1, op).map_err(SceneError::OpFailed)?;
        self.set_part(name, m)
    }

    pub fn boolean_parts(
        &mut self,
        target: &str,
        other: &str,
        op_kind: BoolOp,
        keep_other: bool,
    ) -> Result<MeshInvariants, SceneError> {
        let a = Arc::clone(self.get_part(target)?);
        let a_certs = self.part_certificates_for_arc(target, &a);
        let b = Arc::clone(self.get_part(other)?);
        let op = self.next_op();
        let ((res, certs), events) =
            with_tool_nudge_report(|| boolean_op_certified(&a, a_certs, &b, op_kind, Some(other), op))
                .map_err(SceneError::OpFailed)?;
        let inv = self.set_reported_part(target, res, Some(certs), &events)?;
        if !keep_other && target != other {
            self.parts.remove(other);
            self.part_order.retain(|name| name != other);
        }
        Ok(inv)
    }

    pub fn extrude(
        &mut self,
        target: &str,
        sel: &FaceSelector,
        dist: f64,
        dir: Option<Vec3>,
    ) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let (res, events) =
            with_tool_nudge_report(|| ops::extrude_faces(&m, sel, dist, dir, op)).map_err(SceneError::OpFailed)?;
        self.set_reported_part(target, res, None, &events)
    }

    pub fn inset(
        &mut self,
        target: &str,
        sel: &FaceSelector,
        amount: f64,
        depth: f64,
    ) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let res = ops::inset_faces(&m, sel, amount, depth, op).map_err(SceneError::OpFailed)?;
        self.set_part(target, res)
    }

    pub fn bevel(
        &mut self,
        target: &str,
        sel: &EdgeSelector,
        width: f64,
        segments: usize,
    ) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let ((res, warn), events) =
            with_tool_nudge_report(|| ops::bevel_edges_with_warning(&m, sel, width, segments, op))
                .map_err(SceneError::OpFailed)?;
        let inv = self.set_reported_part(target, res, None, &events)?;
        if let Some(msg) = warn {
            self.push_warning(msg);
        }
        Ok(inv)
    }

    pub fn subsurf(&mut self, target: &str, levels: usize) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        if levels > 4 {
            self.push_warning(format!(
                "subsurf: levels={levels} clamped to 4 (supported range 0..=4)"
            ));
        }
        let res = ops::subsurf_catmull_clark(&m, levels, op);
        self.set_part(target, res)
    }

    pub fn shell(
        &mut self,
        target: &str,
        thickness: f64,
        open_top: bool,
    ) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let (res, events) =
            with_tool_nudge_report(|| ops::shell_solid(&m, thickness, open_top, op)).map_err(SceneError::OpFailed)?;
        self.set_reported_part(target, res, None, &events)
    }

    pub fn transform(
        &mut self,
        target: &str,
        translate: Vec3,
        rotate_deg: Vec3,
        scale: Vec3,
    ) -> Result<MeshInvariants, SceneError> {
        if !scale.x.is_finite()
            || !scale.y.is_finite()
            || !scale.z.is_finite()
            || scale.x.abs() <= 1e-9
            || scale.y.abs() <= 1e-9
            || scale.z.abs() <= 1e-9
        {
            return Err(SceneError::OpFailed(format!(
                "scale requires non-zero finite axes (sx={}, sy={}, sz={})",
                scale.x, scale.y, scale.z
            )));
        }
        let mut m = (**self.get_part(target)?).clone();
        if (scale.x - 1.0).abs() > 1e-12
            || (scale.y - 1.0).abs() > 1e-12
            || (scale.z - 1.0).abs() > 1e-12
        {
            m.scale(scale);
        }
        if rotate_deg.len_sq() > 1e-12 {
            m.rotate_deg(rotate_deg.x, rotate_deg.y, rotate_deg.z);
        }
        if translate.len_sq() > 1e-12 {
            m.translate(translate);
        }
        self.set_part(target, m)
    }

    /// Relational placement: place `target` resting on `z = z_val` (min_z aligned).
    pub fn align_bottom_z(
        &mut self,
        target: &str,
        z_val: f64,
    ) -> Result<MeshInvariants, SceneError> {
        let mut m = (**self.get_part(target)?).clone();
        let bb = m.aabb();
        if bb.is_valid() {
            m.translate(Vec3::new(0.0, 0.0, z_val - bb.min.z));
        }
        self.set_part(target, m)
    }

    /// Relational placement: place `target` directly on top of `base` (flush in Z).
    pub fn place_on(&mut self, target: &str, base: &str) -> Result<MeshInvariants, SceneError> {
        let base_bb = self.get_part(base)?.aabb();
        self.align_bottom_z(target, base_bb.max.z)
    }

    pub fn mirror(
        &mut self,
        target: &str,
        axis: char,
        union_with_orig: bool,
    ) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let (res, events) =
            with_tool_nudge_report(|| ops::mirror_mesh(&m, axis, union_with_orig, op)).map_err(SceneError::OpFailed)?;
        self.set_reported_part(target, res, None, &events)
    }

    pub fn array_linear(
        &mut self,
        target: &str,
        count: usize,
        step: Vec3,
        union_all: bool,
    ) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let (res, events) = with_tool_nudge_report(|| {
            ops::array_linear_bounded(&m, count, step, union_all, self.max_faces_per_part, op)
        })
        .map_err(SceneError::OpFailed)?;
        self.set_reported_part(target, res, None, &events)
    }

    pub fn array_radial(
        &mut self,
        target: &str,
        count: usize,
        union_all: bool,
    ) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let (res, events) = with_tool_nudge_report(|| {
            ops::array_radial_ex_bounded(&m, count, 0.0, 'z', union_all, self.max_faces_per_part, op)
        })
        .map_err(SceneError::OpFailed)?;
        self.set_reported_part(target, res, None, &events)
    }

    /// Combine ALL named scene parts into a single `PolyMesh`, preserving every part's materials and colors.
    pub fn merged_scene_mesh(&self) -> Result<PolyMesh, SceneError> {
        self.require_unperturbed_session()?;
        if self.parts.is_empty() && self.instances.is_empty() {
            return Err(SceneError::EmptyScene);
        }
        let mut out: Option<PolyMesh> = None;
        for p in self.parts.values() {
            match &mut out {
                None => out = Some((*p.mesh).clone()),
                Some(acc) => acc.append_mesh(&p.mesh),
            }
        }
        for inst_list in self.instances.values() {
            for inst in inst_list {
                let transformed = inst.trs.transform_mesh(&inst.mesh);
                match &mut out {
                    None => out = Some(transformed),
                    Some(acc) => acc.append_mesh(&transformed),
                }
            }
        }
        out.ok_or(SceneError::EmptyScene)
    }

    /// Return the requested part, or the last modified part (avoiding exporting leaked temp operands).
    pub fn merged_mesh(&self, part_opt: Option<&str>) -> Result<PolyMesh, SceneError> {
        self.require_unperturbed_session()?;
        if let Some(p) = part_opt {
            return Ok((**self.get_part(p)?).clone());
        }
        if let Some(entry) = self.last_part_name().and_then(|last| self.parts.get(last)) {
            return Ok((*entry.mesh).clone());
        }
        self.merged_scene_mesh()
    }

    pub fn export(
        &self,
        path: &Path,
        part_opt: Option<&str>,
    ) -> Result<MeshInvariants, SceneError> {
        self.require_unperturbed_session()?;
        if let Some(p) = part_opt.or_else(|| self.last_part_name()) {
            let entry = self
                .parts
                .get(p)
                .ok_or_else(|| SceneError::UnknownPart(p.to_string(), self.part_list_str()))?;
            if path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("glb")) {
                let bytes = crate::export::with_glb_dir(path, || self.export_part_glb_bytes(Some(p)))?;
                std::fs::write(path, bytes)
                    .map_err(|e| SceneError::OpFailed(format!("create {}: {e}", path.display())))?;
            } else {
                export_mesh_with_options_named(&entry.mesh, path, &self.glb_options(true), p)
                    .map_err(SceneError::OpFailed)?;
            }
            return Ok(entry.inv.clone());
        }
        let mesh = self.merged_scene_mesh()?;
        export_mesh_with_options(&mesh, path, &self.glb_options(true))
            .map_err(SceneError::OpFailed)?;
        Ok(MeshInvariants::compute(&mesh))
    }

    /// Build a compact (~80-150 token) spatial & topological observation of the scene.
    pub fn observe(
        &self,
        elapsed_ms: f64,
        prev: Option<&BTreeMap<String, MeshInvariants>>,
    ) -> Observation {
        let mut invs = BTreeMap::new();
        let mut warnings = self.eval_warnings.clone();
        if self.boolean_approximate && !warnings.iter().any(|w| w.contains(BOOLEAN_APPROXIMATE_CODE)) {
            warnings.push(format!("{BOOLEAN_APPROXIMATE_CODE}: scene history includes a Boolean with a shifted tool. Individual affected parts are unknown."));
        }
        let mut lines = vec![String::new()];

        let mut all_manifold = true;
        let collapse_unchanged = prev.is_some() && self.parts.len() > 2;
        let mut unchanged_names: Vec<&str> = Vec::new();
        for (name, entry) in &self.parts {
            let inv = &entry.inv;
            let mut part_has_issue = false;
            if entry.mesh.faces.is_empty() {
                // Same explanation strict mode gives when it rolls an empty result back (#242).
                all_manifold = false;
                part_has_issue = true;
                warnings.push(format!(
                    "part '{name}' is empty: no geometry is left (for cut/intersect the tool contains the part, \
                     the operands do not overlap, or what remains is thinner than the boolean tolerance)"
                ));
            } else if !inv.watertight
                || !inv.consistent_winding
                || inv.non_manifold_edges > 0
                || inv.nan_verts > 0
                || inv.has_negligible_volume()
            {
                all_manifold = false;
                part_has_issue = true;
                // Repeated observations of an unchanged part should not sort all its edges again.
                let diag = entry.bad_edges.get_or_init(|| {
                    if inv.watertight {
                        None // A negligible volume alone is not an edge defect.
                    } else {
                        crate::boolean::diagnose_bad_edges(&entry.mesh)
                    }
                });
                let mut warning = format!(
                    "part '{name}' invalid solid (WT={} CW={} NM={} B={} vol={:.3e})",
                    inv.watertight,
                    inv.consistent_winding,
                    inv.non_manifold_edges,
                    inv.boundary_edges,
                    inv.volume
                );
                if let Some(diag) = diag {
                    warning.push(' ');
                    warning.push_str(diag);
                }
                warnings.push(warning);
            }
            let overlap = entry.overlap_check();
            if overlap == OverlapCheck::Overlap {
                all_manifold = false;
                part_has_issue = true;
                warnings.push(format!(
                    "part '{name}' has overlapping/self-intersecting shells ({} components). {OVERLAP_HINT}",
                    inv.components
                ));
            }
            if overlap == OverlapCheck::Unverified {
                part_has_issue = true;
                warnings.push(format!(
                    "part '{name}': shell overlap check unverified (work budget exceeded; {} shells too densely interleaved to verify)",
                    inv.components
                ));
            }
            if overlap != OverlapCheck::Overlap {
                match entry.self_ix_check() {
                    OverlapCheck::Clear => {}
                    OverlapCheck::Overlap => {
                        all_manifold = false;
                        part_has_issue = true;
                        warnings.push(format!("part '{name}' has a self-intersecting surface (faces pass through each other)"));
                    }
                    OverlapCheck::Unverified => {
                        part_has_issue = true;
                        warnings.push(format!("part '{name}': self-intersection check unverified (work budget exceeded)"));
                    }
                }
            }
            if inv.degenerate_faces > 0 {
                part_has_issue = true;
                warnings.push(format!(
                    "part '{name}' has {} micro-sliver faces",
                    inv.degenerate_faces
                ));
            }
            let part_changed = match prev.and_then(|pm| pm.get(name)) {
                None => true,
                Some(old) => {
                    observed_volume_delta(old.volume, inv.volume) != 0.0
                        || inv.faces != old.faces
                        || inv.verts != old.verts
                        || inv.components != old.components
                        || (0..3).any(|k| {
                            (inv.bbox_min[k] - old.bbox_min[k]).abs() > 1e-5
                                || (inv.bbox_max[k] - old.bbox_max[k]).abs() > 1e-5
                        })
                }
            };
            if collapse_unchanged && !part_changed && !part_has_issue {
                unchanged_names.push(name.as_str());
            } else {
                lines.push(inv.summary_line(name));
            }
            invs.insert(name.clone(), inv.clone());
        }
        if !unchanged_names.is_empty() {
            const MAX_LISTED: usize = 12;
            let preview = if unchanged_names.len() <= MAX_LISTED {
                unchanged_names.join(", ")
            } else {
                format!(
                    "{}, +{} more",
                    unchanged_names[..MAX_LISTED].join(", "),
                    unchanged_names.len() - MAX_LISTED
                )
            };
            lines.push(format!(
                "unchanged({}): {} (all WT=ok)",
                unchanged_names.len(),
                preview
            ));
        }

        if !self.instances.is_empty() {
            let total_inst = self.total_instance_count();
            let summary: Vec<String> = self
                .instances
                .iter()
                .map(|(k, v)| {
                    if let Some(g) = v.first().and_then(|e| e.group.as_deref()) {
                        format!("{k} x{} [{g}]", v.len())
                    } else {
                        format!("{k} x{}", v.len())
                    }
                })
                .collect();
            lines.push(format!(
                "instances: {} ({} proto{}: {})",
                total_inst,
                self.instances.len(),
                if self.instances.len() == 1 { "" } else { "s" },
                summary.join(", ")
            ));
        }

        let status = if all_manifold { "OK" } else { "ERR" };
        let inst_suffix = if self.instances.is_empty() {
            String::new()
        } else {
            format!(" insts={}", self.total_instance_count())
        };
        lines[0] = if self.unit == Unit::default() {
            format!(
                "{status} [{elapsed_ms:.2}ms] parts={}{inst_suffix}",
                self.parts.len()
            )
        } else {
            format!(
                "{status} [{elapsed_ms:.2}ms] parts={}{inst_suffix} unit={}",
                self.parts.len(),
                self.unit
            )
        };

        let mut diff_parts = Vec::new();
        if let Some(prev_map) = prev {
            for (name, cur) in &invs {
                if let Some(old) = prev_map.get(name) {
                    let dv = observed_volume_delta(old.volume, cur.volume);
                    let df = cur.faces as i64 - old.faces as i64;
                    if dv != 0.0 || df != 0 {
                        diff_parts.push(format!(
                            "{name}: vol {:+} -> {} | F {df:+}",
                            DisplayVolume(dv),
                            DisplayVolume(cur.volume)
                        ));
                    } else if (0..3).any(|k| {
                        (cur.bbox_min[k] - old.bbox_min[k]).abs() > 1e-5
                            || (cur.bbox_max[k] - old.bbox_max[k]).abs() > 1e-5
                    }) {
                        diff_parts.push(format!(
                            "{name}: bbox=[{:.2},{:.2},{:.2}]..[{:.2},{:.2},{:.2}]",
                            cur.bbox_min[0],
                            cur.bbox_min[1],
                            cur.bbox_min[2],
                            cur.bbox_max[0],
                            cur.bbox_max[1],
                            cur.bbox_max[2],
                        ));
                    }
                } else {
                    diff_parts.push(format!("+{name} (vol={})", DisplayVolume(cur.volume)));
                }
            }
            for old_name in prev_map.keys() {
                if !invs.contains_key(old_name) {
                    diff_parts.push(format!("-{old_name}"));
                }
            }
        }
        let diff = diff_parts.join("; ");
        if !diff.is_empty() {
            lines.push(format!("diff: {diff}"));
        }
        if !warnings.is_empty() {
            lines.push(format!("WARN: {}", warnings.join(" | ")));
        }
        for note in &self.query_notes {
            lines.push(format!("query: {note}"));
        }
        if let Some(sync) = self.sync_status(true) {
            lines.push(sync);
        }

        Observation {
            ok: all_manifold,
            boolean_approximate: self.boolean_approximate,
            elapsed_ms,
            parts: invs,
            diff,
            warnings,
            text: lines.join("\n"),
        }
    }

    /// Return a compact invariant & tag report for a single named part (on-demand drill-down).
    pub fn observe_part(&self, name: &str) -> Result<String, SceneError> {
        let entry = self
            .parts
            .get(name)
            .ok_or_else(|| SceneError::UnknownPart(name.to_string(), self.part_list_str()))?;
        let mut lines = vec![entry.inv.summary_line(name)];
        if self.unit != Unit::default() {
            lines.push(format!("unit={}", self.unit));
        }
        if let Some(sync) = self.sync_status(false) {
            lines.push(sync);
        }
        Ok(lines.join("\n"))
    }

    /// Run deterministic Layer A geometric craftsmanship lint & pairwise assembly contact graph.
    pub fn lint(&self, opts: crate::invariants::LintOptions) -> crate::invariants::LintReport {
        use crate::invariants::{lint_part, LintFinding, LintReport, LintSeverity};
        use crate::spatial::{aabb_overlap, classify_contact, seated_depth, ContactKind, PartContact};

        let mut findings: Vec<LintFinding> = Vec::new();
        if self.boolean_approximate {
            findings.push(LintFinding {
                severity: LintSeverity::Warn,
                code: BOOLEAN_APPROXIMATE_CODE.into(),
                part: "scene".into(),
                message: "A Boolean used a shifted tool. Its displacement does not bound the output error.".into(),
            });
        }
        let active_parts: Vec<(&String, &Arc<CachedPart>)> = self
            .parts
            .iter()
            .filter(|(name, _)| {
                opts.include_consumed_helpers || !self.consumed_operands.contains(name.as_str())
            })
            .collect();
        let total_parts = active_parts.len();
        let total_objs = total_parts + self.instances.len();
        if total_objs == 0 {
            findings.push(LintFinding {
                severity: LintSeverity::Warn,
                code: "EMPTY_SCENE".into(),
                part: "scene".into(),
                message: "no parts or instances to check".into(),
            });
        }
        for &(name, entry) in &active_parts {
            lint_part(
                name,
                &entry.inv,
                entry.mesh.placement_count,
                || entry.sealed_cavities(),
                || crate::boolean::describe_shells(&entry.mesh),
                total_objs,
                opts,
                &mut findings,
            );
            if entry.inv.is_valid_solid() {
                if entry.overlap_check() == OverlapCheck::Overlap {
                    findings.push(LintFinding {
                        severity: LintSeverity::Warn,
                        code: "OVERLAPPING_SHELLS".into(),
                        part: name.clone(),
                        message: format!(
                            "overlapping multi-shell mesh ({} components overlap; boolean-union or split)",
                            entry.inv.components
                        ),
                    });
                } else if entry.self_ix_check() == OverlapCheck::Overlap {
                    findings.push(LintFinding {
                        severity: LintSeverity::Warn,
                        code: "SELF_INTERSECTION".into(),
                        part: name.clone(),
                        message:
                            "self-intersecting surface (faces of one shell pass through each other)"
                                .into(),
                    });
                }
            }
        }
        for (inst_name, list) in &self.instances {
            if let Some(first) = list.first() {
                let inv = MeshInvariants::compute(&first.mesh);
                let cavities = || crate::boolean::count_sealed_cavities(&first.mesh);
                lint_part(
                    inst_name,
                    &inv,
                    first.mesh.placement_count,
                    cavities,
                    || crate::boolean::describe_shells(&first.mesh),
                    total_objs,
                    opts,
                    &mut findings,
                );
                if inv.is_valid_solid() {
                    let overlap = if inv.components > 1 {
                        crate::boolean::check_overlapping_components(&first.mesh)
                    } else {
                        OverlapCheck::Clear
                    };
                    if overlap == OverlapCheck::Overlap {
                        findings.push(LintFinding {
                            severity: LintSeverity::Warn,
                            code: "OVERLAPPING_SHELLS".into(),
                            part: inst_name.clone(),
                            message: format!(
                                "instance prototype has overlapping shells ({} components)",
                                inv.components
                            ),
                        });
                    } else if crate::boolean::check_self_intersections(
                        &first.mesh,
                        crate::boolean::SELF_INTERSECTION_BUDGET,
                    ) == OverlapCheck::Overlap
                    {
                        findings.push(LintFinding {
                            severity: LintSeverity::Warn,
                            code: "SELF_INTERSECTION".into(),
                            part: inst_name.clone(),
                            message: "self-intersecting instance prototype".into(),
                        });
                    }
                }
            }
        }

        let mut entries = Vec::with_capacity(total_parts + self.total_instance_count());
        for &(name, part) in &active_parts {
            // Godot collision helpers overlap their visual part by design.
            if is_collider_name(name) {
                continue;
            }
            entries.push(ContactMesh {
                name,
                source: &part.mesh,
                transform: None,
                bounds: Aabb {
                    min: Vec3::from_array(part.inv.bbox_min),
                    max: Vec3::from_array(part.inv.bbox_max),
                },
                transformed: Default::default(),
            });
        }
        for instances in self.instances.values() {
            let Some(first) = instances.first() else {
                continue;
            };
            let local = first.mesh.aabb();
            for inst in instances {
                entries.push(ContactMesh {
                    name: &inst.name,
                    source: &inst.mesh,
                    transform: (!inst.trs.is_identity()).then_some(inst.trs),
                    bounds: inst.trs.transform_aabb(local),
                    transformed: Default::default(),
                });
            }
        }
        entries.sort_by(|a, b| {
            a.bounds
                .min
                .x
                .total_cmp(&b.bounds.min.x)
                .then_with(|| a.name.cmp(b.name))
        });
        let mut scene_bounds = Aabb::empty();
        for entry in &entries {
            scene_bounds.include(entry.bounds.min);
            scene_bounds.include(entry.bounds.max);
        }
        // `DISJOINT` reporting has to look at every pair the budget allows, so it disables the
        // near-window prune instead of silently listing only the pairs that happened to fall in it.
        let margin = if opts.report_disjoint {
            f64::INFINITY
        } else {
            opts.contact_tolerance.map_or(
                opts.grazing_ratio * scene_bounds.size().len().max(1e-9),
                |t| t.max(1e-12),
            )
        };
        let seat_tolerance = opts
            .seat_tolerance
            .unwrap_or(0.003 / self.unit.meters_per_unit());
        const PAIR_BUDGET: usize = 4096;
        const COUNT_PROBE_LIMIT: usize = 65_536;
        let mut candidate_pairs: Vec<(usize, usize)> = Vec::new();
        let mut skipped = 0u64;
        let mut count_probes = 0;
        let mut truncated = false;
        'pairs: for (i, a) in entries.iter().enumerate() {
            for (offset, b) in entries[i + 1..].iter().enumerate() {
                // After the first skipped candidate, bound the work spent on the
                // diagnostic, including comparisons that reject a pair.
                if skipped > 0 {
                    if count_probes == COUNT_PROBE_LIMIT {
                        truncated = true;
                        break 'pairs;
                    }
                    count_probes += 1;
                }
                if b.bounds.min.x > a.bounds.max.x + margin {
                    break;
                }
                if !opts.report_disjoint && !a.bounds.overlaps(&b.bounds, margin) {
                    continue;
                }
                if candidate_pairs.len() == PAIR_BUDGET {
                    if opts.report_disjoint {
                        // Every unordered pair qualifies, even outside the near window.
                        let n = entries.len() as u64;
                        skipped = n * (n - 1) / 2 - PAIR_BUDGET as u64;
                        break 'pairs;
                    }
                    skipped += 1;
                    continue;
                }
                let j = i + 1 + offset;
                if a.name <= b.name {
                    candidate_pairs.push((i, j));
                } else {
                    candidate_pairs.push((j, i));
                }
            }
        }
        candidate_pairs.sort_by(|&(i1, j1), &(i2, j2)| {
            entries[i1]
                .name
                .cmp(entries[i2].name)
                .then_with(|| entries[j1].name.cmp(entries[j2].name))
        });

        let mut contacts = Vec::new();
        for (ia, ib) in candidate_pairs {
            let a = &entries[ia];
            let b = &entries[ib];
            let (mut kind, mut dist) = classify_contact(
                a.mesh(),
                b.mesh(),
                opts.grazing_ratio,
                opts.contact_tolerance,
            );
            if kind == ContactKind::Intersecting {
                if let Some(depth) = seated_depth(a.mesh(), b.mesh(), seat_tolerance) {
                    kind = ContactKind::Seated;
                    dist = depth;
                }
            }
            if kind != ContactKind::Disjoint || opts.report_disjoint {
                contacts.push(PartContact {
                    a: a.name.into(),
                    b: b.name.into(),
                    kind,
                    min_distance: dist,
                });
            }
            match kind {
                ContactKind::Intersecting => {
                    let ov = aabb_overlap(&a.mesh().aabb(), &b.mesh().aabb());
                    let (c, sz) = (ov.center(), ov.size());
                    findings.push(LintFinding {
                        severity: LintSeverity::Warn,
                        code: "PART_INTERSECTION".into(),
                        part: format!("{}<->{}", a.name, b.name),
                        message: format!(
                            "parts volumetrically interpenetrate (add clearance or boolean-union); bbox overlap c=({:.4},{:.4},{:.4}) size=({:.4},{:.4},{:.4})",
                            c.x, c.y, c.z, sz.x, sz.y, sz.z
                        ),
                    })
                }
                ContactKind::Seated => findings.push(LintFinding {
                    severity: LintSeverity::Info,
                    code: "SEATED".into(),
                    part: format!("{}<->{}", a.name, b.name),
                    message: format!(
                        "seated {dist:.4} deep (<= seat tolerance {seat_tolerance}); fine for a mounted part"
                    ),
                }),
                ContactKind::NearGap => findings.push(LintFinding {
                    severity: LintSeverity::Warn,
                    code: "GRAZING_GAP".into(),
                    part: format!("{}<->{}", a.name, b.name),
                    message: format!(
                        "unintended micro-gap (min_dist={dist:.5}); seat flush with on()/align() or widen clearance"
                    ),
                }),
                ContactKind::FlushContact | ContactKind::Disjoint => {}
            }
        }
        if skipped > 0 {
            let counts = if truncated {
                format!("{PAIR_BUDGET} candidate pairs checked, at least {skipped} skipped")
            } else {
                let total = PAIR_BUDGET as u64 + skipped;
                format!("{PAIR_BUDGET} of {total} candidate pairs checked, {skipped} skipped")
            };
            findings.push(LintFinding {
                severity: LintSeverity::Warn,
                code: "CONTACT_CHECK_INCOMPLETE".into(),
                part: "scene".into(),
                message: format!("contact check reached its pair budget ({counts})"),
            });
        }

        LintReport {
            clean: findings.is_empty(),
            findings,
            contacts,
        }
    }
}

/// Whether a node path is `root` or below it.
fn is_under(path: &str, root: &str) -> bool {
    path.strip_prefix(root).is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
}

/// World motion of a node: its own on top of every part above it on `path`. `None` = nothing moves it.
/// Scale 0 = hidden, itself or with a part above it.
fn carried(own: &BTreeMap<String, Trs>, path: &str) -> Option<Trs> {
    let ends = path.match_indices('/').map(|(i, _)| i).chain([path.len()]);
    ends.filter_map(|end| own.get(&path[..end])).copied().reduce(|above, m| {
        let moved = above.rigid().compose(&m.rigid()).unwrap_or(m);
        Trs { scale: [above.scale[0] * m.scale[0]; 3], ..moved }
    })
}

/// Y-up script coordinates (glTF: +Y up, front +Z) to Schnapps's Z-up (front -Y): `(x, -z, y)`,
/// the inverse of the glTF writer's `(x, z, -y)`.
pub fn y_up_to_z_up(v: Vec3) -> Vec3 {
    Vec3::new(v.x, -v.z, v.y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lint_tells_a_sealed_void_from_an_inside_out_shell_outside_the_body() {
        let body = crate::primitives::make_box(2.0, 2.0, 2.0, 0);
        let mut void = crate::primitives::make_box(1.0, 1.0, 1.0, 0);
        void.flip_winding();
        let mut hollow = body.clone();
        hollow.append_mesh(&void);
        // Same inward-facing shell, but outside the body: no material around it, so not a void.
        let mut stray = body;
        void.translate(Vec3::new(5.0, 0.0, 0.0));
        stray.append_mesh(&void);
        for (mesh, floating) in [(hollow, false), (stray, true)] {
            let mut s = Scene::new();
            s.set_part("p", mesh).unwrap();
            let report = s.lint(crate::invariants::LintOptions::default());
            assert_eq!(
                report.findings.iter().any(|f| f.code == "FLOATING_SHELL"),
                floating,
                "{:?}",
                report.findings
            );
        }
    }

    #[test]
    fn cached_part_persists_across_snapshots_and_unverified_still_checks_self_ix() {
        let mut s = Scene::new();
        s.strict_manifold = true;
        s.add_box("a", 2.0, 2.0, 2.0, Vec3::ZERO).unwrap();
        let entry_ptr = Arc::clone(s.parts.get("a").unwrap());
        assert_eq!(entry_ptr.overlap.get(), Some(&OverlapCheck::Clear));
        assert_eq!(entry_ptr.self_ix.get(), Some(&OverlapCheck::Clear));

        s.checkpoint("v1");
        s.add_box("a", 4.0, 4.0, 4.0, Vec3::ZERO).unwrap();
        assert!(!Arc::ptr_eq(&entry_ptr, s.parts.get("a").unwrap()));
        s.rollback("v1").unwrap();
        assert!(Arc::ptr_eq(&entry_ptr, s.parts.get("a").unwrap()));

        // Simulate an Unverified multi-shell overlap alongside a self-intersecting single shell:
        // observe() must NOT skip self_ix_check() when overlap is Unverified.
        let mut m = primitives::make_box(2.0, 2.0, 2.0, 1);
        let corner = m
            .verts
            .iter()
            .position(|v| v.x > 0.0 && v.y > 0.0 && v.z > 0.0)
            .unwrap();
        m.verts[corner] = Vec3::new(-3.0, -3.0, -0.2);
        let inv = MeshInvariants::compute(&m);
        let entry = Arc::new(CachedPart::new(
            Arc::new(m),
            inv,
            (false, false),
            Some(OverlapCheck::Unverified),
            None,
        ));
        let mut s2 = Scene::new();
        s2.parts.insert("bad".into(), entry);
        let obs = s2.observe(1.0, None);
        assert!(
            !obs.ok,
            "self-intersection must mark ok=false even when overlap is Unverified"
        );
        assert!(
            obs.text.starts_with("ERR [1.00ms]"),
            "obs.text={}",
            obs.text
        );
        assert!(
            obs.warnings.iter().any(|w| w.contains("unverified")),
            "{:?}",
            obs.warnings
        );
        assert!(
            obs.warnings.iter().any(|w| w.contains("self-intersecting")),
            "{:?}",
            obs.warnings
        );
        assert_eq!(
            s2.parts.get("bad").unwrap().self_ix.get(),
            Some(&OverlapCheck::Overlap),
            "self_ix result should be cached after observe()"
        );
    }

    #[test]
    fn linear_operator_invariance_and_scene_lint_hardening() {
        // 1. Negative-determinant Trs::transform_mesh preserves outward winding & positive signed volume
        let base = primitives::make_box(2.0, 3.0, 4.0, 1);
        let refl = Trs {
            translation: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [-1.0, 1.0, 1.0],
        };
        let reflected = refl.transform_mesh(&base);
        let inv_refl = MeshInvariants::compute(&reflected);
        assert!(inv_refl.watertight && inv_refl.consistent_winding);
        assert!((reflected.signed_volume() - 24.0).abs() < 1e-9);

        // 2. Axis-aligned box wall-thickness extraction (zero-direction ray_hits_aabb NaN safety)
        //    and ULP-safe interpolated wall_p01 on <100-face meshes
        let feats = extract_features(&base);
        let wt = feats
            .wall_thickness
            .expect("box should report wall thickness");
        assert!(
            wt.min.is_finite() && (wt.min - 2.0).abs() < 1e-4,
            "wt={wt:?}"
        );
        assert!(wt.p01 >= wt.min && wt.p01 <= wt.median && (wt.median - 3.0).abs() < 1e-4);

        // 3. Micrometer-scale GLB/STL/OBJ import round-trip without weld collapse
        let um_box = primitives::make_box(50.0, 40.0, 30.0, 1);
        let glb =
            crate::export::write_glb_bytes_with_unit(&um_box, true, Unit::Micrometer).unwrap();
        let re_glb = crate::import::read_glb_bytes(&glb).unwrap();
        let inv_glb = MeshInvariants::compute(&re_glb);
        let expected_m3 = 50e-6 * 40e-6 * 30e-6;
        assert!(inv_glb.watertight && ((inv_glb.volume - expected_m3) / expected_m3).abs() < 1e-3);

        let tiny_m = primitives::make_box(5e-5, 4e-5, 3e-5, 1);
        let stl = crate::export::write_stl_binary_bytes(&tiny_m).unwrap();
        let re_stl = crate::import::read_stl_bytes(&stl).unwrap();
        let inv_stl = MeshInvariants::compute(&re_stl);
        assert!(inv_stl.watertight && ((inv_stl.volume - expected_m3) / expected_m3).abs() < 1e-3);

        // 4. Rigid move emits bbox delta in observe().diff
        let mut s = Scene::new();
        s.add_box("b", 2.0, 2.0, 2.0, Vec3::ZERO).unwrap();
        let prev = s.invariants_map();
        s.transform("b", Vec3::new(5.0, 0.0, 0.0), Vec3::ZERO, Vec3::splat(1.0))
            .unwrap();
        let obs = s.observe(0.1, Some(&prev));
        assert!(obs.diff.contains("b: bbox="), "diff={}", obs.diff);

        // 5. Scene::lint catches non-strict SELF_INTERSECTION
        let mut s_self = Scene::new();
        let mut bad_m = primitives::make_box(2.0, 2.0, 2.0, 1);
        let c = bad_m
            .verts
            .iter()
            .position(|v| v.x > 0.0 && v.y > 0.0 && v.z > 0.0)
            .unwrap();
        bad_m.verts[c] = Vec3::new(-3.0, -3.0, -0.2);
        s_self.set_part("self_ix", bad_m).unwrap();
        let rep_self = s_self.lint(crate::invariants::LintOptions::default());
        assert!(rep_self
            .findings
            .iter()
            .any(|f| f.code == "SELF_INTERSECTION"));
    }

    #[test]
    fn checkpoint_rollback_latest_and_fifo_eviction() {
        let mut s = Scene::new();
        assert!(matches!(
            s.rollback_latest(),
            Err(SceneError::NoCheckpoints)
        ));

        s.add_box("p", 1.0, 1.0, 1.0, Vec3::ZERO).unwrap();
        s.checkpoint("before");
        s.add_box("q", 2.0, 2.0, 2.0, Vec3::ZERO).unwrap();
        s.checkpoint("middle");
        s.add_box("r", 3.0, 3.0, 3.0, Vec3::ZERO).unwrap();

        assert_eq!(s.latest_checkpoint_tag(), Some("middle"));
        let tag = s.rollback_latest().unwrap();
        assert_eq!(tag, "middle");
        assert_eq!(s.part_names(), vec!["p".to_string(), "q".to_string()]);

        // Re-saving an existing tag moves it to the most-recent position.
        s.checkpoint("before");
        assert_eq!(s.latest_checkpoint_tag(), Some("before"));

        // Aborted transactions restore checkpoint recency order too.
        let tx = s.begin_transaction();
        s.checkpoint("transient");
        assert_eq!(s.latest_checkpoint_tag(), Some("transient"));
        s.abort_transaction(tx);
        assert_eq!(s.latest_checkpoint_tag(), Some("before"));

        // Eviction drops the oldest saved checkpoint (not alphabetically first).
        let mut s_evict = Scene::new();
        s_evict.add_box("p", 1.0, 1.0, 1.0, Vec3::ZERO).unwrap();
        s_evict.checkpoint("zzz_oldest");
        for i in 0..64 {
            s_evict.checkpoint(&format!("ckpt_{i:02}"));
        }
        assert!(matches!(
            s_evict.rollback("zzz_oldest"),
            Err(SceneError::UnknownCheckpoint(_, _))
        ));
        assert!(s_evict.rollback("ckpt_00").is_ok());
        assert_eq!(s_evict.latest_checkpoint_tag(), Some("ckpt_63"));
    }
}

/// Godot import suffixes that turn a glTF node into a collision shape.
pub const COLLIDER_SUFFIXES: [&str; 4] = ["-colonly", "-convcolonly", "-col", "-convcol"];

/// True for parts named with a Godot collision suffix (`collider()` output).
pub fn is_collider_name(name: &str) -> bool {
    COLLIDER_SUFFIXES.iter().any(|s| name.ends_with(s))
}
