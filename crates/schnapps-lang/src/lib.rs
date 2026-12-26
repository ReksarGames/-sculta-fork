//! schnapps-lang: Parsers and transactional evaluators for Schnapps's modeling languages.
//!
//! - `pipeline` (`Schnapps-Pipe`, default): Declarative pipe notation
//!   (`name = prim(...) | op(...)`) with named keyword arguments and semantic selectors.
//! - `compact` (`Schnapps-DSL`): Positional line-oriented notation
//!   (`new f box 4 2 .4` / `sub f cyl .5 1 @ ...`).

mod bare_expr;
pub mod compact;
mod pipe_expr;
pub mod pipeline;
mod repair;

use schnapps_core::{Observation, Scene, SceneError};
use std::cell::RefCell;
use std::fmt;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

/// One `--budget` row: a top-level assignment that produced a mesh (or a list of meshes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BudgetEntry {
    pub line: usize,
    pub name: String,
    /// Triangles of the assigned mesh (fan count `sum(face_verts - 2)`); a list sums its meshes.
    pub tris: usize,
}

/// One `--budget` boolean row: a `cut`/`add`/`union`/`intersect` (or list union) and its
/// triangles before and after, so a blown-up budget points at the boolean that caused it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoolBudgetEntry {
    pub line: usize,
    pub op: String,
    /// Assignment being evaluated (`result` outside one).
    pub target: String,
    /// Triangles of the mesh the op is applied to.
    pub input: usize,
    /// Triangles of all tool meshes, counting every `at=[...]` placement.
    pub tools: usize,
    pub result: usize,
}

/// Everything `with_budget` recorded.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Budget {
    pub assignments: Vec<BudgetEntry>,
    pub booleans: Vec<BoolBudgetEntry>,
}

thread_local! {
    // `None` when not recording, so the evaluator pays one TLS read per assignment.
    static BUDGET: RefCell<Option<Budget>> = const { RefCell::new(None) };
}

/// Run `f` (an eval) while recording the triangle count of every Pipe-dialect assignment,
/// named parts and `_`-prefixed locals alike, and of every boolean, in statement order.
pub fn with_budget<T>(f: impl FnOnce() -> T) -> (T, Budget) {
    let prev = BUDGET.with(|b| b.replace(Some(Budget::default())));
    let out = f();
    let rows = BUDGET.with(|b| b.replace(prev)).unwrap_or_default();
    (out, rows)
}

pub(crate) fn budget_recording() -> bool {
    BUDGET.with(|b| b.borrow().is_some())
}

pub(crate) fn budget_push(line: usize, name: &str, tris: usize) {
    BUDGET.with(|b| {
        if let Some(rows) = b.borrow_mut().as_mut() {
            rows.assignments.push(BudgetEntry {
                line,
                name: name.to_string(),
                tris,
            });
        }
    });
}

pub(crate) fn budget_push_bool(entry: BoolBudgetEntry) {
    BUDGET.with(|b| {
        if let Some(rows) = b.borrow_mut().as_mut() {
            rows.booleans.push(entry);
        }
    });
}

/// Typed error returned by `eval_script_typed`, eliminating string-sniffing at CLI/server boundaries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LangError {
    InvariantViolation {
        context: String,
        part: String,
        reason: String,
    },
    Message(String),
}

impl LangError {
    pub fn from_scene(context: impl Into<String>, err: SceneError) -> Self {
        let context = context.into();
        match err {
            SceneError::InvariantViolation { part, reason } => Self::InvariantViolation {
                context,
                part,
                reason,
            },
            other => Self::Message(format!("{context}: {other}")),
        }
    }

    pub fn is_invariant_violation(&self) -> bool {
        matches!(self, Self::InvariantViolation { .. })
    }
}

impl fmt::Display for LangError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvariantViolation {
                context,
                part,
                reason,
            } => write!(
                f,
                "{context}: invariant violation on '{part}': {reason} (auto-rolled back)"
            ),
            Self::Message(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for LangError {}

impl From<String> for LangError {
    fn from(s: String) -> Self {
        Self::Message(s)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dialect {
    Pipe,
    Compact,
}

impl Dialect {
    pub fn parse_name(s: &str) -> Result<Self, String> {
        match s.to_lowercase().as_str() {
            "pipe" | "schnapps-pipe" | "a" | "default" => Ok(Self::Pipe),
            "compact" | "dsl" | "schnapps-dsl" | "b" => Ok(Self::Compact),
            _ => Err(format!("unknown dialect '{s}' (use 'pipe' or 'compact')")),
        }
    }
}

/// Evaluate a script in the chosen dialect against a Scene, returning a compact Observation.
/// On any error, the Scene is automatically rolled back to its pre-eval state (transactional!).
pub fn eval_script(scene: &mut Scene, dialect: Dialect, src: &str) -> Result<Observation, String> {
    eval_script_typed(scene, dialect, src).map_err(|e| e.to_string())
}

/// Typed variant of [`eval_script`] returning [`LangError`] so callers can distinguish
/// strict invariant violations without substring sniffing.
pub fn eval_script_typed(
    scene: &mut Scene,
    dialect: Dialect,
    src: &str,
) -> Result<Observation, LangError> {
    eval_script_with_unit_typed(scene, dialect, src, None)
}

/// Apply an optional starting unit inside the same undo/rollback boundary as the script.
pub fn eval_script_with_unit(
    scene: &mut Scene,
    dialect: Dialect,
    src: &str,
    unit: Option<schnapps_core::Unit>,
) -> Result<Observation, String> {
    eval_script_with_unit_typed(scene, dialect, src, unit).map_err(|e| e.to_string())
}

/// Typed variant of [`eval_script_with_unit`] using `Scene::with_transaction`.
///
/// When a Schnapps-Pipe script fails, the error gains a verified `; fix: <corrected line>`
/// (see `repair`). Scripts that evaluate today are unaffected: repair runs only on failure.
pub fn eval_script_with_unit_typed(
    scene: &mut Scene,
    dialect: Dialect,
    src: &str,
    unit: Option<schnapps_core::Unit>,
) -> Result<Observation, LangError> {
    // Ignore a single UTF-8 BOM at the start of either dialect.
    let src = src.strip_prefix('\u{feff}').unwrap_or(src);
    match eval_script_core(scene, dialect, src, unit) {
        Err(LangError::Message(msg)) if dialect == Dialect::Pipe => {
            // The failed transaction already rolled `scene` back to its pre-eval state.
            // Disable filesystem imports on the scratch copy so speculative hint verification
            // can never read local files that the failing script never reached (#902).
            let mut base = scene.clone();
            base.allow_fs_import = false;
            #[cfg(not(target_arch = "wasm32"))]
            let started = Instant::now();
            Err(LangError::Message(repair::annotate(src, msg, |patched| {
                // Verification re-runs the script; heavy scripts keep the plain error.
                #[cfg(not(target_arch = "wasm32"))]
                if started.elapsed() > REPAIR_TIME_BUDGET {
                    return Err("repair budget spent".to_string());
                }
                let mut scratch = base.clone();
                eval_script_core(&mut scratch, dialect, patched, unit)
                    .map(|_| ())
                    .map_err(|e| e.to_string())
            })))
        }
        other => other,
    }
}

/// Wall-clock cap on verifying fixes for one failed eval.
#[cfg(not(target_arch = "wasm32"))]
const REPAIR_TIME_BUDGET: std::time::Duration = std::time::Duration::from_millis(400);

fn eval_script_core(
    scene: &mut Scene,
    dialect: Dialect,
    src: &str,
    unit: Option<schnapps_core::Unit>,
) -> Result<Observation, LangError> {
    #[cfg(not(target_arch = "wasm32"))]
    let t0 = Instant::now();
    let (_, prev) = scene.with_transaction_observe(|sc| {
        if let Some(unit) = unit {
            sc.unit = unit;
        }
        sc.require_unperturbed_session()
            .map_err(|e| LangError::from_scene("eval", e))?;
        sc.take_notes();
        sc.take_warnings();
        sc.subsurf_seam_warnings.clear();
        let (_, events) = schnapps_core::boolean::with_tool_nudge_report(|| match dialect {
            Dialect::Pipe => pipeline::eval_pipe_inner(sc, src),
            Dialect::Compact => compact::eval_compact_inner(sc, src).map_err(|e| {
                if is_invariant_violation_err(&e) {
                    LangError::InvariantViolation {
                        context: String::new(),
                        part: String::new(),
                        reason: e,
                    }
                } else {
                    LangError::Message(e)
                }
            }),
        })?;
        sc.accept_boolean_nudges("eval: nested Boolean", "scene", &events)
            .map_err(|e| LangError::from_scene("eval", e))?;
        Ok::<(), LangError>(())
    })?;
    #[cfg(not(target_arch = "wasm32"))]
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    #[cfg(target_arch = "wasm32")]
    let ms = 0.0;
    let obs = scene.observe_with_pre_snapshot(ms, &prev);
    scene.take_notes();
    scene.take_warnings();
    Ok(obs)
}

/// Returns true when an `eval_script` error string originated from a strict manifold/invariant
/// violation (`SceneError::InvariantViolation`), so CLIs can exit with the documented code `3`.
pub fn is_invariant_violation_err(err: &str) -> bool {
    err.contains("invariant violation on '")
}

/// Formal GBNF grammar for zero-syntax-error constrained decoding (llama.cpp / XGrammar / vLLM).
pub const SPEC_PIPE_GBNF: &str = include_str!("../../../grammar/schnapps_pipe.gbnf");

/// Concise reference for Schnapps-Pipe (~485 o200k tokens).
/// Keeps core MCP tool schemas strictly under 800 tokens; advanced topics load on demand via `spec_topic`.
pub const SPEC_PIPE: &str = r#"Schnapps-Pipe (Z-up, watertight, default m; scalars persist; # comment, // floor-div):
name = expr | op (a line starting with | + -, or after one ending in an operator, continues; include("kit.schnapps") runs a file; _tmp local; del("name"); def f(a=1)=expr; [e for i in range(n) if c], [e for i in xs], [e for (x,z) in pairs], nested [e for i in range(3) for j in range(i)], range(a,b,step); xs[i], p[-1] index lists/tuples; arc(cx,cy,r,a0,a1,segs=16,z=) -> (x,y[,z]) pts, deg, ends incl. (a mesh list pipes as its union; [..]+[..]; add/cut/union([..])); len(list or string), sum(numbers); math +-*/ // % pow(a,b) sqrt exp min max clamp(x,lo,hi) floor ceil round abs sin cos tan asin acos atan atan2 pi; deg = pi/180 (sin(30*deg)), deg(x)/rad(x) convert; a if c else b (only the chosen branch runs, so macros may recurse), == != < <= > >= (chains 0<x<1; == on strings), and or not (short-circuit); + joins strings and numbers ("tile_"+i); last exports; pass --scene (CLI) or scene=true (MCP) to export/render ALL parts).
Prims (at=(x,y,z)|[...], z0=Z, rot=(rx,ry,rz)):
box(sx,sy,sz) cyl(r,h,segs=32,axis=z) [6:k*60deg] cone(r0,r1,h,segs=32) sphere(r,segs=32,rings=) icosphere(r,subdiv=1) torus(R,r,segs=32,rings=) pipe(ro,ri,h,segs=32) [cone, torus, pipe take axis= too; cone(axis=y) has r0 at +Y]
revolve([(r,z),...],segs=32,axis=z,closed=) [open ends run to the axis; closed=true: a ring] extrude2d([(x,y),...],z0,z1,holes=,plane="xy"|"xz"|"yz") [xz: points (x,z), extruded y0..y1; yz: points (y,z), along x] loft([(z,[(x,y),...]),...],t=0) sheet([[(x,y,z),...],...],t=0.02,closed=false) [first/last row of one repeated point = pole] gear(z,m=,h=,bore=)
knurl(r,h,n=24,pattern="diamond"|"ribs"|"rings",depth=,flat=0.4,axis=z) grip or ribbed knob, knurl(size=(w,l),t=,n=) ribbed plate [r, t over the crests] web(curve_a,curve_b,t,holes=[(along,across,r)]) sheet between two 3D curves
arc_tube(center=,rx=,rz=,start=-90,end=90,r=,segs=16,rings=12) tube([(x,y,z),...],r=,segs=12,smooth=N,bend=) [r=[..] per point; segs=around, N spline pts/segment; bend= elbow radius] thread(r0,r1,pitch,turns,segs=28) text3d("T",height=,depth=)
cyl/pipe/cone are centred on their height — use z0= to stand them on Z
Ops (| or op(m,...); add/cut take at=):
add(b,at=) cut(b,at=) intersect(b) mirror(x|y|z,union=true) [keeps original + world-plane copy; union=false: copy only] array(n,step) radial(n,r=,axis=z) along(path,n=|step=,up=,twist=) [copies along 3D points or a 2D profile, +X forward; twist=90 = chain] groove(path,w=,d=,shape="v"|"flat"|"round") [cut along a path on the surface] shell(t,open_top=true) subsurf(levels=1,crease=false)
bevel(edges,w,segs=1) [vertical|top_rim|bottom_rim|outer_rim|sharp|seam|between(a,b)|all] extrude(faces,d) inset(faces,amt,depth=0) [top|bottom|sides|all]
  weighted bevel([(edges,w),(edges,w),...],segs=) one width per edge group, one pass; tight corners clamp alone (any bevel)
  nudge(region,(dx,dy,dz),falloff=0,curve="smooth"|"linear",r=) move a region's vertices; falloff = soft (proportional) edit radius; region = box((..),(..)) (verts inside) | facing/"mat:NAME" (verts of those faces) | point (x,y,z) within r
  join(b|[b,..],weld=0) glue parts into one mesh without a boolean (keeps materials, UVs, COLOR_0; overlap allowed, volume counts it twice); weld=tol merges touching verts and drops matching contact faces (only when they match one to one)
  regions: box((x0,y0,z0),(x1,y1,z1)) facing((x,y,z),deg=5 [flat faces; 30 also takes rounded bevel strips]) "mat:NAME"; [a,b] = a AND b (edges: box = both ends inside; facing/mat = edges of those faces); mat("New",faces="mat:Old") remaps
move(x,y,z) rot(rx,ry,rz,about=,to=(nx,ny,nz)) [to=: then turns +Z (from=) onto that direction, e.g. a slope normal] scale(sx,sy,sz,about=) [about=(x,y,z)|"center"|"base" of this mesh; default origin] align(x|y|z,min|center|max,val) on(base) align_z0(z) conform(target,offset=0,dir=,max_edge=) [shrinkwrap: lay a flat-built plate/hex cells onto target keeping thickness; dir= projects along it, else nearest surface; max_edge= cuts the part so it can bend]
mat(name,color=(r,g,b[,a]),metallic=0,roughness=0.5,alpha=1,emissive=(r,g,b),transmission=0,double_sided=false,texture="a.png",embed=true) [PNG/JPEG embedded as baseColorTexture; color defaults to white; embed=false references the file by uri relative to the written .glb; relative paths (texture=, load()) resolve next to the script file; booleans keep UVs and COLOR_0; textured faces left without UVs get uvbox() + a warning] color(r,g,b[,a]) smooth(angle=35) flat() group(path) parent(part) inst(p,at=,rot=,group=) units("mm") [m|cm|mm|um|in|ft] axes("y_up") [first line: coords as glTF/Godot, +Y up, front +Z; views, refimage, export, load follow; op axis names stay literal: cyl(axis=y), align(y,min,0), pivot base = min Y; a def keeps the axes() of its own file] clearance(a,b) section(part,z) features(part)
UV (fast, any faces= region): uvbox(scale=1,offset=,faces=) [cube projection by face normal] uvplanar(axis=z|-y|..,scale=1,offset=(0,0),faces=) uvrect(u0,v0,u1,v1,faces=,axis=) [fit selection into atlas cell; image space, top-left origin, face top -> v0]; uv = coord*scale (model units); TANGENT auto
  slices: xs[1:3] xs[:-1] xs[4:] xs[::2] xs[::-1] (Python: bounds clamp, negative step reverses)
  mat("Name") with only a name (+faces=) reuses mat("Name", ...) defined with arguments, also on a line of its own, before or after; none -> default grey + warning
  uvrect: faces= defaults to all; without axis= each normal group (as uvbox picks per face) fills the cell, so box sides / both plate faces map the whole cell; axis= = one projection
Godot: collider(part|"Part"|"InstSet","convex" [hull]|"box"|"trimesh",only=true,faces=N [max triangles: 500 convex, 2000 trimesh]) adds node part_col-convcolonly|-colonly (same group+pivot, child of the part if an anim() moves it; inst() set: one per copy, call after parent(); only=false renames part to part-col|-convcol); rename(part|mesh,"New") [a mesh becomes a part: [rename(_s | move(i,0,0),"Sock_"+i) for i in range(3)]]; occluder(part|mesh|[meshes],name=) bake-only geometry: casts AO in bake_ao/bake_ao_tex, never exported, rendered or refined (a part moves out of the scene; del(name) removes it); load(path,parts=true[,frames=true]) keeps node names, groups, origins as pivots, materials
Nodes: empty("ScreenAnchor",at=,rot=,parent="Part"|"group/path") a node without a mesh (scene .glb)
Reference: refimage("sheet.png",view=left|right|front|back|top|bottom,crop=(x,y,w,h) px,size=(w_m,h_m) [one may be 0] | scale=px_per_m,center=(x,y,z),opacity=0.5,behind=true,rot=0 [deg CCW in view],flip=false) viewport-only traced image plane facing that ortho view (default centre: model bbox centre on that view's side); one per view; drawn by `schnapps render`, never exported/baked/linted; --no-ref hides
Animation: anim("open",length=1.2,loop=false) | turn("Lid",axis=x,keys=[(s,deg[,ease]),...],ease="linear"|"in"|"out"|"in_out"|"overshoot"|"settle"|"shake") | slide("Latch",dir=(1,0,0),keys=[(s,dist),...]) | follow("Rail","Drawer",0.5) | aim("Cylinder",at="Rod") | hide("LampOff",0.5) | show("LampOn",0.5) | mark("release",0.2); Cable = tube(...) | flex("Body","Lever") bends between two parts, a spring flex("Body","Button",axis=z); clips move whole parts and group() paths from their rest pose, turn = about the pivot(...) or group pivot=, parent() children follow; scene .glb only (topic: anim)
Limits: 4096 stmts, 200k faces/part, 512 range/at/batch, 8192 comp, 16/16384 macro, 256 array (64 overlap); inst() for copies.
Topics (inspect): deform(solidify,deform,smooth_add/cut) curves(bezier,nurbs,sweep,rect2d/fillet2d/cut2d,perforate2d,along,groove,web,knurl) uv(unwrap,tangents,decimate,vcolor,bake_ao,bake_wear,bake_ao_tex,bake_normal) remesh(remesh,repair,bisect,load) scene(group,parent,inst,decal_anchor,assert,swing_clear) organic(blob,noise,vcolor by=) anim(anim,turn,slide,follow,aim,show,hide,mark) stdlib(cbore,heatset,snap,gusset,hinge,d_shaft,oring) limits"#;

/// Compact 1-line usage signature for progressive-topic ops, attached inline on errors to save an `inspect(topic=...)` turn.
pub fn op_usage_hint(name: &str) -> Option<&'static str> {
    match name {
        "solidify" => Some("solidify(t, offset=-1.0, open_top=false)"),
        "deform" => Some("deform(\"bend\"|\"twist\"|\"taper\"|\"shear\", axis=x|y|z, angle=45, factor=0.5, dir=x|y|z, subdivs=0|max_edge=) | deform(\"curve\", path=[(x,y,z),...], axis=x|y|z) | deform(\"lattice\", corners=[8 pts], max_edge=0|subdivs=)"),
        "bezier" => Some("bezier([(x,y,z),...], segs=24)"),
        "nurbs" | "bspline" => Some("nurbs([(x,y,z),...], degree=3, segs=32, weights=)"),
        "sweep" => Some("sweep(profile2d, path3d, scale_end=1.0, scales=, cap=\"flat\"|\"round\"|\"round_tip\", twist=0.0, closed=false, up=(x,y,z), frame=\"rmf\"|\"up\", roll=0)"),
        "conform" | "shrinkwrap" => Some("conform(target, offset=0, dir=(x,y,z), max_edge=0)"),
        "unwrap" | "uv" => Some("unwrap(angle=45, margin=0.01)"),
        "uvbox" => Some("uvbox(scale=1.0, offset=(0,0), faces=)"),
        "uvplanar" => Some("uvplanar(axis=z|x|y|-x|-y|-z, scale=1.0, offset=(0,0), faces=)"),
        "uvrect" => Some("uvrect(u0, v0, u1, v1, faces=, axis=auto)  # image space, top-left origin"),
        "tangents" => Some("tangents(mode=\"mikk\"|\"radial\", origin=(x,y,z), axis=z)"),
        "decal_anchor" | "anchor" => Some("decal_anchor(name, size=(w,h[,d]), at=(x,y,z), normal=(0,0,1), up=(0,1,0), mode=)"),
        "vcolor" | "bake_color" => Some("vcolor(color=(r,g,b), low=, high=, ramp=[(pos,(r,g,b)),...], axis=z, sun=(x,y,z), shadow=, ambient=0.35, steps=0, ao=0, faces=, multiply=false, by=\"noise\"|\"cavity\"|\"near\", colors=[..], range=(lo,hi), scale=, seed=, at=, r=)"),
        "blob" => Some("blob([(x,y,z,r) | (x,y,z,rx,ry,rz) | (x0,y0,z0,x1,y1,z1,r) | (x0,y0,z0,r0,x1,y1,z1,r1), ...], k=0.02, res=, tris=, noise=(amp,scale,seed), pits=[(x,y,z,r)], honey=[(x,y,z,r,depth,cell)], on=part, gap=0, seed=0)"),
        "noise" => Some("| noise(amp, scale=0.05, seed=0) on a mesh; noise(x, y=0, z=0, seed=0) as a number"),
        "bake_ao" => Some("bake_ao(samples=32, dist=0.25, strength=1, max_edge=0, tol=0.04, budget=50000, see_through=false, skip=[\"Part\"])"),
        "bake_wear" => Some("bake_wear(edge=3, cavity=0.02, samples=16, width=0.02, show=false, skip=[\"Part\"])"),
        "bake_ao_tex" => Some("bake_ao_tex(size=1024, margin=4, samples=32, dist=0.25, strength=1, wear=true, edge=3, cavity=0.02, wear_samples=16, width=0.02, see_through=false)"),
        "bake_normal" => Some("bake_normal(from=\"High\", to=\"Low\", size=1024, margin=4, cage=0.01, uv=\"auto\"|1)"),
        "anim" => Some("anim(\"open\", length=1.2, loop=false) | turn(...) | slide(...) | mark(...)"),
        "turn" => Some("turn(\"Lid\", axis=x|\"-x\"|(x,y,z), keys=[(seconds, degrees[, ease]), ...], ease=\"linear\"|\"in\"|\"out\"|\"in_out\"|\"overshoot\"|\"settle\"|\"shake\")"),
        "slide" => Some("slide(\"Latch\", dir=x|\"-x\"|(x,y,z), keys=[(seconds, distance[, ease]), ...], ease=\"linear\"|\"in\"|\"out\"|\"in_out\"|\"overshoot\"|\"settle\"|\"shake\")"),
        "follow" => Some("follow(\"Rail\", \"Drawer\", 0.5) or follow(\"Needle\", \"Wheel\", ratio, axis=x|dir=x)"),
        "aim" => Some("aim(\"Cylinder\", at=\"Rod\")"),
        "show" | "hide" => Some("show(\"LampOn\", seconds) | hide(\"LampOff\", seconds)"),
        "mark" => Some("mark(\"release\", seconds)"),
        "decimate" | "lod" => Some("decimate(ratio=0.5, faces=)"),
        "remesh" => Some("remesh(voxel_size=0.0)"),
        "repair" => Some("repair(weld_tol=0.0, fill_holes=true, fix_winding=true)"),
        "smooth_add" | "sadd" => Some("smooth_add(other, r, voxel_size=0.0, at=)"),
        "smooth_cut" | "scut" => Some("smooth_cut(other, r, voxel_size=0.0, at=)"),
        "smooth_intersect" | "sintersect" => Some("smooth_intersect(other, r, voxel_size=0.0, at=)"),
        "rect2d" => Some("rect2d(w, h, at=(0,0), r=0, segs=8)"),
        "circle2d" => Some("circle2d(r, at=(0,0), segs=32)"),
        "ellipse2d" => Some("ellipse2d(rx, ry, at=(0,0), segs=32)"),
        "slot2d" => Some("slot2d(length, width, at=(0,0), segs=16)"),
        "regpoly2d" => Some("regpoly2d(n, r, at=(0,0), rot=0)"),
        "fillet2d" => Some("fillet2d(r, segs=6)"),
        "chamfer2d" => Some("chamfer2d(d)"),
        "offset2d" => Some("offset2d(d, join=\"miter\"|\"round\", segs=6)"),
        "union2d" | "cut2d" | "intersect2d" => Some("cut2d(other_2d_profile)"),
        "perforate2d" => Some("rect2d(w, h) | perforate2d(r | 2d_shape, pitch | (px,py), margin=pitch-2r, stagger=true, segs=6, only=false) | extrude2d(z0, z1)"),
        "knurl" => Some("knurl(r, h, n=24, pattern=\"diamond\"|\"ribs\"|\"rings\", depth=, flat=0.4, segs=32, axis=z) | knurl(size=(w,l), t=, n=24, pattern=)"),
        "web" => Some("web([(x,y,z),...], [(x,y,z),...], t, segs=16, holes=[(along 0..1, across 0..1, radius), ...], hole_segs=16)"),
        "along" => Some("part | along(path, n=12 | step=0.05, closed=, up=(x,y,z), twist=0, plane=\"xy\")"),
        "groove" => Some("part | groove(path, w=0.004, d=0.002, shape=\"v\"|\"flat\"|\"round\", closed=, dir=, plane=\"xy\"|\"xz\"|\"yz\")"),
        "swing_clear" => Some("swing_clear(moving, obstacle, origin=(0,0,0), axis=z, deg=90, steps=24, tol=0)"),
        "slide_clear" => Some("slide_clear(moving, obstacle, dir=x, dist=1.0, steps=24, tol=0)"),
        "grounded" => Some("grounded(part, z=0, tol=1e-4)"),
        "connected" => Some("connected([part], tol=1e-4)"),
        "bisect" => Some("bisect(normal=(0,0,1), offset=0.0, clear_inner=false)"),
        "load_scene" => Some("load_scene(\"path.glb\", yup=, frames=)"),
        "load_solid" => Some("load_solid(\"path.glb\", yup=)"),
        "load" | "import" => Some("load(\"path.glb|obj|stl\", yup=, parts=false, frames=false, union=false)"),
        "intent" => Some("intent(\"seated\"|\"reveal\"|\"display\"|\"sheet\")"),
                "scatter" => Some("scatter(part, count, seed=0, faces=)"),
        "group" => Some("group(\"parent/child\") or group(\"parent/child\", [\"a\", \"b\"])"),
        "empty" => Some("empty(\"ScreenAnchor\", at=(x,y,z), rot=(rx,ry,rz), parent=\"Body\")"),
        "parent" => Some("part = expr | parent(\"Body\") or parent(\"Child\", \"Body\")"),
        "flex" => Some("part = expr | flex(\"Body\", \"Lever\") ties its two ends; a spring: | flex(\"Body\", \"Button\", axis=z)"),
        "inst" | "instance" => Some("inst(proto, at=[(x,y,z),...], rot=[(rx,ry,rz),...], scale=, group=, name=)"),
        _ => None,
    }
}

/// Progressive on-demand domain specs (loaded only when requested).
pub fn spec_topic(topic: &str) -> Result<&'static str, String> {
    match topic.trim().to_lowercase().as_str() {
        "deform" => Ok(
            "Schnapps-Pipe // Deform, Solidify & Smooth SDF Blending:\n\
             - `solidify(t, offset=-1.0, open_top=false)` — true vertex-normal offset shell (safe on concave/curved shapes)\n\
             - `deform(\"bend\"|\"twist\"|\"taper\", axis=x|y|z, angle=45, factor=0.5, subdivs=0)` — cuts the mesh into slabs along axis, then deforms. `subdivs=N` = exactly N slabs (1 = no cuts, max 64), `max_edge=L` = ceil(length/L) slabs, default ~10° per slab (taper 8); the note reports tris before -> after\n\
             - `deform(\"shear\", axis=z, factor=0.5 | angle=15, dir=x|-x|y|-y|z|-z, subdivs=0)` — volume-preserving affine slant/lean anchored at min(axis)\n\
             - `deform(\"curve\", path=[(x,y,z),...], axis=x|y|z)` — parallel-transport curve warp (accepts `bezier()`/`nurbs()`)\n\
             - `deform(\"lattice\", corners=[8 Vec3 points in (x,y,z) bit order: 000,100,010,110,001,101,011,111])` — trilinear 3D FFD cage; moves vertices only (tris unchanged; the note warns when long edges bow off a non-affine cage), `max_edge=L` (or `subdivs=N` = longest side / N) first splits edges longer than L\n\
             - `deform(\"noise\", amount=0.2, scale=1.0, octaves=4, seed=0)` — deterministic fBM normal displacement (accepts `amp=` alias); pair with `noise(x, y=0, z=0, seed=0)` in expressions and `scatter(part, count, seed=0, faces=)` for terrain/rock scatter\n\
             - `smooth_add(other, r, voxel_size=0)` (`sadd`), `smooth_cut(other, r, voxel_size=0)` (`scut`), `smooth_intersect(other, r, voxel_size=0)` (`sintersect`) — C¹ polynomial SDF smooth-filleted booleans (guaranteed WT=ok NM=0 B=0; preserves materials)"
        ),
        "curves" => Ok(
            "Schnapps-Pipe // 2D Sketching, 2D Booleans & Curves:\n\
             - 2D primitives (return CCW loop): `rect2d(w, h, at=(0,0), r=0, segs=8)`, `circle2d(r, at=(0,0), segs=32)`, `ellipse2d(rx, ry, at=(0,0), segs=32)`, `slot2d(length, width, at=(0,0), segs=16)`, `regpoly2d(n, r, at=(0,0), rot=0)`\n\
             - 2D ops (pipeable or functional): `fillet2d(r, segs=6)`, `chamfer2d(d)`, `offset2d(d, join=\"miter\"|\"round\", segs=6)`, `union2d(b)`, `cut2d(b)`, `intersect2d(b)` — e.g. `rect2d(60, 40) | fillet2d(6) | cut2d(slot2d(20, 8)) | extrude2d(0, 5)`\n\
             - `perforate2d(r | shape, pitch | (px,py), margin=, stagger=true, segs=6, only=false)` — a grille or vent sheet without booleans: `rect2d(0.4,0.3,r=0.03) | perforate2d(0.004, 0.018) | extrude2d(0,0.003)`; the hole is a radius (hexagon by default, 24 tris each) or a 2D shape about the origin (`slot2d(0.04,0.006)`); whole holes only, `margin` from the outline (default: the bridge between two holes), centred, max 512. `only=true` returns just the holes, one tool for a finished panel: `panel | cut(circle2d(0.1) | perforate2d(0.004,0.012,only=true) | extrude2d(-1,1))`\n\
             - `knurl(r, h, n=24, pattern=\"diamond\"|\"ribs\"|\"rings\", depth=, flat=0.4, segs=32, axis=z)` — grip, ribbed knob or rings in one closed mesh, no booleans; `knurl(size=(w,l), t=, n=, pattern=)` = plate with the texture on +Z. `r`, `t` are over the crests, the texture sinks to its floor at the ends, `n` = diamonds or ribs around (across), rings along; `flat` = share of the crest (0 = sharp V); depth defaults to 1/4 of a period. Faces are tagged `knurl`. Too many triangles: lower `n` first (diamond grows with its square)\n\
             - `web(a, b, t, segs=16, holes=[(along, across, r), ...], hole_segs=16)` — curved web or gusset sheet between two 3D curves (point lists, `arc`, `bezier`), matched by length; hole places are 0..1 along the curves and from a to b, radii in model units\n\
             - `part | along(path, n= | step=, closed=, up=, twist=0, plane=\"xy\")` — copies at even distances by length, each copy's +X along the path and +Z toward `up` (default: up, or the plane normal of a closed path): bolts on a rim `cyl(0.008,0.01) | along(circle2d(0.1), n=12)`, a chain `link | along(points, step=0.06, twist=90)`. A 2D profile is a closed path in `plane`; `step` is rounded to fill the path. Copies that cross are united\n\
             - `part | groove(path, w=, d=, shape=\"v\"|\"flat\"|\"round\", closed=, dir=, plane=)` — groove along a path laid on the surface, following its curvature: 3D points go to the nearest surface point (or along `dir`), a 2D profile is projected onto the part from above (`plane=\"xz\"`: from +Y, `\"yz\"`: from +X). One groove stays on one smooth face: at a sharp edge end it and start another\n\
             - `bezier([(x,y,z),...], segs=24)` -> returns 3D path list for `tube()`, `sweep()`, `deform(\"curve\")`\n\
             - `nurbs([(x,y,z),...], degree=3, segs=32, weights=)` -> clamped Cox-de Boor NURBS 3D path\n\
             - `extrude2d(profile_or_region, z0, z1, holes=[[(x,y),...], ...])` -> watertight extrusion with automatic multi-loop hole/island nesting\n\
             - `sweep(profile2d, path3d, scale_end=1.0, scales=, cap=\"flat\"|\"round\"|\"round_tip\", twist=0.0, closed=false, up=)` -> tapered/twisted 3D rail sweep (`scale_end=0` or PCHIP `scales=[...]` forms watertight apex; `up=(0,0,1)` keeps upright); frames are rotation-minimizing (no flips). `up=(x,y,z)`: profile +y starts toward up; `frame=\"up\"` keeps it toward up on every segment (a flat strip stays level on a 3D path); `roll=deg` turns the profile about the path"
        ),
        "uv" | "normals" => Ok(
            "Schnapps-Pipe // Smooth Normals, Tangents & LSCM UVs:\n\
             - `smooth(angle=35, weighted=true)` / `flat()` — auto-smooth & area/angle-weighted normals in GLB\n\
             - Bare `smooth(50)` or bare `flat()` (no part) changes the default for every part that never calls `smooth()`/`flat()`\n\
             - `unwrap(angle=45, margin=0.01)` — pure-Rust LSCM conformal UV unwrap + MaxRects atlas pack into [0,1]^2 (auto-emits MikkTSpace glTF `TANGENT`)\n\
             - `uvbox(scale=1, offset=(0,0), faces=)` — Blender-style cube projection by face normal, unmirrored on every side, linear time (50k faces in milliseconds); `uv = coord*scale + offset`\n\
             - `uvplanar(axis=z, scale=1, offset=(0,0), faces=)` — one planar projection (`x|y|z|-x|-y|-z`, seen from that side)\n\
             - `uvrect(u0,v0,u1,v1, faces=, axis=)` — fit the selection's planar projection into one atlas cell (image coords, top-left origin; the selection's top edge goes to `v0`); use with `mat(..., texture=\"atlas.png\")` for labels/stickers\n\
             - `tangents(mode=\"mikk\"|\"radial\", origin=, axis=)` — emit glTF `TANGENT` (`VEC4`); `\"radial\"` infers revolution axis for spun-metal anisotropy\n\
             - `vcolor(color=, low=, high=, ramp=[(pos, color), ...], axis=z, sun=, shadow=, ambient=0.35, steps=0, ao=0, faces=, multiply=false)` — bake per-corner vertex colors (model-unit height ramps, gradients, directional/toon ramps, base/underside AO) exported as glTF 2.0 `COLOR_0`\n\
             - Bare `bake_ao(samples=32, dist=0.25, strength=1)` — ray-traced AO over ALL parts (parts occlude each other, instances occlude), multiplied into `COLOR_0.rgb` (linear); deterministic. AO is per vertex: `max_edge=0.05` first splits edges longer than that where AO varies > `tol` (0 = all long edges), `budget` caps the added triangles (stops early once AO error < `tol` everywhere); the note lists triangles per part and whether it converged; stops dark wedges on big faces. `see_through=true`: glass (alpha < 1 or transmission) casts no shade; also in `bake_ao_tex`. `skip=[\"Glass\"]` (also in `bake_wear`) leaves parts unpainted and unrefined, they still shade the others. Neighbour context for the bake: `occluder(mesh)` (not refined, not exported)\n\
             - Bare `bake_wear(edge=3, cavity=0.02, samples=16, width=0.02)` — edge-wear mask in `COLOR_0.a`: 0.5 flat, ->1 convex edges, ->0 concave edges and part-contact cavities within `cavity` m; faces wider than `width` fade to 0.5. `show=true` (preview only) writes it to RGB instead. Godot reads it as `COLOR.a` in a shader\n\
             - Bare `bake_ao_tex(size=1024, margin=4, samples=32, dist=0.25, strength=1, wear=true, edge=3, cavity=0.02, wear_samples=16, width=0.02)` — texture bake for big props: auto lightmap-style `uv2` (`TEXCOORD_1`; box charts, shelf-packed, one atlas for all parts) + per-texel AO as glTF `occlusionTexture` (`texCoord: 1`, embedded PNG, on every material); scene `.glb` export also writes `<stem>_ao.png` and `<stem>_wear.png` (wear mask, same uv2, 0.5 flat / 1 convex edge within `width` / 0 crease or cavity). Call last (after `bake_ao`); writes TEXCOORD_0 too (glTF needs it); `inst()` copies occlude but are not baked\n\
             - `bake_normal(from=\"High\", to=\"Low\", size=1024, margin=4, cage=0.01, uv=\"auto\")` — tangent-space normal map of a detailed high part (rivets, seams, grooves) onto a medium-poly low part, like Blender \"Selected to Active\": rays start `cage` m above the low surface and look `2*cage` down; glTF `normalTexture` (OpenGL +Y, embedded PNG, `TEXCOORD_0` + exported `TANGENT`) on every low material, scene `.glb` export also writes `<stem>_normal.png`. `uv=\"auto\"` writes a generated box-chart atlas as UV1 (replaces tiled UVs); `uv=1` keeps the part's own 0..1 UV1 (`unwrap()` first). `from`/`to` take a name or a list; the high parts leave the scene (bake-only, never exported). Model the high as low + detail parts (`add`/`cut`) within `cage` of the low; detail needs sloped sides (bevels, V-grooves: vertical walls bake flat) and a low `smooth()` angle on the high (smoothing averages bevels away)\n\
             - All bake the parts as they are at that line: call them last, after all geometry, every `anim()` and `vcolor` (a later `vcolor` overwrites). Parts that a clip moves apart do not shade or dirty each other, so a rail or stem slides out clean; parts that move together do. Contact shade a clip would drop: bake before `anim()` (warns), or keep a still copy as `occluder()`, which shades only what never moves. Per-vertex: big faces need vertices (bevels/segments) to show detail\n\
             - `decimate(ratio=0.5, faces=)` — Link-Condition QEM LOD reduction keeping WT=ok NM=0"
        ),
        "organic" => Ok(
            "Schnapps-Pipe // Organic growth (biomass, flesh, tumours, roots):\n\
             - `blob([...], k=0.02, res=, tris=)` — smooth union of SDF items, world coords: `(x,y,z,r)` sphere, `(x,y,z,rx,ry,rz)` ellipsoid, `(x,y,z,rx,ry,rz,ax,ay,az)` ellipsoid turned by degrees, `(x0,y0,z0,x1,y1,z1,r)` capsule, `(x0,y0,z0,r0,x1,y1,z1,r1)` tapered thorn; `k` = blend radius; `res` = voxel (0 = longest side/48); `tris` = QEM target. Watertight, smooth-shaded (on= may split it into closed shells)\n\
             - `noise=(amp,scale,seed)` lumps the field (amp m, feature size `scale` m); `pits=[(x,y,z,r)]` carves soft dimples; `honey=[(x,y,z,r,depth,cell)]` = honeycomb patch of `cell`-sized pits inside radius r\n\
             - `on=Body, gap=0` — growth hugs Body: material inside it is cut, so lumps wrap its surface (gap<0 sinks them in slightly). Place item centres on the body surface\n\
             - `| noise(amp, scale=0.05, seed=0)` — displace any mesh's vertices along normals (needs dense verts)\n\
             - `| vcolor(by=\"noise\"|\"cavity\"|\"near\", colors=[a,b,..], range=(lo,hi))` — colour inside one material: 2+ colours = gradient over the mask, 1 colour = painted over existing with mask weight. noise: `scale=, seed=`; cavity: pits/creases -> 1; near: `at=(x,y,z), r=`. Layer several calls (maroon noise, then ochre near patch, then dark cavity)\n\
             - Thin thorn tips blunt below ~0.7 voxel: lower `res` or `| add(cone(...))` a sharp tip. Check close-up: `schnapps render --part Name --view 35,25 --zoom 2 --out f.png`"
        ),
        "remesh" => Ok(
            "Schnapps-Pipe // Remesh, Repair, Bisect & Import:\n\
             - `repair(weld_tol=0.0, fill_holes=true, fix_winding=true)` — topology-preserving mesh healing (welds vertices, removes degenerate/duplicate faces, splits boundary T-junctions, prunes non-manifold fins, fixes winding, caps holes while keeping original sharp CAD edges)\n\
             - `remesh(voxel_size=0.0)` — Surface Nets voxel remesh (0 = auto diag/28; heals dirty/multi-shell meshes to watertight)\n\
             - `bisect(normal=(0,0,1), offset=0.0, clear_inner=false)` — plane cut with a planar cap unless an existing opening survives\n\
             - `load(\"path.glb|obj|stl\")` — import external 3D asset (or uploaded key in schnapps-server; `union=true` joins multi-shell imports into one solid); `load(\"x.glb\", parts=true)` = `load_scene`: one part per node with its name, group path, node origin as pivot and materials (base colour, emissive and normal images)\n\
             - `features(part)` — compile & cache compact CAD facts (planes, bores/bosses, symmetry, wall thickness)"
        ),
        "scene" => Ok(
            "Schnapps-Pipe // Multi-Object Scene Graph, Contracts & Instancing:\n\
             - `assert <expr> [, \"msg\"]` — declarative spatial & kinematic contract (supports `== != < <= > >=`; fails with invariant violation + rollback): `grounded(part, z=0, tol=1e-4)`, `connected([part], tol=1e-4)`, `clearance(a, b)`, `swing_clear(moving, obstacle, origin=, axis=, deg=, steps=24, tol=0)`, `slide_clear(moving, obstacle, dir=, dist=, steps=24, tol=0)`, `section_loops(part, z)`, `section_area(part, z)`, `volume(part)`, `size_x/y/z(part)`.\n\
             - `part = expr | group(\"pavilion/drum\")` or `group(\"pavilion/drum\", [\"a\", \"b\"])` — build nested glTF parents. Both forms accept pivot=\"origin\" (default), \"base\", \"center\" or (x,y,z) in world units. Bounds include all descendants.\n\
             - `glass = ... | parent(\"Canister\")` or `parent(\"Glass\", \"Canister\")` — mesh parent: the child's glTF node goes under the parent part's mesh node, placed relative to the parent's pivot. Regrouping the parent moves its children with it; `group(\"Canister\", [...])` on a part's own path also reuses its node.\n\
             - `empty(\"ScreenAnchor\", at=(x,y,z), rot=(rx,ry,rz), parent=\"Body\")` — a node without a mesh in the scene GLB (seat, muzzle, screen plane); at/rot in scene coordinates whatever the parent is. A collider goes under its part with `parent(\"Lid_col-convcolonly\", \"Lid\")`.\n\
             - `inst(proto, at=[(x,y,z),...], rot=[(rx,ry,rz),...], scale=..., group=\"pavilion/grille\"|\"Part\", name=\"bar\")` — spawn lightweight instances sharing 1 `Arc<PolyMesh>` prototype (O(1) RAM, 1-line observe summary, shared glTF mesh).\n\
             - `part | decal_anchor(\"label\", size=(w,h[,d]), at=(x,y,z), normal=(0,0,1), up=(0,1,0), mode=\"foil_sticker\")` — attach an OBB decal projection frame (auto-transforms with part & exports in glTF `extras` / `asset.extras.schnapps_decals`).\n\
             - For three instances, use `scale=[(sx,sy,sz)]` for a shared scale or `scale=[(s,s,s), ...]` for individual sizes. A flat triple of unequal numbers is ambiguous.\n\
             - Automatic O(V) GLB deduplication also collapses identical/translated/rotated/scaled parts into 1 shared glTF mesh automatically.\n\
             - Engine-ready GLB nodes: bare `pivot(\"base\"|\"center\"|\"origin\")` sets every part's origin (geometry is stored relative to it; world placement unchanged); per part `| pivot(\"base\")` or a hinge point `| pivot((x,y,z))` (set last). A scene that uses part pivots keeps one mesh per part (no deduplication).\n\
             - Pass `scene: true` to MCP `export` (or `--scene` in `schnapps eval` / `schnapps render` / `schnapps draw`) to export ALL named parts & instances together (`.glb`/`.blend` hierarchy, `.obj` `o <name>` groups, multi-`<object>` `.3mf`, multi-solid `.step`, combined `.stl`, and full-scene `.png`/`.svg` previews). Without `--scene`, only the last-modified part exports.\n\
             - `part | intent(\"seated\"|\"reveal\"|\"display\"|\"sheet\")` — declare intentional assembly contacts/reveals/thin backdrops so `lint` logs matching findings as `Info` while keeping `clean: true`.\n\
             - Prefix temporary/helper meshes with `_` (e.g. `_bar = ...`) so they stay local and do not appear in `scene.parts` or `scene: true` exports; remove an existing named part or instance set with `del(\"name\")`."
        ),
        "anim" => Ok(
            "Schnapps-Pipe // Animation of rigid parts (lids, doors, levers, buttons, drawers):\n\
             - `anim(\"open\", length=1.2, loop=false) | turn(...) | slide(...) | ...` — one clip per name (the same name replaces it, `del(\"open\")` removes it); `length` defaults to the last key. Its parts and groups must already exist. `loop=true` loops in Godot too, under the same name\n\
             - `turn(\"Lid\", axis=x|\"-x\"|(x,y,z), keys=[(0, 0), (0.8, 105)], ease=\"out\")` — degrees about the part's own `| pivot((x,y,z))`, plus is counter-clockwise with the axis pointing at you: a lid hinged at the rear opens about \"-x\", also in `axes(\"y_up\")`; a door hinged on the left about \"-z\" (y_up: \"-y\"). Several turns of one part apply in statement order about fixed axes, like `| rot() | rot()`: first its own spin, then the swing that carries it\n\
             - `slide(\"Latch\", dir=x|\"-x\"|(x,y,z), keys=[(0, 0), (0.2, 0.012)])` — model units; several slides of one part add up\n\
             - Keys are (seconds, value) from the modelled rest pose in every clip, so a \"close\" starts at the open value: `[(0, 105), (0.6, 0)]`. The first and last values hold. `ease=` shapes each segment: \"linear\" u, \"in\" u², \"out\" 1-(1-u)², \"in_out\" u²(3-2u), \"overshoot\" goes a tenth too far and comes back, \"settle\" arrives early and swings until still, \"shake\" goes straight (or stays: equal values) and trembles by 1/25 of the way of the track, less and less; a key may set it for the segment that ends there: `(0.4, 90, \"in\"), (0.5, 80, \"out\"), (0.6, 90, \"in\")` hits and rebounds\n\
             - `follow(\"Rail\", \"Drawer\", 0.5)` — repeats what the drawer does above this line, times the ratio. `axis=` or `dir=` turns one kind into another: `follow(\"Needle\", \"Wheel\", 0.3, axis=z)`, a screw `turn(\"Stem\", y, ...) | follow(\"Stem\", \"Stem\", 0.02/360, dir=y)`\n\
             - `aim(\"Cylinder\", at=\"Rod\")` — turns about its pivot to keep facing the pivot of the other part; both halves of a gas strut: `| aim(\"Cylinder\", at=\"Rod\") | aim(\"Rod\", at=\"Cylinder\")`, each with its own parent and end pivot\n\
             - `hide(\"LampOff\", 0.5) | show(\"LampOn\", 0.5)` — swaps parts at a moment (each is the other way round before it). At rest both are drawn: model the second one inside the first\n\
             - `Cable = tube([...], r=0.004, smooth=8) | flex(\"Body\", \"Lever\")` — a cable or hose tied at both ends: it bends when a clip moves either part (or group), keeps its length while it is slack and stretches when taut. A spring or anything straight takes `axis=`: `| flex(\"Body\", \"Button\", axis=z)` is pressed and drawn out evenly. It needs vertices along its length; it takes no turn() or slide() itself, and a skin with a few joints is written for it\n\
             - `mark(\"release\", 0.2)` — a named moment, only in `extras.schnapps` of the glTF animation, next to `length` and `loop`; Godot ignores extras, read them from `GLTFState.json`\n\
             - A child (`| parent(\"Lid\")`) follows its parent, its axes and directions turn with it, and it can move on its own too. A group moves as one: `turn(\"cab/door\", ...)` with its full path, about the pivot of `group(\"cab/door\", [\"Panel\", \"Knob\"], pivot=(x,y,z))`; a part with that name comes first. `slide()` needs no pivot\n\
             - See it: `look --anim open --time 0.4`, on the command line also `--video open.mp4` or `--frames DIR` with `--fps 30 --orbit 40` (degrees from --view, over the clip). `--anim unlock --time 0.5 --anim open ...` plays one clip after another\n\
             - `check` plays each clip alone and prints the range of every motion and the pairs, parent and child too, that get 0.5 mm deeper into each other than modelled or are dragged along while modelled into each other (thin parts: a third of the wall). It looks at every 1 mm of movement; depth is to the nearest surface. Touching at a stop is fine\n\
             - Written by scene export only (`--scene` / scene=true, `.glb`). `inst()` copies cannot move one by one, only with their part or group. The `collider()` of a moving part is written under it and follows; your own `parent(\"Lid_col-convcolonly\", \"Body\")` wins"
        ),
        "stdlib" | "lib" | "library" | "hardware" | "macros" | "idioms" => Ok(
            "Schnapps-Pipe // Lazy Industrial-Design Standard Library (copy-paste `def` macros; all strict-watertight):\n\
             # 1. Counterbored fastener cutter (extends +/-eps to avoid coplanar caps):\n\
             def cbore_hole(r_thru, r_head, depth_head, h_total, eps=0.5) = cyl(r_thru, h_total + 2*eps, z0=-eps) | add(cyl(r_head, depth_head + 2*eps, z0=h_total - depth_head))\n\
             # 2. Heat-set threaded insert boss (e.g. M3: r_od=4.0, r_insert=2.0, h=8, depth_insert=5.5):\n\
             def heatset_boss(r_od, r_insert, h, depth_insert) = cyl(r_od, h, z0=0) | cut(cyl(r_insert, depth_insert + 1, z0=h - depth_insert))\n\
             # 3. Cantilever snap-fit latch (beam along +X, width w along Y, thickness+barb along +Z):\n\
             def snap_hook(len, w, t, barb, lip=1.5) = extrude2d([(0, 0), (len + lip, 0), (len + lip, t), (len, t + barb), (len, t), (0, t)], -w/2, w/2) | rot(90, 0, 0)\n\
             # 4. Right-triangular structural gusset rib (X=0..len, Z=0..h, thickness t on Y):\n\
             def gusset(len, h, t) = extrude2d([(0, 0), (len, 0), (0, h)], -t/2, t/2) | rot(90, 0, 0)\n\
             # 5. Print-in-place hinge knuckle + leaf (hinge axis along X, radial clearance `gap`):\n\
             def pip_hinge_leaf(r_pin, gap, wall, w_knuckle, l_leaf, t_leaf) = circle2d(r_pin + gap + wall) | union2d(rect2d(l_leaf, t_leaf, at=(r_pin + gap + wall*0.5 + l_leaf/2, 0))) | cut2d(circle2d(r_pin + gap)) | extrude2d(-w_knuckle/2, w_knuckle/2) | rot(0, 90, 0)\n\
             # 6. Living-hinge staggered kerf relief cut array (pass directly to `panel | cut(...)`):\n\
             def living_hinge_cuts(n_cols, pitch, slot_l, slot_w, h) = [box(slot_w, slot_l, h + 2, at=((i - (n_cols - 1)/2) * pitch, ((i % 2) - 0.5) * slot_l * 0.5, h/2)) for i in range(n_cols)]\n\
             # 7. Anti-rotation D-shaft (or D-bore cutter; flat of `flat_depth` cut off +X):\n\
             def d_shaft(r, flat_depth, h) = circle2d(r) | cut2d(rect2d(2*r, 2*r, at=(2*r - flat_depth, 0))) | extrude2d(0, h)\n\
             # 8. O-ring face/radial gland groove cutter (`z0=h - depth` with `depth + eps` for face gland):\n\
             def oring_groove(r_id, width, depth, z0=0) = pipe(r_id + width, r_id, depth, z0=z0)"
        ),
        "limits" => Ok(
            "Schnapps-Pipe // Script, Geometry & Import Limits:\n\
             - Statements per eval: 4,096 default (1,024 in schnapps-server); split across eval calls or use comprehensions/at=[]/inst()\n\
             - Faces per part / prototype: 200,000 max (`subsurf` levels capped at 4; `icosphere` subdiv 0..5 = 20..20,480 faces)\n\
             - Lists, `range()`, `at=[...]`, and boolean batches: 512 items max per call (multi-tool boolean: `tools * placements <= 512`); 8,192 total comprehension steps/eval\n\
             - Patterns: `array()` / `radial()` max 256 copies (64 overlapping CSG unions); use `inst(proto, at=[...])` for larger counts\n\
             - Macros & nesting: 16 call depth, 16,384 macro calls/eval, 128 parser levels (~63 nested parens/brackets), 16 MiB string joins/eval\n\
             - Segment ranges: `bevel` segs 1..8; `revolve`/`pipe` segs 3..128; `loft` segs 8..128; `torus` segs 3..96, rings 3..48; `sphere` rings 3..48\n\
             - Imports (`load`/`load_scene`): 32 MB file size, 200,000 faces, 4,096 instances, 16,384 node visits; MCP frame limit 16 MiB"
        ),
        other => Err(format!("unknown spec topic '{other}' (valid: deform, curves, uv, remesh, scene, organic, anim, stdlib, limits)")),
    }
}

/// Concise reference and EBNF for Schnapps-DSL (compact positional notation).
pub const SPEC_COMPACT: &str = r#"Schnapps-DSL (Z-up, default meters, watertight 3D line DSL; last modified part exports):
# starts a comment.
EBNF:
  stmt := 'new' ID prim | ('add'|'sub'|'int') ID (ID|prim) ['@' x y z (',' x y z)*] | mod | tx
  prim := 'box' sx sy sz [opts] | 'cyl' r h [segs] [ax] [opts] | 'cone' r0 r1 h [segs] [ax] [opts]
        | 'sph' r [opts] | 'ico' r [subdiv] [opts] | 'tor' R r [opts] | 'rev' segs r0,z0 r1,z1 ...
        | 'arc' cx cy cz rx rz a0 a1 r [segs] | 'tube' r x0,y0,z0 ... | 'ext2' z0 z1 x0,y0 ...
  opts := ('@' x y z | 'z0' z | 'ax' x|y|z | 'rot' rx ry rz)*
  mod  := 'bev' ID vertical|top_rim|bottom_rim|outer_rim|sharp|all w [segs]
        | 'shl' ID t [open|closed] | 'ext' ID top|bottom|sides d | 'ins' ID top|bottom a [d]
        | 'subdiv' ID n | 'mov'|'rot'|'scl' ID a b c | 'z0' ID z | 'mir' ID x|y|z
  tx   := 'ckpt' ID | 'rb' ID | 'undo' | 'units' m|cm|mm|um|in|ft
Notes: centered unless `@ x y z` or `z0 z`. `cyl` 6 segs vertices at k*60deg. Open `rev` profiles close to r=0. Repeat the first r,z pair for a ring. `arc` is XZ ellipse (deg)."#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_unknown_kwargs_and_clamp_warnings() {
        let mut s = Scene::new();
        s.strict_manifold = true;
        // Unknown kwarg rejected
        let err = eval_script(&mut s, Dialect::Pipe, "p = box(1, 1, 1, foo=3)").unwrap_err();
        assert!(err.contains("unknown keyword argument 'foo'"), "err={err}");

        // Typo triggers "did you mean" suggestion
        let err2 = eval_script(&mut s, Dialect::Pipe, "p = box(1, 1, 1, widht=2)").unwrap_err();
        assert!(err2.contains("did you mean 'width'"), "err2={err2}");

        let err3 = eval_script(
            &mut s,
            Dialect::Pipe,
            "p = box(1, 1, 1) | bevel(vertical, 0.1, wdth=0.2)",
        )
        .unwrap_err();
        assert!(err3.contains("did you mean 'width'"), "err3={err3}");

        // Equal counts connect directly, so there is no resampling clamp.
        let obs = eval_script(
            &mut s,
            Dialect::Pipe,
            "p = loft([(0, [(-1,-1),(1,-1),(1,1),(-1,1)]), (2, [(-0.5,-0.5),(0.5,-0.5),(0.5,0.5),(-0.5,0.5)])], segs=200)",
        )
        .unwrap();
        assert!(obs.ok);
        assert!(obs.warnings.is_empty(), "{:?}", obs.warnings);

        // Mixed counts require resampling and must warn about the clamp.
        let obs = eval_script(
            &mut s,
            Dialect::Pipe,
            "p = loft([(0, [(-1,-1),(1,-1),(1,1),(-1,1)]), (2, [(-0.5,-0.5),(0.5,-0.5),(0,0.5)])], segs=200)",
        )
        .unwrap();
        assert!(obs.ok);
        assert!(
            obs.warnings
                .iter()
                .any(|w| w.contains("loft: segs=200 clamped to 128")),
            "expected clamp warning, got {:?}",
            obs.warnings
        );
        assert!(obs.text.contains("WARN:"));
    }

    #[test]
    fn test_units_statement_sets_scene_unit_and_exports() {
        for (dialect, script) in [
            (Dialect::Pipe, "units(\"mm\")\ncase = box(100, 50, 20)"),
            (Dialect::Pipe, "case = box(100, 50, 20)\nunits(unit=\"MM\")"),
            (Dialect::Compact, "units mm\nnew case box 100 50 20"),
        ] {
            let mut s = Scene::new();
            s.strict_manifold = true;
            let obs = eval_script(&mut s, dialect, script).unwrap();
            assert_eq!(s.unit, schnapps_core::Unit::Millimeter, "script: {script}");
            assert!(obs.text.contains("unit=mm"), "obs={}", obs.text);
            let mesh = s.merged_mesh(None).unwrap();
            let step = String::from_utf8(s.export_mesh_bytes(&mesh, "step").unwrap()).unwrap();
            assert!(step.contains("SI_UNIT(.MILLI.,.METRE.)"));
            let zip = s.export_mesh_bytes(&mesh, "3mf").unwrap();
            assert!(String::from_utf8_lossy(&zip).contains("<model unit=\"millimeter\""));
        }
    }

    #[test]
    fn refimage_is_viewport_only_and_in_model_units() {
        const PNG: &[u8] = &[
            137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 4, 0, 0, 0, 2,
            8, 2, 0, 0, 0, 240, 202, 234, 52, 0, 0, 0, 16, 73, 68, 65, 84, 120, 218, 99, 56, 97,
            100, 4, 71, 12, 200, 28, 0, 126, 170, 9, 97, 36, 64, 19, 175, 0, 0, 0, 0, 73, 69, 78,
            68, 174, 66, 96, 130,
        ];
        let script = "units(\"mm\")\nb = box(100, 100, 100)\n";
        let mut plain = Scene::new();
        eval_script(&mut plain, Dialect::Pipe, script).unwrap();
        let mut s = Scene::new();
        s.assets.insert("ref.png".into(), PNG.to_vec());
        let src = format!("{script}refimage(\"ref.png\", view=\"left\", crop=(0,0,4,2), size=(0.2,0), opacity=0.4)\nrefimage(\"ref.png\", view=\"top\", scale=40, rot=90)\n");
        eval_script(&mut s, Dialect::Pipe, &src).unwrap();
        let refs = s.refimages();
        assert_eq!(refs.len(), 2);
        let left = refs.iter().find(|r| r.view == "left").unwrap();
        // 0.2 m wide in a mm scene = 200 model units; height keeps the 4:2 aspect.
        assert_eq!(left.size, [200.0, 100.0]);
        let top = refs.iter().find(|r| r.view == "top").unwrap();
        assert_eq!(top.size, [100.0, 50.0]); // 4 px / (40 px/m) = 0.1 m
        assert_eq!(top.rot, 90.0);
        // Same view replaces, not adds.
        eval_script(
            &mut s,
            Dialect::Pipe,
            "refimage(\"ref.png\", view=\"left\", size=(0.1,0.05))",
        )
        .unwrap();
        assert_eq!(s.refimages().len(), 2);
        // Never exported: the GLB is byte-identical to the scene without reference planes.
        assert_eq!(
            s.export_scene_glb_bytes(true).unwrap(),
            plain.export_scene_glb_bytes(true).unwrap()
        );
        assert_eq!(s.part_names(), plain.part_names());
        assert!(eval_script(
            &mut s,
            Dialect::Pipe,
            "refimage(\"ref.png\", view=\"iso\", size=(1,1))"
        )
        .is_err());
        assert!(eval_script(
            &mut s,
            Dialect::Pipe,
            "refimage(\"ref.png\", view=\"left\")"
        )
        .is_err());
        // The look renderer draws the scene with its planes, deterministically.
        let mut o = schnapps_core::render::look::RenderOptions::default();
        o.set("size", "64").unwrap();
        let a = s.look(&o).unwrap();
        assert_eq!(a.rgba, s.look(&o).unwrap().rgba);
        o.set("no_ref", "").unwrap();
        assert_ne!(a.rgba, s.look(&o).unwrap().rgba);
    }

    #[test]
    fn test_units_default_and_errors_roll_back() {
        let mut s = Scene::new();
        let obs = eval_script(&mut s, Dialect::Pipe, "p = box(1, 1, 1)").unwrap();
        assert_eq!(s.unit, schnapps_core::Unit::Meter);
        assert!(
            !obs.text.contains("unit="),
            "default metre scenes omit the unit= suffix"
        );

        let err = eval_script(&mut s, Dialect::Pipe, "units(\"parsec\")").unwrap_err();
        assert!(err.contains("unknown unit 'parsec'"), "err={err}");
        assert!(eval_script(&mut s, Dialect::Pipe, "units()").is_err());
        assert!(eval_script(&mut s, Dialect::Compact, "units").is_err());

        // A later failure in the same script undoes the unit change too.
        assert!(eval_script(
            &mut s,
            Dialect::Pipe,
            "units(\"in\")\nq = box(1, 1, nope=2)"
        )
        .is_err());
        assert_eq!(s.unit, schnapps_core::Unit::Meter);
    }

    #[test]
    fn test_multi_segment_general_and_seam_bevel() {
        let mut s = Scene::new();
        s.strict_manifold = true;
        let obs1 = eval_script(
            &mut s,
            Dialect::Pipe,
            "a = box(2, 2, 2) | bevel(all, 0.3, segs=1)",
        )
        .unwrap();
        assert!(obs1.ok);
        let f1 = s.get_part("a").unwrap().faces.len();

        let obs4 = eval_script(
            &mut s,
            Dialect::Pipe,
            "b = box(2, 2, 2) | bevel(all, 0.3, segs=4)\n\
             d = box(3, 3, 2) | bevel(between(top, sides), 0.2, segs=3)",
        )
        .unwrap();
        assert!(obs4.ok, "{}", obs4.text);
        assert!(
            obs4.warnings.is_empty(),
            "unexpected warnings: {:?}",
            obs4.warnings
        );
        assert!(s.get_part("b").unwrap().faces.len() > f1 * 4);

        let obs_seam = eval_script(
            &mut s,
            Dialect::Pipe,
            "c = box(4, 4, 1) | cut(cyl(0.8, 3)) | bevel(seam, 0.12, segs=3)",
        )
        .unwrap();
        assert!(obs_seam.ok, "{}", obs_seam.text);
        assert!(
            !obs_seam
                .warnings
                .iter()
                .any(|w| w.contains("fell back to 1-segment")),
            "seam bevel should emit multi-segment fillet, got {:?}",
            obs_seam.warnings
        );

        // segs > 8 still emits clamp warning cleanly
        let obs_clamp = eval_script(
            &mut s,
            Dialect::Pipe,
            "e = box(2, 2, 2) | bevel(all, 0.3, segs=12)",
        )
        .unwrap();
        assert!(
            obs_clamp
                .warnings
                .iter()
                .any(|w| w.contains("clamped to 8")),
            "expected segs clamp warning, got {:?}",
            obs_clamp.warnings
        );
    }

    #[test]
    fn test_deform_curve_positional_axis() {
        let mut s = Scene::new();
        s.strict_manifold = true;
        let obs = eval_script(
            &mut s,
            Dialect::Pipe,
            "p = box(2, 0.4, 0.4) | deform(\"curve\", [(0,0,0), (1,0.3,0), (2,0,0)], \"x\")",
        )
        .unwrap();
        assert!(obs.ok, "{}", obs.text);
        let p = s.get_part("p").unwrap();
        let bb = p.aabb();
        assert!(
            bb.max.y > 0.35,
            "expected X-axis curve warp to displace in Y, got bbox={bb:?}"
        );
    }

    #[test]
    fn test_features_query_in_pipe() {
        let mut s = Scene::new();
        s.strict_manifold = true;
        let obs = eval_script(
            &mut s,
            Dialect::Pipe,
            "units(\"mm\")\n\
             plate = box(40, 20, 4) | cut(cyl(5, 10))\n\
             n = features(plate)\n",
        )
        .unwrap();
        assert!(obs.ok, "{}", obs.text);
        assert!(obs.text.contains("features(plate):"), "{}", obs.text);
        assert!(obs.text.contains("planes(6):"), "{}", obs.text);
        assert!(obs.text.contains("cylinders(1):"), "{}", obs.text);
        assert!(obs.text.contains("bore axis=+z r=5.000"), "{}", obs.text);
        assert!(obs.text.contains("unit=mm"), "{}", obs.text);
        assert_eq!(s.get_scalar("n"), Some(7.0));
    }

    #[test]
    fn test_topic_usage_hints_on_error_and_spec_discovery() {
        for op in [
            "solidify", "deform", "bezier", "nurbs", "sweep", "unwrap", "decimate", "remesh",
            "bisect", "load",
        ] {
            assert!(
                SPEC_PIPE.contains(op),
                "SPEC_PIPE should advertise topic op '{op}'"
            );
        }
        let mut s = Scene::new();
        s.strict_manifold = true;

        let e_solidify =
            eval_script(&mut s, Dialect::Pipe, "a = box(1,1,1) | solidify()").unwrap_err();
        assert!(
            e_solidify.contains("(usage: solidify(t, offset=-1.0, open_top=false))"),
            "{e_solidify}"
        );

        let e_deform = eval_script(&mut s, Dialect::Pipe, "a = box(1,1,1) | deform()").unwrap_err();
        assert!(e_deform.contains("(usage: deform("), "{e_deform}");

        let e_sweep = eval_script(&mut s, Dialect::Pipe, "a = sweep()").unwrap_err();
        assert!(
            e_sweep.contains("(usage: sweep(profile2d, path3d"),
            "{e_sweep}"
        );

        let e_bisect =
            eval_script(&mut s, Dialect::Pipe, "a = box(1,1,1) | bisect(normal=123)").unwrap_err();
        assert!(
            e_bisect.contains("(usage: bisect(normal=(0,0,1), offset=0.0, clear_inner=false))"),
            "{e_bisect}"
        );

        let e_load = eval_script(&mut s, Dialect::Pipe, "a = load()").unwrap_err();
        assert!(
            e_load.contains("(usage: load(\"path.glb|obj|stl\", yup=, parts=false, frames=false, union=false))"),
            "{e_load}"
        );
    }

    #[test]
    fn test_documented_limits_and_actionable_limit_errors() {
        assert!(SPEC_PIPE.contains("Limits:"), "{SPEC_PIPE}");
        let lim = spec_topic("limits").expect("limits topic");
        assert!(
            lim.contains("4,096") && lim.contains("200,000") && lim.contains("512"),
            "{lim}"
        );

        let mut s = Scene::new();
        s.max_statements = 2;
        let e_stmt = eval_script(&mut s, Dialect::Pipe, "a=1\nb=2\nc=3").unwrap_err();
        assert!(
            e_stmt.contains("maximum statement limit (2)")
                && e_stmt.contains("split across multiple eval calls"),
            "{e_stmt}"
        );

        let mut s2 = Scene::new();
        let e_arr = eval_script(
            &mut s2,
            Dialect::Pipe,
            "p = box(1,1,1) | array(257, step=(2,0,0))",
        )
        .unwrap_err();
        assert!(
            e_arr.contains("exceeds limit (256)") && e_arr.contains("inst(proto, at=[...])"),
            "{e_arr}"
        );

        let e_rad =
            eval_script(&mut s2, Dialect::Pipe, "p = box(1,1,1) | radial(257, r=5)").unwrap_err();
        assert!(
            e_rad.contains("exceeds limit (256)")
                && e_rad.contains("inst(proto, at=[...], rot=[...])"),
            "{e_rad}"
        );

        s2.max_faces_per_part = 500;
        let e_sub = eval_script(
            &mut s2,
            Dialect::Pipe,
            "p = sphere(1, segs=16, rings=12) | subsurf(2)",
        )
        .unwrap_err();
        assert!(
            e_sub.contains("max_faces_per_part") && e_sub.contains("Lower levels"),
            "{e_sub}"
        );
    }
}
