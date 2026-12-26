//! Schnapps-Pipe: Declarative pipeline modeling dialect (`name = prim(...) | op(...)`).
//!
//! Grammar overview:
//!   stmt  := ID '=' expr | expr
//!   expr  := pipe_item ('|' pipe_item)*
//!   item  := call | ID | scalar_expr | tuple | list
//!   call  := ID '(' [arg (',' arg)*] ')'
//!   arg   := [ID '='] expr

use crate::pipe_expr;
use schnapps_core::boolean::BoolOp;
use schnapps_core::math::{Aabb, Vec3};
use schnapps_core::op_cache::{OpKey, OpKeyBuilder};
use schnapps_core::selector::{EdgeSelector, FaceSelector};
use schnapps_core::{PolyMesh, Scene};
use std::collections::HashMap;
use std::f64::consts::PI;
use std::rc::Rc;
use std::sync::Arc;

#[derive(Default)]
struct KwArgs(Vec<(String, Val)>);

impl KwArgs {
    #[inline]
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    #[inline]
    fn len(&self) -> usize {
        self.0.len()
    }
    #[inline]
    fn contains_key(&self, key: &str) -> bool {
        self.0.iter().any(|(k, _)| k == key)
    }
    #[inline]
    fn get(&self, key: &str) -> Option<&Val> {
        self.0.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
    #[inline]
    fn insert(&mut self, key: String, val: Val) {
        self.0.push((key, val));
    }
    #[inline]
    fn remove(&mut self, key: &str) -> Option<Val> {
        let idx = self.0.iter().position(|(k, _)| k == key)?;
        Some(self.0.swap_remove(idx).1)
    }
    #[inline]
    fn keys(&self) -> impl Iterator<Item = &str> {
        self.0.iter().map(|(k, _)| k.as_str())
    }
    #[inline]
    fn values(&self) -> impl Iterator<Item = &Val> {
        self.0.iter().map(|(_, v)| v)
    }
}

/// Lookup of a named argument that has aliases.
trait NamedArgs {
    /// Value of the first of `names` that the call passed.
    fn get_any(&self, names: &[&str]) -> Option<&Val>;
}

impl NamedArgs for KwArgs {
    #[inline]
    fn get_any(&self, names: &[&str]) -> Option<&Val> {
        names.iter().find_map(|&name| self.get(name))
    }
}

#[derive(Default)]
struct ArgNames {
    pos: Vec<Option<String>>,
    kw: HashMap<String, String>,
}

type ParsedCallArgs = (Vec<Val>, KwArgs, ArgNames);
type TrackedPipeVal = (Val, Option<(bool, bool)>, CachedChecks, bool);

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Ident(String),
    Num(f64),
    Str(String),
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    Colon,
    Eq,
    EqEq,
    BangEq,
    Lt,
    Le,
    Gt,
    Ge,
    Pipe,
    Plus,
    Minus,
    Arrow,
    Star,
    StarStar,
    Percent,
    Slash,
    SlashSlash,
    Newline,
    Eof,
}

impl Tok {
    fn describe(&self) -> String {
        match self {
            Tok::Ident(s) => format!("identifier '{s}'"),
            Tok::Num(v) => format!("number '{v}'"),
            Tok::Str(s) => format!("string \"{s}\""),
            Tok::LParen => "'('".into(),
            Tok::RParen => "')'".into(),
            Tok::LBracket => "'['".into(),
            Tok::RBracket => "']'".into(),
            Tok::Comma => "','".into(),
            Tok::Colon => "':'".into(),
            Tok::Eq => "'='".into(),
            Tok::EqEq => "'=='".into(),
            Tok::BangEq => "'!='".into(),
            Tok::Lt => "'<'".into(),
            Tok::Le => "'<='".into(),
            Tok::Gt => "'>'".into(),
            Tok::Ge => "'>='".into(),
            Tok::Pipe => "'|'".into(),
            Tok::Plus => "'+'".into(),
            Tok::Minus => "'-'".into(),
            Tok::Arrow => "'->'".into(),
            Tok::Star => "'*'".into(),
            Tok::StarStar => "'**'".into(),
            Tok::Percent => "'%'".into(),
            Tok::Slash => "'/'".into(),
            Tok::SlashSlash => "'//'".into(),
            Tok::Newline => "end of line".into(),
            Tok::Eof => "end of input".into(),
        }
    }
}

fn tokenize(src: &str) -> Result<Vec<(Tok, usize)>, String> {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut out = Vec::with_capacity(len / 4 + 8);
    let mut i = 0usize;
    let mut line = 1usize;
    let mut depth = 0i32;

    while i < len {
        let b = bytes[i];
        if b == b' ' || b == b'\t' || b == b'\r' {
            i += 1;
            continue;
        }
        if b == b'\\' {
            if i + 1 < len && bytes[i + 1] == b'\n' {
                i += 2;
                line += 1;
                continue;
            }
            if i + 2 < len && bytes[i + 1] == b'\r' && bytes[i + 2] == b'\n' {
                i += 3;
                line += 1;
                continue;
            }
        }
        if b == b'#' {
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'\n' {
            line += 1;
            i += 1;
            if depth == 0 {
                // Consume the entire contiguous run of whitespace/newlines/comments in O(N) total
                // time; a line that starts with '|', '+' or '-' continues the expression above it.
                while i < len {
                    let nb = bytes[i];
                    if nb == b'\n' {
                        line += 1;
                        i += 1;
                    } else if nb == b' ' || nb == b'\t' || nb == b'\r' {
                        i += 1;
                    } else if nb == b'#' {
                        while i < len && bytes[i] != b'\n' {
                            i += 1;
                        }
                    } else {
                        break;
                    }
                }
                // So does a line after one that ends in an operator, which cannot end a statement.
                let open = matches!(
                    out.last(),
                    Some((
                        Tok::Pipe
                            | Tok::Plus
                            | Tok::Minus
                            | Tok::Star
                            | Tok::StarStar
                            | Tok::Slash
                            | Tok::SlashSlash
                            | Tok::Percent
                            | Tok::Eq,
                        _
                    ))
                );
                if i < len && (open || matches!(bytes[i], b'|' | b'+' | b'-')) {
                    continue;
                }
                out.push((Tok::Newline, line));
            }
            continue;
        }
        match b {
            b'(' => {
                depth += 1;
                out.push((Tok::LParen, line));
                i += 1;
            }
            b')' => {
                depth -= 1;
                out.push((Tok::RParen, line));
                i += 1;
            }
            b'[' => {
                depth += 1;
                out.push((Tok::LBracket, line));
                i += 1;
            }
            b']' => {
                depth -= 1;
                out.push((Tok::RBracket, line));
                i += 1;
            }
            b',' => {
                out.push((Tok::Comma, line));
                i += 1;
            }
            b':' if depth > 0 => {
                out.push((Tok::Colon, line));
                i += 1;
            }
            b'=' => {
                if i + 1 < len && bytes[i + 1] == b'=' {
                    out.push((Tok::EqEq, line));
                    i += 2;
                } else {
                    out.push((Tok::Eq, line));
                    i += 1;
                }
            }
            b'!' => {
                if i + 1 < len && bytes[i + 1] == b'=' {
                    out.push((Tok::BangEq, line));
                    i += 2;
                } else {
                    return Err(format!(
                        "line {line}: unexpected character '!' (use 'not' for negation or '!=' for inequality)"
                    ));
                }
            }
            b'&' => {
                return Err(format!(
                    "line {line}: unexpected character '&' (use 'and' for logical AND)"
                ));
            }
            b'<' => {
                if i + 1 < len && bytes[i + 1] == b'=' {
                    out.push((Tok::Le, line));
                    i += 2;
                } else {
                    out.push((Tok::Lt, line));
                    i += 1;
                }
            }
            b'>' => {
                if i + 1 < len && bytes[i + 1] == b'=' {
                    out.push((Tok::Ge, line));
                    i += 2;
                } else {
                    out.push((Tok::Gt, line));
                    i += 1;
                }
            }
            b'|' => {
                out.push((Tok::Pipe, line));
                i += 1;
            }
            b'+' => {
                out.push((Tok::Plus, line));
                i += 1;
            }
            b'-' => {
                if i + 1 < len && bytes[i + 1] == b'>' {
                    out.push((Tok::Arrow, line));
                    i += 2;
                } else {
                    out.push((Tok::Minus, line));
                    i += 1;
                }
            }
            b'*' => {
                if i + 1 < len && bytes[i + 1] == b'*' {
                    out.push((Tok::StarStar, line));
                    i += 2;
                } else {
                    out.push((Tok::Star, line));
                    i += 1;
                }
            }
            b'/' => {
                if i + 1 < len && bytes[i + 1] == b'/' {
                    if depth == 0 && matches!(out.last(), None | Some((Tok::Newline, _))) {
                        return Err(pipe_expr::line_comment_error(line));
                    }
                    out.push((Tok::SlashSlash, line));
                    i += 2;
                } else {
                    out.push((Tok::Slash, line));
                    i += 1;
                }
            }
            b'%' => {
                out.push((Tok::Percent, line));
                i += 1;
            }
            b':' if depth == 0 => {
                let start = out
                    .iter()
                    .rposition(|(t, _)| matches!(t, Tok::Newline))
                    .map_or(0, |p| p + 1);
                if matches!(
                    out.get(start..start + 3),
                    Some([(Tok::Ident(f), _), (Tok::Ident(_), _), (Tok::Ident(inkw), _)])
                        if f == "for" && inkw == "in"
                ) {
                    return Err(pipe_expr::statement_for_error(line));
                }
                if matches!(out.get(start), Some((Tok::Ident(kw), _)) if kw == "if")
                    && !matches!(out.get(start + 1), Some((Tok::Eq, _)))
                {
                    return Err(pipe_expr::statement_if_error(line));
                }
                return Err(format!("line {line}: unexpected character ':'"));
            }
            b';' => {
                out.push((Tok::Newline, line));
                i += 1;
            }
            b'"' | b'\'' => {
                let q = b;
                let start_line = line;
                i += 1;
                let str_start = i;
                while i < len && bytes[i] != q {
                    if bytes[i] == b'\n' {
                        line += 1;
                    }
                    i += 1;
                }
                if i >= len {
                    return Err(format!("line {start_line}: unterminated string literal"));
                }
                let s = src[str_start..i].to_string();
                i += 1;
                out.push((Tok::Str(s), start_line));
            }
            b'0'..=b'9' => {
                let start = i;
                while i < len {
                    let nb = bytes[i];
                    if nb.is_ascii_digit()
                        || nb == b'.'
                        || nb == b'e'
                        || nb == b'E'
                        || ((nb == b'+' || nb == b'-')
                            && i > start
                            && (bytes[i - 1] == b'e' || bytes[i - 1] == b'E'))
                    {
                        i += 1;
                    } else {
                        break;
                    }
                }
                let s = &src[start..i];
                let v: f64 = s
                    .parse()
                    .map_err(|_| format!("line {line}: invalid number '{s}'"))?;
                // `1e999` parses fine but overflows to inf, which would leak into geometry and exports.
                if !v.is_finite() {
                    return Err(format!(
                        "line {line}: non-finite number '{s}' (out of range)"
                    ));
                }
                out.push((Tok::Num(v), line));
            }
            b'.' if i + 1 < len && bytes[i + 1].is_ascii_digit() => {
                let start = i;
                i += 1;
                while i < len {
                    let nb = bytes[i];
                    if nb.is_ascii_digit()
                        || nb == b'.'
                        || nb == b'e'
                        || nb == b'E'
                        || ((nb == b'+' || nb == b'-')
                            && i > start
                            && (bytes[i - 1] == b'e' || bytes[i - 1] == b'E'))
                    {
                        i += 1;
                    } else {
                        break;
                    }
                }
                let s = &src[start..i];
                let v: f64 = s
                    .parse()
                    .map_err(|_| format!("line {line}: invalid number '{s}'"))?;
                if !v.is_finite() {
                    return Err(format!(
                        "line {line}: non-finite number '{s}' (out of range)"
                    ));
                }
                out.push((Tok::Num(v), line));
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                let start = i;
                i += 1;
                while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let s = src[start..i].to_string();
                out.push((Tok::Ident(s), line));
            }
            _ => {
                let ch = src[i..].chars().next().unwrap_or('\u{FFFD}');
                return Err(format!("line {line}: unexpected character '{ch}'"));
            }
        }
    }
    out.push((Tok::Eof, line));
    Ok(out)
}

type CachedChecks = (
    Option<schnapps_core::boolean::OverlapCheck>,
    Option<schnapps_core::boolean::OverlapCheck>,
);
type CertifiedMesh = (PolyMesh, Option<(bool, bool)>, CachedChecks);

#[derive(Clone)]
pub(crate) struct LambdaDef {
    params: Vec<String>,
    toks: Arc<[(Tok, usize)]>,
    body_start: usize,
    body_end: usize,
}

impl std::fmt::Debug for LambdaDef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Lambda(({}) -> ...)", self.params.join(", "))
    }
}

#[derive(Debug, Clone)]
pub(crate) enum Val {
    Num(f64),
    /// Inline numeric 3-tuple `(x, y, z)` / `(r, g, b)` stored inside the existing 32-byte `Val`
    /// footprint with zero heap allocation.
    Num3([f64; 3]),
    Bool(bool),
    Str(String),
    /// A selector is string-like, but numeric errors should distinguish x from "x".
    BareAxis(String),
    List(Vec<Val>),
    /// Shared with the scene part and the variable it came from, so reading a part into a
    /// boolean costs no copy of its mesh.
    Mesh(Arc<PolyMesh>),
    /// A clip being built by `anim(...) | turn(...) | ...`; the statement stores it in the scene.
    Anim(Box<schnapps_core::Animation>),
    /// First-class inline closure `(p, n) -> expr` or macro reference for `uv(fn=...)` / `vcolor(fn=...)` (#167).
    Lambda(LambdaDef),
}

impl Val {
    fn hash_content(&self, key: &mut OpKeyBuilder) {
        match self {
            Val::Num(n) => {
                key.word(1);
                key.word(n.to_bits());
            }
            Val::Num3([a, b, c]) => {
                key.word(5 | (3u64 << 8));
                for n in [a, b, c] {
                    key.word(1);
                    key.word(n.to_bits());
                }
            }
            Val::Anim(a) => {
                key.word(9);
                key.text(&format!("{a:?}"));
            }
            Val::Bool(b) => key.word(2 | u64::from(*b) << 8),
            Val::Str(s) => {
                key.word(3);
                key.text(s);
            }
            Val::BareAxis(s) => {
                key.word(4);
                key.text(s);
            }
            Val::List(items) => {
                key.word(5 | (items.len() as u64) << 8);
                items.iter().for_each(|v| v.hash_content(key));
            }
            Val::Mesh(m) => {
                key.word(6);
                key.mesh(m);
            }
            Val::Lambda(l) => {
                key.word(7);
                key.word(l.body_start as u64);
                key.word(l.body_end as u64);
            }
        }
    }

    pub(crate) fn as_num(&self, ctx: &str) -> Result<f64, String> {
        match self {
            Val::Num(n) => Ok(*n),
            Val::BareAxis(s) => Err(format!(
                "{ctx}: expected number, got axis name '{s}' (assign a number to '{s}' before use)"
            )),
            _ => Err(format!("{ctx}: expected number")),
        }
    }
    fn as_bool(&self, ctx: &str) -> Result<bool, String> {
        match self {
            Val::Bool(b) => Ok(*b),
            Val::Num(n) => Ok(*n != 0.0),
            _ => Err(format!("{ctx}: expected bool")),
        }
    }
    fn as_str(&self, ctx: &str) -> Result<&str, String> {
        match self {
            Val::Str(s) | Val::BareAxis(s) => Ok(s.as_str()),
            _ => Err(format!("{ctx}: expected string")),
        }
    }
    /// A face/edge selector: a string, or a list of strings meaning their intersection.
    fn as_selector(&self, ctx: &str) -> Result<String, String> {
        match self {
            Val::List(items) if !items.is_empty() => Ok(items
                .iter()
                .map(|v| v.as_str(ctx).map(str::to_string))
                .collect::<Result<Vec<_>, _>>()?
                .join("&")),
            _ => self.as_str(ctx).map(str::to_string),
        }
    }
    fn as_pivot(&self, ctx: &str) -> Result<schnapps_core::Pivot, String> {
        if let Val::Num3(arr) = *self {
            Ok(schnapps_core::Pivot::Point(arr))
        } else if let Val::List(_) = self {
            let p = self.as_vec3(ctx)?;
            Ok(schnapps_core::Pivot::Point([p.x, p.y, p.z]))
        } else {
            schnapps_core::Pivot::parse(self.as_str(ctx)?).map_err(|e| format!("{ctx}: {e}"))
        }
    }
    fn into_concat_text(self, ctx: &str) -> Result<String, String> {
        match self {
            Val::Str(s) => Ok(s),
            Val::Num(n) if n.is_finite() => Ok(pipe_expr::no_negative_zero(n).to_string()),
            _ => Err(format!("{ctx}: expected number")),
        }
    }
    fn as_vec3(&self, ctx: &str) -> Result<Vec3, String> {
        match self {
            Val::Num3([x, y, z]) => Ok(Vec3::new(*x, *y, *z)),
            Val::List(v) if v.len() == 3 => Ok(Vec3::new(
                v[0].as_num(ctx)?,
                v[1].as_num(ctx)?,
                v[2].as_num(ctx)?,
            )),
            _ => Err(format!("{ctx}: expected 3-tuple (x, y, z)")),
        }
    }
    fn as_rgba(&self, ctx: &str) -> Result<[f32; 4], String> {
        match self {
            Val::Num3([r, g, b]) => Ok([*r as f32, *g as f32, *b as f32, 1.0]),
            Val::List(v) if v.len() == 3 => Ok([
                v[0].as_num(ctx)? as f32,
                v[1].as_num(ctx)? as f32,
                v[2].as_num(ctx)? as f32,
                1.0,
            ]),
            Val::List(v) if v.len() == 4 => Ok([
                v[0].as_num(ctx)? as f32,
                v[1].as_num(ctx)? as f32,
                v[2].as_num(ctx)? as f32,
                v[3].as_num(ctx)? as f32,
            ]),
            _ => Err(format!(
                "{ctx}: expected RGB (r, g, b) or RGBA (r, g, b, a) tuple"
            )),
        }
    }
    fn as_vec3_list(&self, ctx: &str) -> Result<Vec<Vec3>, String> {
        match self {
            Val::Num3([x, y, z]) => Ok(vec![Vec3::new(*x, *y, *z)]),
            // Three elements with no tuple among them can only be one point, so a wrong
            // element is reported as such, wherever it sits.
            Val::List(v)
                if v.len() == 3
                    && (matches!(v[0], Val::Num(_))
                        || !v.iter().any(|e| matches!(e, Val::List(_) | Val::Num3(_)))) =>
            {
                Ok(vec![self.as_vec3(ctx)?])
            }
            Val::List(items) => {
                let mut out = Vec::with_capacity(items.len());
                for it in items {
                    out.push(it.as_vec3(ctx)?);
                }
                Ok(out)
            }
            _ => Err(format!("{ctx}: expected (x,y,z) or [(x,y,z), ...]")),
        }
    }
    fn as_vec2(&self, ctx: &str) -> Result<(f64, f64), String> {
        match self {
            Val::List(p) if p.len() == 2 => Ok((p[0].as_num(ctx)?, p[1].as_num(ctx)?)),
            _ => Err(format!("{ctx}: expected 2-tuple (x, y)")),
        }
    }
    fn as_vec2_list(&self, ctx: &str) -> Result<Vec<(f64, f64)>, String> {
        match self {
            Val::List(items) => {
                let mut out = Vec::with_capacity(items.len());
                for it in items {
                    match it {
                        Val::List(p) if p.len() == 2 => {
                            out.push((p[0].as_num(ctx)?, p[1].as_num(ctx)?));
                        }
                        _ => return Err(format!("{ctx}: expected list of (a, b) pairs")),
                    }
                }
                Ok(out)
            }
            _ => Err(format!("{ctx}: expected list of (a, b) pairs")),
        }
    }
    fn as_region_2d(&self, ctx: &str) -> Result<Vec<Vec<(f64, f64)>>, String> {
        match self {
            Val::List(items) if items.is_empty() => Ok(Vec::new()),
            Val::List(items) => {
                // Single loop: [(x0, y0), (x1, y1), ...]
                if let Val::List(first) = &items[0] {
                    if first.len() == 2
                        && matches!(first[0], Val::Num(_))
                        && matches!(first[1], Val::Num(_))
                    {
                        return Ok(vec![self.as_vec2_list(ctx)?]);
                    }
                }
                // Multi-loop region: [[(x,y), ...], [(x,y), ...]]
                let mut loops = Vec::with_capacity(items.len());
                for it in items {
                    loops.push(it.as_vec2_list(ctx)?);
                }
                Ok(loops)
            }
            _ => Err(format!(
                "{ctx}: expected 2D loop [(x,y),...] or region [[(x,y),...], ...]"
            )),
        }
    }
    fn as_mesh(&self, ctx: &str) -> Result<PolyMesh, String> {
        match self {
            Val::Mesh(m) => Ok((**m).clone()),
            _ => Err(format!("{ctx}: expected mesh")),
        }
    }
    /// Triangle count of a mesh or of all meshes in a (nested) list; `None` without any mesh.
    fn tri_count(&self) -> Option<usize> {
        match self {
            Val::Mesh(m) => Some(mesh_tris(m)),
            Val::List(items) => items
                .iter()
                .filter_map(Self::tri_count)
                .reduce(|a, b| a + b),
            _ => None,
        }
    }
    fn contains_mesh(&self) -> bool {
        match self {
            Val::Mesh(_) => true,
            Val::List(items) => items.iter().any(Self::contains_mesh),
            _ => false,
        }
    }
}

const MAX_PARSE_DEPTH: usize = 128;
const MAX_BATCH_POINTS: usize = 512;

/// Every item of a non-empty list as a mesh (a list piped or passed where a mesh is expected).
fn mesh_list(items: Vec<Val>, ctx: &str) -> Result<Vec<PolyMesh>, String> {
    if items.is_empty() {
        return Err(format!("{ctx}: expected mesh, got an empty list"));
    }
    if items.len() > MAX_BATCH_POINTS {
        return Err(format!(
            "{ctx}: list of {} meshes exceeds limit ({MAX_BATCH_POINTS}). \
             Split into batches of {MAX_BATCH_POINTS} or fewer, or use inst(shape, at=[...]) for repeated copies",
            items.len()
        ));
    }
    items
        .into_iter()
        .enumerate()
        .map(|(i, v)| match v {
            Val::Mesh(m) => Ok(Arc::unwrap_or_clone(m)),
            _ => Err(format!(
                "{ctx}: expected mesh or list of meshes (item {i} is not a mesh)"
            )),
        })
        .collect()
}
// Keep repeated string joins bounded across loops and macro calls in one evaluation.
const MAX_JOIN_BYTES: usize = 16 * 1024 * 1024;
const MAX_COMP_ITERS: usize = 2048;
const MAX_TOTAL_COMP_STEPS: usize = 32_768;
const MAX_MACRO_DEPTH: usize = 16;
const MAX_MACRO_CALLS: usize = 8192;
const MAX_LAMBDA_EVALS: usize = 262_144;

/// Count-like arguments must be whole non-negative integers.
fn whole_count_named(v: f64, param: &str, ctx: &str) -> Result<usize, String> {
    if v.is_finite() && v >= 0.0 && v.fract() == 0.0 && v <= 1.0e9 {
        Ok(v as usize)
    } else {
        Err(format!(
            "{ctx}: {param} must be whole numbers >= 0 (got {v})"
        ))
    }
}

/// Count-like arguments (segs, levels, n, degree) must be whole non-negative integers.
fn whole_count(v: f64, ctx: &str) -> Result<usize, String> {
    whole_count_named(v, "count arguments (segs, levels, n, degree)", ctx)
}

/// Both dialects validate the level before casting it to an integer.
pub(crate) fn make_icosphere(
    r: f64,
    level: f64,
    op_id: u32,
    ctx: &str,
) -> Result<PolyMesh, String> {
    use schnapps_core::primitives::{icosphere_face_count, MAX_ICOSPHERE_SUBDIV as MAX};
    if !r.is_finite() || r <= 1e-9 {
        return Err(format!("{ctx}: icosphere requires positive radius (r={r})"));
    }
    let subdiv = whole_count_named(level, "icosphere subdivision levels", ctx)?;
    if subdiv > MAX {
        return Err(format!(
            "{ctx}: icosphere subdiv={subdiv} ({} faces) exceeds max subdiv {MAX} ({} faces)",
            icosphere_face_count(subdiv),
            icosphere_face_count(MAX),
        ));
    }
    Ok(schnapps_core::primitives::make_icosphere(r, subdiv, op_id))
}

/// Orients a z-axis primitive (cyl/cone/pipe) along `axis=` x, y or z in any case (default z).
/// Any other value is an error, never a silent z.
fn orient_along_axis(m: &mut PolyMesh, axis: Option<&Val>, ctx: &str) -> Result<(), String> {
    match axis {
        None => {}
        Some(Val::Str(s) | Val::BareAxis(s)) => match s.to_lowercase().as_str() {
            "x" => m.rotate_deg(0.0, 90.0, 0.0),
            "y" => m.rotate_deg(90.0, 0.0, 0.0),
            "z" => {}
            _ => return Err(format!("{ctx}: invalid axis '{s}' (use x, y, z)")),
        },
        // A variable or part given as the axis arrives here as that value (bare x|y|z never does).
        Some(v) => {
            let got = match v {
                Val::Num(n) => n.to_string(),
                Val::Bool(b) => b.to_string(),
                Val::List(_) | Val::Num3(_) => "a list".into(),
                _ => "a mesh".into(),
            };
            return Err(format!("{ctx}: invalid axis: got {got}, not x, y or z (quote the axis if a variable or part has that name)"));
        }
    }
    Ok(())
}

/// `about=` of rot/scale: a point, or "center"/"base"/"origin" of the mesh bounds (default origin).
fn about_point(mesh: &PolyMesh, about: Option<&Val>, ctx: &str) -> Result<Vec3, String> {
    about.map_or(Ok(Vec3::ZERO), |v| Ok(v.as_pivot(ctx)?.resolve(mesh)))
}

/// Lay an extrude2d result (profile in XY, extruded along Z) onto another plane:
/// "xz" = profile (x,z), extruded along +Y; "yz" = profile (y,z), extruded along +X.
fn orient_profile_plane(m: &mut PolyMesh, plane: Option<&Val>, ctx: &str) -> Result<(), String> {
    match plane
        .map(|v| v.as_str(ctx))
        .transpose()?
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        None | Some("xy") => {}
        Some("xz") => {
            // (u,v,w) -> (u,-w,v) -> mirror Y -> (u,w,v); scale() fixes the winding.
            m.rotate_deg(90.0, 0.0, 0.0);
            m.scale(Vec3::new(1.0, -1.0, 1.0));
        }
        Some("yz") => {
            // (u,v,w) -> (u,-w,v) -> (w,u,v): a proper rotation.
            m.rotate_deg(90.0, 0.0, 0.0);
            m.rotate_deg(0.0, 0.0, 90.0);
        }
        Some(other) => {
            return Err(format!(
                "{ctx}: plane must be \"xy\", \"xz\" or \"yz\", got \"{other}\""
            ))
        }
    }
    Ok(())
}

fn check_finite(v: f64, ctx: &str) -> Result<f64, String> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(format!("{ctx}: non-finite numeric result ({v})"))
    }
}

/// The axis of radial and deform, given by keyword or position: z when absent, else the first
/// letter of a string, as mirror and align read it; the kernel refuses a letter other than x, y or
/// z. Any other value used to mean z.
fn axis_letter(v: Option<&Val>, ctx: &str) -> Result<char, String> {
    let got = match v {
        None => return Ok('z'),
        Some(Val::Str(s) | Val::BareAxis(s)) => {
            return s
                .chars()
                .next()
                .ok_or_else(|| format!("{ctx}: invalid axis '' (use x, y, z)"))
        }
        // A variable or part given as the axis arrives here as that value (bare x|y|z never does).
        Some(Val::Num(n)) => n.to_string(),
        Some(Val::Bool(b)) => b.to_string(),
        Some(Val::List(_) | Val::Num3(_)) => "a list".to_string(),
        Some(Val::Mesh(_)) => "a mesh".to_string(),
        Some(Val::Anim(_)) => "an animation".to_string(),
        Some(Val::Lambda(_)) => "a function".to_string(),
    };
    Err(format!("{ctx}: invalid axis: got {got}, not x, y or z (quote the axis if a variable or part has that name)"))
}

/// The shear displacement direction for `deform("shear", ...)`: defaults to `x` for `axis=z`
/// and `z` for `axis=x|y`; accepts `x|y|z`, `+x|+y|+z`, or `-x|-y|-z`.
fn shear_dir(v: Option<&Val>, axis: char, ctx: &str) -> Result<(char, f64), String> {
    let default_dir = match axis.to_ascii_lowercase() {
        'x' | 'y' => 'z',
        _ => 'x',
    };
    let got = match v {
        None => return Ok((default_dir, 1.0)),
        Some(Val::Str(s) | Val::BareAxis(s)) => {
            let trimmed = s.trim();
            let (sign, rest) = if let Some(r) = trimmed.strip_prefix('-') {
                (-1.0, r)
            } else if let Some(r) = trimmed.strip_prefix('+') {
                (1.0, r)
            } else {
                (1.0, trimmed)
            };
            let ch = rest.chars().next().ok_or_else(|| {
                format!("{ctx}: invalid shear dir '{s}' (use x, y, z, -x, -y, -z)")
            })?;
            if rest.len() != ch.len_utf8() || !matches!(ch.to_ascii_lowercase(), 'x' | 'y' | 'z') {
                return Err(format!(
                    "{ctx}: invalid shear dir '{s}' (use x, y, z, -x, -y, -z)"
                ));
            }
            return Ok((ch.to_ascii_lowercase(), sign));
        }
        Some(Val::Num(n)) => n.to_string(),
        Some(Val::Bool(b)) => b.to_string(),
        Some(Val::List(_) | Val::Num3(_)) => "a list".to_string(),
        Some(Val::Mesh(_)) => "a mesh".to_string(),
        Some(Val::Anim(_)) => "an animation".to_string(),
        Some(Val::Lambda(_)) => "a function".to_string(),
    };
    Err(format!(
        "{ctx}: invalid shear dir: got {got}, not x, y or z (quote the axis if a variable or part has that name)"
    ))
}

/// Result of a new maths function: an error if not finite (as `sqrt`), and `0.0` for `-0.0`.
fn finite_result(v: f64, ctx: &str) -> Result<Val, String> {
    Ok(Val::Num(pipe_expr::no_negative_zero(check_finite(v, ctx)?)))
}

/// SplitMix64 finaliser: every input bit affects every output bit.
fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// A `rand` argument must be a whole number within 2^32. Platform maths (`sin`, `cos`, `atan2`, `pow`)
/// can differ in the last bit between native and WASM; below 2^32 that cannot turn one whole number into
/// another, so such a value passed straight in fails on at least one target (from 2^52 up every double is
/// whole). A whole number computed from it (`round`, a subtraction) can still differ between targets.
/// The message leaves the value out: the targets print it with different digits.
fn rand_arg(v: f64, arg: &str, ctx: &str) -> Result<f64, String> {
    if v.fract() == 0.0 && v.abs() <= 4_294_967_296.0 {
        Ok(v)
    } else {
        Err(format!("{ctx}: {arg} must be a whole number from -2^32 to 2^32, such as a loop index or a literal seed"))
    }
}

/// `rand(i, seed)`: a number in `[0, 1)` fixed by its two arguments. There is no generator state,
/// so the same arguments give the same number on every run and platform, whatever the call order.
fn seeded_rand(i: f64, seed: f64) -> f64 {
    let h = mix64(
        pipe_expr::no_negative_zero(i).to_bits()
            ^ mix64(pipe_expr::no_negative_zero(seed).to_bits()),
    );
    (h >> 11) as f64 / (1u64 << 53) as f64
}

fn edit_distance(a: &str, b: &str) -> usize {
    let ab: Vec<char> = a.chars().collect();
    let bb: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=bb.len()).collect();
    let mut curr = vec![0usize; bb.len() + 1];
    for (i, &ca) in ab.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in bb.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[bb.len()]
}

fn check_allowed_kwargs(kw: &KwArgs, allowed: &[&str], ctx: &str) -> Result<(), String> {
    if kw.is_empty() {
        return Ok(());
    }
    let mut unknown: Vec<&str> = kw.keys().filter(|k| !allowed.contains(k)).collect();
    if unknown.is_empty() {
        return Ok(());
    }
    unknown.sort_unstable();
    let first = unknown[0];
    let suggestion = allowed
        .iter()
        .map(|&cand| (edit_distance(first, cand), cand))
        .filter(|&(d, _)| d <= 2)
        .min_by_key(|&(d, _)| d)
        .map(|(_, cand)| format!(" — did you mean '{cand}'?"))
        .unwrap_or_default();
    if allowed.is_empty() {
        Err(format!(
            "{ctx}: unknown keyword argument '{first}' (accepts positional arguments only)"
        ))
    } else {
        Err(format!(
            "{ctx}: unknown keyword argument '{first}'{suggestion} (valid: {})",
            allowed.join(", ")
        ))
    }
}

fn resolve_circular_segs(
    scene: &mut Scene,
    op: &str,
    radius: f64,
    requested: usize,
    lo: usize,
    default_hi: usize,
) -> usize {
    if let Some(tol) = scene.chord_tol() {
        let max_segs = schnapps_core::primitives::MAX_CHORD_SEGS;
        let (segs, capped) =
            schnapps_core::primitives::segs_for_chord_tol(radius, tol, requested, max_segs);
        if capped {
            let achieved = radius * (1.0 - (std::f64::consts::PI / (max_segs as f64)).cos());
            scene.record_chord_cap_exceeded(format!(
                "{op}: chord_tol={tol} on r={radius:.4} requires > {max_segs} segs (capped at {max_segs}, achieved deviation {achieved:.6})"
            ));
        }
        segs.max(lo)
    } else {
        warn_if_clamped(scene, op, "segs", requested, lo, default_hi);
        requested.clamp(lo, default_hi)
    }
}

fn warn_if_clamped(
    scene: &mut Scene,
    op: &str,
    param: &str,
    requested: usize,
    lo: usize,
    hi: usize,
) {
    if requested < lo || requested > hi {
        let clamped = requested.clamp(lo, hi);
        scene.push_warning(format!(
            "{op}: {param}={requested} clamped to {clamped} (supported range {lo}..={hi})"
        ));
    }
}

fn warn_if_clamped_f64(scene: &mut Scene, op: &str, param: &str, requested: f64, lo: f64, hi: f64) {
    if requested.is_finite() && (requested < lo || requested > hi) {
        let clamped = requested.clamp(lo, hi);
        scene.push_warning(format!(
            "{op}: {param}={requested} clamped to {clamped} (supported range {lo}..={hi})"
        ));
    }
}

fn warn_if_outside_range(
    scene: &mut Scene,
    ctx: &str,
    param: &str,
    values: &[f32],
    lo: f32,
    hi: f32,
    hint: &str,
) {
    if values.iter().all(|&v| v >= lo && v <= hi) {
        return;
    }
    let show = |vs: &[f32]| {
        vs.iter()
            .map(|v| format!("{v}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let clamped: Vec<f32> = values.iter().map(|&v| v.clamp(lo, hi)).collect();
    let (requested, clamped_str) = if values.len() == 1 {
        (show(values), show(&clamped))
    } else {
        (
            format!("({})", show(values)),
            format!("({})", show(&clamped)),
        )
    };
    let range_desc = if hi.is_infinite() {
        format!("must be >= {lo}")
    } else {
        format!("supported range {lo}..{hi}")
    };
    scene.push_warning(format!(
        "{ctx}: {param}={requested} clamped to {clamped_str} ({range_desc}{hint})"
    ));
}

fn warn_if_outside_unit(scene: &mut Scene, ctx: &str, param: &str, values: &[f32]) {
    let hint = match param {
        "color" | "low" | "high" | "shadow" if values.iter().any(|&v| v > 1.0) => {
            "; divide 0-255 values by 255"
        }
        "emissive" if values.iter().any(|&v| v > 1.0) => {
            "; use emissive_strength= for a brighter glow"
        }
        _ => "",
    };
    warn_if_outside_range(scene, ctx, param, values, 0.0, 1.0, hint);
}

/// Maximum number of positional arguments each function accepts.
fn max_call_positional(name: &str) -> Option<usize> {
    Some(match name {
        "sqrt" | "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "abs" | "deg"
        | "rad" => 1,
        "atan2" => 2,
        "floor" | "ceil" | "round" => 1,
        "pow" | "rand" => 2,
        "noise" => 4,
        "scatter" => 4,
        "clamp" | "lerp" | "smoothstep" | "linspace" => 3,
        "sign" | "exp" | "log" | "rev" => 1,
        "hypot" => 2,
        "len" | "sum" => 1,
        "arc" => 6,
        "range" => 3,
        "bezier" => 2,
        "nurbs" | "bspline" => 3,
        "spline" | "curve" => 3,
        "clearance" | "section" | "section_loops" | "section_area" => 2,
        "swing_clear" => 7,
        "slide_clear" => 6,
        "grounded" => 3,
        "connected" => 2,
        "volume" | "size_x" | "size_y" | "size_z" => 1,
        "rect2d" | "rrect" => 4,
        "circle2d" => 2,
        "ellipse2d" | "ellipse" | "slot2d" | "regpoly2d" | "lens" => 3,
        "superellipse" => 4,
        "fillet2d" => 3,
        "chamfer2d" => 2,
        "offset2d" => 4,
        "perforate2d" => 3,
        "union2d" | "cut2d" | "intersect2d" => 2,
        "smooth_add" | "sadd" | "smooth_cut" | "scut" | "smooth_intersect" | "sintersect" => 4,
        "repair" => 4,
        "features" | "facts" => 1,
        "checkpoint" | "rollback" | "del" | "remove" | "units" | "unit" | "chord_tol" | "axes" => 1,
        "undo" => 0,
        "bake_ao" | "bake_wear" | "bake_ao_tex" => 0,
        "bake_normal" => 2,
        "box" => 3,
        "cyl" | "cylinder" | "prism" => 4,
        "cone" | "frustum" => 4,
        "sphere" => 2,
        "blob" => 1,
        "ellipsoid" => 5,
        "capsule" => 4,
        "icosphere" => 2,
        "torus" => 3,
        "revolve" => 2,
        "arc_tube" => 7,
        "tube" => 3,
        "extrude2d" => 3,
        "pipe" | "hollow_cyl" => 5,
        "loft" => 3,
        "sheet" => 3,
        "nurbs_surface" => 7,
        "facets" => 3,
        "thread" | "helix" => 5,
        "sweep" => 2,
        "text3d" | "text" => 4,
        "gear" => 7,
        "bevel_gear" => 6,
        "worm" => 4,
        "heightfield" => 4,
        "conform" => 5,
        "knurl" => 2,
        "web" => 3,
        "load_csv" => 3,
        "load_json" => 2,
        "load_scene" | "load_solid" => 2,
        "load" | "import" => 3,
        "pivot" | "group" | "parent" => 2,
        "camera" => 4,
        "light" => 5,
        "sun" => 4,
        "box_uv" => 3,
        "offset" => 2,
        "smooth" => 3,
        "flat" => 1,
        "between" | "facing" | "rename" => 2,
        "collider" => 2,
        "occluder" => 1,
        "empty" => 4,
        "refimage" | "anim" => 2,
        "slope" => 2,
        "include" => 1,
        "tangents" => 4,
        "decal_anchor" | "anchor" => 6,
        _ => return None,
    })
}

/// Most positional arguments each pipeline op reads (not counting the piped mesh).
fn max_pipe_positional(op_name: &str) -> Option<usize> {
    Some(match op_name {
        "add" | "union" | "cut" | "sub" | "diff" | "intersect" => 1,
        "smooth_add" | "sadd" | "smooth_cut" | "scut" | "smooth_intersect" | "sintersect" => 3,
        "repair" => 3,
        "fillet2d" => 2,
        "chamfer2d" => 1,
        "offset2d" => 3,
        "perforate2d" => 2,
        "union2d" | "cut2d" | "intersect2d" => 1,
        "extrude2d" => 2,
        "hull" => 0,
        "merge" => 0,
        "box_uv" => 2,
        "offset" => 1,
        "bevel" => 4,
        "shell" | "extrude" | "subsurf" | "subdiv" => 2,
        "inset" => 3,
        "move" | "translate" | "rot" | "rotate" | "scale" => 3,
        "color" => 4,
        "align_z0" => 1,
        "align" => 3,
        "on" | "place_on" => 2,
        "conform" | "shrinkwrap" => 2,
        "mat" | "material" => 5,
        "mirror" => 2,
        "pattern_linear" | "array" | "pattern_radial" | "radial" => 3,
        "along" => 2,
        "groove" => 1,
        "decimate" | "lod" | "remesh" | "group" | "parent" => 1,
        "flat" => 0,
        "flex" => 2,
        "pivot" => 1,
        "smooth" | "unwrap" | "uv" => 2,
        "uvbox" => 1,
        "uvplanar" => 3,
        "uvrect" => 4,
        "tangents" => 3,
        "decal_anchor" | "anchor" => 6,
        "vcolor" | "bake_color" => 1,
        "noise" => 3,
        "nudge" => 2,
        "join" => 1,
        "solidify" | "deform" | "bisect" => 5,
        "intent" => 4,
        "imprint" => 2,
        "grid_on" => 5,
        _ => return None,
    })
}

fn check_positional_count(
    n: usize,
    max: Option<usize>,
    allowed_kw: Option<&[&str]>,
    ctx: &str,
) -> Result<(), String> {
    let Some(max) = max else { return Ok(()) };
    if n <= max {
        return Ok(());
    }
    let kws = match allowed_kw {
        Some(k) if !k.is_empty() => format!("; keywords: {}", k.join(", ")),
        _ => String::new(),
    };
    Err(format!(
        "{ctx}: takes at most {max} positional argument(s), got {n}{kws}"
    ))
}

/// `slots` names the parameter each positional argument fills, in order. Fails when there are more
/// positional arguments than slots, or when a filled slot's parameter is also given by keyword. Such
/// an argument used to be ignored: deform("curve", path=p, "x") warped along z.
fn check_positional_slots(n: usize, slots: &[&str], kw: &KwArgs, ctx: &str) -> Result<(), String> {
    if n > slots.len() {
        return Err(format!(
            "{ctx}: takes at most {} positional argument(s) ({}), got {n}",
            slots.len(),
            slots.join(", ")
        ));
    }
    match slots[..n].iter().find(|s| kw.contains_key(s)) {
        Some(s) => Err(format!(
            "{ctx}: parameter '{s}' passed both positionally and by keyword (positional order: {})",
            slots.join(", ")
        )),
        None => Ok(()),
    }
}

const CALL_NAMES: &[&str] = &[
    "box",
    "blob",
    "cyl",
    "cylinder",
    "prism",
    "cone",
    "frustum",
    "sphere",
    "icosphere",
    "torus",
    "revolve",
    "arc_tube",
    "tube",
    "extrude2d",
    "pipe",
    "hollow_cyl",
    "loft",
    "sheet",
    "facets",
    "thread",
    "helix",
    "sweep",
    "text3d",
    "text",
    "gear",
    "bevel_gear",
    "worm",
    "heightfield",
    "knurl",
    "web",
    "conform",
    "load_csv",
    "load_json",
    "load",
    "import",
    "load_scene",
    "load_solid",
    "include",
    "slope",
    "bezier",
    "nurbs",
    "bspline",
    "rect2d",
    "circle2d",
    "ellipse2d",
    "slot2d",
    "regpoly2d",
    "fillet2d",
    "chamfer2d",
    "offset2d",
    "perforate2d",
    "union2d",
    "cut2d",
    "intersect2d",
    "clearance",
    "swing_clear",
    "slide_clear",
    "grounded",
    "connected",
    "section",
    "section_loops",
    "section_area",
    "volume",
    "size_x",
    "size_y",
    "size_z",
    "features",
    "facts",
    "checkpoint",
    "rollback",
    "undo",
    "bake_ao",
    "bake_wear",
    "bake_ao_tex",
    "bake_normal",
    "units",
    "axes",
    "unit",
    "chord_tol",
    "del",
    "remove",
    "group",
    "parent",
    "inst",
    "instance",
    "between",
    "facing",
    "rename",
    "collider",
    "occluder",
    "empty",
    "refimage",
    "anim",
    "tangents",
    "decal_anchor",
    "anchor",
    "sqrt",
    "exp",
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "atan2",
    "abs",
    "deg",
    "rad",
    "floor",
    "ceil",
    "round",
    "min",
    "max",
    "clamp",
    "pow",
    "rand",
    "noise",
    "scatter",
    "len",
    "sum",
    "arc",
];

const PIPE_OP_NAMES: &[&str] = &[
    "add",
    "union",
    "cut",
    "sub",
    "diff",
    "intersect",
    "smooth_add",
    "sadd",
    "smooth_cut",
    "scut",
    "smooth_intersect",
    "sintersect",
    "repair",
    "fillet2d",
    "chamfer2d",
    "offset2d",
    "perforate2d",
    "union2d",
    "cut2d",
    "intersect2d",
    "extrude2d",
    "bevel",
    "shell",
    "offset",
    "extrude",
    "inset",
    "subsurf",
    "subdiv",
    "move",
    "translate",
    "rot",
    "rotate",
    "scale",
    "align_z0",
    "align",
    "on",
    "place_on",
    "conform",
    "shrinkwrap",
    "mat",
    "material",
    "color",
    "mirror",
    "pattern_linear",
    "array",
    "pattern_radial",
    "radial",
    "along",
    "groove",
    "decimate",
    "lod",
    "smooth",
    "flat",
    "solidify",
    "deform",
    "unwrap",
    "uv",
    "uvbox",
    "uvplanar",
    "uvrect",
    "tangents",
    "decal_anchor",
    "anchor",
    "vcolor",
    "bake_color",
    "noise",
    "remesh",
    "bisect",
    "imprint",
    "grid_on",
    "pivot",
    "group",
    "parent",
    "flex",
    "nudge",
    "join",
    "intent",
];

/// Render commands can look like typos for unrelated functions such as `sin`.
const RENDER_SCENE_NAMES: &[&str] = &[
    "camera",
    "light",
    "lamp",
    "sun",
    "spot",
    "point_light",
    "spot_light",
    "sun_light",
    "area_light",
    "env",
    "sky",
    "world",
];
const RENDER_SCENE_HINT: &str = " (frame a preview with the native CLI `schnapps render --camera frame.json --out preview.png scene.schnapps`. \
     Add lights in a renderer such as Jolteon)";

/// Tilt/slant/shear verbs can look like typos for unrelated names (`lean` -> `len`, `shear` -> `shell`).
const LEAN_TRANSFORM_NAMES: &[&str] = &["lean", "tilt", "slant", "skew", "shear"];
const LEAN_TRANSFORM_HINT: &str = " (use rot(rx, ry, rz) to tilt rigidly, or | deform(\"shear\", axis=z, angle=15, dir=x) / | deform(\"bend\", axis=z, angle=30) to slant or curve geometry)";

/// Deform modes called directly as functions or pipe ops (`bend` -> `bevel` without a hint).
const DEFORM_MODE_NAMES: &[&str] = &["bend", "twist", "taper"];

/// " — did you mean 'x'?" for the closest known name, plus the full list of accepted names.
fn unknown_name_hint(name: &str, known: &[&str]) -> String {
    // Meaning beats spelling: `cube` is one edit from `tube`, but it means `box`.
    match crate::repair::synonym(name) {
        Some(crate::repair::Synonym::Rename(k)) => {
            return format!(" (did you mean '{k}'?); accepted: {}", known.join(", "))
        }
        Some(crate::repair::Synonym::Hint(h)) => return format!(" ({h})"),
        None => {}
    }
    let lower = name.to_lowercase();
    let suggestion = if RENDER_SCENE_NAMES.contains(&lower.as_str()) {
        RENDER_SCENE_HINT.to_string()
    } else if LEAN_TRANSFORM_NAMES.contains(&lower.as_str()) {
        LEAN_TRANSFORM_HINT.to_string()
    } else if DEFORM_MODE_NAMES.contains(&lower.as_str()) {
        format!(
            " (use | deform(\"{lower}\", axis=z, ...); run inspect(topic=\"deform\") for options)"
        )
    } else {
        let best = known.iter().map(|k| (edit_distance(&lower, k), *k)).min();
        match best {
            Some((d, k)) if d <= 2.max(name.len() / 3) => format!(" (did you mean '{k}'?)"),
            _ => String::new(),
        }
    };
    format!("{suggestion}; accepted: {}", known.join(", "))
}

/// Append a compact 1-line usage signature when a progressive-topic op fails so agents can self-correct without an extra `inspect(topic=...)` turn.
fn attach_topic_usage_hint(name: &str, err: String) -> String {
    if let Some(usage) = crate::op_usage_hint(name) {
        if !err.contains("usage:") {
            return format!("{err} (usage: {usage})");
        }
    }
    err
}

/// Positional slots that take an axis name (keyword `axis=` is handled for every builtin).
fn is_axis_slot(fname: &str, i: usize) -> bool {
    matches!(
        (fname, i),
        ("mirror" | "align", 0)
            | ("turn" | "slide", 1)
            | ("follow", 3 | 4)
            | ("cyl", 3)
            | ("pipe" | "hollow_cyl", 4)
            | ("deform", 1 | 2)
    )
}

fn is_reserved_constant(name: &str) -> bool {
    matches!(name, "true" | "True" | "false" | "False" | "pi" | "PI")
}

fn is_bare_selector_kw(id: &str) -> bool {
    matches!(
        id,
        "vertical"
            | "horizontal"
            | "top_rim"
            | "bottom_rim"
            | "outer_rim"
            | "rim"
            | "sharp"
            | "seam"
            | "imprint"
            | "cut_rim"
            | "boundary"
            | "all"
            | "top"
            | "bottom"
            | "front"
            | "back"
            | "left"
            | "right"
            | "sides"
            | "side"
            | "x"
            | "y"
            | "z"
            | "min"
            | "center"
            | "mid"
            | "max"
    )
}

fn is_builtin_name(name: &str) -> bool {
    CALL_NAMES.contains(&name)
        || PIPE_OP_NAMES.contains(&name)
        || matches!(name, "def" | "assert" | "for" | "in" | "range")
        || is_keyword(name)
        || is_reserved_constant(name)
}

/// Words of conditional / boolean expressions (`a if c else b`, `and`, `or`, `not`).
fn is_keyword(name: &str) -> bool {
    matches!(name, "if" | "else" | "and" | "or" | "not")
}

fn allowed_call_kwargs(name: &str) -> Option<&'static [&'static str]> {
    Some(match name {
        "sqrt" | "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "abs" | "deg"
        | "rad" => &["x"],
        "atan2" => &["y", "x"],
        "floor" | "ceil" | "round" => &["x"],
        "min" | "max" => &[],
        "clamp" => &["x", "lo", "hi"],
        "lerp" => &["a", "b", "t"],
        "smoothstep" => &["edge0", "edge1", "e0", "e1", "x"],
        "sign" | "exp" | "log" => &["x"],
        "hypot" => &["a", "b", "x", "y"],
        "linspace" => &["start", "a", "stop", "b", "n", "count"],
        "rev" => &["xs", "list"],
        "pow" => &["base", "exp"],
        "rand" => &["i", "seed"],
        "noise" => &["x", "y", "z", "seed"],
        "scatter" => &["part", "mesh", "p", "count", "n", "seed", "faces", "tag"],
        "len" | "sum" => &["xs", "list"],
        "arc" => &["cx", "cy", "r", "a0", "a1", "segs", "segments", "z"],
        "bezier" => &["points", "pts", "segs", "segments"],
        "nurbs" | "bspline" => &[
            "points", "pts", "degree", "deg", "segs", "segments", "weights",
        ],
        "spline" | "curve" => &["points", "pts", "segs", "segments", "n", "closed"],
        "clearance" => &["a", "b", "analytic"],
        "swing_clear" => &[
            "moving", "part", "a", "obstacle", "other", "b", "origin", "pivot", "at", "axis",
            "deg", "angle", "max_deg", "steps", "tol",
        ],
        "slide_clear" => &[
            "moving", "part", "a", "obstacle", "other", "b", "dir", "axis", "dist", "distance",
            "steps", "tol",
        ],
        "grounded" => &["part", "p", "z", "tol"],
        "connected" => &["part", "p", "tol"],
        "section" | "section_loops" | "section_area" => &["part", "p", "z"],
        "volume" | "size_x" | "size_y" | "size_z" => &["part", "p"],
        "rect2d" | "rrect" => &[
            "w", "width", "h", "height", "at", "center", "r", "radius", "segs", "segments",
        ],
        "circle2d" => &["r", "radius", "at", "center", "segs", "segments"],
        "ellipse2d" | "ellipse" => &["rx", "ry", "at", "center", "segs", "segments"],
        "superellipse" => &[
            "a", "rx", "b", "ry", "n", "exp", "segs", "segments", "at", "center",
        ],
        "lens" => &[
            "a", "length", "l", "b", "width", "w", "segs", "segments", "at", "center",
        ],
        "slot2d" => &[
            "length", "len", "l", "width", "w", "at", "center", "segs", "segments",
        ],
        "regpoly2d" => &["n", "sides", "r", "radius", "at", "center", "rot", "rotate"],
        "fillet2d" => &[
            "points", "pts", "profile", "r", "radius", "segs", "segments",
        ],
        "chamfer2d" => &["points", "pts", "profile", "d", "dist", "distance"],
        "offset2d" => &[
            "points", "pts", "profile", "d", "delta", "dist", "join", "segs", "segments",
        ],
        "perforate2d" => &[
            "points", "pts", "profile", "hole", "r", "radius", "pitch", "margin", "stagger", "segs",
            "segments", "only",
        ],
        "union2d" | "cut2d" | "intersect2d" => &["a", "b", "other"],
        "smooth_add" | "sadd" | "smooth_cut" | "scut" | "smooth_intersect" | "sintersect" => {
            &["a", "b", "other", "r", "radius", "k", "voxel_size", "size"]
        }
        "repair" => &[
            "mesh",
            "part",
            "weld_tol",
            "tol",
            "fill_holes",
            "fix_winding",
        ],
        "features" | "facts" => &["part", "p"],
        "checkpoint" | "rollback" | "del" | "remove" => &["name", "tag"],
        "bake_ao" => &[
            "samples",
            "dist",
            "strength",
            "max_edge",
            "tol",
            "budget",
            "see_through",
            "skip",
        ],
        "bake_wear" => &["edge", "cavity", "samples", "width", "show", "skip"],
        "bake_ao_tex" => &[
            "size",
            "margin",
            "samples",
            "dist",
            "strength",
            "wear",
            "edge",
            "cavity",
            "wear_samples",
            "width",
            "see_through",
        ],
        "bake_normal" => &["from", "to", "size", "margin", "cage", "uv"],
        "group" => &["path", "name", "parts", "children", "pivot"],
        "parent" => &["child", "part", "parent"],
        "inst" | "instance" => &[
            "part", "mesh", "proto", "at", "pos", "rot", "rotate", "scale", "group", "parent",
            "name",
        ],
        "units" | "unit" => &["name", "unit"],
        "axes" => &["up"],
        "chord_tol" => &["tol", "tolerance", "error"],
        "undo" | "range" => &[],
        "box" => &[
            "sx", "x", "w", "width", "sy", "y", "d", "depth", "sz", "z", "h", "height", "rot",
            "rotate", "at", "center", "z0",
        ],
        "cyl" | "cylinder" | "prism" => &[
            "r", "radius", "h", "height", "len", "length", "segs", "segments", "sides", "axis",
            "rot", "rotate", "at", "center", "z0",
        ],
        "cone" | "frustum" => &[
            "r0", "r_bot", "r_bottom", "r1", "r_top", "h", "height", "segs", "segments", "axis",
            "rot", "rotate", "at", "center", "z0",
        ],
        "sphere" => &[
            "r", "radius", "segs", "segments", "rings", "rot", "rotate", "at", "center", "z0",
        ],
        "blob" => &[
            "prims", "k", "res", "voxel", "tris", "noise", "pits", "honey", "seed", "on", "gap",
            "rot", "rotate", "at", "center", "z0",
        ],
        "ellipsoid" => &[
            "rx", "ry", "rz", "segs", "segments", "rings", "rot", "rotate", "at", "center", "z0",
        ],
        "capsule" => &[
            "r", "radius", "h", "height", "len", "length", "segs", "segments", "axis", "rot",
            "rotate", "at", "center", "z0",
        ],
        "icosphere" => &[
            "r",
            "radius",
            "subdiv",
            "subdivisions",
            "level",
            "levels",
            "rot",
            "rotate",
            "at",
            "center",
            "z0",
        ],
        "torus" => &[
            "R", "major", "r", "minor", "segs", "segments", "rings", "rot", "rotate", "at",
            "center", "z0", "axis",
        ],
        "revolve" => &[
            "profile", "points", "pts", "segs", "segments", "closed", "axis", "rot", "rotate",
            "at", "center", "z0",
        ],
        "arc_tube" => &[
            "center",
            "at",
            "rx",
            "r_x",
            "rz",
            "r_z",
            "start",
            "start_deg",
            "a0",
            "end",
            "end_deg",
            "a1",
            "r",
            "tube_r",
            "radius",
            "segs",
            "segments",
            "arc_segs",
            "rings",
            "rot",
            "rotate",
            "z0",
        ],
        "tube" => &[
            "points",
            "pts",
            "r",
            "radius",
            "segs",
            "segments",
            "closed",
            "scale_end",
            "taper",
            "scales",
            "cap",
            "rot",
            "rotate",
            "at",
            "center",
            "z0",
            "smooth",
            "bend",
        ],
        "extrude2d" => &[
            "points", "pts", "z0", "z1", "holes", "plane", "rot", "rotate", "at", "center",
        ],
        "pipe" | "hollow_cyl" => &[
            "r_out", "ro", "outer", "r", "r_in", "ri", "inner", "h", "height", "len", "length",
            "segs", "segments", "axis", "rot", "rotate", "at", "center", "z0",
        ],
        "loft" => &[
            "sections",
            "profiles",
            "segs",
            "segments",
            "thickness",
            "t",
            "wall",
            "align",
            "exact",
            "interp",
            "interpolation",
            "steps",
            "subdivs",
            "rot",
            "rotate",
            "at",
            "center",
            "z0",
        ],
        "sheet" => &[
            "rows",
            "grid",
            "points",
            "pts",
            "thickness",
            "t",
            "wall",
            "wrap_u",
            "closed",
            "open",
            "rot",
            "rotate",
            "at",
            "center",
            "z0",
        ],
        "nurbs_surface" => &[
            "grid",
            "points",
            "pts",
            "ctrl",
            "weights",
            "degree_u",
            "deg_u",
            "degree_v",
            "deg_v",
            "tol",
            "tolerance",
            "thickness",
            "t",
            "wall",
            "wrap_u",
            "closed",
            "rot",
            "rotate",
            "at",
            "center",
            "z0",
        ],
        "facets" => &[
            "points",
            "pts",
            "verts",
            "faces",
            "thickness",
            "t",
            "wall",
            "offset",
            "tags",
            "rot",
            "rotate",
            "at",
            "center",
            "z0",
        ],
        "thread" | "helix" => &[
            "r_minor", "r_min", "r_in", "r0", "r", "r_major", "r_maj", "r_out", "r1", "major",
            "minor", "pitch", "p", "turns", "n", "length", "h", "height", "segs", "segments",
            "rot", "rotate", "at", "center", "z0",
        ],
        "sweep" => &[
            "profile",
            "path",
            "closed",
            "scale_end",
            "taper",
            "scales",
            "cap",
            "twist",
            "twist_deg",
            "up",
            "frame", "roll",
            "rot",
            "rotate",
            "at",
            "center",
            "z0",
        ],
        "text3d" | "text" => &[
            "text", "size", "h", "height", "depth", "d", "t", "font", "fontfile", "rot", "rotate",
            "at", "center", "z0",
        ],
        "gear" => &[
            "teeth",
            "z",
            "n",
            "module",
            "m",
            "h",
            "height",
            "pressure_angle",
            "pa",
            "bore",
            "bore_r",
            "helix",
            "helix_angle",
            "helix_steps",
            "steps",
            "internal",
            "rim",
            "rim_thickness",
            "rot",
            "rotate",
            "at",
            "center",
            "z0",
        ],
        "bevel_gear" => &[
            "teeth",
            "z",
            "n",
            "module",
            "m",
            "cone",
            "cone_angle",
            "face_width",
            "fw",
            "w",
            "pressure_angle",
            "pa",
            "bore",
            "bore_r",
            "rot",
            "rotate",
            "at",
            "center",
            "z0",
        ],
        "worm" => &[
            "module",
            "m",
            "starts",
            "length",
            "len",
            "l",
            "h",
            "pitch_radius",
            "rp",
            "r",
            "rot",
            "rotate",
            "at",
            "center",
            "z0",
        ],
        "knurl" => &[
            "r", "radius", "h", "height", "size", "t", "thickness", "n", "depth", "d", "pattern",
            "flat", "segs", "segments", "axis", "rot", "rotate", "at", "center", "z0",
        ],
        "web" => &[
            "a", "b", "t", "thickness", "segs", "segments", "holes", "hole_segs", "rot", "rotate",
            "at", "center", "z0",
        ],
        "heightfield" => &[
            "source", "path", "file", "grid", "heights", "cell", "cell_x", "cell_y", "base",
            "base_z", "z_scale", "scale_z", "rot", "rotate", "at", "center", "z0",
        ],
        "conform" => &[
            "profile",
            "points",
            "pts",
            "onto",
            "target",
            "mesh",
            "t",
            "thickness",
            "dir",
            "direction",
            "offset",
            "rot",
            "rotate",
            "at",
            "center",
            "z0",
        ],
        "load_csv" => &["path", "file", "header", "sep", "delimiter"],
        "load_json" => &["path", "file", "key"],
        "hull" => &[
            "parts", "points", "pts", "rot", "rotate", "at", "center", "z0",
        ],
        "merge" => &["parts", "meshes", "rot", "rotate", "at", "center", "z0"],
        "camera" => &[
            "eye", "at", "pos", "target", "look_at", "up", "fov", "fov_deg", "znear", "zfar",
            "name",
        ],
        "light" => &[
            "kind",
            "type",
            "at",
            "pos",
            "target",
            "look_at",
            "color",
            "intensity",
            "inner_cone",
            "outer_cone",
            "name",
        ],
        "sun" => &["at", "pos", "dir", "target", "color", "intensity", "name"],
        "box_uv" => &["mesh", "part", "scale", "s", "axis", "rect", "atlas"],
        "offset" => &["mesh", "part", "d", "dist", "distance", "offset"],
        "load_scene" => &["path", "yup", "frames"],
        "load_solid" => &["path", "yup"],
        "load" | "import" => &[
            "path", "file", "yup", "union", "parts", "frames", "rot", "rotate", "at", "center", "z0",
        ],
        "pivot" => &["mode", "at"],
        "smooth" => &["angle", "weighted"],
        "flat" => &[],
        "between" => &["a", "b"],
        "facing" => &["dir", "deg", "angle"],
        "rename" => &["part", "name"],
        "collider" => &["part", "kind", "shape", "only", "faces", "name"],
        "occluder" => &["part", "mesh", "name"],
        "empty" => &["name", "at", "rot", "parent"],
        "refimage" => &[
            "path", "file", "view", "crop", "size", "scale", "center", "opacity", "behind", "rot",
            "flip",
        ],
        "anim" => &["name", "length", "loop"],
        "slope" => &["min", "min_deg", "max", "max_deg"],
        "include" => &["path", "file"],
        "tangents" => &["mode", "origin", "at", "axis"],
        "decal_anchor" | "anchor" => &[
            "part", "name", "size", "at", "origin", "normal", "up", "mode",
        ],
        _ => return None,
    })
}

fn allowed_pipe_kwargs(op_name: &str) -> Option<&'static [&'static str]> {
    Some(match op_name {
        "add" | "union" | "cut" | "sub" | "diff" | "intersect" => &["other", "at", "rot", "rotate"],
        "smooth_add" | "sadd" | "smooth_cut" | "scut" | "smooth_intersect" | "sintersect" => {
            &["other", "b", "r", "radius", "k", "voxel_size", "size", "at"]
        }
        "repair" => &["weld_tol", "tol", "fill_holes", "fix_winding"],
        "hull" => &[],
        "merge" => &[],
        "box_uv" => &["scale", "s", "axis", "rect", "atlas"],
        "offset" => &["d", "dist", "distance", "offset"],
        "fillet2d" => &["r", "radius", "segs", "segments"],
        "chamfer2d" => &["d", "dist", "distance"],
        "offset2d" => &["d", "delta", "dist", "join", "segs", "segments"],
        "perforate2d" => &[
            "hole", "r", "radius", "pitch", "margin", "stagger", "segs", "segments", "only",
        ],
        "union2d" | "cut2d" | "intersect2d" => &["other", "b"],
        "extrude2d" => &["z0", "z1", "holes", "rot", "rotate", "at", "center"],
        "bevel" => &[
            "edges", "select", "w", "width", "r", "radius", "segs", "segments", "shape",
        ],
        "shell" => &["t", "thickness", "wall", "open_top"],
        "extrude" => &["faces", "dist", "d"],
        "inset" => &["faces", "amt", "amount", "depth"],
        "subsurf" | "subdiv" => &["levels", "level", "n", "crease"],
        "rot" | "rotate" => &["about", "to", "from"],
        "scale" => &["about"],
        "move" | "translate" | "align_z0" | "flat" => &[],
        "color" => &["alpha", "opacity", "a", "faces", "tag"],
        "align" => &["axis", "mode", "val", "to"],
        "on" | "place_on" => &["base", "gap"],
        "conform" | "shrinkwrap" => &["target", "offset", "dir", "max_edge"],
        "mat" | "material" => &[
            "name",
            "color",
            "metallic",
            "m",
            "roughness",
            "r",
            "alpha",
            "opacity",
            "a",
            "emissive",
            "emissive_strength",
            "transmission",
            "ior",
            "double_sided",
            "embed",
            "texture",
            "map",
            "base_color_texture",
            "emissive_texture",
            "emissive_map",
            "faces",
            "tag",
        ],
        "mirror" => &["axis", "union"],
        "pattern_linear" | "array" => &["count", "n", "step", "union"],
        "pattern_radial" | "radial" => &["count", "n", "r", "radius", "axis", "union"],
        "along" => &["path", "n", "count", "step", "closed", "up", "twist", "plane"],
        "groove" => &["path", "w", "width", "d", "depth", "shape", "closed", "dir", "plane"],
        "decimate" | "lod" => &["ratio", "faces", "target_faces"],
        "smooth" => &["angle", "weighted"],
        "pivot" => &["mode", "at"],
        "solidify" => &["t", "thickness", "offset", "open_top"],
        "deform" => &[
            "mode", "axis", "dir", "path", "corners", "angle", "factor", "subdivs", "amount",
            "amp", "scale", "octaves", "seed",
            "max_edge",
        ],
        "unwrap" | "uv" => &["angle", "margin", "fn", "faces", "tag"],
        "uvbox" => &["scale", "offset", "faces"],
        "uvplanar" => &["axis", "scale", "offset", "faces"],
        "uvrect" => &["rect", "axis", "faces"],
        "tangents" => &["mode", "origin", "at", "axis"],
        "decal_anchor" | "anchor" => &["name", "size", "at", "origin", "normal", "up", "mode"],
        "vcolor" | "bake_color" => &[
            "color", "low", "high", "ramp", "axis", "sun", "shadow", "ambient", "steps", "ao",
            "faces", "tag", "multiply", "fn",
            "by", "colors", "scale", "seed", "at", "r", "range",
        ],
        "noise" => &["amp", "scale", "seed"],
        "remesh" => &["voxel_size", "size"],
        "bisect" => &["normal", "offset", "clear_inner"],
        "imprint" => &[
            "curves", "curve", "profile", "text", "faces", "tag", "closed",
        ],
        "grid_on" => &[
            "faces",
            "face",
            "sel",
            "tag",
            "du",
            "u",
            "dv",
            "v",
            "w",
            "width",
            "d",
            "depth",
            "t",
            "thickness",
            "origin",
            "at",
            "offset",
        ],
        "group" => &["path", "name", "pivot"],
        "parent" => &["part", "name"],
        "flex" => &["start", "end", "axis"],
        "nudge" => &["region", "by", "falloff", "curve", "r"],
        "join" => &["other", "weld"],
        "intent" => &["kind", "tag", "intent"],
        _ => return None,
    })
}

#[derive(Clone)]
struct MacroParam {
    name: String,
    default_range: Option<(usize, usize)>,
}

#[derive(Clone)]
struct MacroDef {
    toks: Arc<[(Tok, usize)]>,
    params: Vec<MacroParam>,
    body_start: usize,
    body_end: usize,
    /// `y_up` of the `axes()` in force where it was defined; `None` without one.
    y_up: Option<bool>,
}

const MAX_INCLUDE_DEPTH: usize = 16;

struct Parser<'a> {
    toks: Arc<[(Tok, usize)]>,
    pos: usize,
    depth: usize,
    stmts: usize,
    comp_steps: usize,
    join_bytes_left: usize,
    macro_depth: usize,
    /// `if` of the conditional whose true branch is being parsed (it ends that branch).
    macro_calls: usize,
    current_dir: Option<std::path::PathBuf>,
    include_stack: Vec<String>,
    scene: &'a mut Scene,
    /// `y_up` as this script's `axes()` set it; `None` before one.
    axes: Option<bool>,
    vars: HashMap<String, Val>,
    /// Lexical stack for macro parameters and list-comprehension loop variables, searched in
    /// reverse before `vars` to avoid `HashMap` insert/remove churn per call.
    locals: Vec<(String, Val)>,
    macros: Vec<(String, Rc<MacroDef>)>,
    last_stmt_bare_selector: Option<(usize, String, String)>,
    current_target: Option<String>,
    pending_group: Option<(String, Option<schnapps_core::Pivot>)>,
    pending_parent: Option<String>,
    pending_flex: Option<schnapps_core::Flex>,
    bool_read_depth: usize,
    consumed_reads: Vec<String>,
    refined_reads: Vec<String>,
    invariant_err: Option<crate::LangError>,
    /// Latest `mat(name, ...)` definition with arguments per name; `mat(name)` alone reuses it.
    defined_mats: HashMap<String, schnapps_core::Material>,
    /// Materials used by name before any definition, with the first place of each.
    warned_mats: Vec<(String, String)>,
    /// Lines whose `cut()` was already reported to miss the part (a macro may run it many times).
    missed_cut_lines: Vec<usize>,
    /// Parts there were at the last bake: a later clip that moves one warns.
    baked_parts: Vec<String>,
    /// Fresh `(si_ok, manifold_ok, already_stamped)` certificates for the mesh just returned by
    /// `eval_call` / `eval_macro_call`, avoiding redundant `geometry_fingerprint()` passes across
    /// `prim(...) | mat(...) | move(...)` pipelines.
    last_fresh_certs: Option<(bool, bool, bool)>,
    /// Reusable positional-argument buffers to avoid heap alloc/free on every function/pipe/macro call.
    pos_pool: Vec<Vec<Val>>,
    /// Reusable keyword-argument buffers to avoid heap alloc/free on `mat(...)` / `cyl(..., segs=...)`.
    kw_pool: Vec<KwArgs>,
}

#[inline]
/// Fan triangle count `sum(face_verts - 2)`, as `--budget` reports it.
fn mesh_tris(m: &PolyMesh) -> usize {
    m.faces
        .iter()
        .map(|f| f.verts.len().saturating_sub(2))
        .sum()
}

fn is_boolean_op(name: &str) -> bool {
    matches!(name, "add" | "union" | "cut" | "sub" | "diff" | "intersect")
}

/// Ops that rebuild the faces of a part without moving it away: they drop its per-corner colors,
/// which `carry_corner_colors` puts back. The deforms interpolate colors in their own cuts.
fn rebuilds_faces(name: &str) -> bool {
    matches!(
        name,
        "bevel"
            | "shell"
            | "offset"
            | "extrude"
            | "inset"
            | "subsurf"
            | "subdiv"
            | "solidify"
            | "repair"
            | "remesh"
            | "bisect"
            | "decimate"
            | "lod"
            | "hull"
    )
}

fn val_is_truthy(v: &Val) -> bool {
    match v {
        Val::Bool(b) => *b,
        Val::Num(n) => *n != 0.0,
        Val::Str(s) => !s.is_empty(),
        Val::List(xs) => !xs.is_empty(),
        Val::Num3(_) | Val::BareAxis(_) | Val::Mesh(_) | Val::Anim(_) | Val::Lambda(_) => true,
    }
}

fn slice_indices(len: usize, start: Option<i64>, stop: Option<i64>, step: i64) -> Vec<usize> {
    let n = len as i64;
    let clamp_idx = |v: i64, lo: i64, hi: i64| -> i64 {
        let r = if v < 0 { n + v } else { v };
        r.clamp(lo, hi)
    };
    let mut out = Vec::new();
    if step > 0 {
        let s = start.map_or(0, |v| clamp_idx(v, 0, n));
        let e = stop.map_or(n, |v| clamp_idx(v, 0, n));
        let mut i = s;
        while i < e {
            out.push(i as usize);
            i += step;
        }
    } else {
        let s = start.map_or(n - 1, |v| clamp_idx(v, -1, n - 1));
        let e = stop.map_or(-1, |v| clamp_idx(v, -1, n - 1));
        let mut i = s;
        while i > e {
            out.push(i as usize);
            i += step;
        }
    }
    out
}

fn apply_slice(
    val: Val,
    start: Option<i64>,
    stop: Option<i64>,
    step: i64,
    line: usize,
) -> Result<Val, String> {
    match val {
        Val::List(items) => {
            let idxs = slice_indices(items.len(), start, stop, step);
            Ok(Val::List(
                idxs.into_iter().map(|i| items[i].clone()).collect(),
            ))
        }
        Val::Num3(arr) => {
            let idxs = slice_indices(3, start, stop, step);
            Ok(Val::List(
                idxs.into_iter().map(|i| Val::Num(arr[i])).collect(),
            ))
        }
        Val::Str(s) => {
            let chars: Vec<char> = s.chars().collect();
            let idxs = slice_indices(chars.len(), start, stop, step);
            Ok(Val::Str(idxs.into_iter().map(|i| chars[i]).collect()))
        }
        _ => Err(format!(
            "line {line}: slicing with [start:stop:step] requires a list or string"
        )),
    }
}

fn parse_curve_points(val: &Val, ctx: &str) -> Result<(Vec<Vec3>, bool), String> {
    let Val::List(items) = val else {
        return Err(format!("{ctx}: expected list of 2D or 3D points"));
    };
    if items.is_empty() {
        return Err(format!("{ctx}: curve requires at least 2 control points"));
    }
    let is_2d = matches!(&items[0], Val::List(p) if p.len() == 2);
    let mut out = Vec::with_capacity(items.len());
    for it in items {
        match it {
            Val::List(p) if is_2d && p.len() == 2 => {
                out.push(Vec3::new(p[0].as_num(ctx)?, p[1].as_num(ctx)?, 0.0));
            }
            Val::List(p) if !is_2d && p.len() == 3 => {
                out.push(Vec3::new(
                    p[0].as_num(ctx)?,
                    p[1].as_num(ctx)?,
                    p[2].as_num(ctx)?,
                ));
            }
            Val::Num3([x, y, z]) if !is_2d => {
                out.push(Vec3::new(*x, *y, *z));
            }
            _ => {
                return Err(format!(
                    "{ctx}: expected uniform list of {} points",
                    if is_2d { "(x, y)" } else { "(x, y, z)" }
                ));
            }
        }
    }
    Ok((out, is_2d))
}

fn curve_points_to_val(pts: Vec<Vec3>, is_2d: bool) -> Val {
    Val::List(
        pts.into_iter()
            .map(|p| {
                if is_2d {
                    Val::List(vec![Val::Num(p.x), Val::Num(p.y)])
                } else {
                    Val::List(vec![Val::Num(p.x), Val::Num(p.y), Val::Num(p.z)])
                }
            })
            .collect(),
    )
}

fn parse_revolve_profile(val: &Val, ctx: &str) -> Result<Vec<(f64, f64)>, String> {
    let Val::List(items) = val else {
        return Err(format!("{ctx}: expected list of (r, z) pairs"));
    };
    let mut out = Vec::with_capacity(items.len());
    for it in items {
        match it {
            Val::List(p) if p.len() == 2 => {
                out.push((p[0].as_num(ctx)?, p[1].as_num(ctx)?));
            }
            Val::List(p) if p.len() == 3 => {
                let z_extra = p[2].as_num(ctx)?;
                if z_extra.abs() > 1e-6 {
                    return Err(format!(
                        "{ctx}: 3D revolve profile points must lie in the z=0 plane (got z={z_extra})"
                    ));
                }
                out.push((p[0].as_num(ctx)?, p[1].as_num(ctx)?));
            }
            Val::Num3([r, z, z_extra]) => {
                if z_extra.abs() > 1e-6 {
                    return Err(format!(
                        "{ctx}: 3D revolve profile points must lie in the z=0 plane (got z={z_extra})"
                    ));
                }
                out.push((*r, *z));
            }
            _ => return Err(format!("{ctx}: expected list of (r, z) pairs")),
        }
    }
    Ok(out)
}

fn collect_merge_meshes(val: &Val, out: &mut Vec<PolyMesh>, ctx: &str) -> Result<(), String> {
    match val {
        Val::Mesh(m) => {
            out.push((**m).clone());
            Ok(())
        }
        Val::List(items) => {
            for item in items {
                collect_merge_meshes(item, out, ctx)?;
            }
            Ok(())
        }
        _ => Err(format!("{ctx}: merge() expects meshes or lists of meshes")),
    }
}

fn merge_mesh_list(meshes: &[PolyMesh], ctx: &str) -> Result<PolyMesh, String> {
    if meshes.is_empty() {
        return Err(format!("{ctx}: merge() requires at least one mesh"));
    }
    let mut combined = meshes[0].clone();
    for m in &meshes[1..] {
        combined.append_mesh(m);
    }
    Ok(combined)
}

fn collect_hull_points(val: &Val, out: &mut Vec<Vec3>, ctx: &str) -> Result<(), String> {
    match val {
        Val::Mesh(m) => {
            out.extend_from_slice(&m.verts);
            Ok(())
        }
        Val::Num3([x, y, z]) => {
            out.push(Vec3::new(*x, *y, *z));
            Ok(())
        }
        Val::List(items) => {
            if items.len() == 3 && items.iter().all(|v| matches!(v, Val::Num(_))) {
                out.push(Vec3::new(
                    items[0].as_num(ctx)?,
                    items[1].as_num(ctx)?,
                    items[2].as_num(ctx)?,
                ));
                return Ok(());
            }
            for item in items {
                collect_hull_points(item, out, ctx)?;
            }
            Ok(())
        }
        _ => Err(format!(
            "{ctx}: hull() expects meshes, 3D points (x, y, z), or lists of them"
        )),
    }
}

/// Compact human-readable summary of the first operand in a boolean call token slice
/// (only called on the cold diagnostic path when a boolean perturbation occurs).
fn format_first_operand_label(toks: &[(Tok, usize)], start: usize, end: usize) -> Option<String> {
    let slice = toks.get(start..end.min(toks.len()))?;
    let mut i = 0usize;
    if matches!(slice.get(i).map(|t| &t.0), Some(Tok::LParen)) {
        i += 1;
    }
    let mut out = String::new();
    let mut depth = 0usize;
    while i < slice.len() {
        let tok = &slice[i].0;
        match tok {
            Tok::Comma if depth == 0 => break,
            Tok::RParen if depth == 0 => break,
            Tok::LParen => {
                if depth == 0 {
                    out.push_str("(...)");
                }
                depth += 1;
            }
            Tok::RParen => {
                depth = depth.saturating_sub(1);
            }
            Tok::LBracket => {
                if depth == 0 {
                    out.push_str("[...]");
                }
                depth += 1;
            }
            Tok::RBracket => {
                depth = depth.saturating_sub(1);
            }
            _ if depth > 0 => {}
            Tok::Ident(s) => out.push_str(s),
            Tok::Pipe => out.push_str(" | "),
            Tok::Eq => out.push('='),
            Tok::Num(n) => out.push_str(&format!("{n}")),
            Tok::Str(s) => out.push_str(&format!("\"{s}\"")),
            Tok::Plus => out.push('+'),
            Tok::Minus => out.push('-'),
            Tok::Star => out.push('*'),
            Tok::Slash => out.push('/'),
            _ => {}
        }
        if out.len() >= 48 {
            out.truncate(45);
            out.push_str("...");
            break;
        }
        i += 1;
    }
    let trimmed = out.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

#[inline]
fn is_smooth_boolean_op(name: &str) -> bool {
    matches!(
        name,
        "smooth_add" | "sadd" | "smooth_cut" | "scut" | "smooth_intersect" | "sintersect"
    )
}

#[inline]
fn is_sketch_pipe_op(name: &str) -> bool {
    matches!(
        name,
        "fillet2d"
            | "chamfer2d"
            | "offset2d"
            | "perforate2d"
            | "union2d"
            | "cut2d"
            | "intersect2d"
            | "extrude2d"
    )
}

/// Turn the meshes in `v` into Y-up script coordinates, or back into Z-up ones.
fn turn_val(v: &mut Val, to_y_up: bool) {
    match v {
        Val::Mesh(m) => schnapps_core::scene::turn_axes(Arc::make_mut(m), to_y_up),
        Val::List(items) => items.iter_mut().for_each(|v| turn_val(v, to_y_up)),
        _ => {}
    }
}

fn loop_2d_to_val(pts: Vec<(f64, f64)>) -> Val {
    Val::List(
        pts.into_iter()
            .map(|(x, y)| Val::List(vec![Val::Num(x), Val::Num(y)]))
            .collect(),
    )
}

fn region_2d_to_val(mut loops: Vec<Vec<(f64, f64)>>) -> Val {
    if loops.len() == 1 {
        loop_2d_to_val(loops.remove(0))
    } else {
        Val::List(loops.into_iter().map(loop_2d_to_val).collect())
    }
}

fn is_cmp_tok(t: &Tok) -> bool {
    matches!(
        t,
        Tok::EqEq | Tok::BangEq | Tok::Lt | Tok::Le | Tok::Gt | Tok::Ge
    )
}

fn eval_comparison(op: &Tok, lhs: &Val, rhs: &Val, ctx: &str) -> Result<(bool, String), String> {
    let sym = match op {
        Tok::EqEq => "==",
        Tok::BangEq => "!=",
        Tok::Lt => "<",
        Tok::Le => "<=",
        Tok::Gt => ">",
        Tok::Ge => ">=",
        _ => return Err(format!("{ctx}: expected comparison operator")),
    };
    match (lhs, rhs) {
        (Val::Num(a), Val::Num(b)) => {
            if !a.is_finite() || !b.is_finite() {
                return Err(format!(
                    "{ctx}: non-finite number in comparison ({a} {sym} {b})"
                ));
            }
            let tol = 1e-9 * (1.0 + a.abs().max(b.abs()));
            let ok = match op {
                Tok::EqEq => (a - b).abs() <= tol,
                Tok::BangEq => (a - b).abs() > tol,
                Tok::Lt => a < b,
                Tok::Le => *a <= b + 1e-12,
                Tok::Gt => a > b,
                Tok::Ge => *a >= b - 1e-12,
                _ => false,
            };
            let detail = format!("expected {a:.6} {sym} {b:.6} (delta={:+.6})", a - b);
            Ok((ok, detail))
        }
        (Val::Bool(a), Val::Bool(b)) => {
            let ok = match op {
                Tok::EqEq => a == b,
                Tok::BangEq => a != b,
                _ => {
                    return Err(format!(
                        "{ctx}: operator '{sym}' is not valid for booleans (use '==' or '!=')"
                    ))
                }
            };
            Ok((ok, format!("expected {a} {sym} {b}")))
        }
        (Val::Num3(a), Val::Num3(b)) => {
            let mut eq = true;
            for i in 0..3 {
                let (item_eq, _) =
                    eval_comparison(&Tok::EqEq, &Val::Num(a[i]), &Val::Num(b[i]), ctx)?;
                if !item_eq {
                    eq = false;
                    break;
                }
            }
            let ok = match op {
                Tok::EqEq => eq,
                Tok::BangEq => !eq,
                _ => {
                    return Err(format!(
                        "{ctx}: operator '{sym}' is not valid for lists (use '==' or '!=')"
                    ))
                }
            };
            Ok((ok, format!("expected list (len 3) {sym} list (len 3)")))
        }
        (Val::Num3(a), Val::List(b)) => {
            let av = [Val::Num(a[0]), Val::Num(a[1]), Val::Num(a[2])];
            eval_comparison(op, &Val::List(av.to_vec()), &Val::List(b.clone()), ctx)
        }
        (Val::List(a), Val::Num3(b)) => {
            let bv = [Val::Num(b[0]), Val::Num(b[1]), Val::Num(b[2])];
            eval_comparison(op, &Val::List(a.clone()), &Val::List(bv.to_vec()), ctx)
        }
        (Val::List(a), Val::List(b)) => {
            let eq = if a.len() != b.len() {
                false
            } else {
                let mut all_eq = true;
                for (x, y) in a.iter().zip(b.iter()) {
                    let (item_eq, _) = eval_comparison(&Tok::EqEq, x, y, ctx)?;
                    if !item_eq {
                        all_eq = false;
                        break;
                    }
                }
                all_eq
            };
            let ok = match op {
                Tok::EqEq => eq,
                Tok::BangEq => !eq,
                _ => {
                    return Err(format!(
                        "{ctx}: operator '{sym}' is not valid for lists (use '==' or '!=')"
                    ))
                }
            };
            Ok((
                ok,
                format!(
                    "expected list (len {}) {sym} list (len {})",
                    a.len(),
                    b.len()
                ),
            ))
        }
        (Val::Str(a) | Val::BareAxis(a), Val::Str(b) | Val::BareAxis(b)) => {
            let ok = match op {
                Tok::EqEq => a == b,
                Tok::BangEq => a != b,
                _ => {
                    return Err(format!(
                        "{ctx}: operator '{sym}' is not valid for strings (use '==' or '!=')"
                    ))
                }
            };
            Ok((ok, format!("expected \"{a}\" {sym} \"{b}\"")))
        }
        (Val::Num(_), Val::BareAxis(s)) | (Val::BareAxis(s), Val::Num(_)) => Err(format!(
            "{ctx}: expected number, got axis name '{s}' (assign a number to '{s}' before use)"
        )),
        _ => Err(format!(
            "{ctx}: cannot compare incompatible values with '{sym}'"
        )),
    }
}

#[inline]
fn is_inplace_refinement_op(name: &str) -> bool {
    matches!(
        name,
        "bevel"
            | "shell"
            | "extrude"
            | "inset"
            | "subsurf"
            | "subdiv"
            | "mat"
            | "material"
            | "color"
            | "decimate"
            | "lod"
            | "smooth"
            | "flat"
            | "solidify"
            | "deform"
            | "unwrap"
            | "uv"
            | "uvbox"
            | "uvplanar"
            | "uvrect"
            | "remesh"
            | "noise"
            | "repair"
            | "bisect"
            | "nudge"
    )
}

impl<'a> Parser<'a> {
    fn enter(&mut self) -> Result<(), String> {
        self.depth += 1;
        if self.depth > MAX_PARSE_DEPTH {
            // A bracket or call enters two parser levels (pipe, then unary), and the
            // statement itself takes the first two.
            return Err(format!(
                "line {}: expression nesting exceeds limit ({MAX_PARSE_DEPTH} parser levels). \
                 Brackets and calls use two levels each, so they can nest about {} deep; break nested expressions into named _tmp variables",
                self.line(),
                MAX_PARSE_DEPTH / 2 - 1
            ));
        }
        Ok(())
    }
    fn leave(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }
    fn peek(&self) -> &Tok {
        &self.toks[self.pos].0
    }
    fn line(&self) -> usize {
        self.toks[self.pos].1
    }
    #[inline(always)]
    fn advance(&mut self) {
        if self.pos + 1 < self.toks.len() {
            self.pos += 1;
        }
    }
    #[inline(always)]
    fn bump(&mut self) -> Tok {
        let t = self.toks[self.pos].0.clone();
        if self.pos + 1 < self.toks.len() {
            self.pos += 1;
        }
        t
    }
    fn expect(&mut self, expected: &Tok) -> Result<(), String> {
        if self.peek() == expected {
            self.advance();
            Ok(())
        } else {
            Err(format!(
                "line {}: expected {}, got {}",
                self.line(),
                expected.describe(),
                self.peek().describe()
            ))
        }
    }

    fn run_stmts(&mut self) -> Result<(), String> {
        while !matches!(self.peek(), Tok::Eof) {
            while matches!(self.peek(), Tok::Newline) {
                self.advance();
            }
            if matches!(self.peek(), Tok::Eof) {
                break;
            }
            self.stmts += 1;
            let max_stmts = self.scene.max_statements;
            if max_stmts > 0 && self.stmts > max_stmts {
                return Err(format!(
                    "script exceeds maximum statement limit ({max_stmts}). \
                     Use list comprehensions, at=[...], inst(), or split across multiple eval calls"
                ));
            }
            self.parse_stmt()?;
            if !matches!(self.peek(), Tok::Newline | Tok::Eof) {
                return Err(format!(
                    "line {}: unexpected {} after end of statement (one statement per line, or separate with ';')",
                    self.line(),
                    self.peek().describe()
                ));
            }
            while matches!(self.peek(), Tok::Newline) {
                self.advance();
            }
        }
        Ok(())
    }

    fn run(&mut self) -> Result<(), String> {
        self.run_stmts()?;
        if let Some((line, name, sel)) = self.last_stmt_bare_selector.take() {
            let fallback = self.scene.last_part_name().unwrap_or("none").to_string();
            if self.scene.strict_manifold {
                return Err(format!(
                    "line {line}: '{name} = {sel}' evaluates to selector keyword '{sel}', not a part (no part '{name}' was created; export would fall back to '{fallback}')"
                ));
            }
            self.scene.push_warning(format!(
                "line {line}: '{name} = {sel}' evaluates to selector keyword '{sel}', not a part; exporting '{fallback}'"
            ));
        }
        // A name used before its definition takes the definition that came later.
        for (name, ctx) in std::mem::take(&mut self.warned_mats) {
            match self.defined_mats.get(&name) {
                Some(mat) => {
                    self.scene.define_named_material(mat);
                }
                None => self.scene.push_warning(format!(
                    "{ctx}: mat(\"{name}\") with only a name reuses a material, but none named \"{name}\" is defined yet; \
                     using the default grey. Define it once with its arguments, e.g. mat(\"{name}\", color=(0.7,0.7,0.7), roughness=0.5) on a line of its own"
                )),
            }
        }
        for (part, mat, n) in self.scene.uvbox_untextured_faces() {
            self.scene.push_warning(format!(
                "part '{part}': {n} face(s) of textured material '{mat}' had no UVs (the image would be dropped); \
                 applied uvbox() to them. Call uvbox()/uvplanar()/uvrect() after mat(texture=) to place the image"
            ));
        }
        Ok(())
    }

    /// Point variables named after parts at the scene's current mesh, after a scene-wide edit
    /// (bake, UV fix) replaced the parts: else a later `b = a | cut(...)` reads the old `a`.

    /// The part that holds exactly this mesh (a bare part variable evaluates to its mesh).
    fn part_of(&self, mesh: &Arc<PolyMesh>) -> Option<String> {
        self.scene
            .part_names()
            .into_iter()
            .find(|n| self.scene.get_part(n).is_ok_and(|a| Arc::ptr_eq(a, mesh)))
    }

    /// Move a part to a new name, keeping its mesh (pivot, materials) and group.
    fn rename_part(&mut self, old: &str, new: &str, ctx: &str) -> Result<(), String> {
        if old == new {
            return Ok(());
        }
        if self.scene.get_part(new).is_ok() {
            return Err(format!("{ctx}: part '{new}' already exists"));
        }
        let mesh = (**self
            .scene
            .get_part(old)
            .map_err(|e| format!("{ctx}: {e}"))?)
        .clone();
        let group = self.scene.part_group(old).map(str::to_string);
        self.scene
            .set_part(new.to_string(), mesh)
            .map_err(|e| format!("{ctx}: {e}"))?;
        if let Some(g) = group {
            self.scene
                .set_part_group(new, &g)
                .map_err(|e| format!("{ctx}: {e}"))?;
        }
        self.scene.rename_part_refs(old, new);
        self.scene
            .remove_part(old)
            .map_err(|e| format!("{ctx}: {e}"))?;
        self.vars.remove(old);
        Ok(())
    }

    /// Store every finished clip of a statement's value (a list comprehension can build several).
    fn store_clips(&mut self, v: &Val, line: usize) -> Result<(), String> {
        match v {
            Val::List(items) => items.iter().try_for_each(|v| self.store_clips(v, line)),
            Val::Anim(clip) => {
                self.scene
                    .set_animation((**clip).clone())
                    .map_err(|e| format!("line {line}: {e}"))?;
                self.scene
                    .push_note(format!("line {line}: {}", clip.summary()));
                if let Some(part) = self
                    .baked_parts
                    .iter()
                    .find(|p| self.scene.clip_moves(clip, p))
                {
                    self.scene.push_warning(format!(
                        "line {line}: anim '{}' moves '{part}', which was baked earlier: it keeps the shade of the closed pose. Put bake_ao()/bake_wear()/bake_ao_tex() after every anim()", clip.name
                    ));
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// `| turn(...)`, `| slide(...)` and the other statements of a clip.
    #[inline(never)]
    fn apply_anim_op(
        &self,
        clip: &mut schnapps_core::Animation,
        op: &str,
        pos: &[Val],
        kw: &KwArgs,
        line: usize,
    ) -> Result<(), String> {
        let ctx = format!("line {line}: | {op}()");
        let slots: &[&str] = match op {
            "turn" => &["part", "axis", "keys", "ease"],
            "slide" => &["part", "dir", "keys", "ease"],
            "follow" => &["part", "leader", "ratio", "axis", "dir"],
            "aim" => &["part", "at"],
            "show" | "hide" => &["part", "time"],
            "mark" => &["name", "time"],
            _ => return Err(format!("{ctx}: a clip takes turn(), slide(), follow(), aim(), show(), hide() or mark(), not {op}()")),
        };
        check_allowed_kwargs(kw, slots, &ctx)?;
        check_positional_slots(pos.len(), slots, kw, &ctx)?;
        let arg = |i: usize| pos.get(i).or_else(|| kw.get(slots[i]));
        let need = |i: usize| arg(i).ok_or_else(|| format!("{ctx}: missing {}", slots[i]));
        if op == "mark" {
            clip.marks
                .push((need(0)?.as_str(&ctx)?.to_string(), need(1)?.as_num(&ctx)?));
            return Ok(());
        }
        let name = |v: &Val| {
            match v {
            // A bare part name evaluates to its mesh: find the part that holds it.
            Val::Mesh(m) => self.scene.part_names().into_iter()
                .find(|n| self.scene.get_part(n).is_ok_and(|a| Arc::ptr_eq(a, m)))
                .ok_or_else(|| format!("{ctx}: this mesh is not a scene part; pass the part name, e.g. {op}(\"Lid\", ...)")),
            v => v.as_str(&ctx).map(str::to_string),
        }
        };
        let direction = |i: usize, v: &Val| {
            // Face names (top, front) mean Z-up faces, so only axis letters and vectors are taken here.
            if v.as_str(&ctx)
                .is_ok_and(|s| s.trim_start_matches(['+', '-']).len() != 1)
            {
                return Err(format!(
                    "{ctx}: {} must be x, y, z, \"-x\", \"-y\", \"-z\" or a vector (x, y, z)",
                    slots[i]
                ));
            }
            Ok(parse_dir_vec(v, &ctx)?.normalized())
        };
        let part = name(need(0)?)?;
        if op == "aim" {
            clip.tracks
                .push(schnapps_core::Track::aim(part, name(need(1)?)?));
            return Ok(());
        }
        if op == "show" || op == "hide" {
            return clip
                .show(part, need(1)?.as_num(&ctx)?, op == "show")
                .map_err(|e| format!("{ctx}: {e}"));
        }
        if op == "follow" {
            let motion = match (arg(3), arg(4)) {
                (Some(_), Some(_)) => {
                    return Err(format!(
                        "{ctx}: give axis= to turn or dir= to slide, not both"
                    ))
                }
                (Some(v), _) => Some(schnapps_core::Motion::Turn(direction(3, v)?)),
                (_, Some(v)) => Some(schnapps_core::Motion::Slide(direction(4, v)?)),
                _ => None,
            };
            let ratio = arg(2).map_or(Ok(1.0), |v| v.as_num(&ctx))?;
            return clip
                .follow(&part, &name(need(1)?)?, ratio, motion)
                .map_err(|e| format!("{ctx}: {e}"));
        }
        let dir = direction(1, need(1)?)?;
        let motion = if op == "turn" {
            schnapps_core::Motion::Turn(dir)
        } else {
            schnapps_core::Motion::Slide(dir)
        };
        let wrong_keys = || {
            format!("{ctx}: keys must be [(seconds, {0}), ...], or (seconds, {0}, \"in\") with an ease of its own", if op == "turn" { "degrees" } else { "distance" })
        };
        let ease = |v: &Val| {
            schnapps_core::Ease::parse(v.as_str(&ctx)?).map_err(|e| format!("{ctx}: {e}"))
        };
        let default = arg(3).map(ease).transpose()?.unwrap_or_default();
        let Val::List(items) = need(2)? else {
            return Err(wrong_keys());
        };
        let mut keys = Vec::with_capacity(items.len());
        for (i, key) in items.iter().enumerate() {
            let Val::List(k) = key else {
                return Err(wrong_keys());
            };
            let own = match k.len() {
                2 => default,
                3 if i > 0 => ease(&k[2])?,
                3 => return Err(format!("{ctx}: an ease belongs to the key where its segment ends, and nothing ends at the first key")),
                _ => return Err(wrong_keys()),
            };
            keys.push((k[0].as_num(&ctx)?, k[1].as_num(&ctx)?, own));
        }
        clip.tracks.push(
            schnapps_core::Track::new(part, motion, &keys).map_err(|e| format!("{ctx}: {e}"))?,
        );
        Ok(())
    }

    fn map_scene_err(&mut self, ctx: &str, err: schnapps_core::SceneError) -> String {
        let typed = crate::LangError::from_scene(ctx, err);
        let msg = typed.to_string();
        if typed.is_invariant_violation() {
            self.invariant_err = Some(typed);
        }
        msg
    }

    fn parse_stmt(&mut self) -> Result<(), String> {
        let stmt_line = self.line();
        self.last_stmt_bare_selector = None;
        self.current_target = None;
        self.pending_group = None;
        self.pending_parent = None;
        self.pending_flex = None;
        self.consumed_reads.clear();
        self.refined_reads.clear();
        // Check `def name(p1, p2=default) = expr`
        if matches!(self.peek(), Tok::Ident(s) if s == "def")
            && !matches!(self.toks.get(self.pos + 1).map(|t| &t.0), Some(Tok::Eq))
        {
            return self.parse_def_stmt();
        }
        // Check `assert <expr> [, "msg"]`
        if matches!(self.peek(), Tok::Ident(s) if s == "assert")
            && !matches!(self.toks.get(self.pos + 1).map(|t| &t.0), Some(Tok::Eq))
        {
            return self.parse_assert_stmt();
        }
        if matches!(
            self.toks.get(self.pos..self.pos + 3),
            Some([(Tok::Ident(f), _), (Tok::Ident(_), _), (Tok::Ident(inkw), _)])
                if f == "for" && inkw == "in"
        ) {
            return Err(pipe_expr::statement_for_error(stmt_line));
        }
        if matches!(self.peek(), Tok::Ident(s) if s == "if")
            && !matches!(self.toks.get(self.pos + 1).map(|t| &t.0), Some(Tok::Eq))
            && !self.vars.contains_key("if")
            && self.scene.get_part("if").is_err()
        {
            return Err(pipe_expr::statement_if_error(stmt_line));
        }
        // Check `ID = expr`
        if self.pos + 1 < self.toks.len()
            && matches!(self.toks[self.pos + 1].0, Tok::Eq)
            && matches!(self.peek(), Tok::Ident(_))
        {
            let Tok::Ident(name) = self.bump() else {
                unreachable!();
            };
            if is_reserved_constant(&name) {
                return Err(format!(
                    "line {stmt_line}: cannot assign to built-in constant '{name}'"
                ));
            }
            if is_keyword(&name) {
                return Err(format!("line {stmt_line}: '{name}' is a reserved word"));
            }
            self.advance(); // '='
            self.current_target = Some(name.clone());
            let rhs_start = self.pos;
            let (val, val_certs, val_checks, val_stamped) = self.parse_pipe_certified_tracked()?;
            self.store_clips(&val, stmt_line)?;
            if crate::budget_recording() {
                if let Some(tris) = val.tri_count() {
                    crate::budget_push(stmt_line, &name, tris);
                }
            }
            let rhs_end = self.pos;
            if rhs_end == rhs_start + 1 {
                if let Tok::Ident(ref rhs_id) = self.toks[rhs_start].0 {
                    if is_bare_selector_kw(rhs_id)
                        && matches!(&val, Val::Str(s) | Val::BareAxis(s) if s == rhs_id)
                    {
                        self.last_stmt_bare_selector =
                            Some((stmt_line, name.clone(), rhs_id.clone()));
                    }
                }
            }
            let stored_val = match val {
                Val::Mesh(mut m) => {
                    if !name.starts_with('_') {
                        let set_res = if val_checks == (None, None) {
                            self.scene.set_part_certified_stamped(
                                name.clone(),
                                Arc::unwrap_or_clone(m),
                                val_certs,
                                val_stamped,
                            )
                        } else {
                            self.scene
                                .set_part_with_checks(
                                    name.clone(),
                                    Arc::unwrap_or_clone(m),
                                    val_certs,
                                    val_checks,
                                )
                                .map(|_| ())
                        };
                        set_res.map_err(|e| {
                            let ctx = format!("line {stmt_line}");
                            self.map_scene_err(&ctx, e)
                        })?;
                        if let Some((grp, pivot)) = self.pending_group.take() {
                            self.scene.set_part_group(&name, &grp).map_err(|e| {
                                let ctx = format!("line {stmt_line}");
                                self.map_scene_err(&ctx, e)
                            })?;
                            if let Some(pivot) = pivot {
                                self.scene.set_group_pivot(&grp, pivot).map_err(|e| {
                                    let ctx = format!("line {stmt_line}");
                                    self.map_scene_err(&ctx, e)
                                })?;
                            }
                        }
                        if let Some(parent) = self.pending_parent.take() {
                            self.scene.set_part_parent(&name, &parent).map_err(|e| {
                                let ctx = format!("line {stmt_line}");
                                self.map_scene_err(&ctx, e)
                            })?;
                        }
                        if let Some(flex) = self.pending_flex.take() {
                            let warning = self.scene.set_flex(&name, flex).map_err(|e| {
                                let ctx = format!("line {stmt_line}");
                                self.map_scene_err(&ctx, e)
                            })?;
                            if let Some(warning) = warning {
                                self.scene.push_warning(format!("line {stmt_line}: {warning}"));
                            }
                        }
                        crate::bare_expr::mark_provenance(
                            self.scene,
                            &name,
                            std::mem::take(&mut self.consumed_reads),
                            std::mem::take(&mut self.refined_reads),
                        );
                        // Scene already holds the winding-corrected `Arc<PolyMesh>`; only drop any
                        // stale non-mesh binding in `self.vars` so reads fall through to `scene`.
                        if !self.vars.is_empty() {
                            self.vars.remove(&name);
                        }
                        return Ok(());
                    } else {
                        if let Some((si, mf)) = val_certs {
                            if let Some(inner) = Arc::get_mut(&mut m) {
                                inner.add_certificates(si, mf);
                            }
                        }
                        Val::Mesh(m)
                    }
                }
                Val::Num(n) => {
                    if !name.starts_with('_') && n.is_finite() {
                        self.scene.set_scalar(name.clone(), n);
                    }
                    Val::Num(n)
                }
                Val::List(items)
                    if !name.starts_with('_') && items.iter().any(Val::contains_mesh) =>
                {
                    let existing = if self.scene.get_part(&name).is_ok() {
                        format!("; the earlier part '{name}' is still in the scene and will be exported")
                    } else {
                        String::new()
                    };
                    self.scene.push_warning(format!(
                        "line {stmt_line}: '{name}' holds a list of meshes, which is not a scene part and is not exported; use '{name} = union([...])' for one part, or name it '_{name}' if it is a helper{existing}"
                    ));
                    Val::List(items)
                }
                other => other,
            };
            self.vars.insert(name, stored_val);
            return Ok(());
        }
        let expr_start = self.pos;
        let (val, val_certs, val_checks, val_stamped) = self.parse_pipe_certified_tracked()?;
        self.store_clips(&val, stmt_line)?;
        match val {
            // A single standalone mesh in an empty scene is the implicit result.
            Val::Mesh(m) if self.scene.last_part_name().is_none() => {
                let set_res = if val_checks == (None, None) {
                    self.scene.set_part_certified_stamped(
                        "result",
                        Arc::unwrap_or_clone(m),
                        val_certs,
                        val_stamped,
                    )
                } else {
                    self.scene
                        .set_part_with_checks(
                            "result",
                            Arc::unwrap_or_clone(m),
                            val_certs,
                            val_checks,
                        )
                        .map(|_| ())
                };
                set_res.map_err(|e| {
                    let ctx = format!("line {stmt_line}");
                    self.map_scene_err(&ctx, e)
                })?;
                crate::bare_expr::mark_provenance(
                    self.scene,
                    "result",
                    std::mem::take(&mut self.consumed_reads),
                    std::mem::take(&mut self.refined_reads),
                );
            }
            Val::Mesh(_) => {
                let list_to_group = matches!(self.toks[expr_start].0, Tok::LBracket)
                    && self.toks[expr_start..self.pos].windows(2).any(
                        |w| matches!(&w[..], [(Tok::Pipe, _), (Tok::Ident(op), _)] if op == "group"),
                    );
                if list_to_group {
                    return Err(format!(
                        "line {stmt_line}: a list piped into group() makes a new mesh, not a group of the parts. \
                         Name the parts instead: group(\"Group\", [\"A\", \"B\"])"
                    ));
                }
                let head = match &self.toks[expr_start..self.pos] {
                    // Reading an existing part does not create geometry.
                    [(Tok::Ident(id), _)] if self.scene.has_part(id) => return Ok(()),
                    [(Tok::Ident(id), _), (Tok::Pipe, _), (Tok::Ident(op), _), rest @ ..]
                        if !id.starts_with('_') =>
                    {
                        let chained = rest.iter().any(|(t, _)| matches!(t, Tok::Pipe));
                        Some((id.as_str(), op.as_str(), chained))
                    }
                    _ => None,
                };
                return Err(crate::bare_expr::discarded_expr_error(stmt_line, head));
            }
            Val::List(items) if items.iter().any(Val::contains_mesh) => {
                return Err(format!(
                    "line {stmt_line}: standalone mesh list would be discarded. Assign it to a variable or combine it with 'part = union([...])'."
                ));
            }
            _ => {}
        }
        Ok(())
    }

    fn parse_def_stmt(&mut self) -> Result<(), String> {
        let def_line = self.line();
        self.advance(); // 'def'
        let macro_name = match self.bump() {
            Tok::Ident(s) => s,
            other => {
                return Err(format!(
                    "line {def_line}: expected macro name after 'def', got {}",
                    other.describe()
                ))
            }
        };
        // Names that became built-in in 0.5: scripts with their own `def slope(..)` keep working.
        let late = ["slope", "knurl", "web", "along", "groove", "perforate2d"];
        if is_builtin_name(&macro_name) && !late.contains(&macro_name.as_str()) {
            return Err(format!(
                "line {def_line}: cannot redefine built-in '{macro_name}' (it is a built-in op/function); pick a prefixed name such as 'my_{macro_name}' or 'k_{macro_name}'"
            ));
        }
        self.expect(&Tok::LParen)?;
        let mut params: Vec<MacroParam> = Vec::new();
        let mut seen_default = false;
        while !matches!(self.peek(), Tok::RParen | Tok::Eof) {
            let p_line = self.line();
            let pname = match self.bump() {
                Tok::Ident(s) => s,
                other => {
                    return Err(format!(
                        "line {p_line}: expected parameter name in macro '{macro_name}', got {}",
                        other.describe()
                    ))
                }
            };
            if params.iter().any(|p| p.name == pname) {
                return Err(format!(
                    "line {p_line}: duplicate parameter '{pname}' in macro '{macro_name}'"
                ));
            }
            let default_range = if matches!(self.peek(), Tok::Eq) {
                self.advance(); // '='
                let d_start = self.pos;
                let mut p_depth = 0usize;
                let mut b_depth = 0usize;
                while !matches!(self.peek(), Tok::Eof) {
                    if p_depth == 0
                        && b_depth == 0
                        && matches!(self.peek(), Tok::Comma | Tok::RParen)
                    {
                        break;
                    }
                    match self.peek() {
                        Tok::LParen => p_depth += 1,
                        Tok::RParen => p_depth = p_depth.saturating_sub(1),
                        Tok::LBracket => b_depth += 1,
                        Tok::RBracket => b_depth = b_depth.saturating_sub(1),
                        _ => {}
                    }
                    self.advance();
                }
                let d_end = self.pos;
                if d_start == d_end {
                    return Err(format!(
                        "line {p_line}: missing default expression for parameter '{pname}' in macro '{macro_name}'"
                    ));
                }
                seen_default = true;
                Some((d_start, d_end))
            } else {
                if seen_default {
                    return Err(format!(
                        "line {p_line}: non-default parameter '{pname}' follows default parameter in macro '{macro_name}'"
                    ));
                }
                None
            };
            params.push(MacroParam {
                name: pname,
                default_range,
            });
            if matches!(self.peek(), Tok::Comma) {
                self.advance();
            } else {
                break;
            }
        }
        self.expect(&Tok::RParen)?;
        self.expect(&Tok::Eq)?;
        let body_start = self.pos;
        let mut p_depth = 0usize;
        let mut b_depth = 0usize;
        while !matches!(self.peek(), Tok::Newline | Tok::Eof) {
            match self.peek() {
                Tok::LParen => p_depth += 1,
                Tok::RParen => {
                    if p_depth == 0 {
                        return Err(format!(
                            "line {}: unmatched ')' in macro '{macro_name}'",
                            self.line()
                        ));
                    }
                    p_depth -= 1;
                }
                Tok::LBracket => b_depth += 1,
                Tok::RBracket => {
                    if b_depth == 0 {
                        return Err(format!(
                            "line {}: unmatched ']' in macro '{macro_name}'",
                            self.line()
                        ));
                    }
                    b_depth -= 1;
                }
                _ => {}
            }
            self.advance();
        }
        if p_depth != 0 || b_depth != 0 {
            return Err(format!(
                "line {def_line}: unclosed delimiter in macro '{macro_name}'"
            ));
        }
        let body_end = self.pos;
        if body_start == body_end {
            return Err(format!(
                "line {def_line}: macro '{macro_name}' requires a body expression after '='"
            ));
        }
        let def = Rc::new(MacroDef {
            toks: Arc::clone(&self.toks),
            params,
            body_start,
            body_end,
            y_up: self.axes,
        });
        if let Some(existing) = self.macros.iter_mut().find(|(k, _)| k == &macro_name) {
            existing.1 = def;
        } else {
            self.macros.push((macro_name, def));
        }
        Ok(())
    }

    /// Fast path for simple leaf arguments (`Num`, `Str`, or lexical local `Ident` followed
    /// immediately by `,` or `)`) to bypass 8 parser call frames on common numeric/color/param args.
    #[inline(always)]
    fn parse_arg_expr(&mut self) -> Result<Val, String> {
        if self.depth < MAX_PARSE_DEPTH
            && self.pos + 1 < self.toks.len()
            && matches!(self.toks[self.pos + 1].0, Tok::Comma | Tok::RParen)
        {
            match &self.toks[self.pos].0 {
                Tok::Num(n) => {
                    let n = *n;
                    self.advance();
                    return Ok(Val::Num(n));
                }
                Tok::Str(s) => {
                    let s = s.clone();
                    self.advance();
                    return Ok(Val::Str(s));
                }
                Tok::Ident(id) => {
                    if let Some((_, v)) = self.locals.iter().rev().find(|(k, _)| k == id) {
                        let out = v.clone();
                        self.advance();
                        return Ok(out);
                    }
                }
                _ => {}
            }
        }
        self.parse_pipe()
    }

    fn parse_assert_stmt(&mut self) -> Result<(), String> {
        let assert_line = self.line();
        let ctx = format!("line {assert_line}: assert");
        self.advance(); // 'assert'
        let (lhs, _, _, _) = self.parse_pipe_impl(false)?;
        let (ok, detail) = if is_cmp_tok(self.peek()) {
            let op = self.bump();
            let (rhs, _, _, _) = self.parse_pipe_impl(false)?;
            eval_comparison(&op, &lhs, &rhs, &ctx)?
        } else {
            let b = lhs.as_bool(&ctx)?;
            (b, "condition evaluated to false".to_string())
        };
        let custom_msg = if matches!(self.peek(), Tok::Comma) {
            self.advance();
            Some(self.parse_pipe()?.as_str(&ctx)?.to_string())
        } else {
            None
        };
        if !ok {
            let reason = match custom_msg {
                Some(m) => format!("{m} ({detail})"),
                None => detail,
            };
            let typed = crate::LangError::InvariantViolation {
                context: format!("line {assert_line}"),
                part: "assert".to_string(),
                reason,
            };
            let msg = typed.to_string();
            self.invariant_err = Some(typed);
            return Err(msg);
        }
        Ok(())
    }

    fn parse_pipe(&mut self) -> Result<Val, String> {
        let (mut val, certs, _, stamped) = self.parse_pipe_certified_tracked()?;
        if !stamped {
            if let (Val::Mesh(ref mut m), Some((si, mf))) = (&mut val, certs) {
                if let Some(inner) = Arc::get_mut(m) {
                    inner.add_certificates(si, mf);
                }
            }
        }
        Ok(val)
    }

    #[inline]
    fn parse_pipe_certified_tracked(&mut self) -> Result<TrackedPipeVal, String> {
        self.parse_ternary_certified()
    }

    fn find_ternary_if(&self) -> Option<(usize, Option<usize>)> {
        let mut depth = 0usize;
        let mut i = self.pos;
        let mut if_pos = None;
        while i < self.toks.len() {
            match &self.toks[i].0 {
                Tok::LParen | Tok::LBracket => depth += 1,
                Tok::RParen | Tok::RBracket => {
                    if depth == 0 {
                        break;
                    }
                    depth -= 1;
                }
                Tok::Comma | Tok::Colon | Tok::Newline | Tok::Eof if depth == 0 => break,
                Tok::Ident(s) if depth == 0 && s == "for" => break,
                Tok::Ident(s) if depth == 0 && s == "if" && if_pos.is_none() => {
                    if i > self.pos {
                        if_pos = Some(i);
                    } else {
                        break;
                    }
                }
                Tok::Ident(s) if depth == 0 && s == "else" => {
                    if let Some(ip) = if_pos {
                        return Some((ip, Some(i)));
                    }
                    break;
                }
                _ => {}
            }
            i += 1;
        }
        if_pos.map(|ip| (ip, None))
    }

    fn skip_expr_tokens(&mut self) {
        let mut depth = 0usize;
        while self.pos < self.toks.len() {
            match &self.toks[self.pos].0 {
                Tok::LParen | Tok::LBracket => depth += 1,
                Tok::RParen | Tok::RBracket => {
                    if depth == 0 {
                        break;
                    }
                    depth -= 1;
                }
                Tok::Comma | Tok::Colon | Tok::Newline | Tok::Eof if depth == 0 => break,
                Tok::Ident(s) if depth == 0 && s == "for" => break,
                _ => {}
            }
            self.pos += 1;
        }
    }

    fn parse_ternary_certified(&mut self) -> Result<TrackedPipeVal, String> {
        if let Some((if_pos, else_opt)) = self.find_ternary_if() {
            return self.eval_ternary_certified(if_pos, else_opt);
        }
        self.parse_or_certified()
    }

    #[inline(never)]
    fn eval_ternary_certified(
        &mut self,
        if_pos: usize,
        else_opt: Option<usize>,
    ) -> Result<TrackedPipeVal, String> {
        let if_line = self.toks[if_pos].1;
        let Some(else_pos) = else_opt else {
            return Err(format!(
                "line {if_line}: conditional expression 'a if cond else b' is missing 'else'"
            ));
        };
        self.enter()?;
        let res = (|| {
            let a_start = self.pos;
            self.pos = if_pos + 1;
            let (cond_val, _, _, _) = self.parse_or_certified()?;
            if self.pos != else_pos {
                return Err(format!(
                    "line {}: expected 'else' after conditional expression",
                    self.line()
                ));
            }
            let else_line = self.toks[else_pos].1;
            if val_is_truthy(&cond_val) {
                self.pos = a_start;
                let then_res = self.parse_or_certified()?;
                if self.pos != if_pos {
                    return Err(format!(
                        "line {}: unexpected token before 'if'",
                        self.line()
                    ));
                }
                self.pos = else_pos + 1;
                let else_start = self.pos;
                self.skip_expr_tokens();
                if self.pos == else_start {
                    return Err(format!("line {else_line}: missing expression after 'else'"));
                }
                Ok(then_res)
            } else {
                self.pos = else_pos + 1;
                if matches!(
                    self.peek(),
                    Tok::Eof | Tok::Newline | Tok::Comma | Tok::Colon | Tok::RParen | Tok::RBracket
                ) || matches!(self.peek(), Tok::Ident(s) if s == "for")
                {
                    return Err(format!("line {else_line}: missing expression after 'else'"));
                }
                self.parse_ternary_certified()
            }
        })();
        self.leave();
        res
    }

    fn parse_or_certified(&mut self) -> Result<TrackedPipeVal, String> {
        let mut lhs = self.parse_and_certified()?;
        while matches!(self.peek(), Tok::Ident(s) if s == "or") {
            self.advance();
            if val_is_truthy(&lhs.0) {
                self.skip_bool_rhs(false);
                lhs = (Val::Bool(true), None, (None, None), false);
            } else {
                let (rhs, _, _, _) = self.parse_and_certified()?;
                lhs = (Val::Bool(val_is_truthy(&rhs)), None, (None, None), false);
            }
        }
        Ok(lhs)
    }

    fn parse_and_certified(&mut self) -> Result<TrackedPipeVal, String> {
        let mut lhs = self.parse_not_certified()?;
        while matches!(self.peek(), Tok::Ident(s) if s == "and") {
            self.advance();
            if !val_is_truthy(&lhs.0) {
                self.skip_bool_rhs(true);
                lhs = (Val::Bool(false), None, (None, None), false);
            } else {
                let (rhs, _, _, _) = self.parse_not_certified()?;
                lhs = (Val::Bool(val_is_truthy(&rhs)), None, (None, None), false);
            }
        }
        Ok(lhs)
    }

    fn skip_bool_rhs(&mut self, stop_on_or: bool) {
        let mut depth = 0usize;
        while self.pos < self.toks.len() {
            match &self.toks[self.pos].0 {
                Tok::LParen | Tok::LBracket => depth += 1,
                Tok::RParen | Tok::RBracket => {
                    if depth == 0 {
                        break;
                    }
                    depth -= 1;
                }
                Tok::Comma | Tok::Colon | Tok::Newline | Tok::Eof if depth == 0 => break,
                Tok::Ident(s)
                    if depth == 0
                        && (matches!(s.as_str(), "if" | "else" | "for")
                            || (stop_on_or && s == "or")) =>
                {
                    break;
                }
                _ => {}
            }
            self.pos += 1;
        }
    }

    fn parse_not_certified(&mut self) -> Result<TrackedPipeVal, String> {
        if matches!(self.peek(), Tok::Ident(s) if s == "not")
            && !matches!(self.toks.get(self.pos + 1).map(|t| &t.0), Some(Tok::Eq))
            && !self.locals.iter().any(|(k, _)| k == "not")
            && !self.vars.contains_key("not")
            && !self.macros.iter().any(|(k, _)| k == "not")
            && self.scene.get_part("not").is_err()
        {
            self.advance();
            let (v, _, _, _) = self.parse_not_certified()?;
            return Ok((Val::Bool(!val_is_truthy(&v)), None, (None, None), false));
        }
        self.parse_pipe_impl(true)
    }

    fn parse_pipe_impl(&mut self, allow_cmp: bool) -> Result<TrackedPipeVal, String> {
        self.enter()?;
        let head_start = self.pos;
        self.last_fresh_certs = None;
        let res = self
            .parse_add()
            .and_then(|cur| self.finish_pipe(cur, head_start, allow_cmp));
        self.leave();
        res
    }

    /// The `| op(...)` chain after a parsed head; apart so nested brackets do not recurse through its frame.
    #[inline(never)]
    fn finish_pipe(
        &mut self,
        mut cur: Val,
        head_start: usize,
        allow_cmp: bool,
    ) -> Result<TrackedPipeVal, String> {
        let head_certs = if matches!(cur, Val::Mesh(_)) {
            self.last_fresh_certs.take()
        } else {
            self.last_fresh_certs = None;
            None
        };
        let head_ident: Option<String> = if self.pos == head_start + 1 {
            if let Tok::Ident(ref id) = self.toks[head_start].0 {
                Some(id.clone())
            } else {
                None
            }
        } else {
            None
        };
        let mut used_bool_op = false;
        let mut used_refine_op = false;
        let mut pipe_certs: Option<(bool, bool)> = head_certs.map(|(s, m, _)| (s, m));
        let mut certs_stamped = head_certs.is_some_and(|(_, _, st)| st);
        let mut pipe_checks: CachedChecks =
            if let (Some(id), Val::Mesh(m)) = (head_ident.as_deref(), &cur) {
                self.scene
                    .part_checks_for_arc(id, m)
                    .unwrap_or((None, None))
            } else {
                (None, None)
            };
        let mut first_pipe = true;
        while matches!(self.peek(), Tok::Pipe) {
            self.advance();
            let line = self.line();
            let op_name: String = match self.bump() {
                Tok::Ident(s) => s,
                other => {
                    return Err(format!(
                        "line {line}: expected op name after '|', got {}",
                        other.describe()
                    ))
                }
            };
            let is_bool = is_boolean_op(&op_name)
                || is_smooth_boolean_op(&op_name)
                || op_name == "join";
            if is_inplace_refinement_op(&op_name) {
                used_refine_op = true;
            }
            if is_bool {
                self.bool_read_depth += 1;
            }
            let arg_tok_start = self.pos;
            let args_res = self.parse_call_args(&op_name);
            let arg_tok_end = self.pos;
            if is_bool {
                self.bool_read_depth = self.bool_read_depth.saturating_sub(1);
                used_bool_op = true;
            }
            let (pos_args, kw_args) = args_res?;
            if let Some((_, mdef)) = self.macros.iter().find(|(k, _)| k == &op_name) {
                let mdef = Rc::clone(mdef);
                first_pipe = false;
                pipe_certs = None;
                certs_stamped = false;
                pipe_checks = (None, None);
                let mut call_pos = Vec::with_capacity(pos_args.len() + 1);
                call_pos.push(cur);
                call_pos.extend(pos_args);
                cur = self.eval_macro_call(&op_name, &mdef, call_pos, kw_args, line)?;
                continue;
            }
            if let Val::Anim(clip) = &mut cur {
                self.apply_anim_op(clip, &op_name, &pos_args, &kw_args, line)
                    .map_err(|e| attach_topic_usage_hint(&op_name, e))?;
                first_pipe = false;
                continue;
            }
            if is_sketch_pipe_op(&op_name) {
                first_pipe = false;
                pipe_certs = None;
                certs_stamped = false;
                pipe_checks = (None, None);
                cur = self.apply_sketch_pipe_op(cur, &op_name, pos_args, kw_args, line)?;
                continue;
            }
            let was_list = matches!(cur, Val::List(_));
            if was_list && op_name == "hull" && pos_args.is_empty() && kw_args.is_empty() {
                let mut pts = Vec::new();
                collect_hull_points(&cur, &mut pts, &format!("line {line}: | hull()"))?;
                let op_id = self.scene.next_op();
                let h = schnapps_core::ops::convex_hull_points(&pts, op_id)
                    .map_err(|e| format!("line {line}: | hull(): {e}"))?;
                first_pipe = false;
                pipe_certs = Some((true, true));
                certs_stamped = false;
                pipe_checks = (None, None);
                cur = Val::Mesh(Arc::new(h));
                continue;
            }
            if was_list && op_name == "merge" && pos_args.is_empty() && kw_args.is_empty() {
                let mut meshes = Vec::new();
                collect_merge_meshes(&cur, &mut meshes, &format!("line {line}: | merge()"))?;
                let merged = merge_mesh_list(&meshes, &format!("line {line}: | merge()"))?;
                first_pipe = false;
                pipe_certs = None;
                certs_stamped = false;
                pipe_checks = (None, None);
                cur = Val::Mesh(Arc::new(merged));
                continue;
            }
            let base = match cur {
                Val::Mesh(m) => m,
                other => {
                    self.mesh_or_union(other, &format!("line {line}: pipe into '{op_name}'"), line)?
                }
            };
            if was_list
                && pos_args.is_empty()
                && kw_args.is_empty()
                && matches!(op_name.as_str(), "add" | "union")
            {
                first_pipe = false;
                pipe_certs = None;
                certs_stamped = false;
                pipe_checks = (None, None);
                cur = Val::Mesh(base);
                continue;
            }
            let in_certs = if first_pipe {
                pipe_certs.or_else(|| {
                    head_ident
                        .as_deref()
                        .and_then(|id| self.scene.part_certificates_for_arc(id, &base))
                })
            } else {
                pipe_certs
            };
            let in_checks = if first_pipe {
                head_ident
                    .as_deref()
                    .and_then(|id| self.scene.part_checks_for_arc(id, &base))
                    .unwrap_or((None, None))
            } else {
                pipe_checks
            };
            first_pipe = false;
            let mutates_geom = !matches!(
                op_name.as_str(),
                "mat"
                    | "material"
                    | "color"
                    | "smooth"
                    | "flat"
                    | "pivot"
                    | "decal_anchor"
                    | "anchor"
                    | "group"
            );
            let (next_mesh, next_certs, next_checks) = self.apply_pipe_op_certified(
                base,
                in_certs,
                in_checks,
                &op_name,
                pos_args,
                kw_args,
                line,
                head_ident.as_deref(),
                Some((arg_tok_start, arg_tok_end)),
            )?;
            pipe_certs = next_certs;
            if mutates_geom {
                certs_stamped = false;
            }
            pipe_checks = next_checks;
            cur = Val::Mesh(Arc::new(next_mesh));
        }
        if used_bool_op || used_refine_op {
            if let Some(id) = head_ident {
                if self.scene.has_part(&id) {
                    if used_bool_op {
                        self.consumed_reads.push(id);
                    } else {
                        self.refined_reads.push(id);
                    }
                }
            }
        }
        if allow_cmp && is_cmp_tok(self.peek()) {
            return self.finish_comparison(cur);
        }
        Ok((cur, pipe_certs, pipe_checks, certs_stamped))
    }

    #[inline(never)]
    fn finish_comparison(&mut self, mut cur: Val) -> Result<TrackedPipeVal, String> {
        let mut all_true = true;
        while is_cmp_tok(self.peek()) {
            let cmp_line = self.line();
            let op = self.bump();
            let (rhs, _, _, _) = self.parse_pipe_impl(false)?;
            let (ok, _) =
                eval_comparison(&op, &cur, &rhs, &format!("line {cmp_line}: comparison"))?;
            all_true = all_true && ok;
            cur = rhs;
        }
        Ok((Val::Bool(all_true), None, (None, None), false))
    }

    fn parse_add(&mut self) -> Result<Val, String> {
        let mut lhs = self.parse_mul()?;
        while matches!(self.peek(), Tok::Plus | Tok::Minus) {
            self.last_fresh_certs = None;
            let line = self.line();
            let op = self.bump();
            let rhs = self.parse_mul()?;
            if let (Val::Num(a), Val::Num(b)) = (&lhs, &rhs) {
                let v = if op == Tok::Plus { a + b } else { a - b };
                if v.is_finite() {
                    lhs = Val::Num(v);
                    continue;
                }
            }
            lhs = self.add_values(op, lhs, rhs, line)?;
        }
        Ok(lhs)
    }

    /// `+`/`-` on anything but two finite numbers; a function of its own to keep recursive frames small.
    #[inline(never)]
    fn add_values(&mut self, op: Tok, lhs: Val, rhs: Val, line: usize) -> Result<Val, String> {
        let ctx = format!("line {line}: arithmetic");
        // `"book_" + n` joins strings (and numbers) so a palette macro can
        // mint a distinct material name per colour (#445). `-` never joins.
        if op == Tok::Plus && (matches!(lhs, Val::Str(_)) || matches!(rhs, Val::Str(_))) {
            let mut text = lhs.into_concat_text(&ctx)?;
            let suffix = rhs.into_concat_text(&ctx)?;
            self.join_bytes_left = self
                .join_bytes_left
                .checked_sub(text.len().saturating_add(suffix.len()))
                .ok_or_else(|| {
                    format!("{ctx}: string joins exceed {MAX_JOIN_BYTES} bytes per evaluation")
                })?;
            text.push_str(&suffix);
            return Ok(Val::Str(text));
        }
        let v = match (op, lhs, rhs) {
            (Tok::Plus, Val::List(xs), Val::List(ys)) => {
                Val::List(pipe_expr::concat_lists(xs, ys, MAX_BATCH_POINTS, &ctx)?)
            }
            (Tok::Plus, Val::Num3([a, b, c]), Val::List(ys)) => {
                let xs = vec![Val::Num(a), Val::Num(b), Val::Num(c)];
                Val::List(pipe_expr::concat_lists(xs, ys, MAX_BATCH_POINTS, &ctx)?)
            }
            (Tok::Plus, Val::List(xs), Val::Num3([a, b, c])) => {
                let ys = vec![Val::Num(a), Val::Num(b), Val::Num(c)];
                Val::List(pipe_expr::concat_lists(xs, ys, MAX_BATCH_POINTS, &ctx)?)
            }
            (Tok::Plus, Val::Num3([a, b, c]), Val::Num3([d, e, f])) => Val::List(vec![
                Val::Num(a),
                Val::Num(b),
                Val::Num(c),
                Val::Num(d),
                Val::Num(e),
                Val::Num(f),
            ]),
            (Tok::Plus, Val::List(_) | Val::Num3(_), _)
            | (Tok::Plus, _, Val::List(_) | Val::Num3(_)) => {
                return Err(format!("{ctx}: '+' requires two numbers or two lists"));
            }
            (op, l, r) => {
                let a = l.as_num(&ctx)?;
                let b = r.as_num(&ctx)?;
                let v = if op == Tok::Plus { a + b } else { a - b };
                Val::Num(check_finite(v, &ctx)?)
            }
        };
        Ok(v)
    }

    fn parse_mul(&mut self) -> Result<Val, String> {
        let mut lhs = self.parse_unary()?;
        while matches!(
            self.peek(),
            Tok::Star | Tok::Slash | Tok::SlashSlash | Tok::Percent
        ) {
            self.last_fresh_certs = None;
            let line = self.line();
            let op = self.bump();
            let rhs = self.parse_unary()?;
            if let (Val::Num(a), Val::Num(b)) = (&lhs, &rhs) {
                let r = match op {
                    Tok::Star => Some(a * b),
                    Tok::Slash => Some(a / b),
                    Tok::SlashSlash => pipe_expr::floored_div(*a, *b),
                    _ => pipe_expr::floored_rem(*a, *b),
                };
                if let Some(v) = r {
                    if v.is_finite() {
                        lhs = Val::Num(v);
                        continue;
                    }
                }
            }
            let ctx = format!("line {line}: arithmetic");
            let a = lhs.as_num(&ctx)?;
            let b = rhs.as_num(&ctx)?;
            let r = match op {
                Tok::Star => a * b,
                Tok::Slash => a / b,
                Tok::SlashSlash => {
                    pipe_expr::floored_div(a, b).ok_or_else(|| format!("{ctx}: '//' by zero"))?
                }
                _ => pipe_expr::floored_rem(a, b).ok_or_else(|| format!("{ctx}: '%' by zero"))?,
            };
            lhs = Val::Num(check_finite(r, &ctx)?);
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Val, String> {
        self.enter()?;
        let res = if matches!(self.peek(), Tok::Minus) {
            self.last_fresh_certs = None;
            let line = self.line();
            self.bump();
            let v = self.parse_unary()?;
            match v {
                Val::Num(n) => Ok(Val::Num(-n)),
                Val::Str(ref s) | Val::BareAxis(ref s) if matches!(s.as_str(), "x" | "y" | "z") => {
                    Ok(Val::Str(format!("-{s}")))
                }
                other => Ok(Val::Num(-other.as_num(&format!("line {line}: unary '-'"))?)),
            }
        } else if matches!(self.peek(), Tok::Plus) {
            self.last_fresh_certs = None;
            self.bump();
            self.parse_unary()
        } else {
            self.parse_power()
        };
        self.leave();
        res
    }

    fn parse_power(&mut self) -> Result<Val, String> {
        let lhs = self.parse_postfix()?;
        if matches!(self.peek(), Tok::StarStar) {
            let line = self.line();
            self.bump();
            let rhs = self.parse_unary()?;
            let ctx = format!("line {line}: '**'");
            let a = lhs.as_num(&ctx)?;
            let b = rhs.as_num(&ctx)?;
            return Ok(Val::Num(check_finite(a.powf(b), &ctx)?));
        }
        Ok(lhs)
    }

    fn parse_postfix(&mut self) -> Result<Val, String> {
        let mut val = self.parse_atom()?;
        while matches!(self.peek(), Tok::LBracket) {
            let line = self.line();
            self.bump(); // '['
            let parse_opt_int = |this: &mut Self| -> Result<Option<i64>, String> {
                if matches!(this.peek(), Tok::Colon | Tok::RBracket) {
                    return Ok(None);
                }
                let v = this.parse_pipe()?;
                let f = v.as_num(&format!("line {line}: list index"))?;
                if !f.is_finite() || f.fract() != 0.0 || f.abs() > 1e12 {
                    return Err(format!(
                        "line {line}: list index must be an integer, got {f}"
                    ));
                }
                Ok(Some(f as i64))
            };
            let first = parse_opt_int(self)?;
            if matches!(self.peek(), Tok::Colon) {
                self.bump(); // first ':'
                let stop = parse_opt_int(self)?;
                let step = if matches!(self.peek(), Tok::Colon) {
                    self.bump(); // second ':'
                    parse_opt_int(self)?.unwrap_or(1)
                } else {
                    1
                };
                self.expect(&Tok::RBracket)?;
                if step == 0 {
                    return Err(format!("line {line}: slice step cannot be zero"));
                }
                val = apply_slice(val, first, stop, step, line)?;
                continue;
            }
            self.expect(&Tok::RBracket)?;
            let idx_i = first.ok_or_else(|| format!("line {line}: missing list index"))?;
            match val {
                Val::List(mut items) => {
                    let len = items.len() as i64;
                    let resolved = if idx_i < 0 { len + idx_i } else { idx_i };
                    if resolved < 0 || resolved >= len {
                        return Err(format!(
                            "line {line}: index {idx_i} out of range for list of length {len}"
                        ));
                    }
                    val = items.swap_remove(resolved as usize);
                }
                Val::Num3(arr) => {
                    let resolved = if idx_i < 0 { 3 + idx_i } else { idx_i };
                    if !(0..3).contains(&resolved) {
                        return Err(format!(
                            "line {line}: index {idx_i} out of range for list of length 3"
                        ));
                    }
                    val = Val::Num(arr[resolved as usize]);
                }
                Val::Str(s) => {
                    let chars: Vec<char> = s.chars().collect();
                    let len = chars.len() as i64;
                    let resolved = if idx_i < 0 { len + idx_i } else { idx_i };
                    if resolved < 0 || resolved >= len {
                        return Err(format!(
                            "line {line}: index {idx_i} out of range for string of length {len}"
                        ));
                    }
                    val = Val::Str(chars[resolved as usize].to_string());
                }
                other => {
                    let kind = match other {
                        Val::Num(_) => "number",
                        Val::Bool(_) => "boolean",
                        Val::Str(_) => unreachable!(),
                        Val::BareAxis(_) => "axis",
                        Val::Mesh(_) => "mesh",
                        Val::Anim(_) => "animation",
                        Val::Lambda(_) => "function",
                        Val::List(_) | Val::Num3(_) => unreachable!(),
                    };
                    return Err(format!(
                        "line {line}: cannot index into {kind} with [...] (only lists, tuples and strings are indexable)"
                    ));
                }
            }
        }
        Ok(val)
    }

    fn parse_atom(&mut self) -> Result<Val, String> {
        let line = self.line();
        match self.bump() {
            Tok::Num(n) => Ok(Val::Num(n)),
            Tok::Str(s) => Ok(Val::Str(s)),
            Tok::LParen => {
                // Check for inline lambda `(p, n) -> expr` or `(p) -> expr` (#167).
                if let Some((params, after_arrow)) = self.try_peek_paren_lambda() {
                    self.pos = after_arrow;
                    let body_start = self.pos;
                    let body_end = self.scan_lambda_body_end();
                    self.pos = body_end;
                    return Ok(Val::Lambda(LambdaDef {
                        params,
                        toks: Arc::clone(&self.toks),
                        body_start,
                        body_end,
                    }));
                }
                if matches!(self.peek(), Tok::RParen) {
                    self.advance();
                    return Ok(Val::List(Vec::new()));
                }
                let first = self.parse_arg_expr()?;
                if matches!(self.peek(), Tok::Comma) {
                    self.advance();
                    if matches!(self.peek(), Tok::RParen) {
                        self.advance();
                        return Ok(Val::List(vec![first]));
                    }
                    let second = self.parse_arg_expr()?;
                    if matches!(self.peek(), Tok::Comma) {
                        self.advance();
                        if matches!(self.peek(), Tok::RParen) {
                            self.advance();
                            return Ok(Val::List(vec![first, second]));
                        }
                        let third = self.parse_arg_expr()?;
                        if matches!(self.peek(), Tok::RParen) {
                            self.advance();
                            if let (Val::Num(a), Val::Num(b), Val::Num(c)) =
                                (&first, &second, &third)
                            {
                                return Ok(Val::Num3([*a, *b, *c]));
                            }
                            return Ok(Val::List(vec![first, second, third]));
                        }
                        let mut items = Vec::with_capacity(4);
                        items.push(first);
                        items.push(second);
                        items.push(third);
                        while matches!(self.peek(), Tok::Comma) {
                            self.advance();
                            if matches!(self.peek(), Tok::RParen) {
                                break;
                            }
                            items.push(self.parse_arg_expr()?);
                        }
                        self.expect(&Tok::RParen)?;
                        return Ok(Val::List(items));
                    }
                    self.expect(&Tok::RParen)?;
                    Ok(Val::List(vec![first, second]))
                } else {
                    self.expect(&Tok::RParen)?;
                    Ok(first)
                }
            }
            Tok::LBracket => {
                if let Some(for_pos) = self.find_list_comp_for() {
                    return self.parse_list_comp(self.pos, for_pos, line);
                }
                let mut items = Vec::new();
                while !matches!(self.peek(), Tok::RBracket | Tok::Eof) {
                    items.push(self.parse_pipe()?);
                    if matches!(self.peek(), Tok::Comma) {
                        self.advance();
                    } else {
                        break;
                    }
                }
                self.expect(&Tok::RBracket)?;
                Ok(Val::List(items))
            }
            Tok::Ident(id) => {
                // Single-parameter inline lambda `p -> expr` (#167).
                if matches!(self.peek(), Tok::Arrow) {
                    self.bump(); // '->'
                    let body_start = self.pos;
                    let body_end = self.scan_lambda_body_end();
                    self.pos = body_end;
                    return Ok(Val::Lambda(LambdaDef {
                        params: vec![id],
                        toks: Arc::clone(&self.toks),
                        body_start,
                        body_end,
                    }));
                }
                if matches!(self.peek(), Tok::LParen) {
                    let is_bool = is_boolean_op(&id) || is_smooth_boolean_op(&id);
                    if is_bool {
                        self.bool_read_depth += 1;
                    }
                    let collect_names = is_inplace_refinement_op(&id)
                        || matches!(
                            id.as_str(),
                            "clearance" | "section" | "features" | "facts" | "inst" | "instance"
                        );
                    let args_res = self.parse_call_args_impl(&id, collect_names);
                    if is_bool {
                        self.bool_read_depth = self.bool_read_depth.saturating_sub(1);
                    }
                    let (pos_args, kw_args, arg_names) = args_res?;
                    if is_inplace_refinement_op(&id) {
                        if let Some(Some(src_name)) = arg_names.pos.first() {
                            if self.scene.has_part(src_name) {
                                self.refined_reads.push(src_name.clone());
                            }
                        }
                    }
                    return self.eval_call(&id, pos_args, kw_args, &arg_names, line);
                }
                match id.as_str() {
                    "true" | "True" => Ok(Val::Bool(true)),
                    "false" | "False" => Ok(Val::Bool(false)),
                    "pi" | "PI" => Ok(Val::Num(PI)),
                    _ => {
                        self.lookup_ident(id, line)
                    }
                }
            }
            other => Err(format!("line {line}: unexpected {}", other.describe())),
        }
    }

    /// The value of a bare identifier; apart from `parse_atom` to keep that recursive frame small.
    #[inline(never)]
    fn lookup_ident(&mut self, id: String, line: usize) -> Result<Val, String> {
        if let Some((_, v)) = self.locals.iter().rev().find(|(k, _)| k == &id) {
            Ok(v.clone())
        } else if let Some(v) = self.vars.get(&id) {
            if self.bool_read_depth > 0 && self.scene.has_part(&id) {
                self.consumed_reads.push(id);
            }
            Ok(v.clone())
        } else if let Some(m) = self.scene.try_get_part(&id) {
            let m = Arc::clone(m);
            if self.bool_read_depth > 0 {
                self.consumed_reads.push(id);
            }
            Ok(Val::Mesh(m))
        } else if let Some((_, mdef)) = self
            .macros
            .iter()
            // `bevel(all, ..)` stays the selector even when a script defines `all(..)`.
            .find(|(k, _)| k == &id && !is_bare_selector_kw(k))
        {
            Ok(Val::Lambda(LambdaDef {
                params: mdef.params.iter().map(|p| p.name.clone()).collect(),
                toks: Arc::clone(&mdef.toks),
                body_start: mdef.body_start,
                body_end: mdef.body_end,
            }))
        } else if id == "deg" {
            // `30*deg` = radians; a variable named deg still wins.
            Ok(Val::Num(PI / 180.0))
        } else if matches!(id.as_str(), "x" | "y" | "z") {
            Ok(Val::BareAxis(id))
        } else if is_bare_selector_kw(id.as_str()) {
            Ok(Val::Str(id))
        } else {
            let mut candidates: Vec<String> = self.vars.keys().cloned().collect();
            for (ks, _) in &self.locals {
                if !candidates.iter().any(|c| c == ks) {
                    candidates.push(ks.clone());
                }
            }
            for p in self.scene.part_names() {
                if !self.vars.contains_key(&p) {
                    candidates.push(p);
                }
            }
            let lower = id.to_lowercase();
            let best = candidates
                .iter()
                .map(|k| (edit_distance(&lower, &k.to_lowercase()), k.as_str()))
                .min();
            let hint = match best {
                Some((d, k)) if d <= 2.max(id.len() / 3) => format!(" (did you mean '{k}'?)"),
                _ if id.starts_with('_') => {
                    " (`_`-prefixed names are local to a single eval and are not saved to the scene)"
                        .into()
                }
                _ => String::new(),
            };
            Err(format!("line {line}: unknown identifier '{id}'{hint}"))
        }
    }

    /// Look ahead from just after `[` for a top-level `for` keyword before any depth-0 `,` or `]`.
    fn find_list_comp_for(&self) -> Option<usize> {
        let mut k = self.pos;
        let mut p_depth = 0usize;
        let mut b_depth = 0usize;
        while k < self.toks.len() {
            match &self.toks[k].0 {
                Tok::Eof => return None,
                Tok::LParen => p_depth += 1,
                Tok::RParen => p_depth = p_depth.saturating_sub(1),
                Tok::LBracket => b_depth += 1,
                Tok::RBracket => {
                    if b_depth == 0 && p_depth == 0 {
                        return None;
                    }
                    b_depth = b_depth.saturating_sub(1);
                }
                Tok::Comma if p_depth == 0 && b_depth == 0 => return None,
                Tok::Ident(s) if p_depth == 0 && b_depth == 0 && s == "for" => return Some(k),
                _ => {}
            }
            k += 1;
        }
        None
    }

    fn scan_comp_filter_end(&self, start: usize, line: usize) -> Result<usize, String> {
        let mut k = start;
        let mut p_depth = 0usize;
        let mut b_depth = 0usize;
        while k < self.toks.len() {
            match &self.toks[k].0 {
                Tok::Eof => return Err(format!("line {line}: unclosed '[' in list comprehension")),
                Tok::LParen => p_depth += 1,
                Tok::RParen => {
                    if p_depth == 0 {
                        return Err(format!(
                            "line {}: unexpected ')' in list comprehension",
                            self.toks[k].1
                        ));
                    }
                    p_depth -= 1;
                }
                Tok::LBracket => b_depth += 1,
                Tok::RBracket => {
                    if b_depth == 0 {
                        break;
                    }
                    b_depth -= 1;
                }
                Tok::Ident(s)
                    if p_depth == 0 && b_depth == 0 && matches!(s.as_str(), "if" | "for") =>
                {
                    break;
                }
                _ => {}
            }
            k += 1;
        }
        if p_depth != 0 || b_depth != 0 {
            return Err(format!(
                "line {line}: unclosed delimiter in comprehension filter"
            ));
        }
        if k == start {
            return Err(format!(
                "line {line}: list comprehension: missing condition after 'if'"
            ));
        }
        Ok(k)
    }

    fn parse_list_comp(
        &mut self,
        body_start: usize,
        for_pos: usize,
        line: usize,
    ) -> Result<Val, String> {
        struct CompClause {
            var_names: Vec<String>,
            unpack: bool,
            iter_start: usize,
            iter_end: usize,
            is_range: bool,
            filters: Vec<(usize, usize)>,
        }

        let ctx = format!("line {line}: list comprehension");
        if body_start == for_pos {
            return Err(format!("{ctx}: missing expression before 'for'"));
        }
        let mut clauses: Vec<CompClause> = Vec::new();
        self.pos = for_pos;
        while matches!(self.peek(), Tok::Ident(s) if s == "for") {
            self.enter()?;
            self.advance(); // 'for'
            let (var_names, unpack) = self.parse_comp_targets(&ctx)?;
            match self.bump() {
                Tok::Ident(ref s) if s == "in" => {}
                other => {
                    for _ in 0..=clauses.len() {
                        self.leave();
                    }
                    return Err(format!(
                        "{ctx}: expected 'in' after '{}', got {}",
                        var_names.join(", "),
                        other.describe()
                    ));
                }
            }
            let iter_start = self.pos;
            let is_range = matches!(self.peek(), Tok::Ident(s) if s == "range")
                && matches!(self.toks.get(self.pos + 1).map(|t| &t.0), Some(Tok::LParen));
            let mut p_depth = 0usize;
            let mut b_depth = 0usize;
            let mut iter_end = None;
            while self.pos < self.toks.len() {
                match self.peek() {
                    Tok::Eof => break,
                    Tok::LParen => p_depth += 1,
                    Tok::RParen => p_depth = p_depth.saturating_sub(1),
                    Tok::LBracket => b_depth += 1,
                    Tok::RBracket if p_depth == 0 && b_depth == 0 => {
                        iter_end = Some(self.pos);
                        break;
                    }
                    Tok::RBracket => b_depth = b_depth.saturating_sub(1),
                    Tok::Ident(s)
                        if p_depth == 0 && b_depth == 0 && matches!(s.as_str(), "for" | "if") =>
                    {
                        iter_end = Some(self.pos);
                        break;
                    }
                    _ => {}
                }
                self.advance();
            }
            let Some(end_pos) = iter_end else {
                for _ in 0..=clauses.len() {
                    self.leave();
                }
                return Err(format!("{ctx}: missing closing ']' in list comprehension"));
            };
            if iter_start == end_pos {
                for _ in 0..=clauses.len() {
                    self.leave();
                }
                return Err(format!("{ctx}: missing iterable expression after 'in'"));
            }
            let mut filters = Vec::new();
            while matches!(self.peek(), Tok::Ident(s) if s == "if") {
                let if_line = self.line();
                self.advance(); // 'if'
                let f_start = self.pos;
                let f_end = match self.scan_comp_filter_end(f_start, if_line) {
                    Ok(end) => end,
                    Err(e) => {
                        for _ in 0..=clauses.len() {
                            self.leave();
                        }
                        return Err(e);
                    }
                };
                filters.push((f_start, f_end));
                self.pos = f_end;
            }
            clauses.push(CompClause {
                var_names,
                unpack,
                iter_start,
                iter_end: end_pos,
                is_range,
                filters,
            });
        }
        let close_res = self.expect(&Tok::RBracket);
        for _ in 0..clauses.len() {
            self.leave();
        }
        close_res?;
        let after_bracket = self.pos;

        fn eval_clauses(
            parser: &mut Parser<'_>,
            clauses: &[CompClause],
            clause_idx: usize,
            body_start: usize,
            for_pos: usize,
            ctx: &str,
            out: &mut Vec<Val>,
        ) -> Result<(), String> {
            if clause_idx == clauses.len() {
                parser.comp_steps += 1;
                if parser.comp_steps > MAX_TOTAL_COMP_STEPS {
                    return Err(format!(
                        "{ctx}: total list comprehension iterations exceed limit ({MAX_TOTAL_COMP_STEPS}). \
                         Reduce nested comprehension size, use array()/radial()/inst(), or split across eval calls"
                    ));
                }
                parser.pos = body_start;
                let item_val = parser.parse_pipe()?;
                if parser.pos != for_pos {
                    return Err(format!(
                        "line {}: unexpected {} before 'for' in list comprehension",
                        parser.line(),
                        parser.peek().describe()
                    ));
                }
                out.push(item_val);
                return Ok(());
            }
            let cl = &clauses[clause_idx];
            parser.pos = cl.iter_start;
            let items = if cl.is_range {
                parser.advance(); // "range"
                let (r_pos, r_kw) = parser.parse_call_args("range")?;
                if parser.pos != cl.iter_end {
                    return Err(format!(
                        "line {}: unexpected {} in list comprehension iterable",
                        parser.line(),
                        parser.peek().describe()
                    ));
                }
                let has_kw = !r_kw.is_empty();
                parser.recycle_kw_buf(r_kw);
                pipe_expr::expand_range(r_pos, has_kw, MAX_COMP_ITERS, ctx)?
            } else {
                let (iter_val, _, _, _) = parser.parse_or_certified()?;
                if parser.pos != cl.iter_end {
                    return Err(format!(
                        "line {}: unexpected {} in list comprehension iterable",
                        parser.line(),
                        parser.peek().describe()
                    ));
                }
                pipe_expr::expect_comp_list(iter_val, MAX_COMP_ITERS, ctx)?
            };

            let locals_mark = parser.locals.len();
            let item_count = items.len();
            let step_res: Result<(), String> = (|| {
                for (idx, item) in items.into_iter().enumerate() {
                    parser.locals.truncate(locals_mark);
                    if !cl.unpack {
                        parser.locals.push((cl.var_names[0].clone(), item));
                    } else {
                        let values = pipe_expr::unpack_comp_item(
                            item,
                            cl.var_names.len(),
                            idx,
                            item_count,
                            ctx,
                        )?;
                        for (name, v) in cl.var_names.iter().zip(values) {
                            parser.locals.push((name.clone(), v));
                        }
                    }
                    let mut keep = true;
                    for &(f_start, f_end) in &cl.filters {
                        parser.pos = f_start;
                        let (cond_val, _, _, _) = parser.parse_or_certified()?;
                        if parser.pos != f_end {
                            return Err(format!(
                                "line {}: unexpected {} in list comprehension filter",
                                parser.line(),
                                parser.peek().describe()
                            ));
                        }
                        if !val_is_truthy(&cond_val) {
                            keep = false;
                            break;
                        }
                    }
                    if !keep {
                        continue;
                    }
                    eval_clauses(
                        parser,
                        clauses,
                        clause_idx + 1,
                        body_start,
                        for_pos,
                        ctx,
                        out,
                    )?;
                }
                Ok(())
            })();

            parser.locals.truncate(locals_mark);
            step_res
        }

        let mut out = Vec::new();
        let eval_res = eval_clauses(self, &clauses, 0, body_start, for_pos, &ctx, &mut out);
        self.pos = after_bracket;
        eval_res?;
        Ok(Val::List(out))
    }

    /// Loop targets after `for`: `x`, `x, z`, `(x, z)`, `(x, z,)` or `(x,)`.
    /// Returns the target names and whether elements must be unpacked (true when
    /// a comma was present, so `(x)` binds whole elements while `(x,)` unpacks 1-tuples).
    fn parse_comp_targets(&mut self, ctx: &str) -> Result<(Vec<String>, bool), String> {
        let parenthesized = matches!(self.peek(), Tok::LParen);
        if parenthesized {
            self.advance();
        }
        let mut names: Vec<String> = Vec::new();
        let mut saw_comma = false;
        loop {
            let after = match (names.is_empty(), parenthesized) {
                (true, false) => "'for'",
                (true, true) => "'('",
                (false, _) => "','",
            };
            let name = match self.bump() {
                Tok::Ident(s)
                    if !matches!(
                        s.as_str(),
                        "for" | "in" | "def" | "if" | "else" | "and" | "or" | "not"
                    ) =>
                {
                    s
                }
                other => {
                    return Err(format!(
                        "{ctx}: expected loop variable name after {after}, got {}",
                        other.describe()
                    ))
                }
            };
            if names.contains(&name) {
                return Err(format!("{ctx}: loop variable '{name}' is named twice"));
            }
            names.push(name);
            if matches!(self.peek(), Tok::Comma) {
                self.advance();
                saw_comma = true;
                if parenthesized && matches!(self.peek(), Tok::RParen) {
                    break;
                }
            } else {
                break;
            }
        }
        if parenthesized {
            self.expect(&Tok::RParen)?;
        }
        Ok((names, saw_comma))
    }

    fn eval_macro_call(
        &mut self,
        name: &str,
        mdef: &MacroDef,
        mut pos: Vec<Val>,
        mut kw: KwArgs,
        line: usize,
    ) -> Result<Val, String> {
        if self.macro_depth >= MAX_MACRO_DEPTH {
            return Err(format!(
                "line {line}: {name}(): macro call depth exceeds limit ({MAX_MACRO_DEPTH}). \
                 Check for recursion or flatten nested def calls"
            ));
        }
        self.macro_calls += 1;
        if self.macro_calls > MAX_MACRO_CALLS {
            return Err(format!(
                "line {line}: {name}(): total macro calls exceed limit ({MAX_MACRO_CALLS}). \
                 Reuse one _proto mesh with at=[...] or inst() instead of calling a macro per copy"
            ));
        }
        if pos.len() > mdef.params.len() {
            return Err(format!(
                "line {line}: {name}(): takes at most {} positional argument(s), got {}",
                mdef.params.len(),
                pos.len()
            ));
        }
        if !kw.is_empty() {
            let ctx = format!("line {line}: {name}()");
            let param_names: Vec<&str> = mdef.params.iter().map(|p| p.name.as_str()).collect();
            check_allowed_kwargs(&kw, &param_names, &ctx)?;
            for (i, p) in mdef.params.iter().enumerate() {
                if i < pos.len() && kw.contains_key(&p.name) {
                    return Err(format!(
                        "{ctx}: parameter '{}' passed both positionally and by keyword",
                        p.name
                    ));
                }
            }
        }

        // A macro written under other axes() runs in its own: meshes are turned on the way in and out.
        // shortcut: points are not, three numbers may be anything; pass them in the macro's axes.
        let own = self.scene.export_settings.y_up;
        let frame = mdef.y_up.filter(|&f| f != own);
        if let Some(f) = frame {
            pos.iter_mut().for_each(|v| turn_val(v, f));
            kw.0.iter_mut().for_each(|(_, v)| turn_val(v, f));
            self.scene.export_settings.y_up = f;
        }
        let saved_toks = std::mem::replace(&mut self.toks, Arc::clone(&mdef.toks));
        let saved_pos = self.pos;
        let locals_mark = self.locals.len();
        self.macro_depth += 1;
        let mut pos_buf = pos;
        let mut pos_drain = pos_buf.drain(..);

        let mut result: Result<Val, String> = (|| {
            for param in &mdef.params {
                let val = if let Some(v) = pos_drain.next() {
                    v
                } else if let Some(v) = kw.remove(&param.name) {
                    v
                } else if let Some((d_start, d_end)) = param.default_range {
                    self.pos = d_start;
                    let v = self.parse_pipe()?;
                    if self.pos != d_end {
                        return Err(format!(
                            "line {}: unexpected {} in default value for parameter '{}'",
                            self.line(),
                            self.peek().describe(),
                            param.name
                        ));
                    }
                    v
                } else {
                    return Err(format!(
                        "line {line}: {name}(): missing required argument '{}'",
                        param.name
                    ));
                };
                self.locals.push((param.name.clone(), val));
            }
            self.pos = mdef.body_start;
            let (val, certs, _, stamped) = self.parse_pipe_certified_tracked()?;
            if self.pos != mdef.body_end {
                return Err(format!(
                    "line {}: unexpected {} in body of macro '{name}'",
                    self.line(),
                    self.peek().describe()
                ));
            }
            self.last_fresh_certs = if matches!(val, Val::Mesh(_)) {
                certs.map(|(s, m)| (s, m, stamped))
            } else {
                None
            };
            Ok(val)
        })();

        drop(pos_drain);
        self.recycle_pos_buf(pos_buf);
        self.recycle_kw_buf(kw);
        self.locals.truncate(locals_mark);
        self.toks = saved_toks;
        self.pos = saved_pos;
        self.macro_depth = self.macro_depth.saturating_sub(1);
        if frame.is_some() {
            self.scene.export_settings.y_up = own;
            self.last_fresh_certs = None;
            if let Ok(v) = &mut result {
                turn_val(v, own);
            }
        }
        result
    }

    /// Look ahead right after consuming `Tok::LParen` to see if the next tokens form
    /// `ident [, ident]* ')' '->'`. Returns `(param_names, pos_after_arrow)` on match (#167).
    fn try_peek_paren_lambda(&self) -> Option<(Vec<String>, usize)> {
        let mut p = self.pos;
        let mut params = Vec::new();
        while let Some((tok, _)) = self.toks.get(p) {
            match tok {
                Tok::RParen => {
                    if matches!(self.toks.get(p + 1), Some((Tok::Arrow, _))) {
                        return Some((params, p + 2));
                    }
                    return None;
                }
                Tok::Ident(name) => {
                    params.push(name.clone());
                    p += 1;
                    match self.toks.get(p) {
                        Some((Tok::Comma, _)) => p += 1,
                        Some((Tok::RParen, _)) => {}
                        _ => return None,
                    }
                }
                _ => return None,
            }
        }
        None
    }

    /// Scan tokens of an inline lambda body until the enclosing call/list/pipe delimiter at depth 0.
    fn scan_lambda_body_end(&self) -> usize {
        let mut p = self.pos;
        let mut depth = 0i32;
        while let Some((tok, _)) = self.toks.get(p) {
            match tok {
                Tok::LParen | Tok::LBracket => {
                    depth += 1;
                    p += 1;
                }
                Tok::RParen | Tok::RBracket => {
                    if depth == 0 {
                        break;
                    }
                    depth -= 1;
                    p += 1;
                }
                Tok::Comma | Tok::Pipe | Tok::Newline | Tok::Eof if depth == 0 => {
                    break;
                }
                _ => p += 1,
            }
        }
        p
    }

    fn resolve_callable(&self, val: &Val, ctx: &str) -> Result<LambdaDef, String> {
        match val {
            Val::Lambda(l) => Ok(l.clone()),
            Val::Str(name) => {
                if let Some((_, mdef)) = self.macros.iter().find(|(k, _)| k == name) {
                    Ok(LambdaDef {
                        params: mdef.params.iter().map(|p| p.name.clone()).collect(),
                        toks: Arc::clone(&mdef.toks),
                        body_start: mdef.body_start,
                        body_end: mdef.body_end,
                    })
                } else {
                    Err(format!(
                        "{ctx}: fn=\"{name}\" is not a defined macro (pass a lambda like fn=(p, n) -> ... or define `def {name}(p, n) = ...`)"
                    ))
                }
            }
            _ => Err(format!(
                "{ctx}: fn= expects a lambda like `(p, n) -> ...` or a `def` function name"
            )),
        }
    }

    fn eval_lambda(&mut self, lam: &LambdaDef, args: &[Val], line: usize) -> Result<Val, String> {
        if self.macro_depth >= MAX_MACRO_DEPTH {
            return Err(format!(
                "line {line}: lambda evaluation depth exceeds limit ({MAX_MACRO_DEPTH})"
            ));
        }
        let saved_toks = std::mem::replace(&mut self.toks, Arc::clone(&lam.toks));
        let saved_pos = self.pos;
        let locals_mark = self.locals.len();
        self.macro_depth += 1;
        let result: Result<Val, String> = (|| {
            for (i, pname) in lam.params.iter().enumerate() {
                if let Some(v) = args.get(i) {
                    self.locals.push((pname.clone(), v.clone()));
                }
            }
            self.pos = lam.body_start;
            let val = self.parse_pipe()?;
            if self.pos != lam.body_end {
                return Err(format!(
                    "line {}: unexpected {} in lambda body",
                    self.line(),
                    self.peek().describe()
                ));
            }
            Ok(val)
        })();
        self.locals.truncate(locals_mark);
        self.toks = saved_toks;
        self.pos = saved_pos;
        self.macro_depth = self.macro_depth.saturating_sub(1);
        result
    }

    #[inline]
    fn take_pos_buf(&mut self) -> Vec<Val> {
        self.pos_pool.pop().unwrap_or_else(|| Vec::with_capacity(6))
    }

    #[inline]
    fn recycle_pos_buf(&mut self, mut buf: Vec<Val>) {
        if self.pos_pool.len() < 16 && buf.capacity() <= 32 {
            buf.clear();
            self.pos_pool.push(buf);
        }
    }

    #[inline]
    fn take_kw_buf(&mut self) -> KwArgs {
        self.kw_pool.pop().unwrap_or_default()
    }

    #[inline]
    fn recycle_kw_buf(&mut self, mut buf: KwArgs) {
        if buf.0.capacity() > 0 && self.kw_pool.len() < 16 && buf.0.capacity() <= 16 {
            buf.0.clear();
            self.kw_pool.push(buf);
        }
    }

    fn parse_call_args(&mut self, fname: &str) -> Result<(Vec<Val>, KwArgs), String> {
        let (pos, kw, _) = self.parse_call_args_impl(fname, false)?;
        Ok((pos, kw))
    }

    /// `fname` = the op being called: a bare x|y|z in one of its axis slots is the axis literal
    /// even when a variable (e.g. a loop `for x in ...`) has that name.
    fn parse_call_args_impl(
        &mut self,
        fname: &str,
        collect_names: bool,
    ) -> Result<ParsedCallArgs, String> {
        let builtin = !self.macros.iter().any(|(k, _)| k == fname);
        self.expect(&Tok::LParen)?;
        let mut pos_args = self.take_pos_buf();
        let mut kw_args = self.take_kw_buf();
        let mut names = ArgNames::default();
        while !matches!(self.peek(), Tok::RParen | Tok::Eof) {
            let is_kw = self.pos + 1 < self.toks.len()
                && matches!(self.toks[self.pos + 1].0, Tok::Eq)
                && matches!(self.peek(), Tok::Ident(_));
            if is_kw {
                let Tok::Ident(k_str) = self.bump() else {
                    unreachable!();
                };
                if kw_args.contains_key(&k_str) {
                    return Err(format!(
                        "line {}: duplicate keyword argument '{k_str}'",
                        self.line()
                    ));
                }
                self.advance();
                let arg_start = self.pos;
                let mut v = self.parse_arg_expr()?;
                if builtin && k_str == "axis" {
                    v = self.axis_literal(arg_start).unwrap_or(v);
                }
                if collect_names && self.pos == arg_start + 1 {
                    if let Tok::Ident(ref id) = self.toks[arg_start].0 {
                        names.kw.insert(k_str.clone(), id.clone());
                    }
                }
                kw_args.insert(k_str, v);
            } else {
                let arg_start = self.pos;
                let mut v = self.parse_arg_expr()?;
                if builtin && is_axis_slot(fname, pos_args.len()) {
                    v = self.axis_literal(arg_start).unwrap_or(v);
                }
                if collect_names {
                    let arg_name = if self.pos == arg_start + 1 {
                        if let Tok::Ident(ref id) = self.toks[arg_start].0 {
                            Some(id.clone())
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    names.pos.push(arg_name);
                }
                pos_args.push(v);
            }
            if matches!(self.peek(), Tok::Comma) {
                self.advance();
            } else {
                break;
            }
        }
        self.expect(&Tok::RParen)?;
        Ok((pos_args, kw_args, names))
    }

    /// The axis literal when the argument that starts at `start` is a bare x, y or z.
    fn axis_literal(&self, start: usize) -> Option<Val> {
        match &self.toks[start].0 {
            Tok::Ident(id) if self.pos == start + 1 && matches!(id.as_str(), "x" | "y" | "z") => {
                Some(Val::BareAxis(id.clone()))
            }
            _ => None,
        }
    }

    fn eval_call(
        &mut self,
        name: &str,
        pos: Vec<Val>,
        kw: KwArgs,
        arg_names: &ArgNames,
        line: usize,
    ) -> Result<Val, String> {
        // Macros recurse, so they must not sit on top of the ~190 KB debug frame of `eval_call_inner`.
        if let Some((_, mdef)) = self.macros.iter().find(|(k, _)| k == name) {
            let mdef = Rc::clone(mdef);
            return self
                .eval_macro_call(name, &mdef, pos, kw, line)
                .map_err(|err| attach_topic_usage_hint(name, err));
        }
        self.eval_call_inner(name, pos, kw, arg_names, line)
            .map_err(|err| attach_topic_usage_hint(name, err))
    }

    /// `bake_normal(...)`: kept out of the big call `match` so its locals do not grow that frame.
    #[inline(never)]
    fn eval_bake_normal(
        &mut self,
        pos: &[Val],
        kw: &KwArgs,
        ctx: &str,
    ) -> Result<Val, String> {
        let ctx = ctx.to_string();
        let usage =
            "bake_normal(from=\"High\", to=\"Low\", size=1024, margin=4, cage=0.01, uv=\"auto\"|1)";
        let names = |v: Option<&Val>| -> Result<Vec<String>, String> {
            let v = v.ok_or(format!("{ctx}: {usage}"))?;
            let items = match v {
                Val::List(xs) => xs.clone(),
                v => vec![v.clone()],
            };
            items
                .iter()
                .map(|v| match v {
                    Val::Mesh(m) => self
                        .scene
                        .part_names()
                        .into_iter()
                        .find(|n| self.scene.get_part(n).is_ok_and(|a| Arc::ptr_eq(a, m)))
                        .ok_or(format!(
                            "{ctx}: bake_normal() takes part names (this mesh is not a part)"
                        )),
                    v => v.as_str(&ctx).map(str::to_string),
                })
                .collect()
        };
        let from = names(kw.get("from").or_else(|| pos.first()))?;
        let to = names(kw.get("to").or_else(|| pos.get(1)))?;
        let count = |k: &str, d: u32| -> Result<u32, String> {
            Ok(match kw.get(k) {
                Some(v) => whole_count_named(v.as_num(&ctx)?, k, &ctx)? as u32,
                None => d,
            })
        };
        let own_uv = match kw.get("uv") {
            None => false,
            Some(Val::Str(s)) if s == "auto" => false,
            Some(v) if v.as_num(&ctx).ok() == Some(1.0) => true,
            Some(_) => {
                return Err(format!(
                    "{ctx}: uv must be \"auto\" (generated atlas) or 1 (the parts' own UV1)"
                ))
            }
        };
        let d = schnapps_core::texbake::NormalBakeParams::default();
        let p = schnapps_core::texbake::NormalBakeParams {
            size: count("size", d.size)?,
            margin: count("margin", d.margin)?,
            cage: kw
                .get("cage")
                .map(|v| v.as_num(&ctx))
                .transpose()?
                .unwrap_or(d.cage),
            own_uv,
        };
        let st = self
            .scene
            .bake_normal_parts(&from, &to, &p)
            .map_err(|e| format!("{ctx}: {e}"))?;
        for n in &from {
            self.vars.remove(n);
        }
        let side = (p.size as f64).powi(2);
        self.scene.push_note(format!(
            "{ctx}: {}² normal map, {} charts, {:.0}% texels covered, {:.0}% of them hit the high mesh{}{}",
            p.size,
            st.charts,
            100.0 * st.texels as f64 / side,
            100.0 * st.hits as f64 / st.texels.max(1) as f64,
            if st.overlap > 0 { format!(", {} overlapping texels", st.overlap) } else { String::new() },
            if st.replaced_textured_uv { "; UV1 replaced by the atlas: textured materials now sample it (use unwrap() + uv=1 to keep control)" } else { "" },
        ));
        Ok(Val::Bool(true))
    }

    fn eval_call_inner(
        &mut self,
        name: &str,
        pos: Vec<Val>,
        kw: KwArgs,
        arg_names: &ArgNames,
        line: usize,
    ) -> Result<Val, String> {
        // Fast paths for common primitives (`box`, `cyl`/`cylinder`/`prism`) with numeric args
        // (including `cyl(r, h, segs=N)`): avoids `format!("line {line}: {name}()")`, recycles
        // `pos`/`kw`, and skips redundant initial certificate stamping when piped immediately.
        let defer_stamp = self.bool_read_depth == 0 && matches!(self.peek(), Tok::Pipe);
        if kw.is_empty() && name == "box" {
            if let [Val::Num(sx), Val::Num(sy), Val::Num(sz)] = pos.as_slice() {
                let (sx, sy, sz) = (*sx, *sy, *sz);
                if sx.is_finite()
                    && sy.is_finite()
                    && sz.is_finite()
                    && sx > 1e-9
                    && sy > 1e-9
                    && sz > 1e-9
                {
                    self.recycle_pos_buf(pos);
                    self.recycle_kw_buf(kw);
                    let op_id = self.scene.next_op();
                    let mesh = if defer_stamp {
                        self.last_fresh_certs = Some((true, true, false));
                        schnapps_core::primitives::make_box_raw(sx, sy, sz, op_id)
                    } else {
                        self.last_fresh_certs = Some((true, true, true));
                        schnapps_core::primitives::make_box(sx, sy, sz, op_id)
                    };
                    return Ok(Val::Mesh(Arc::new(mesh)));
                }
            }
        } else if matches!(name, "cyl" | "cylinder" | "prism")
            && kw.len() <= 1
            && self.scene.chord_tol().is_none()
        {
            let cyl_args = if kw.is_empty() {
                match pos.as_slice() {
                    [Val::Num(r), Val::Num(h)] => Some((*r, *h, 32usize)),
                    [Val::Num(r), Val::Num(h), Val::Num(s)]
                        if s.is_finite()
                            && *s >= 3.0
                            && *s <= 128.0
                            && (*s - s.round()).abs() <= 1e-9 =>
                    {
                        Some((*r, *h, s.round() as usize))
                    }
                    _ => None,
                }
            } else {
                match (pos.as_slice(), kw.0.as_slice()) {
                    ([Val::Num(r), Val::Num(h)], [(k, Val::Num(s))])
                        if matches!(k.as_str(), "segs" | "segments" | "sides" | "n")
                            && s.is_finite()
                            && *s >= 3.0
                            && *s <= 128.0
                            && (*s - s.round()).abs() <= 1e-9 =>
                    {
                        Some((*r, *h, s.round() as usize))
                    }
                    _ => None,
                }
            };
            if let Some((r, h, segs)) = cyl_args {
                if r.is_finite() && h.is_finite() && r > 1e-9 && h > 1e-9 {
                    self.recycle_pos_buf(pos);
                    self.recycle_kw_buf(kw);
                    let op_id = self.scene.next_op();
                    let mesh = if defer_stamp {
                        self.last_fresh_certs = Some((true, true, false));
                        schnapps_core::primitives::make_cylinder_raw(r, h, segs, op_id)
                    } else {
                        self.last_fresh_certs = Some((true, true, true));
                        schnapps_core::primitives::make_cylinder(r, h, segs, op_id)
                    };
                    return Ok(Val::Mesh(Arc::new(mesh)));
                }
            }
        }
        let ctx = format!("line {line}: {name}()");
        if let Some(allowed) = allowed_call_kwargs(name) {
            check_allowed_kwargs(&kw, allowed, &ctx)?;
        }
        check_positional_count(
            pos.len(),
            max_call_positional(name),
            allowed_call_kwargs(name),
            &ctx,
        )?;
        let get_num_any = |idx: usize, keys: &[&str], def: Option<f64>| -> Result<f64, String> {
            for &k in keys {
                if let Some(v) = kw.get(k) {
                    return v.as_num(&ctx);
                }
            }
            if idx < pos.len() {
                pos[idx].as_num(&ctx)
            } else if let Some(d) = def {
                Ok(d)
            } else {
                Err(format!("{ctx}: missing argument '{}' (pos {idx})", keys[0]))
            }
        };
        let get_num = |idx: usize, key: &str, def: Option<f64>| -> Result<f64, String> {
            get_num_any(idx, &[key], def)
        };

        // Math helpers & spatial inspection queries
        match name {
            "sqrt" => {
                return Ok(Val::Num(check_finite(
                    get_num(0, "x", None)?.sqrt(),
                    "sqrt",
                )?))
            }
            "sin" => return Ok(Val::Num(check_finite(get_num(0, "x", None)?.sin(), "sin")?)),
            "cos" => return Ok(Val::Num(check_finite(get_num(0, "x", None)?.cos(), "cos")?)),
            "tan" => return Ok(Val::Num(check_finite(get_num(0, "x", None)?.tan(), "tan")?)),
            "asin" => {
                return Ok(Val::Num(check_finite(
                    get_num(0, "x", None)?.asin(),
                    "asin",
                )?))
            }
            "acos" => {
                return Ok(Val::Num(check_finite(
                    get_num(0, "x", None)?.acos(),
                    "acos",
                )?))
            }
            "atan" => {
                return Ok(Val::Num(check_finite(
                    get_num(0, "x", None)?.atan(),
                    "atan",
                )?))
            }
            "atan2" => {
                let y = get_num(0, "y", None)?;
                let x = get_num(1, "x", None)?;
                return Ok(Val::Num(check_finite(y.atan2(x), "atan2")?));
            }
            "abs" => return Ok(Val::Num(get_num(0, "x", None)?.abs())),
            "deg" => {
                return Ok(Val::Num(check_finite(
                    get_num(0, "x", None)?.to_degrees(),
                    "deg",
                )?))
            }
            "rad" => return Ok(Val::Num(get_num(0, "x", None)?.to_radians())),
            "floor" | "ceil" | "round" => {
                let x = get_num(0, "x", None)?;
                let r = match name {
                    "floor" => x.floor(),
                    "ceil" => x.ceil(),
                    _ => x.round(),
                };
                return finite_result(r, &ctx);
            }
            "min" | "max" => {
                if pos.len() < 2 {
                    return Err(format!(
                        "{ctx}: takes at least 2 positional arguments, got {}",
                        pos.len()
                    ));
                }
                let mut acc = if name == "min" {
                    f64::INFINITY
                } else {
                    f64::NEG_INFINITY
                };
                for v in &pos {
                    let x = v.as_num(&ctx)?;
                    acc = if name == "min" {
                        acc.min(x)
                    } else {
                        acc.max(x)
                    };
                }
                return finite_result(acc, &ctx);
            }
            "clamp" => {
                let x = get_num(0, "x", None)?;
                let lo = get_num(1, "lo", None)?;
                let hi = get_num(2, "hi", None)?;
                if lo > hi {
                    return Err(format!(
                        "{ctx}: lo ({lo}) must not be greater than hi ({hi})"
                    ));
                }
                // max/min rather than f64::clamp, which panics on a NaN bound.
                return finite_result(x.max(lo).min(hi), &ctx);
            }
            "lerp" => {
                let a = get_num(0, "a", None)?;
                let b = get_num(1, "b", None)?;
                let t = get_num(2, "t", None)?;
                return finite_result(a + (b - a) * t, &ctx);
            }
            "smoothstep" => {
                let e0 = get_num_any(0, &["edge0", "e0"], None)?;
                let e1 = get_num_any(1, &["edge1", "e1"], None)?;
                let x = get_num(2, "x", None)?;
                if (e1 - e0).abs() <= 1e-15 {
                    return Err(format!("{ctx}: edge0 and edge1 must differ"));
                }
                let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
                return finite_result(t * t * (3.0 - 2.0 * t), &ctx);
            }
            "sign" => {
                let x = get_num(0, "x", None)?;
                return Ok(Val::Num(if x > 0.0 {
                    1.0
                } else if x < 0.0 {
                    -1.0
                } else {
                    0.0
                }));
            }
            "exp" => return finite_result(get_num(0, "x", None)?.exp(), &ctx),
            "log" => return finite_result(get_num(0, "x", None)?.ln(), &ctx),
            "hypot" => {
                let a = get_num_any(0, &["a", "x"], None)?;
                let b = get_num_any(1, &["b", "y"], None)?;
                return finite_result(a.hypot(b), &ctx);
            }
            "linspace" => {
                let start = get_num_any(0, &["start", "a"], None)?;
                let stop = get_num_any(1, &["stop", "b"], None)?;
                let n = whole_count(get_num_any(2, &["n", "count"], None)?, &ctx)?;
                if n == 0 || n > MAX_BATCH_POINTS {
                    return Err(format!(
                        "{ctx}: count must be in 1..={MAX_BATCH_POINTS} (got {n})"
                    ));
                }
                let items = if n == 1 {
                    vec![Val::Num(check_finite(start, &ctx)?)]
                } else {
                    (0..n)
                        .map(|i| {
                            let t = i as f64 / (n - 1) as f64;
                            Ok(Val::Num(check_finite(start + (stop - start) * t, &ctx)?))
                        })
                        .collect::<Result<Vec<_>, String>>()?
                };
                return Ok(Val::List(items));
            }
            "rev" => {
                let v = kw
                    .get_any(&["xs", "list"])
                    .or(pos.first())
                    .ok_or_else(|| format!("{ctx}: missing list argument"))?;
                match v {
                    Val::List(items) => {
                        let mut out = items.clone();
                        out.reverse();
                        return Ok(Val::List(out));
                    }
                    Val::Str(s) => return Ok(Val::Str(s.chars().rev().collect())),
                    _ => return Err(format!("{ctx}: expected a list or string")),
                }
            }
            "concat" => {
                let mut out = Vec::new();
                for arg in &pos {
                    match arg {
                        Val::List(items) => {
                            if out.len().saturating_add(items.len()) > MAX_BATCH_POINTS {
                                return Err(format!(
                                    "{ctx}: concatenated list exceeds limit ({MAX_BATCH_POINTS})"
                                ));
                            }
                            out.extend(items.iter().cloned());
                        }
                        _ => return Err(format!("{ctx}: concat() expects list arguments")),
                    }
                }
                return Ok(Val::List(out));
            }
            "pow" => {
                let base = get_num(0, "base", None)?;
                let exp = get_num(1, "exp", None)?;
                return finite_result(base.powf(exp), &ctx);
            }
            "rand" => {
                let i = rand_arg(get_num(0, "i", None)?, "i", &ctx)?;
                let seed = rand_arg(get_num(1, "seed", Some(0.0))?, "seed", &ctx)?;
                return Ok(Val::Num(seeded_rand(i, seed)));
            }
            "noise" => {
                let x = get_num(0, "x", None)?;
                let y = get_num(1, "y", Some(0.0))?;
                let z = get_num(2, "z", Some(0.0))?;
                let seed = rand_arg(get_num(3, "seed", Some(0.0))?, "seed", &ctx)?;
                return finite_result(schnapps_core::deform::noise3(x, y, z, seed as u64), &ctx);
            }
            "scatter" => {
                let target_val = kw
                    .get("part")
                    .or_else(|| kw.get("mesh"))
                    .or_else(|| kw.get("p"))
                    .or_else(|| pos.first())
                    .ok_or(format!("{ctx}: missing part/mesh argument"))?;
                let target_mesh = target_val.as_mesh(&ctx)?;
                let count = whole_count(
                    kw.get("count")
                        .or_else(|| kw.get("n"))
                        .or_else(|| pos.get(1))
                        .ok_or(format!("{ctx}: missing point count"))?
                        .as_num(&ctx)?,
                    &ctx,
                )?;
                if count > MAX_BATCH_POINTS {
                    return Err(format!(
                        "{ctx}: scatter count {count} exceeds limit ({MAX_BATCH_POINTS})"
                    ));
                }
                let seed = rand_arg(get_num(2, "seed", Some(0.0))?, "seed", &ctx)?;
                let sel = if let Some(fv) = kw
                    .get("faces")
                    .or_else(|| kw.get("tag"))
                    .or_else(|| pos.get(3))
                {
                    Some(
                        FaceSelector::parse_simple(fv.as_str(&ctx)?)
                            .map_err(|e| format!("{ctx}: {e}"))?,
                    )
                } else {
                    None
                };
                let pts = schnapps_core::ops::scatter_points(
                    &target_mesh,
                    count,
                    seed as u64,
                    sel.as_ref(),
                )
                .map_err(|e| format!("{ctx}: {e}"))?;
                return Ok(Val::List(
                    pts.into_iter()
                        .map(|p| Val::List(vec![Val::Num(p.x), Val::Num(p.y), Val::Num(p.z)]))
                        .collect(),
                ));
            }
            "len" | "sum" => {
                // Both keyword aliases name the same input as position zero.
                if pos.len() + kw.len() > 1 {
                    return Err(format!("{ctx}: multiple values for argument 'xs'"));
                }
                let v = pos
                    .first()
                    .or_else(|| kw.values().next())
                    .ok_or_else(|| format!("{ctx}: missing argument 'xs' (pos 0)"))?;
                let items = match v {
                    Val::Num3(_) if name == "len" => return Ok(Val::Num(3.0)),
                    Val::Num3([a, b, c]) => return finite_result(*a + *b + *c, &ctx),
                    Val::List(items) if name == "len" => return Ok(Val::Num(items.len() as f64)),
                    Val::List(items) => items,
                    Val::Str(s) | Val::BareAxis(s) if name == "len" => {
                        return Ok(Val::Num(s.chars().count() as f64));
                    }
                    _ if name == "len" => return Err(format!("{ctx}: expected list or string")),
                    _ => return Err(format!("{ctx}: expected list of numbers")),
                };
                let mut total = 0.0;
                for item in items {
                    total += item.as_num(&ctx)?;
                }
                return finite_result(total, &ctx);
            }
            "arc" => {
                // Points from a0 to a1 (degrees, both ends included); z= makes (x,y,z) for tube().
                let cx = get_num(0, "cx", None)?;
                let cy = get_num(1, "cy", None)?;
                let r = get_num(2, "r", None)?;
                let a0 = get_num(3, "a0", None)?;
                let a1 = get_num(4, "a1", None)?;
                let segs = whole_count(get_num_any(5, &["segs", "segments"], Some(16.0))?, &ctx)?;
                if segs == 0 || segs >= MAX_BATCH_POINTS {
                    return Err(format!(
                        "{ctx}: segs must be 1..{} (got {segs})",
                        MAX_BATCH_POINTS - 1
                    ));
                }
                let z = kw.get("z").map(|v| v.as_num(&ctx)).transpose()?;
                let pts = (0..=segs)
                    .map(|i| {
                        let a = (a0 + (a1 - a0) * i as f64 / segs as f64).to_radians();
                        let mut p = vec![
                            Val::Num(pipe_expr::no_negative_zero(cx + r * a.cos())),
                            Val::Num(pipe_expr::no_negative_zero(cy + r * a.sin())),
                        ];
                        if let Some(z) = z {
                            p.push(Val::Num(z));
                        }
                        Val::List(p)
                    })
                    .collect();
                return Ok(Val::List(pts));
            }
            "bezier" => {
                let ctrl_val = kw
                    .get_any(&["points", "pts"])
                    .or(pos.first())
                    .ok_or(format!("{ctx}: missing control points"))?;
                let (ctrl, is_2d) = parse_curve_points(ctrl_val, &ctx)?;
                let segs = whole_count(get_num_any(1, &["segs", "segments"], Some(24.0))?, &ctx)?;
                warn_if_clamped(self.scene, "bezier", "segs", segs, 4, 128);
                let pts = schnapps_core::curves::eval_bezier_3d(&ctrl, segs)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                return Ok(curve_points_to_val(pts, is_2d));
            }
            "nurbs" | "bspline" => {
                let ctrl_val = kw
                    .get_any(&["points", "pts"])
                    .or(pos.first())
                    .ok_or(format!("{ctx}: missing control points"))?;
                let (ctrl, is_2d) = parse_curve_points(ctrl_val, &ctx)?;
                let degree = whole_count(get_num_any(1, &["degree", "deg"], Some(3.0))?, &ctx)?;
                let segs = whole_count(get_num_any(2, &["segs", "segments"], Some(32.0))?, &ctx)?;
                warn_if_clamped(self.scene, "nurbs", "segs", segs, 4, 128);
                let weights: Option<Vec<f64>> = kw
                    .get("weights")
                    .map(|v| match v {
                        Val::Num3([a, b, c]) => Ok(vec![*a, *b, *c]),
                        Val::List(items) => items
                            .iter()
                            .map(|it| it.as_num(&ctx))
                            .collect::<Result<Vec<_>, _>>(),
                        _ => Err(format!("{ctx}: weights must be list of numbers")),
                    })
                    .transpose()?;
                let pts =
                    schnapps_core::curves::eval_nurbs_3d(&ctrl, weights.as_deref(), degree, segs)
                        .map_err(|e| format!("{ctx}: {e}"))?;
                return Ok(curve_points_to_val(pts, is_2d));
            }
            "spline" | "curve" => {
                let ctrl_val = kw
                    .get_any(&["points", "pts"])
                    .or(pos.first())
                    .ok_or(format!("{ctx}: missing control points"))?;
                let (ctrl, is_2d) = parse_curve_points(ctrl_val, &ctx)?;
                let segs = whole_count(
                    get_num_any(1, &["segs", "segments", "n"], Some(12.0))?,
                    &ctx,
                )?;
                let closed = kw
                    .get("closed")
                    .or(pos.get(2))
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(false);
                let pts = schnapps_core::curves::eval_catmull_rom_3d(&ctrl, segs, closed)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                return Ok(curve_points_to_val(pts, is_2d));
            }
            "clearance" => {
                let (ma, a_name) = if let Some(v) = pos.first() {
                    (
                        v.as_mesh(&ctx)?,
                        arg_names
                            .pos
                            .first()
                            .and_then(|o| o.as_deref())
                            .unwrap_or("a"),
                    )
                } else if let Some(v) = kw.get("a") {
                    (
                        v.as_mesh(&ctx)?,
                        arg_names.kw.get("a").map(String::as_str).unwrap_or("a"),
                    )
                } else {
                    return Err(format!("{ctx}: missing part a"));
                };
                let (mb, b_name) = if let Some(v) = pos.get(1) {
                    (
                        v.as_mesh(&ctx)?,
                        arg_names
                            .pos
                            .get(1)
                            .and_then(|o| o.as_deref())
                            .unwrap_or("b"),
                    )
                } else if let Some(v) = kw.get("b") {
                    (
                        v.as_mesh(&ctx)?,
                        arg_names.kw.get("b").map(String::as_str).unwrap_or("b"),
                    )
                } else {
                    return Err(format!("{ctx}: missing part b"));
                };
                let analytic = kw
                    .get("analytic")
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(false);
                if analytic {
                    let rep = schnapps_core::spatial::clearance_analytic(&ma, &mb);
                    self.scene.push_note(rep.summary(a_name, b_name));
                    return Ok(Val::Num(if rep.intersecting {
                        -1e-6
                    } else {
                        rep.min_distance
                    }));
                }
                let rep = schnapps_core::spatial::clearance(&ma, &mb);
                self.scene.push_note(rep.summary(a_name, b_name));
                return Ok(Val::Num(if rep.intersecting {
                    -1e-6
                } else {
                    rep.min_distance
                }));
            }
            "swing_clear" | "slide_clear" | "grounded" | "connected" | "section_loops"
            | "section_area" | "volume" | "size_x" | "size_y" | "size_z" => {
                return self.eval_spatial_query_call(name, &pos, &kw, arg_names, &ctx);
            }
            "rect2d" | "rrect" | "circle2d" | "ellipse2d" | "ellipse" | "slot2d" | "regpoly2d"
            | "superellipse" | "lens" => {
                return self.eval_sketch2d_prim_call(name, &pos, &kw, &ctx);
            }
            "fillet2d" | "chamfer2d" | "offset2d" | "perforate2d" | "union2d" | "cut2d"
            | "intersect2d" => {
                return self.eval_sketch2d_op_call(name, pos, kw, line, &ctx);
            }
            "section" => {
                let (m, part_name) = if let Some(v) = pos.first() {
                    (
                        v.as_mesh(&ctx)?,
                        arg_names
                            .pos
                            .first()
                            .and_then(|o| o.as_deref())
                            .unwrap_or("part"),
                    )
                } else if let Some(v) = kw.get("part") {
                    (
                        v.as_mesh(&ctx)?,
                        arg_names
                            .kw
                            .get("part")
                            .map(String::as_str)
                            .unwrap_or("part"),
                    )
                } else if let Some(v) = kw.get("p") {
                    (
                        v.as_mesh(&ctx)?,
                        arg_names.kw.get("p").map(String::as_str).unwrap_or("part"),
                    )
                } else {
                    return Err(format!("{ctx}: missing part"));
                };
                match kw.get("z").or(pos.get(1)) {
                    Some(Val::List(items)) => {
                        if items.len() > MAX_COMP_ITERS {
                            return Err(format!(
                                "{ctx}: height list length ({}) exceeds limit ({MAX_COMP_ITERS})",
                                items.len()
                            ));
                        }
                        let mut areas = Vec::with_capacity(items.len());
                        for item in items {
                            let z = item.as_num(&ctx)?;
                            let rep = schnapps_core::spatial::section_z(&m, z);
                            areas.push(Val::Num(rep.area));
                            self.scene.push_section(part_name, rep);
                        }
                        return Ok(Val::List(areas));
                    }
                    _ => {
                        let z = get_num(1, "z", Some(0.0))?;
                        let rep = schnapps_core::spatial::section_z(&m, z);
                        let area = rep.area;
                        self.scene.push_section(part_name, rep);
                        return Ok(Val::Num(area));
                    }
                }
            }
            "range" => {
                let has_kw = !kw.is_empty();
                self.recycle_kw_buf(kw);
                return Ok(Val::List(pipe_expr::expand_range(
                    pos,
                    has_kw,
                    MAX_COMP_ITERS,
                    &ctx,
                )?));
            }
            "features" | "facts" => {
                let (val, part_name) = if let Some(v) = pos.first() {
                    (v, arg_names.pos.first().and_then(|o| o.as_deref()))
                } else if let Some(v) = kw.get("part") {
                    (v, arg_names.kw.get("part").map(String::as_str))
                } else if let Some(v) = kw.get("p") {
                    (v, arg_names.kw.get("p").map(String::as_str))
                } else {
                    return Err(format!("{ctx}: missing part"));
                };
                if let Some(name) = part_name {
                    if let Ok((_, rep)) = self.scene.features(Some(name)) {
                        let count = (rep.planes.len() + rep.cylinders.len()) as f64;
                        let summary = rep.summary(name, self.scene.unit);
                        self.scene.push_note(summary);
                        return Ok(Val::Num(count));
                    }
                }
                let m = val.as_mesh(&ctx)?;
                let rep = schnapps_core::features::extract_features(&m);
                let count = (rep.planes.len() + rep.cylinders.len()) as f64;
                self.scene
                    .push_note(rep.summary(part_name.unwrap_or("part"), self.scene.unit));
                return Ok(Val::Num(count));
            }
            "checkpoint" => {
                let tag = pos
                    .first()
                    .or(kw.get_any(&["name", "tag"]))
                    .ok_or(format!("{ctx}: missing tag"))?
                    .as_str(&ctx)?;
                self.scene.checkpoint(tag);
                return Ok(Val::Bool(true));
            }
            "rollback" => {
                let tag = pos
                    .first()
                    .or(kw.get_any(&["name", "tag"]))
                    .ok_or(format!("{ctx}: missing tag"))?
                    .as_str(&ctx)?;
                self.scene
                    .rollback(tag)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                self.vars.clear();
                for (k, &v) in self.scene.scalars() {
                    self.vars.insert(k.clone(), Val::Num(v));
                }
                return Ok(Val::Bool(true));
            }
            // Script coordinate frame: "y_up" (glTF/Godot) or "z_up" (Schnapps default).
            "axes" => {
                let up = pos
                    .first()
                    .or_else(|| kw.get("up"))
                    .ok_or(format!("{ctx}: missing frame (\"y_up\" or \"z_up\")"))?
                    .as_str(&ctx)?;
                let y_up = match up.trim().to_ascii_lowercase().as_str() {
                    "y_up" | "y" | "yup" => true,
                    "z_up" | "z" | "zup" => false,
                    other => {
                        return Err(format!(
                            "{ctx}: unknown frame '{other}' (expected \"y_up\" or \"z_up\")"
                        ))
                    }
                };
                self.scene.export_settings.y_up = y_up;
                self.axes = Some(y_up);
                return Ok(Val::Bool(true));
            }
            "camera" => {
                let eye = kw
                    .get_any(&["eye", "at", "pos"])
                    .or(pos.first())
                    .map(|v| v.as_vec3(&ctx))
                    .transpose()?
                    .unwrap_or(Vec3::new(3.0, -4.0, 2.5));
                let target = kw
                    .get_any(&["target", "look_at"])
                    .or(pos.get(1))
                    .map(|v| v.as_vec3(&ctx))
                    .transpose()?
                    .unwrap_or(Vec3::ZERO);
                let up = kw
                    .get("up")
                    .or(pos.get(2))
                    .map(|v| v.as_vec3(&ctx))
                    .transpose()?
                    .unwrap_or(Vec3::Z);
                let fov_deg = get_num_any(3, &["fov", "fov_deg"], Some(35.0))?;
                if !fov_deg.is_finite() || !(1.0..179.0).contains(&fov_deg) {
                    return Err(format!(
                        "{ctx}: fov must be in (1, 179) degrees (got {fov_deg})"
                    ));
                }
                let znear = kw
                    .get("znear")
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.01);
                let zfar = kw.get("zfar").map(|v| v.as_num(&ctx)).transpose()?;
                let cam_name = kw
                    .get("name")
                    .map(|v| v.as_str(&ctx).map(str::to_string))
                    .transpose()?
                    .unwrap_or_else(|| format!("camera_{}", self.scene.cameras().len()));
                self.scene.add_camera(schnapps_core::SceneCamera {
                    name: cam_name,
                    eye,
                    target,
                    up,
                    fov_deg,
                    znear,
                    zfar,
                });
                return Ok(Val::Bool(true));
            }
            "light" | "sun" => {
                let (kind, pos_shift) = if name == "sun" {
                    (schnapps_core::SceneLightKind::Directional, 0usize)
                } else {
                    let kind_str = kw
                        .get_any(&["kind", "type"])
                        .or(pos.first())
                        .map(|v| v.as_str(&ctx))
                        .transpose()?
                        .unwrap_or("directional");
                    let k = match kind_str.to_ascii_lowercase().as_str() {
                        "directional" | "sun" | "dir" => schnapps_core::SceneLightKind::Directional,
                        "point" | "omni" => schnapps_core::SceneLightKind::Point,
                        "spot" => schnapps_core::SceneLightKind::Spot,
                        other => {
                            return Err(format!(
                                "{ctx}: unknown light kind '{other}' (expected directional, point, or spot)"
                            ));
                        }
                    };
                    let shifted =
                        usize::from(kw.get_any(&["kind", "type"]).is_none() && !pos.is_empty());
                    (k, shifted)
                };
                let lpos = kw
                    .get_any(&["at", "pos", "dir"])
                    .or(pos.get(pos_shift))
                    .map(|v| v.as_vec3(&ctx))
                    .transpose()?
                    .unwrap_or(Vec3::new(4.0, -4.0, 6.0));
                let target = kw
                    .get_any(&["target", "look_at"])
                    .or(pos.get(pos_shift + 1))
                    .map(|v| v.as_vec3(&ctx))
                    .transpose()?
                    .unwrap_or(Vec3::ZERO);
                let color = if let Some(cv) = kw.get("color").or(pos.get(pos_shift + 2)) {
                    let v = cv.as_vec3(&ctx)?;
                    [
                        v.x.clamp(0.0, 1.0),
                        v.y.clamp(0.0, 1.0),
                        v.z.clamp(0.0, 1.0),
                    ]
                } else {
                    [1.0, 1.0, 1.0]
                };
                let intensity = kw
                    .get("intensity")
                    .or(pos.get(pos_shift + 3))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(1.0);
                if !intensity.is_finite() || intensity < 0.0 {
                    return Err(format!("{ctx}: intensity must be finite and >= 0"));
                }
                let inner_cone_deg = kw
                    .get("inner_cone")
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(15.0)
                    .clamp(0.0, 89.0);
                let outer_cone_deg = kw
                    .get("outer_cone")
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(30.0)
                    .clamp(inner_cone_deg + 0.1, 89.9);
                let lname = kw
                    .get("name")
                    .map(|v| v.as_str(&ctx).map(str::to_string))
                    .transpose()?
                    .unwrap_or_else(|| format!("{}_{}", kind.as_str(), self.scene.lights().len()));
                self.scene.add_light(schnapps_core::SceneLight {
                    name: lname,
                    kind,
                    color,
                    intensity,
                    pos: lpos,
                    target,
                    inner_cone_deg,
                    outer_cone_deg,
                });
                return Ok(Val::Bool(true));
            }
            "units" | "unit" => {
                let name = pos
                    .first()
                    .or(kw.get_any(&["unit", "name"]))
                    .ok_or(format!("{ctx}: missing unit name (m, cm, mm, um, in, ft)"))?
                    .as_str(&ctx)?;
                let parsed = schnapps_core::Unit::parse(name).map_err(|e| format!("{ctx}: {e}"))?;
                if (self.scene.last_part_name().is_some() || self.scene.total_instance_count() > 0)
                    && self.scene.unit != parsed
                {
                    self.scene.push_warning(format!(
                        "units(\"{name}\"): unit metadata changed after parts were created; existing geometry is not rescaled"
                    ));
                }
                self.scene.unit = parsed;
                return Ok(Val::Bool(true));
            }
            "chord_tol" => {
                let tol = pos
                    .first()
                    .or(kw.get_any(&["tol", "tolerance", "error"]))
                    .ok_or(format!("{ctx}: missing chord error budget"))?
                    .as_num(&ctx)?;
                if !tol.is_finite() || tol <= 0.0 {
                    return Err(format!(
                        "{ctx}: chord_tol requires a positive finite tolerance (got {tol})"
                    ));
                }
                self.scene.set_chord_tol(Some(tol));
                return Ok(Val::Bool(true));
            }
            "anim" => {
                let name = kw
                    .get("name")
                    .or_else(|| pos.first())
                    .ok_or(format!("{ctx}: missing clip name"))?
                    .as_str(&ctx)?
                    .to_string();
                let suffixed = name.ends_with(schnapps_core::anim::LOOP_SUFFIX);
                let looped = kw
                    .get("loop")
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(suffixed);
                if suffixed && !looped {
                    return Err(format!(
                        "{ctx}: a clip named ...-loop loops; rename '{name}' or drop loop=false"
                    ));
                }
                let clip = schnapps_core::Animation {
                    name,
                    length: kw
                        .get("length")
                        .or_else(|| pos.get(1))
                        .map(|v| v.as_num(&ctx))
                        .transpose()?,
                    looped,
                    ..Default::default()
                };
                return Ok(Val::Anim(Box::new(clip)));
            }
            "undo" => {
                self.scene.undo().map_err(|e| match e {
                    schnapps_core::SceneError::NothingToUndo => format!(
                        "{ctx}: {e}. Undo reverts a whole earlier eval. \
                         Within this script, use checkpoint(\"x\") before editing and rollback(\"x\") to restore it."
                    ),
                    e => format!("{ctx}: {e}"),
                })?;
                self.vars.clear();
                for (k, &v) in self.scene.scalars() {
                    self.vars.insert(k.clone(), Val::Num(v));
                }
                return Ok(Val::Bool(true));
            }
            // Scene-wide vertex-color bakes over all parts as they are now: call after the geometry.
            "bake_ao" | "bake_wear" => {
                let num = |k: &str| kw.get(k).map(|v| v.as_num(&ctx)).transpose();
                let samples = |d: u32| -> Result<u32, String> {
                    Ok(match kw.get("samples") {
                        Some(v) => whole_count(v.as_num(&ctx)?, &ctx)? as u32,
                        None => d,
                    })
                };
                let skip: Vec<String> = match kw.get("skip") {
                    None => Vec::new(),
                    Some(Val::List(items)) => {
                        items.iter().map(|v| v.as_str(&ctx).map(str::to_string)).collect::<Result<_, _>>()
                            .map_err(|_| format!("{ctx}: skip= takes part names in quotes, e.g. skip=[\"Glass\", \"Lamp\"]"))?
                    }
                    Some(v) => vec![v.as_str(&ctx).map(str::to_string).map_err(|_| {
                        format!("{ctx}: skip= takes part names in quotes, e.g. skip=[\"Glass\", \"Lamp\"]")
                    })?],
                };
                let tris = |scene: &Scene| -> usize {
                    scene.part_names().iter().filter_map(|n| scene.get_part(n).ok())
                        .flat_map(|m| &m.faces).map(|f| f.verts.len().saturating_sub(2)).sum()
                };
                let before = tris(self.scene);
                let n = if name == "bake_ao" {
                    let d = schnapps_core::bake::AoParams::default();
                    let p = schnapps_core::bake::AoParams {
                        samples: samples(d.samples)?,
                        dist: num("dist")?.unwrap_or(d.dist),
                        strength: num("strength")?.map_or(d.strength, |x| x as f32),
                        max_edge: num("max_edge")?.unwrap_or(d.max_edge),
                        tol: num("tol")?.map_or(d.tol, |x| x as f32),
                        budget: match kw.get("budget") {
                            Some(v) => whole_count_named(v.as_num(&ctx)?, "budget", &ctx)?,
                            None => d.budget,
                        },
                        see_through: kw
                            .get("see_through")
                            .map(|v| v.as_bool(&ctx))
                            .transpose()?
                            .unwrap_or(false),
                    };
                    self.scene.bake_parts_except(Some(&p), None, &skip)
                } else {
                    let d = schnapps_core::bake::WearParams::default();
                    let p = schnapps_core::bake::WearParams {
                        edge: num("edge")?.map_or(d.edge, |x| x as f32),
                        cavity: num("cavity")?.unwrap_or(d.cavity),
                        samples: samples(d.samples)?,
                        width: num("width")?.unwrap_or(d.width),
                        show: kw
                            .get("show")
                            .map(|v| v.as_bool(&ctx))
                            .transpose()?
                            .unwrap_or(false),
                    };
                    self.scene.bake_parts_except(None, Some(&p), &skip)
                }
                .map_err(|e| format!("{ctx}: {e}"))?;
                let (names, st) = n;
                if names.is_empty() {
                    return Err(format!(
                        "{ctx}: no parts to bake yet; call {name}() after the geometry"
                    ));
                }
                if st.total() > 0 || st.unfinished.is_some() {
                    // Where the triangles went, biggest first, and why refinement stopped.
                    let mut per: Vec<(usize, &String)> = st
                        .added
                        .iter()
                        .copied()
                        .zip(&names)
                        .filter(|&(k, _)| k > 0)
                        .collect();
                    per.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(b.1)));
                    let parts = per
                        .iter()
                        .map(|(k, n)| format!("{n} +{k}"))
                        .collect::<Vec<_>>()
                        .join(", ");
                    let why = match st.unfinished {
                        None => "converged: AO error under tol everywhere".to_string(),
                        Some(u) => format!(
                            "{}: {} edges still over tol (worst {:.2}); raise budget, tol or max_edge to finish",
                            if u.budget_hit { "budget spent" } else { "round limit" },
                            u.edges_left,
                            u.worst
                        ),
                    };
                    let times = (before + st.total()) as f64 / before.max(1) as f64;
                    let heavy = if times >= 3.0 {
                        format!(
                            "; the model is now {times:.1} times as heavy, a lower budget= or a larger max_edge= or tol= keeps it light"
                        )
                    } else {
                        String::new()
                    };
                    self.scene.push_note(format!(
                        "{ctx}: AO refinement added {} triangles ({why}): {parts}{heavy}",
                        st.total()
                    ));
                }
                        self.baked_parts = self.scene.part_names();
                return Ok(Val::Bool(true));
            }
            // Texture bake into a generated uv2 atlas: call last, after the geometry and any bake_ao.
            "bake_ao_tex" => {
                let num = |k: &str| kw.get(k).map(|v| v.as_num(&ctx)).transpose();
                let count = |k: &str, d: u32| -> Result<u32, String> {
                    Ok(match kw.get(k) {
                        Some(v) => whole_count_named(v.as_num(&ctx)?, k, &ctx)? as u32,
                        None => d,
                    })
                };
                let d = schnapps_core::texbake::TexBakeParams::default();
                let (da, dw) = (d.ao, schnapps_core::bake::WearParams::default());
                let wear = kw
                    .get("wear")
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(true);
                let p = schnapps_core::texbake::TexBakeParams {
                    size: count("size", d.size)?,
                    margin: count("margin", d.margin)?,
                    ao: schnapps_core::bake::AoParams {
                        samples: count("samples", da.samples)?,
                        dist: num("dist")?.unwrap_or(da.dist),
                        strength: num("strength")?.map_or(da.strength, |x| x as f32),
                        see_through: kw
                            .get("see_through")
                            .map(|v| v.as_bool(&ctx))
                            .transpose()?
                            .unwrap_or(false),
                        ..da
                    },
                    wear: wear
                        .then(|| -> Result<_, String> {
                            Ok(schnapps_core::bake::WearParams {
                                edge: num("edge")?.map_or(dw.edge, |x| x as f32),
                                cavity: num("cavity")?.unwrap_or(dw.cavity),
                                samples: count("wear_samples", dw.samples)?,
                                width: num("width")?.unwrap_or(dw.width),
                                show: false,
                            })
                        })
                        .transpose()?,
                };
                let st = self.scene.bake_parts_tex(&p).map_err(|e| match e {
                    schnapps_core::SceneError::EmptyScene => {
                        format!(
                            "{ctx}: no parts to bake yet; call bake_ao_tex() after the geometry"
                        )
                    }
                    e => format!("{ctx}: {e}"),
                })?;
                let side = (p.size as f64).powi(2);
                self.scene.push_note(format!(
                    "{ctx}: {}² AO atlas, {} uv2 charts, {:.0}% texels covered{}{}",
                    p.size,
                    st.charts,
                    100.0 * st.texels as f64 / side,
                    if st.split > 0 {
                        format!(", {} folded charts split", st.split)
                    } else {
                        String::new()
                    },
                    if st.overlap > 0 {
                        format!(", {} overlapping texels", st.overlap)
                    } else {
                        String::new()
                    },
                ));
                        self.baked_parts = self.scene.part_names();
                return Ok(Val::Bool(true));
            }
            // Normal map of high part(s) onto low part(s); the high parts become bake-only.
            "bake_normal" => return self.eval_bake_normal(&pos, &kw, &ctx),
            "del" | "remove" => {
                let target = pos
                    .first()
                    .or(kw.get_any(&["name", "tag"]))
                    .ok_or(format!("{ctx}: missing part name"))?
                    .as_str(&ctx)?;
                self.scene
                    .remove_part(target)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                self.vars.remove(target);
                return Ok(Val::Bool(true));
            }
            // Scene-wide glTF export defaults: `pivot("base")`, `smooth(50)`, `flat()` (no mesh argument).
            "pivot" | "smooth" | "flat" if !matches!(pos.first(), Some(Val::Mesh(_))) => {
                match name {
                    "pivot" => {
                        let v = pos.first().or(kw.get("mode")).ok_or(format!(
                            "{ctx}: missing pivot mode (\"origin\", \"center\", \"base\")"
                        ))?;
                        if kw.contains_key("at") || matches!(v, Val::List(_) | Val::Num3(_)) {
                            return Err(format!("{ctx}: a point pivot applies to one part: `part | pivot((x, y, z))`"));
                        }
                        self.scene.export_settings.pivot =
                            schnapps_core::Pivot::parse(v.as_str(&ctx)?)
                                .map_err(|e| format!("{ctx}: {e}"))?;
                    }
                    "smooth" => {
                        if kw.contains_key("weighted") || pos.len() > 1 {
                            return Err(format!("{ctx}: the scene default takes only an angle; use `part | smooth(angle, weighted)` per part"));
                        }
                        let angle = kw
                            .get("angle")
                            .or(pos.first())
                            .map(|v| v.as_num(&ctx))
                            .transpose()?
                            .unwrap_or(schnapps_core::mesh::DEFAULT_SMOOTH_ANGLE_DEG);
                        self.scene.export_settings.smooth_deg = Some(angle.clamp(0.0, 180.0));
                    }
                    // Bare `flat()`: parts are flat-shaded unless they call `smooth()` themselves.
                    _ => self.scene.export_settings.smooth_deg = Some(0.0),
                }
                return Ok(Val::Bool(true));
            }
            "group" => {
                let path = pos
                    .first()
                    .or(kw.get_any(&["path", "name"]))
                    .ok_or(format!(
                        "{ctx}: missing group path (e.g. group(\"pavilion/drum\", [\"a\", \"b\"]))"
                    ))?
                    .as_str(&ctx)?
                    .to_string();
                let parts_val = kw
                    .get_any(&["parts", "children"])
                    .or(pos.get(1))
                    .ok_or(format!("{ctx}: missing parts list (e.g. [\"a\", \"b\"])"))?;
                let mut count = 0usize;
                match parts_val {
                    Val::Str(s) | Val::BareAxis(s) => {
                        self.scene
                            .set_part_group(s, &path)
                            .map_err(|e| format!("{ctx}: {e}"))?;
                        count += 1;
                    }
                    Val::List(items) => {
                        for it in items {
                            let pname = it.as_str(&ctx)?;
                            self.scene
                                .set_part_group(pname, &path)
                                .map_err(|e| format!("{ctx}: {e}"))?;
                            count += 1;
                        }
                    }
                    _ => {
                        return Err(format!(
                            "{ctx}: parts must be a part name string or list of part name strings"
                        ))
                    }
                }
                if let Some(v) = kw.get("pivot") {
                    self.scene
                        .set_group_pivot(&path, v.as_pivot(&ctx)?)
                        .map_err(|e| format!("{ctx}: {e}"))?;
                }
                return Ok(Val::Num(count as f64));
            }
            "parent" => {
                let child = kw
                    .get("child")
                    .or_else(|| pos.first())
                    .ok_or(format!(
                        "{ctx}: parent(\"Child\", \"Parent\") needs the child part"
                    ))?
                    .as_str(&ctx)?
                    .to_string();
                let parent = kw
                    .get("parent")
                    .or_else(|| kw.get("part"))
                    .or_else(|| pos.get(1))
                    .ok_or(format!(
                        "{ctx}: parent(\"Child\", \"Parent\") needs the parent part"
                    ))?
                    .as_str(&ctx)?
                    .to_string();
                self.scene
                    .set_part_parent(&child, &parent)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                return Ok(Val::Bool(true));
            }
            "inst" | "instance" => {
                let proto = kw
                    .get_any(&["part", "mesh", "proto"])
                    .or(pos.first())
                    .ok_or(format!("{ctx}: missing prototype mesh"))?
                    .as_mesh(&ctx)?;
                let at_val = kw
                    .get_any(&["at", "pos"])
                    .or(pos.get(1))
                    .ok_or(format!("{ctx}: missing at=(x,y,z) or at=[(x,y,z), ...]"))?;
                let positions: Vec<Vec3> = if let Ok(v) = at_val.as_vec3(&ctx) {
                    vec![v]
                } else {
                    at_val.as_vec3_list(&ctx)?
                };
                let n = positions.len();
                if n == 0 {
                    return Err(format!("{ctx}: at list must not be empty"));
                }
                let rots: Vec<Vec3> =
                    if let Some(rv) = kw.get_any(&["rot", "rotate"]).or(pos.get(2)) {
                        if let Ok(v) = rv.as_vec3(&ctx) {
                            vec![v; n]
                        } else {
                            let list = rv.as_vec3_list(&ctx)?;
                            if list.len() == 1 {
                                vec![list[0]; n]
                            } else if list.len() == n {
                                list
                            } else {
                                return Err(format!(
                                    "{ctx}: rot list length ({}) must match at length ({n})",
                                    list.len()
                                ));
                            }
                        }
                    } else {
                        vec![Vec3::ZERO; n]
                    };
                let parse_scale_item = |v: &Val| -> Result<Vec3, String> {
                    if let Ok(s) = v.as_num(&ctx) {
                        if !s.is_finite() || s <= 1e-9 {
                            return Err(format!("{ctx}: scale must be positive (got {s})"));
                        }
                        Ok(Vec3::splat(s))
                    } else {
                        let sv = v.as_vec3(&ctx)?;
                        if sv.x <= 1e-9 || sv.y <= 1e-9 || sv.z <= 1e-9 {
                            return Err(format!("{ctx}: scale components must be positive"));
                        }
                        Ok(sv)
                    }
                };
                let scales: Vec<Vec3> = if let Some(sv) = kw.get("scale").or(pos.get(3)) {
                    if let Ok(one) = parse_scale_item(sv) {
                        // A flat triple is also one number per instance at n = 3.
                        // Scalars and equal triples give the same result either way.
                        if n == 3 && (one.x != one.y || one.y != one.z) {
                            return Err(format!(
                                "{ctx}: three scale numbers for 3 instances are ambiguous. Use [(s, s, s), ...] for one scale per instance or [(sx, sy, sz)] for one shared scale"
                            ));
                        }
                        vec![one; n]
                    } else if let Val::Num3([a, b, c]) = sv {
                        if n == 3 {
                            vec![Vec3::splat(*a), Vec3::splat(*b), Vec3::splat(*c)]
                        } else {
                            return Err(format!("{ctx}: scale list has 3 items for {n} instances"));
                        }
                    } else if let Val::List(items) = sv {
                        let mut out = Vec::with_capacity(items.len());
                        for it in items {
                            out.push(parse_scale_item(it)?);
                        }
                        if out.len() == 1 {
                            vec![out[0]; n]
                        } else if out.len() == n {
                            out
                        } else {
                            return Err(format!(
                                "{ctx}: scale list length ({}) must match at length ({n})",
                                out.len()
                            ));
                        }
                    } else {
                        return Err(format!("{ctx}: invalid scale value"));
                    }
                } else {
                    vec![Vec3::new(1.0, 1.0, 1.0); n]
                };
                let grp = kw
                    .get_any(&["group", "parent"])
                    .map(|v| v.as_str(&ctx).map(str::to_string))
                    .transpose()?;
                let default_name = arg_names
                    .pos
                    .first()
                    .and_then(|o| o.as_deref())
                    .or_else(|| arg_names.kw.get("part").map(String::as_str))
                    .or_else(|| arg_names.kw.get("proto").map(String::as_str))
                    .map(|s| s.trim_start_matches('_'))
                    .filter(|s| !s.is_empty())
                    .unwrap_or("inst");
                let inst_name = kw
                    .get("name")
                    .map(|v| v.as_str(&ctx))
                    .transpose()?
                    .unwrap_or(default_name)
                    .to_string();
                let transforms: Vec<schnapps_core::instancing::Trs> = (0..n)
                    .map(|i| {
                        schnapps_core::instancing::Trs::from_translation_rot_deg_scale(
                            positions[i],
                            rots[i],
                            scales[i],
                        )
                    })
                    .collect();
                let added = self
                    .scene
                    .add_instances(inst_name, proto, transforms, grp)
                    .map_err(|e| self.map_scene_err(&ctx, e))?;
                return Ok(Val::Num(added as f64));
            }
            // Face/edge region selectors: box((x0,y0,z0),(x1,y1,z1)), facing((x,y,z), deg).
            "box" if matches!(pos.first(), Some(Val::List(_) | Val::Num3(_))) => {
                let (a, b) =
                    match (pos.first(), pos.get(1)) {
                        (Some(a), Some(b)) if pos.len() == 2 && kw.is_empty() => {
                            (a.as_vec3(&ctx)?, b.as_vec3(&ctx)?)
                        }
                        _ => return Err(format!(
                            "{ctx}: box selector takes two corners: box((x0,y0,z0), (x1,y1,z1))"
                        )),
                    };
                return Ok(Val::Str(format!(
                    "box:{} {} {} {} {} {}",
                    a.x, a.y, a.z, b.x, b.y, b.z
                )));
            }
            "facing" => {
                let d = kw
                    .get("dir")
                    .or_else(|| pos.first())
                    .ok_or_else(|| format!("{ctx}: missing direction, e.g. facing((0,-1,0)) or facing((0,-1,0), 30)"))?
                    .as_vec3(&ctx)?;
                let deg = kw
                    .get("deg")
                    .or_else(|| kw.get("angle"))
                    .or_else(|| pos.get(1))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    // 5 deg: flat faces only; 30 also took rounded-bevel strips (segs >= 2).
                    .unwrap_or(5.0);
                let sel = format!("facing:{} {} {} {deg}", d.x, d.y, d.z);
                FaceSelector::parse_simple(&sel).map_err(|e| format!("{ctx}: {e}"))?;
                return Ok(Val::Str(sel));
            }
            "rename" => {
                let old = kw
                    .get("part")
                    .or_else(|| pos.first())
                    .ok_or(format!("{ctx}: rename(old, new)"))?;
                let new = kw
                    .get("name")
                    .or_else(|| pos.get(1))
                    .ok_or(format!("{ctx}: rename(old, new)"))?
                    .as_str(&ctx)?
                    .to_string();
                let part = match old {
                    Val::Mesh(m) => self.part_of(m),
                    v => Some(v.as_str(&ctx)?.to_string()),
                };
                match (part, old) {
                    (Some(old), _) => self.rename_part(&old, &new, &ctx)?,
                    // A mesh that is no part yet becomes one: names can be computed in a loop.
                    (None, Val::Mesh(m)) if self.scene.get_part(&new).is_err() => {
                        self.scene
                            .set_part(new.clone(), (**m).clone())
                            .map_err(|e| self.map_scene_err(&ctx, e))?;
                    }
                    _ => return Err(format!("{ctx}: part '{new}' already exists")),
                }
                return Ok(Val::Str(new));
            }
            // Bake-only geometry: a part (moved out of the scene) or a helper mesh that casts AO in
            // bake_ao/bake_ao_tex but is never exported, rendered or refined.
            // A node without a mesh in the exported tree.
            "empty" => {
                let name = kw
                    .get("name")
                    .or_else(|| pos.first())
                    .ok_or_else(|| format!("{ctx}: missing node name, e.g. empty(\"ScreenAnchor\", at=(0,0,1))"))?
                    .as_str(&ctx)?
                    .to_string();
                let v3 = |k: &str, i: usize| {
                    kw.get(k).or_else(|| pos.get(i)).map_or(Ok(Vec3::ZERO), |v| v.as_vec3(&ctx))
                };
                let (at, rot) = (v3("at", 1)?, v3("rot", 2)?);
                if !at.is_finite() || !rot.is_finite() {
                    return Err(format!("{ctx}: at= and rot= must be finite"));
                }
                let parent = kw
                    .get("parent")
                    .or_else(|| pos.get(3))
                    .map(|v| v.as_str(&ctx).map(str::to_string))
                    .transpose()?;
                let frame = schnapps_core::instancing::Trs::from_translation_rot_deg_scale(at, rot, Vec3::splat(1.0));
                self.scene
                    .set_empty(&name, schnapps_core::scene::EmptyNode { frame, parent })
                    .map_err(|e| format!("{ctx}: {e}"))?;
                return Ok(Val::Bool(true));
            }
            "occluder" => {
                let v = kw
                    .get("part")
                    .or_else(|| kw.get("mesh"))
                    .or_else(|| pos.first())
                    .cloned()
                    .ok_or(format!("{ctx}: occluder(part | mesh | [meshes], name=)"))?;
                let base = kw
                    .get("name")
                    .map(|v| v.as_str(&ctx).map(str::to_string))
                    .transpose()?;
                let items = match v {
                    Val::List(xs) => xs,
                    v => vec![v],
                };
                let mut names = Vec::new();
                for (i, v) in items.into_iter().enumerate() {
                    let part = match &v {
                        Val::Str(s) | Val::BareAxis(s) => Some(s.clone()),
                        Val::Mesh(m) => self
                            .scene
                            .part_names()
                            .into_iter()
                            .find(|n| self.scene.get_part(n).is_ok_and(|a| Arc::ptr_eq(a, m))),
                        _ => {
                            return Err(format!(
                                "{ctx}: occluder() takes a part name, a mesh or a list of them"
                            ))
                        }
                    };
                    let mesh = match (&part, v) {
                        (Some(p), _) => {
                            (**self.scene.get_part(p).map_err(|e| format!("{ctx}: {e}"))?).clone()
                        }
                        (None, Val::Mesh(m)) => Arc::unwrap_or_clone(m),
                        _ => unreachable!(),
                    };
                    let name = match (&base, &part) {
                        (Some(b), _) if i == 0 => b.clone(),
                        (Some(b), _) => format!("{b}{i}"),
                        (None, Some(p)) => p.clone(),
                        (None, None) => (1..)
                            .map(|k| format!("occluder{k}"))
                            .find(|n| {
                                !self.scene.occluder_names().contains(&n.as_str())
                                    && self.scene.get_part(n).is_err()
                            })
                            .unwrap(),
                    };
                    if let Some(p) = &part {
                        if p != &name {
                            self.scene
                                .remove_part(p)
                                .map_err(|e| format!("{ctx}: {e}"))?;
                        }
                        // Keep later reads of the name from silently using a part that is gone.
                        self.vars.remove(p);
                    }
                    self.scene.set_occluder(name.clone(), mesh);
                    names.push(Val::Str(name));
                }
                return Ok(if names.len() == 1 {
                    names.pop().unwrap()
                } else {
                    Val::List(names)
                });
            }
            // Viewport-only reference image plane, aligned to an orthographic view; never exported.
            "refimage" => {
                let usage = "refimage(\"sheet.png\", view=\"left\", crop=(x,y,w,h), size=(w_m,h_m) | scale=px_per_m, center=(x,y,z), opacity=0.5, behind=true)";
                let path = kw
                    .get("path")
                    .or_else(|| kw.get("file"))
                    .or_else(|| pos.first())
                    .ok_or(format!("{ctx}: {usage}"))?
                    .as_str(&ctx)?
                    .to_string();
                let view = kw
                    .get("view")
                    .or_else(|| pos.get(1))
                    .ok_or(format!("{ctx}: view= is required; {usage}"))?
                    .as_str(&ctx)?
                    .to_string();
                let nums = |v: &Val, n: usize, what: &str| -> Result<Vec<f64>, String> {
                    match v {
                        Val::List(xs) if xs.len() == n => {
                            xs.iter().map(|x| x.as_num(&ctx)).collect()
                        }
                        _ => Err(format!("{ctx}: {what} must be a tuple of {n} numbers")),
                    }
                };
                let crop = kw
                    .get("crop")
                    .map(|v| nums(v, 4, "crop").map(|c| [c[0], c[1], c[2], c[3]]))
                    .transpose()?;
                let mpu = self.scene.unit.meters_per_unit();
                let size = match (kw.get("size"), kw.get("scale")) {
                    (Some(_), Some(_)) => return Err(format!("{ctx}: give size= or scale=, not both")),
                    (Some(v), None) => {
                        let s = nums(v, 2, "size")?;
                        schnapps_core::render::look::RefSize::Size(s[0] / mpu, s[1] / mpu)
                    }
                    (None, Some(v)) => schnapps_core::render::look::RefSize::PxPerUnit(v.as_num(&ctx)? * mpu),
                    (None, None) => return Err(format!("{ctx}: size=(w_m, h_m) or scale=px_per_m is required so the image matches model scale")),
                };
                let center = kw
                    .get("center")
                    .map(|v| v.as_vec3(&ctx).map(|c| [c.x, c.y, c.z]))
                    .transpose()?;
                let opacity = kw
                    .get("opacity")
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.5) as f32;
                let behind = kw
                    .get("behind")
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(true);
                let image = self
                    .scene
                    .load_texture(&path, true)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                let mut r = schnapps_core::render::look::RefImage::new(
                    &view, image, crop, size, center, opacity, behind,
                )
                .map_err(|e| format!("{ctx}: {e}"))?;
                r.rot = kw
                    .get("rot")
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0);
                r.flip = kw
                    .get("flip")
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(false);
                let name = format!("ref_{}", r.view);
                self.scene.set_refimage(r);
                return Ok(Val::Str(name));
            }
            // Godot import collision: a hull/box/trimesh node with a -colonly/-convcolonly suffix.
            "collider" => {
                let part = kw.get("part").or_else(|| pos.first()).ok_or(format!(
                    "{ctx}: collider(part, \"convex\"|\"box\"|\"trimesh\", only=true)"
                ))?;
                let part = match part {
                    Val::Mesh(m) => self.part_of(m)
                        .ok_or(format!("{ctx}: this mesh is not a scene part; pass the part name, e.g. collider(\"Body\")"))?,
                    v => v.as_str(&ctx)?.to_string(),
                };
                let kind = kw
                    .get("kind")
                    .or_else(|| kw.get("shape"))
                    .or_else(|| pos.get(1))
                    .map(|v| v.as_str(&ctx))
                    .transpose()?
                    .unwrap_or("convex")
                    .to_string();
                let only = kw
                    .get("only")
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(true);
                let suffix = match (kind.as_str(), only) {
                    ("trimesh", true) => "-colonly",
                    ("trimesh", false) => "-col",
                    ("convex" | "box", true) => "-convcolonly",
                    ("convex", false) => "-convcol",
                    ("box", false) => return Err(format!("{ctx}: box collider needs only=true (a visible box would show in game)")),
                    _ => return Err(format!("{ctx}: collider kind must be \"convex\", \"box\" or \"trimesh\", got '{kind}'")),
                };
                if !only {
                    if !self.scene.inst_copies(&part).is_empty() {
                        return Err(format!(
                            "{ctx}: '{part}' is an inst() set; its copies need only=true"
                        ));
                    }
                    // Godot keeps the mesh and adds a body to it: tag the visual part itself.
                    let new = format!("{part}{suffix}");
                    self.rename_part(&part, &new, &ctx)?;
                    return Ok(Val::Str(new));
                }
                let max_faces = match kw.get("faces") {
                    Some(Val::Num(n)) => n.max(4.0) as usize,
                    Some(_) => return Err(format!(
                        "{ctx}: faces= here is a number, the most triangles of the collider, not a selection. For a collider over a region, model its shape as a part, then rename(\"Shape\", \"{part}_col{suffix}\") and parent() it"
                    )),
                    None if kind == "trimesh" => 2000,
                    // Physics engines take at most 256 vertices in a hull.
                    None => 500,
                };
                // Copies of an inst() set get a collider each, under the group they are in.
                let copies = self.scene.inst_copies(&part).to_vec();
                let src = match copies.first() {
                    Some(copy) => copy.mesh.clone(),
                    None => self
                        .scene
                        .get_part(&part)
                        .map_err(|e| format!("{ctx}: {e}"))?
                        .clone(),
                };
                let op_id = self.scene.next_op();
                let mut col = if kind == "box" {
                    let bb = src.aabb();
                    let sz = bb.size();
                    let mut b = schnapps_core::primitives::make_box(
                        sz.x.max(1e-6),
                        sz.y.max(1e-6),
                        sz.z.max(1e-6),
                        op_id,
                    );
                    b.translate(bb.center());
                    b
                } else if kind == "convex" {
                    let (hull, miss) = schnapps_core::hull::convex_hull(
                        &src.verts, max_faces, op_id,
                    )
                    .ok_or(format!(
                        "{ctx}: '{part}' is flat, so it has no convex hull; use \"box\""
                    ))?;
                    if miss > 0.0 {
                        self.scene.push_note(format!(
                            "{ctx}: the hull stops at {max_faces} triangles and '{part}' sticks out by up to {miss:.2e}; faces= sets the limit"
                        ));
                    }
                    hull
                } else if src.faces.len() > max_faces {
                    schnapps_core::ops::decimate_mesh(&src, 1.0, Some(max_faces), op_id)
                        .unwrap_or_else(|e| {
                            self.scene.push_warning(format!(
                                "{ctx}: decimate failed ({e}); collider keeps all {} faces",
                                src.faces.len()
                            ));
                            (*src).clone()
                        })
                } else {
                    (*src).clone()
                };
                for f in &mut col.faces {
                    f.mat_id = 0;
                }
                col.materials.clear();
                col.pivot = src.pivot;
                let named = kw.get("name").map(|v| v.as_str(&ctx)).transpose()?;
                let base = |node: &str| named.map_or(format!("{node}_col"), str::to_string);
                let group = self.scene.part_group(&part).map(str::to_string);
                let placed: Vec<(String, PolyMesh, Option<String>)> = if copies.is_empty() {
                    vec![(format!("{}{suffix}", base(&part)), col, group)]
                } else {
                    let index = |i: usize| {
                        if named.is_some() && copies.len() > 1 {
                            format!("_{i}")
                        } else {
                            String::new()
                        }
                    };
                    copies
                        .iter()
                        .enumerate()
                        .map(|(i, c)| {
                            (
                                format!("{}{}{suffix}", base(&c.name), index(i)),
                                c.trs.transform_mesh(&col),
                                c.group.clone(),
                            )
                        })
                        .collect()
                };
                let mut names = Vec::new();
                for (name, mesh, group) in placed {
                    self.scene
                        .set_part(name.clone(), mesh)
                        .map_err(|e| self.map_scene_err(&ctx, e))?;
                    if let Some(g) = group {
                        self.scene
                            .set_part_group(&name, &g)
                            .map_err(|e| format!("{ctx}: {e}"))?;
                    }
                    if copies.is_empty() && name != part {
                        self.scene.set_collider_part(&name, &part);
                    }
                    names.push(Val::Str(name));
                }
                return Ok(if names.len() == 1 {
                    names.pop().unwrap()
                } else {
                    Val::List(names)
                });
            }
            "between" => {
                let a = kw
                    .get("a")
                    .or(pos.first())
                    .ok_or_else(|| {
                        format!("{ctx}: missing first face selector (e.g. between(top, sides))")
                    })?
                    .as_str(&ctx)?;
                let b = kw
                    .get("b")
                    .or(pos.get(1))
                    .ok_or_else(|| {
                        format!("{ctx}: missing second face selector (e.g. between(top, sides))")
                    })?
                    .as_str(&ctx)?;
                FaceSelector::parse_simple(a).map_err(|e| format!("{ctx}: {e}"))?;
                FaceSelector::parse_simple(b).map_err(|e| format!("{ctx}: {e}"))?;
                return Ok(Val::Str(format!("between:{a},{b}")));
            }
            "slope" => {
                let min_deg = kw
                    .get_any(&["min", "min_deg"])
                    .or(pos.first())
                    .ok_or_else(|| format!("{ctx}: missing min_deg (e.g. slope(55, 90))"))?
                    .as_num(&ctx)?;
                let max_deg = kw
                    .get_any(&["max", "max_deg"])
                    .or(pos.get(1))
                    .ok_or_else(|| format!("{ctx}: missing max_deg (e.g. slope(55, 90))"))?
                    .as_num(&ctx)?;
                let sel_str = format!("slope({min_deg},{max_deg})");
                FaceSelector::parse_simple(&sel_str).map_err(|e| format!("{ctx}: {e}"))?;
                return Ok(Val::Str(sel_str));
            }
            "include" => {
                let path = kw
                    .get_any(&["path", "file"])
                    .or(pos.first())
                    .ok_or_else(|| {
                        format!("{ctx}: missing file path (e.g. include(\"lib.schnapps\"))")
                    })?
                    .as_str(&ctx)?
                    .to_string();
                if self.include_stack.len() >= MAX_INCLUDE_DEPTH {
                    return Err(format!(
                        "{ctx}: include depth exceeds limit ({MAX_INCLUDE_DEPTH})"
                    ));
                }
                let (inc_src, canon_key, next_dir) = self
                    .scene
                    .load_include_text(&path, self.current_dir.as_deref())
                    .map_err(|e| format!("{ctx}: {e}"))?;
                if self.include_stack.iter().any(|k| k == &canon_key) {
                    return Err(format!("{ctx}: include cycle detected for '{path}'"));
                }
                let inc_toks: Arc<[(Tok, usize)]> =
                    Arc::from(tokenize(&inc_src).map_err(|e| format!("{ctx}: in '{path}': {e}"))?);
                self.include_stack.push(canon_key);
                let saved_toks = std::mem::replace(&mut self.toks, inc_toks);
                let saved_pos = std::mem::replace(&mut self.pos, 0);
                let saved_dir = std::mem::replace(&mut self.current_dir, next_dir);
                let own_axes = self.axes;
                let run_res = self.run_stmts();
                self.toks = saved_toks;
                self.pos = saved_pos;
                self.current_dir = saved_dir;
                self.include_stack.pop();
                // A library's axes are its own.
                if let Some(y_up) = own_axes {
                    self.scene.export_settings.y_up = y_up;
                    self.axes = own_axes;
                }
                run_res.map_err(|e| format!("{ctx}: in '{path}': {e}"))?;
                return Ok(Val::Bool(true));
            }
            "load_csv" => {
                let path = kw
                    .get_any(&["path", "file"])
                    .or(pos.first())
                    .ok_or_else(|| format!("{ctx}: missing CSV path or asset key"))?
                    .as_str(&ctx)?;
                let skip_header = kw
                    .get("header")
                    .or(pos.get(1))
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(false);
                let sep_str = kw
                    .get_any(&["sep", "delimiter"])
                    .or(pos.get(2))
                    .map(|v| v.as_str(&ctx))
                    .transpose()?
                    .unwrap_or(",");
                let sep = sep_str.chars().next().unwrap_or(',');
                let bytes = self
                    .scene
                    .read_sandboxed_asset_bytes(path)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                let text = std::str::from_utf8(&bytes)
                    .map_err(|_| format!("{ctx}: '{path}' is not valid UTF-8"))?;
                let mut rows = Vec::new();
                let mut skipped = false;
                for raw_line in text.lines() {
                    let line_s = raw_line.trim();
                    if line_s.is_empty() || line_s.starts_with('#') {
                        continue;
                    }
                    if skip_header && !skipped {
                        skipped = true;
                        continue;
                    }
                    let cells: Vec<Val> = line_s
                        .split(sep)
                        .map(|cell| {
                            let c = cell.trim().trim_matches('"');
                            if let Ok(n) = c.parse::<f64>() {
                                if n.is_finite() {
                                    return Val::Num(n);
                                }
                            }
                            Val::Str(c.to_string())
                        })
                        .collect();
                    rows.push(Val::List(cells));
                }
                return Ok(Val::List(rows));
            }
            "load_json" => {
                let path = kw
                    .get_any(&["path", "file"])
                    .or(pos.first())
                    .ok_or_else(|| format!("{ctx}: missing JSON path or asset key"))?
                    .as_str(&ctx)?;
                let key_path = kw
                    .get("key")
                    .or(pos.get(1))
                    .map(|v| v.as_str(&ctx))
                    .transpose()?;
                let bytes = self
                    .scene
                    .read_sandboxed_asset_bytes(path)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                let root: serde_json::Value = serde_json::from_slice(&bytes)
                    .map_err(|e| format!("{ctx}: invalid JSON in '{path}': {e}"))?;
                let mut cur = &root;
                if let Some(kp) = key_path {
                    for seg in kp.split('.').filter(|s| !s.is_empty()) {
                        if let Some(obj) = cur.as_object() {
                            cur = obj.get(seg).ok_or_else(|| {
                                format!("{ctx}: key '{seg}' not found in JSON path '{kp}'")
                            })?;
                        } else if let Some(arr) = cur.as_array() {
                            let idx = seg.parse::<usize>().map_err(|_| {
                                format!("{ctx}: expected array index for '{seg}' in '{kp}'")
                            })?;
                            cur = arr.get(idx).ok_or_else(|| {
                                format!("{ctx}: index {idx} out of bounds in '{kp}'")
                            })?;
                        } else {
                            return Err(format!(
                                "{ctx}: cannot traverse '{seg}' into non-container JSON value"
                            ));
                        }
                    }
                }
                return json_to_val(cur, &ctx);
            }
            "decal_anchor" | "anchor" if !matches!(pos.first(), Some(Val::Mesh(_))) => {
                let part_opt = kw.get("part").map(|v| v.as_str(&ctx)).transpose()?;
                let target_mesh = match part_opt {
                    Some(p) => self.scene.try_get_part(p),
                    None => self
                        .scene
                        .last_part_name()
                        .and_then(|p| self.scene.try_get_part(p)),
                };
                let anchor = parse_decal_anchor_val(
                    &pos,
                    &kw,
                    target_mesh.map(std::sync::Arc::as_ref),
                    &ctx,
                )?;
                self.scene
                    .add_part_decal_anchor(part_opt, anchor)
                    .map_err(|e| self.map_scene_err(&ctx, e))?;
                return Ok(Val::Bool(true));
            }
            // `conform(profile2d, onto=mesh)` is a primitive (below); on a mesh it is the pipe op.
            "conform" if !matches!(pos.first(), Some(Val::Mesh(_))) => {}
            // Functional call equivalents of pipeline ops: e.g. cut(base, cyl(...)), bevel(nut, top_rim, 0.1)
            "add" | "union" | "cut" | "sub" | "diff" | "intersect" | "smooth_add" | "sadd"
            | "smooth_cut" | "scut" | "smooth_intersect" | "sintersect" | "repair" | "bevel"
            | "shell" | "offset" | "extrude" | "inset" | "subsurf" | "subdiv" | "move"
            | "translate" | "rot" | "rotate" | "scale" | "align_z0" | "align" | "on"
            | "place_on" | "mirror" | "pattern_linear" | "pattern_radial" | "array" | "radial"
            | "mat" | "material" | "color" | "decimate" | "lod" | "smooth" | "flat"
            | "solidify" | "deform" | "unwrap" | "uv" | "box_uv" | "tangents" | "decal_anchor"
            | "anchor" | "vcolor" | "bake_color" | "remesh" | "bisect" | "imprint" | "grid_on"
            | "pivot" | "intent" | "conform" | "shrinkwrap" | "uvbox" | "uvplanar" | "uvrect" | "nudge" | "join" | "along" | "groove" => {
                if matches!(name, "mat" | "material")
                    && matches!(pos.first(), None | Some(Val::Str(_)))
                    && (!pos.is_empty() || kw.contains_key("name"))
                {
                    // No mesh: a line of its own that defines the material for later name-only uses.
                    if let Some(target) = &self.current_target {
                        return Err(format!("{ctx}: this defines a material and makes no part; write mat(...) on a line of its own, or {target} = part | mat(...)"));
                    }
                    if pos.len() + kw.len() < 2 {
                        return Err(format!("{ctx}: to define a material give its arguments, e.g. mat(\"Steel\", color=(0.6,0.6,0.65), metallic=0.8, roughness=0.4); to use it write part | mat(\"Steel\")"));
                    }
                    if kw.contains_key("faces") || kw.contains_key("tag") {
                        return Err(format!("{ctx}: faces= needs a part: part | mat(..., faces=...)"));
                    }
                    self.apply_pipe_op_inner(PolyMesh::new(), name, pos, kw, line)?;
                    return Ok(Val::Bool(true));
                }
                if pos.is_empty() {
                    return Err(format!("{ctx}: requires target mesh as first argument (or use `mesh | {name}(...)`)"));
                }
                let mut rest = pos;
                let first = rest.remove(0);
                let was_list = matches!(first, Val::List(_));
                let base = self.mesh_or_union(first, &ctx, line)?;
                // `union([a, b, c])` / `add([a, b, c])`: the list is the whole operation.
                if was_list && rest.is_empty() && kw.is_empty() && matches!(name, "add" | "union") {
                    return Ok(Val::Mesh(base));
                }
                let out = self.apply_pipe_op(base, name, rest, kw, line)?;
                return Ok(Val::Mesh(Arc::new(out)));
            }
            _ => {}
        }

        let op_id = self.scene.next_op();
        let mut prim_certs: Option<(bool, bool, bool)> = None;
        let mut mesh = match name {
            "box" => {
                let sx = get_num_any(0, &["sx", "x", "w", "width"], None)?;
                let sy = get_num_any(1, &["sy", "y", "d", "depth"], Some(sx))?;
                let sz = get_num_any(2, &["sz", "z", "h", "height"], Some(sy))?;
                if !sx.is_finite()
                    || !sy.is_finite()
                    || !sz.is_finite()
                    || sx <= 1e-9
                    || sy <= 1e-9
                    || sz <= 1e-9
                {
                    return Err(format!(
                        "{ctx}: box requires finite dimensions > 1e-9 (sx={sx}, sy={sy}, sz={sz})"
                    ));
                }
                prim_certs = Some((true, true, true));
                schnapps_core::primitives::make_box(sx, sy, sz, op_id)
            }
            "cyl" | "cylinder" | "prism" => {
                let r = get_num_any(0, &["r", "radius"], None)?;
                let h = get_num_any(1, &["h", "height", "len", "length"], None)?;
                if !r.is_finite() || !h.is_finite() || r <= 1e-9 || h <= 1e-9 {
                    return Err(format!(
                        "{ctx}: cyl requires positive radius and height (r={r}, h={h})"
                    ));
                }
                let segs_req = whole_count(
                    get_num_any(2, &["segs", "segments", "sides"], Some(32.0))?,
                    &ctx,
                )?;
                let segs = resolve_circular_segs(self.scene, "cyl", r, segs_req, 3, 128);
                let max_segs = if self.scene.chord_tol().is_some() {
                    schnapps_core::primitives::MAX_CHORD_SEGS
                } else {
                    128
                };
                let mut m = schnapps_core::primitives::make_cylinder_with_max_segs(
                    r, h, segs, max_segs, op_id,
                );
                let axis_arg = kw.get("axis").or(pos.get(3));
                orient_along_axis(&mut m, axis_arg, &ctx)?;
                if axis_arg.is_none() {
                    prim_certs = Some((true, true, true));
                }
                m
            }
            "cone" | "frustum" => {
                let r0 = get_num_any(0, &["r0", "r_bot", "r_bottom"], None)?;
                let r1 = get_num_any(1, &["r1", "r_top"], None)?;
                let h = get_num_any(2, &["h", "height"], None)?;
                if !h.is_finite()
                    || h <= 1e-9
                    || !r0.is_finite()
                    || !r1.is_finite()
                    || r0 < 0.0
                    || r1 < 0.0
                    || r0.max(r1) <= 1e-9
                {
                    return Err(format!("{ctx}: cone requires positive height and at least one positive radius (r0={r0}, r1={r1}, h={h})"));
                }
                let segs_req =
                    whole_count(get_num_any(3, &["segs", "segments"], Some(32.0))?, &ctx)?;
                let segs = resolve_circular_segs(self.scene, "cone", r0.max(r1), segs_req, 3, 128);
                let max_segs = if self.scene.chord_tol().is_some() {
                    schnapps_core::primitives::MAX_CHORD_SEGS
                } else {
                    128
                };
                let mut m = schnapps_core::primitives::make_cone_with_max_segs(
                    r0, r1, h, segs, max_segs, op_id,
                );
                let axis_arg = kw.get("axis");
                orient_along_axis(&mut m, axis_arg, &ctx)?;
                if axis_arg.is_none() {
                    prim_certs = Some((true, true, true));
                }
                m
            }
            "sphere" => {
                let r = get_num_any(0, &["r", "radius"], None)?;
                if !r.is_finite() || r <= 1e-9 {
                    return Err(format!("{ctx}: sphere requires positive radius (r={r})"));
                }
                let segs_req =
                    whole_count(get_num_any(1, &["segs", "segments"], Some(32.0))?, &ctx)?;
                let segs = resolve_circular_segs(self.scene, "sphere", r, segs_req, 4, 96);
                // rings= sets the latitude bands explicitly, so a low-poly ball
                // (e.g. segs=6, rings=4) is possible; the default keeps at least 12.
                let rings = match kw.get("rings") {
                    Some(v) => {
                        let n = whole_count(v.as_num(&ctx)?, &ctx)?;
                        warn_if_clamped(self.scene, "sphere", "rings", n, 3, 48);
                        n
                    }
                    None => (segs / 2).max(12),
                };
                let (max_u, max_v) = if self.scene.chord_tol().is_some() {
                    (
                        schnapps_core::primitives::MAX_CHORD_SEGS,
                        schnapps_core::primitives::MAX_CHORD_SEGS / 2,
                    )
                } else {
                    (96, 48)
                };
                prim_certs = Some((true, true, true));
                schnapps_core::primitives::make_sphere_with_max_segs(
                    r, segs, rings, max_u, max_v, op_id,
                )
            }
            "blob" => eval_blob(&pos, &kw, &ctx, op_id)?,
            "icosphere" => {
                let r = get_num_any(0, &["r", "radius"], None)?;
                let level =
                    get_num_any(1, &["subdiv", "subdivisions", "level", "levels"], Some(1.0))?;
                make_icosphere(r, level, op_id, &ctx)?
            }
            "torus" => {
                let maj = get_num_any(0, &["R", "major"], None)?;
                let min = get_num_any(1, &["r", "minor"], None)?;
                schnapps_core::primitives::validate_torus_radii(maj, min)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                let segs_req =
                    whole_count(get_num_any(2, &["segs", "segments"], Some(32.0))?, &ctx)?;
                let segs = resolve_circular_segs(self.scene, "torus", maj + min, segs_req, 3, 96);
                // rings= sets the tube's cross-section segments explicitly, so a
                // low-poly ring (e.g. segs=8, rings=4) is possible; the default keeps at least 12.
                let rings = match kw.get("rings") {
                    Some(v) => {
                        let n = whole_count(v.as_num(&ctx)?, &ctx)?;
                        warn_if_clamped(self.scene, "torus", "rings", n, 3, 48);
                        n
                    }
                    None => (segs / 2).max(12),
                };
                let (max_maj, max_min) = if self.scene.chord_tol().is_some() {
                    (
                        schnapps_core::primitives::MAX_CHORD_SEGS,
                        schnapps_core::primitives::MAX_CHORD_SEGS / 2,
                    )
                } else {
                    (96, 48)
                };
                let mut m = schnapps_core::primitives::make_torus_with_max_segs(
                    maj, min, segs, rings, max_maj, max_min, op_id,
                );
                orient_along_axis(&mut m, kw.get("axis"), &ctx)?;
                m
            }
            "revolve" => {
                let prof_val = kw
                    .get_any(&["profile", "points", "pts"])
                    .or(pos.first())
                    .ok_or(format!("{ctx}: missing profile list"))?;
                let mut prof = parse_revolve_profile(prof_val, &ctx)?;
                if kw
                    .get("closed")
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(false)
                {
                    prof.extend(prof.first().copied());
                }
                let segs_req =
                    whole_count(get_num_any(1, &["segs", "segments"], Some(32.0))?, &ctx)?;
                let max_r = prof.iter().map(|&(r, _)| r.abs()).fold(0.0_f64, f64::max);
                let segs = resolve_circular_segs(self.scene, "revolve", max_r, segs_req, 3, 128);
                let max_segs = if self.scene.chord_tol().is_some() {
                    schnapps_core::primitives::MAX_CHORD_SEGS
                } else {
                    128
                };
                let (mut mesh, warning) = schnapps_core::primitives::make_revolve_with_max_segs(
                    &prof, segs, max_segs, op_id,
                )
                .map_err(|e| format!("{ctx}: {e}"))?;
                if let Some(msg) = warning {
                    self.scene.push_warning(format!("line {line}: {msg}"));
                }
                // The profile's z runs along +axis: a revolve has a top and a bottom, unlike cyl().
                if matches!(kw.get("axis"), Some(Val::Str(a) | Val::BareAxis(a)) if a.eq_ignore_ascii_case("y")) {
                    mesh.rotate_deg(-90.0, 0.0, 0.0);
                } else {
                    orient_along_axis(&mut mesh, kw.get("axis"), &ctx)?;
                }
                mesh
            }
            "arc_tube" => {
                let center = if let Some(v) = kw.get_any(&["center", "at"]).or(pos.first()) {
                    v.as_vec3(&ctx)?
                } else {
                    Vec3::ZERO
                };
                let rx = get_num_any(1, &["rx", "r_x"], None)?;
                let rz = get_num_any(2, &["rz", "r_z"], Some(rx))?;
                let start = get_num_any(3, &["start", "start_deg", "a0"], Some(-90.0))?;
                let end = get_num_any(4, &["end", "end_deg", "a1"], Some(90.0))?;
                let r = get_num_any(5, &["r", "tube_r", "radius"], Some(0.08))?;
                let segs = whole_count(
                    get_num_any(6, &["segs", "segments", "arc_segs"], Some(16.0))?,
                    &ctx,
                )?;
                warn_if_clamped(self.scene, "arc_tube", "segs", segs, 4, 128);
                // rings= is the tube's cross-section, named as torus(rings=).
                let rings = whole_count(get_num_any(usize::MAX, &["rings"], Some(12.0))?, &ctx)?;
                warn_if_clamped(self.scene, "arc_tube", "rings", rings, 6, 64);
                schnapps_core::primitives::make_arc_tube(
                    center, rx, rz, start, end, r, segs, rings, op_id,
                )
                .map_err(|e| format!("{ctx}: {e}"))?
            }
            "tube" => {
                let pts = kw
                    .get_any(&["points", "pts"])
                    .or(pos.first())
                    .ok_or(format!("{ctx}: missing points"))?
                    .as_vec3_list(&ctx)?;
                // r=[...]: one radius per path point.
                let radii = match kw.get_any(&["r", "radius"]).or(pos.get(1)) {
                    Some(v @ (Val::List(_) | Val::Num3(_))) => {
                        let radii = parse_opt_scales(Some(v), &ctx)?.unwrap_or_default();
                        if radii.len() != pts.len() {
                            return Err(format!(
                                "{ctx}: r=[...] takes one radius per path point: got {} for {} points",
                                radii.len(),
                                pts.len()
                            ));
                        }
                        Some(radii)
                    }
                    _ => None,
                };
                let r = match &radii {
                    Some(radii) => radii.iter().copied().fold(0.0, f64::max),
                    None => get_num_any(1, &["r", "radius"], Some(0.08))?,
                };
                let segs = whole_count(get_num_any(2, &["segs", "segments"], Some(12.0))?, &ctx)?;
                warn_if_clamped(self.scene, "tube", "segs", segs, 6, 64);
                let closed = kw
                    .get("closed")
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(false);
                let has_scale_end = kw.contains_key("scale_end") || kw.contains_key("taper");
                let scale_end = kw
                    .get_any(&["scale_end", "taper"])
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(1.0);
                let mut scales = parse_opt_scales(kw.get("scales"), &ctx)?;
                if has_scale_end && scales.is_some() {
                    return Err(format!(
                        "{ctx}: pass either 'scales' or 'scale_end'/'taper', not both"
                    ));
                }
                if let Some(radii) = radii {
                    if has_scale_end || scales.is_some() {
                        return Err(format!(
                            "{ctx}: r=[...] already sets the radius of every point; drop 'scales'/'scale_end'"
                        ));
                    }
                    if r <= 0.0 {
                        return Err(format!("{ctx}: r=[...] needs a radius > 0"));
                    }
                    scales = Some(radii.iter().map(|x| x / r).collect());
                }
                let cap = parse_sweep_cap(kw.get("cap"), &ctx)?;
                let tapered = scales.is_some()
                    || cap != schnapps_core::curves::SweepCap::Flat
                    || (scale_end - 1.0).abs() > 1e-6;
                let smooth = whole_count(get_num_any(usize::MAX, &["smooth"], Some(0.0))?, &ctx)?;
                let mut pts = pts;
                if let Some(v) = kw.get("bend") {
                    let bend = v.as_num(&ctx)?;
                    if !bend.is_finite() || bend <= 0.0 {
                        return Err(format!("{ctx}: bend= is the elbow radius and must be > 0"));
                    }
                    if smooth > 0 {
                        return Err(format!(
                            "{ctx}: use bend= (straight runs with round elbows) or smooth= (one curve through the points), not both"
                        ));
                    }
                    let mut closed_pts = closed;
                    if pts.len() > 3 && (pts[0] - pts[pts.len() - 1]).len() < r * 1e-6 {
                        pts.pop();
                        closed_pts = true;
                    }
                    let (mut path, src, least) =
                        schnapps_core::primitives::bend_corners(&pts, bend, closed_pts);
                    if least < bend * 0.999 {
                        self.scene.push_warning(format!(
                            "line {line}: tube: bend={bend} does not fit between the points; the tightest elbow got {least:.4}"
                        ));
                    }
                    if let Some(sc) = scales.as_mut().filter(|sc| sc.len() == pts.len()) {
                        *sc = src.iter().map(|&i| sc[i]).collect();
                    }
                    if closed_pts && !closed {
                        path.push(path[0]); // stays a loop for the sweep
                    }
                    pts = path;
                }
                // Path cap is 256 points; spread what is left over the segments.
                let seg_n = pts.len().saturating_sub(if closed { 0 } else { 1 }).max(1);
                let mut n = smooth
                    .min(32)
                    .min(255usize.saturating_sub(pts.len()) / seg_n);
                if n < smooth {
                    self.scene.push_warning(format!(
                        "tube: smooth={smooth} clamped to {n} (max 32, path capped at 256 points)"
                    ));
                }
                // A bend tighter than r makes the sweep fold; the kernel rejects that, so halve
                // the spline density until it fits and say so.
                let most = n;
                let tube = loop {
                    let path = if n > 0 {
                        schnapps_core::primitives::catmull_rom_path(&pts, n, closed)
                    } else {
                        pts.clone()
                    };
                    let built = if tapered {
                        schnapps_core::curves::make_tube_tapered(
                            &path,
                            r,
                            segs,
                            closed,
                            scale_end,
                            scales.as_deref(),
                            cap,
                            op_id,
                        )
                    } else {
                        schnapps_core::primitives::make_tube(&path, r, segs, closed, op_id)
                    };
                    match built {
                        Err(_) if n > 0 => n /= 2,
                        res => break res,
                    }
                };
                if n < most {
                    self.scene.push_warning(format!(
                        "tube: smooth lowered to {n} — a bend is tighter than r={r}; spread the points or lower r"
                    ));
                }
                tube.map_err(|e| format!("{ctx}: {e}"))?
            }
            "extrude2d" => {
                let prof_val = kw
                    .get_any(&["points", "pts"])
                    .or(pos.first())
                    .ok_or(format!("{ctx}: missing points"))?;
                let mut loops = prof_val.as_region_2d(&ctx)?;
                let z0 = get_num(1, "z0", Some(0.0))?;
                let z1 = get_num(2, "z1", Some(1.0))?;
                let mut explicit_holes: Vec<Vec<(f64, f64)>> = Vec::new();
                if let Some(holes_v) = kw.get("holes") {
                    if let Val::List(items) = holes_v {
                        for h in items {
                            explicit_holes.push(h.as_vec2_list(&ctx)?);
                        }
                    } else {
                        return Err(format!("{ctx}: holes must be list of 2D polygons"));
                    }
                }
                let mut m = if loops.len() == 1 && explicit_holes.is_empty() {
                    schnapps_core::primitives::make_extrude_2d(&loops[0], z0, z1, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?
                } else if loops.len() == 1 {
                    schnapps_core::curves::make_extrude_2d_with_holes(
                        &loops[0],
                        &explicit_holes,
                        z0,
                        z1,
                        op_id,
                    )
                    .map_err(|e| format!("{ctx}: {e}"))?
                } else {
                    loops.extend(explicit_holes);
                    schnapps_core::sketch2d::extrude_region_2d(&loops, z0, z1, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?
                };
                orient_profile_plane(&mut m, kw.get("plane"), &ctx)?;
                m
            }
            "pipe" | "hollow_cyl" => {
                let r_out = get_num_any(0, &["r_out", "ro", "outer", "r"], None)?;
                let r_in = get_num_any(1, &["r_in", "ri", "inner"], None)?;
                let h = get_num_any(2, &["h", "height", "len", "length"], None)?;
                let segs_req =
                    whole_count(get_num_any(3, &["segs", "segments"], Some(32.0))?, &ctx)?;
                let segs = resolve_circular_segs(self.scene, "pipe", r_out, segs_req, 3, 128);
                let max_segs = if self.scene.chord_tol().is_some() {
                    schnapps_core::primitives::MAX_CHORD_SEGS
                } else {
                    128
                };
                let mut m = schnapps_core::primitives::make_pipe_with_max_segs(
                    r_out, r_in, h, segs, max_segs, op_id,
                )
                .map_err(|e| format!("{ctx}: {e}"))?;
                orient_along_axis(&mut m, kw.get("axis").or(pos.get(4)), &ctx)?;
                m
            }
            "loft" => {
                let secs_val = kw
                    .get_any(&["sections", "profiles"])
                    .or(pos.first())
                    .ok_or(format!("{ctx}: missing sections [(z, [(x,y),...]), ...]"))?;
                let mut sections: Vec<(f64, Vec<(f64, f64)>)> = Vec::new();
                if let Val::List(items) = secs_val {
                    for it in items {
                        if let Val::List(pair) = it {
                            if pair.len() == 2 {
                                let z = pair[0].as_num(&ctx)?;
                                let poly = pair[1].as_vec2_list(&ctx)?;
                                sections.push((z, poly));
                                continue;
                            }
                        }
                        return Err(format!(
                            "{ctx}: each loft section must be (z, [(x,y), ...])"
                        ));
                    }
                } else {
                    return Err(format!("{ctx}: sections must be a list"));
                }
                let exact = kw
                    .get("exact")
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(false);
                let k0 = sections.first().map(|(_, p)| p.len()).unwrap_or(0);
                let all_same_k = k0 >= 3 && sections.iter().all(|(_, p)| p.len() == k0);
                let segs = if exact {
                    0
                } else {
                    let s = whole_count(get_num_any(1, &["segs", "segments"], Some(24.0))?, &ctx)?;
                    if !all_same_k {
                        warn_if_clamped(self.scene, "loft", "segs", s, 8, 128);
                    }
                    // Zero is reserved for explicit exact mode in the kernel.
                    s.clamp(8, 128)
                };
                let thickness = get_num_any(2, &["thickness", "t", "wall"], Some(0.0))?;
                let align = kw
                    .get("align")
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(true);
                let interp = if let Some(iv) = kw.get_any(&["interp", "interpolation"]) {
                    schnapps_core::primitives::LoftInterp::parse(iv.as_str(&ctx)?)
                        .map_err(|e| format!("{ctx}: {e}"))?
                } else {
                    schnapps_core::primitives::LoftInterp::Linear
                };
                let steps = if let Some(sv) = kw.get_any(&["steps", "subdivs"]) {
                    let s = whole_count(sv.as_num(&ctx)?, &ctx)?;
                    warn_if_clamped(self.scene, "loft", "steps", s, 1, 64);
                    s.clamp(1, 64)
                } else if interp != schnapps_core::primitives::LoftInterp::Linear {
                    6
                } else {
                    1
                };
                schnapps_core::primitives::make_loft_interp(
                    &sections, segs, thickness, align, interp, steps, op_id,
                )
                .map_err(|e| format!("{ctx}: {e}"))?
            }
            "knurl" => {
                use schnapps_core::pattern::{make_knurl, KnurlBody, KnurlPattern};
                let pattern = match kw.get("pattern").map(|v| v.as_str(&ctx)).transpose()?.unwrap_or("diamond") {
                    "diamond" => KnurlPattern::Diamond,
                    "ribs" => KnurlPattern::Ribs,
                    "rings" => KnurlPattern::Rings,
                    other => return Err(format!("{ctx}: unknown pattern '{other}' (use diamond, ribs, rings)")),
                };
                let body = match kw.get("size") {
                    Some(Val::List(v)) if v.len() == 2 => KnurlBody::Plate {
                        w: v[0].as_num(&ctx)?,
                        l: v[1].as_num(&ctx)?,
                        t: kw
                            .get_any(&["t", "thickness"])
                            .ok_or_else(|| format!("{ctx}: a plate needs t="))?
                            .as_num(&ctx)?,
                    },
                    Some(_) => return Err(format!("{ctx}: size is (width, length) of a plate")),
                    None => {
                        let segs = whole_count(get_num_any(9, &["segs", "segments"], Some(32.0))?, &ctx)?;
                        warn_if_clamped(self.scene, "knurl", "segs", segs, 3, 128);
                        KnurlBody::Cylinder {
                            r: get_num_any(0, &["r", "radius"], None)?,
                            h: get_num_any(1, &["h", "height"], None)?,
                            segs,
                        }
                    }
                };
                let n = whole_count(get_num_any(9, &["n"], Some(24.0))?, &ctx)?;
                let depth = kw.get_any(&["depth", "d"]).map(|v| v.as_num(&ctx)).transpose()?;
                let flat = get_num_any(9, &["flat"], Some(0.4))?;
                let mut m = make_knurl(body, pattern, n, depth, flat, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                orient_along_axis(&mut m, kw.get("axis"), &ctx)?;
                m
            }
            "web" => {
                let curve = |key: &str, i: usize| {
                    kw.get(key)
                        .or(pos.get(i))
                        .ok_or_else(|| format!("{ctx}: missing curve {key}, a list of 3D points"))?
                        .as_vec3_list(&ctx)
                };
                let segs = whole_count(get_num_any(9, &["segs", "segments"], Some(16.0))?, &ctx)?;
                warn_if_clamped(self.scene, "web", "segs", segs, 1, 64);
                let hole_segs = whole_count(get_num_any(9, &["hole_segs"], Some(16.0))?, &ctx)?;
                warn_if_clamped(self.scene, "web", "hole_segs", hole_segs, 3, 64);
                let holes: Vec<(f64, f64, f64)> = kw
                    .get("holes")
                    .map(|v| v.as_vec3_list(&ctx))
                    .transpose()?
                    .unwrap_or_default()
                    .iter()
                    .map(|p| (p.x, p.y, p.z))
                    .collect();
                let t = get_num_any(2, &["t", "thickness"], None)?;
                schnapps_core::pattern::make_web(&curve("a", 0)?, &curve("b", 1)?, t, segs, &holes, hole_segs.clamp(3, 64), op_id)
                    .map_err(|e| format!("{ctx}: {e}"))?
            }
            "sheet" => {
                let rows_val = kw
                    .get_any(&["rows", "grid", "points", "pts"])
                    .or(pos.first())
                    .ok_or(format!("{ctx}: missing 3D point grid [[(x,y,z),...], ...]"))?;
                let mut grid: Vec<Vec<Vec3>> = Vec::new();
                if let Val::List(row_vals) = rows_val {
                    for rv in row_vals {
                        grid.push(rv.as_vec3_list(&ctx)?);
                    }
                } else {
                    return Err(format!("{ctx}: rows must be a list of 3D point lists"));
                }
                let open = kw
                    .get("open")
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(false);
                let thickness = get_num_any(
                    1,
                    &["thickness", "t", "wall"],
                    Some(if open { 0.0 } else { 0.02 }),
                )?;
                let wrap_u = kw
                    .get_any(&["wrap_u", "closed"])
                    .or(pos.get(2))
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(false);
                if open {
                    if thickness > 1e-6 {
                        return Err(format!(
                            "{ctx}: open=true produces a single-sided zero-thickness sheet (pass t=0 or omit t)"
                        ));
                    }
                    schnapps_core::primitives::make_sheet_open(&grid, wrap_u, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?
                } else {
                    if thickness.abs() <= 1e-6 {
                        return Err(format!(
                            "{ctx}: sheet thickness must be > 0 (or pass open=true for a single-sided open sheet outside --strict)"
                        ));
                    }
                    schnapps_core::primitives::make_sheet(&grid, thickness, wrap_u, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?
                }
            }
            "facets" => {
                let pts_val = kw
                    .get_any(&["points", "pts", "verts"])
                    .or(pos.first())
                    .ok_or(format!("{ctx}: missing 3D corner points [(x,y,z), ...]"))?;
                let points = pts_val.as_vec3_list(&ctx)?;
                let faces_val = kw.get("faces").or(pos.get(1)).ok_or(format!(
                    "{ctx}: missing face index list [(i0,i1,i2,...), ...]"
                ))?;
                let Val::List(face_rows) = faces_val else {
                    return Err(format!(
                        "{ctx}: faces must be a list of vertex-index tuples/lists"
                    ));
                };
                let mut face_indices: Vec<Vec<usize>> = Vec::with_capacity(face_rows.len());
                for (fi, row) in face_rows.iter().enumerate() {
                    let Val::List(idxs) = row else {
                        return Err(format!(
                            "{ctx}: face {fi} must be a tuple/list of vertex indices"
                        ));
                    };
                    let mut fv = Vec::with_capacity(idxs.len());
                    for item in idxs {
                        let raw = item.as_num(&ctx)?;
                        if !raw.is_finite() || raw < 0.0 || raw.fract() != 0.0 {
                            return Err(format!(
                                "{ctx}: face {fi} vertex index must be a non-negative integer (got {raw})"
                            ));
                        }
                        fv.push(raw as usize);
                    }
                    face_indices.push(fv);
                }
                let thickness = kw
                    .get_any(&["thickness", "t", "wall"])
                    .or(pos.get(2))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?;
                let offset = kw
                    .get("offset")
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0);
                let face_tags = if let Some(tv) = kw.get("tags") {
                    let Val::List(items) = tv else {
                        return Err(format!("{ctx}: tags must be a list of tag strings"));
                    };
                    let mut tags = Vec::with_capacity(items.len());
                    for item in items {
                        tags.push(item.as_str(&ctx)?.to_string());
                    }
                    Some(tags)
                } else {
                    None
                };
                schnapps_core::primitives::make_facets(
                    &points,
                    &face_indices,
                    thickness,
                    offset,
                    face_tags.as_deref(),
                    op_id,
                )
                .map_err(|e| format!("{ctx}: {e}"))?
            }
            "thread" | "helix" => {
                // Support both canonical radius+turns form (`thread(r_min, r_maj, pitch, turns)`)
                // and metric diameter+length form (`thread(major=10, pitch=1.5, length=24)` #859).
                let has_major_diam = kw.contains_key("major");
                let has_minor_diam = kw.contains_key("minor");
                let (r_min, r_maj, pitch) = if has_major_diam || has_minor_diam {
                    let r_maj_opt = match kw.get("major") {
                        Some(v) => Some(v.as_num(&ctx)? * 0.5),
                        None => kw
                            .get("r_major")
                            .or_else(|| kw.get("r_maj"))
                            .or_else(|| kw.get("r_out"))
                            .or_else(|| kw.get("r1"))
                            .or_else(|| pos.get(1))
                            .map(|v| v.as_num(&ctx))
                            .transpose()?,
                    };
                    let r_min_opt = match kw.get("minor") {
                        Some(v) => Some(v.as_num(&ctx)? * 0.5),
                        None => kw
                            .get("r_minor")
                            .or_else(|| kw.get("r_min"))
                            .or_else(|| kw.get("r_in"))
                            .or_else(|| kw.get("r0"))
                            .or_else(|| kw.get("r"))
                            .or_else(|| pos.first())
                            .map(|v| v.as_num(&ctx))
                            .transpose()?,
                    };
                    let r_maj = match (r_maj_opt, r_min_opt) {
                        (Some(rm), _) => rm,
                        (None, Some(rn)) => rn * 1.15,
                        (None, None) => {
                            return Err(format!(
                                "{ctx}: missing thread major/minor radius or diameter"
                            ));
                        }
                    };
                    let pitch = match kw
                        .get("pitch")
                        .or_else(|| kw.get("p"))
                        .or_else(|| pos.get(2))
                    {
                        Some(v) => v.as_num(&ctx)?,
                        None => r_min_opt.unwrap_or(r_maj * 0.85) * 0.3,
                    };
                    let r_min = match r_min_opt {
                        Some(rn) => rn,
                        // ISO 68-1 metric thread depth = (5/8) * (sqrt(3)/2) * pitch ≈ 0.541266 * pitch
                        None => {
                            let derived = r_maj - 0.541_265_877_365 * pitch;
                            if !derived.is_finite() || derived <= 1e-6 {
                                return Err(format!(
                                    "{ctx}: thread pitch ({pitch}) is too large for major diameter ({})",
                                    r_maj * 2.0
                                ));
                            }
                            derived
                        }
                    };
                    (r_min, r_maj, pitch)
                } else {
                    let r_min = get_num_any(0, &["r_minor", "r_min", "r_in", "r0", "r"], None)?;
                    let r_maj =
                        get_num_any(1, &["r_major", "r_maj", "r_out", "r1"], Some(r_min * 1.15))?;
                    let pitch = get_num_any(2, &["pitch", "p"], Some(r_min * 0.3))?;
                    (r_min, r_maj, pitch)
                };
                let turns = if let Some(v) = kw
                    .get("turns")
                    .or_else(|| kw.get("n"))
                    .or_else(|| pos.get(3))
                {
                    v.as_num(&ctx)?
                } else if let Some(v) = kw
                    .get("length")
                    .or_else(|| kw.get("h"))
                    .or_else(|| kw.get("height"))
                {
                    let len = v.as_num(&ctx)?;
                    if !len.is_finite() || len <= 1e-6 || !pitch.is_finite() || pitch <= 1e-6 {
                        return Err(format!(
                            "{ctx}: thread length ({len}) and pitch ({pitch}) must be positive"
                        ));
                    }
                    len / pitch
                } else {
                    4.0
                };
                let segs = whole_count(get_num_any(4, &["segs", "segments"], Some(28.0))?, &ctx)?;
                warn_if_clamped(self.scene, "thread", "segs", segs, 12, 96);
                if turns.is_finite()
                    && turns * schnapps_core::primitives::THREAD_RINGS_PER_PITCH as f64
                        > schnapps_core::primitives::THREAD_MAX_RINGS as f64
                {
                    let per = schnapps_core::primitives::THREAD_MAX_RINGS as f64 / turns;
                    self.scene.push_warning(format!(
                        "thread: turns={turns} exceeds full resolution ({} turns); only {per:.1} rings per pitch, the profile is under-sampled: stack shorter thread() segments",
                        schnapps_core::primitives::THREAD_MAX_RINGS / schnapps_core::primitives::THREAD_RINGS_PER_PITCH
                    ));
                }
                schnapps_core::primitives::make_thread(r_min, r_maj, pitch, turns, segs, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))?
            }
            "sweep" => eval_sweep(&pos, &kw, &ctx, op_id)?,
            "text3d" | "text" => {
                let txt = kw
                    .get("text")
                    .or(pos.first())
                    .ok_or(format!("{ctx}: missing text string"))?
                    .as_str(&ctx)?;
                let h = get_num_any(1, &["size", "h", "height"], Some(0.5))?;
                let d = get_num_any(2, &["depth", "d", "t"], Some(0.1))?;
                let font_path = kw
                    .get_any(&["font", "fontfile"])
                    .or(pos.get(3))
                    .map(|v| v.as_str(&ctx))
                    .transpose()?;
                if let Some(fp) = font_path {
                    let font_bytes = self
                        .scene
                        .read_sandboxed_asset_bytes(fp)
                        .map_err(|e| format!("{ctx}: {e}"))?;
                    schnapps_core::ttf::make_text_3d_ttf(txt, &font_bytes, h, d, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?
                } else {
                    let mesh = schnapps_core::primitives::make_text_3d(txt, h, d, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?;
                    if txt.chars().any(|c| c.is_ascii_lowercase()) {
                        self.scene.push_warning(format!(
                            "{ctx}: lowercase letters in \"{txt}\" are drawn as capitals (the built-in font has capitals only; pass font=\"file.ttf\" for TrueType)"
                        ));
                    }
                    mesh
                }
            }
            "gear" => {
                let teeth = whole_count_named(
                    get_num_any(0, &["teeth", "z", "n"], None)?,
                    "teeth (z)",
                    &ctx,
                )?;
                let module = get_num_any(1, &["module", "m"], Some(1.0))?;
                let h = get_num_any(2, &["h", "height"], Some(1.0))?;
                let pa = get_num_any(3, &["pressure_angle", "pa"], Some(20.0))?;
                let internal = kw
                    .get("internal")
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(false);
                if internal {
                    let rim = kw
                        .get_any(&["rim", "rim_thickness"])
                        .map(|v| v.as_num(&ctx))
                        .transpose()?
                        .unwrap_or(2.5 * module);
                    schnapps_core::primitives::make_gear_internal(teeth, module, h, pa, rim, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?
                } else {
                    let bore = get_num_any(4, &["bore", "bore_r"], Some(0.0))?;
                    let helix = get_num_any(5, &["helix", "helix_angle"], Some(0.0))?;
                    let helix_steps =
                        if let Some(v) = kw.get_any(&["helix_steps", "steps"]).or(pos.get(6)) {
                            Some(whole_count(v.as_num(&ctx)?, &ctx)?)
                        } else {
                            None
                        };
                    schnapps_core::primitives::make_gear_helical(
                        teeth,
                        module,
                        h,
                        pa,
                        bore,
                        helix,
                        helix_steps,
                        op_id,
                    )
                    .map_err(|e| format!("{ctx}: {e}"))?
                }
            }
            "bevel_gear" => {
                let teeth = whole_count_named(
                    get_num_any(0, &["teeth", "z", "n"], None)?,
                    "teeth (z)",
                    &ctx,
                )?;
                let module = get_num_any(1, &["module", "m"], Some(1.0))?;
                let cone = get_num_any(2, &["cone", "cone_angle"], Some(45.0))?;
                let default_fw =
                    0.25 * (module * (teeth as f64) * 0.5) / cone.to_radians().sin().max(0.1);
                let fw = get_num_any(3, &["face_width", "fw", "w"], Some(default_fw))?;
                let pa = get_num_any(4, &["pressure_angle", "pa"], Some(20.0))?;
                let bore = get_num_any(5, &["bore", "bore_r"], Some(0.0))?;
                schnapps_core::primitives::make_bevel_gear(teeth, module, cone, fw, pa, bore, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))?
            }
            "worm" => {
                let module = get_num_any(0, &["module", "m"], Some(1.0))?;
                let starts =
                    whole_count_named(get_num_any(1, &["starts"], Some(1.0))?, "starts", &ctx)?;
                let length = get_num_any(2, &["length", "len", "l", "h"], Some(20.0 * module))?;
                let rp = get_num_any(3, &["pitch_radius", "rp", "r"], Some(0.0))?;
                schnapps_core::primitives::make_worm(module, starts, length, rp, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))?
            }
            "heightfield" => {
                let src = kw
                    .get_any(&["source", "path", "file", "grid", "heights"])
                    .or(pos.first())
                    .ok_or_else(|| format!("{ctx}: missing elevation grid or .asc file path"))?;
                let explicit_cell = kw
                    .get("cell")
                    .or(pos.get(1))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?;
                let base_z = get_num_any(2, &["base", "base_z"], Some(0.0))?;
                let z_scale = get_num_any(3, &["z_scale", "scale_z"], Some(1.0))?;
                let (grid, default_cell) = match src {
                    Val::Str(path) => {
                        let bytes = self
                            .scene
                            .read_sandboxed_asset_bytes(path)
                            .map_err(|e| format!("{ctx}: {e}"))?;
                        let text = std::str::from_utf8(&bytes)
                            .map_err(|_| format!("{ctx}: '{path}' is not valid UTF-8"))?;
                        if text.to_ascii_lowercase().contains("ncols") {
                            schnapps_core::primitives::parse_esri_ascii_grid(text)
                                .map_err(|e| format!("{ctx}: {e}"))?
                        } else {
                            let mut rows = Vec::new();
                            for raw_line in text.lines() {
                                let line_s = raw_line.trim();
                                if line_s.is_empty() || line_s.starts_with('#') {
                                    continue;
                                }
                                let row: Vec<f64> = line_s
                                    .split(|c: char| c == ',' || c.is_whitespace())
                                    .filter(|s| !s.is_empty())
                                    .map(|tok| {
                                        tok.parse::<f64>().map_err(|_| {
                                            format!("{ctx}: invalid elevation '{tok}'")
                                        })
                                    })
                                    .collect::<Result<Vec<_>, _>>()?;
                                if !row.is_empty() {
                                    rows.push(row);
                                }
                            }
                            (rows, 1.0)
                        }
                    }
                    Val::List(rows_val) => {
                        let mut rows = Vec::with_capacity(rows_val.len());
                        for r in rows_val {
                            match r {
                                Val::List(cols) => {
                                    let row = cols
                                        .iter()
                                        .map(|v| v.as_num(&ctx))
                                        .collect::<Result<Vec<_>, _>>()?;
                                    rows.push(row);
                                }
                                _ => {
                                    return Err(format!(
                                        "{ctx}: grid must be a 2D list of elevation numbers"
                                    ))
                                }
                            }
                        }
                        (rows, 1.0)
                    }
                    _ => {
                        return Err(format!(
                            "{ctx}: expected file path string or 2D list of elevation numbers"
                        ))
                    }
                };
                let cell_x = kw
                    .get("cell_x")
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .or(explicit_cell)
                    .unwrap_or(default_cell);
                let cell_y = kw
                    .get("cell_y")
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .or(explicit_cell)
                    .unwrap_or(default_cell);
                schnapps_core::primitives::make_heightfield_from_grid(
                    &grid, cell_x, cell_y, base_z, z_scale, op_id,
                )
                .map_err(|e| format!("{ctx}: {e}"))?
            }
            "conform" => {
                let prof_val = kw
                    .get_any(&["profile", "points", "pts"])
                    .or(pos.first())
                    .ok_or_else(|| format!("{ctx}: missing 2D profile"))?;
                let prof = prof_val.as_vec2_list(&ctx)?;
                let target = kw
                    .get_any(&["onto", "target", "mesh"])
                    .or(pos.get(1))
                    .ok_or_else(|| format!("{ctx}: missing target mesh (onto=...)"))?
                    .as_mesh(&ctx)?;
                let thickness = get_num_any(2, &["t", "thickness"], Some(0.05))?;
                let dir = if let Some(dv) = kw.get_any(&["dir", "direction"]).or(pos.get(3)) {
                    dv.as_vec3(&ctx)?
                } else {
                    Vec3::new(0.0, 0.0, -1.0)
                };
                let offset = get_num_any(4, &["offset"], Some(0.0))?;
                schnapps_core::ops::conform_profile_onto_mesh(
                    &prof, &target, dir, thickness, offset, op_id,
                )
                .map_err(|e| format!("{ctx}: {e}"))?
            }
            "ellipsoid" => {
                let rx = get_num(0, "rx", None)?;
                let ry = get_num(1, "ry", Some(rx))?;
                let rz = get_num(2, "rz", Some(ry))?;
                let segs = whole_count(get_num_any(3, &["segs", "segments"], Some(32.0))?, &ctx)?;
                let default_rings = (segs / 2).clamp(12, 48) as f64;
                let rings = whole_count(get_num(4, "rings", Some(default_rings))?, &ctx)?;
                schnapps_core::primitives::make_ellipsoid(rx, ry, rz, segs, rings, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))?
            }
            "capsule" => {
                let r = get_num_any(0, &["r", "radius"], None)?;
                let h = get_num_any(1, &["h", "height", "len", "length"], Some(1.0))?;
                let segs = whole_count(get_num_any(2, &["segs", "segments"], Some(32.0))?, &ctx)?;
                let axis = kw
                    .get("axis")
                    .or(pos.get(3))
                    .map(|v| v.as_str(&ctx))
                    .transpose()?
                    .unwrap_or("z")
                    .chars()
                    .next()
                    .unwrap_or('z');
                schnapps_core::primitives::make_capsule(r, h, segs, axis, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))?
            }
            "merge" => {
                let mut meshes = Vec::new();
                if let Some(v) = kw.get_any(&["parts", "meshes"]) {
                    collect_merge_meshes(v, &mut meshes, &ctx)?;
                }
                for v in &pos {
                    collect_merge_meshes(v, &mut meshes, &ctx)?;
                }
                merge_mesh_list(&meshes, &ctx)?
            }
            "hull" => {
                let mut pts = Vec::new();
                if let Some(v) = kw.get_any(&["parts", "points", "pts"]) {
                    collect_hull_points(v, &mut pts, &ctx)?;
                }
                for v in &pos {
                    collect_hull_points(v, &mut pts, &ctx)?;
                }
                schnapps_core::ops::convex_hull_points(&pts, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))?
            }
            "nurbs_surface" => {
                let grid_val = kw
                    .get_any(&["grid", "points", "pts", "ctrl"])
                    .or(pos.first())
                    .ok_or_else(|| format!("{ctx}: missing control point grid"))?;
                let ctrl = match grid_val {
                    Val::List(rows) => {
                        rows.iter()
                            .map(|r| r.as_vec3_list(&ctx))
                            .collect::<Result<Vec<_>, _>>()?
                    }
                    _ => return Err(format!("{ctx}: control grid must be a list of point rows")),
                };
                let weights: Option<Vec<Vec<f64>>> = kw
                    .get("weights")
                    .map(|v| match v {
                        Val::List(rows) => rows
                            .iter()
                            .map(|r| match r {
                                Val::List(ws) => ws
                                    .iter()
                                    .map(|w| w.as_num(&ctx))
                                    .collect::<Result<Vec<_>, _>>(),
                                _ => Err(format!("{ctx}: weights must be a 2D list of numbers")),
                            })
                            .collect::<Result<Vec<_>, _>>(),
                        _ => Err(format!("{ctx}: weights must be a 2D list of numbers")),
                    })
                    .transpose()?;
                let deg_u = whole_count(get_num_any(1, &["degree_u", "deg_u"], Some(2.0))?, &ctx)?;
                let deg_v = whole_count(get_num_any(2, &["degree_v", "deg_v"], Some(2.0))?, &ctx)?;
                let tol = get_num_any(3, &["tol", "tolerance"], Some(0.01))?;
                let thickness = get_num_any(4, &["thickness", "t", "wall"], Some(0.05))?;
                let wrap_u = kw
                    .get_any(&["wrap_u", "closed"])
                    .or(pos.get(5))
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(false);
                schnapps_core::primitives::make_nurbs_surface(
                    &ctrl,
                    weights.as_deref(),
                    deg_u,
                    deg_v,
                    tol,
                    thickness,
                    wrap_u,
                    op_id,
                )
                .map_err(|e| format!("{ctx}: {e}"))?
            }
            "load_scene" | "load_solid" | "load" | "import"
                if name.starts_with("load_")
                    || kw
                        .get("parts")
                        .is_some_and(|v| matches!(v, Val::Bool(true))) =>
            {
                let path = kw
                    .get("path")
                    .or(pos.first())
                    .ok_or_else(|| format!("{ctx}: missing GLB path or asset"))?
                    .as_str(&ctx)?;
                let yup = kw
                    .get("yup")
                    .or(pos.get(1))
                    .map(|value| value.as_bool(&ctx))
                    .transpose()?;
                // A Y-up scene keeps glTF coordinates as they are.
                let yup = yup.or(self.scene.export_settings.y_up.then_some(false));
                let mut warnings = schnapps_core::import::GlbImportWarnings::default();
                if name == "load_solid" {
                    let parts = self
                        .scene
                        .load_glb_parts_with_warnings(path, yup, &mut warnings)
                        .map_err(|e| format!("{ctx}: {e}"))?;
                    let mesh = schnapps_core::import::union_glb_parts(parts)
                        .map_err(|e| format!("{ctx}: {e}"))?;
                    if let Some(w) = warnings.message() {
                        self.scene.push_warning(format!("{ctx}: {w}"));
                    }
                    mesh
                } else {
                    let frames = kw
                        .get("frames")
                        .map(|v| v.as_bool(&ctx))
                        .transpose()?
                        .unwrap_or(false);
                    let names = self
                        .scene
                        .import_glb_scene_with_warnings(path, yup, frames, &mut warnings)
                        .map_err(|err| self.map_scene_err(&ctx, err))?;
                    if let Some(w) = warnings.message() {
                        self.scene.push_warning(format!("{ctx}: {w}"));
                    }
                    for part in names {
                        self.vars.remove(&part);
                    }
                    return Ok(Val::Bool(true));
                }
            }
            "load" | "import" => {
                let path_or_key = kw
                    .get_any(&["path", "file"])
                    .or(pos.first())
                    .ok_or(format!("{ctx}: missing path/asset string"))?
                    .as_str(&ctx)?;
                let yup = kw
                    .get("yup")
                    .or(pos.get(1))
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?;
                let yup = yup.or(self.scene.export_settings.y_up.then_some(false));
                let do_union = kw
                    .get("union")
                    .or_else(|| pos.get(2))
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(false);
                let mut warnings = schnapps_core::import::GlbImportWarnings::default();
                let mut mesh = self
                    .scene
                    .load_asset_mesh_with_warnings(path_or_key, yup, &mut warnings)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                if let Some(w) = warnings.message() {
                    self.scene.push_warning(format!("{ctx}: {w}"));
                }
                if do_union {
                    mesh = schnapps_core::boolean::union_components(&mesh, op_id)
                        .map_err(|e| format!("{ctx}: union failed: {e}"))?;
                }
                mesh
            }
            _ => {
                // Some names are both a call and a pipe op (group, anchor): list each once.
                let mut known: Vec<&str> = CALL_NAMES.to_vec();
                known.extend(PIPE_OP_NAMES.iter().filter(|op| !CALL_NAMES.contains(op)));
                return Err(format!(
                    "{ctx}: unknown function '{name}'{}",
                    unknown_name_hint(name, &known)
                ));
            }
        };

        // Optional placement kwargs common to all primitives: rot=, at= (single OR multi-point!), z0=
        if let Some(rot) = kw.get_any(&["rot", "rotate"]) {
            let rv = rot.as_vec3(&ctx)?;
            mesh.rotate_deg(rv.x, rv.y, rv.z);
            prim_certs = None;
        }
        if name != "arc_tube" {
            if let Some(at) = kw.get_any(&["at", "center"]) {
                let pts = at.as_vec3_list(&ctx)?;
                if pts.len() > MAX_BATCH_POINTS {
                    let key = if kw.contains_key("at") {
                        "at"
                    } else {
                        "center"
                    };
                    return Err(format!(
                        "{ctx}: {key}=[...] count {} exceeds limit ({MAX_BATCH_POINTS}). \
                         For separate copies of one shape, use inst(shape, at=[...])",
                        pts.len()
                    ));
                }
                if pts.len() == 1 {
                    let (si, mf) =
                        mesh.translate_certified(pts[0], prim_certs.map(|(s, m, _)| (s, m)));
                    prim_certs = Some((
                        si,
                        mf,
                        pts[0] == Vec3::ZERO && prim_certs.is_some_and(|(_, _, st)| st),
                    ));
                } else if pts.len() > 1 {
                    prim_certs = None;
                    let base = mesh;
                    let base_bb = base.aabb();
                    let mut combined = PolyMesh::new();
                    let mut inst_bbs: Vec<Aabb> = Vec::with_capacity(pts.len());
                    for p in pts {
                        let mut inst = base.clone();
                        inst.translate(p);
                        let ibb = if base_bb.is_valid() {
                            Aabb {
                                min: base_bb.min + p,
                                max: base_bb.max + p,
                            }
                        } else {
                            inst.aabb()
                        };
                        if combined.faces.is_empty() {
                            combined = inst;
                        } else if inst_bbs.iter().any(|b| b.overlaps(&ibb, 1e-5)) {
                            combined = schnapps_core::boolean::boolean_op(
                                &combined,
                                &inst,
                                BoolOp::Union,
                                None,
                                op_id,
                            )
                            .map_err(|e| format!("{ctx}: {e}"))?;
                        } else {
                            combined.append_mesh(&inst);
                        }
                        if self.scene.max_faces_per_part > 0
                            && combined.faces.len() > self.scene.max_faces_per_part
                        {
                            return Err(format!(
                                "{ctx}: at=[...] exceeded face limit ({} > {}). \
                                 Lower segs=, split into separate parts, or use inst(proto, at=[...])",
                                combined.faces.len(),
                                self.scene.max_faces_per_part
                            ));
                        }
                        inst_bbs.push(ibb);
                    }
                    combined.placement_count = inst_bbs.len();
                    mesh = combined;
                }
            }
        }
        if name != "extrude2d" {
            if let Some(z0v) = kw.get("z0") {
                let z0 = z0v.as_num(&ctx)?;
                let bb = mesh.aabb();
                if bb.is_valid() {
                    let delta = Vec3::new(0.0, 0.0, z0 - bb.min.z);
                    let (si, mf) =
                        mesh.translate_certified(delta, prim_certs.map(|(s, m, _)| (s, m)));
                    prim_certs = Some((
                        si,
                        mf,
                        delta == Vec3::ZERO && prim_certs.is_some_and(|(_, _, st)| st),
                    ));
                }
            }
        }
        self.last_fresh_certs = prim_certs;
        Ok(Val::Mesh(Arc::new(mesh)))
    }

    #[inline(never)]
    fn eval_spatial_query_call(
        &mut self,
        name: &str,
        pos: &[Val],
        kw: &KwArgs,
        arg_names: &ArgNames,
        ctx: &str,
    ) -> Result<Val, String> {
        let get_num = |idx: usize, key: &str, def: Option<f64>| -> Result<f64, String> {
            if let Some(v) = kw.get(key) {
                v.as_num(ctx)
            } else if let Some(v) = pos.get(idx) {
                v.as_num(ctx)
            } else if let Some(d) = def {
                Ok(d)
            } else {
                Err(format!("{ctx}: missing argument '{key}'"))
            }
        };
        let get_num_any = |idx: usize, keys: &[&str], def: Option<f64>| -> Result<f64, String> {
            for k in keys {
                if let Some(v) = kw.get(k) {
                    return v.as_num(ctx);
                }
            }
            if let Some(v) = pos.get(idx) {
                v.as_num(ctx)
            } else if let Some(d) = def {
                Ok(d)
            } else {
                Err(format!("{ctx}: missing argument '{}'", keys[0]))
            }
        };
        match name {
            "swing_clear" => {
                let (moving, m_name) = if let Some(v) = pos.first() {
                    (
                        v.as_mesh(ctx)?,
                        arg_names
                            .pos
                            .first()
                            .and_then(|o| o.as_deref())
                            .unwrap_or("moving"),
                    )
                } else if let Some(v) = kw.get_any(&["moving", "part", "a"]) {
                    (v.as_mesh(ctx)?, "moving")
                } else {
                    return Err(format!("{ctx}: missing moving part"));
                };
                let (obs, o_name) = if let Some(v) = pos.get(1) {
                    (
                        v.as_mesh(ctx)?,
                        arg_names
                            .pos
                            .get(1)
                            .and_then(|o| o.as_deref())
                            .unwrap_or("obstacle"),
                    )
                } else if let Some(v) = kw.get_any(&["obstacle", "other", "b"]) {
                    (v.as_mesh(ctx)?, "obstacle")
                } else {
                    return Err(format!("{ctx}: missing obstacle part"));
                };
                let origin = kw
                    .get_any(&["origin", "pivot", "at"])
                    .or(pos.get(2))
                    .map(|v| v.as_vec3(ctx))
                    .transpose()?
                    .unwrap_or(Vec3::ZERO);
                let axis = if let Some(av) = kw.get("axis").or(pos.get(3)) {
                    parse_dir_vec(av, ctx)?
                } else {
                    Vec3::Z
                };
                let deg = get_num_any(4, &["deg", "angle", "max_deg"], Some(90.0))?;
                let steps = whole_count(get_num(5, "steps", Some(24.0))?, ctx)?;
                let tol = get_num(6, "tol", Some(0.0))?;
                let rep = schnapps_core::spatial::swing_clearance(
                    &moving, &obs, origin, axis, deg, steps, tol,
                )
                .map_err(|e| format!("{ctx}: {e}"))?;
                self.scene
                    .push_note(rep.summary("swing_clear", m_name, o_name, "deg"));
                Ok(Val::Num(rep.min_clearance))
            }
            "slide_clear" => {
                let (moving, m_name) = if let Some(v) = pos.first() {
                    (
                        v.as_mesh(ctx)?,
                        arg_names
                            .pos
                            .first()
                            .and_then(|o| o.as_deref())
                            .unwrap_or("moving"),
                    )
                } else if let Some(v) = kw.get_any(&["moving", "part", "a"]) {
                    (v.as_mesh(ctx)?, "moving")
                } else {
                    return Err(format!("{ctx}: missing moving part"));
                };
                let (obs, o_name) = if let Some(v) = pos.get(1) {
                    (
                        v.as_mesh(ctx)?,
                        arg_names
                            .pos
                            .get(1)
                            .and_then(|o| o.as_deref())
                            .unwrap_or("obstacle"),
                    )
                } else if let Some(v) = kw.get_any(&["obstacle", "other", "b"]) {
                    (v.as_mesh(ctx)?, "obstacle")
                } else {
                    return Err(format!("{ctx}: missing obstacle part"));
                };
                let dir = if let Some(dv) = kw.get_any(&["dir", "axis"]).or(pos.get(2)) {
                    parse_dir_vec(dv, ctx)?
                } else {
                    Vec3::X
                };
                let dist = get_num_any(3, &["dist", "distance"], None)?;
                let steps = whole_count(get_num(4, "steps", Some(24.0))?, ctx)?;
                let tol = get_num(5, "tol", Some(0.0))?;
                let rep =
                    schnapps_core::spatial::slide_clearance(&moving, &obs, dir, dist, steps, tol)
                        .map_err(|e| format!("{ctx}: {e}"))?;
                self.scene
                    .push_note(rep.summary("slide_clear", m_name, o_name, ""));
                Ok(Val::Num(rep.min_clearance))
            }
            "grounded" => {
                let m = pos
                    .first()
                    .or(kw.get_any(&["part", "p"]))
                    .ok_or_else(|| format!("{ctx}: missing part"))?
                    .as_mesh(ctx)?;
                let z = get_num(1, "z", Some(0.0))?;
                let tol = get_num(2, "tol", Some(1e-4))?;
                let bb = m.aabb();
                Ok(Val::Bool(bb.is_valid() && (bb.min.z - z).abs() <= tol))
            }
            "connected" => {
                let tol = kw
                    .get("tol")
                    .or(pos.get(1))
                    .map(|v| v.as_num(ctx))
                    .transpose()?;
                if let Some(v) = pos.first().or(kw.get_any(&["part", "p"])) {
                    let m = v.as_mesh(ctx)?;
                    return Ok(Val::Bool(
                        schnapps_core::MeshInvariants::compute(&m).components == 1,
                    ));
                }
                let names = self.scene.part_names();
                let meshes: Vec<(String, Arc<PolyMesh>)> = names
                    .into_iter()
                    .filter_map(|n| self.scene.get_part(&n).ok().map(|m| (n, Arc::clone(m))))
                    .collect();
                let refs: Vec<(&str, &PolyMesh)> = meshes
                    .iter()
                    .map(|(n, m)| (n.as_str(), m.as_ref()))
                    .collect();
                let (ok, _) = schnapps_core::spatial::is_assembly_connected(&refs, tol);
                Ok(Val::Bool(ok))
            }
            "section_loops" | "section_area" => {
                let m = pos
                    .first()
                    .or(kw.get_any(&["part", "p"]))
                    .ok_or_else(|| format!("{ctx}: missing part"))?
                    .as_mesh(ctx)?;
                let extract = |rep: &schnapps_core::spatial::SectionReport| {
                    if name == "section_loops" {
                        rep.loops as f64
                    } else {
                        rep.area
                    }
                };
                match kw.get("z").or(pos.get(1)) {
                    Some(Val::List(items)) => {
                        if items.len() > MAX_COMP_ITERS {
                            return Err(format!(
                                "{ctx}: height list length ({}) exceeds limit ({MAX_COMP_ITERS})",
                                items.len()
                            ));
                        }
                        let mut vals = Vec::with_capacity(items.len());
                        for item in items {
                            let z = item.as_num(ctx)?;
                            let rep = schnapps_core::spatial::section_z(&m, z);
                            vals.push(Val::Num(extract(&rep)));
                        }
                        Ok(Val::List(vals))
                    }
                    _ => {
                        let z = get_num(1, "z", Some(0.0))?;
                        let rep = schnapps_core::spatial::section_z(&m, z);
                        Ok(Val::Num(extract(&rep)))
                    }
                }
            }
            _ => {
                let m = pos
                    .first()
                    .or(kw.get_any(&["part", "p"]))
                    .ok_or_else(|| format!("{ctx}: missing part"))?
                    .as_mesh(ctx)?;
                let v = match name {
                    "volume" => schnapps_core::MeshInvariants::compute(&m)
                        .signed_volume
                        .abs(),
                    "size_x" => m.aabb().size().x,
                    "size_y" => m.aabb().size().y,
                    _ => m.aabb().size().z,
                };
                finite_result(v, ctx)
            }
        }
    }

    #[inline(never)]
    fn eval_sketch2d_prim_call(
        &mut self,
        name: &str,
        pos: &[Val],
        kw: &KwArgs,
        ctx: &str,
    ) -> Result<Val, String> {
        let get_num = |idx: usize, key: &str, def: Option<f64>| -> Result<f64, String> {
            if let Some(v) = kw.get(key) {
                v.as_num(ctx)
            } else if let Some(v) = pos.get(idx) {
                v.as_num(ctx)
            } else if let Some(d) = def {
                Ok(d)
            } else {
                Err(format!("{ctx}: missing argument '{key}'"))
            }
        };
        let get_num_any = |idx: usize, keys: &[&str], def: Option<f64>| -> Result<f64, String> {
            for k in keys {
                if let Some(v) = kw.get(k) {
                    return v.as_num(ctx);
                }
            }
            if let Some(v) = pos.get(idx) {
                v.as_num(ctx)
            } else if let Some(d) = def {
                Ok(d)
            } else {
                Err(format!("{ctx}: missing argument '{}'", keys[0]))
            }
        };
        let at = kw
            .get_any(&["at", "center"])
            .map(|v| v.as_vec2(ctx))
            .transpose()?
            .unwrap_or((0.0, 0.0));
        let pts = match name {
            "rect2d" | "rrect" => {
                let w = get_num_any(0, &["w", "width"], None)?;
                let h = get_num_any(1, &["h", "height"], Some(w))?;
                let r = get_num_any(2, &["r", "radius"], Some(0.0))?;
                let segs_req = whole_count(get_num_any(3, &["segs", "segments"], Some(8.0))?, ctx)?;
                let segs = if r > 1e-9 && self.scene.chord_tol().is_some() {
                    let full = resolve_circular_segs(self.scene, "rect2d", r, segs_req * 4, 8, 256);
                    full.div_ceil(4).clamp(2, 256)
                } else {
                    segs_req
                };
                schnapps_core::sketch2d::rect_2d(w, h, at, r, segs)
            }
            "circle2d" => {
                let r = get_num_any(0, &["r", "radius"], None)?;
                let segs_req =
                    whole_count(get_num_any(1, &["segs", "segments"], Some(32.0))?, ctx)?;
                let segs = resolve_circular_segs(self.scene, "circle2d", r, segs_req, 3, 256);
                schnapps_core::sketch2d::circle_2d(r, at, segs)
            }
            "ellipse2d" | "ellipse" => {
                let rx = get_num(0, "rx", None)?;
                let ry = get_num(1, "ry", None)?;
                let segs = whole_count(get_num_any(2, &["segs", "segments"], Some(32.0))?, ctx)?;
                schnapps_core::sketch2d::ellipse_2d(rx, ry, at, segs)
            }
            "superellipse" => {
                let a = get_num_any(0, &["a", "rx"], None)?;
                let b = get_num_any(1, &["b", "ry"], Some(a))?;
                let n = get_num_any(2, &["n", "exp"], Some(2.5))?;
                let segs = whole_count(get_num_any(3, &["segs", "segments"], Some(48.0))?, ctx)?;
                schnapps_core::curves::make_superellipse_2d(a, b, n, segs)
                    .map(|pts| pts.into_iter().map(|(x, y)| (x + at.0, y + at.1)).collect())
            }
            "lens" => {
                let a = get_num_any(0, &["a", "length", "l"], None)?;
                let b = get_num_any(1, &["b", "width", "w"], None)?;
                let segs = whole_count(get_num_any(2, &["segs", "segments"], Some(32.0))?, ctx)?;
                schnapps_core::curves::make_lens_2d(a, b, segs)
                    .map(|pts| pts.into_iter().map(|(x, y)| (x + at.0, y + at.1)).collect())
            }
            "slot2d" => {
                let length = get_num_any(0, &["length", "len", "l"], None)?;
                let width = get_num_any(1, &["width", "w"], None)?;
                let segs = whole_count(get_num_any(2, &["segs", "segments"], Some(16.0))?, ctx)?;
                schnapps_core::sketch2d::slot_2d(length, width, at, segs)
            }
            _ => {
                let n = whole_count(get_num_any(0, &["n", "sides"], None)?, ctx)?;
                let r = get_num_any(1, &["r", "radius"], None)?;
                let rot = get_num_any(2, &["rot", "rotate"], Some(0.0))?;
                schnapps_core::sketch2d::regpoly_2d(n, r, at, rot)
            }
        }
        .map_err(|e| format!("{ctx}: {e}"))?;
        Ok(loop_2d_to_val(pts))
    }

    #[inline(never)]
    fn eval_sketch2d_op_call(
        &mut self,
        name: &str,
        pos: Vec<Val>,
        mut kw: KwArgs,
        line: usize,
        ctx: &str,
    ) -> Result<Val, String> {
        let first_opt = pos
            .first()
            .or(kw.get_any(&["points", "pts", "profile", "a"]))
            .cloned();
        let first = first_opt.ok_or_else(|| format!("{ctx}: missing 2D profile"))?;
        let rest = if !pos.is_empty() {
            pos[1..].to_vec()
        } else {
            Vec::new()
        };
        kw.remove("points");
        kw.remove("pts");
        kw.remove("profile");
        kw.remove("a");
        self.apply_sketch_pipe_op(first, name, rest, kw, line)
    }

    #[inline(never)]
    fn apply_sketch_pipe_op(
        &mut self,
        input: Val,
        op_name: &str,
        pos: Vec<Val>,
        kw: KwArgs,
        line: usize,
    ) -> Result<Val, String> {
        let ctx = format!("line {line}: | {op_name}()");
        if let Some(allowed) = allowed_pipe_kwargs(op_name) {
            check_allowed_kwargs(&kw, allowed, &ctx)?;
        }
        check_positional_count(
            pos.len(),
            max_pipe_positional(op_name),
            allowed_pipe_kwargs(op_name),
            &ctx,
        )?;
        let region_a = input.as_region_2d(&ctx)?;
        match op_name {
            "fillet2d" => {
                let r = kw
                    .get_any(&["r", "radius"])
                    .or(pos.first())
                    .ok_or_else(|| format!("{ctx}: missing fillet radius r"))?
                    .as_num(&ctx)?;
                let segs = whole_count(
                    kw.get_any(&["segs", "segments"])
                        .or(pos.get(1))
                        .map(|v| v.as_num(&ctx))
                        .transpose()?
                        .unwrap_or(6.0),
                    &ctx,
                )?;
                let mut out = Vec::with_capacity(region_a.len());
                for lp in &region_a {
                    out.push(
                        schnapps_core::sketch2d::fillet_2d(lp, r, segs)
                            .map_err(|e| format!("{ctx}: {e}"))?,
                    );
                }
                Ok(region_2d_to_val(out))
            }
            "chamfer2d" => {
                let d = kw
                    .get_any(&["d", "dist", "distance"])
                    .or(pos.first())
                    .ok_or_else(|| format!("{ctx}: missing chamfer distance d"))?
                    .as_num(&ctx)?;
                let mut out = Vec::with_capacity(region_a.len());
                for lp in &region_a {
                    out.push(
                        schnapps_core::sketch2d::chamfer_2d(lp, d)
                            .map_err(|e| format!("{ctx}: {e}"))?,
                    );
                }
                Ok(region_2d_to_val(out))
            }
            "offset2d" => {
                let d = kw
                    .get_any(&["d", "delta", "dist"])
                    .or(pos.first())
                    .ok_or_else(|| format!("{ctx}: missing offset distance d"))?
                    .as_num(&ctx)?;
                let join_str = kw
                    .get("join")
                    .or(pos.get(1))
                    .map(|v| v.as_str(&ctx))
                    .transpose()?
                    .unwrap_or("miter");
                let join = schnapps_core::sketch2d::JoinStyle2d::parse(join_str)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                let segs = whole_count(
                    kw.get_any(&["segs", "segments"])
                        .or(pos.get(2))
                        .map(|v| v.as_num(&ctx))
                        .transpose()?
                        .unwrap_or(6.0),
                    &ctx,
                )?;
                let mut out = Vec::new();
                for lp in &region_a {
                    let loops = schnapps_core::sketch2d::offset_2d(lp, d, join, segs)
                        .map_err(|e| format!("{ctx}: {e}"))?;
                    out.extend(loops);
                }
                Ok(region_2d_to_val(out))
            }
            "perforate2d" => {
                let hole = kw
                    .get_any(&["hole", "r", "radius"])
                    .or(pos.first())
                    .ok_or_else(|| format!("{ctx}: missing hole radius r (or a 2D shape about the origin)"))?;
                let hole = match hole {
                    Val::Num(r) => {
                        let segs = kw.get_any(&["segs", "segments"]).map(|v| v.as_num(&ctx)).transpose()?;
                        let segs = whole_count(segs.unwrap_or(6.0), &ctx)?;
                        warn_if_clamped(self.scene, "perforate2d", "segs", segs, 3, 64);
                        schnapps_core::sketch2d::circle_2d(*r, (0.0, 0.0), segs.clamp(3, 64))
                            .map_err(|e| format!("{ctx}: {e}"))?
                    }
                    shape => shape.as_vec2_list(&ctx)?,
                };
                let flag = |key: &str, default: bool| {
                    Ok::<_, String>(kw.get(key).map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(default))
                };
                let stagger = flag("stagger", true)?;
                let pitch = match kw.get("pitch").or(pos.get(1)) {
                    Some(Val::Num(p)) => (*p, if stagger { *p * 0.75_f64.sqrt() } else { *p }),
                    Some(Val::List(v)) if v.len() == 2 => (v[0].as_num(&ctx)?, v[1].as_num(&ctx)?),
                    _ => return Err(format!("{ctx}: missing pitch, the distance between hole centres (a number, or (px, py))")),
                };
                let margin = match kw.get("margin") {
                    Some(v) => v.as_num(&ctx)?,
                    // As wide as the bridge between two holes of a row.
                    None => {
                        let xs = hole.iter().map(|p| p.0);
                        pitch.0 - (xs.clone().fold(f64::MIN, f64::max) - xs.fold(f64::MAX, f64::min))
                    }
                };
                let holes = schnapps_core::sketch2d::perforate_2d(&region_a, &hole, pitch, margin.max(0.0), stagger)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                self.scene.push_note(format!("{ctx}: {} holes", holes.len()));
                let mut out = if flag("only", false)? { Vec::new() } else { region_a };
                out.extend(holes);
                Ok(region_2d_to_val(out))
            }
            "union2d" | "cut2d" | "intersect2d" => {
                let other_val = pos
                    .first()
                    .or(kw.get_any(&["other", "b"]))
                    .ok_or_else(|| format!("{ctx}: missing second 2D profile"))?;
                let region_b = other_val.as_region_2d(&ctx)?;
                let op = match op_name {
                    "union2d" => schnapps_core::sketch2d::BoolOp2d::Union,
                    "cut2d" => schnapps_core::sketch2d::BoolOp2d::Difference,
                    _ => schnapps_core::sketch2d::BoolOp2d::Intersection,
                };
                let loops = schnapps_core::sketch2d::boolean_2d(&region_a, &region_b, op)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                Ok(region_2d_to_val(loops))
            }
            "extrude2d" => {
                let z0 = kw
                    .get("z0")
                    .or(pos.first())
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0);
                let z1 = kw
                    .get("z1")
                    .or(pos.get(1))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(1.0);
                let mut loops = region_a;
                let mut explicit_holes: Vec<Vec<(f64, f64)>> = Vec::new();
                if let Some(holes_v) = kw.get("holes") {
                    if let Val::List(items) = holes_v {
                        for h in items {
                            explicit_holes.push(h.as_vec2_list(&ctx)?);
                        }
                    } else {
                        return Err(format!("{ctx}: holes must be list of 2D polygons"));
                    }
                }
                let op_id = self.scene.next_op();
                let mut mesh = if loops.len() == 1 && explicit_holes.is_empty() {
                    schnapps_core::primitives::make_extrude_2d(&loops[0], z0, z1, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?
                } else if loops.len() == 1 {
                    schnapps_core::curves::make_extrude_2d_with_holes(
                        &loops[0],
                        &explicit_holes,
                        z0,
                        z1,
                        op_id,
                    )
                    .map_err(|e| format!("{ctx}: {e}"))?
                } else {
                    loops.extend(explicit_holes);
                    schnapps_core::sketch2d::extrude_region_2d(&loops, z0, z1, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?
                };
                if let Some(rot) = kw.get_any(&["rot", "rotate"]) {
                    let rv = rot.as_vec3(&ctx)?;
                    mesh.rotate_deg(rv.x, rv.y, rv.z);
                }
                if let Some(at) = kw.get_any(&["at", "center"]) {
                    let p = at.as_vec3(&ctx)?;
                    mesh.translate(p);
                }
                Ok(Val::Mesh(Arc::new(mesh)))
            }
            _ => Err(format!("{ctx}: unknown 2D op '{op_name}'")),
        }
    }

    /// A mesh, or a list of meshes taken as their boolean union, so
    /// `[cyl(...) for i in range(n)] | flat()` and `add([a, b])` work.
    /// Before a union: when one operand is painted (`vcolor`), the unpainted ones stay white
    /// instead of taking the paint next to them. After a vertex bake the seam shade is continued.
    fn whiten_unpainted(&self, first: &mut PolyMesh, rest: &mut [PolyMesh]) {
        use schnapps_core::spatial::{has_corner_colors, whiten_uncolored};
        if self.scene.vertex_baked()
            || !(has_corner_colors(first) || rest.iter().any(has_corner_colors))
        {
            return;
        }
        whiten_uncolored(first);
        rest.iter_mut().for_each(whiten_uncolored);
    }

    /// `faces=` that picks nothing leaves the part as it was: say so, or it looks applied.
    fn warn_if_no_faces(&mut self, mesh: &PolyMesh, faces: Option<&str>, ctx: &str) {
        let Some(sel) = faces else { return };
        // A macro that swaps a set of materials meets parts that hold only some of them.
        if self.macro_depth > 0 && sel.starts_with("mat:") {
            return;
        }
        if !FaceSelector::parse_simple(sel).is_ok_and(|s| s.select(mesh).is_empty()) {
            return;
        }
        let mats: Vec<String> = mesh.materials.iter().map(|m| format!("\"mat:{}\"", m.name)).collect();
        let hint = if sel.starts_with("mat:") && !mats.is_empty() {
            format!("; this part has {}", mats.join(", "))
        } else {
            String::new()
        };
        self.scene.push_warning(format!(
            "{ctx}: faces=\"{sel}\" matches no face, nothing was changed{hint}"
        ));
    }

    fn mesh_or_union(&mut self, v: Val, ctx: &str, line: usize) -> Result<Arc<PolyMesh>, String> {
        match v {
            Val::List(items) => {
                let mut meshes = mesh_list(items, ctx)?;
                let mut first = meshes.remove(0);
                if meshes.is_empty() {
                    return Ok(Arc::new(first));
                }
                self.whiten_unpainted(&mut first, &mut meshes);
                let op_id = self.scene.next_op();
                let mut out = schnapps_core::boolean::boolean_batch(
                    &first,
                    &meshes,
                    BoolOp::Union,
                    None,
                    op_id,
                )
                .map_err(|e| format!("{ctx}: {e}"))?;
                schnapps_core::spatial::fill_missing_corner_colors(&mut out);
                if crate::budget_recording() {
                    crate::budget_push_bool(crate::BoolBudgetEntry {
                        line,
                        op: "union(list)".into(),
                        target: self
                            .current_target
                            .clone()
                            .unwrap_or_else(|| "result".into()),
                        input: mesh_tris(&first),
                        tools: meshes.iter().map(mesh_tris).sum(),
                        result: mesh_tris(&out),
                    });
                }
                Ok(Arc::new(out))
            }
            Val::Mesh(m) => Ok(m),
            other => other.as_mesh(ctx).map(Arc::new),
        }
    }

    fn apply_pipe_op(
        &mut self,
        mesh: Arc<PolyMesh>,
        op_name: &str,
        pos: Vec<Val>,
        kw: KwArgs,
        line: usize,
    ) -> Result<PolyMesh, String> {
        let (mut out, certs, _) = self.apply_pipe_op_certified(
            mesh,
            None,
            (None, None),
            op_name,
            pos,
            kw,
            line,
            None,
            None,
        )?;
        if let Some((si, mf)) = certs {
            out.add_certificates(si, mf);
        }
        Ok(out)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "carries input mesh, certificates, cached verdicts, op name, args, line and diagnostic operand span"
    )]
    fn apply_pipe_op_certified(
        &mut self,
        mesh: Arc<PolyMesh>,
        known_certs: Option<(bool, bool)>,
        known_checks: CachedChecks,
        op_name: &str,
        pos: Vec<Val>,
        kw: KwArgs,
        line: usize,
        lhs_ident: Option<&str>,
        arg_tok_span: Option<(usize, usize)>,
    ) -> Result<CertifiedMesh, String> {
        // Non-boolean transform & metadata ops are not op-cached and can never emit boolean
        // tool nudges; bypass op-cache & TLS nudge-collector setup/teardown cleanly.
        if matches!(op_name, "move" | "translate" | "align_z0") {
            return self
                .apply_translate_op_certified(
                    Arc::unwrap_or_clone(mesh),
                    known_certs,
                    known_checks,
                    op_name,
                    pos,
                    kw,
                    line,
                )
                .map_err(|err| attach_topic_usage_hint(op_name, err));
        }
        if matches!(op_name, "mat" | "material") {
            return self
                .apply_pipe_op_inner(Arc::unwrap_or_clone(mesh), op_name, pos, kw, line)
                .map(|m| (m, known_certs, known_checks))
                .map_err(|err| attach_topic_usage_hint(op_name, err));
        }
        if matches!(
            op_name,
            "color" | "smooth" | "flat" | "pivot" | "decal_anchor" | "anchor" | "group"
        ) {
            return self
                .apply_pipe_op_inner(Arc::unwrap_or_clone(mesh), op_name, pos, kw, line)
                .map(|m| (m, known_certs, known_checks))
                .map_err(|err| attach_topic_usage_hint(op_name, err));
        }
        let key = self.op_key(&mesh, known_certs, known_checks, op_name, &pos, &kw);
        if let Some(hit) = key.as_ref().and_then(|k| self.scene.cached_op(k)) {
            return Ok(hit);
        }
        let mark = self.scene.op_mark();
        // Carry cached overlap/self-intersection verdicts (and manifold cert) across similarity
        // transforms (`rot`, positive uniform `scale`) unless coordinates could lose enough
        // f64 mantissa bits to collapse a tiny gap (#830).
        let can_preserve =
            (known_checks.0.is_some() || known_checks.1.is_some() || known_certs.is_some())
                && matches!(op_name, "rot" | "rotate" | "scale");
        let preserved = if can_preserve {
            let preserve_checks = match op_name {
                "scale" => {
                    let sx = pos.first().and_then(|v| v.as_num("").ok());
                    let sy = pos.get(1).and_then(|v| v.as_num("").ok()).or(sx);
                    let sz = pos.get(2).and_then(|v| v.as_num("").ok()).or(sy);
                    matches!(
                        (sx, sy, sz),
                        (Some(x), Some(y), Some(z))
                            if x.is_finite() && x > 0.0 && x == y && y == z
                    )
                }
                "rot" | "rotate" => {
                    let bb = mesh.aabb();
                    let sz = bb.size();
                    let ext = sz.x.max(sz.y).max(sz.z);
                    let max_abs = bb
                        .min
                        .x
                        .abs()
                        .max(bb.max.x.abs())
                        .max(bb.min.y.abs())
                        .max(bb.max.y.abs())
                        .max(bb.min.z.abs())
                        .max(bb.max.z.abs());
                    ext > 0.0 && ext.is_finite() && max_abs <= 1024.0 * ext
                }
                _ => false,
            };
            if preserve_checks {
                let mf = known_certs.is_some_and(|(_, m)| m);
                let si = known_certs.is_some_and(|(s, _)| s)
                    || known_checks.1 == Some(schnapps_core::boolean::OverlapCheck::Clear);
                let checks = (
                    known_checks.0,
                    known_checks
                        .1
                        .or_else(|| si.then_some(schnapps_core::boolean::OverlapCheck::Clear)),
                );
                let certs = (si || mf).then_some((si, mf));
                (certs, checks)
            } else {
                (None, (None, None))
            }
        } else {
            (None, (None, None))
        };

        let (res, events) = schnapps_core::boolean::with_tool_nudge_report(|| {
            if is_boolean_op(op_name) {
                self.apply_boolean_op_certified(mesh, known_certs, op_name, pos, kw, line)
                    .map(|(m, certs)| (m, Some(certs), (None, None)))
            } else {
                let painted = (rebuilds_faces(op_name)
                    && schnapps_core::spatial::has_corner_colors(&mesh))
                .then(|| Arc::clone(&mesh));
                self.apply_pipe_op_inner(Arc::unwrap_or_clone(mesh), op_name, pos, kw, line)
                    .map(|mut m| {
                        if let Some(src) = &painted {
                            schnapps_core::spatial::carry_corner_colors(src, &mut m);
                        }
                        (m, preserved.0, preserved.1)
                    })
            }
        })
        .map_err(|err| attach_topic_usage_hint(op_name, err))?;
        if !events.is_empty() {
            let context = format!("line {line}: | {op_name}()");
            let target = self.current_target.as_deref().unwrap_or("result");
            let lhs = lhs_ident.unwrap_or(target);
            let rhs = arg_tok_span
                .and_then(|(s, e)| format_first_operand_label(&self.toks, s, e))
                .unwrap_or_else(|| "tool".to_string());
            let pair = format!("{lhs} {op_name} {rhs}");
            if let Err(err) = self.scene.accept_boolean_nudges_with_operands(
                &context,
                target,
                Some(&pair),
                &events,
            ) {
                return Err(self.map_scene_err(&context, err));
            }
        } else if let Some(key) = key {
            self.scene.store_op(key, &mark, &res);
        }
        Ok(res)
    }

    /// Cache key of a pipe operation, when it is costly and its result depends only on its
    /// inputs. `None` without a cache.
    fn op_key(
        &self,
        mesh: &PolyMesh,
        certs: Option<(bool, bool)>,
        checks: CachedChecks,
        op_name: &str,
        pos: &[Val],
        kw: &KwArgs,
    ) -> Option<OpKey> {
        let cacheable = is_boolean_op(op_name)
            || is_smooth_boolean_op(op_name)
            || matches!(
                op_name,
                "bevel"
                    | "shell"
                    | "extrude"
                    | "inset"
                    | "subsurf"
                    | "subdiv"
                    | "decimate"
                    | "lod"
                    | "solidify"
                    | "deform"
                    | "unwrap"
                    | "uv"
                    | "repair"
                    | "remesh"
                    | "bisect"
                    | "imprint"
            );
        if !cacheable
            || !self.scene.has_op_cache()
            || kw.contains_key("fn")
            || pos
                .iter()
                .chain(kw.values())
                .any(|v| matches!(v, Val::Lambda(_)))
        {
            return None;
        }
        let mut key = OpKeyBuilder::default();
        key.text(op_name);
        // Repair reports by part name, and the face budget turns large results into errors.
        key.debug(&(
            certs,
            checks,
            self.scene.max_faces_per_part,
            self.scene.vertex_baked(),
        ));
        if op_name == "repair" {
            key.debug(&self.current_target);
        }
        key.mesh(mesh);
        pos.iter().for_each(|v| v.hash_content(&mut key));
        let mut pairs: Vec<(&str, &Val)> = kw.0.iter().map(|(k, v)| (k.as_str(), v)).collect();
        pairs.sort_unstable_by_key(|&(k, _)| k);
        for (name, val) in pairs {
            key.text(name);
            val.hash_content(&mut key);
        }
        self.scene.op_key(key)
    }

    /// Runs the boolean and, under `with_budget`, records its triangles in and out.
    fn apply_boolean_op_certified(
        &mut self,
        mesh: Arc<PolyMesh>,
        known_certs: Option<(bool, bool)>,
        op_name: &str,
        pos: Vec<Val>,
        kw: KwArgs,
        line: usize,
    ) -> Result<(PolyMesh, (bool, bool)), String> {
        if !crate::budget_recording() {
            let mut res =
                self.apply_boolean_op_certified_raw(mesh, known_certs, op_name, pos, kw, line)?;
            schnapps_core::spatial::fill_missing_corner_colors(&mut res.0);
            return Ok(res);
        }
        let input = mesh_tris(&mesh);
        let operand_tris = pos
            .first()
            .or_else(|| kw.get("other"))
            .and_then(Val::tri_count)
            .unwrap_or(0);
        let placements = kw
            .get("at")
            .and_then(|v| v.as_vec3_list("").ok())
            .map_or(1, |p| p.len().max(1));
        let mut res =
            self.apply_boolean_op_certified_raw(mesh, known_certs, op_name, pos, kw, line)?;
        schnapps_core::spatial::fill_missing_corner_colors(&mut res.0);
        crate::budget_push_bool(crate::BoolBudgetEntry {
            line,
            op: op_name.to_string(),
            target: self
                .current_target
                .clone()
                .unwrap_or_else(|| "result".into()),
            input,
            tools: operand_tris * placements,
            result: mesh_tris(&res.0),
        });
        Ok(res)
    }

    fn apply_boolean_op_certified_raw(
        &mut self,
        mesh: Arc<PolyMesh>,
        known_certs: Option<(bool, bool)>,
        op_name: &str,
        pos: Vec<Val>,
        kw: KwArgs,
        line: usize,
    ) -> Result<(PolyMesh, (bool, bool)), String> {
        let ctx = format!("line {line}: | {op_name}()");
        if let Some(allowed) = allowed_pipe_kwargs(op_name) {
            check_allowed_kwargs(&kw, allowed, &ctx)?;
        }
        check_positional_count(
            pos.len(),
            max_pipe_positional(op_name),
            allowed_pipe_kwargs(op_name),
            &ctx,
        )?;
        let op_id = self.scene.next_op();
        let kind = match op_name {
            "add" | "union" => BoolOp::Union,
            "intersect" => BoolOp::Intersect,
            _ => BoolOp::Difference,
        };
        let operand = pos
            .first()
            .or(kw.get("other"))
            .ok_or(format!("{ctx}: missing operand"))?;
        // A list operand stands for its union: add/cut take every mesh as a tool;
        // intersect keeps what lies inside any of them.
        let mut others: Vec<PolyMesh> = match operand {
            Val::List(items) => mesh_list(items.clone(), &ctx)?,
            v => vec![v.as_mesh(&ctx)?],
        };
        if kind == BoolOp::Intersect && others.len() > 1 {
            let first = others.remove(0);
            let (u, _) = schnapps_core::boolean::boolean_batch_owned_certified(
                first,
                None,
                &others,
                BoolOp::Union,
                None,
                op_id,
            )
            .map_err(|e| format!("{ctx}: {e}"))?;
            others = vec![u];
        }
        let rot = match kw.get("rot").or_else(|| kw.get("rotate")) {
            Some(v) => Some(v.as_vec3(&ctx)?),
            None => None,
        };
        if let Some(r) = rot {
            if r.len_sq() > 1e-12 {
                for o in &mut others {
                    o.rotate_deg(r.x, r.y, r.z);
                }
            }
        }
        let mut mesh = mesh;
        if kind == BoolOp::Union
            && !self.scene.vertex_baked()
            && (schnapps_core::spatial::has_corner_colors(&mesh)
                || others.iter().any(schnapps_core::spatial::has_corner_colors))
        {
            self.whiten_unpainted(Arc::make_mut(&mut mesh), &mut others);
        }
        // join() keeps overlapping shells; a boolean needs them as one solid.
        let (mesh, known_certs) = match schnapps_core::ops::fuse_glued(&mesh) {
            Some(fused) => (Arc::new(fused), None),
            None => (mesh, known_certs),
        };
        for o in &mut others {
            if let Some(fused) = schnapps_core::ops::fuse_glued(o) {
                *o = fused;
            }
        }
        let placements = if let Some(at) = kw.get("at") {
            let pts = at.as_vec3_list(&ctx)?;
            // Lists of tools are nonempty. Each placement uses every tool in the batch.
            let max_points = MAX_BATCH_POINTS / others.len();
            if pts.len() > max_points {
                let count = if others.len() == 1 {
                    format!("at=[...] count {}", pts.len())
                } else {
                    format!("{} tools x {} placements", others.len(), pts.len())
                };
                return Err(format!(
                    "{ctx}: {count} exceeds limit ({MAX_BATCH_POINTS}). \
                     Split into batches of {max_points} or fewer placements, one call each"
                ));
            }
            pts
        } else {
            vec![Vec3::ZERO]
        };
        let before = (kind == BoolOp::Difference).then(|| {
            self.warn_if_cuts_miss(&mesh, &others, &placements, line, &ctx);
            mesh.signed_volume()
        });
        let warned = self.missed_cut_lines.contains(&line);
        let res = self.run_boolean(mesh, known_certs, others, placements, kind, op_id, &ctx)?;
        if !warned && before.is_some_and(|v| (v - res.0.signed_volume()).abs() <= 1e-9 * v.abs()) {
            self.missed_cut_lines.push(line);
            self.scene.push_warning(format!(
                "{ctx}: the tool only passes beside the part, nothing was cut; check its at= and size"
            ));
        }
        Ok(res)
    }

    /// A cutter whose box lies clear of the part is a misplaced one: say which way it misses.
    fn warn_if_cuts_miss(
        &mut self,
        mesh: &PolyMesh,
        tools: &[PolyMesh],
        at: &[Vec3],
        line: usize,
        ctx: &str,
    ) {
        
        if self.missed_cut_lines.contains(&line) {
            return;
        }
        let part = mesh.aabb();
        let boxes: Vec<_> = tools.iter().map(PolyMesh::aabb).collect();
        let mut missed = Vec::new();
        for &p in at {
            for b in &boxes {
                let (lo, hi) = (b.min + p, b.max + p);
                let gaps = [
                    ("x", part.min.x, part.max.x, lo.x, hi.x),
                    ("y", part.min.y, part.max.y, lo.y, hi.y),
                    ("z", part.min.z, part.max.z, lo.z, hi.z),
                ];
                if let Some(g) = gaps.into_iter().find(|g| g.3 >= g.2 || g.4 <= g.1) {
                    missed.push(g);
                }
            }
        }
        let Some((axis, p0, p1, t0, t1)) = missed.first().copied() else {
            return;
        };
        self.missed_cut_lines.push(line);
        let total = at.len() * tools.len();
        let how_many = if total > 1 {
            format!("{} of {total} tools do", missed.len())
        } else {
            "the tool does".into()
        };
        let first = if missed.len() > 1 { "the first one spans" } else { "it spans" };
        self.scene.push_warning(format!(
            "{ctx}: {how_many} not reach the part and cut nothing: {first} {axis} {t0:.4}..{t1:.4}, the part {axis} {p0:.4}..{p1:.4}"
        ));
    }

    #[allow(clippy::too_many_arguments)]
    fn run_boolean(
        &mut self,
        mesh: Arc<PolyMesh>,
        known_certs: Option<(bool, bool)>,
        mut others: Vec<PolyMesh>,
        placements: Vec<Vec3>,
        kind: BoolOp,
        op_id: u32,
        ctx: &str,
    ) -> Result<(PolyMesh, (bool, bool)), String> {
        if placements.len() * others.len() > 1 {
            let tools: Vec<PolyMesh> = placements
                .iter()
                .flat_map(|&p| {
                    others.iter().map(move |o| {
                        let mut inst = o.clone();
                        if p.len_sq() > 1e-12 {
                            inst.translate(p);
                        }
                        inst
                    })
                })
                .collect();
            match Arc::try_unwrap(mesh) {
                Ok(owned) => schnapps_core::boolean::boolean_batch_owned_certified(
                    owned,
                    known_certs,
                    &tools,
                    kind,
                    None,
                    op_id,
                )
                .map_err(|e| format!("{ctx}: {e}")),
                Err(shared) => schnapps_core::boolean::boolean_batch_certified(
                    &shared,
                    known_certs,
                    &tools,
                    kind,
                    None,
                    op_id,
                )
                .map_err(|e| format!("{ctx}: {e}")),
            }
        } else if let (Some(&p), Some(o)) = (placements.first(), others.pop()) {
            let mut inst = o;
            if p.len_sq() > 1e-12 {
                inst.translate(p);
            }
            match Arc::try_unwrap(mesh) {
                Ok(owned) => schnapps_core::boolean::boolean_op_owned_certified(
                    owned,
                    known_certs,
                    &inst,
                    kind,
                    None,
                    op_id,
                )
                .map_err(|e| format!("{ctx}: {e}")),
                Err(shared) => schnapps_core::boolean::boolean_op_certified(
                    &shared,
                    known_certs,
                    &inst,
                    kind,
                    None,
                    op_id,
                )
                .map_err(|e| format!("{ctx}: {e}")),
            }
        } else {
            let out = Arc::unwrap_or_clone(mesh);
            let certs = known_certs.unwrap_or((false, false));
            Ok((out, certs))
        }
    }

    #[inline(never)] // keeps apply_pipe_op_inner's frame small for deep macro recursion
    #[allow(clippy::too_many_arguments)]
    fn weighted_bevel(
        &mut self,
        mesh: &PolyMesh,
        items: &[Val],
        pos: &[Val],
        kw: &KwArgs,
        op_id: u32,
        line: usize,
        ctx: &str,
    ) -> Result<PolyMesh, String> {
        let ctx = ctx.to_string();
        if pos.len() > 1
            || ["w", "width", "r", "radius"]
                .iter()
                .any(|k| kw.contains_key(*k))
        {
            return Err(format!("{ctx}: weighted bevel([(edges, w), ...], segs=) takes its widths from the list; pass segs= by keyword"));
        }
        let mut groups = Vec::with_capacity(items.len());
        for it in items {
            let Val::List(pair) = it else { unreachable!() };
            let sel = EdgeSelector::parse_simple(&pair[0].as_selector(&ctx)?)
                .map_err(|e| format!("{ctx}: {e}"))?;
            groups.push((sel, pair[1].as_num(&ctx)?));
        }
        let segs = whole_count(
            kw.get("segs")
                .or_else(|| kw.get("segments"))
                .map(|v| v.as_num(&ctx))
                .transpose()?
                .unwrap_or(1.0),
            &ctx,
        )?;
        let (out, warn) = schnapps_core::ops::bevel_edges_weighted(mesh, &groups, segs, op_id)
            .map_err(|e| format!("{ctx}: {e}"))?;
        if let Some(msg) = warn {
            let loc = match self.current_target.as_deref() {
                Some(part) => format!("line {line} ('{part}'): {msg}"),
                None => format!("line {line}: {msg}"),
            };
            self.scene.push_warning(loc);
        }
        Ok(out)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "carries input mesh, certificates, cached verdicts, op name, args and line"
    )]
    fn apply_translate_op_certified(
        &mut self,
        mut mesh: PolyMesh,
        known_certs: Option<(bool, bool)>,
        known_checks: CachedChecks,
        op_name: &str,
        pos: Vec<Val>,
        kw: KwArgs,
        line: usize,
    ) -> Result<CertifiedMesh, String> {
        let preserve_for_delta = |mesh: &PolyMesh, d: Vec3| -> bool {
            let bb = mesh.aabb();
            let sz = bb.size();
            let ext = sz.x.max(sz.y).max(sz.z);
            let max_abs = bb
                .min
                .x
                .abs()
                .max(bb.max.x.abs())
                .max(bb.min.y.abs())
                .max(bb.max.y.abs())
                .max(bb.min.z.abs())
                .max(bb.max.z.abs());
            let d_max = d.x.abs().max(d.y.abs()).max(d.z.abs());
            ext > 0.0 && ext.is_finite() && d_max.is_finite() && (max_abs + d_max) <= 1024.0 * ext
        };
        let finish_translate =
            |mesh: &mut PolyMesh, delta: Vec3| -> (Option<(bool, bool)>, CachedChecks) {
                let safe = preserve_for_delta(mesh, delta);
                if safe {
                    let (si_c, mf_c) = mesh.translate_certified(delta, known_certs);
                    let si =
                        si_c || known_checks.1 == Some(schnapps_core::boolean::OverlapCheck::Clear);
                    let checks = (
                        known_checks.0,
                        known_checks
                            .1
                            .or_else(|| si.then_some(schnapps_core::boolean::OverlapCheck::Clear)),
                    );
                    let certs = (si || mf_c).then_some((si, mf_c));
                    (certs, checks)
                } else {
                    mesh.translate(delta);
                    (None, (None, None))
                }
            };
        // Fast path for the common `| move(x, y, z)` call with 3 numeric args and no kwargs:
        // avoids allocating `format!("line {line}: | {op_name}()")`.
        if kw.is_empty() && matches!(op_name, "move" | "translate") {
            if let [Val::Num(x), Val::Num(y), Val::Num(z)] = pos.as_slice() {
                let delta = Vec3::new(*x, *y, *z);
                self.recycle_pos_buf(pos);
                self.recycle_kw_buf(kw);
                let (certs, checks) = finish_translate(&mut mesh, delta);
                return Ok((mesh, certs, checks));
            }
        }
        let ctx = format!("line {line}: | {op_name}()");
        if let Some(allowed) = allowed_pipe_kwargs(op_name) {
            check_allowed_kwargs(&kw, allowed, &ctx)?;
        }
        check_positional_count(
            pos.len(),
            max_pipe_positional(op_name),
            allowed_pipe_kwargs(op_name),
            &ctx,
        )?;
        let delta = match op_name {
            "move" | "translate" => {
                if pos.len() == 1 {
                    pos[0].as_vec3(&ctx)?
                } else {
                    Vec3::new(
                        pos.first()
                            .map(|v| v.as_num(&ctx))
                            .transpose()?
                            .unwrap_or(0.0),
                        pos.get(1)
                            .map(|v| v.as_num(&ctx))
                            .transpose()?
                            .unwrap_or(0.0),
                        pos.get(2)
                            .map(|v| v.as_num(&ctx))
                            .transpose()?
                            .unwrap_or(0.0),
                    )
                }
            }
            "align_z0" => {
                let z = pos
                    .first()
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0);
                let bb = mesh.aabb();
                if bb.is_valid() {
                    Vec3::new(0.0, 0.0, z - bb.min.z)
                } else {
                    Vec3::ZERO
                }
            }
            _ => unreachable!(),
        };
        let (certs, checks) = finish_translate(&mut mesh, delta);
        self.recycle_pos_buf(pos);
        self.recycle_kw_buf(kw);
        Ok((mesh, certs, checks))
    }


    fn apply_pipe_op_inner(
        &mut self,
        mut mesh: PolyMesh,
        op_name: &str,
        pos: Vec<Val>,
        kw: KwArgs,
        line: usize,
    ) -> Result<PolyMesh, String> {
        let ctx = format!("line {line}: | {op_name}()");
        if let Some(allowed) = allowed_pipe_kwargs(op_name) {
            check_allowed_kwargs(&kw, allowed, &ctx)?;
        }
        check_positional_count(
            pos.len(),
            max_pipe_positional(op_name),
            allowed_pipe_kwargs(op_name),
            &ctx,
        )?;
        let op_id = self.scene.next_op();
        match op_name {
            "hull" => schnapps_core::ops::convex_hull_points(&mesh.verts, op_id)
                .map_err(|e| format!("{ctx}: {e}")),
            "merge" => Ok(mesh),
            "box_uv" => {
                let scale = kw
                    .get_any(&["scale", "s"])
                    .or(pos.first())
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(1.0);
                let axis = kw
                    .get("axis")
                    .map(|v| v.as_str(&ctx))
                    .transpose()?
                    .and_then(|s| s.chars().next());
                let rect = if let Some(rv) = kw.get_any(&["rect", "atlas"]).or(pos.get(1)) {
                    match rv {
                        Val::List(v) if v.len() == 4 => Some([
                            v[0].as_num(&ctx)?,
                            v[1].as_num(&ctx)?,
                            v[2].as_num(&ctx)?,
                            v[3].as_num(&ctx)?,
                        ]),
                        _ => return Err(format!("{ctx}: rect must be a 4-tuple (u0, v0, u1, v1)")),
                    }
                } else {
                    None
                };
                schnapps_core::uv::box_uv_project_ex(&mut mesh, scale, axis, rect)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                Ok(mesh)
            }
            "offset" => {
                let d = kw
                    .get_any(&["d", "dist", "distance", "offset"])
                    .or(pos.first())
                    .ok_or_else(|| format!("{ctx}: missing offset distance"))?
                    .as_num(&ctx)?;
                schnapps_core::ops::offset_mesh(&mesh, d, op_id).map_err(|e| format!("{ctx}: {e}"))
            }
            "bevel" => {
                let kw_sel = kw.get_any(&["edges", "select"]);
                let sel_v = kw_sel
                    .or(pos.first())
                    .ok_or(format!("{ctx}: missing edges selector"))?;
                // Weighted form: bevel([(sel, w), (sel, w), ...], segs=) — one width per edge group.
                let weighted = match sel_v {
                    Val::List(items) if items.iter().all(|it| matches!(it, Val::List(p) if p.len() == 2 && matches!(p[1], Val::Num(_)))) => Some(items),
                    _ => None,
                };
                let sel = match weighted {
                    Some(_) => None,
                    None => Some(
                        EdgeSelector::parse_simple(&sel_v.as_selector(&ctx)?)
                            .map_err(|e| format!("{ctx}: {e}"))?,
                    ),
                };
                if let Some(items) = weighted {
                    return self.weighted_bevel(&mesh, items, &pos, &kw, op_id, line, &ctx);
                }
                let sel = sel.expect("plain selector");
                // When edges/select is passed by keyword (e.g. `bevel(4, select="vertical")`),
                // positional args start at width instead of edges (#859).
                let w_pos = if kw_sel.is_some() { 0 } else { 1 };
                let w = kw
                    .get_any(&["w", "width", "r", "radius"])
                    .or(pos.get(w_pos))
                    .ok_or(format!("{ctx}: missing width"))?
                    .as_num(&ctx)?;
                let segs = whole_count(
                    kw.get_any(&["segs", "segments"])
                        .or(pos.get(w_pos + 1))
                        .map(|v| v.as_num(&ctx))
                        .transpose()?
                        .unwrap_or(1.0),
                    &ctx,
                )?;
                let shape = kw
                    .get("shape")
                    .or(pos.get(w_pos + 2))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.5);
                let (out, warn) =
                    schnapps_core::ops::bevel_edges_with_shape(&mesh, &sel, w, segs, shape, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?;
                if let Some(msg) = warn {
                    let loc = match self.current_target.as_deref() {
                        Some(part) => format!("line {line} ('{part}'): {msg}"),
                        None => format!("line {line}: {msg}"),
                    };
                    self.scene.push_warning(loc);
                }
                Ok(out)
            }
            "shell" => {
                let t = kw
                    .get_any(&["t", "thickness", "wall"])
                    .or(pos.first())
                    .ok_or(format!("{ctx}: missing thickness"))?
                    .as_num(&ctx)?;
                let open_top = kw
                    .get("open_top")
                    .or(pos.get(1))
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(true);
                schnapps_core::ops::shell_solid(&mesh, t, open_top, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))
            }
            "extrude" => {
                let sel_s = kw
                    .get("faces")
                    .or(pos.first())
                    .ok_or(format!("{ctx}: missing faces selector"))?
                    .as_selector(&ctx)?;
                let sel = FaceSelector::parse_simple(&sel_s).map_err(|e| format!("{ctx}: {e}"))?;
                let dist = kw
                    .get_any(&["dist", "d"])
                    .or(pos.get(1))
                    .ok_or(format!("{ctx}: missing dist"))?
                    .as_num(&ctx)?;
                schnapps_core::ops::extrude_faces(&mesh, &sel, dist, None, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))
            }
            "inset" => {
                let sel_s = kw
                    .get("faces")
                    .or(pos.first())
                    .ok_or(format!("{ctx}: missing faces selector"))?
                    .as_selector(&ctx)?;
                let sel = FaceSelector::parse_simple(&sel_s).map_err(|e| format!("{ctx}: {e}"))?;
                let amt = kw
                    .get_any(&["amt", "amount"])
                    .or(pos.get(1))
                    .ok_or(format!("{ctx}: missing amount"))?
                    .as_num(&ctx)?;
                let depth = kw
                    .get("depth")
                    .or(pos.get(2))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0);
                schnapps_core::ops::inset_faces(&mesh, &sel, amt, depth, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))
            }
            "subsurf" | "subdiv" => {
                let lv = kw
                    .get_any(&["levels", "level", "n"])
                    .or(pos.first())
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(1.0);
                let lv = whole_count(lv, &ctx)?;
                warn_if_clamped(self.scene, "subsurf", "levels", lv, 0, 4);
                let (crease_deg, crease_seams) = if let Some(cv) = kw.get("crease").or(pos.get(1)) {
                    match cv {
                            Val::Bool(true) => (Some(55.0), true),
                            Val::Bool(false) => (None, false),
                            Val::Num(deg) if deg.is_finite() && *deg > 0.0 => (Some(*deg), false),
                            Val::Num(deg) if deg.is_finite() && *deg <= 0.0 => (None, false),
                            _ => {
                                return Err(format!(
                                    "{ctx}: invalid crease value (expected bool or finite angle in degrees)"
                                ))
                            }
                        }
                } else {
                    (None, false)
                };
                let eff_lv = lv.min(4);
                if self.scene.max_faces_per_part > 0 && eff_lv > 0 {
                    let corners: usize = mesh.faces.iter().map(|f| f.verts.len()).sum();
                    let est_faces =
                        corners.saturating_mul(4usize.saturating_pow((eff_lv - 1) as u32));
                    if est_faces > self.scene.max_faces_per_part {
                        return Err(format!(
                            "{ctx}: subsurf({lv}) would produce ~{est_faces} faces, exceeding max_faces_per_part ({}). \
                             Lower levels (e.g. subsurf(1)) or reduce input segs before subsurf",
                            self.scene.max_faces_per_part
                        ));
                    }
                }
                let before_sharp = if eff_lv > 0 && crease_deg.is_none() {
                    Some(schnapps_core::ops::count_sharp_dihedral_edges(&mesh, 15.0))
                } else {
                    None
                };
                let out = schnapps_core::ops::subsurf_catmull_clark_with_seam_creases(
                    &mesh,
                    lv,
                    crease_deg,
                    crease_seams,
                    op_id,
                );
                if let Some((conv_before, conc_before)) = before_sharp {
                    if conc_before >= 4 {
                        let (conv_after, _) =
                            schnapps_core::ops::count_sharp_dihedral_edges(&out, 15.0);
                        if conv_after >= conv_before + 12
                            && conv_after > conv_before.saturating_mul(2)
                        {
                            let new_spikes = conv_after - conv_before;
                            let msg = format!(
                                "subsurf: smooth subdivision creased/wrinkled a seam ({new_spikes} new sharp convex edges >15°); pass crease=true or crease=20 to keep boolean seams clean"
                            );
                            self.scene.subsurf_seam_warnings.push(msg.clone());
                            self.scene.push_warning(msg);
                        }
                    }
                }
                Ok(out)
            }
            "move" | "translate" => {
                let v = if pos.len() == 1 {
                    pos[0].as_vec3(&ctx)?
                } else {
                    Vec3::new(
                        pos.first()
                            .map(|v| v.as_num(&ctx))
                            .transpose()?
                            .unwrap_or(0.0),
                        pos.get(1)
                            .map(|v| v.as_num(&ctx))
                            .transpose()?
                            .unwrap_or(0.0),
                        pos.get(2)
                            .map(|v| v.as_num(&ctx))
                            .transpose()?
                            .unwrap_or(0.0),
                    )
                };
                mesh.translate(v);
                Ok(mesh)
            }
            "rot" | "rotate" => {
                let rx = pos
                    .first()
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0);
                let ry = pos
                    .get(1)
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0);
                let rz = pos
                    .get(2)
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0);
                let about = about_point(&mesh, kw.get("about"), &ctx)?;
                // to=: the shortest turn that puts the part's +Z (or from=) along a direction,
                // after the angles: a bolt onto a sloped face takes that face's normal.
                let dir = |k: &str| -> Result<Option<Vec3>, String> {
                    let Some(v) = kw.get(k) else { return Ok(None) };
                    let d = v.as_vec3(&ctx)?;
                    if !d.is_finite() || d.len_sq() < 1e-18 {
                        return Err(format!("{ctx}: {k}= takes a direction, e.g. {k}=(0,-1,1)"));
                    }
                    Ok(Some(d.normalized()))
                };
                let onto = match (dir("to")?, dir("from")?) {
                    (Some(to), from) => {
                        let from = from.unwrap_or(Vec3::Z);
                        let axis = from.cross(to);
                        let turn = axis.len().atan2(from.dot(to)).to_degrees();
                        let side = if from.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
                        let axis = if axis.len_sq() > 1e-24 { axis } else { from.cross(side) };
                        Some((axis.normalized(), turn))
                    }
                    (None, Some(_)) => {
                        return Err(format!("{ctx}: from= needs to=, e.g. rot(from=(1,0,0), to=(0,-1,1))"))
                    }
                    (None, None) => None,
                };
                mesh.translate(-about);
                mesh.rotate_deg(rx, ry, rz);
                if let Some((axis, turn)) = onto.filter(|(_, turn)| *turn > 1e-9) {
                    mesh.rotate_axis_deg(axis, turn);
                }
                mesh.translate(about);
                Ok(mesh)
            }
            "scale" => {
                let sx = pos
                    .first()
                    .ok_or(format!("{ctx}: missing scale"))?
                    .as_num(&ctx)?;
                let sy = pos
                    .get(1)
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(sx);
                let sz = pos
                    .get(2)
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(sy);
                if !sx.is_finite()
                    || !sy.is_finite()
                    || !sz.is_finite()
                    || sx.abs() <= 1e-9
                    || sy.abs() <= 1e-9
                    || sz.abs() <= 1e-9
                {
                    return Err(format!(
                        "{ctx}: scale requires non-zero finite axes (sx={sx}, sy={sy}, sz={sz})"
                    ));
                }
                let about = about_point(&mesh, kw.get("about"), &ctx)?;
                mesh.translate(-about);
                mesh.scale(Vec3::new(sx, sy, sz));
                mesh.translate(about);
                Ok(mesh)
            }
            "align_z0" => {
                let z = pos
                    .first()
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0);
                let bb = mesh.aabb();
                if bb.is_valid() {
                    mesh.translate(Vec3::new(0.0, 0.0, z - bb.min.z));
                }
                Ok(mesh)
            }
            "align" => {
                let ax = kw
                    .get("axis")
                    .or(pos.first())
                    .ok_or(format!("{ctx}: missing axis"))?
                    .as_str(&ctx)?
                    .chars()
                    .next()
                    .ok_or_else(|| format!("{ctx}: invalid axis '' (use x, y, z)"))?;
                let mode = kw
                    .get("mode")
                    .or(pos.get(1))
                    .map(|v| v.as_str(&ctx))
                    .transpose()?
                    .unwrap_or("min");
                let val = kw
                    .get_any(&["val", "to"])
                    .or(pos.get(2))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0);
                schnapps_core::spatial::align_mesh(&mut mesh, ax, mode, val)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                Ok(mesh)
            }
            "on" | "place_on" => {
                let base = pos
                    .first()
                    .or(kw.get("base"))
                    .ok_or(format!("{ctx}: missing base part"))?
                    .as_mesh(&ctx)?;
                let gap = kw
                    .get("gap")
                    .or(pos.get(1))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0);
                schnapps_core::spatial::place_on_mesh(&mut mesh, &base, gap);
                Ok(mesh)
            }
            "conform" | "shrinkwrap" => {
                let (out, note) = eval_conform(&mesh, &pos, &kw, &ctx, op_name, op_id)?;
                self.scene.push_note(note);
                Ok(out)
            }
            "mat" | "material" => {
                let mname = kw
                    .get("name")
                    .or(pos.first())
                    .map(|v| v.as_str(&ctx))
                    .transpose()?
                    .unwrap_or("mat")
                    .to_string();
                let tag_filter = kw
                    .get("faces")
                    .or_else(|| kw.get("tag"))
                    .map(|v| v.as_selector(&ctx))
                    .transpose()?;
                let tag_filter = tag_filter.as_deref();
                self.warn_if_no_faces(&mesh, tag_filter, &ctx);
                if (pos.len() == 1 || (pos.is_empty() && kw.contains_key("name")))
                    && kw
                        .keys()
                        .all(|k| matches!(k, "name" | "faces" | "tag"))
                {
                    // Name only: reuse the latest definition (this script, this part, then the scene).
                    let found = self.defined_mats.get(&mname).cloned().or_else(|| {
                        let on_mesh = mesh.materials.iter().find(|m| m.name == mname).cloned();
                        on_mesh.or_else(|| {
                            self.scene.placed_nodes().find_map(|n| {
                                n.mesh.materials.iter().find(|m| m.name == mname).cloned()
                            })
                        })
                    });
                    if let Some(mat) = found {
                        mesh.assign_material(mat, tag_filter);
                        return Ok(mesh);
                    }
                    // shortcut: a warning, not an error — name-only slots ("Steel", remap targets) are common.
                    if !self.warned_mats.iter().any(|(n, _)| *n == mname) {
                        self.warned_mats.push((mname.clone(), ctx.clone()));
                    }
                }
                let embed = kw
                    .get("embed")
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(true);
                let texture = kw
                    .get_any(&["texture", "map", "base_color_texture"])
                    .map(|v| {
                        v.as_str(&ctx).and_then(|p| {
                            self.scene
                                .load_texture(p, embed)
                                .map_err(|e| format!("{ctx}: {e}"))
                        })
                    })
                    .transpose()?;
                let mut rgba = if let Some(cv) = kw.get("color").or_else(|| pos.get(1)) {
                    cv.as_rgba(&ctx)?
                } else if texture.is_some() {
                    [1.0; 4] // an image is not tinted unless color= asks for it
                } else {
                    [0.78, 0.80, 0.84, 1.0]
                };
                let metallic = kw
                    .get_any(&["metallic", "m"])
                    .or(pos.get(2))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0) as f32;
                let roughness = kw
                    .get_any(&["roughness", "r"])
                    .or(pos.get(3))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.5) as f32;
                if let Some(av) = kw.get_any(&["alpha", "opacity", "a"]).or(pos.get(4)) {
                    rgba[3] = av.as_num(&ctx)? as f32;
                }
                warn_if_outside_unit(self.scene, &ctx, "color", &rgba[..3]);
                warn_if_outside_unit(self.scene, &ctx, "alpha", &rgba[3..]);
                warn_if_outside_unit(self.scene, &ctx, "metallic", &[metallic]);
                warn_if_outside_unit(self.scene, &ctx, "roughness", &[roughness]);
                rgba = [
                    rgba[0].clamp(0.0, 1.0),
                    rgba[1].clamp(0.0, 1.0),
                    rgba[2].clamp(0.0, 1.0),
                    rgba[3].clamp(0.0, 1.0),
                ];
                let emissive = if let Some(ev) = kw.get("emissive") {
                    let v = ev.as_vec3(&ctx)?;
                    let e = [v.x as f32, v.y as f32, v.z as f32];
                    warn_if_outside_unit(self.scene, &ctx, "emissive", &e);
                    e.map(|c| c.clamp(0.0, 1.0))
                } else {
                    [0.0, 0.0, 0.0]
                };
                let emissive_strength = kw
                    .get("emissive_strength")
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(1.0) as f32;
                warn_if_outside_range(
                    self.scene,
                    &ctx,
                    "emissive_strength",
                    &[emissive_strength],
                    0.0,
                    f32::INFINITY,
                    "",
                );
                let transmission = kw
                    .get("transmission")
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0) as f32;
                warn_if_outside_unit(self.scene, &ctx, "transmission", &[transmission]);
                let ior = kw
                    .get("ior")
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(1.5) as f32;
                warn_if_outside_range(self.scene, &ctx, "ior", &[ior], 1.0, 3.0, "");
                let double_sided = kw
                    .get("double_sided")
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(false);
                let emissive_tex = kw
                    .get_any(&["emissive_texture", "emissive_map"])
                    .map(|v| {
                        v.as_str(&ctx).and_then(|p| {
                            self.scene
                                .load_texture(p, embed)
                                .map_err(|e| format!("{ctx}: {e}"))
                        })
                    })
                    .transpose()?;
                let mat = schnapps_core::Material {
                    name: mname,
                    color: rgba,
                    metallic: metallic.clamp(0.0, 1.0),
                    roughness: roughness.clamp(0.0, 1.0),
                    emissive,
                    emissive_strength: emissive_strength.max(0.0),
                    transmission: transmission.clamp(0.0, 1.0),
                    ior: ior.clamp(1.0, 3.0),
                    double_sided,
                    base_color_tex: texture,
                    emissive_tex,
                    ..Default::default()
                };
                // Redefining a name keeps both on export; later name-only calls take this one.
                if !self.warned_mats.iter().any(|(n, _)| *n == mat.name) || pos.len() + kw.len() > 1 {
                    self.defined_mats.insert(mat.name.clone(), mat.clone());
                }
                mesh.assign_material(mat, tag_filter);
                Ok(mesh)
            }
            "color" => {
                let mut rgba = if pos.len() == 1 {
                    pos[0].as_rgba(&ctx)?
                } else {
                    let r = pos
                        .first()
                        .ok_or(format!("{ctx}: missing r"))?
                        .as_num(&ctx)? as f32;
                    let g = pos
                        .get(1)
                        .ok_or(format!("{ctx}: missing g"))?
                        .as_num(&ctx)? as f32;
                    let b = pos
                        .get(2)
                        .ok_or(format!("{ctx}: missing b"))?
                        .as_num(&ctx)? as f32;
                    let a = pos
                        .get(3)
                        .map(|v| v.as_num(&ctx))
                        .transpose()?
                        .unwrap_or(1.0) as f32;
                    [r, g, b, a]
                };
                if let Some(av) = kw.get_any(&["alpha", "opacity", "a"]) {
                    rgba[3] = av.as_num(&ctx)? as f32;
                }
                warn_if_outside_unit(self.scene, &ctx, "color", &rgba[..3]);
                warn_if_outside_unit(self.scene, &ctx, "alpha", &rgba[3..]);
                rgba = [
                    rgba[0].clamp(0.0, 1.0),
                    rgba[1].clamp(0.0, 1.0),
                    rgba[2].clamp(0.0, 1.0),
                    rgba[3].clamp(0.0, 1.0),
                ];
                let tag_filter = kw
                    .get_any(&["faces", "tag"])
                    .map(|v| v.as_selector(&ctx))
                    .transpose()?;
                let tag_filter = tag_filter.as_deref();
                self.warn_if_no_faces(&mesh, tag_filter, &ctx);
                let name = if rgba[3] < 1.0 - 1e-4 {
                    format!(
                        "rgba_{:.2}_{:.2}_{:.2}_{:.2}",
                        rgba[0], rgba[1], rgba[2], rgba[3]
                    )
                } else {
                    format!("rgb_{:.2}_{:.2}_{:.2}", rgba[0], rgba[1], rgba[2])
                };
                let mat = schnapps_core::Material {
                    name,
                    color: rgba,
                    metallic: 0.0,
                    roughness: 0.5,
                    ..Default::default()
                };
                mesh.assign_material(mat, tag_filter);
                Ok(mesh)
            }
            "mirror" => {
                let ax = pos
                    .first()
                    .or(kw.get("axis"))
                    .ok_or(format!("{ctx}: missing axis"))?
                    .as_str(&ctx)?
                    .chars()
                    .next()
                    .ok_or_else(|| format!("{ctx}: invalid axis '' (use x, y, z)"))?;
                let u = kw
                    .get("union")
                    .or(pos.get(1))
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(true);
                schnapps_core::ops::mirror_mesh(&mesh, ax, u, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))
            }
            "pattern_linear" | "array" => {
                let cnt = whole_count(
                    kw.get_any(&["count", "n"])
                        .or(pos.first())
                        .ok_or(format!("{ctx}: missing count"))?
                        .as_num(&ctx)?,
                    &ctx,
                )?;
                let step = kw
                    .get("step")
                    .or(pos.get(1))
                    .ok_or(format!("{ctx}: missing step (dx,dy,dz)"))?
                    .as_vec3(&ctx)?;
                let u = kw
                    .get("union")
                    .or(pos.get(2))
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(true);
                schnapps_core::ops::array_linear_bounded(
                    &mesh,
                    cnt,
                    step,
                    u,
                    self.scene.max_faces_per_part,
                    op_id,
                )
                .map_err(|e| format!("{ctx}: {e}"))
            }
            "pattern_radial" | "radial" => {
                let cnt = whole_count(
                    kw.get_any(&["count", "n"])
                        .or(pos.first())
                        .ok_or(format!("{ctx}: missing count"))?
                        .as_num(&ctx)?,
                    &ctx,
                )?;
                let (pos_r, pos_u) = match pos.get(1) {
                    Some(Val::Bool(_)) => (None, pos.get(1)),
                    Some(_) => (pos.get(1), pos.get(2)),
                    None => (None, None),
                };
                let radius = kw
                    .get_any(&["r", "radius"])
                    .or(pos_r)
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0);
                let axis = axis_letter(kw.get("axis"), &ctx)?;
                let u = kw
                    .get("union")
                    .or(pos_u)
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(true);
                schnapps_core::ops::array_radial_ex_bounded(
                    &mesh,
                    cnt,
                    radius,
                    axis,
                    u,
                    self.scene.max_faces_per_part,
                    op_id,
                )
                .map_err(|e| format!("{ctx}: {e}"))
            }
            "along" => {
                use schnapps_core::pattern::{copies_along, Spacing};
                let (path, closed, _) = path_arg(&pos, &kw, &ctx)?;
                let count = kw.get_any(&["n", "count"]).or(pos.get(1));
                let spacing = match (count, kw.get("step")) {
                    (Some(n), None) => Spacing::Count(whole_count(n.as_num(&ctx)?, &ctx)?),
                    (None, Some(s)) => Spacing::Step(s.as_num(&ctx)?),
                    _ => return Err(format!("{ctx}: give n= copies or step= between them")),
                };
                let up = kw.get("up").map(|v| parse_dir_vec(v, &ctx)).transpose()?;
                let world_up = if self.scene.export_settings.y_up { Vec3::Y } else { Vec3::Z };
                let twist = kw.get("twist").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                copies_along(
                    &mesh, &path, closed, spacing, up, world_up, twist, self.scene.max_faces_per_part, op_id,
                )
                .map_err(|e| format!("{ctx}: {e}"))
            }
            "groove" => {
                use schnapps_core::pattern::{groove_cutter, GrooveShape};
                let (path, closed, flat_dir) = path_arg(&pos, &kw, &ctx)?;
                let num = |keys: &[&str]| {
                    kw.get_any(keys).ok_or_else(|| format!("{ctx}: missing {}", keys[0]))?.as_num(&ctx)
                };
                let (w, d) = (num(&["w", "width"])?, num(&["d", "depth"])?);
                let shape = match kw.get("shape").map(|v| v.as_str(&ctx)).transpose()?.unwrap_or("v") {
                    "v" => GrooveShape::V,
                    "flat" => GrooveShape::Flat,
                    "round" => GrooveShape::Round,
                    other => return Err(format!("{ctx}: unknown shape '{other}' (use v, flat, round)")),
                };
                let dir = kw.get("dir").map(|v| parse_dir_vec(v, &ctx)).transpose()?.or(flat_dir);
                let tool = groove_cutter(&mesh, &path, closed, w, d, shape, dir, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                self.apply_pipe_op(Arc::new(mesh), "cut", vec![Val::Mesh(Arc::new(tool))], KwArgs::default(), line)
            }
            "decimate" | "lod" => {
                let ratio = kw
                    .get("ratio")
                    .or(pos.first())
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.5);
                let target_faces = kw
                    .get_any(&["faces", "target_faces"])
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .map(|x| {
                        if x.is_finite() && x < 4.0 {
                            self.scene.push_warning(format!(
                                "decimate: faces={x} clamped to 4 (minimum)"
                            ));
                        }
                        x.max(4.0) as usize
                    });
                schnapps_core::ops::decimate_mesh(&mesh, ratio, target_faces, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))
            }
            "smooth" => {
                let angle = kw
                    .get("angle")
                    .or(pos.first())
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(35.0);
                let weighted = kw
                    .get("weighted")
                    .or(pos.get(1))
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(true);
                warn_if_clamped_f64(self.scene, "smooth", "angle", angle, 0.0, 180.0);
                let clamped = angle.clamp(0.0, 180.0);
                mesh.smooth_angle_deg = if clamped > 0.0 { Some(clamped) } else { None };
                mesh.weighted_normals = clamped > 0.0 && weighted;
                mesh.set_smooth_spans(Vec::new());
                Ok(mesh)
            }
            "flat" => {
                mesh.smooth_angle_deg = None;
                mesh.weighted_normals = false;
                mesh.set_smooth_spans(Vec::new());
                Ok(mesh)
            }
            "pivot" => {
                let v = kw.get_any(&["at", "mode"]).or(pos.first()).ok_or(format!(
                    "{ctx}: missing pivot (\"origin\", \"center\", \"base\" or (x, y, z))"
                ))?;
                mesh.pivot = Some(v.as_pivot(&ctx)?);
                Ok(mesh)
            }
            "intent" => {
                let mut labels: Vec<String> = Vec::new();
                for v in &pos {
                    match v {
                        Val::List(items) => {
                            for item in items {
                                labels.push(item.as_str(&ctx)?.to_string());
                            }
                        }
                        other => labels.push(other.as_str(&ctx)?.to_string()),
                    }
                }
                if let Some(kv) = kw
                    .get("kind")
                    .or_else(|| kw.get("tag"))
                    .or_else(|| kw.get("intent"))
                {
                    match kv {
                        Val::List(items) => {
                            for item in items {
                                labels.push(item.as_str(&ctx)?.to_string());
                            }
                        }
                        other => labels.push(other.as_str(&ctx)?.to_string()),
                    }
                }
                if labels.is_empty() {
                    return Err(format!(
                        "{ctx}: missing intent (\"seated\", \"reveal\", \"display\", or \"sheet\")"
                    ));
                }
                for label in &labels {
                    mesh.add_intent(label).map_err(|e| format!("{ctx}: {e}"))?;
                }
                Ok(mesh)
            }
            "solidify" => {
                let t = kw
                    .get_any(&["t", "thickness"])
                    .or(pos.first())
                    .ok_or(format!("{ctx}: missing thickness"))?
                    .as_num(&ctx)?;
                let offset = kw
                    .get("offset")
                    .or(pos.get(1))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(-1.0);
                let open_top = kw
                    .get("open_top")
                    .or(pos.get(2))
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(false);
                schnapps_core::deform::solidify_mesh(&mesh, t, offset, open_top, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))
            }
            "nudge" => nudge_op(&mesh, &pos, &kw, &ctx, self.scene),
            "join" => join_op(&mesh, &pos, &kw, &ctx, self.scene.strict_manifold),
            "deform" => {
                let mode = kw
                    .get("mode")
                    .or(pos.first())
                    .ok_or(format!(
                        "{ctx}: missing deform mode (bend|twist|taper|shear|curve|lattice)"
                    ))?
                    .as_str(&ctx)?;
                // The parameter each positional argument fills, as the arms below read them: the 3rd is
                // the angle for bend and twist and the factor for taper/shear. Any other mode is left unchecked
                // so that deform_simple reports it as unknown.
                let slots: Option<&[&str]> = match mode.to_lowercase().as_str() {
                    "curve" => Some(&["mode", "path", "axis"]),
                    "lattice" => Some(&["mode", "corners"]),
                    "bend" | "twist" => Some(&["mode", "axis", "angle"]),
                    "taper" => Some(&["mode", "axis", "factor"]),
                    "noise" => Some(&["mode", "amount", "scale", "octaves", "seed"]),
                    "shear" => Some(&["mode", "axis", "factor", "dir"]),
                    _ => None,
                };
                if let Some(slots) = slots {
                    check_positional_slots(pos.len(), slots, &kw, &ctx)?;
                }
                // Slab count along the axis: subdivs= exactly, or max_edge= -> ceil(length / max_edge).
                let mut slabs = whole_count(
                    kw.get("subdivs")
                        .map(|v| v.as_num(&ctx))
                        .transpose()?
                        .unwrap_or(0.0),
                    &ctx,
                )?;
                let is_lattice = mode.eq_ignore_ascii_case("lattice");
                // Lattice has no axis: its refinement is an edge length (subdivs=N -> longest side / N).
                let mut lattice_edge = 0.0;
                if let Some(me) = kw.get("max_edge") {
                    if kw.contains_key("subdivs") {
                        return Err(format!("{ctx}: give subdivs= or max_edge=, not both"));
                    }
                    let me = me.as_num(&ctx)?;
                    if !(me.is_finite() && me > 0.0) {
                        return Err(format!("{ctx}: max_edge must be > 0"));
                    }
                    if is_lattice {
                        lattice_edge = me;
                    } else {
                        let axis_slot = if mode.eq_ignore_ascii_case("curve") {
                            2
                        } else {
                            1
                        };
                        let slab_axis =
                            axis_letter(kw.get("axis").or_else(|| pos.get(axis_slot)), &ctx)?;
                        let size = mesh.aabb().size();
                        let span = match slab_axis.to_ascii_lowercase() {
                            'x' => size.x,
                            'y' => size.y,
                            _ => size.z,
                        };
                        slabs = ((span / me).ceil() as usize).max(1);
                    }
                }
                if is_lattice && slabs > 1 {
                    let size = mesh.aabb().size();
                    lattice_edge = size.x.max(size.y).max(size.z) / slabs as f64;
                }
                if slabs > schnapps_core::deform::MAX_DEFORM_SLABS {
                    self.scene.push_warning(format!(
                        "{ctx}: deform: {slabs} slabs requested, capped at {}",
                        schnapps_core::deform::MAX_DEFORM_SLABS
                    ));
                }
                let tris_before = mesh_tris(&mesh);
                let out = match mode.to_lowercase().as_str() {
                    "curve" => {
                        let path = kw
                            .get("path")
                            .or(pos.get(1))
                            .ok_or(format!("{ctx}: deform('curve') missing path=[(x,y,z),...]"))?
                            .as_vec3_list(&ctx)?;
                        let axis = axis_letter(kw.get("axis").or(pos.get(2)), &ctx)?;
                        let subdivs = if let Some(v) = kw.get("subdivs") {
                            let n = v.as_num(&ctx)?;
                            if !n.is_finite() || n < 1.0 {
                                return Err(format!(
                                    "{ctx}: deform('curve') requires subdivs >= 1 (got {n})"
                                ));
                            }
                            n.round() as usize
                        } else {
                            1
                        };
                        if slabs > 0 {
                            schnapps_core::deform::deform_curve_slabs(&mesh, &path, axis, slabs, op_id)
                        } else {
                            schnapps_core::deform::deform_curve_subdivs(&mesh, &path, axis, subdivs, op_id)
                        }
                        .map_err(|e| format!("{ctx}: {e}"))
                    }
                    "lattice" => {
                        let (out, note) =
                            eval_lattice(&mesh, &pos, &kw, &ctx, lattice_edge, op_id)?;
                        if let Some(note) = note {
                            self.scene.push_note(note);
                        }
                        Ok(out)
                    }
                    "shear" => {
                        let axis = axis_letter(kw.get("axis").or_else(|| pos.get(1)), &ctx)?;
                        let (dir_char, dir_sign) =
                            shear_dir(kw.get("dir").or_else(|| pos.get(3)), axis, &ctx)?;
                        let has_angle = kw.contains_key("angle");
                        let has_factor = kw.contains_key("factor") || pos.len() >= 3;
                        if has_angle && has_factor {
                            return Err(format!(
                                "{ctx}: deform('shear'): specify either 'factor' or 'angle', not both"
                            ));
                        }
                        let mut slope = if let Some(av) = kw.get("angle") {
                            let angle_deg = av.as_num(&ctx)?;
                            if !angle_deg.is_finite() || angle_deg.abs() >= 89.0 {
                                return Err(format!(
                                    "{ctx}: deform('shear'): angle must be strictly between -89 and 89 degrees (got {angle_deg})"
                                ));
                            }
                            angle_deg.to_radians().tan()
                        } else if let Some(fv) = kw.get("factor").or_else(|| pos.get(2)) {
                            fv.as_num(&ctx)?
                        } else {
                            0.5
                        };
                        slope *= dir_sign;
                        let subdivs = whole_count(
                            kw.get("subdivs")
                                .map(|v| v.as_num(&ctx))
                                .transpose()?
                                .unwrap_or(0.0),
                            &ctx,
                        )?;
                        schnapps_core::deform::deform_shear(
                            &mesh, axis, dir_char, slope, subdivs, op_id,
                        )
                        .map_err(|e| format!("{ctx}: {e}"))
                    }
                    "noise" => {
                        let amount = kw
                            .get("amount")
                            .or_else(|| kw.get("amp"))
                            .or_else(|| pos.get(1))
                            .ok_or(format!("{ctx}: deform('noise') missing amount="))?
                            .as_num(&ctx)?;
                        let scale = kw
                            .get("scale")
                            .or_else(|| pos.get(2))
                            .map(|v| v.as_num(&ctx))
                            .transpose()?
                            .unwrap_or(1.0);
                        let octaves = whole_count(
                            kw.get("octaves")
                                .or_else(|| pos.get(3))
                                .map(|v| v.as_num(&ctx))
                                .transpose()?
                                .unwrap_or(4.0),
                            &ctx,
                        )?;
                        let seed = rand_arg(
                            kw.get("seed")
                                .or_else(|| pos.get(4))
                                .map(|v| v.as_num(&ctx))
                                .transpose()?
                                .unwrap_or(0.0),
                            "seed",
                            &ctx,
                        )?;
                        schnapps_core::deform::deform_noise(
                            &mesh,
                            amount,
                            scale,
                            octaves,
                            seed as u64,
                            op_id,
                        )
                        .map_err(|e| format!("{ctx}: {e}"))
                    }
                    _ => {
                        let axis = axis_letter(kw.get("axis").or(pos.get(1)), &ctx)?;
                        let angle = kw
                            .get("angle")
                            .or(pos.get(2))
                            .map(|v| v.as_num(&ctx))
                            .transpose()?
                            .unwrap_or(45.0);
                        let factor = kw
                            .get("factor")
                            .or(pos.get(2))
                            .map(|v| v.as_num(&ctx))
                            .transpose()?
                            .unwrap_or(0.5);
                        schnapps_core::deform::deform_simple(
                            &mesh, mode, axis, angle, factor, slabs, op_id,
                        )
                        .map_err(|e| format!("{ctx}: {e}"))
                    }
                }?;
                let tris_after = mesh_tris(&out);
                self.scene.push_note(format!(
                    "deform({mode}): {}, tris {tris_before} -> {tris_after} (+{})",
                    if is_lattice {
                        if lattice_edge > 0.0 {
                            format!("max_edge={lattice_edge:.4}")
                        } else {
                            "no refinement".into()
                        }
                    } else if slabs > 0 {
                        format!("slabs={slabs}")
                    } else {
                        "slabs=auto".into()
                    },
                    tris_after.saturating_sub(tris_before)
                ));
                Ok(out)
            }
            "unwrap" | "uv" => {
                if let Some(fn_val) = kw.get("fn") {
                    let lam = self.resolve_callable(fn_val, &ctx)?;
                    let sel = kw
                        .get_any(&["faces", "tag"])
                        .map(|v| v.as_str(&ctx))
                        .transpose()?
                        .map(|s| FaceSelector::parse_simple(s).map_err(|e| format!("{ctx}: {e}")))
                        .transpose()?;
                    let (flat_n, offs) = mesh.compute_corner_normals_flat();
                    let selected: Option<Vec<bool>> = sel.as_ref().map(|s| {
                        let idxs = s.select(&mesh);
                        let mut mask = vec![false; mesh.faces.len()];
                        for fi in idxs {
                            if fi < mask.len() {
                                mask[fi] = true;
                            }
                        }
                        mask
                    });
                    let mut eval_count = 0usize;
                    for fi in 0..mesh.faces.len() {
                        if let Some(ref mask) = selected {
                            if !mask[fi] {
                                continue;
                            }
                        }
                        let n_verts = mesh.faces[fi].verts.len();
                        let face_n = mesh.face_normal(fi);
                        let mut uvs = Vec::with_capacity(n_verts);
                        for ci in 0..n_verts {
                            eval_count += 1;
                            if eval_count > MAX_LAMBDA_EVALS {
                                return Err(format!(
                                    "{ctx}: fn= corner evaluation count exceeds limit ({MAX_LAMBDA_EVALS})"
                                ));
                            }
                            let vi = mesh.faces[fi].verts[ci];
                            let p = mesh.verts[vi];
                            let n = flat_n.get(offs[fi] + ci).copied().unwrap_or(face_n);
                            let p_val =
                                Val::List(vec![Val::Num(p.x), Val::Num(p.y), Val::Num(p.z)]);
                            let n_val =
                                Val::List(vec![Val::Num(n.x), Val::Num(n.y), Val::Num(n.z)]);
                            let res = self.eval_lambda(&lam, &[p_val, n_val], line)?;
                            let (u, v) = res.as_vec2(&ctx)?;
                            if !u.is_finite() || !v.is_finite() {
                                return Err(format!(
                                    "{ctx}: fn= returned non-finite UV ({u}, {v})"
                                ));
                            }
                            uvs.push([u as f32, v as f32]);
                        }
                        mesh.faces[fi].uvs = uvs;
                    }
                    return Ok(mesh);
                }
                let angle = kw
                    .get("angle")
                    .or(pos.first())
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(45.0);
                let margin = kw
                    .get("margin")
                    .or(pos.get(1))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.01) as f32;
                let stats = schnapps_core::uv::unwrap_lscm(&mut mesh, angle, margin)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                self.scene.push_note(format!(
                    "uv: charts={} util={:.1}% stretch={:.3} inv={}",
                    stats.charts,
                    stats.utilization * 100.0,
                    stats.mean_stretch,
                    stats.inverted_tris
                ));
                Ok(mesh)
            }
            "uvbox" | "uvplanar" | "uvrect" => {
                let sel = kw.get("faces").and_then(|v| v.as_selector(&ctx).ok());
                self.warn_if_no_faces(&mesh, sel.as_deref(), &ctx);
                let faces = kw
                    .get("faces")
                    .map(|v| {
                        let sel = v.as_selector(&ctx)?;
                        FaceSelector::parse_simple(&sel)
                            .map(|f| f.select(&mesh))
                            .map_err(|e| format!("{ctx}: {e}"))
                    })
                    .transpose()?;
                // A number or an (u, v) pair.
                let pair = |v: Option<&Val>, def: f64| -> Result<[f64; 2], String> {
                    match v {
                        None => Ok([def; 2]),
                        Some(Val::List(l)) if l.len() == 2 => {
                            Ok([l[0].as_num(&ctx)?, l[1].as_num(&ctx)?])
                        }
                        Some(v) => v.as_num(&ctx).map(|n| [n; 2]),
                    }
                };
                let axis_kw =
                    |v: Option<&Val>| -> Result<Option<schnapps_core::uv::ProjAxis>, String> {
                        v.map(|v| {
                            schnapps_core::uv::ProjAxis::parse(v.as_str(&ctx)?)
                                .map_err(|e| format!("{ctx}: {e}"))
                        })
                        .transpose()
                    };
                match op_name {
                    "uvbox" => {
                        let scale = pair(kw.get("scale").or_else(|| pos.first()), 1.0)?;
                        let offset = pair(kw.get("offset"), 0.0)?;
                        schnapps_core::uv::uv_box(&mut mesh, scale, offset, faces.as_deref());
                    }
                    "uvplanar" => {
                        let axis = axis_kw(kw.get("axis").or_else(|| pos.first()))?.unwrap_or(
                            schnapps_core::uv::ProjAxis {
                                axis: 2,
                                neg: false,
                            },
                        );
                        let scale = pair(kw.get("scale").or_else(|| pos.get(1)), 1.0)?;
                        let offset = pair(kw.get("offset").or_else(|| pos.get(2)), 0.0)?;
                        schnapps_core::uv::uv_planar(
                            &mut mesh,
                            axis,
                            scale,
                            offset,
                            faces.as_deref(),
                        );
                    }
                    _ => {
                        let rect: Vec<f64> = match kw.get("rect") {
                            Some(Val::List(l)) => {
                                l.iter().map(|v| v.as_num(&ctx)).collect::<Result<_, _>>()?
                            }
                            Some(_) => return Err(format!("{ctx}: rect= must be (u0,v0,u1,v1)")),
                            None => pos
                                .iter()
                                .map(|v| v.as_num(&ctx))
                                .collect::<Result<_, _>>()?,
                        };
                        let rect: [f64; 4] = rect.try_into().map_err(|_| {
                            format!("{ctx}: uvrect needs 4 numbers u0,v0,u1,v1 (image space, top-left origin, 0..1)")
                        })?;
                        let sel = faces.unwrap_or_else(|| (0..mesh.faces.len()).collect());
                        schnapps_core::uv::uv_rect(&mut mesh, rect, axis_kw(kw.get("axis"))?, &sel)
                            .map_err(|e| format!("{ctx}: {e}"))?;
                    }
                }
                Ok(mesh)
            }
            "tangents" => {
                let mode_s = kw
                    .get("mode")
                    .or(pos.first())
                    .map(|v| v.as_str(&ctx))
                    .transpose()?
                    .unwrap_or("mikk");
                match mode_s.trim().to_ascii_lowercase().as_str() {
                    "mikk" | "uv" | "auto" => {
                        if kw.contains_key("origin")
                            || kw.contains_key("at")
                            || kw.contains_key("axis")
                            || pos.len() > 1
                        {
                            return Err(format!(
                                "{ctx}: origin=/axis= apply only to tangents(\"radial\", origin=, axis=)"
                            ));
                        }
                        mesh.set_tangent_mode(Some(schnapps_core::TangentMode::Mikk));
                    }
                    "radial" | "spun" | "aniso_radial" => {
                        let (def_orig, def_axis) = mesh.infer_radial_axis();
                        let origin = kw
                            .get_any(&["origin", "at"])
                            .or(pos.get(1))
                            .map(|v| v.as_vec3(&ctx))
                            .transpose()?
                            .unwrap_or(def_orig);
                        let axis = if let Some(av) = kw.get("axis").or(pos.get(2)) {
                            parse_dir_vec(av, &ctx)?
                        } else {
                            def_axis
                        };
                        if axis.len_sq() <= 1e-18 {
                            return Err(format!("{ctx}: axis vector must be non-zero"));
                        }
                        mesh.set_tangent_mode(Some(schnapps_core::TangentMode::Radial {
                            origin,
                            axis: axis.normalized(),
                        }));
                    }
                    other => {
                        return Err(format!(
                            "{ctx}: unknown tangent mode '{other}' (expected \"mikk\" or \"radial\")"
                        ));
                    }
                }
                Ok(mesh)
            }
            "decal_anchor" | "anchor" => {
                let anchor = parse_decal_anchor_val(&pos, &kw, Some(&mesh), &ctx)?;
                mesh.add_decal_anchor(anchor);
                Ok(mesh)
            }
            "vcolor" | "bake_color" => {
                let sel = kw
                    .get_any(&["faces", "tag"])
                    .and_then(|v| v.as_selector(&ctx).ok());
                self.warn_if_no_faces(&mesh, sel.as_deref(), &ctx);
                if let Some(fn_val) = kw.get("fn") {
                    let lam = self.resolve_callable(fn_val, &ctx)?;
                    let sel = kw
                        .get_any(&["faces", "tag"])
                        .map(|v| v.as_str(&ctx))
                        .transpose()?
                        .map(|s| FaceSelector::parse_simple(s).map_err(|e| format!("{ctx}: {e}")))
                        .transpose()?;
                    let multiply = kw
                        .get("multiply")
                        .map(|v| v.as_bool(&ctx))
                        .transpose()?
                        .unwrap_or(false);
                    let (flat_n, offs) = mesh.compute_corner_normals_flat();
                    let selected: Option<Vec<bool>> = sel.as_ref().map(|s| {
                        let idxs = s.select(&mesh);
                        let mut mask = vec![false; mesh.faces.len()];
                        for fi in idxs {
                            if fi < mask.len() {
                                mask[fi] = true;
                            }
                        }
                        mask
                    });
                    let mut eval_count = 0usize;
                    for fi in 0..mesh.faces.len() {
                        if let Some(ref mask) = selected {
                            if !mask[fi] {
                                continue;
                            }
                        }
                        let n_verts = mesh.faces[fi].verts.len();
                        let face_n = mesh.face_normal(fi);
                        let existing = mesh.faces[fi].colors.clone();
                        let mut cols = Vec::with_capacity(n_verts);
                        for ci in 0..n_verts {
                            eval_count += 1;
                            if eval_count > MAX_LAMBDA_EVALS {
                                return Err(format!(
                                    "{ctx}: fn= corner evaluation count exceeds limit ({MAX_LAMBDA_EVALS})"
                                ));
                            }
                            let vi = mesh.faces[fi].verts[ci];
                            let p = mesh.verts[vi];
                            let n = flat_n.get(offs[fi] + ci).copied().unwrap_or(face_n);
                            let p_val =
                                Val::List(vec![Val::Num(p.x), Val::Num(p.y), Val::Num(p.z)]);
                            let n_val =
                                Val::List(vec![Val::Num(n.x), Val::Num(n.y), Val::Num(n.z)]);
                            let res = self.eval_lambda(&lam, &[p_val, n_val], line)?;
                            let mut c = res.as_rgba(&ctx)?;
                            for ch in &mut c {
                                *ch = ch.clamp(0.0, 1.0);
                            }
                            if multiply {
                                if let Some(&prev) = existing.get(ci) {
                                    c = [
                                        c[0] * prev[0],
                                        c[1] * prev[1],
                                        c[2] * prev[2],
                                        c[3] * prev[3],
                                    ];
                                }
                            }
                            cols.push(c);
                        }
                        mesh.faces[fi].colors = cols;
                    }
                    return Ok(mesh);
                }
                let mut params = schnapps_core::ops::VColorParams::default();
                if let Some(cv) = kw.get("color").or(pos.first()) {
                    let c = cv.as_rgba(&ctx)?;
                    warn_if_outside_unit(self.scene, &ctx, "color", &c[..3]);
                    warn_if_outside_unit(self.scene, &ctx, "alpha", &c[3..]);
                    params.color = Some(c);
                }
                if let Some(lv) = kw.get("low") {
                    let c = lv.as_rgba(&ctx)?;
                    warn_if_outside_unit(self.scene, &ctx, "low", &c[..3]);
                    warn_if_outside_unit(self.scene, &ctx, "alpha", &c[3..]);
                    params.low = Some(c);
                }
                if let Some(hv) = kw.get("high") {
                    let c = hv.as_rgba(&ctx)?;
                    warn_if_outside_unit(self.scene, &ctx, "high", &c[..3]);
                    warn_if_outside_unit(self.scene, &ctx, "alpha", &c[3..]);
                    params.high = Some(c);
                }
                if params.low.is_some() != params.high.is_some() {
                    return Err(format!(
                        "{ctx}: gradient requires both low= and high= colors"
                    ));
                }
                if let Some(rv) = kw.get("ramp") {
                    if params.low.is_some() || params.high.is_some() {
                        return Err(format!("{ctx}: use ramp= or low=/high=, not both"));
                    }
                    let Val::List(items) = rv else {
                        return Err(format!(
                            "{ctx}: ramp= takes a list of (position, color) pairs, such as [(0, (0.3, 0.5, 0.2)), (8, (0.95, 0.95, 0.95))]"
                        ));
                    };
                    let mut stops = Vec::with_capacity(items.len());
                    for item in items {
                        let Val::List(pair) = item else {
                            return Err(format!(
                                "{ctx}: ramp= takes a list of (position, color) pairs, such as [(0, (0.3, 0.5, 0.2)), (8, (0.95, 0.95, 0.95))]"
                            ));
                        };
                        if pair.len() != 2 {
                            return Err(format!(
                                "{ctx}: ramp= takes a list of (position, color) pairs, such as [(0, (0.3, 0.5, 0.2)), (8, (0.95, 0.95, 0.95))]"
                            ));
                        }
                        let stop_pos = pair[0].as_num(&ctx)?;
                        let col = pair[1].as_rgba(&ctx)?;
                        warn_if_outside_unit(self.scene, &ctx, "ramp", &col[..3]);
                        warn_if_outside_unit(self.scene, &ctx, "alpha", &col[3..]);
                        stops.push((stop_pos, col));
                    }
                    params.ramp = Some(stops);
                }
                if let Some(axv) = kw.get("axis") {
                    let s = axv.as_str(&ctx)?;
                    params.axis = match s.to_ascii_lowercase().as_str() {
                        "x" => 0,
                        "y" => 1,
                        "z" => 2,
                        _ => return Err(format!("{ctx}: axis must be x, y, or z (got '{s}')")),
                    };
                }
                if let Some(sv) = kw.get("sun") {
                    params.sun = Some(sv.as_vec3(&ctx)?);
                }
                if let Some(shv) = kw.get("shadow") {
                    let c = shv.as_rgba(&ctx)?;
                    warn_if_outside_unit(self.scene, &ctx, "shadow", &c[..3]);
                    warn_if_outside_unit(self.scene, &ctx, "alpha", &c[3..]);
                    params.shadow = Some(c);
                }
                if let Some(av) = kw.get("ambient") {
                    params.ambient = av.as_num(&ctx)? as f32;
                }
                if let Some(stv) = kw.get("steps") {
                    params.steps = whole_count(stv.as_num(&ctx)?, &ctx)? as u32;
                }
                if let Some(aov) = kw.get("ao") {
                    params.ao = aov.as_num(&ctx)? as f32;
                }
                if let Some(fv) = kw.get("faces") {
                    let sel_s = fv.as_selector(&ctx)?;
                    params.selector = Some(
                        FaceSelector::parse_simple(&sel_s).map_err(|e| format!("{ctx}: {e}"))?,
                    );
                }
                if let Some(mv) = kw.get("multiply") {
                    params.multiply = mv.as_bool(&ctx)?;
                }
                if let Some(bv) = kw.get("by") {
                    vcolor_mask(&mut params, bv, &kw, &ctx)?;
                }
                schnapps_core::ops::op_vcolor(&mesh, &params).map_err(|e| format!("{ctx}: {e}"))
            }
            "noise" => {
                let num = |i: usize, k: &str, d: Option<f64>| -> Result<f64, String> {
                    kw.get(k)
                        .or_else(|| pos.get(i))
                        .map(|v| v.as_num(&ctx))
                        .transpose()?
                        .or(d)
                        .ok_or(format!("{ctx}: missing {k}"))
                };
                let n = schnapps_core::organic::Noise {
                    amp: num(0, "amp", None)?,
                    scale: num(1, "scale", Some(0.05))?,
                    seed: num(2, "seed", Some(0.0))? as u32,
                };
                schnapps_core::organic::displace_noise(&mesh, n).map_err(|e| format!("{ctx}: {e}"))
            }
            "smooth_add" | "sadd" | "smooth_cut" | "scut" | "smooth_intersect" | "sintersect" => {
                let other_val = pos
                    .first()
                    .or(kw.get_any(&["other", "b"]))
                    .ok_or_else(|| format!("{ctx}: missing operand mesh"))?;
                let mut other = match other_val {
                    Val::List(items) => {
                        let m = self.mesh_or_union(Val::List(items.clone()), &ctx, line)?;
                        Arc::unwrap_or_clone(m)
                    }
                    v => v.as_mesh(&ctx)?,
                };
                if let Some(at) = kw.get("at") {
                    let p = at.as_vec3(&ctx)?;
                    other.translate(p);
                }
                let r = kw
                    .get_any(&["r", "radius", "k"])
                    .or(pos.get(1))
                    .ok_or_else(|| format!("{ctx}: missing smooth blend radius r"))?
                    .as_num(&ctx)?;
                let voxel_size = kw
                    .get_any(&["voxel_size", "size"])
                    .or(pos.get(2))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0);
                let op = match op_name {
                    "smooth_add" | "sadd" => schnapps_core::sdf_blend::SmoothBoolOp::Union,
                    "smooth_cut" | "scut" => schnapps_core::sdf_blend::SmoothBoolOp::Difference,
                    _ => schnapps_core::sdf_blend::SmoothBoolOp::Intersection,
                };
                let mut out = schnapps_core::sdf_blend::smooth_boolean(
                    &mesh, &other, op, r, voxel_size, op_id,
                )
                .map_err(|e| format!("{ctx}: {e}"))?;
                self.whiten_unpainted(&mut mesh, std::slice::from_mut(&mut other));
                mesh.append_mesh(&other);
                schnapps_core::spatial::carry_corner_colors(&mesh, &mut out);
                Ok(out)
            }
            "repair" => {
                let weld_tol = kw
                    .get_any(&["weld_tol", "tol"])
                    .or(pos.first())
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0);
                let fill_holes = kw
                    .get("fill_holes")
                    .or(pos.get(1))
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(true);
                let fix_winding = kw
                    .get("fix_winding")
                    .or(pos.get(2))
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(true);
                let opts = schnapps_core::repair::RepairOptions {
                    weld_tol,
                    fill_holes,
                    fix_winding,
                };
                let (repaired, report) = schnapps_core::repair::repair_mesh(&mesh, &opts);
                let target = self.current_target.as_deref().unwrap_or("mesh");
                self.scene.push_note(report.summary(target));
                Ok(repaired)
            }
            "remesh" => {
                let vs = kw
                    .get_any(&["voxel_size", "size"])
                    .or(pos.first())
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0);
                schnapps_core::remesh::remesh_voxel(&mesh, vs, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))
            }
            "bisect" => {
                let n = kw
                    .get("normal")
                    .or(pos.first())
                    .map(|v| v.as_vec3(&ctx))
                    .transpose()?
                    .unwrap_or(Vec3::Z);
                let offset = kw
                    .get("offset")
                    .or(pos.get(1))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0);
                let clear_inner = kw
                    .get("clear_inner")
                    .or(pos.get(2))
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(false);
                schnapps_core::remesh::bisect_mesh(&mesh, n, offset, clear_inner, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))
            }
            "imprint" => {
                let src_val = kw.get_any(&["curves", "curve", "profile", "text"]).or(pos.first())
                    .ok_or_else(|| {
                        format!(
                            "{ctx}: missing curve points [(x,y[,z]), ...] or text(...) mesh to imprint"
                        )
                    })?;
                let explicit_closed = kw.get("closed").map(|v| v.as_bool(&ctx)).transpose()?;
                let curves = parse_imprint_curves(src_val, explicit_closed, &ctx)?;
                let selector = if let Some(fv) = kw.get("faces").or(pos.get(1)) {
                    let sel_s = fv.as_str(&ctx)?;
                    Some(FaceSelector::parse_simple(sel_s).map_err(|e| format!("{ctx}: {e}"))?)
                } else {
                    None
                };
                let tag = kw
                    .get("tag")
                    .map(|v| v.as_str(&ctx))
                    .transpose()?
                    .unwrap_or("imprint");
                schnapps_core::ops::imprint_curves_on_faces(
                    &mesh,
                    &curves,
                    selector.as_ref(),
                    tag,
                    op_id,
                )
                .map_err(|e| format!("{ctx}: {e}"))
            }
            "grid_on" => {
                let sel_s = kw.get_any(&["faces", "face", "sel", "tag"]).or(pos.first())
                    .ok_or_else(|| {
                        format!(
                            "{ctx}: missing face selector (e.g. | grid_on(front, du=1.5, dv=4.2, w=0.07, d=0.2))"
                        )
                    })?
                    .as_str(&ctx)?;
                let sel = FaceSelector::parse_simple(sel_s).map_err(|e| format!("{ctx}: {e}"))?;
                let du = kw
                    .get_any(&["du", "u"])
                    .or(pos.get(1))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?;
                let dv = kw
                    .get_any(&["dv", "v"])
                    .or(pos.get(2))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?;
                let width = kw
                    .get_any(&["w", "width"])
                    .or(pos.get(3))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.05);
                let depth = kw
                    .get_any(&["d", "depth", "t", "thickness"])
                    .or(pos.get(4))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.1);
                let origin = kw
                    .get_any(&["origin", "at"])
                    .map(|v| v.as_vec3(&ctx))
                    .transpose()?
                    .unwrap_or(Vec3::ZERO);
                let offset = kw
                    .get("offset")
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(1.0);
                let opts = schnapps_core::FaceGridOptions {
                    du,
                    dv,
                    width,
                    depth,
                    origin,
                    offset,
                };
                schnapps_core::ops::grid_on_faces(&mesh, &sel, opts, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))
            }
            "group" => {
                let path = kw
                    .get_any(&["path", "name"])
                    .or(pos.first())
                    .ok_or(format!(
                        "{ctx}: missing group path (e.g. | group(\"pavilion/drum\"))"
                    ))?
                    .as_str(&ctx)?;
                let pivot = kw.get("pivot").map(|v| v.as_pivot(&ctx)).transpose()?;
                self.pending_group = Some((path.to_string(), pivot));
                Ok(mesh)
            }
            "parent" => {
                let parent = kw
                    .get("part")
                    .or_else(|| kw.get("name"))
                    .or_else(|| pos.first())
                    .ok_or(format!(
                        "{ctx}: missing parent part (e.g. | parent(\"Canister\"))"
                    ))?
                    .as_str(&ctx)?;
                self.pending_parent = Some(parent.to_string());
                Ok(mesh)
            }
            "flex" => {
                let end = |i: usize, key: &str| -> Result<String, String> {
                    let name = pos.get(i).or_else(|| kw.get(key)).ok_or(format!(
                        "{ctx}: needs the two parts that hold the ends (e.g. | flex(\"Body\", \"Lever\"))"
                    ))?;
                    Ok(name.as_str(&ctx)?.to_string())
                };
                let axis = kw
                    .get("axis")
                    .map(|v| parse_dir_vec(v, &ctx))
                    .transpose()?
                    .map(|d| d.normalized());
                self.pending_flex = Some(schnapps_core::Flex {
                    ends: [end(0, "start")?, end(1, "end")?],
                    axis,
                });
                Ok(mesh)
            }
            "turn" | "slide" | "follow" | "aim" | "show" | "hide" | "mark" => Err(format!(
                "{ctx}: belongs to a clip, not to a part: anim(\"open\") | {op_name}(...)"
            )),
            _ => Err(format!(
                "{ctx}: unknown pipeline op '{op_name}'{}",
                unknown_name_hint(op_name, PIPE_OP_NAMES)
            )),
        }
    }
}

pub fn eval_pipe(scene: &mut Scene, src: &str) -> Result<(), String> {
    eval_pipe_typed(scene, src).map_err(|e| e.to_string())
}

fn parse_opt_scales(val: Option<&Val>, ctx: &str) -> Result<Option<Vec<f64>>, String> {
    let Some(v) = val else {
        return Ok(None);
    };
    let items = match v {
        Val::List(items) => items,
        Val::Num3(v) => return Ok(Some(v.to_vec())),
        _ => return Err(format!("{ctx}: scales must be a list of numbers")),
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        out.push(item.as_num(ctx)?);
    }
    Ok(Some(out))
}

fn parse_sweep_cap(
    val: Option<&Val>,
    ctx: &str,
) -> Result<schnapps_core::curves::SweepCap, String> {
    let Some(v) = val else {
        return Ok(schnapps_core::curves::SweepCap::Flat);
    };
    let s = v.as_str(ctx)?;
    match s.trim().to_ascii_lowercase().as_str() {
        "flat" => Ok(schnapps_core::curves::SweepCap::Flat),
        "round" => Ok(schnapps_core::curves::SweepCap::Round),
        "round_tip" | "roundtip" => Ok(schnapps_core::curves::SweepCap::RoundTip),
        _ => Err(format!(
            "{ctx}: unknown cap style '{s}' (expected \"flat\", \"round\", or \"round_tip\")"
        )),
    }
}

/// The `path` of `along` and `groove`: 3D points, or a 2D profile, which is closed and lies in
/// `plane` ("xy", "xz", "yz"). Also whether it is closed, and the way into a part from the plane.
fn path_arg(pos: &[Val], kw: &KwArgs, ctx: &str) -> Result<(Vec<Vec3>, bool, Option<Vec3>), String> {
    let v = kw.get("path").or(pos.first()).ok_or_else(|| {
        format!("{ctx}: missing path, a list of 3D points or a 2D profile such as circle2d(...)")
    })?;
    let closed = kw.get("closed").map(|v| v.as_bool(ctx)).transpose()?;
    let flat = matches!(v, Val::List(items) if matches!(items.first(), Some(Val::List(p)) if p.len() == 2));
    if !flat {
        if kw.contains_key("plane") {
            return Err(format!("{ctx}: plane= is for a 2D profile, this path has 3D points"));
        }
        return Ok((v.as_vec3_list(ctx)?, closed.unwrap_or(false), None));
    }
    let plane = kw.get("plane").map(|v| v.as_str(ctx)).transpose()?.unwrap_or("xy");
    let (u, w, n) = match plane {
        "xy" => (Vec3::X, Vec3::Y, Vec3::Z),
        "xz" => (Vec3::X, Vec3::Z, Vec3::Y),
        "yz" => (Vec3::Y, Vec3::Z, Vec3::X),
        other => return Err(format!("{ctx}: unknown plane '{other}' (use xy, xz, yz)")),
    };
    let pts = v.as_vec2_list(ctx)?.iter().map(|p| u * p.0 + w * p.1).collect();
    Ok((pts, closed.unwrap_or(true), Some(-n)))
}

fn parse_dir_vec(v: &Val, ctx: &str) -> Result<Vec3, String> {
    if let Ok(vec) = v.as_vec3(ctx) {
        return Ok(vec);
    }
    let s = v.as_str(ctx)?;
    match s.trim().to_ascii_lowercase().as_str() {
        "x" | "+x" | "right" => Ok(Vec3::X),
        "-x" | "left" => Ok(-Vec3::X),
        "y" | "+y" | "back" => Ok(Vec3::Y),
        "-y" | "front" => Ok(-Vec3::Y),
        "z" | "+z" | "top" => Ok(Vec3::Z),
        "-z" | "bottom" => Ok(-Vec3::Z),
        _ => Err(format!(
            "{ctx}: expected direction vector (x,y,z) or axis/face name (x, y, z, top, bottom, front, back, left, right), got '{s}'"
        )),
    }
}

fn parse_decal_anchor_val(
    pos: &[Val],
    kw: &KwArgs,
    target_mesh: Option<&PolyMesh>,
    ctx: &str,
) -> Result<schnapps_core::DecalAnchor, String> {
    let name = kw
        .get("name")
        .or(pos.first())
        .ok_or_else(|| format!("{ctx}: missing anchor name"))?
        .as_str(ctx)?
        .to_string();
    let size_val = kw
        .get("size")
        .or(pos.get(1))
        .ok_or_else(|| format!("{ctx}: missing size=(width, height[, depth])"))?;
    let size: [f64; 3] = match size_val {
        Val::List(items) if items.len() == 2 => {
            let w = items[0].as_num(ctx)?;
            let h = items[1].as_num(ctx)?;
            let d = (0.25 * w.min(h)).max(1e-3);
            [w, h, d]
        }
        _ => {
            let v = size_val.as_vec3(ctx)?;
            [v.x, v.y, v.z]
        }
    };
    let normal = if let Some(nv) = kw.get("normal").or(pos.get(3)) {
        parse_dir_vec(nv, ctx)?
    } else {
        Vec3::Z
    };
    let origin = if let Some(av) = kw.get_any(&["at", "origin"]).or(pos.get(2)) {
        av.as_vec3(ctx)?
    } else if let Some(m) = target_mesh.filter(|m| !m.verts.is_empty()) {
        let bb = m.aabb();
        let c = bb.center();
        let n_unit = if normal.len_sq() > 1e-18 {
            normal.normalized()
        } else {
            Vec3::Z
        };
        let half = bb.size() * 0.5;
        let reach = n_unit.x.abs() * half.x + n_unit.y.abs() * half.y + n_unit.z.abs() * half.z;
        c + n_unit * reach
    } else {
        return Err(format!("{ctx}: missing at=(x,y,z) anchor position"));
    };
    let up = kw
        .get("up")
        .or(pos.get(4))
        .map(|uv| parse_dir_vec(uv, ctx))
        .transpose()?;
    let mode = kw
        .get("mode")
        .or(pos.get(5))
        .map(|mv| mv.as_str(ctx).map(str::to_string))
        .transpose()?;
    schnapps_core::DecalAnchor::try_new(name, origin, normal, up, size, mode)
        .map_err(|e| format!("{ctx}: {e}"))
}

fn parse_imprint_curves(
    val: &Val,
    explicit_closed: Option<bool>,
    ctx: &str,
) -> Result<Vec<schnapps_core::ops::ImprintCurve>, String> {
    use schnapps_core::ops::ImprintCurve;
    match val {
        Val::Mesh(m) => {
            let segs = schnapps_core::ops::extract_mesh_imprint_segments(m)
                .map_err(|e| format!("{ctx}: {e}"))?;
            Ok(vec![ImprintCurve::Segments2D(segs)])
        }
        Val::List(items) => {
            if items.is_empty() {
                return Err(format!("{ctx}: empty curve list"));
            }
            // Detect single polyline (list of 2D/3D points) vs list of polylines.
            let first_is_point = match items.first() {
                Some(Val::Num3(_)) => true,
                Some(Val::List(pt)) => {
                    (pt.len() == 2 || pt.len() == 3) && pt.iter().all(|v| matches!(v, Val::Num(_)))
                }
                _ => false,
            };
            if first_is_point {
                parse_single_imprint_polyline(items, explicit_closed, ctx).map(|c| vec![c])
            } else {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    match item {
                        Val::Mesh(m) => {
                            let segs = schnapps_core::ops::extract_mesh_imprint_segments(m)
                                .map_err(|e| format!("{ctx}: {e}"))?;
                            out.push(ImprintCurve::Segments2D(segs));
                        }
                        Val::List(sub) => {
                            out.push(parse_single_imprint_polyline(sub, explicit_closed, ctx)?);
                        }
                        _ => return Err(format!(
                            "{ctx}: expected polyline [(x,y[,z]), ...], list of polylines, or mesh"
                        )),
                    }
                }
                Ok(out)
            }
        }
        _ => Err(format!(
            "{ctx}: expected polyline [(x,y[,z]), ...], list of polylines, or text(...) mesh"
        )),
    }
}

fn parse_single_imprint_polyline(
    items: &[Val],
    explicit_closed: Option<bool>,
    ctx: &str,
) -> Result<schnapps_core::ops::ImprintCurve, String> {
    use schnapps_core::ops::ImprintCurve;
    if items.len() < 2 {
        return Err(format!(
            "{ctx}: imprint polyline requires at least 2 points"
        ));
    }
    let first_len = match &items[0] {
        Val::Num3(_) => 3,
        Val::List(pt) => pt.len(),
        _ => {
            return Err(format!(
                "{ctx}: expected (x, y) or (x, y, z) point in polyline"
            ))
        }
    };
    if first_len == 3 {
        let mut pts = Vec::with_capacity(items.len());
        for it in items {
            pts.push(it.as_vec3(ctx)?);
        }
        let auto_closed = pts.len() >= 3
            && (pts
                .first()
                .zip(pts.last())
                .is_some_and(|(a, b)| (*a - *b).len() < 1e-6));
        let closed = explicit_closed.unwrap_or(auto_closed);
        if closed && pts.len() >= 3 && (pts[0] - *pts.last().expect("non-empty")).len() < 1e-6 {
            pts.pop();
        }
        Ok(ImprintCurve::Poly3D { pts, closed })
    } else if first_len == 2 {
        let mut pts = Vec::with_capacity(items.len());
        for it in items {
            let Val::List(pair) = it else {
                return Err(format!("{ctx}: expected (x, y) point in 2D polyline"));
            };
            if pair.len() != 2 {
                return Err(format!(
                    "{ctx}: expected 2 coordinates in 2D polyline point"
                ));
            }
            pts.push((pair[0].as_num(ctx)?, pair[1].as_num(ctx)?));
        }
        let auto_closed = pts.len() >= 3
            && (pts[0].0 - pts.last().expect("non-empty").0)
                .hypot(pts[0].1 - pts.last().expect("non-empty").1)
                < 1e-6;
        let closed = explicit_closed.unwrap_or(auto_closed || pts.len() >= 3);
        if closed
            && pts.len() >= 3
            && (pts[0].0 - pts.last().expect("non-empty").0)
                .hypot(pts[0].1 - pts.last().expect("non-empty").1)
                < 1e-6
        {
            pts.pop();
        }
        Ok(ImprintCurve::Poly2D { pts, closed })
    } else {
        Err(format!(
            "{ctx}: expected (x, y) or (x, y, z) points, got tuple of length {first_len}"
        ))
    }
}

fn json_to_val(v: &serde_json::Value, ctx: &str) -> Result<Val, String> {
    match v {
        serde_json::Value::Null => Ok(Val::Num(0.0)),
        serde_json::Value::Bool(b) => Ok(Val::Bool(*b)),
        serde_json::Value::Number(n) => {
            let f = n
                .as_f64()
                .ok_or_else(|| format!("{ctx}: JSON number out of f64 range"))?;
            if !f.is_finite() {
                return Err(format!("{ctx}: non-finite JSON number"));
            }
            Ok(Val::Num(f))
        }
        serde_json::Value::String(s) => Ok(Val::Str(s.clone())),
        serde_json::Value::Array(arr) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                out.push(json_to_val(item, ctx)?);
            }
            Ok(Val::List(out))
        }
        serde_json::Value::Object(map) => {
            let mut out = Vec::with_capacity(map.len());
            for (k, val) in map {
                out.push(Val::List(vec![Val::Str(k.clone()), json_to_val(val, ctx)?]));
            }
            Ok(Val::List(out))
        }
    }
}

pub fn eval_pipe_typed(scene: &mut Scene, src: &str) -> Result<(), crate::LangError> {
    crate::eval_script_typed(scene, crate::Dialect::Pipe, src).map(|_| ())
}

pub(crate) fn eval_pipe_inner(scene: &mut Scene, src: &str) -> Result<(), crate::LangError> {
    let toks: Arc<[(Tok, usize)]> = Arc::from(tokenize(src).map_err(crate::LangError::Message)?);
    let mut vars = HashMap::new();
    for (k, &v) in scene.scalars() {
        vars.insert(k.clone(), Val::Num(v));
    }
    let initial_dir = scene.script_dir().map(std::path::Path::to_path_buf);
    let mut p = Parser {
        toks,
        pos: 0,
        depth: 0,
        stmts: 0,
        comp_steps: 0,
        join_bytes_left: MAX_JOIN_BYTES,
        macro_depth: 0,
        macro_calls: 0,
        current_dir: initial_dir,
        include_stack: Vec::new(),
        scene,
        axes: None,
        vars,
        locals: Vec::with_capacity(8),
        macros: Vec::new(),
        last_stmt_bare_selector: None,
        current_target: None,
        pending_group: None,
        pending_parent: None,
        pending_flex: None,
        bool_read_depth: 0,
        consumed_reads: Vec::new(),
        refined_reads: Vec::new(),
        invariant_err: None,
        defined_mats: HashMap::new(),
        warned_mats: Default::default(),
        missed_cut_lines: Vec::new(),
        baked_parts: Vec::new(),
        last_fresh_certs: None,
        pos_pool: Vec::with_capacity(4),
        kw_pool: Vec::new(),
    };
    p.run().map_err(|msg| {
        p.invariant_err
            .take()
            .unwrap_or(crate::LangError::Message(msg))
    })
}

/// `sweep(...)`: kept out of the big call `match` so its locals do not grow that frame.
#[inline(never)]
fn eval_sweep(
    pos: &[Val],
    kw: &KwArgs,
    ctx: &str,
    op_id: u32,
) -> Result<PolyMesh, String> {
    let prof = kw
        .get("profile")
        .or_else(|| pos.first())
        .ok_or(format!("{ctx}: missing 2D profile"))?
        .as_vec2_list(ctx)?;
    let path = kw
        .get("path")
        .or_else(|| pos.get(1))
        .ok_or(format!("{ctx}: missing 3D path"))?
        .as_vec3_list(ctx)?;
    let closed = kw
        .get("closed")
        .map(|v| v.as_bool(ctx))
        .transpose()?
        .unwrap_or(false);
    let scale_end = kw
        .get_any(&["scale_end", "taper"])
        .map(|v| v.as_num(ctx))
        .transpose()?;
    let scales = parse_opt_scales(kw.get("scales"), ctx)?;
    if scale_end.is_some() && scales.is_some() {
        return Err(format!(
            "{ctx}: pass either 'scales' or 'scale_end'/'taper', not both"
        ));
    }
    let scale_end = scale_end.unwrap_or(1.0);
    let cap = parse_sweep_cap(kw.get("cap"), ctx)?;
    let twist_deg = kw
        .get("twist")
        .or_else(|| kw.get("twist_deg"))
        .map(|v| v.as_num(ctx))
        .transpose()?
        .unwrap_or(0.0);
    let up = kw.get("up").map(|v| parse_dir_vec(v, ctx)).transpose()?;
    let roll = kw
        .get("roll")
        .map(|v| v.as_num(ctx))
        .transpose()?
        .unwrap_or(0.0);
    let frame = match kw.get("frame").map(|v| v.as_str(ctx)).transpose()? {
        None => None,
        Some("rmf") => Some(false),
        Some("up") => Some(true),
        Some(o) => return Err(format!("{ctx}: frame must be \"rmf\" or \"up\", got '{o}'")),
    };
    if frame == Some(true) && up.is_none() {
        return Err(format!("{ctx}: frame=\"up\" needs up=(x,y,z)"));
    }
    if let (Some(up), None) = (up, frame) {
        // `up` alone keeps the section upright along the whole path; a rolled profile is `roll`.
        let (s, c) = roll.to_radians().sin_cos();
        let prof: Vec<_> = prof.iter().map(|&(x, y)| (x * c - y * s, x * s + y * c)).collect();
        return schnapps_core::curves::make_sweep_advanced_ex(
            &prof,
            &path,
            scale_end,
            scales.as_deref(),
            twist_deg,
            closed,
            Some(up),
            cap,
            op_id,
        )
        .map_err(|e| {
            let tip = if e.contains("parallel to up") {
                "; frame=\"rmf\" aims only the start at up"
            } else {
                ""
            };
            format!("{ctx}: {e}{tip}")
        });
    }
    if (scale_end - 1.0).abs() > 1e-6
        || twist_deg.abs() > 1e-6
        || up.is_some()
        || roll != 0.0
        || scales.is_some()
        || cap != schnapps_core::curves::SweepCap::Flat
    {
        schnapps_core::curves::make_sweep_oriented(
            &prof,
            &path,
            scale_end,
            scales.as_deref(),
            twist_deg,
            closed,
            up,
            frame == Some(true),
            roll,
            cap,
            op_id,
        )
        .map_err(|e| format!("{ctx}: {e}"))
    } else {
        schnapps_core::primitives::make_sweep(&prof, &path, closed, op_id)
            .map_err(|e| format!("{ctx}: {e}"))
    }
}

/// `| conform(target, ...)`: out of the pipe-op `match` for the same reason. Returns the note.
#[inline(never)]
fn eval_conform(
    mesh: &PolyMesh,
    pos: &[Val],
    kw: &KwArgs,
    ctx: &str,
    op_name: &str,
    op_id: u32,
) -> Result<(PolyMesh, String), String> {
    let target = pos
        .first()
        .or_else(|| kw.get("target"))
        .ok_or(format!("{ctx}: missing target part"))?
        .as_mesh(ctx)?;
    let offset = kw
        .get("offset")
        .or_else(|| pos.get(1))
        .map(|v| v.as_num(ctx))
        .transpose()?
        .unwrap_or(0.0);
    let dir = kw.get("dir").map(|v| v.as_vec3(ctx)).transpose()?;
    let max_edge = kw
        .get("max_edge")
        .map(|v| v.as_num(ctx))
        .transpose()?
        .unwrap_or(0.0);
    if !(max_edge.is_finite() && max_edge >= 0.0) || !offset.is_finite() {
        return Err(format!("{ctx}: offset must be finite and max_edge >= 0"));
    }
    let tris_before = mesh_tris(mesh);
    let (out, st) =
        schnapps_core::spatial::conform_mesh(mesh, &target, dir, offset, max_edge, op_id)
            .map_err(|e| format!("{ctx}: {e}"))?;
    let note = format!(
        "{op_name}: {} verts moved (max {:.4}), tris {tris_before} -> {}{}",
        st.verts,
        st.max_move,
        mesh_tris(&out),
        if st.missed > 0 {
            format!(
                ", {} missed the target along dir (snapped to nearest)",
                st.missed
            )
        } else {
            String::new()
        }
    );
    Ok((out, note))
}

/// `deform("lattice", ...)`, with a note when long edges bow off a non-affine cage.
#[inline(never)]
fn eval_lattice(
    mesh: &PolyMesh,
    pos: &[Val],
    kw: &KwArgs,
    ctx: &str,
    lattice_edge: f64,
    op_id: u32,
) -> Result<(PolyMesh, Option<String>), String> {
    let pts = kw
        .get("corners")
        .or_else(|| pos.get(1))
        .ok_or(format!("{ctx}: deform('lattice') missing 8 corner points"))?
        .as_vec3_list(ctx)?;
    let corners: [Vec3; 8] = pts.try_into().map_err(|pts: Vec<Vec3>| {
        format!(
            "{ctx}: deform('lattice') requires exactly 8 corner points, got {}",
            pts.len()
        )
    })?;
    let (out, bow) = schnapps_core::deform::deform_lattice(mesh, &corners, lattice_edge, op_id)
        .map_err(|e| format!("{ctx}: {e}"))?;
    let diag = out.aabb().size().len().max(1e-9);
    let note = (bow > 0.01 * diag).then(|| {
        format!("deform(lattice): long edges bow up to {bow:.4} off the cage; add max_edge= to follow it")
    });
    Ok((out, note))
}

/// `blob(...)`: kept out of the big call `match` so its locals do not grow that frame.
#[inline(never)]
fn eval_blob(
    pos: &[Val],
    kw: &KwArgs,
    ctx: &str,
    op_id: u32,
) -> Result<PolyMesh, String> {
    let ctx = ctx.to_string();
    use schnapps_core::organic::{BlobParams, BlobPrim, Honey, Noise};
    let nums = |v: &Val| -> Result<Vec<f64>, String> {
        match v {
            Val::List(xs) => xs.iter().map(|x| x.as_num(&ctx)).collect(),
            Val::Num3(t) => Ok(t.to_vec()),
            _ => Err(format!("{ctx}: expected a tuple of numbers")),
        }
    };
    // A list of tuples, or one bare tuple.
    let tuples = |v: &Val| -> Result<Vec<Vec<f64>>, String> {
        match v {
            Val::List(xs) if xs.first().is_some_and(|x| matches!(x, Val::Num(_))) => {
                Ok(vec![nums(v)?])
            }
            Val::Num3(_) => Ok(vec![nums(v)?]),
            Val::List(xs) => xs.iter().map(nums).collect(),
            _ => Err(format!("{ctx}: expected [(...), ...]")),
        }
    };
    let v3 = |t: &[f64]| Vec3::new(t[0], t[1], t[2]);
    let items = kw
        .get("prims")
        .or_else(|| pos.first())
        .ok_or(format!("{ctx}: missing primitive list"))?;
    let prims = tuples(items)?
        .into_iter()
        .map(|t| match t.len() {
            4 => Ok(BlobPrim::Sphere { c: v3(&t), r: t[3] }),
            6 => Ok(BlobPrim::Ellipsoid { c: v3(&t), r: v3(&t[3..]) }),
            7 => Ok(BlobPrim::Capsule { a: v3(&t), b: v3(&t[3..]), ra: t[6], rb: t[6] }),
            8 => Ok(BlobPrim::Capsule { a: v3(&t), b: v3(&t[4..]), ra: t[3], rb: t[7] }),
            9 => Ok(BlobPrim::TurnedEllipsoid { c: v3(&t), r: v3(&t[3..]), rot: v3(&t[6..]) }),
            n => Err(format!("{ctx}: blob item with {n} numbers; use (x,y,z,r) sphere, (x,y,z,rx,ry,rz) ellipsoid, (x,y,z,rx,ry,rz,ax,ay,az) ellipsoid turned by degrees about x, y, z, (x0,y0,z0,x1,y1,z1,r) capsule or (x0,y0,z0,r0,x1,y1,z1,r1) thorn")),
        })
        .collect::<Result<Vec<_>, _>>()?;
    let opt = |k: &str| kw.get(k).map(|v| v.as_num(&ctx)).transpose();
    let seed = opt("seed")?.unwrap_or(0.0) as u32;
    let noise = match kw.get("noise") {
        Some(v) => {
            let t = nums(v)?;
            if t.len() < 2 {
                return Err(format!("{ctx}: noise=(amp, scale[, seed])"));
            }
            Some(Noise {
                amp: t[0],
                scale: t[1],
                seed: t.get(2).map_or(seed, |s| *s as u32),
            })
        }
        None => None,
    };
    let pits = match kw.get("pits") {
        Some(v) => tuples(v)?
            .into_iter()
            .map(|t| {
                if t.len() == 4 {
                    Ok((v3(&t), t[3]))
                } else {
                    Err(format!("{ctx}: pits=[(x,y,z,r), ...]"))
                }
            })
            .collect::<Result<Vec<_>, _>>()?,
        None => Vec::new(),
    };
    let honey = match kw.get("honey") {
        Some(v) => tuples(v)?
            .into_iter()
            .map(|t| {
                if t.len() == 6 {
                    Ok(Honey {
                        at: v3(&t),
                        r: t[3],
                        depth: t[4],
                        cell: t[5],
                    })
                } else {
                    Err(format!("{ctx}: honey=[(x,y,z,r,depth,cell), ...]"))
                }
            })
            .collect::<Result<Vec<_>, _>>()?,
        None => Vec::new(),
    };
    let body = kw
        .get("on")
        .map(|v| match v {
            Val::Mesh(m) => Ok(Arc::clone(m)),
            _ => Err(format!("{ctx}: on= takes a part or mesh")),
        })
        .transpose()?;
    let tris = opt("tris")?.map(|t| t.max(4.0) as usize);
    let params = BlobParams {
        prims,
        k: opt("k")?.unwrap_or(0.02),
        voxel: opt("res")?.or(opt("voxel")?).unwrap_or(0.0),
        tris,
        noise,
        pits,
        honey,
        seed,
        on: body.as_deref(),
        gap: opt("gap")?.unwrap_or(0.0),
    };
    schnapps_core::organic::blob_mesh(&params, op_id).map_err(|e| format!("{ctx}: {e}"))
}

/// `vcolor(by=...)` mask options.
#[inline(never)]
fn vcolor_mask(
    params: &mut schnapps_core::ops::VColorParams,
    bv: &Val,
    kw: &KwArgs,
    ctx: &str,
) -> Result<(), String> {
    let ctx = ctx.to_string();
    let num = |k: &str, d: f64| -> Result<f64, String> {
        kw.get(k)
            .map(|v| v.as_num(&ctx))
            .transpose()
            .map(|v| v.unwrap_or(d))
    };
    let (by, range) = match bv.as_str(&ctx)? {
        "noise" => (
            schnapps_core::ops::VcBy::Noise {
                scale: num("scale", 0.05)?,
                seed: num("seed", 0.0)? as u32,
            },
            (0.3, 0.7),
        ),
        "cavity" => (schnapps_core::ops::VcBy::Cavity, (0.5, 0.75)),
        "near" => (
            schnapps_core::ops::VcBy::Near {
                at: kw
                    .get("at")
                    .ok_or(format!("{ctx}: by=\"near\" needs at=(x,y,z)"))?
                    .as_vec3(&ctx)?,
                r: num("r", 0.1)?,
            },
            (0.0, 1.0),
        ),
        other => {
            return Err(format!(
                "{ctx}: by must be \"noise\", \"cavity\" or \"near\" (got '{other}')"
            ))
        }
    };
    params.by = Some(by);
    params.range = match kw.get("range") {
        Some(Val::List(r)) if r.len() == 2 => {
            (r[0].as_num(&ctx)? as f32, r[1].as_num(&ctx)? as f32)
        }
        Some(_) => return Err(format!("{ctx}: range must be (lo, hi)")),
        None => range,
    };
    params.colors = match kw.get("colors") {
        Some(Val::List(cs)) => cs
            .iter()
            .map(|c| c.as_rgba(&ctx))
            .collect::<Result<_, _>>()?,
        Some(_) => return Err(format!("{ctx}: colors must be a list [(r,g,b), ...]")),
        None => params.color.into_iter().collect(),
    };
    Ok(())
}

#[inline(never)]
fn nudge_op(
    mesh: &PolyMesh,
    pos: &[Val],
    kw: &KwArgs,
    ctx: &str,
    scene: &mut Scene,
) -> Result<PolyMesh, String> {
    let ctx = ctx.to_string();
    let region_v = kw.get("region").or_else(|| pos.first()).ok_or(format!(
        "{ctx}: missing region (box(..), \"mat:NAME\", facing(..), or a point (x,y,z) with r=)"
    ))?;
    let region = match region_v {
        Val::Num3(_) => {
            let r = kw
                .get("r")
                .map(|v| v.as_num(&ctx))
                .transpose()?
                .unwrap_or(1e-6);
            schnapps_core::deform::VertRegion::Near {
                at: region_v.as_vec3(&ctx)?,
                r,
            }
        }
        v => match FaceSelector::parse_simple(&v.as_selector(&ctx)?)
            .map_err(|e| format!("{ctx}: {e}"))?
        {
            FaceSelector::InBox { min, max } => {
                schnapps_core::deform::VertRegion::InBox { min, max }
            }
            other => schnapps_core::deform::VertRegion::Faces(other),
        },
    };
    let by = kw
        .get("by")
        .or_else(|| pos.get(1))
        .ok_or(format!("{ctx}: missing offset by=(dx,dy,dz)"))?
        .as_vec3(&ctx)?;
    let falloff = kw
        .get("falloff")
        .map(|v| v.as_num(&ctx))
        .transpose()?
        .unwrap_or(0.0);
    let smooth = match kw
        .get("curve")
        .map(|v| v.as_str(&ctx))
        .transpose()?
        .unwrap_or("smooth")
    {
        "smooth" => true,
        "linear" => false,
        c => {
            return Err(format!(
                "{ctx}: curve must be \"smooth\" or \"linear\", got '{c}'"
            ))
        }
    };
    let (out, moved) = schnapps_core::deform::move_verts(mesh, &region, by, falloff, smooth)
        .map_err(|e| format!("{ctx}: {e}"))?;
    scene.push_note(format!(
        "nudge: moved {moved} of {} vertices",
        mesh.verts.len()
    ));
    Ok(out)
}

#[inline(never)]
fn join_op(
    mesh: &PolyMesh,
    pos: &[Val],
    kw: &KwArgs,
    ctx: &str,
    strict: bool,
) -> Result<PolyMesh, String> {
    let operand = pos.first().or_else(|| kw.get("other")).ok_or_else(|| {
        format!("{ctx}: missing part(s) to join; write part | join([b, c]) or join(a, [b, c])")
    })?;
    let others = match operand {
        // A comprehension that made nothing adds nothing.
        Val::List(items) if items.is_empty() => return Ok(mesh.clone()),
        Val::List(items) => mesh_list(items.clone(), ctx)?,
        v => vec![v.as_mesh(ctx)?],
    };
    let weld = kw
        .get("weld")
        .map(|v| v.as_num(ctx))
        .transpose()?
        .unwrap_or(0.0);
    if !weld.is_finite() || weld < 0.0 {
        return Err(format!("{ctx}: weld must be >= 0"));
    }
    let out = schnapps_core::ops::join_meshes(mesh, &others, weld);
    if strict && weld > 0.0 {
        let solid = |m: &PolyMesh| schnapps_core::MeshInvariants::compute(m).is_valid_solid();
        if !solid(&out) && solid(mesh) && others.iter().all(solid) {
            let at = schnapps_core::boolean::diagnose_bad_edges(&out).unwrap_or_default();
            let at = at.split(']').next().unwrap_or_default();
            return Err(format!(
                "{ctx}: weld={weld} merges vertices of parts whose touching faces do not match one to one, \
                 and leaves an open or non-manifold mesh {at}]. Drop weld= (the parts are then fused where they touch), \
                 or sink one part into the other by a small overlap and use | add(...)"
            ));
        }
    }
    Ok(out)
}
#[cfg(test)]
mod p30_tests {
    use super::*;

    #[test]
    fn byte_tokenizer_utf8_strings_and_lexical_macro_locals_shadow_cleanly() {
        // Multi-byte UTF-8 inside string literal, leading-dot float, scientific notation,
        // nested macro + list comprehension lexical shadowing without mutating outer vars.
        let src = r#"
x = 100
def inner(x) = x + .5 + 1e-1
def outer(x, k=2) = [inner(x + i) for i in range(k)]
res = outer(10, k=3)
a = box(1, 2, 3) | mat("café_αβγ", color=(0.5, 0.5, 0.5), metallic=0.2) | move(x, 0, 0)
"#;
        let mut sc = Scene::new();
        eval_pipe_typed(&mut sc, src).expect("script must succeed");
        assert_eq!(sc.scalars().get("x"), Some(&100.0));
        let bb = sc.get_part("a").unwrap().aabb();
        assert!((bb.center().x - 100.0).abs() < 1e-9);
        assert_eq!(sc.get_part("a").unwrap().materials[0].name, "café_αβγ");

        // Duplicate keyword argument must still be rejected cleanly by KwArgs.
        let mut sc2 = Scene::new();
        let err = eval_pipe_typed(
            &mut sc2,
            "a = box(1, 1, 1) | mat(\"m\", metallic=0.1, metallic=0.2)",
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("duplicate keyword argument 'metallic'"),
            "got: {err}"
        );

        // Unexpected non-ASCII token outside string reports the decoded char.
        let err_utf8 = tokenize("x = 1 § 2").unwrap_err();
        assert!(
            err_utf8.contains("unexpected character '§'"),
            "got: {err_utf8}"
        );
    }

    #[test]
    fn cyl_fast_path_scalar_to_mesh_shadowing_and_pos_pool_recycling() {
        let src = r#"
x = 5
x = box(2, 2, 2)
y = x | move(3, 0, 0)
c1 = cyl(1.5, 4) | move(0, 5, 0)
c2 = cylinder(1.0, 3.0, 16)
def pair(r, h, dx) = cyl(r, h, 12) | move(dx, 0, 0)
p1 = pair(0.5, 2.0, -4.0)
p2 = pair(0.6, 2.5, -8.0)
_tmp = box(1, 1, 1)
c_dist = clearance(x, y)
sec = section(c2, 0)
"#;
        let mut sc = Scene::new();
        let obs = crate::eval_script_typed(&mut sc, crate::Dialect::Pipe, src)
            .expect("script must succeed");
        assert!(sc.has_part("x"));
        assert!(sc.has_part("y"));
        assert!(sc.has_part("c1"));
        assert!(sc.has_part("c2"));
        assert!(sc.has_part("p1"));
        assert!(sc.has_part("p2"));
        assert!(!sc.has_part("_tmp"));
        // Clearance between x ([-1,1]) and y ([2,4]) is 1.0, and arg names "x"/"y" were captured.
        assert!((sc.scalars().get("c_dist").copied().unwrap() - 1.0).abs() < 1e-6);
        assert!(obs.text.contains("clearance(x, y)"), "obs: {}", obs.text);
        assert!(obs.text.contains("section(c2,"), "obs: {}", obs.text);

        // Invalid cyl dimensions still hit full validation error path cleanly.
        let mut sc_err = Scene::new();
        assert!(eval_pipe_typed(&mut sc_err, "bad = cyl(-1, 2)").is_err());

        // Fast `cyl(..., segs=N)` + `mat(...)` + `make_*_raw` deferred stamping preserves certificates
        // on committed parts, local `_` bindings, and boolean operands, while rejecting bad kwargs.
        let src_fast = r#"
def peg(r, h) = cyl(r, h, segs=16) | mat("brass", color=(0.8, 0.65, 0.3), metallic=0.85, roughness=0.3)
p0 = peg(2.0, 6.0) | move(10, 0, 3)
b0 = box(4, 4, 4) | mat("alu", color=(0.7, 0.7, 0.75), alpha=0.8) | move(-6, 0, 2)
_loc = box(2, 2, 2) | mat("tmp") | move(0, 0, 1)
c0 = box(6, 6, 2) | cut(cyl(1, 4, segs=16) | mat("cut"))
"#;
        let mut sc_fast = Scene::new();
        eval_pipe_typed(&mut sc_fast, src_fast).expect("fast mat/cyl pipeline must succeed");
        for part in ["p0", "b0", "c0"] {
            let m = sc_fast.get_part(part).unwrap();
            assert!(
                m.manifold_certified(),
                "{part} should be manifold-certified"
            );
            assert!(
                m.self_intersection_certified(),
                "{part} should be si-certified"
            );
        }
        assert!((sc_fast.get_part("b0").unwrap().materials[0].color[3] - 0.8).abs() < 1e-6);
        let mut sc_bad_kw = Scene::new();
        let err_kw = eval_pipe_typed(&mut sc_bad_kw, "x = box(1, 1, 1) | mat(\"m\", bogus=1)")
            .unwrap_err()
            .to_string();
        assert!(
            err_kw.contains("unknown keyword argument 'bogus'"),
            "got: {err_kw}"
        );

        // Inline `Val::Num3` matches 3-number `Val::List` across len/sum/concat/comp/move/pivot/color.
        let src_num3 = r#"
t3 = (1, 2, 3)
n_len = len(t3)
n_sum = sum(t3)
n_cat = len(t3 + (4, 5, 6))
n_comp = sum([v * 2 for v in t3])
m3 = box(2, 2, 2) | move(t3) | pivot(t3) | mat("c", color=(0.2, 0.4, 0.6))
"#;
        let mut sc_n3 = Scene::new();
        eval_pipe_typed(&mut sc_n3, src_num3).expect("Val::Num3 parity script must succeed");
        assert_eq!(sc_n3.scalars().get("n_len").copied(), Some(3.0));
        assert_eq!(sc_n3.scalars().get("n_sum").copied(), Some(6.0));
        assert_eq!(sc_n3.scalars().get("n_cat").copied(), Some(6.0));
        assert_eq!(sc_n3.scalars().get("n_comp").copied(), Some(12.0));
        assert!(sc_n3.has_part("m3"));
    }
}
