//! `schnapps look`: the MCP `look` tool on the command line — one PNG of the model, optionally
//! next to a reference crop with a silhouette overlay and IoU. With `--video` / `--frames`, an
//! `anim()` clip seen by a held or orbiting camera.

use schnapps_core::look::{look, look_tiles, look_video, Canvas, LookOptions, Tile};
use schnapps_core::Scene;
use schnapps_lang::{eval_script, Dialect};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

pub const USAGE: &str = "[--view 34|front|back|left|right|top|iso|AZ,EL[;...]|sheet] [--sheet \"34,left,front\"|parts] \
[--part NAME [--isolate]] [--hide \"A,B*\"] [--colliders] [--cols N] [--tile PX] [--zoom F] [--size PX] [--ortho|--persp] [--focus A,B] [--highlight A,B] [--wire] [--labels] \
[--grid] [--no-ref] [--no-tex] [--no-outline] [--no-ao] [--ref SHEET.png [--ref-crop X,Y,W,H[;...]] [--calib FILE] [--save-calib] [--align auto|bbox|calib|fit] \
[--compare full|overlay] [--thresh N] [--no-fill-holes]] \
[[--anim EARLIER --time SEC ...] --anim CLIP [--time SEC | [--video OUT.mp4] [--frames DIR] [--fps N] [--orbit DEG]]] [--out|-o PNG] <file.schnapps|.glb> [more files: one tile each]";

#[derive(Debug)]
pub struct LookArgs {
    pub opts: LookOptions,
    pub file: String,
    /// More models for the same picture.
    pub more: Vec<String>,
    pub out: PathBuf,
    /// The whole clip instead of one PNG.
    pub movie: Option<Movie>,
}

#[derive(Debug, PartialEq)]
pub struct Movie {
    /// Encoded by an external `ffmpeg`; the extension picks the format.
    pub video: Option<PathBuf>,
    /// Folder for numbered PNG frames.
    pub frames: Option<PathBuf>,
    pub fps: f64,
    /// Degrees the camera turns around the model over the clip.
    pub orbit: f64,
}

/// `--view=-20,8` becomes `--view -20,8`.
pub fn split_values(args: &[String]) -> Vec<String> {
    let split = |a: &String| match a.split_once('=') {
        Some((k, v)) if k.starts_with("--") => vec![k.to_string(), v.to_string()],
        _ => vec![a.clone()],
    };
    args.iter().flat_map(split).collect()
}

/// `--ref-crop V` sets option `ref_crop`; `--save-calib` and `--no-fill-holes` take no value.
pub fn parse(args: &[String]) -> Result<LookArgs, String> {
    let args = split_values(args);
    let mut opts = LookOptions::default();
    let (mut file, mut out, mut more) = (None, None, Vec::new());
    let (mut video, mut frames, mut fps, mut orbit) = (None, None, None, None);
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--save-calib" => opts.set("save_calib", "true")?,
            "--no-fill-holes" => opts.set("fill_holes", "false")?,
            "--isolate" => opts.set("isolate", "true")?,
            "--ortho" => opts.set("ortho", "true")?,
            "--persp" => opts.set("ortho", "false")?,
            "--wire" => opts.set("wire", "true")?,
            "--colliders" => opts.set("colliders", "true")?,
            "--labels" => opts.set("labels", "true")?,
            "--grid" => opts.set("grid", "true")?,
            "--no-ref" => opts.set("no_ref", "true")?,
            "--no-tex" => opts.set("no_tex", "true")?,
            "--no-outline" => opts.set("outline", "false")?,
            "--no-ao" => opts.set("ao", "false")?,
            "--out" | "-o" | "--view" | "--part" | "--zoom" | "--size" | "--ref" | "--ref-crop" | "--calib" | "--align"
            | "--compare" | "--thresh" | "--sheet" | "--focus" | "--highlight" | "--hide" | "--cols" | "--bg" | "--tile" | "--anim" | "--time"
            | "--video" | "--frames" | "--fps" | "--orbit" => {
                let v = args.get(i + 1).ok_or_else(|| format!("{a} requires a value"))?;
                let num = || v.parse::<f64>().map_err(|_| format!("{a} must be a number, got '{v}'"));
                match a {
                    "--out" | "-o" => out = Some(PathBuf::from(v)),
                    "--video" => video = Some(PathBuf::from(v)),
                    "--frames" => frames = Some(PathBuf::from(v)),
                    "--fps" => fps = Some(num()?),
                    "--orbit" => orbit = Some(num()?),
                    _ => opts.set(&a[2..].replace('-', "_"), v)?,
                }
                i += 1;
            }
            _ if a.starts_with('-') && a.len() > 1 => return Err(format!("unknown option '{a}'")),
            _ if file.is_some() => more.push(a.to_string()),
            _ => file = Some(a.to_string()),
        }
        i += 1;
    }
    let file = file.ok_or("missing input file")?;
    let movie = if video.is_some() || frames.is_some() {
        if out.is_some() {
            return Err("--out is for one picture; --video and --frames name their own output".into());
        }
        Some(Movie { video, frames, fps: fps.unwrap_or(30.0), orbit: orbit.unwrap_or(0.0) })
    } else if fps.is_some() || orbit.is_some() {
        return Err("--fps and --orbit need --video OUT.mp4 or --frames DIR".into());
    } else {
        None
    };
    let out = out.unwrap_or_else(|| {
        let p = Path::new(&file);
        p.with_file_name(format!("{}_look.png", p.file_stem().and_then(|s| s.to_str()).unwrap_or("model")))
    });
    if movie.is_some() && !more.is_empty() {
        return Err(format!("--video and --frames film one file, got also '{}'", more[0]));
    }
    Ok(LookArgs { opts, file, more, out, movie })
}

pub fn run(args: &[String]) -> Result<String, String> {
    let LookArgs { opts, file, more, out, movie } = parse(args)?;
    let scene = eval_file(&file)?;
    if let Some(m) = movie {
        return film(&scene, &opts, &m);
    }
    let res = if more.is_empty() {
        look(&scene, &opts)?
    } else {
        let mut models = vec![(&file, scene)];
        for f in &more {
            models.push((f, eval_file(f).map_err(|e| format!("{f}: {e}"))?));
        }
        let label = |f: &String| Path::new(f).file_stem().map_or_else(|| f.clone(), |s| s.to_string_lossy().into_owned());
        let tiles: Vec<Tile> = models.iter().map(|(f, scene)| Tile { label: label(f), scene, hide: Vec::new() }).collect();
        look_tiles(&tiles, &opts)?
    };
    std::fs::write(&out, &res.png).map_err(|e| format!("write {}: {e}", out.display()))?;
    Ok(format!("{}\nwrote {}", res.text, out.display()))
}

fn eval_file(file: &str) -> Result<Scene, String> {
    let src = crate::read_script(file)?;
    let mut scene = Scene::new();
    // Relative load()/texture= paths resolve next to the script, as in `schnapps eval`.
    scene.set_script_dir(Path::new(file).parent().filter(|d| !d.as_os_str().is_empty()).map(Path::to_path_buf));
    eval_script(&mut scene, Dialect::Pipe, &src)?;
    Ok(scene)
}

/// Write the clip as a video, as numbered PNG frames, or both.
fn film(scene: &Scene, opts: &LookOptions, m: &Movie) -> Result<String, String> {
    if let Some(dir) = &m.frames {
        std::fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    }
    let mut encoder: Option<Child> = None;
    let mut n = 0;
    let drawn = look_video(scene, opts, m.fps, m.orbit, |frame| {
        n += 1;
        if let Some(dir) = &m.frames {
            let path = dir.join(format!("frame_{n:04}.png"));
            std::fs::write(&path, frame.png()).map_err(|e| format!("write {}: {e}", path.display()))?;
        }
        if let Some(out) = &m.video {
            // The frame size is known only now.
            let child = match &mut encoder {
                Some(c) => c,
                None => encoder.insert(start_ffmpeg(frame, m.fps, out)?),
            };
            let pipe = child.stdin.as_mut().ok_or("ffmpeg has no input pipe")?;
            pipe.write_all(&frame.rgb).map_err(|e| format!("ffmpeg stopped reading: {e}"))?;
        }
        Ok(())
    });
    // Close ffmpeg first: when it failed, its own message says why the pipe broke.
    if let Some(child) = encoder {
        let done = child.wait_with_output().map_err(|e| format!("ffmpeg: {e}"))?;
        if !done.status.success() {
            return Err(format!("ffmpeg failed: {}", String::from_utf8_lossy(&done.stderr).trim()));
        }
    }
    let mut text = drawn?;
    if let Some(dir) = &m.frames {
        text.push_str(&format!("\nwrote {}/frame_0001.png .. frame_{n:04}.png", dir.display()));
    }
    if let Some(out) = &m.video {
        text.push_str(&format!("\nwrote {}", out.display()));
    }
    Ok(text)
}

fn start_ffmpeg(frame: &Canvas, fps: f64, out: &Path) -> Result<Child, String> {
    Command::new("ffmpeg")
        .args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"])
        .args(["-s", &format!("{}x{}", frame.w, frame.h), "-r", &fps.to_string(), "-i", "-"])
        // Players want yuv420p, which needs even sides.
        .args(["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p"])
        .arg(out)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => "--video needs the ffmpeg program, which was not found; install it, or write PNG frames with --frames DIR".to_string(),
            _ => format!("cannot start ffmpeg: {e}"),
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn parses_the_documented_form() {
        let a = parse(&s(&["m/gun.schnapps", "--view", "left", "--ref", "sheet.png", "--ref-crop", "30,637,463,243", "--no-fill-holes", "--save-calib"])).unwrap();
        assert_eq!(a.file, "m/gun.schnapps");
        assert_eq!(a.out, PathBuf::from("m/gun_look.png"));
        assert_eq!(a.opts.views, ["left"]);
        assert_eq!(a.opts.crops, [[30, 637, 463, 243]]);
        assert!(a.opts.save_calib && !a.opts.fill_holes);
        let b = parse(&s(&["-o", "x.png", "--view", "-30,20;top", "f.schnapps"])).unwrap();
        assert_eq!((b.out, b.opts.views), (PathBuf::from("x.png"), vec!["-30,20".to_string(), "top".to_string()]));
        assert!(parse(&s(&["f.schnapps", "--camera", "c.json"])).unwrap_err().contains("unknown option"));
        assert!(parse(&s(&["f.schnapps", "--view"])).is_err());
        assert!(parse(&s(&["--view", "left"])).unwrap_err().contains("missing input"));
        let c = parse(&s(&["f.schnapps", "--part", "Arm", "--isolate", "--wire", "--no-ref", "--highlight", "A,B", "--view", "sheet"])).unwrap();
        assert!(c.opts.isolate && c.opts.render.wireframe && !c.opts.render.refs);
        assert_eq!(c.opts.render.highlight, ["A", "B"]);
    }

    #[test]
    fn clip_options() {
        let a = parse(&s(&["f.schnapps", "--anim", "open", "--time", "0.4"])).unwrap();
        assert_eq!((a.opts.anim.as_deref(), a.opts.time, a.movie), (Some("open"), Some(0.4), None));
        let a = parse(&s(&["f.schnapps", "--anim", "open", "--time", "0.4", "--anim", "press", "--video", "o.mp4"])).unwrap();
        assert_eq!((a.opts.anim.as_deref(), a.opts.time, a.opts.before), (Some("press"), None, vec![("open".to_string(), 0.4)]));
        let b = parse(&s(&["f.schnapps", "--anim", "open", "--video", "o.mp4", "--orbit", "-40"])).unwrap();
        assert_eq!(b.movie, Some(Movie { video: Some("o.mp4".into()), frames: None, fps: 30.0, orbit: -40.0 }));
        assert!(parse(&s(&["f.schnapps", "--anim", "open", "--orbit", "40"])).unwrap_err().contains("need --video"));
        assert!(parse(&s(&["f.schnapps", "--anim", "open", "--video", "o.mp4", "-o", "x.png"])).unwrap_err().contains("--out is for one picture"));
        assert!(parse(&s(&["f.schnapps", "--frames", "d", "--fps", "x"])).unwrap_err().contains("must be a number"));
    }

    #[test]
    fn frames_go_to_a_folder() {
        let dir = std::env::temp_dir().join(format!("schnapps-look-frames-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("a.schnapps");
        std::fs::write(&f, "Lid = box(1,1,0.1) | pivot((0,0.5,0))\nanim(\"open\") | turn(\"Lid\", x, [(0,0),(0.2,90)])\n").unwrap();
        let out = dir.join("frames");
        let t = run(&s(&[f.to_str().unwrap(), "--anim", "open", "--frames", out.to_str().unwrap(), "--fps", "10", "--size", "64"])).unwrap();
        assert!(t.contains("3 frames of 64x86 at 10 fps"), "{t}");
        assert_eq!(std::fs::read_dir(&out).unwrap().count(), 3);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
