//! `schnapps look`: the MCP `look` tool on the command line — one PNG of the model, optionally
//! next to a reference crop with a silhouette overlay and IoU.

use schnapps_core::look::{look, LookOptions};
use schnapps_core::Scene;
use schnapps_lang::{eval_script, Dialect};
use std::path::{Path, PathBuf};

pub const USAGE: &str = "[--view 34|front|back|left|right|top|iso|AZ,EL[;...]|sheet] [--sheet \"34,left,front\"] \
[--part NAME [--isolate]] [--hide A,B] [--cols N] [--tile PX] [--zoom F] [--size PX] [--ortho|--persp] [--focus A,B] [--highlight A,B] [--wire] [--labels] \
[--grid] [--no-ref] [--no-tex] [--no-outline] [--no-ao] [--ref SHEET.png [--ref-crop X,Y,W,H[;...]] [--calib FILE] [--save-calib] [--align auto|bbox|calib] \
[--compare full|overlay] [--thresh N] [--no-fill-holes]] [--out|-o PNG] <file.schnapps>";

#[derive(Debug)]
pub struct LookArgs {
    pub opts: LookOptions,
    pub file: String,
    pub out: PathBuf,
}

/// `--ref-crop V` sets option `ref_crop`; `--save-calib` and `--no-fill-holes` take no value.
pub fn parse(args: &[String]) -> Result<LookArgs, String> {
    let mut opts = LookOptions::default();
    let (mut file, mut out) = (None, None);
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
            "--labels" => opts.set("labels", "true")?,
            "--grid" => opts.set("grid", "true")?,
            "--no-ref" => opts.set("no_ref", "true")?,
            "--no-tex" => opts.set("no_tex", "true")?,
            "--no-outline" => opts.set("outline", "false")?,
            "--no-ao" => opts.set("ao", "false")?,
            "--out" | "-o" | "--view" | "--part" | "--zoom" | "--size" | "--ref" | "--ref-crop" | "--calib" | "--align"
            | "--compare" | "--thresh" | "--sheet" | "--focus" | "--highlight" | "--hide" | "--cols" | "--tile" => {
                let v = args.get(i + 1).ok_or_else(|| format!("{a} requires a value"))?;
                if matches!(a, "--out" | "-o") {
                    out = Some(PathBuf::from(v));
                } else {
                    opts.set(&a[2..].replace('-', "_"), v)?;
                }
                i += 1;
            }
            _ if a.starts_with('-') && a.len() > 1 => return Err(format!("unknown option '{a}'")),
            _ if file.is_some() => return Err(format!("unexpected extra input file '{a}'")),
            _ => file = Some(a.to_string()),
        }
        i += 1;
    }
    let file = file.ok_or("missing input file")?;
    let out = out.unwrap_or_else(|| {
        let p = Path::new(&file);
        p.with_file_name(format!("{}_look.png", p.file_stem().and_then(|s| s.to_str()).unwrap_or("model")))
    });
    Ok(LookArgs { opts, file, out })
}

pub fn run(args: &[String]) -> Result<String, String> {
    let LookArgs { opts, file, out } = parse(args)?;
    let src = std::fs::read_to_string(&file).map_err(|e| format!("cannot read '{file}': {e}"))?;
    let mut scene = Scene::new();
    // Relative load()/texture= paths resolve next to the script, as in `schnapps eval`.
    scene.script_dir = Path::new(&file).parent().filter(|d| !d.as_os_str().is_empty()).map(Path::to_path_buf);
    eval_script(&mut scene, Dialect::Pipe, &src)?;
    let res = look(&scene, &opts)?;
    std::fs::write(&out, &res.png).map_err(|e| format!("write {}: {e}", out.display()))?;
    Ok(format!("{}\nwrote {}", res.text, out.display()))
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
}
