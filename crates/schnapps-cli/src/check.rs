//! `schnapps check`: eval + export + tris/budget + lint + bbox + reference IoU in one compact text report.

use schnapps_core::check::{check, parse_budget, parse_target, CheckOptions};
use schnapps_core::look::LookOptions;
use schnapps_core::Scene;
use schnapps_lang::{eval_script_typed, Dialect};
use std::path::{Path, PathBuf};

pub const USAGE: &str = "[--ref SHEET.png [--ref-crop X,Y,W,H[;...]] [--view V[;...]] [--align auto|bbox|calib] [--calib FILE] [--thresh N] [--no-fill-holes]] \
[--budget \"Head=3000,A+B=2500\" | --budget-file FILE] [--target-tris MIN-MAX] [--hide \"A,B*\"] [-o|--out OUT.glb] [--render PNG] [--no-strict] <file.schnapps>";

#[derive(Debug)]
pub struct CheckArgs {
    pub opts: CheckOptions,
    pub file: String,
    pub render: Option<PathBuf>,
    /// Refuse what `eval` refuses.
    pub strict: bool,
}

pub fn parse(args: &[String]) -> Result<CheckArgs, String> {
    let args = crate::look::split_values(args);
    let (mut look, mut file, mut render) = (LookOptions::default(), None, None);
    let mut opts = CheckOptions::default();
    let mut strict = true;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--no-strict" => strict = false,
            "--no-fill-holes" => look.set("fill_holes", "false")?,
            "--ref" | "--ref-crop" | "--view" | "--align" | "--calib" | "--thresh" | "--budget" | "--budget-file" | "--target-tris" | "-o" | "--out"
            | "--render" | "--hide" => {
                let v = args.get(i + 1).ok_or_else(|| format!("{a} requires a value"))?;
                match a {
                    "--budget" => opts.budget.extend(parse_budget(v)?),
                    "--budget-file" => opts.budget.extend(parse_budget(&std::fs::read_to_string(v).map_err(|e| format!("cannot read '{v}': {e}"))?)?),
                    "--target-tris" => opts.target = Some(parse_target(v)?),
                    "-o" | "--out" => opts.out = Some(PathBuf::from(v)),
                    "--render" => render = Some(PathBuf::from(v)),
                    "--hide" => opts.hide.extend(v.split([',', ';']).map(str::trim).filter(|n| !n.is_empty()).map(String::from)),
                    _ => look.set(&a[2..].replace('-', "_"), v)?,
                }
                i += 1;
            }
            _ if a.starts_with('-') && a.len() > 1 => return Err(format!("unknown option '{a}'")),
            _ if file.is_some() => return Err(format!("unexpected extra input file '{a}'")),
            _ => file = Some(a.to_string()),
        }
        i += 1;
    }
    if look.reference.is_some() {
        opts.look = Some(look);
    } else if !look.crops.is_empty() {
        return Err("--ref-crop needs --ref".into());
    }
    opts.render = render.is_some();
    Ok(CheckArgs { opts, file: file.ok_or("missing input file")?, render, strict })
}

/// `Err` = eval, export or reference failure (exit 1).
pub fn run(args: &[String]) -> Result<String, String> {
    let CheckArgs { opts, file, render, strict } = parse(args)?;
    let src = std::fs::read_to_string(&file).map_err(|e| format!("cannot read '{file}': {e}"))?;
    let mut scene = Scene::new();
    scene.strict_manifold = strict;
    scene.set_script_dir(Path::new(&file).parent().filter(|d| !d.as_os_str().is_empty()).map(Path::to_path_buf));
    let obs = eval_script_typed(&mut scene, Dialect::Pipe, &src).map_err(|e| e.to_string())?;
    let res = check(&scene, Some(&obs), &opts)?;
    let mut text = res.text;
    if let (Some(path), Some(png)) = (render, res.png) {
        std::fs::write(&path, png).map_err(|e| format!("write {}: {e}", path.display()))?;
        text.push_str(&format!("\nwrote {}", path.display()));
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn parses_the_documented_form() {
        let a = parse(&s(&["m.schnapps", "--ref", "r.png", "--ref-crop", "1,2,3,4;5,6,7,8", "--view", "left;back", "--budget", "Head=3000,A+B=20", "--target-tris", "100-200", "-o", "m.glb"])).unwrap();
        let look = a.opts.look.as_ref().unwrap();
        assert_eq!((look.views.len(), look.crops.len()), (2, 2));
        assert_eq!(a.opts.budget.len(), 2);
        assert_eq!(a.opts.target, Some((100, 200)));
        assert_eq!(a.opts.out, Some(PathBuf::from("m.glb")));
        assert!(!a.opts.render && a.render.is_none());
        assert_eq!(parse(&s(&["m.schnapps", "--hide", "A, B"])).unwrap().opts.hide, ["A", "B"]);
        let eq = parse(&s(&["m.schnapps", "--ref=r.png", "--view=-20,8", "--budget=A=20"])).unwrap().opts;
        assert_eq!((eq.look.unwrap().views, eq.budget.len()), (vec!["-20,8".to_string()], 1));
        assert!(parse(&s(&["m.schnapps", "--ref-crop", "1,2,3,4"])).unwrap_err().contains("needs --ref"));
        assert!(parse(&s(&["m.schnapps", "--critique"])).unwrap_err().contains("unknown option"));
        assert!(parse(&s(&["--target-tris", "x", "m.schnapps"])).is_err());
        assert!(parse(&s(&[])).unwrap_err().contains("missing input"));
    }

    #[test]
    fn eval_error_is_an_error() {
        let dir = std::env::temp_dir().join(format!("schnapps-check-cli-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("bad.schnapps");
        std::fs::write(&f, "a = box(1,1,1)\nb = nosuch(2)\n").unwrap();
        assert!(run(&s(&[f.to_str().unwrap()])).is_err());
        std::fs::write(&f, "a = box(1,1,1)\n").unwrap();
        let out = dir.join("a.glb");
        let t = run(&s(&[f.to_str().unwrap(), "-o", out.to_str().unwrap()])).unwrap();
        assert!(out.exists() && t.contains("all watertight") && t.contains("tris 12"), "{t}");
        // What strict eval refuses, check refuses too.
        std::fs::write(&f, "a = box(1,1,1) | array(2, (0.5,0,0), union=false)\n").unwrap();
        let err = run(&s(&[f.to_str().unwrap()])).unwrap_err();
        assert!(err.contains("invariant violation"), "{err}");
        assert!(run(&s(&[f.to_str().unwrap(), "--no-strict"])).is_ok());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
