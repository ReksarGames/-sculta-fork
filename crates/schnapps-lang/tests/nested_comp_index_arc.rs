//! Nested list comprehensions, postfix `[i]` indexing and `arc()` point lists.
use schnapps_core::Scene;
use schnapps_lang::{eval_script, Dialect};

fn eval_ok(script: &str) -> Scene {
    let mut s = Scene::new();
    s.strict_manifold = true;
    let obs = eval_script(&mut s, Dialect::Pipe, script)
        .unwrap_or_else(|e| panic!("script failed:\n{script}\nerr: {e}"));
    assert!(obs.ok, "expected ok observation, got: {}", obs.text);
    s
}

fn eval_err(script: &str) -> String {
    let mut s = Scene::new();
    eval_script(&mut s, Dialect::Pipe, script).expect_err(script)
}

fn scalar(s: &Scene, name: &str) -> f64 {
    s.get_scalar(name).unwrap_or_else(|| panic!("no scalar '{name}'"))
}

#[test]
fn nested_comprehension_runs_outer_first_and_sees_outer_vars() {
    let s = eval_ok(
        r#"
n = len([i * 10 + j for i in range(3) for j in range(2)])
first = [i * 10 + j for i in range(3) for j in range(2)][1]
last = [i * 10 + j for i in range(3) for j in range(2)][-1]
tri = len([j for i in range(4) for j in range(i)])
pairs = [(1, 2), (3, 4)]
t = sum([x * z + k for (x, z) in pairs for k in range(0, 9, 4)])
i = 7
grid = union([box(0.5, 0.5, 0.5, at=(i, j, 0)) for i in range(2) for j in range(3)])
"#,
    );
    assert_eq!(scalar(&s, "n"), 6.0);
    assert_eq!(scalar(&s, "first"), 1.0);
    assert_eq!(scalar(&s, "last"), 21.0);
    assert_eq!(scalar(&s, "tri"), 6.0); // 0+1+2+3
    // (2 + 12) * 3 + (0 + 4 + 8) * 2
    assert_eq!(scalar(&s, "t"), 66.0);
    // loop variables are restored afterwards
    assert_eq!(scalar(&s, "i"), 7.0);
    let sz = s.get_part("grid").unwrap().aabb().size();
    assert!((sz.x - 1.5).abs() < 1e-9 && (sz.y - 2.5).abs() < 1e-9, "{sz:?}");
}

#[test]
fn nested_comprehension_errors_and_limits() {
    let e = eval_err("n = len([i for i in range(3) 5])");
    assert!(e.contains("expected ']' or another 'for'"), "{e}");
    let e = eval_err("n = len([i + j for i in range(100) for j in range(100)])");
    assert!(e.contains("total list comprehension iterations exceed limit"), "{e}");
    // an empty outer loop never touches the inner clause
    let s = eval_ok("n = len([i for i in [] for j in range(3)])");
    assert_eq!(scalar(&s, "n"), 0.0);
}

#[test]
fn postfix_indexing_on_lists_tuples_and_def_params() {
    let s = eval_ok(
        r#"
xs = [5, 6, 7]
a = xs[0] + xs[-1]
p = (1, 2, 3)
b = p[1] * 10 + (4, 5)[1]
c = [[1, 2], [3, 4]][1][0]
d = -xs[1]
def f(q=(0, 0, 3)) = box(1, 1, 1) | move(q[0], q[1], q[2])
part = f()
moved = f((2, 0, 0))
lst = len([xs[k] for k in range(3)])
"#,
    );
    assert_eq!(scalar(&s, "a"), 12.0);
    assert_eq!(scalar(&s, "b"), 25.0);
    assert_eq!(scalar(&s, "c"), 3.0);
    assert_eq!(scalar(&s, "d"), -6.0);
    assert_eq!(scalar(&s, "lst"), 3.0);
    assert!((s.get_part("part").unwrap().aabb().center().z - 3.0).abs() < 1e-9);
    assert!((s.get_part("moved").unwrap().aabb().center().x - 2.0).abs() < 1e-9);
}

#[test]
fn postfix_indexing_errors() {
    let e = eval_err("xs = [1, 2]\na = xs[2]");
    assert!(e.contains("index 2 out of range for list of length 2"), "{e}");
    let e = eval_err("xs = [1, 2]\na = xs[-3]");
    assert!(e.contains("out of range"), "{e}");
    let e = eval_err("n = 4\na = n[0]");
    assert!(e.contains("not indexable"), "{e}");
    let e = eval_err("xs = [1, 2]\na = xs[0.5]");
    assert!(e.contains("whole number"), "{e}");
}

#[test]
fn arc_points_feed_extrude2d_and_tube() {
    let s = eval_ok(
        r#"
n = len(arc(0, 0, 1, 0, 90))
n4 = len(arc(0, 0, 1, 0, 180, segs=4))
x_end = arc(0, 0, 2, 0, 90)[-1][1]
x_mid = arc(1, 0, 1, 0, 180, 2)[1][0]
slot = extrude2d([(-1, -1)] + arc(1, 0, 1, -90, 90) + [(-1, 1)], 0, 0.5)
pipe_arc = tube(arc(0, 0, 1, 0, 90, z=0.5), r=0.1)
"#,
    );
    assert_eq!(scalar(&s, "n"), 17.0);
    assert_eq!(scalar(&s, "n4"), 5.0);
    assert!((scalar(&s, "x_end") - 2.0).abs() < 1e-9);
    assert!((scalar(&s, "x_mid") - 1.0).abs() < 1e-9);
    let bb = s.get_part("slot").unwrap().aabb();
    assert!((bb.max.x - 2.0).abs() < 1e-9 && (bb.min.y + 1.0).abs() < 1e-9, "{bb:?}");
    let tb = s.get_part("pipe_arc").unwrap().aabb();
    assert!((tb.center().z - 0.5).abs() < 1e-6, "{tb:?}");

    let e = eval_err("p = arc(0, 0, 1, 0, 90, segs=0)");
    assert!(e.contains("segs must be"), "{e}");
}
