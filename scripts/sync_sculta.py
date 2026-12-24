#!/usr/bin/env python3
"""Bring a new Sculta release into Schnapps: fetch both tags, rename sculta -> schnapps, merge three-way.

  scripts/sync_sculta.py v0.5.0 v0.5.1            # only report the conflicts
  scripts/sync_sculta.py v0.5.0 v0.5.1 --apply    # new worktree ../schnapps-v0.5.1 on branch sync/v0.5.1

The first tag is the release Schnapps already contains. The rename is the same for both tags, so it never
conflicts; what is left are places that both projects changed. Resolve them, run the tests, then record the
merge with the command that --apply prints.
"""
import os
import re
import subprocess
import sys
import tempfile

URL = "https://github.com/wrong-nebula/sculta.git"
ROOT = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True).stdout.strip()


def git(*args, data=None, env=None, ok=(0,)):
    done = subprocess.run(["git", "-C", ROOT, *args], input=data, capture_output=True, env=env)
    if done.returncode not in ok:
        sys.exit(f"git {args[0]}: {done.stderr.decode()}")
    return done.stdout


def rename(text):
    for old, new in ((b"sculta", b"schnapps"), (b"Sculta", b"Schnapps"), (b"SCULTA", b"SCHNAPPS")):
        text = text.replace(old, new)
    return text


def renamed_tree(ref):
    rows = [row.split(b"\t", 1) for row in git("ls-tree", "-r", "-z", ref).split(b"\0") if row]
    blobs = dict.fromkeys(meta.split()[2] for meta, _ in rows if meta.split()[1] == b"blob")
    out, at, ids = git("cat-file", "--batch", data=b"\n".join(blobs) + b"\n"), 0, {}
    with tempfile.TemporaryDirectory(dir=git("rev-parse", "--absolute-git-dir").decode().strip()) as tmp:
        changed = []
        while at < len(out):
            end = out.index(b"\n", at)
            blob, _, size = out[at:end].split()
            body = out[end + 1 : end + 1 + int(size)]
            at = end + int(size) + 2
            new = body if b"\0" in body[:8000] else rename(body)  # binary files stay as they are
            if new != body:
                changed.append(blob)
                with open(f"{tmp}/{len(changed)}", "wb") as file:
                    file.write(new)
        paths = "\n".join(f"{tmp}/{i + 1}" for i in range(len(changed))) + "\n"
        if changed:
            ids = dict(zip(changed, git("hash-object", "-w", "--no-filters", "--stdin-paths", data=paths.encode()).split()))
        env = dict(os.environ, GIT_INDEX_FILE=f"{tmp}/index")
        index = b"".join(
            meta.split()[0] + b" " + ids.get(meta.split()[2], meta.split()[2]) + b"\t" + rename(name) + b"\0" for meta, name in rows
        )
        git("update-index", "-z", "--index-info", data=index, env=env)
        return git("write-tree", env=env).decode().strip()


def main():
    args = [a for a in sys.argv[1:] if a != "--apply"]
    if len(args) != 2 or not all(re.fullmatch(r"v\d+(\.\d+)+", a) for a in args):
        sys.exit(__doc__)
    commits = []
    for tag in args:
        git("fetch", "-q", "--no-tags", URL, f"+refs/tags/{tag}:refs/upstream/{tag}")
        parents = ["-p", f"refs/upstream/{tag}^{{commit}}"] + (["-p", commits[0]] if commits else [])
        commits.append(git("commit-tree", renamed_tree(f"refs/upstream/{tag}"), *parents, "-m", f"Sculta {tag}, renamed").decode().strip())
        git("update-ref", f"refs/sync/{tag}", commits[-1])
    merged = git("merge-tree", "--write-tree", "--name-only", f"--merge-base={commits[0]}", "HEAD", commits[1], ok=(0, 1)).decode()
    tree = merged.split("\n", 1)[0]
    conflicts = sorted(set(re.findall(r"^CONFLICT .*", merged, re.M)))
    print("\n".join(conflicts))
    print(f"{len(conflicts)} files with conflicts")
    if "--apply" in sys.argv:
        branch, place = f"sync/{args[1]}", os.path.join(os.path.dirname(ROOT), f"schnapps-{args[1]}")
        git("worktree", "add", "-q", "-b", branch, place, "HEAD")
        subprocess.run(["git", "-C", place, "read-tree", "-u", "--reset", tree], check=True)
        print(f"{place}: resolve the <<<<<<< marks and test, then in that folder:")
        print(f"  git add -A && git update-ref refs/heads/{branch} "
              f"$(git commit-tree $(git write-tree) -p HEAD -p refs/sync/{args[1]} -m 'Merge Sculta {args[1]}')")


if __name__ == "__main__":
    main()
