"""Trial-merge miracodeai/mira into this fork and report what would conflict.

Read-only for the current checkout: the merge runs in a temporary detached
worktree that is removed afterwards. Nothing is committed or pushed.

    python scripts/upstream_sync_check.py [--remote upstream] [--branch main]

Exit codes: 0 up to date or merges cleanly, 1 conflicts, 2 setup error.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path


def git(*args: str, cwd: str | None = None, check: bool = True) -> str:
    out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, encoding="utf-8")
    if check and out.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {out.stderr.strip()}")
    return out.stdout.strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--remote", default="upstream")
    ap.add_argument("--branch", default="main")
    opts = ap.parse_args()
    ref = f"{opts.remote}/{opts.branch}"

    try:
        git("fetch", "-q", opts.remote, opts.branch)
        base = git("merge-base", "HEAD", ref)
        ahead, behind = git("rev-list", "--left-right", "--count", f"HEAD...{ref}").split()
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        print(
            f"Add the remote first: git remote add {opts.remote} "
            "https://github.com/miracodeai/mira.git",
            file=sys.stderr,
        )
        return 2

    print(f"merge-base {base[:10]}  fork ahead {ahead}  upstream ahead {behind}")
    if behind == "0":
        print("Up to date with upstream: nothing to merge.")
        return 0

    ours = set(git("diff", "--name-only", base, "HEAD").splitlines())
    theirs = set(git("diff", "--name-only", base, ref).splitlines())
    both = sorted(ours & theirs)
    print(f"\nFiles changed on both sides ({len(both)}):")
    for path in both:
        print(f"  {path}")

    tmp = Path(tempfile.mkdtemp(prefix="mira-sync-")) / "wt"
    git("worktree", "add", "-q", "--detach", str(tmp), "HEAD")
    try:
        merged = subprocess.run(
            ["git", "merge", "--no-commit", "--no-ff", "-q", ref],
            cwd=tmp,
            capture_output=True,
            text=True,
        )
        conflicts = git("diff", "--name-only", "--diff-filter=U", cwd=str(tmp)).splitlines()
        if merged.returncode != 0 and not conflicts:
            print(merged.stderr.strip(), file=sys.stderr)
            return 2
    finally:
        git("merge", "--abort", cwd=str(tmp), check=False)
        git("worktree", "remove", "--force", str(tmp), check=False)

    if conflicts:
        print(f"\nTrial merge CONFLICTS ({len(conflicts)}):")
        for path in conflicts:
            print(f"  {path}")
        print(
            "\nResolve on a branch: git checkout -b sync/upstream-<date> && "
            f"git merge {ref}  (see FORK.md)"
        )
        return 1
    print("\nTrial merge is clean. Merge on a branch and run the full suite (see FORK.md).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
