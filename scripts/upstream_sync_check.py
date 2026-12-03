"""Trial-merge miracodeai/mira into this fork's production branch and report.

Read-only for the current checkout: the merge runs in a temporary detached
worktree of the production branch, which is removed afterwards. Nothing is
committed or pushed.

    python scripts/upstream_sync_check.py [--remote upstream] [--branch main]
                                          [--base-remote origin] [--base rhet-production]

Exit codes: 0 up to date or merges cleanly, 1 conflicts, 2 setup error.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
import uuid
from datetime import date
from pathlib import Path

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]*")


def git(*args: str, cwd: str | None = None, check: bool = True) -> str:
    out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, encoding="utf-8")
    if check and out.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {out.stderr.strip()}")
    return out.stdout.strip()


# Unique per run, also across machines sharing one git directory.
_RUN_REFS = f"refs/sync-check/{uuid.uuid4().hex}"


def fetch(remote: str, branch: str, name: str) -> str:
    """Fetch exactly ``remote``'s ``branch`` and return the commit it points at.

    The refspec is explicit and the target is a ref private to this run, so
    the result depends neither on a remote's configured fetch refspec (a
    stale tracking ref would test old code) nor on a concurrent fetch.
    """
    if remote not in git("remote").split():
        raise RuntimeError(f"no remote named {remote!r}")
    ref = f"{_RUN_REFS}/{name}"
    git("fetch", "-q", "--no-tags", remote, f"+refs/heads/{branch}:{ref}")
    return git("rev-parse", "--verify", f"{ref}^{{commit}}")


def drop_run_refs() -> None:
    for ref in git("for-each-ref", "--format=%(refname)", _RUN_REFS, check=False).splitlines():
        git("update-ref", "-d", ref, check=False)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--remote", default="upstream")
    ap.add_argument("--branch", default="main")
    ap.add_argument("--base-remote", default="origin")
    ap.add_argument("--base", default="rhet-production")
    opts = ap.parse_args()
    for value in (opts.remote, opts.branch, opts.base_remote, opts.base):
        if not _NAME.fullmatch(value) or ".." in value:
            print(f"invalid name: {value!r}", file=sys.stderr)
            return 2

    try:
        return run(opts)
    finally:
        drop_run_refs()


def run(opts: argparse.Namespace) -> int:
    try:
        theirs_sha = fetch(opts.remote, opts.branch, "theirs")
        # Trial on the branch the real sync merges into, not this checkout.
        base_sha = fetch(opts.base_remote, opts.base, "base")
        merge_base = git("merge-base", base_sha, theirs_sha)
        ahead, behind = git(
            "rev-list", "--left-right", "--count", f"{base_sha}...{theirs_sha}"
        ).split()
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        print(
            f"Add the remote first: git remote add {opts.remote} "
            "https://github.com/miracodeai/mira.git",
            file=sys.stderr,
        )
        return 2

    print(
        f"{opts.base_remote}/{opts.base} {base_sha[:10]}  "
        f"{opts.remote}/{opts.branch} {theirs_sha[:10]}  merge-base {merge_base[:10]}"
    )
    print(f"fork ahead {ahead}  upstream ahead {behind}")
    if behind == "0":
        print("Up to date with upstream: nothing to merge.")
        return 0

    ours = set(git("diff", "--name-only", merge_base, base_sha).splitlines())
    theirs = set(git("diff", "--name-only", merge_base, theirs_sha).splitlines())
    both = sorted(ours & theirs)
    print(f"\nFiles changed on both sides ({len(both)}):")
    for path in both:
        print(f"  {path}")

    with tempfile.TemporaryDirectory(prefix="mira-sync-") as tmpdir:
        tree = str(Path(tmpdir) / "wt")
        # No hooks: fetched code must not run during the checkout or merge.
        no_hooks = ["-c", f"core.hooksPath={Path(tmpdir) / 'no-hooks'}"]
        try:
            git(*no_hooks, "worktree", "add", "-q", "--detach", tree, base_sha)
        except RuntimeError as exc:
            print(exc, file=sys.stderr)
            return 2
        try:
            # rerere off: a recorded resolution must not hide a conflict.
            merged = subprocess.run(
                ["git", *no_hooks, "-c", "rerere.enabled=false"]
                + ["merge", "--no-commit", "--no-ff", "-q", theirs_sha],
                cwd=tree,
                capture_output=True,
                text=True,
            )
            conflicts = git("diff", "--name-only", "--diff-filter=U", cwd=tree).splitlines()
            if merged.returncode != 0 and not conflicts:
                print(merged.stderr.strip(), file=sys.stderr)
                return 2
        finally:
            git("merge", "--abort", cwd=tree, check=False)
            git("worktree", "remove", "--force", tree, check=False)

    if conflicts:
        print(f"\nTrial merge CONFLICTS ({len(conflicts)}):")
        for path in conflicts:
            print(f"  {path}")
    else:
        print("\nTrial merge is clean.")
    # The exact commits the trial used, so the real merge is the one tested.
    print(
        "\nReal merge, on the commits tested above (see FORK.md):\n"
        # One line joined by &&: the merge never runs if the checkout failed.
        f"  git checkout -b sync/upstream-{date.today():%Y%m%d} {base_sha}"
        f" && git merge {theirs_sha}"
    )
    return 1 if conflicts else 0


if __name__ == "__main__":
    sys.exit(main())
