"""Trial-merge miracodeai/mira into this fork's production branch and report.

Read-only for the current checkout: the merge runs with ``git merge-tree``
in the object database (git 2.42 or newer, for ``--attr-source``), so no working tree is touched.
Nothing is committed or pushed; the fetched refs are private to the run and
removed afterwards.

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


def git(*args: str, cwd: str | None = None, check: bool = True, stdin: str | None = None) -> str:
    out = subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, encoding="utf-8", input=stdin
    )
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
    # By remote name (its credentials and proxy settings apply), with an
    # empty --refmap: git then updates none of that remote's tracking refs,
    # only the run's own ref.
    try:
        git(
            "fetch",
            "-q",
            "--no-tags",
            "--no-write-fetch-head",
            # Never prune: a remote's fetch.prune / pruneTags must not delete
            # local refs or tags during a trial.
            "--no-prune",
            "--no-prune-tags",
            "--refmap=",
            remote,
            f"+refs/heads/{branch}:{ref}",
        )
    except RuntimeError:
        # git's message can carry the remote URL and a credential in it.
        raise RuntimeError(f"fetching {branch!r} from remote {remote!r} failed") from None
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
    version = re.search(r"(\d+)\.(\d+)", git("--version"))
    if not version or (int(version[1]), int(version[2])) < (2, 42):
        print(
            "git 2.42 or newer is required (the --attr-source option)",
            file=sys.stderr,
        )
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
            "Check that both remotes and branches exist. Upstream is added with: "
            f"git remote add {opts.remote} https://github.com/miracodeai/mira.git",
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

    # merge-tree merges in the object database only: no worktree, no checkout,
    # no hooks, no smudge/clean filters, no rerere. Attributes come from the
    # empty tree and no attributes file, so no custom merge driver runs either.
    empty_tree = git("hash-object", "-t", "tree", "-w", "--stdin", check=True, stdin="")
    # A driver configured locally (or named in .git/info/attributes) is
    # replaced by ``false``: it reports a conflict instead of running code.
    drivers = {
        key.rsplit(".", 1)[0]
        for key in git(
            "config", "--name-only", "--get-regexp", r"^merge\..*\.driver$", check=False
        ).splitlines()
        if key
    }
    no_drivers = [arg for d in sorted(drivers) for arg in ("-c", f"{d}.driver=false")]
    with tempfile.TemporaryDirectory(prefix="mira-sync-") as tmpdir:
        merged = subprocess.run(
            [
                "git",
                f"--attr-source={empty_tree}",
                "-c",
                f"core.attributesFile={Path(tmpdir) / 'none'}",
                *no_drivers,
                "merge-tree",
                "--write-tree",
                "--name-only",
                "--no-messages",
                base_sha,
                theirs_sha,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
    if merged.returncode not in (0, 1):
        print(merged.stderr.strip(), file=sys.stderr)
        return 2
    # First line is the merged tree; the rest are conflicted paths. Exit 1
    # is a conflict even if git lists no path for it.
    conflicts = sorted(set(merged.stdout.splitlines()[1:])) if merged.returncode == 1 else []
    if merged.returncode == 1 and not conflicts:
        conflicts = ["(git reported a conflict without naming a path)"]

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
