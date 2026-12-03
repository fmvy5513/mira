# This fork and upstream

This repository is a fork of [miracodeai/mira](https://github.com/miracodeai/mira).
The production branch is `rhet-production`, and it is deployed on Coolify.
This file says how to keep the fork mergeable with upstream.

## How far the fork has moved

| | |
|---|---|
| Last upstream commit merged | `3070ce1` (upstream PR #464) |
| Fork-only commits since then | 49 (as of 2026-12-03) |
| `src/` files changed | 53 (13 new, 40 modified), about +9,000 / −460 lines |

Run `python scripts/upstream_sync_check.py` for the current numbers.

## Rules for fork changes

1. **Put new behaviour in a new module.** A file upstream does not have cannot conflict with upstream. These modules are fork-only today:
   - `core/review_retry.py`: automatic retry of transient failures.
   - `review_jobs.py`, `review_job_runner.py` and `review_job_deferrals.py`: the durable review queue.
   - `llm/fallback_chain.py`, `llm/anthropic.py`, `llm/endpoint_guard.py`, `llm/health.py` and `llm/health_probe.py`: model fallback and health.
   - `dashboard/backup_probe.py` and `dashboard/backup_models_list.py`: the backup model.
   - `providers/gitlab_delivery.py` and `platforms/gitlab/push_review.py`: GitLab delivery.
2. **Keep the hook in an upstream file small.** A call into a fork module is a short hunk that is easy to merge again. Logic written inline in an upstream function is not.
3. **Do not reformat or reorder code in upstream files.** Run `ruff format` on the lines you change only, and keep the import order as upstream has it. An unrelated hunk makes conflicts that have nothing to do with the change.
4. **Add database columns as new columns, the way the table's migration code already does it.** Do not rename, retype or drop an upstream column or index. Upstream changes these tables too.
5. **Name a pure fix that upstream can use.** Send it upstream as its own PR. Once upstream merges it, the next sync removes the fork's copy.

These upstream files have the most fork changes. A change to them needs the most care:

- `core/engine.py`
- `platforms/handlers.py`
- `platforms/github/webhook.py`
- `dashboard/routers/admin.py`
- `dashboard/models_config.py`
- `dashboard/db.py`
- `config.py`
- `llm/utils.py`
- `llm/base.py`
- `providers/gitlab.py`
- `providers/github.py`

## Taking an upstream release

1. Run the trial merge:

   ```
   python scripts/upstream_sync_check.py
   ```

   - It fetches `upstream/main` and `origin/rhet-production` with explicit refspecs, so neither can be a stale tracking ref.
   - It merges upstream into a temporary detached worktree of `origin/rhet-production`, the same base the real sync uses, with `rerere` turned off so a recorded resolution cannot hide a conflict.
   - It lists the files both sides changed and the files that conflict.
   - It changes nothing in your checkout and commits nothing.
   - Exit codes: 0 means up to date or clean, 1 means conflicts, 2 means a setup error.
   - Add the remote once: `git remote add upstream https://github.com/miracodeai/mira.git`.
2. Merge on a branch, never directly into `rhet-production`. Use the two commit SHAs the check printed, not branch names, so the merge is exactly the one the trial tested:

   ```
   git checkout -b sync/upstream-YYYYMMDD <base sha> && git merge <upstream sha>
   ```

   The `&&` matters: if the checkout fails, the merge must not run on the branch you are on.

   If `rhet-production` moved after the check ran, run the check again first.

3. Resolve each conflict like this:
   - Keep upstream's code.
   - Put the fork's hook back on top of it.
   - Do not keep the fork's older copy of an upstream function.
4. Compare the full test suite test by test, not by count or by file:

   ```bash
   set -euo pipefail
   BASE=<base sha from the check>
   UPSTREAM=<upstream sha from the check>
   BRANCH=$(git symbolic-ref --short HEAD)  # the sync branch
   # The merge must be committed, with nothing left over, or SYNC is the base.
   ! git rev-parse -q --verify MERGE_HEAD >/dev/null || { echo "merge not committed"; exit 1; }
   git diff --quiet HEAD || { echo "uncommitted changes"; exit 1; }
   SYNC=$(git rev-parse HEAD)
   [ "$SYNC" != "$BASE" ] || { echo "the sync branch has no merge commit"; exit 1; }
   # It must hold both commits the check tested.
   git merge-base --is-ancestor "$BASE" "$SYNC" || { echo "base is not in the sync branch"; exit 1; }
   git merge-base --is-ancestor "$UPSTREAM" "$SYNC" || { echo "upstream is not in the sync branch"; exit 1; }
   trap 'git checkout -q "$BRANCH"' EXIT    # always end back on the sync branch
   failing() {                              # $1 commit, $2 output file
     git checkout -q --detach "$1"
     [ "$(git rev-parse HEAD)" = "$1" ] || { echo "checkout of $1 failed"; exit 1; }
     rc=0; pytest -q -p no:cacheprovider -rfE > run.log || rc=$?
     if [ "$rc" -gt 1 ] || ! tail -1 run.log | grep -qE "[0-9]+ passed"; then
       echo "pytest did not run fully on $1 (exit $rc)"; exit 1
     fi
     # Whole test ids: a parametrized id may contain spaces; drop " - reason".
     { grep -E "^(FAILED|ERROR) " run.log || true; }        | sed -E 's/^(FAILED|ERROR) //; s/ - .*$//' | sort > "$2"
   }
   failing "$BASE" before.txt
   failing "$SYNC" after.txt
   NEW=$(comm -13 before.txt after.txt)
   if [ -n "$NEW" ]; then echo "New failures:"; echo "$NEW"; exit 1; fi
   echo "No new failures."
   ```

   - The baseline is the base SHA the check printed, not `origin/rhet-production`, which may have moved since the sync branch was built.
   - Each run must check out the exact commit and must really run: pytest's exit code must be 0 or 1 and the last line must count passed tests. Exit code 2 to 5 means the run was interrupted, could not collect or found no tests. The gate then exits with 1 and the merge is blocked. It always ends back on the sync branch.
   - `comm -13 before.txt after.txt` lists the tests that fail only after the merge. If it lists any test, the merge is blocked. This holds in every file, including the seven that already fail on Windows: `test_local_review`, `test_codex_cli_provider`, `test_default_admin`, `test_index_context`, `test_index_indexer`, `test_org_wide_store` and `test_package_search_groups`.
5. Open a PR against `rhet-production`. Let Mira review it, then merge and deploy as usual.

Take upstream releases often. A small merge every few weeks is cheaper than a large one twice a year.
