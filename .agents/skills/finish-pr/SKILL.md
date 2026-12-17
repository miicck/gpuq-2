---
name: finish-pr
description: Take the current branch's pull request to done - fix merge conflicts with the target branch, mark it ready for review, wait for CI and fix failures, merge it with a merge commit, close the worktree if on one, and pull the target branch locally.
disable-model-invocation: true
---

# Finish the current branch's pull request

Merging to the target branch is hard to undo. Run this only when a person asks for it
(`/finish-pr`), and stop to ask whenever a step below says so.

The repository's `AGENTS.md` (or `CLAUDE.md`) still applies throughout: follow its rules
for commits, testing, linting and attribution. Where this skill says to run the project's
tests and linters, use the commands that file, the CI workflows (`.github/workflows/`) or
the project's config (`pyproject.toml`, `package.json`, `Makefile`, ...) specify, run
from the folders they expect.

## 0. Find the PR

```bash
gh pr view --json number,url,state,isDraft,baseRefName,headRefName,mergeable,mergeStateStatus
```

- No PR for the branch, or it is already `MERGED` or `CLOSED`: stop and say so.
- Note `number`, `baseRefName` (the target branch) and `headRefName`.
- Uncommitted changes in the working tree: stop and ask what to do with them. Do not
  stash, commit or discard them yourself.
- Use `gh pr ready`, `gh pr checks`, `gh run ...` and `gh api` for GitHub changes.
  If `gh pr edit` fails (on some repositories it hits a GitHub Projects-classic
  deprecation error), edit the PR through the API instead:
  `gh api -X PATCH repos/{owner}/{repo}/pulls/<number> -f title=... -F body=@file`.

## 1. Fix merge conflicts with the target branch

```bash
git fetch origin
git merge origin/<base>
```

Always merge the target branch in; never rebase or force-push the PR branch.

- Already up to date, or a clean merge: run the project's tests and linters for the affected code, then push.
- Conflicts: resolve each one by understanding both sides (read the target branch's
  commits that touched the file, `git log origin/<base> -- <file>`), keeping the intent of
  both. Then run the project's tests and linters for the affected code, commit the merge and push.
- If a conflict needs a design decision that neither side settles, stop and ask.

Run this step even when GitHub reports no conflicts: it also brings the branch up to
date, so CI tests what will actually land.

## 2. Mark the PR ready for review

If `isDraft` is true: `gh pr ready <number>`. CI does not run on draft PRs; marking the
PR ready starts it (`ready_for_review`).

If step 1 pushed, mark the PR ready only once the push's own runs have registered for the
new head commit, one per workflow that runs on pull requests. Never run `git push` and
`gh pr ready` in one command. GitHub judges a push by the PR's draft state when it was
pushed, so those runs are skipped. If they register after the `ready_for_review` runs,
the PR page shows only them (it shows each check's newest run): the checks look skipped
even though the tests ran and passed. Wait for them first:

```bash
sha=$(git rev-parse HEAD)
n=$(grep -l 'pull_request:' .github/workflows/*.yml | wc -l)
until [ "$(gh api "repos/{owner}/{repo}/actions/runs?head_sha=$sha" -q '.total_count')" -ge "$n" ]; do sleep 5; done
gh pr ready <number>
```

## 3. Wait for CI

```bash
gh pr checks <number> --watch
```

Checks can take a few seconds to register after a push or `gh pr ready`; if none are
listed yet, wait briefly and run it again. The command exits 0 when every check passed,
and non-zero when one failed.

A skipped check is not a passed one, even though `--watch` exits 0 on it. If it lists any
check as skipping once the PR is ready, the newest run is a draft-time one, and the PR
page shows it skipped too: fix that as step 5 says before merging.

## 4. Fix CI failures

For each failed check:

1. Find the run and read the failing log:
   `gh run list --branch <headRefName> --limit 10`, then
   `gh run view <run-id> --log-failed`.
2. Reproduce it locally with the same command the workflow runs (see
   `.github/workflows/`), from the same folder.
3. Fix the cause, not the symptom. A test that fails intermittently is a real bug,
   usually a race in the test or the code: find it and fix it, rather than rerunning
   until it passes. Only rerun (`gh run rerun <run-id> --failed`) for an infrastructure
   failure unrelated to the code, such as a runner or network outage, and say that you
   did.
4. Run the project's tests and linters for the affected code locally, commit the fix on its own, and push.
5. Go back to step 3.

If the target branch moved while you were fixing, go back to step 1 first. If CI is still
failing after three rounds of fixes, or a fix needs a decision you can't make from the
code, stop and report what is failing and why.

Before merging, update the PR description if the fixes changed what the PR does.

## 5. Merge

Check that the PR is mergeable and every check passed:

```bash
gh pr view <number> --json mergeable,mergeStateStatus,statusCheckRollup
```

`mergeStateStatus` must be `CLEAN` (or `HAS_HOOKS`). If it is `BEHIND` or `DIRTY`, go back
to step 1. If it is `BLOCKED` (for example a required review), stop and say what it is
waiting for.

The newest run of every workflow on the head commit must also have succeeded, not been
skipped. The PR page shows those newest runs:

```bash
sha=$(gh pr view <number> --json headRefOid -q .headRefOid)  # the full SHA
gh api "repos/{owner}/{repo}/actions/runs?head_sha=$sha" \
  -q '.workflow_runs | group_by(.name)[] | max_by(.created_at) | "\(.name) \(.conclusion)"'
```

If one shows `skipped`, step 2's ordering went wrong, and rerunning won't help: a rerun
is judged by the same draft-time push and skips again. Push a new commit to the ready PR
instead (the target branch merged in again, as in step 1, or if it hasn't moved,
`git commit --allow-empty -m "Rerun CI on the ready PR"`), go back to step 3, and merge
only once each workflow's newest run has passed.

Merge with a merge commit through the API, then delete the remote branch:

```bash
gh api -X PUT repos/{owner}/{repo}/pulls/<number>/merge -f merge_method=merge
git push origin --delete <headRefName>
```

Do not use `gh pr merge --delete-branch` from a worktree: it also tries to check out the
target branch locally, which fails while the main checkout has it.

Confirm with `gh pr view <number> --json state` that the state is `MERGED`.

## 6. Close the worktree, if on one

You are on a worktree if `git rev-parse --git-dir` differs from
`git rev-parse --git-common-dir`. The main checkout is the parent of the common git dir:
`dirname "$(git rev-parse --path-format=absolute --git-common-dir)"`.

Remove the worktree first and pull the target branch afterwards (step 7). A Claude Code
session on a worktree may not run git in the main checkout until it has left the
worktree, so the local target branch can't be updated beforehand; check against
`origin/<base>` instead. Before removing anything, from the worktree:

```bash
git fetch origin
git status --short                            # must print nothing
git log --oneline origin/<base>..<headRefName>  # must print nothing
```

If `git status` lists files, stop and ask what to do with them. If `git log` lists
commits, they are not on the target branch: stop and report them. Only when both print
nothing is the branch's work safely merged, and the worktree can go:

- **Claude Code**, worktree made by `EnterWorktree` (or `claude --worktree`): call
  `ExitWorktree` with `action: "remove"`. It removes the worktree and its local branch
  and returns the session to the main checkout. It refuses while the branch has commits
  that are not on the *local* target branch, which is expected here, since that branch
  is only pulled in step 7. Having checked them against `origin/<base>` above, call it
  again with `discard_changes: true`. If it refuses for any other reason, stop and
  report it.
- **Otherwise**: from the main checkout, `git worktree remove <worktree-path>`, then
  `git branch -D <headRefName>`. `-D` is needed because the local target branch has not
  been pulled yet; the checks above stand in for `-d`'s.

Not on a worktree: switch to the target branch if it is safe (`git switch <base>`, with a
clean working tree), pull it (step 7), then delete the local PR branch with
`git branch -d <headRefName>`. If `-d` refuses, the branch has commits that are not
merged: stop and report them.

## 7. Pull the target branch where it is checked out

If the target branch is checked out locally (in the main checkout, or now in this one),
update it there:

```bash
git -C <checkout> pull --ff-only origin <base>
```

Only pull into a checkout whose current branch is the target branch and whose working
tree is clean. If the pull is not a fast-forward, or the checkout has local changes,
stop and report it rather than merging or resetting.

## Report

Finish with the PR link, the merge commit, what you fixed along the way (conflicts, CI
failures), whether the worktree was removed and the target branch pulled, and anything
you stopped on.
