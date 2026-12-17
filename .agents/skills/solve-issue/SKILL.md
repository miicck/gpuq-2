---
name: solve-issue
description: Fix GitHub issue #N - open a worktree and a draft PR for it, then fix the issue in small, tested, pushed stages, and leave the PR as a draft for review.
argument-hint: <issue-number>
disable-model-invocation: true
---

# Solve GitHub issue #N

The issue number N is this skill's argument: `$ARGUMENTS`. If no number was given, or it
isn't one, ask for it.

Run this only when a person asks for it (`/solve-issue <N>`). The repository's
`AGENTS.md` (or `CLAUDE.md`) still applies throughout: follow its rules for commits,
testing, linting and attribution.

## 0. Read the issue

```bash
gh issue view <N> --json number,title,body,state,labels,url,comments
```

- The issue doesn't exist, or is `CLOSED`: stop and say so.
- Check for work already under way: an open PR that mentions it
  (`gh pr list --state open --search "<N> in:body"`), or a branch or worktree named for
  it (`git branch -a --list '*issue-<N>*'`, `git worktree list`). If there is one, stop
  and ask whether to continue it instead.
- Read the whole issue, comments included: later comments often narrow or change the
  request.

## 1. Open a worktree

Uncommitted changes in the current checkout: stop and ask what to do with them. Do not
stash, commit or discard them yourself.

Find the default branch, which the work branches from and the PR targets:
`gh repo view --json defaultBranchRef -q .defaultBranchRef.name`. Below it is `<base>`.

Already on a worktree (`git rev-parse --git-dir` differs from
`git rev-parse --git-common-dir`): stop and ask, unless it is this issue's own worktree.

- **Claude Code**: call `EnterWorktree` with `name: "issue-<N>"`. This creates
  `.claude/worktrees/issue-<N>` on the branch `worktree-issue-<N>` and moves the session
  into it.
- **Otherwise**: from the main checkout,
  `git worktree add .claude/worktrees/issue-<N> -b worktree-issue-<N> origin/<base>`,
  and work from that folder from now on.

Then make sure the branch starts from the latest target branch:

```bash
git fetch origin
git merge --ff-only origin/<base>
```

If that is not a fast-forward, the worktree was made from a commit that isn't on
`<base>`: stop and report it.

## 2. Open the draft PR

GitHub won't open a PR for a branch with no commits of its own, so start with an empty
one:

```bash
git commit --allow-empty -m "Start work on #<N>: <issue title>"
git push -u origin HEAD
gh pr create --draft --base <base> --title "<issue title>" --body-file <file>
```

Write the body to a file in the scratchpad (or a temporary directory), not in the repo:
a short summary of the issue, a plan of the stages you expect, and `Closes #<N>` on its
own line, so merging the PR closes the issue. No AI attribution lines.

If `gh pr edit` fails (on some repositories it hits a GitHub Projects-classic
deprecation error), edit the PR through the API instead:
`gh api -X PATCH repos/{owner}/{repo}/pulls/<number> -f title=... -F body=@file`.

## 3. Fix the issue

First read any `AGENTS.md` (or `CLAUDE.md`) in the folders you will touch: packages in a
monorepo can have their own conventions. Work out how the project runs its tests and
linters, from those files, the CI workflows (`.github/workflows/`) or the project's
config (`pyproject.toml`, `package.json`, `Makefile`, ...).

Go straight to fixing. Stop and ask only when the issue is ambiguous, or needs a design
decision that neither the issue nor the code settles; say what the options are and which
you recommend.

- For a bug, reproduce it first: write a test that fails because of it, then fix the
  code so it passes. For a feature, write tests alongside the code.
- Work in minimally-sized stages. For each stage: make the change, run the tests
  for the affected code (from the folders they expect, in a monorepo), then the
  project's linters and format checks. Commit the stage on its own and push it.
- After changing dependencies, update the lock files that depend on them with the
  project's package manager.
- Fix the cause, not the symptom. If you find an unrelated bug along the way, don't fix
  it in this PR: mention it in your report.

## 4. Update the PR and stop

When the issue is fixed, update the PR description (with `gh api`, as above): what
changed and why, how it was tested, any decisions you made, and `Closes #<N>`.

Leave the PR as a draft. Do not mark it ready, and do not merge it: the person reviews
it and runs `/finish-pr` when they are happy.

## Report

Finish with the PR link, a short summary of the fix and how it was tested, anything you
decided that the issue left open, and anything you noticed but left alone.
