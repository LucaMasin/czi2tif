# Agent notes

## Git identity

The GitHub account has email privacy enabled. Pushes with the private Gmail address fail with GH007.

- Commit with the GitHub noreply address, `<id>+LucaMasin@users.noreply.github.com`. Get the id with `gh api user --jq .id`.
- Set it per repo with `git config user.email`. Do not change the global config.
- If a push fails with GH007, do not ask the user again. Set the noreply address and re-author only the unpushed commits with `git commit --amend --reset-author`. Never rewrite pushed history or force-push without asking.

## Checks

Run before every commit:

```bash
uv run --locked ruff check src tests
uv run --locked ruff format --check src tests
uv run --locked pytest -q
```

Real ND2 comparison against NIS Elements exports, when the files are available:

```bash
CZI2TIF_ND2_FIXTURES=/home/luca/Downloads uv run --locked pytest -q tests/test_nd2.py
```

## Writing

Docs and README prose: no dashes or parentheses as punctuation, a colon only before a list or example, sentence case headings, plain words, no filler.

## Cleanup

Leave nothing behind when work ends.

- Do not create git worktrees or extra branches unless needed. Remove each one with `git worktree remove` and `git branch -d` as soon as its work is merged.
- Delete converted outputs and other generated files in the scratchpad when no longer needed. Keep a report only until the user has seen it.
- Before finishing, check `git worktree list`, `git branch`, `git stash list` and `git status` and report anything left over.
- Subagents must not create worktrees, branches or stashes, and must delete their own temporary files.
