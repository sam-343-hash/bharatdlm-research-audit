# Branch and commit provenance

## Worktrees inspected

| Worktree | Branch | HEAD | Status |
|---|---|---|---|
| `/private/tmp/bharatdlm-remote-audit` | `main` | `80b5f775a57ea4356dc2dcbd54cec942d6cc3f53` | clean; local main behind origin/main by 13 commits |
| `/private/tmp/bharatdlm-worktrees/benchmark-foundation` | `codex/benchmark-foundation` | `5c0e675742d9f555c5507591ca96d59c079bc047` | clean |
| `/private/tmp/bharatdlm-worktrees/research-benchmark-foundation` | `codex/research-benchmark-foundation` | `e7869cefb053aa5627f0caf227bae72ff5247eba` | tracked files clean; untracked local research artifacts present |
| `/private/tmp/bharatdlm-worktrees/one-day-model-rescue` | `codex/claude-research-handoff` | `9498789bfce3dba2cdcb6b03aad2406b4095eab7` | handoff branch created at base; untracked prior research artifacts and paper drafts present |

`origin/main` was observed at `9498789bfce3dba2cdcb6b03aad2406b4095eab7`. Local refs `codex/one-day-model-rescue`, `codex/sota-comparison`, `codex/bharatdlm-improvement`, and `codex/bharatdlm-rapid-improvement` point at that same base commit. Recent experiments do not exist as committed branch history; they are untracked directories in the one-day worktree. Their artifacts are preserved.

## Current handoff branch

Branch: `codex/claude-research-handoff`  
Base/HEAD before this handoff: `9498789bfce3dba2cdcb6b03aad2406b4095eab7`  
No commit or push was made. The dedicated `research/claude_handoff/` directory is newly prepared local material.

The original `bharatdlm-paper/` tracked directory has no changes in this worktree. An untracked `paper_drafts/` directory exists from prior work and is preserved outside the handoff package. Existing checkpoint files in untracked research directories are not modified.

## Publication boundary

The public repository does not contain all latest rapid-improvement evidence. Do not push this branch to the public repository if the handoff is intended to remain private. Review the file manifest and target visibility first. Checkpoint redistribution cautions are in `SOURCE_PROVENANCE_AND_LICENSES.md`.
