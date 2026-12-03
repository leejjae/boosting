# third_party/jitrl

Copies of the jitrl-release files that the WebArena side of boosting imports, so that one `git pull` of boosting is
enough on every server. Layout as in jitrl-release (`common.py` finds `WebArena/` at `../../WebArena`).
Copied on 2026-12-03 from the working tree of `/workspace/jitrl-release` (including uncommitted edits: container set c, `--drop-backup`).

| path | used for |
|---|---|
| `experiments/webarena_sd/common.py` | site URLs of a container set, actor endpoint for the judge |
| `experiments/webarena_sd/evaluate.py` | hidden task evaluator (`TaskEvaluator`, live checks after write actions) |
| `experiments/webarena_sd/site_restore.py`, `check_login.py`, `host/restore_site.py` | restore a site of a container set over SSH, then check login |
| `WebArena/webarena_lite_tasks.py`, `WebArena/config_files_generation/*.raw.json` | Lite gym registration, raw task configs (Lite and the 812 tasks) |
| `WebArena/autoeval/`, `WebArena/memory_agents/utils/openai_helpers.py` | evaluator internals and the LLM helper the judge uses |

Changed here: `site_restore.py` reads an optional `audit_dir` (path on the Docker host) from the connection file.

`experiments/webarena_sd/host/host_restore_connection.json` is per server (SSH target of that server's Docker host) and
ignored by git; copy `host_restore_connection.example.json` and fill it in on each server.
`JITRL_RELEASE=/workspace/jitrl-release` still points everything at the original checkout.
