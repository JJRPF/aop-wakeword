# Agent and contributor rules: aop-wakeword

**Rulebook:** follow the Aurora Silicon rulebook, https://github.com/aurora-silicon/agent-guidelines/blob/main/AGENTS.md. It applies to every agent and contributor, whoever runs them. This file adds the repo specifics.

## Repo notes

- Default branch: `main`. Open pull requests against it from `feat/`, `fix/` or `wip/` branches.
- Reviews and merges: Core (https://github.com/aurora-silicon/agent-guidelines/blob/main/policy/access-tiers.md).
- `make check` before every push. The runtime (`system/aop-wakeword-listen`) must keep working on Python's standard library alone; only the second check may use numpy.
- Never commit audio: voice sessions, captures and test recordings stay on the machine that made them.
- The model format (`docs/model-format.md`) and the engine are clean-room: written from observed behaviour, never from Apple's code or files. Apple's models and firmware stay out of this repo.
- Anything that records a microphone must run only where it is shown (the kernel's indicator, or the desktop's from `capture_active`).
