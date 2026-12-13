# Project operating guide

Public-safe extract for review · Edition 1

Use one owner, one versioned source of truth and a short evidence record per change. Before editing, read the handoff and active pull requests. Recover existing work and preserve stronger controls.

| Stage | Required evidence |
|---|---|
| Discovery | User need, scope and recovered baseline |
| Architecture | Proposed design, trade-offs, access limits and rollback |
| Design | Reviewed behaviour and acceptance criteria |
| Build | Small, reviewable implementation |
| Data and Integration | Provenance, compatibility and failure behaviour |
| Testing | Commands, exact revision, actual results and gaps |
| Change Review | Exact diff, verification and owner decision |
| Business Validation | What the change achieves and what is still unknown |
| Brand Review | Accurate claims, rights and audience suitability |
| Launch Preparation | Support, recovery, cost and readiness |
| Deployment and Release | Separate authorisation, release receipt and verified rollback |

Require an explicit decision at Architecture, Change Review, Launch and Deployment. Record skipped or inapplicable work with the reviewer and rationale. For every code, data or documentation change, keep a record under `features/` or link an existing record with equivalent evidence. Review each project's public information boundary before publication. Include only public material in public repositories. Keep credentials and private records out of Git.

Use local, reproducible tests first. Scope hosted checks to reviewed pull requests with read-only permissions, short time limits and no release steps. A skipped check provides no execution evidence. Record unresolved tests or access rather than filling the gap with assumptions.
