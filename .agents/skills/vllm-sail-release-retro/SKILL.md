---
name: vllm-sail-release-retro
description: Write the DAY0 adaptation retrospective report for a vLLM SAIL release tag. Use after a release ships, when asked to produce or update a version retro / postmortem - collects issue-tracker work items and comments, reconstructs the release timeline from git history and nightly image tags, classifies issues into three counting buckets, and drafts the six-section report with bottleneck analysis, corrective actions, owners, and residual risks.
---

# Write a vLLM SAIL Release Retrospective

Use this after a `vllm-sail` release tag ships (for example `v0.34.0`) to produce the internal DAY0 adaptation retrospective. The report answers three questions: how long each phase took and why, what the issues actually were (classified honestly), and what must change before the next release.

Keep the report, evidence bundles, and drafts **outside** the repository. The report is an internal document: it may contain internal issue IDs, model names, and owner names that must never enter public release notes. Do not commit retro working files to git.

## Evidence Rules

Every claim binds to evidence: issue ID + status, PR number, image tag, commit SHA, or dated comment. Reconstruct; do not guess.

- Root cause and fix come from the issue's comment thread, not from inference. If a closed issue has no recorded fix PR or retest evidence, mark it "incomplete root-cause archive" and list it as a process finding.
- AI-generated analysis in issue comments is a lead, not a conclusion; it needs human confirmation before being archived as root cause.
- Count each issue once. Duplicates count toward the total but not toward defect counts; note which issue they duplicate.
- Compare against the previous release's retro: total days, issue counts by bucket, and which corrective actions actually landed.

## Workflow

### Stage 1: Freeze scope

Fix the release tag, the adaptation window (branch fork date → official release date), the issue-tracker project space, and the title filter (version strings, including patch versions such as `0.34.0 / 0.34.1`). Record the previous release's retro as the comparison baseline.

### Stage 2: Collect issues

Pull every matching work item with its full description and **all comments** via the issue-tracker CLI or MCP (Aone: `a1` CLI). Comments carry the fix PR, retest image, and closure rationale that titles lack. Expect rework chains: one symptom may span several issues, and one issue may have two sequential root causes.

### Stage 3: Reconstruct the timeline

Cross-build the phase timeline from three independent sources:

1. `releases/vX.Y.Z` branch git history — commits unique to the release branch, merge dates of fix PRs.
2. Nightly image tags — which fixes were actually testable when; a merged PR is not a retested fix until an image carries it.
3. Issue creation/closure timestamps — burst days (0day sanity) and late-arriving issues.

Derive phases: pin & adaptation → first sanity → fix iteration / second-round tests → convergence & forward-port → artifact re-release & official release → post-release tail.

### Stage 4: Classify (three buckets)

| Bucket | Content |
|---|---|
| **Valid product defects** | Functional, accuracy, stability, performance, dependency-pinning defects in framework or operator libraries |
| **Test configuration / docs / environment** | Test commands vs best-practice drift, version-contract changes not synced to test cases, unsupported configurations, hardware individual faults, eval-tool parsing issues |
| **Feature / task items** | Feature gaps and task items, listed separately, never counted as defects |

The split is the report's core honesty discipline: a release with many test-configuration issues has a process problem, not necessarily a code-quality problem. Within product defects, group by fix module (framework vs each operator library). Flag version-contract drift (env enums, renamed variables, removed runners) as its own sub-group — it is the strongest argument for versioned model recipes.

### Stage 5: Draft the report

Use [references/report-template.md](references/report-template.md). Six sections:

1. **Task timeline** — phase table with dates, days, and evidence; improvements vs previous release.
2. **Issue classification** — three-bucket counts, duplicate handling, per-module breakdown, comparison paragraph.
3. **Issue detail** — per-category tables: issue ID, status/severity, model/symptom, root cause + fix PR + retested image date.
4. **Bottlenecks and corrective actions** — each bottleneck: evidence → corrective action → suggested owner. End with a day-budget decomposition: where days can be compressed and what the next release can realistically target.
5. **Residual risks** — every open/new issue as of the report date: severity, risk, owner, concrete close plan (patch release, upstream tracking, doc CR).
6. **Dependency version record** — locked versions of operator libraries, mid-window changes with PR/date, cross-checked against the release notes.

### Stage 6: Review and archive

Review with the version owner before circulating: classification disputes (defect vs test-configuration) and owner assignments need human sign-off. Archive the final report with the release materials outside the repository. Feed landed corrective actions into the next release's kickoff checklist; feed repeatable procedure into skills (this skill, `vllm-main-upgrade`, `vllm-sail-release-notes`) rather than leaving it in personal memory.

## Red Lines

1. Never inflate or deflate defect counts by reclassifying without evidence; state the counting rule in the report header.
2. Never claim a fix is verified without a retested image tag or explicit retest record.
3. Every residual risk has a named owner and a close plan; "tracking" alone is not a plan.
4. Keep internal identifiers, private paths, and hostnames out of anything published to the open-source repository; the retro itself stays internal.