# Retrospective Report Template (vX.Y.Z DAY0 Adaptation)

> Data scope: issue-tracker project space <space-id>, work items whose titles contain <version strings>, **N items** total (descriptions and all comments cross-checked).
> Timeline reconstructed from the vllm-sail `releases/vX.Y.Z` branch git history, nightly image tags, and issue records.
> Official release: **YYYY-MM-DD**.

## 1. Task Timeline

**Total: MM-DD -> MM-DD, N days** (target: framework adaptation release < 7 days; compare with the previous release)

| Phase | Dates | Days | Notes (commit / PR / image-tag evidence) |
|---|---|---|---|
| Pin lock, adaptation, first 0day image | | | |
| 0day first-round sanity and fixes | | | |
| Fix iteration + second-round tests | | | |
| Convergence + forward-port to main | | | |
| Wheel re-release + official release | | | |
| (Post-release tail) | | — | |

**Improvements vs the previous release** (one line each, with evidence; state whether the previous release's corrective actions landed)

## 2. Issue Classification (N items, three counting buckets)

| Bucket | Count | Notes |
|---|---|---|
| **Valid product defects** | | functional / accuracy / stability / performance / dependency pinning |
| **Test configuration / docs / environment** | | commands vs best practice, case scope, individual hardware faults, eval-tool parsing |
| **Feature / task items** | | listed separately, never counted as defects |
| Duplicates | | counted in the total only; note which issue they duplicate |
| **Total** | | |

By fix module (valid defects): vllm-sail x, <operator library> y, dependency pinning z.

> Comparison paragraph: total-count change, largest source and its share, count of version-contract changes not synced to test cases, biggest improvement lever.

## 3. Issue Detail

### 3.1 Functional defects

| Issue | Status/Severity | Model / symptom | Root cause and fix (fix PR + retested image date) |
|---|---|---|---|

### 3.2 Accuracy defects
### 3.3 Stability defects
### 3.4 Performance defects
### 3.5 Test configuration / docs / environment

Sub-groups: A. version-contract changes not synced to test cases; B. best-practice doc / test-command errors; C. network / environment configuration; D. case scope / unsupported configurations.

| Issue | Symptom | Resolution |
|---|---|---|

### 3.6 Software environment / dependency pinning
### 3.7 Feature gaps / task items (listed separately)

| Issue | Status | Content | Dependencies and destination (owner) |
|---|---|---|---|

## 4. Bottlenecks and Corrective Actions (N days vs 7-day target)

| Bottleneck | Evidence | Corrective action | Suggested owner |
|---|---|---|---|

**Day-budget decomposition**: per phase, days compressible and the prerequisites.
**Conclusion**: what the next release can realistically target once the listed actions land; what the 7-day target still requires.

## 5. Residual Risks (as of MM-DD)

| Issue | Severity/Status | Risk | Owner | Recommended action (patch release / upstream tracking / doc CR) |
|---|---|---|---|---|

## 6. Dependency Version Record (cross-checked against release notes)

| Dependency | Locked version | Mid-window changes (PR + date) | Notes (release-note cross-check result) |
|---|---|---|---|

---
*Data sources: issue-tracker CLI (work items + full comments), releases/vX.Y.Z git history, nightly image tags, operator-library CHANGELOGs. Counting convention follows the previous release's retro review conclusion.*