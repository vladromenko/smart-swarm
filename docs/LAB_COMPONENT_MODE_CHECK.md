# Component pilot mode isolation software check

Scope: attempt-owned mode selection, exact native mode/session save binding and preservation of existing mode-specific qualification across an explicitly different last native mode. No live controller, recorder, device, service, simulation or deployment was started for these checks. Synthetic fixture receipts are not physical qualification or human observations.

The pre-change inert fixture had a valid leader receipt and a separate incomplete manual station window. Component Prepare rejected the leader route as awaiting the manual attended check, and the unprepared operator metadata selected manual. Both regressions were reproduced before changing the implementation.

Prepare now persists the selected mode on the attempt. Original unprepared pilots default to leader. Legacy native-start/save provenance and replacement lineage retain their modes without rewriting original source evidence. The public `operator.input_mode.source` strings are `original_leader_default`, `prepared_attempt`, `native_recording_provenance` and `replacement_lineage`. The last three are authoritative and cannot be switched. `project_state.input_mode_bound` and `operator.input_mode.bound` are true only for a persisted prepared mode. Native Start rejects another mode or dataset before the native request; an existing Start is never duplicated. Save reconciliation additionally requires the prepared/native mode while retaining the exact-session fence.

The adapter reads Native `/api/lab/calibration`, supplied by Native revision `4ed6b1701283fc3f0667caee43e2d84c62cc1459`. Saved-file hashes are continuity evidence with `live_readback: false`, never a replacement live readback. The original receipt still needs genuine verified live calibration, observations, its current boot, exact device IDs and STOP evidence. Other-mode omission with identical valid saved files passes; present live mismatches, changed/invalid/malformed/unavailable saved files, same/unknown-mode omission and invalid original qualification remain rejected. Existing fixtures that supply their own matching live hashes without the new field retain that behavior.

Final relevant suite: **128 passed** (2.37 seconds).

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -m pytest -q -p no:cacheprovider \
  tests/test_attended_mode_continuity.py tests/test_component_pilot_mode.py \
  tests/test_lab*.py tests/test_manual_input_mode.py tests/test_pilot_unknown_recovery.py \
  tests/test_resume.py::test_studio_reports_current_stop_and_distinguishes_historical_control \
  tests/test_resume.py::test_attended_check_keeps_operator_and_native_stop_evidence \
  tests/test_resume.py::test_attended_check_refuses_an_old_follow_or_unacknowledged_stop --tb=short
```

`git diff --check` passed. AST inspection of all changed/new Python paths found no functions over 40 physical lines and no `break` or `continue`.

A prior broader run including all of `test_resume.py` reported **163 passed, 2 skipped, 16 failed**. Its failures were outside these boundaries: eight required absent local `configs/homebrain.toml` or `configs/training.json`, two required unshipped preserved evidence artifacts, and six imported unavailable `mujoco`. This is an incomplete local research-test environment, not evidence of a hardware or controller fault. No dependencies were installed and no broad research run was attempted to resolve them; relevant inert native-status/attended cases were selected explicitly for the final passing suite. No full-suite or physical acceptance claim is made.

The passive deployed follow-up found a legitimate missing current native readback after an idle Native restart: both live hashes were absent while the original saved hashes validated. No live proof was reconstructed. A component snapshot now exposes a fresh `input_mode_qualification` map using one lazy-imported `studio.native_status` read for both existing mode-specific guards. Cached readiness remains a separate unchanged journal. The exact missing-live-readback false reason receives presentation code `CURRENT_NATIVE_READBACK_REQUIRED`; all other false reasons remain exact with generic `ATTENDED_QUALIFICATION_REQUIRED`.

Eight additional inert snapshot cases cover stale manual-ready and manual-blocked caches, retained original leader qualification, legitimate same/unknown-mode missing readback, safe other-mode continuity, unavailable service, one-read refresh and absence of lease/effect calls. The relevant suite above plus `tests/test_component_qualification_snapshot.py` passes **136 cases** (2.41 seconds). This is passive software verification only; valid saved calibration files do not establish a new live readback or satisfy the remaining physical check.
