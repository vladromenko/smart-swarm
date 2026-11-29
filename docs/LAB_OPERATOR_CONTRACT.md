# Additive Smart Swarm operator metadata v1

The unchanged `homebrain.lab.v1` schemas permit project metadata in `TaskCard.native.operator` and `SessionSnapshot.project_state.operator`. `smart-swarm.operator.v1` describes scientific phases without adding a UI or changing native authority. Its proposal and regression fixtures are published through `HOMEBRAIN_LAB_HANDOVER_DIR`. Rendering and transport integration remain the integration owner's responsibility. No claim that both ends have consumed the proposal is made.

Fields include task kind, allocation/attempt/parent identities, native recording identity, ordered/current phases, current instructions, exact recommended action and prerequisites, participants, permitted control target, preparation profiles, required streams, capture state, observation choices, event/annotation time authority, pending/reconciliation work, source/freshness and next eligible allocation. Participant availability is explicitly cached with its age or unknown; existing native status must be checked before control. Setup diagrams are task-specific. Fixed evidence capture never grants keyboard motion to a witness robot.

`component_pilot` has no story family or story markers. Legacy component journals project to this type without rewriting their original data. They need no distributed station qualification. The integration should use task kind rather than infer semantics from the presence of a filename or `markers`. A new attempt prepares the existing native dataset automatically after the operator selects Prepare; it does not start recording or enable control.

Relocation marks use Explorer timing while Studio is idle. They must not require the Studio writer. A native event boundary and later annotation timestamp are distinct. A native completed save binds by exact episode ID and frame/manifest hashes independently of story markers. Finish calls the installed `/api/lab/record/finish` with dataset and native session identity, preserving its ownership fence. A save request is not a completed save.

Replacement action: `replace_attempt`, arguments `{"reason_code":"technical_invalidity"}`. Only retained incomplete/rejected attempts qualify. Original bytes remain untouched. The durable registry assigns a fresh attempt, parent allocation, source group, split and `smart-swarm-replacement-rule-v1`. Frozen study descendants require this explicit frozen rule. A consumed test decision is not repeatable for outcome selection. Complete valid task failures remain useful evidence and cannot be replaced through this action.

Progress scopes: `component_pilot` 4, `development` 24, `study` 320 (160/40/120 train/validation/test), `paired_control` 48 (24 pairs). `all.source_groups.scopes` contains separate canonical progress records. Counts distinguish saves, technical validity, scientific admission, failed outcomes, assisted records, eligible motor prefixes and outstanding replacements. Planned denominators are not accepted data.

Read-only assistant method `inspect` accepts `target` and one `field`: explanation, next_action, progress, participants, missing_evidence or recording. Results use `operator_context_only` with source, timestamp and freshness. They are never private research policy inputs. `job_status` and explicit `job_cancel` address only validated owned run IDs. Cancellation writes a request for the existing worker; it neither kills unrelated processes nor establishes compute ownership. Existing native reservation remains mandatory.

Integration-owner acceptance fixtures:

- `fixtures/lab/operator-workflow-v1.json`: seven component states and a retained replacement, explicitly technical.
- `fixtures/lab/relocation-studio-idle.json`: mobile observation permitted with Studio idle.
- `tests/test_lab_operator_workflow.py`: source-preserving replacement, saved counts, unknown timestamps, geometry invalidation, scoped inspection and cancellation.
- `scripts/rehearse_lab_gateway.py`: actual common HTTP router and actual peer subprocess using isolated technical journals and passive real native readiness.

Remaining integration gates: render operator metadata and replacement; allow mobile marks with Studio idle; clear camera-recheck after asynchronous successful confirm_station; keep component-only geometry/preflight independent of mobile qualification; admit the evidence recipe using its own corpus eligibility rather than the motor gate. The former component KeyError is absent from the currently inspected dirty integration source. The old SQLite INSERT error was already fixed and is not a current blocker.
