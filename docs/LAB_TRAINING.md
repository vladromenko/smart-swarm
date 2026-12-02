# Native research jobs

This bridge uses installed **LeRobot 0.6.1**, Torch **2.11.0+cu130**, official `LeRobotDataset`, policy factory and pre/post processors. The [official robot imitation pipeline](https://huggingface.co/docs/lerobot/il_robots) was consulted, then the installed interfaces were inspected. No native environment upgrade was performed.

Only the measured native CPU allocation is implemented in these recipes: float32, two Torch threads, existing Studio `cpu_compute` lease, no GPU allocation. One observed grant reported 12,232,142,848 available bytes; this is a timestamped admission observation, not a permanent capacity promise. Jobs are sequential. Live reservation, not a status receipt, establishes effective ownership.

| Profile | Dataset and initialization | Limit | Status |
|---|---|---|---|
| ACT reload smoke | Explicit synthetic native replay, seeded random tiny ACT, batch 2 | 4 total updates / 180 s | Exercised with pause/resume |
| Native ACT | Admitted successful native manipulation prefixes, train-only stats, ACT dim128/chunk24/execute6 | 5,000 updates / 7,200 s | Needs 10 independent train groups and separate validation |
| Native SmolVLA | Same eligible native cohort, verified cached SmolVLA and tokenizer/backbone | 2,000 updates / 7,200 s | Implemented, no optimization launched this pass; data and measured feasibility gates remain |
| Visual evidence | Role-scoped native histories, frozen ResNet18, separate causal GRU event/reveal variants | 120 opportunities per model / 1,800 s combined | Executable; technical fixture exercised; physical adaptation awaits admitted train/validation |

`CorpusOrder` shuffles reproducibly and interleaves groups and episodes, visiting every eligible row once per finite epoch. Exposure logs report draws, unique rows, episodes and independent groups. A short budget can still give incomplete coverage; reports expose this rather than claim quality. Native action chunks remain episode bounded with original masks, named wrist/top RGB, six native joint targets, units and native export lineage. Train-only normalization never opens validation/test for fitting.

Motor jobs save model, official processors, optimizer, scheduler, RNG, sample offset/exposure, corpus hash, initialization file hashes, precision/device, budget and selection rule. Total updates and cumulative wall time persist across resume. `progress.json` is atomic. `cancel.request` stops after the current bounded step; explicit compatible resume acknowledges the old request. Parent termination forwards shutdown to its own worker and releases its own native lease. Other jobs are not terminated. Ambiguous interrupted setup requires inspection; no automatic optimizer restart is promised.

Validation decodes every declared validation sample after controller reset, reports offline native action error and group-level means/range, and chooses the minimum mean group MAE with first checkpoint winning ties. Only best and latest model directories plus resumable optimizer state are retained. Each reload repeats full-cohort validation. Descriptive small-group ranges are not confidence bounds. The technical smoke intentionally reuses its training cohort and reports that overlap. No closed-loop success or generalization follows from this test. Physical execution still requires native checkpoint qualification and an attended STOP check.

```sh
PYTHONPATH=src "$LEROBOT_PYTHON" scripts/train_physical_motor.py \
  --corpus "$ADMITTED_CORPUS" --output "$RUN" --model act \
  --updates 5000 --wall-seconds 7200 --batch-size 2
# Resume the same run with the identical corpus, initialization and total budget:
PYTHONPATH=src "$LEROBOT_PYTHON" scripts/train_physical_motor.py \
  --corpus "$ADMITTED_CORPUS" --output "$RUN" --model act \
  --updates 5000 --wall-seconds 7200 --batch-size 2 --resume
```

For the technical recipe add `--technical --updates 4 --wall-seconds 180`; `--stop-after 2` creates the recovery boundary. For SmolVLA use `--model smolvla --updates 2000 --weights "$SMOLVLA_CACHE" --backbone "$VLM_CACHE"`, on the same cohort after compatibility/admission checks. These variables refer to configured existing files, not downloaded replacements.

The evidence entry point prepares only train/validation. Causal readers copy private RGB, permitted state/history/messages/grants and no evaluator or supervision directories. Features and labels are separate hashed artifacts. Unknown intermediate and terminal labels remain masked. Priors come from training groups. Both event-only and event-plus-reveal heads are trained separately, validated on the full declared validation cohort and checkpointed using predeclared group terminal NLL; temperature and inspection threshold selection use validation only. The final test input directories are not opened.

Evidence jobs now save atomic `resume.pt` with both heads' latest optimizer/scheduler state, independent Torch/Python RNG, sampler exposure, selected checkpoint and cumulative elapsed time. Resume requires identical corpus, frozen encoder, prepared features, supervision, source/model identity and total update/wall budgets. Use the same command with `--resume`; `--stop-after 1` creates a bounded recovery boundary. An explicit resume acknowledges only the cancellation marker present when recovery begins. New cancellation remains effective. `resume_run_id` on the existing evidence recipe resumes that owned run. Historical selected-weight-only jobs remain intact and cannot manufacture optimizer state. Prepared inputs may be reused only when their hashes match the requested corpus, encoder and technical/physical namespace.

```sh
PYTHONPATH=src "$LEROBOT_PYTHON" scripts/train_visual_evidence.py \
  --corpus "$ADMITTED_EVIDENCE_CORPUS" --weights "$FROZEN_RESNET18" \
  --data "$PREPARED_FEATURES" --output "$RUN" --updates 120 --wall-seconds 1800
# Explicit compatible continuation with the same total budgets and prepared inputs:
PYTHONPATH=src "$LEROBOT_PYTHON" scripts/train_visual_evidence.py \
  --corpus "$ADMITTED_EVIDENCE_CORPUS" --weights "$FROZEN_RESNET18" \
  --data "$PREPARED_FEATURES" --output "$RUN" --updates 120 --wall-seconds 1800 --resume
```

`--technical` admits labelled MuJoCo/replay material to a separate smoke scope. It never creates physical admissions. Complete F6 input signatures and private features are checked, alongside a resolvable control. Metrics separate unresolved/resolvable histories, inspection/answer counts, Brier score and NLL. This is independent of motor convergence and of the laboratory assistant. Always inspect is reported explicitly and does not pass as useful uncertainty.
