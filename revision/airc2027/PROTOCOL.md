# AIRC 2027 revision protocol, version 1

Frozen on 28 December 2026, before any revision training run or production evaluation.

## Question
Does rescaling the inherited torque penalty by effort limits improve Unitree B2 flat-terrain planar
velocity tracking and survival under the original 1500-iteration budget? The claim is limited to B2 on
flat terrain. Training return is descriptive only, because the reward differs between arms.

## Cohorts
- **Replicate grid:** the eight Table I conditions, seeds 42, 0, 1 (24 policies). The original August
  2026 checkpoints could not be located, so these are retrained from commit `a67ee34`. The composed
  configuration of every condition matches the archived August one except for the checkout path.
  Published Table I is not replaced.
- **B2 pairs:** control and effort-scaled arms, seeds 42, 0, 1, 2, 3. Controls 42, 0, 1 are shared with
  the grid. 31 policies in total.
- Checkpoint rule: `model_1499.pt`, the last of 1500 iterations. Never selected by return.

## Intervention
Control: `w * sum_j tau_j^2`. Effort-scaled: `w * sum_j (L_Go2,j / L_B2,j)^2 * tau_j^2`, `w = -0.0002`.
Limits: Go2 23.5 N m; B2 hip and thigh 200, calf 320 N m. Ratios 0.1175 (hip, thigh), 0.0734375 (calf).
Nothing else changes. `test_effort_scaled.py` checks this in the live environment.

## Evaluation
- `eval_bank.json`: 64 episodes per policy. 12 forward, 12 lateral, 12 yaw-only, 12 combined, 16
  standing. One environment per episode, constant body-frame command, horizon 1000 steps (20 s).
- Deterministic actions, no observation noise, no pushes, nominal mass, robot friction 0.8/0.6 (ground
  1.0/1.0), default joint pose, zero initial velocity, fixed initial yaw. Heading control is off, so
  both workflows receive the same yaw-rate command. The command seen by the policy is asserted each step.
- Rough terrain: one common map, seed 2027. Box and noise ranges are the intersection of the ANYmal and
  Unitree training ranges. Start tiles are spread over rows 1, 3, 5, 7 of 10. Robots may cross tiles.
- Velocities: base frame, z up, read after physics and before auto-reset at 50 Hz. Terminal step included.
- Planar error `sqrt((vx-vx*)^2 + (vy-vy*)^2)` in m/s; yaw error `|wz-wz*|` in rad/s. Mean over an
  episode's valid steps, then over episodes. Start-up transients are included.
- **Primary:** planar error over the 36 translation episodes, and survival over the 48 moving episodes.
  Secondary: yaw error over the 48 moving episodes, standing results, torque diagnostics.
- Survival means no illegal base contact within 1000 steps. Every attempt stays in the denominator.
  Tracking error is conditional on time survived, so it is always reported with survival.

## Analysis
The training seed is the unit of uncertainty. Grid: seed values and mean +/- sample SD (n = 3). B2: per-seed
paired differences, mean, sample SD, and a 95% paired t interval (n = 5, assumes roughly normal
differences; imprecise at this size). No equivalence claims from overlapping intervals.

## Budget
Basis: August start times and a measured 0.89 s/iteration for B2 flat at 4096 environments. About 38 GPU
hours for 31 runs; evaluation about 0.5 to 2 minutes per policy. The five-pair design fits before 2 January.

## Known before freezing
- Evaluator checks used Fair-Morph-v2 (20,000 iteration) and untrained checkpoints. None are in the results.
- Those checks showed a Fair-Morph-v2 B2 flat policy, seed 42, with the original torque weight tracking at
  0.07 m/s with 64/64 survival. Its log shows failure near 1500 iterations and walking by 10,000. It also
  had a larger network and observation normalisation. So the B2 failure may depend on training budget.
- A policy that does not move scores about 0.73 m/s primary error with full survival.
- Failed runs resume once from the last checkpoint and are flagged. Terrain-curriculum state is not restored.

## Amendments
**Amendment 1, 30 December 2026.** Written after the first 31 runs were analysed and before any run below started.
- Seeds 2 and 3 are added to the seven grid conditions that lack them (14 runs, 45 policies in total), so every
  grid condition has the five seeds already used for the B2 pairs. Reason: reviewers asked for stronger
  uncertainty analysis.
- The number of seeds is fixed at five. All 14 runs are reported whatever they show, and none is replaced
  because of its result.
- Grid tables report mean +/- sample SD over n = 5, for training metrics as well as evaluation metrics. Seeds 42,
  0 and 1 reproduce the August 2026 values, so the five-seed table extends the three-seed one.
- Unchanged: training code (the `airc-revision` worktree), configurations, evaluation bank, metrics, checkpoint
  rule and the B2 paired analysis.
