# Agentic evolution of local driving code

**Completed December 8.** All 20 mutations came from one persistent Codex conversation using CLI 0.174.0. The host verified the same thread ID on all 20 turns, the resumed ID on turns 2–20, frozen code hashes, common track identities within each panel, and disjoint selection/assessment panels. The run lasted 14 minutes 38 seconds including the conventional parameter search and endpoint driving.

On 20 development tracks the initial controller scored 613.21 with 6 finishes. The matched parameter search scored 729.70 with 1 finish. The round-17 program scored 855.32 with 9 finishes. It exceeded the grid winner on every track and the starting driver on 12 of 20. The descriptive paired gain over the grid was +125.62, with a 95% track-bootstrap interval of [105.78, 145.40]. This comparison covers one lineage. [Russian Kiln results](../reports/agentic_local_2026-12-08/results.html) · [Full round log](../reports/agentic_local_2026-12-08/results.md) · [Selected controller](../reports/agentic_local_2026-12-08/winning_controller.py) · [Provenance](../reports/agentic_local_2026-12-08/provenance.json)

The user requested 20 iterations with a separate Codex GPT-6.2 Sol mutator, following the outer code-evolution loop of the workstation's Fixplain project. This is an additional CarRacing controller study. The existing programmed-simulator results and the larger paper plan retain their original scope.

The [December 9 same-track comparison](COURSE_DEFENSE_2026-12-09.md) joins
these three assessment arms with the October PPO conditions on exactly the same
20 track IDs. Round 17 beats the existing grid and finishes more often than
either competent direct PPO actor, but trails both on mean return; PPO with
21-candidate search leads on both metrics.

## What one iteration does

1. The host uses one persistent Codex CLI 0.174.0 conversation with model `gpt-6.2-sol` and high reasoning effort. It verifies all 43 packaged files against the campaign’s content-addressed runtime. The first mutation creates the thread. Each later turn explicitly resumes its saved ID with the last scored proposal and current incumbent. The runner checks the returned ID before accepting code.
2. The separate mutator returns a complete Python driving function and the reason for the change. It can reuse any archived program. The host saves the prompt, proposal, code digest, CLI events and model usage. A language-model call writes the challenger each round.
3. The host validates the math-only program, then drives six common training tracks with it. Fitness is mean official whole-episode reward. Higher fitness takes the lead. Ties keep the incumbent. Invalid and duplicate submissions stay in the archive and receive no fitness. A transport or scoring infrastructure interruption allows a retry of the same round.
4. After 20 rounds the host freezes the initial controller and both selected controllers. It evaluates all three on the first 20 development tracks. The assessment stays outside the mutator loop. The comparison uses the same fixed road reconstruction, sensor history, action rate and predictor for every controller.

This adaptation takes Fixplain's archive, challenger and measured-feedback workflow. The artifact is a restricted local driving program with arithmetic and conditional branches. Fixplain's judge–builder co-evolution, its per-trace diagnosis channel, its practice design, and PPO patient retraining are separate mechanisms. The CLI/model identifier and requested reasoning setting are pinned. The provider controls the model weights.

## Controller information and comparison

The shared predictor extracts a centreline from the 30 m visible road mask. Each candidate receives three local road offsets, visible forward extent, pure-pursuit steering, body velocities, yaw rate and the previous action. One action lasts four official frames. The controller has no environment handle or track identity. The mutator sees only training return, completion, observed forward speed, average gas and brake, plus public source history. No private rankings, hidden road, final-test data or true simulator states enter the loop.

Two comparisons answer different questions. The first is the starting constant-speed driver. The second runs a preset grid of five speeds and four steering gains. Both searches have twenty proposal slots, identical track panels and the same parent. The grid scores stay out of the mutator's feedback. Model-inference time is additional cost. The bounded campaign allows up to 246,000 native frames for selection and 60,000 for assessment, before recovery or verification overhead. Three endpoint evaluations remain charged even if two labels selected identical code.

## Campaign entry points

From the repository root, readiness and status are read-only:

```bash
uv run python scripts/agentic_local/campaign.py check
uv run python scripts/agentic_local/campaign.py status
```

The launch or resume command is below. Running it starts actual model calls and simulation work. The runner takes an exclusive campaign lock, checks the frozen source manifest, preserves incomplete attempts, and reuses finished runs.

```bash
uv run python scripts/agentic_local/campaign.py run
```

The [plan](../configs/campaigns/agentic-local-2026-12-08/plan.json) fixes the train stream, counts and acceptance rule. The [source lock](../configs/campaigns/agentic-local-2026-12-08/launch-lock.json) binds scoring code, controller source, orchestration, package lock and the plan. The CLI is loaded from the project’s read-only copy of the installed distribution under `runs/codex-runtimes/`. The [runtime manifest](../configs/campaigns/agentic-local-2026-12-08/runtime.json) records every file digest. The preliminary run used the earlier Fixplain 0.170.0 pin. Run data are written under `runs/agentic_local_20_continuous/`. Each evaluated program carries config, source, seeds, episode outcomes and costs. The lineage directory contains the mutation archive, parameter grid, frozen endpoint manifest, paired contrasts, `results.md` and a Russian Kiln results sheet `results.html` on completion.

## Readiness evidence and scope

Before the user directed the work to stop at readiness, a separate preliminary execution scored the starting program, the 20 grid settings and one live Codex mutation. The parent scored 478.97 mean return with 1/6 finishes; the mutation scored 691.79 with 0/6 on those same six training tracks. The second model request was interrupted before producing a scored challenger. The CLI receipt records 61.96 seconds for the first successful model request. This is historical bring-up evidence, including a different train stream and broader aggregate feedback. Its files stay in `runs/agentic_local/`. The prepared run uses a fresh namespace, different training stream and empty lineage.

Offline qualification exercises twenty synthetic proposals, pause/resume, the endpoint freeze, the parameter control, report generation and the controller interface. The live pilot verifies that the pinned separate model can emit a program that executes in the driving environment. Scientific inference from the completed campaign is limited to one adaptive lineage and a development panel previously used in this repository.

The user clarified that “like Fixplain” means one continuous mutator conversation. The earlier fresh-session production attempt stopped after three scored proposals during the fourth call. Its artifacts remain in `runs/agentic_local_20/`. The continuous campaign starts from the original controller in a separate directory.
