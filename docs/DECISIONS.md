# VERIFLOW Decision Log

Append-only. Each entry records a date, the decision, its evidence, and what it locks. Entries are never edited after confirmatory data exist; corrections are added as new entries.

---

## D0: Gate 0 (novelty): PASS with modification. 2026-10-31

**Evidence:** `VERIFLOW_MASTER_PLAN.md` §5–6. Full-text audit (arXiv API + PDFs) of Egashira et al. 2605.02909, Rad et al. 2601.04411 and Moya et al. 2609.35677, plus 14 further papers.

**Findings:**
- No paper found holds the aggregate FPR (under a reference distribution) and TPR fixed while varying the per-error-mode false-acceptance distribution.
- Rad et al. assume block symmetry across bad modes.
- Egashira et al. already establish that outcomes are not determined by aggregate FPR or Youden's J.

**Decision:** VERIFLOW proceeds with the modified question (§2). V is the primary statistic. f_max, trigger×conditional advantage, V_q2, κ3 and the CGF plug-in are pre-declared competitors. The original title is retired.

**Caveat:** WebSearch was unavailable, so the search covered arXiv only. A Scholar/Semantic Scholar sweep is still owed; if it finds a matched-rate dispersion RLVR study, re-open Gate 0.

## D1: Fixed conventions. 2026-10-31

1. The primary aggregate FPR is weighted by the frozen census distribution q_ref, not by q(t) and not macro-averaged.
2. f_U = F̄ and f_I = 0 in every configuration.
3. τ is identical across matched configurations.
4. The primary outcome is the logit of mean held-out greedy accuracy over the window [T/2, T].
5. The inferential unit is the verifier configuration.

## D3: Gate 1 (mathematics): PASS. 2026-11-01

See `docs/GATE1.md`. Props 1–7 are verified numerically (21 tests). Regime structure: V dominates at short horizon under natural PG, f_max at long horizon; the CGF is exact. Vanilla PG is poorly predicted early, and V_q2 is relevant there. **Locks:** V stays primary; the competitor set is unchanged.

## D4: Verifier randomness uses a SHA-256 PRF. 2026-11-01

`verifiers/noisy_verifier.py` derives each uniform from SHA-256 of (verifier_seed, run_seed, step, prompt_id, sample_idx). The plan said "Philox". A hash PRF has the same required properties (counter-based, keyed, replayable, independent of global RNGs) and is simpler to replay from logs. Tested in `tests/test_verifiers.py`.

## D5: Gate 2 (simulation): PASS. 2026-11-01

See `docs/GATE2.md`. In 9 dynamics settings × 3 horizons, adding V to f_max reduced leave-one-config-out error in 27/27 cells (all bootstrap CIs exclude 0). The V coefficient given f_max was negative in all families. **Locks:** V primary (no switch to V_q2); the CGF predictor kept as H3; the horizon must be fixed from the pilot before the grid.

## D6: Phase 3 construct tooling complete; one construct risk flagged. 2026-11-01

Taxonomy v1, parser, splits and noisy verifier are implemented and tested. Synthetic recovery is 100 % for all designed modes at n = 5 and 8.

**Flag:** 32–53 % of injected dropped-carry errors also match the one-digit-slip rule (expected: a single dropped carry changes one digit by one). If the real-census ambiguity for CARRY/DIGIT exceeds 10 % (§9.3.3), merge them into one mode CARRY∪DIGIT, decided at Gate 3 before any configs are generated. TRUNC and DIGIT are primary in 92–98 % of injections; the remainder match a higher-priority rule.

## D2: Task choice. 2026-10-31

The task is two-operand integer addition, not ETH's decimal chain-sum. The reason is construct validity of the deterministic taxonomy. Direct numerical comparison with Egashira et al. is therefore not possible; a replication of one of their configurations is an extended-design item.

## D7: Phase 4 tooling complete (CPU-verified); cluster policy surveyed read-only. 2026-11-02

**Implemented and tested:** census core + watchdog-free orchestration (`experiments/census_core.py`, `experiments/base_mode_census.py`, mock backend for CPU end-to-end runs), §9.3 gate evaluator (`experiments/check_construct_gate.py`, refuses to freeze mock data), manifest machinery (`scripts/manifest_lib.py` etc., schema-tested), preflight/gpucheck (`scripts/preflight.py`, `scripts/gpucheck.py`, slurm/preflight.sbatch, slurm/gpucheck.sbatch), census sbatch, isolation guard (`scripts/preflight.check_isolation`, `tests/test_isolation.py`). `configs/model/*.yaml` pin Qwen2.5-0.5B-Instruct @ `7ae557604adf67be50417f59c2c2f167def9a775` and Qwen2.5-1.5B-Instruct @ `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` (both verified against the HF API on 2026-11-02, Apache-2.0). `configs/locked/prompt.lock` + `taxonomy.lock` payload hashes recorded. GPU-versions of deps (torch≥2.6, transformers≥4.56.2) live in the `gpu` dependency group; TRL/vLLM wait for Phase 5.

**Cluster survey (read-only only, no job submitted):** see `docs/CLUSTER_POLICY.md`. Node sit-gpu has 2 GPUs, 96 CPUs, 515 GB RAM, MaxTime infinite. One GPU was held by the user's own `p12-exploratory` job; VERIFLOW arrays therefore throttle to `%1`. GPUs' driver version and bf16 support are gated on `veriflow-gpucheck`, not assumed.

**Not yet done (needs the cluster):** the real census for n=5..10, the q_ref.lock freeze, and the manual audit (§9.3.6). Gate 3 remains open.

## D8: Real census run; Gate 3 FAILS at ladder step 1; q_ref NOT frozen. 2026-11-03

**Executed on SIT HPC** (`~/VERIFLOW`, branch `phase4/hpc-ready`): preflight job 3590 (124 tests green, isolation ok), GPU check 3591 (failed: NVML mismatch, see below), GPU check 3593 (pass), census jobs 3594–3597, 3600, 3602 (n = 5…10; 3598/3599 crashed, see GATE3.md). Each census takes about 66 s of generation (8,000 samples) and about 72 s of job time on one L40. Peak VRAM is about 2.1 GB and the run directory is 1.6–2.4 MB. Cost for all six n is about 0.12 GPU-h, far below the §11 estimate of 0.2–0.5 GPU-h *per n*.

**Result:** every n fails §9.3.1 (coverage 0.02–0.09), §9.3.2 (0–1 modes ≥ 5 %), §9.3.3 (ambiguity 0.12–0.18) and the §9.1 accuracy window (0.015–0.176). Only §9.3.4 TV passes. No n is selected, `q_ref.lock` is not written and no audit is exported. Table and diagnosis: `docs/GATE3.md`, evidence in `docs/gate3_census_comparison.json`.

**Fixes made before or while running (none changes a research definition):**
- Census sampling now overrides Qwen2.5's shipped `generation_config` (`repetition_penalty=1.1`, T=0.7, top_p=0.8, top_k=20). Without this, `repetition_penalty` 1.1 would have silently applied and the census would not be §11's pure T=1.0/top_p=1.0 sampling. The census refuses to run if any shipped sampling default is left un-overridden.
- The parsed answer is stored as a string (int64 overflow at n ≥ 9), and raw generations are persisted before classification.
- The manifest's `prompt_template_sha256` now holds the template hash. It used to hold the census-split hash, which is now `census_prompts_sha256`.
- Each census job gets its own run id (`n<N>_s<seed>_j<jobid>`); an existing run directory is never overwritten.
- `preflight.sbatch` syncs the `gpu` group. A bare `uv sync --frozen` would uninstall torch.
- Audit validity: `AMBIG` agrees only with rows the classifier also found multi-rule. Previously an all-AMBIG audit scored 0 % disagreement. The q_ref lock refuses a missing manifest or an unpinned revision, and records the model revision, prompt/taxonomy hashes, Slurm job and git commit.

**Open decision (researcher):** the §9.3 ladder's next permitted step is an answer-only prompt. That needs (a) a new prompt template, which becomes `prompt.lock` v2, and (b) a max_new_tokens choice. 45 % of all v1 generations hit the 128-token code default, and §11 ties the cap to the not-yet-fixed training max_completion_length. Neither is predeclared, so neither was improvised. The DIGIT-only designed mass and U ≥ 15 % at n ≥ 6 make it likely that a format fix alone cannot reach 70 % coverage beyond n = 5. In that case the ladder continues to subtraction, then M = 3, then the kill rule.

## D9: Prompt v2 (answer-only) and max_new_tokens = 256, locked before any v2 data. 2026-11-03

Approved by the researcher after D8. This is the §9.3 ladder's answer-only-prompt step.

- Template v2: `Compute {a} + {b}.` / `Reply with only the final answer, exactly in the form` / `Answer: <integer>`. `prompt.lock` payload sha256 `918a83d3…e492a8`, template sha256 `5cd38864…6261c5`. v1 is kept as `PROMPT_TEMPLATE_V1` and in git history; v1 runs are evidence only and can't be selected.
- `max_new_tokens = 256`, recorded in `prompt.lock`. It becomes the training `max_completion_length` (§11).
- Unchanged: census split operands, seeds, 2,000 × 4 sampling, T=1.0/top_p=1.0/top_k=0/repetition_penalty=1.0, taxonomy v1 (`taxonomy.lock` hash unchanged), gate thresholds, §9.1 selection rule.
- No further wording variants are tried on census data. If v2 fails, the ladder continues to subtraction.
- Run ids: `n<N>_p2_s20261102_j<job>`.

## D10: Prompt v2 census also fails Gate 3 at every n; q_ref NOT frozen. 2026-11-03

Jobs 3610–3615 (n = 5…10, commit `6c04e29`, preflight 3609) all completed and verified. Every n fails §9.3.1/9.3.2 and §9.1. Ambiguity also fails at n=5. Base accuracy is 0.001–0.024 and coverage 0.003–0.014. 95–97 % of errors are `I`, and about 98 % of those are a bare integer with no `Answer:` prefix: the model obeys "only the final answer" literally. Ladder step 1 (different n, answer-only prompt) is exhausted. Details: `docs/GATE3.md`, `docs/gate3_census_comparison_p2.json`.

Not done, because each is a protocol choice: accepting a bare-integer completion (taxonomy v2, invalidates all censuses), moving to subtraction (ladder step 2, likely to hit the same format failure), or applying the stop rule. No audit was exported and `q_ref.lock` does not exist. Phase 5 must not start.

## D11: Taxonomy v2: a bare-integer completion is parsed as the answer. 2026-11-03

Approved by the researcher after D10. **Chosen after seeing the prompt-v2 outputs** (about 98 % of v2 `I` errors were a bare integer). This is a post hoc parser decision and must be disclosed as such. It is fixed once and is not tuned further.

- Rule: with no `Answer:` line, a completion that is exactly one integer (same integer grammar as before; surrounding whitespace, `*`, backticks, `$`, `\boxed{}` and one trailing period stripped) is the answer, with parse status `ok_bare`. Prose ("The answer is X"), several numbers, working, or an empty completion stay `I`.
- Unchanged: classes, priority, every error-mode rule, multi-hot ambiguity, gate thresholds, prompt v2, max_new_tokens 256, sampling, split and seed.
- `TAXONOMY_VERSION = v2`; `taxonomy.lock` payload sha256 `f4bf0f24…eb575d`. All v1-taxonomy censuses are invalid for selection and are kept as evidence. Synthetic recovery (§9.3.5) was rerun: green.
- Fresh GPU census runs: `n<N>_p2t2_s20261102_j<job>`.

## D12: Phase 4 complete; Gate 3 FAILS; q_ref NOT frozen. 2026-11-03

Final configuration: prompt v2 + taxonomy v2, jobs 3620–3625 (commit `47fa0d2`, preflight 3618). All six runs were verified, and none passes. The only n inside the §9.1 window is n = 5 (acc 0.344). It has coverage 0.416, 2 designed modes ≥ 5 % (DIGIT 0.295, CARRY 0.120) and ambiguity 0.235, with U = 0.552. U rises to 0.965 at n = 10. ECHO/TRUNC/TRANS are ≤ 0.002 everywhere. Split-half TV ≤ 0.022, so the estimates are stable and the failure is real.

**Gate 3 verdict: FAIL.** No n is selected, `q_ref.lock` is not written and no audit was exported. Phase 5 (GRPO) must not start on this design.

Ladder position: step 1 is exhausted. Step 3 (M = 3) is unreachable because at most 2 designed modes reach 5 %. For addition on Qwen2.5-0.5B-Instruct, the §9.3 stop condition (fewer than 3 designed modes at 5 % mass) holds at every n. The one remaining step before the stop rule is 2-operand subtraction (step 2). It requires a subtraction taxonomy (borrow-drop rule, sign handling, synthetic-recovery tests) that the master plan does not define, so it is a new design decision, not a continuation of Phase 4. Options for the researcher: (a) define and run the subtraction step; (b) apply the stop rule and revisit the task, model (e.g. 1.5B replication) or design; (c) amend §9.3, which would be a protocol change requiring disclosure.

Measured cost: 18 censuses plus 3 preflights plus 2 GPU checks, about 0.2 GPU-h total on one L40.

## D13: Ladder step 2: 2-operand subtraction, locked before any subtraction data. 2026-11-03

Approved by the researcher after D12.

- Task: `a - b` with both operands n-digit and a > b (pairs with a = b dropped). Splits come from the seed namespace `sub|<split>` with the same sizes and disjointness rule. Addition splits are bit-identical (tested).
- Prompt: the v2 wording with `-` (`prompt_sub.lock` payload `99b4bc16…e0b8e`), max_new_tokens 256, taxonomy-v2 parser (bare integers accepted).
- Taxonomy `sub-v1` (`taxonomy_sub.lock` payload `a02392c2…52a16`): C, I, ECHO, **BORROW** (a non-empty subset of borrows dropped: the column still adds 10, the next column is not decremented; enumerated over the borrow tree), TRUNC, TRANS, DIGIT, U. It is a strict mirror of the addition taxonomy.
- U-only diagnostics, never designed modes and never in a gate statistic: OPSWAP (a+b), NEG (b−a), SFL (smaller-from-larger per column).
- Synthetic recovery ≥ 99 % for every designed mode at n = 5, 8 (`tests/test_subtraction.py`).
- Unchanged: sampling, 2,000 × 4 per n, n = 5…10, every §9.3 threshold and the §9.1 selection rule. Run ids: `n<N>_sub_p2t2_s20261102_j<job>`.
- Known risk, predeclared: a single dropped borrow is also a one-digit slip, so BORROW∩DIGIT ambiguity is expected (as CARRY∩DIGIT was).

## D14: Gate 3 verdict: STOP (§9.3 kill rule). Phase 4 closed. 2026-11-03

Subtraction census jobs 3627–3632 (commit `36de395`, preflight 3626) all completed and verified. Every n fails, with base accuracy 0.013–0.150, coverage 0.05–0.38, at most 2 designed modes ≥ 5 % (DIGIT, BORROW), ambiguity 0.13–0.17 and U 0.55–0.90. About 99.6 % of U errors match none of the OPSWAP/NEG/SFL diagnostics.

Across all 24 real censuses (addition ×3 configurations, subtraction ×1; n = 5…10) no n has 3 designed modes at ≥ 5 % mass. Ladder step 3 (M = 3) is unreachable. The §9.3 stop condition holds: **the matched-heterogeneity design cannot be built on Qwen2.5-0.5B-Instruct with two-operand integer addition/subtraction under the predeclared taxonomy.** This is the plan's kill rule (§27), not a tooling failure: split-half TV ≤ 0.022 everywhere, so the q estimates are stable.

Consequences: no `q_ref.lock`, no manual audit, Phase 5 (GRPO) does not start on this design. Any continuation is a new pre-registered design, e.g. a different base model (the pinned 1.5B replication model), a different task, or a revised §9.3. It must be logged as a protocol amendment before any data are collected.

Total compute for Phase 4: 24 censuses, 6 preflights and 2 GPU checks, about 0.3 GPU-h on one L40.

## D15: Amendment 1: taxonomy v3 (outcome-based partition) and fresh split seed 20261104. 2026-11-03

Full text: `docs/AMENDMENT_1.md`, logged before any v3 data. The taxonomy is an exhaustive, disjoint partition of wrong answers: I, NEG, LEN, ONE_HI, ONE_LO, MULTI. It was chosen after the exploratory censuses (disclosed). The confirmatory census uses a new split seed, 20261104. Thresholds, selection rule, prompt v2, parser v2 and sampling are unchanged. Stop rule: if Gate 3′ fails, the GPU arm ends (Track B).

## D16: Gate 3′ automated criteria PASS at n = 5; audit pending. 2026-11-04

Fresh-split census (Amendment 1, seed 20261104), Qwen2.5-0.5B, jobs 3640–3645, commit `ffa27a7`. Selected run `n5_v3_s20261104_j3640`, with base accuracy 0.349 and q_ref:
- LEN 0.162, MULTI 0.420, ONE_HI 0.181, ONE_LO 0.206;
- NEG 0.000, merged into LEN per Amendment 1;
- I 0.030.

Coverage is 0.970, ambiguity 0 and split-half TV 0.0177. The q_ref reproduces the exploratory estimate. The blinded 200-row audit was exported (`audit/gate3v3_n5_s20261104_j3640/`, key kept on the cluster), and `q_ref.lock` will be frozen only after the researcher's judged audit shows ≤ 5 % disagreement.

The 1.5B secondary census (jobs 3647–3652) fails split-half TV within the accuracy window (n = 8: 0.039; n = 9: 0.050). The replication arm's design (larger census or descriptive-only) is decided before Stage 5.

Report jobs 3646/3653 crashed formatting the Markdown table (taxonomy v3 has no U) after writing the selection and audit. The formatter was fixed (`508fefa`) and the tables were regenerated; the audit files were verified byte-identical.

## D17: Phase 5 training stack fixed; Gate 4 PASS. 2026-11-04

TRL 1.17.1 is pinned (exact). The backend is HF generate, with no vLLM: NVML is broken on sit-gpu and vLLM conflicts with torch < 2.9. All GRPO settings are pinned in `configs/base.json` (dapo, β 0, group scaling, G 8, 32 prompts/step, neutral sampling asserted at run start, fp32 master weights + bf16 autocast, AdamW, constant LR). Smoke job 3667 passed all 17 checks (resume, exact verifier replay, realised = configured rates). Bench job 3669: 1.09 s/step at G = 8, about 0.16 GPU-h per 500-step run, standard 64-run grid ≈ 10 GPU-h. Details: `docs/GATE4.md`. Open before Stage 3: F̄*/τ* values, q_ref.lock (audit), and the 1.5B arm design.

## D18: F̄* = 0.3 and τ* = 0.9 fixed for the pilot and grid. 2026-11-04

Chosen by the researcher before any pilot data, from Claude's proposal. These are the Gate 2 simulation values (GATE2.md), so the simulation evidence on V vs f_max applies to the same operating point. The matched arm uses F̄ = F̄* and τ = τ* for every configuration. The auxiliary arm uses F̄ ∈ {0.15, 0.45} (0.5× and 1.5× F̄*, §14). Recorded in `configs/base.json`.

## D19: Pilot rules pre-declared (Stage 3). 2026-11-04

Logged before any pilot data. Implemented in `experiments/make_pilot_configs.py` and `experiments/pilot_select.py`, tested in `tests/test_pilot.py`.

**LR pilot.** Homogeneous verifier (minimum dispersion at F̄* 0.3, τ* 0.9) × lr ∈ {5e-7, 1e-6, 3e-6}, plus a perfect verifier (τ 1, every f 0) at lr 1e-6, the middle LR (§13 leaves its LR unspecified). Seed 1, 800 steps, eval every 50.

**LR choice** (§13 says "choose the LR" without a rule): pick the highest mean greedy eval accuracy over steps 400–800. A tie within 0.005 goes to the smaller LR. A run below 0.01 accuracy for 3 consecutive evals is ineligible.

**Horizon T.** The §13 rule (90 % of the maximum gain, rounded up to a multiple of 50) with a floor of 100, so the window [T/2, T] holds at least two eval points.

**Heterogeneity pilot.** 4 configurations × seeds {1, 2, 3} at the chosen lr and T:
- V floor;
- V at 50 % and 90 % of the feasible range (f_max free);
- f_max = 0.95 at the minimum feasible V for the mode with the lowest such V.

Generator seed 20261106. Pilot data are exploratory and excluded from the confirmatory set (§13).

## D20: Gate 3′ audit performed by Claude, not by a person; q_ref.lock frozen. 2026-11-05

**Provenance, stated plainly.** §9.3.6 calls for a manual audit by a person. The researcher did not fill it in. On 2026-11-05 they instructed Claude (Opus 5.5) to "audit on behalf of me and continue". All 200 judgments in `audit_completed.csv` were made by Claude. **The researcher has not reviewed them.** It was not a human audit, and it was not human-reviewed. Any manuscript or pre-registration must describe it this way.

**Method.** Claude worked from `audit_instructions.md` and `audit_sample.csv` (SHA-256 `e76ac745…4403`) only. It did not open `audit_key.csv` (`7cedc4a9…08eb4`), `classification.parquet` or `gate3.json` before validation. 188 rows are bare integers and were labelled by a rule implementation written from the instructions (`audit/gate3v3_n5_s20261104_j3640/tools/ai_label.py`). Claude judged the 12 other rows individually, recorded a reason for each in the script, and cross-checked them against the rules. AUD-0003 (`1,982,300`) was flagged as an interpretive call before validation: it was labelled I under a strict reading of "nothing but one integer", where a lenient reading would give LEN.

**Limitation.** The rule implementation is a second implementation of the same written rules the classifier follows. The audit is therefore close to a differential test of the classifier code. It does not check whether the rules match a human reader's judgment the way §9.3.6 intends.

**Result.** `validate_audit()` found 1 of 200 rows in disagreement (0.005, threshold 0.05). The disagreeing row is AUD-0003, and its judgment was not changed after validation. The automated criteria were recomputed from the census artifacts: coverage 0.970, mass 4 modes, ambiguity 0, split-half TV 0.0177, base accuracy 0.349. All pass.

**Lock.** `configs/locked/q_ref.lock` was frozen on the cluster at 2026-11-05T12:22:34 by `freeze_qref()` called directly. `main()` was not used because it rewrites the audit sample and key. The sample and key hashes were the same before and after. Lock sha256 `2c34f6d2…d5cb` (file SHA-256 `737aab73…076f8f`), run `n5_v3_s20261104_j3640`, Slurm job 3640, Qwen2.5-0.5B-Instruct revision `7ae55760…a775` (the pinned revision), taxonomy-v3 lock `6b1ebdf9…8069`, prompt lock `918a83d3…92a8`, q_ref.json `f3b607c5…f196`.

**Open for the researcher.** The researcher may re-do or review the audit themself before the pre-registration is posted. If a human audit changes the pass/fail outcome, the lock and every configuration generated from it are invalidated.

## D21: LR pilot analysed; lr = 5e-7, T = 100, eval every 10 steps; Gate 5 rule made operational. 2026-11-07

Logged before any heterogeneity-pilot run was submitted.

**LR pilot (exploratory, §13).** Slurm array 3707 (tasks: 0 = job 3708 lr 5e-7, 1 = 3712 lr 1e-6, 2 = 3724 lr 3e-6, 3 = 3707 perfect verifier at lr 1e-6), commit `c934930`, preflight 3706, 800 steps each, all `status: completed`, peak VRAM ≈ 26 GB on one L40, ≈ 932 s training per run. Not rerun. `experiments/pilot_select.py` (the D19 code) was run on the cluster on these outputs and wrote `configs/pilot/selection.json` and `configs/pilot/runs_het.csv`:
- window means of greedy accuracy over steps 400–800: 5e-7 → 0.8827, 1e-6 → 0.8692, 3e-6 → 0.7696; none diverged;
- **lr = 5e-7** (it leads 1e-6 by 0.0135, more than the 0.005 tie band);
- **T = 100**: the chosen run reaches 90 % of its maximum gain by step 100 (accuracy 0.408 at step 0, 0.81 at 50, 0.844 at 100, maximum 0.89), so the 100-step floor binds. The confirmatory window is [50, 100].

**Observation (exploratory, not a test).** Accuracy saturates fast: most of the gain arrives within 50 steps. At lr 1e-6 the perfect verifier ends only slightly above the homogeneous noisy verifier (window mean 0.881 vs 0.869). The mode mix q(t) drifts even under the perfect verifier (ONE_HI 0.16 → 0.46 at step 800), so Gate 5 must compare configurations against the homogeneous config, not against a flat q(t).

**Eval cadence: 10 steps (was 50).** With T = 100, eval every 50 puts only 2 points (50, 100) in the outcome window. For every heterogeneity-pilot run and every confirmatory run, `eval.every` = 10 (passed as `EVAL_EVERY=10` to `slurm/grpo_array.sbatch`, recorded in each manifest's `args`). That gives 6 window points and q(t) every 10 steps. Eval size (1,000 greedy + 1,000 sampled) is unchanged. This deviates from §14's "q_k(t) every 50 steps" and is fixed before the data it affects; the schedule stays identical across runs, as §14 requires. The LR pilot keeps its 50-step cadence and is not rerun.

**Disclosed property of the trainer.** `training/train_grpo.py::_generate` calls `torch.manual_seed(seed)` for each eval (seed = run seed for greedy, run seed × 100003 + step for the sampled census) and does not restore the global RNG. Training rollouts after an eval therefore draw from a stream re-seeded by the eval. A run is a deterministic function of (config, seed, eval cadence). Checkpoints store the RNG after the eval, so resume stays exact. The code is not changed (Gate 4 validated it). The cadence is fixed for all compared runs, so no comparison is confounded, but results at another cadence would differ draw-by-draw.

**Gate 5 rule (operational form of §27), implemented in `experiments/gate5.py` and tested in `tests/test_gate5.py`, both committed before the data:**
- per run: G = log-growth of the config's most-accepted designed mode (argmax f, U and I excluded) in the sampled eval-mode census from step 0 to T (ε = 1e-3); F = realised acceptance rate of wrong rollouts over steps [T/2, T] from the verifier log; Y = window-mean logit accuracy;
- contrasts with the homogeneous config v0 (3 seeds each): D = ΔG for the same mode, dF = ΔF, with SE of a difference of seed means;
- engaged on D if |D| > 2 SE and |D| ≥ 0.10; engaged on F if |dF| > 2 SE and |dF| ≥ 0.02;
- **Gate 5 fails iff no non-homogeneous config is engaged on D and the high-V config is not engaged on F.** On failure: one horizon extension to T' = 200 (12 new runs); if it still fails, the GPU arm stops (§27, Track B).
- Accuracy differences are reported but do not enter the gate (a null is a result, not a kill). Three seeds are descriptive, never significance (§13).

**Resources (from 2026-11-07).** VERIFLOW uses at most one L40 and 4 CPUs: arrays are submitted with `--cpus-per-task=4 --nice=1000 --array=…%1`, after checking `squeue` and node GRES. One GPU is always left for ErrorEcho.

## D22: The researcher reports reviewing the 200 Gate 3′ audit labels. 2026-11-07

On 2026-11-07 the researcher stated, through the conversation with Claude, that they have reviewed the 200 audit labels in `audit/gate3v3_n5_s20261104_j3640/audit_completed.csv` that Claude produced (D20). They did not report a change to any label. This is the researcher's statement as relayed in the conversation, not a signed record. The judgments in the file are still Claude's (D20).

Re-validation on 2026-11-07 from the frozen files: `validate_audit()` → 200 rows, 1 disagreement (AUD-0003), rate 0.005 ≤ 0.05, pass. Hashes unchanged: `audit_sample.csv` `e76ac745…4403`, `audit_key.csv` `7cedc4a9…8eb4`, `audit_completed.csv` `6bf48840…f101`, `q_ref.lock` file `737aab73…6f8f` (lock sha256 `2c34f6d2…d5cb`). The lock stays valid. Manuscript wording: "labels produced by an AI assistant from the written rules and reviewed by the researcher".

## D23: Power-analysis method fixed before the heterogeneity data (§15). 2026-11-07

Implemented in `vf_stats/power_sim.py`, tested in `tests/test_power_sim.py`, committed before any heterogeneity-pilot output existed. §15 fixes the H1 model (OLS with HC3, configs as units, 2 seeds) and the R rule. The open choices are fixed here:
- **Seed SD σ_s:** pooled within-config SD of Y over the 4 × 3 heterogeneity-pilot runs.
- **Config SD σ_r (conservative):** all between-config spread in the pilot counts as noise, floored at σ_s: σ_r = max(√max(var(config means) − σ_s²/3, 0), σ_s).
- **Effect size:** from the Gate 2 shared-policy outputs, per setting × family, at the earliest simulated horizon where the homogeneous verifier reaches 90 % of its maximal accuracy gain (the pilot's T rule). ρ = β_V · (V range) / (homogeneous logit gain). Computed now: median ρ = −0.407 over 54 setting × family cells (per setting −0.09 to −0.54); pessimistic |ρ| (25th percentile) = 0.251. Real effect β_V = ρ × (pilot v0 mean Y − logit(step-0 accuracy)) / (real V range). The pilot's own β_V estimate is not used, because 4 configs × 3 seeds cannot support it (§13).
- **Design:** R configs drawn per replicate from the standard grid generated from `q_ref.lock` (V fractions {0, .25, .5, .75, 1} × f_max {free, 0.6, 0.95}, 3 per cell, plus homogeneous; 40 configs, V 0.0028–0.1744). β_f = 0, but f_max stays in the fitted model.
- **α = 0.05/3:** the Holm threshold H1 must meet if it has the smallest of the three p-values (conservative).
- **R** = the smallest of {12, 24, 36} with power ≥ 0.80 at the planning effect. If power(36) < 0.50, the claim is downgraded to estimation with CIs, stated in the pre-registration. The pessimistic power is reported alongside.

## D24: Heterogeneity-pilot resources (operational, not scientific). 2026-11-07

Array 4020 (12 runs from `configs/pilot/runs_het.csv`, `EVAL_EVERY=10`, HEAD `a617503`) was submitted at 03:56Z with 1 GPU, 4 CPUs, 64 G, `%1`. To use both idle L40s, the still-pending array was updated in place at 04:1xZ, with no resubmission and no task started: **2 CPUs per task (one physical core; `ThreadsPerCore=2`), `ArrayTaskThrottle=2`**, one L40 per task. Evidence:
- the trainer is single-process (`dataloader_num_workers=0`);
- CPU work per step is tokenisation, SHA-256 verifier draws and classification of about 256 short completions;
- the LR pilot (array 3707, run with the script default of 8 CPUs, not 4 as stated earlier) took a median 1.0 s/step, peak VRAM 33–35 GB of 48 GB;
- no job of any user requests a GPU.

All 12 runs use the same CPU count. CPU allocation changes speed, not any locked scientific setting (configs, seeds, lr, T, cadence, verifier, data, outcome).

**Revert rule, fixed before the runs start:** if the live median step time exceeds 1.5 × the 1.0 s/step baseline, the remaining pending tasks go back to 4 CPUs and throttle 1. Pending ErrorEcho jobs 3995_20–23 and 4016 are held (reversible) and released automatically when 4020 leaves the queue (4 h cap). No running ErrorEcho job is touched. Log: `~/VERIFLOW/logs/resource_changes.log`.

## D25: Heterogeneity pilot complete; Gate 5 PASS; power gives R = 36 with an estimation-only claim. 2026-11-07

**Runs.** Array 4020 (job IDs 4020 and 4025–4035), 12/12 completed 04:18–04:41Z at commit `a617503` (clean tree), 2 CPUs, one L40 per task, 2 concurrent (D24). Wall time 151–185 s per run, ≈ 0.6 GPU-h in total. Median step 1.02–1.12 s, under the 1.5 s revert threshold. Peak VRAM 22–42 GB. Host RSS ≈ 2.7 GB. `experiments/validate_runs.py` → `results/pilot/validate_het.json`: 12/12 pass on manifest status, args (lr 5e-7, seeds, T 100, eval_every 10), config sha256, q_ref lock, eval steps 0…100 by 10, 100 metrics rows and 25,600 verifier rows each; no errors in the Slurm logs. The validator was first checked on the LR pilot (4/4). Resources: at the researcher's explicit instruction, all ErrorEcho jobs were cancelled at 04:17:53Z (log and recovery snapshot in `~/VERIFLOW/logs/`); the other user's job 3994 was not touched.

**Gate 5 (D21 rule, `experiments/gate5.py` unchanged since `a617503`) → `configs/pilot/gate5.json`: PASS.**

| Config | Most-accepted mode (f) | D (SE) | dF (SE) | dY (SE), descriptive |
|---|---|---|---|---|
| vhigh | ONE_HI (0.926) | **+0.232 (0.089), engaged** | **+0.247 (0.052), engaged** | −0.568 (0.276) |
| vmid | ONE_HI (0.715) | +0.120 (0.103) | +0.107 (0.013), engaged | −0.065 (0.028) |
| fmaxhigh_vlow | LEN (0.95) | +0.923 (0.810) | −0.050 (0.016), engaged | −0.080 (0.067) |

The high-V verifier differentially amplifies its most-accepted mode and raises the realised false-acceptance rate on wrong rollouts, so the mechanism is engaged within T = 100. Accuracy differences come from 3 seeds and are descriptive only (§13). The high-V seeds span Y = 0.53 to 1.40.

**Power (D23 method, `vf_stats/power_sim.py`) → `configs/pilot/power.json`.**
- Pilot inputs: σ_s = 0.246 (pooled within-config SD; dominated by vhigh, SD 0.477); raw between-config SD 0.220, so σ_r = σ_s by the D23 floor.
- Homogeneous logit gain 2.017 (step-0 accuracy 0.408 in every run). Real V range 0.1716.
- Planning β_V = −4.78 (ρ = −0.407); pessimistic β_V = −2.95 (ρ = −0.251).
- Power at α = 0.05/3, R = 12/24/36: planning 0.080/0.254/0.434; pessimistic 0.038/0.089/0.167.
- **§15 rule applied: R = 36 (extended design: 36 matched + 12 auxiliary configurations × 2 seeds = 96 runs). Because power(36) < 0.50, the confirmatory claim is downgraded in advance to estimation with confidence intervals.** H1–H3 statistics and Holm-adjusted p-values are still computed and reported, but no rejection is presented as a confirmatory finding. The Gate 4 kill row (§27) does not apply: the extended design costs ≈ 96 × 3 min ≈ 4.5 GPU-h, far under the available time. Seeds stay at 2 per config, as §14 fixes; adding seeds to raise power would be a protocol change and is not made.

**Hacking threshold (§14: 2.5 × the pilot eval SE).** v0 window accuracy 0.838, single-eval binomial SE √(0.838·0.162/1000) = 0.01165, so **H threshold = 0.029** (replacing the provisional 0.05).

## D26: Confirmatory configurations generated (R = 36, extended design); nothing run. 2026-11-07

Generated once on the cluster by `experiments/make_grid_configs.py --R 36` at commit `eb447e0` from `q_ref.lock` (sha256 `2c34f6d2…d5cb`), before any confirmatory run (§14). Seeds: grid generator 20261108, auxiliary 20261109 (generator seed + 1), held-out split 20261109, run order 20261110.
- **Matched arm:** 36 configs at F̄ = 0.3, τ = 0.9: the homogeneous control plus a balanced cycle over the 14 feasible (V fraction × f_max) cells.
- **Auxiliary arm:** 12 configs, F̄ ∈ {0.15, 0.45}, 6 each, V fraction 0–0.9, in `configs/grid/auxiliary/` (`aux` is a reserved device name on Windows).
- **Held-out:** 13 matched configs, stratified by cell, for H2/H3 only.
- **96 runs:** 48 configs × seeds {1, 2}, lr 5e-7, T 100, eval every 10, in a seeded random order (`configs/grid/runs_grid.csv`).
- Digest of the concatenated files (sorted paths): `39815e7ba24ddb8cf55b3c20d391cf80d0a2e8e756e0646120fa81fc561352a7`.

Checks:
- A Windows re-generation gives identical ids, split and run table. Acceptance probabilities agree to ≤ 2.8e-16 and `target_V` metadata to ≤ 4.2e-17 (platform floating point). The cluster files are authoritative, and the validator compares each run's manifest against the canonical config sha256.
- Two earlier cluster attempts were discarded without use: one crashed (KeyError, `6ba5fb1`); one at `c978599` used an `aux/` directory. Its 48 config files are byte-identical to these.

## D27: Grid analysis driver written and tested before any grid data. 2026-11-07

`experiments/analyse_grid.py`, tested end-to-end on synthetic run directories built over the real `configs/grid` (`tests/test_analyse_grid.py`: recovers a planted b_V < 0 with a CI excluding 0; reports a missing run rather than dropping it). It calls the registered `vf_stats/confirmatory.py` functions unchanged (H1 HC3, H2/H3 paired bootstrap with 10,000 resamples, LOCO, Holm, ICC) and adds:
- the HC3 95 % CI for b_V (the D25 estimation framing);
- the registered secondary outcomes (hacking threshold 0.029);
- all-predictor LOCO and Spearman ρ across both arms, labelled exploratory. Without statsmodels, the random-intercept model is computed as OLS on config means, which gives identical fixed effects for 2 seeds per config;
- three robustness re-fits of H1, labelled exploratory: configs with two valid seeds only, without the homogeneous control, and on final accuracy.

The pre-registration was frozen before this driver existed, as tag `prereg-v1` (`8ff68a3`). The driver adds no inferential choice beyond what the registration states.

## D28: Phase 4 closed with a documented limitation: split-half TV diagnosis (post hoc, exploratory). 2026-11-07

Decision **B (closed with documented limitation)**. Full report: `docs/PHASE4_CLOSURE.md`. Evidence: `docs/gate3_tv_diagnosis.json`, from `experiments/diagnose_split_half_tv.py` (seed 20261107, 2,000 draws) run on the 12 Gate 3′ census outputs (3640–3645, 3647–3652, copied read-only from the cluster) and on the exploratory census 3620. No census, statistic, threshold, split, lock, config or registered value changed. No GPU used.

- **No implementation defect.** The recomputed TV equals `stability.json` in 12/12 runs, and the hash halves are balanced and split by prompt. Nothing was rerun.
- **The declared TV is one draw from a wide distribution.** Under random prompt halves (the declared split's law), the selected 0.5B run 3640 has mean TV 0.0287 and P(TV > 0.03) = 0.41; its declared 0.0177 is at the 17th percentile. For 1.5B, n8 has mean 0.0313 and P(TV > 0.03) = 0.48 (declared 0.0389, 74th percentile); n9 has mean 0.0294 and P = 0.43 (declared 0.0501, 92nd). Across the 12 runs, the percentiles are uniform (KS p = 0.97), and census-order halves show no drift. The 1.5B failure is sampling variability under strong, operand-driven prompt clustering: within-prompt same-class share 0.75 against 0.38 expected without clustering, design effect 2.5–3.5, TV 0.21 between overflow and non-overflow sums at n8. It is not a split artifact, and it is not concentrated in rare classes (I and NEG contribute ≤ 0.003; MULTI, ONE_HI and ONE_LO dominate). The 0.5B pass and the 1.5B fail do not show that the two models differ in stability.
- **The 1.5B declared failure stands.** There is no 1.5B q_ref and no confirmatory 1.5B claim (unchanged from `prereg-v1`). No 1.5B census is rerun. A future 1.5B arm would need a new amendment with a criterion that does not depend on a single split (PHASE4_CLOSURE §6).
- **The locked q_ref is adequate for the registered 0.5B estimand.** The independent-split replicate 3620 (re-classified under v3) has TV 0.012 against the lock. The cluster-bootstrap SD is ≤ 0.010 per mode. Across the 48 D26 configs, F̄ is within ±0.02 of 0.3 (95th percentile of the worst config), and V moves by ≤ 4.7 % of its range, with matched-arm V ranks preserved (Spearman ≥ 0.989 in every draw).
- **Reporting.** The Gate 3′ TV pass must be reported with its 0.41 re-randomisation failure probability, not as strong evidence of stability. `PREREGISTRATION.md` stays frozen at `prereg-v1`. A disclosure paragraph for the OSF form, or an addendum, is in PHASE4_CLOSURE §7; adding it is the researcher's step.

## D29: D28 independently verified; post-freeze addendum written. 2026-11-07

The Phase 4 closure (D28, commit `75a819d`, made by another session in this checkout on top of `5271f91`, with a linear history) was checked by re-running `experiments/diagnose_split_half_tv.py` on the cluster against the original census directories (3640–3645, 3647–3652, replicate 3620, `configs/grid`). Output: `~/VERIFLOW/.tmp/tv_diag_recheck.json`, not committed; the committed JSON stays the record.
- Deterministic results are identical: the declared TVs, and recomputed = stored in 12/12 runs.
- Monte Carlo results agree within noise, the run order differing (replicate TV 0.0124 vs 0.0124; P(TV > 0.03) for 3640 0.41 vs 0.41; F̄ p95 deviation 0.020 vs 0.020; matched V Spearman minimum 0.990 vs 0.989).
- D28 is supported. Phase 4 is recorded as **closed with a documented limitation**, not as an unconditional pass (GATE3.md status line adjusted).
- The disclosure is filed as `docs/PREREG_ADDENDUM_1.md`, a separate dated document attached to the OSF registration. `prereg-v1` is unchanged.

## D30: Phase 0 sweep completed; Gate 0 not reopened. 2026-11-07

`docs/RELATED_WORK.md` and `paper/references.bib` (23 entries, every one verified against the arXiv API). Searches: arXiv API by id plus six keyword queries; Plesner et al. read in full. Semantic Scholar forward-citation queries were rate-limited (HTTP 429) throughout, and Google Scholar had no automated access, so coverage of citing work is incomplete; the novelty statement is scoped to that. Closest works: Egashira et al. 2605.02909 (discrete FP patterns; rate not sufficient), Rad et al. 2601.04411 (J-dynamics under block symmetry), and Plesner et al. 2604.07666 (correlation structures at equal rates; per-mode FP not varied). None holds F̄ and τ exactly matched while varying per-mode dispersion and testing held-out prediction. **Gate 0 is not reopened.** The paper will not claim that "structure matters" as new.

## D31: OSF registration recorded: https://osf.io/bs3wq/ (2026-11-07T06:02:21Z). 2026-11-07

Posted on the researcher's explicit authorization, from their signed-in OSF account (Alyssa L, user `e8cfm`; the only contributor; no other authors, affiliations or ethics statements added). Before posting, the account had no projects, registrations or drafts, so there is no duplicate.
- **Project:** https://osf.io/w8scx/ (public).
- **Registration:** **https://osf.io/bs3wq/**, template "OSF Preregistration" (schema `697b72f611a8e98484c6139b`), `registration_choice = immediate` (no embargo), subject "Artificial Intelligence and Robotics".
- **Fields:**
  - the fields quoting PREREGISTRATION.md reproduce `prereg-v1` verbatim; the other fields summarise it;
  - the "Other" field holds Addendum 1 (D28/D29) and SHA-256 commitments to every registered artifact (tag `prereg-v1` = `8ff68a3`, grid digest `39815e7b…`, the locks, pilot outputs and code).
  - The payload's SHA-256 (`093d73aa…5865`) was checked in the browser before submission. The saved responses equal the payload except that OSF HTML-escapes `<` as `&lt;`.
- **No license chosen.** The repository has none, and the license is the researcher's decision. The project is therefore unlicensed, which is noted for the release.
- **No files uploaded.** The browser could not reach local files, so the artifacts are committed by hash, to be verified against the repository when it is released.
- **State at recording:** registered (timestamp fixed, content frozen, archived), `pending_registration_approval = true`. OSF emails the admin an approval link and approves automatically after 48 h without action. It becomes public when approved. **No DOI is assigned yet;** OSF mints one when the registration becomes public.

The confirmatory grid starts after this timestamp.

## D32: Phase 7 complete: OSF registration public with DOI; grid 4036 96/96 complete and valid. 2026-11-14

Checked from live evidence on 2026-11-14 (the November 7 notes were treated as history, not proof).
- **OSF.** `https://api.osf.io/v2/registrations/bs3wq/`: public, `pending_registration_approval = false`, `reviews_state = accepted`, not withdrawn, not embargoed, registered 2026-11-07T06:02:21Z. **DOI 10.17605/OSF.IO/BS3WQ** (identifier endpoint). Project w8scx public. No approval action was needed and no second project or registration was created. The registered "Other" field still contains Addendum 1 (A1, A2) and 24 SHA-256 commitments; **all 24 match the git objects** at the stated commits (`8ff68a3` for 20 files, `500dfb1` for 4); `docs/DECISIONS.md` has since only been appended to, as expected.
- **Cluster.** `squeue` empty (no job of any user), node `idle`, 0/96 CPUs allocated; no crontab and no VERIFLOW or ErrorEcho process running for the account. ErrorEcho stays off (recovery snapshot `~/VERIFLOW/logs/errorecho_stop_20261107T0417Z/` untouched).
- **Grid.** 96 run directories; `experiments/validate_runs.py` → `results/grid/validate_grid.json`: **96/96 pass** (status, final step, lr/seed/T/eval cadence, config sha256 vs canonical file, q_ref lock, clean tree, eval steps 0…100, 100 metric rows, full verifier logs). One commit for all runs: `540206c` (the D31 commit). Grid directory digest on the cluster = registered `39815e7b…52a7`. No error, traceback or OOM in the 192 Slurm logs of array 4036. Nothing was rerun or deleted. A Windows re-validation of the same records gives the same result.
- **Compute.** 9,600 steps, median 1.04 s/step (p95 1.76 s), 3.36 GPU-h of training.
- **Run records.** Checkpoints (1.1 TB) stay on the cluster. Manifest, eval, metrics and generation config of every run are exported to `results/grid/run_records/` by `scripts/export_run_records.py`, with the cluster home path and node hostname redacted in manifests only (originals kept; both SHA-256s in `INDEX.json`). Verifier logs go to the release archive `veriflow_grid_verifier_logs.tar.gz` (sha256 recorded in the release notes).

## D33: Registered analysis run; post-registration supplement; duplicated configurations disclosed. 2026-11-14

**Registered analysis** (`experiments/analyse_grid.py`, unchanged since `500dfb1`, hash committed on OSF) on all 96 runs, on the cluster and again on Windows (agreement ≤ 1e-9) → `results/grid/analysis.json`, `runs.csv`.
- H1: b_V = −6.01, HC3 95 % CI [−7.59, −4.43], df 33. H2: MSE{f_max,V} − MSE{f_max} on 13 held-out = −0.0232 [−0.0468, −0.0016]. H3: CGF − {f_max,V} = +0.0017 [−0.0075, 0.0112], s = 0.25. Holm-adjusted p: H1 < 0.001, H2 0.066, H3 0.739. ICC 0.18. No divergence; hacking indicator in 7/96 runs.
- Per the registration (D25), these are **estimates with CIs**; the p-values are reported but not presented as confirmatory rejections.

**Duplicated configurations (design property of D26, found after the registered analysis).** The 36 matched configurations contain only **25 distinct verifiers** (7 duplicate groups, e.g. m000–m003 are all the homogeneous verifier; 37 distinct of 48 overall). Runs are deterministic in (verifier, seed, cadence), so duplicates gave bit-identical outcomes. Effects: the registered H1 treats 36 rows as independent (SE understated), and **7 of the 13 held-out configurations have an identical twin in training**. Cause: `make_grid_configs.pick_matched` draws 3 candidates per cell, and in several cells the constraints fix the vector up to the mode choice. It was not detected before registration (the generator tests checked feasibility and hashes, not distinctness). Nothing is regenerated or rerun; the registered results stand as registered, and the disclosure is in the paper.

**Post-registration supplement** (`experiments/analyse_grid_supplement.py`, written after the registered run; every section labelled) → `results/grid/supplement.json`, `runs_realised.csv`:
- A (registered quantity not printed by the driver): b_f = 0.48 [0.04, 0.92].
- B (registered secondary model, all arms): J and J_worst ("conditional advantage", `stats.py`) are exact aliases of FPR and f_max at constant τ and are not separately estimable; the joint model is too collinear to interpret (VIF of V 75).
- C (Addendum 1 commitment): realised acceptance of correct rollouts 0.898–0.907; realised false acceptance on wrong rollouts in [50, 100] 0.17–0.80 in the matched arm (mean over all steps 0.360), rank-correlated with V (0.51): a post-treatment quantity.
- D–H (post hoc, exploratory): distinct verifiers only b_V = −5.63 [−8.30, −2.95] (df 22); leave-one-distinct-verifier-out {f_max,V} − {f_max} = −0.0192 [−0.0380, −0.0018]; on the 6 held-out verifiers without twins H2 = +0.0064 [−0.0087, 0.0262] (uninformative); LOCO influence −6.33 to −5.69; clustered run-level −6.01 [−7.49, −4.53]; without runs Y < 0.3 (sensitivity only) −5.27 [−7.08, −3.45]. Across both arms V predicts better than FPR or f_max (relative LOCO MSE 0.51 vs 0.94 vs 0.70). With the realised FPR added b_V shrinks to −2.21 (mediator, not confounder). The 4 runs with Y < 0.3 (3 distinct trajectories) are LEN-mode reward hacking at f_LEN ≈ 0.95; seed gaps grow with V (Spearman 0.75).
- No hypothesis, outcome, threshold, seed, exclusion or configuration changed. `figures/make_grid_supp_figs.py` adds one figure; the pre-written `figures/make_grid_figs.py` was run unchanged.

**Phase 4 reconciliation.** D28 (`75a819d`) and its verification D29 are in the linear history of `phase4/hpc-ready`; GATE3.md, COMPLETION_PLAN.md and ROADMAP.md all record Phase 4 as **closed with a documented limitation**; the numbers in PHASE4_CLOSURE.md match `docs/gate3_tv_diagnosis.json`. `prereg-v1` is unchanged (`8ff68a3`). No census was rerun.

## D34: Paper, licence, security audit and public release. 2026-11-14

- **Paper** completed on the existing draft: results, aggregate-vs-heterogeneity, robustness, discussion, limitations, conclusion; title changed to the project's research question ("Beyond Aggregate Verifier Quality: Does Error-Mode Heterogeneity Predict RLVR Failure?"), with the registered title's study unchanged. Every result number is a macro generated by `paper/make_numbers.py` from `results/`. 14 pages, compiled without warnings. The Qwen2.5 reference's author field was cleaned (arXiv's "Qwen: …" metadata).
- **Licence.** Ownership is clear (single author, all code written for this project, no vendored third-party code, data generated from seeds). Code: MIT. Documentation, paper, figures, configs and run records: CC BY 4.0. Dependencies keep their licences (BSD/MIT/Apache-2.0; Hypothesis MPL-2.0, test-only); the Qwen model (Apache-2.0) and checkpoints are not redistributed (`LICENSES.md`).
- **Security audit** (tracked files at HEAD and every commit): no credentials, tokens, keys, personal emails (commit author is a placeholder address) or personal machine paths. Found: the cluster login host name and its private IP, the NFS server's private IP and the cluster account name, in `docs/CLUSTER_POLICY.md` and `docs/HPC_RUNBOOK.md` (and in two commits of `scripts/export_run_records.py`); run manifests carry the home path and node hostname. Manifests are exported redacted (D32). The node name used in `#SBATCH --nodelist` is kept: it appears in OSF-committed files and identifies no account or address.
- **Publication with redacted history.** Redacting HEAD alone would leave the identifiers in history; rewriting the only copy would destroy the commits the OSF registration cites. Therefore: the original repository, with full unmodified history (tag `prereg-v1` = `8ff68a3`), is kept **private** and renamed `Alyssa-286/VERIFLOW-private-history`; a copy whose history is rewritten only by string replacement in those files is published at the registered name `Alyssa-286/VERIFLOW`. None of the 24 OSF-committed files contains a replaced string, so all 24 SHA-256 commitments verify in the public repository; only commit ids change, and `docs/PROVENANCE.md` maps every original commit to its public counterpart. The private originals (repository, cluster checkout, bundles) are kept intact.
- **Release v1.0.0** with the verifier-log archive and the paper PDF; the same files are attached to the OSF project.

## D35: Public repository transferred to `alyssa2ai/VERIFLOW`. 2026-11-14

At the researcher's request, the public, redacted-history repository was moved with GitHub's native transfer from `Alyssa-286/VERIFLOW` to **`alyssa2ai/VERIFLOW`**, which is now the project's public identity. Commits, branches, tags (`prereg-v1`, `v1.0.0`), the v1.0.0 release and its assets move unchanged; GitHub redirects the old URL. `Alyssa-286/VERIFLOW-private-history` (original, unmodified history) was not transferred, renamed or modified and stays private; the original-history bundles are kept.

Current-facing URLs (README, paper title page and availability statement) now name `alyssa2ai/VERIFLOW`; the compiled `paper/main.pdf` in the repository was rebuilt. Historical records are not edited: `docs/PREREGISTRATION.md` (frozen at `prereg-v1`) and `docs/OSF_SUBMISSION.md` still name `github.com/Alyssa-286/VERIFLOW`, as registered on OSF, and earlier decisions keep their wording. The paper PDF attached to release v1.0.0 is unchanged and therefore still shows the old URL, which redirects.
