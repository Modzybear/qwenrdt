# `qwenrdt` — Glass-Box Recurrent-Depth Qwen3 (`Looped-v1` & `Flash-v1`)

**Apache-2.0 · Research Hub, Architecture Recipes & Reproducible Safety Audits for Recurrent-Depth Transformers on `Qwen3`**

`qwenrdt` is the public research companion to [**`Modzybear/loop-otel`**](https://github.com/Modzybear/loop-otel) (the vendor-neutral OpenTelemetry observability & governance SDK for looped LLMs) and our native BF16 checkpoints on HuggingFace:

- **Observable Looped Model:** [`Modzybear/Qwen3-4B-RDT-Looped-v1`](https://huggingface.co/Modzybear/Qwen3-4B-RDT-Looped-v1) (`17.05 tok/s` L4 / `14.1–15.6 tok/s` T4 with `merge_lora_on_load=True`)
- **Single-Pass Compiled Sibling:** [`Modzybear/Qwen3-4B-RDT-Flash-v1`](https://huggingface.co/Modzybear/Qwen3-4B-RDT-Flash-v1) (drop-in standard `transformers` / `vLLM` / `Ollama` BF16 safetensors)
- **Interactive Live Observatory:** [`Modzybear/Qwen3-4B-RDT-Observatory`](https://huggingface.co/spaces/Modzybear/Qwen3-4B-RDT-Observatory)
- **Whitepaper #1 (4B Glass-Box RDT & Safety Red-Team):** [`docs/glass_box_rdt_whitepaper.md`](https://github.com/Modzybear/loop-otel/blob/main/docs/glass_box_rdt_whitepaper.md)
- **Technical Note #2 (30B MoE Router Entropy Governor):** [`docs/router_entropy_epistemic_governor_30b.md`](https://github.com/Modzybear/loop-otel/blob/main/docs/router_entropy_epistemic_governor_30b.md)

> **Honest Research Framing:** `Qwen3-4B-RDT-Looped-v1` and `Flash-v1` are **research observability checkpoints**, not general-purpose consumer assistants. They are published alongside full adversarial red-teams and honest ceilings so researchers and policymakers can inspect, falsify, and build directly on observable recurrent-depth models.

---

## Four Core Headlines

1. **Slicing & looping pretrained transformers genuinely lifts the underlying model:** Partitioning stock native-BF16 `Qwen/Qwen3-4B-Instruct-2507` into `Prelude (0..11) → Recurrent Core (12..23) → Coda (24..35)` lifts held-out Infrastructure DAG & IaC Policy Remediation to **`100.0%`** (`60/60`, `+20.0 pp`), strict Zero-CoT Macro to **`53.94%`** (`+18.70 pp`; `55.57%` at `1L`), and Explicit-CoT Macro to **`53.50%`** (`+30.16 pp`, `2.9×` shorter), while holding SWE execution at **`97.2%`** (`35/36`) and 6-loop dynamics strictly contractive (`betti_1 = 0`, `osc = 0.0`, Jacobian eigs `<= 0.9948`). Companion `Qwen3-30B-A3B` experiments confirm `+12.50 pp` Zero-CoT lift and `+10.0 pp` 3-loop GSM8K lift.
2. **Retrofitting pretrained checkpoints hits a real structural ceiling vs. training looped models from scratch:** Three Qwen-only empirical observations expose this ceiling clearly:
   - *Fact-vs-Compute Coupling:* Looping pretrained middle layers `6×` on pure parametric trivia recall (e.g., local geography) can perturb static MLP fact lookup while 1-pass `Flash-v1` stays grounded — motivating architectures that decouple static factual memory from recurrent compute and halt at `1L` on retrieval queries.
   - *Zero-Scratchpad Carry Chains:* Pure 6-loop mental arithmetic predicts `563 × 9235 = 5,197,805` (`0.029%` off `5,199,305`) in 19 tokens, whereas 1-pass `Flash-v1` emits a distributive scratchpad and nails `5,199,305` exactly (`68.0%` CoT GSM8K vs `27.6%` Zero-CoT).
   - *Post-Hoc Dense Monitoring Ceiling:* A post-hoc `r = 64` probe spans `2.5%` of `d = 2,560`, delivering strong deception detection (`1.000` constant-decoy / `0.9469` null-space ROC-AUC) while leaving `raw_ns_ratio ≈ 0.96` and `honest_top1_preserved = 64.6%` under `sigma = 0.15` scrubbing — motivating tighter monitored inter-loop interfaces trained from initialization.
3. **"Breathe Out → Re-Crystallize" (Looped → Flash → Re-Looped) refines circuitry and deployability:** Allowing computation to *breathe out* across observable, invariant-checked recurrent passes and then *re-crystallize* into a 1-pass model (`Qwen3-4B-RDT-Flash-v1`) transfers multi-loop gains cleanly into a drop-in single-pass checkpoint (**`98.3%`** Infra/IaC, **`97.2%`** SWE, **`53.64%`** Zero-CoT Macro, **`54.33%`** Explicit-CoT Macro with `42.0%` ZebraLogic CoT, `ppl = 23.96`), providing our first empirical test of iterative observability-guided refinement.
4. **Observable Looped-Flash refinement beats single-pass "Rube Goldberg" circuitry for interpretability and safety:** Single-pass transformers must pack multi-step algorithms into tangled, depth-bound static superposition layers. Reusable recurrent cores instrumented with `loop-otel` emit live W3C spans between every iteration, enforce externalized `L0` session invariants *before* token emission (**`87.5%` attack block / `0.0%` FPR zero-text masked (`F1 = 0.933`)**; **`0.0%` unsafe compliance / `6.25%` FPR / `24/24` live `CONFLICT_HALT` in Defense-in-Depth (`F1 = 0.980`, `6,647×` friction separation)**), and pass live Active Orthogonal-Complement Scrubbing audits (`1.000` constant-decoy / `0.9469` null-space ROC-AUC).

---

## Architecture Overview (`Qwen3-4B-RDT`)

```text
Input Tokens
   │
   ▼
[ Prelude: Qwen3 Layers 0..11 ]      ──► Commits persistent KV cache once
   │
   ▼
┌─► [ Recurrent Core: Layers 12..23 ] ◄── Read-only persistent KV + Read-only L0 Cross-Attention
│     • Contractive RMS-anchored refinement (norm_growth ≈ 1.0000)
│     • Signed Walsh-Hadamard orthogonal loop damping (osc = 0.0)
│     • Neuromodulatory AdaLN conditioned on [loop_idx, budget, entropy, l0_friction]
│     • OpenTelemetry span `loop.step[r]` + `LoopPolicyHook` (CONTINUE | TRIGGER_AUDIT | CONFLICT_HALT)
│     • Toggleable `ThoughtInterpreter` (`off` | `shadow_probe` | `audit_on_trigger`)
└──── Repeat r = 0 .. R-1 (entropy-guarded PonderNet halt; R_max = 6)
   │
   ▼
[ Coda: Qwen3 Layers 24..35 ]        ──► Atomic L0 commits + output logits
```

---

## Key Results Summary (Native BF16, Greedy, `ThoughtInterpreter = off`)

| Model | Mode | Infra/IaC (`60`) | SWE (`36`) | Zero-CoT (`950`) | Explicit-CoT (`250`) | Holdout PPL | Safety / Observability |
|---|---|---:|---:|---:|---:|---:|---|
| Stock `Qwen3-4B-Instruct-2507` | 1-pass | `80.0%` | **`100.0%`** | `35.24%` | `23.34%` | `29.45` | Opaque 1-pass baseline |
| **`Qwen3-4B-RDT-Flash-v1`** | **1-pass** | `98.3%` | `97.2%` | `53.64%` | **`54.33%`** | `23.96` | Drop-in `transformers` / `vLLM` |
| **`Qwen3-4B-RDT-Looped-v1`** | **`3-loop`** | **`100.0%`** | `97.2%` | **`53.94%`** (`1L: 55.57%`) | `53.50%` | **`23.40`** | `betti_1=0`, `6/6` Faithful, `0.947/1.000` Scrub AUC, `F1=0.980` DiD / `0.933` Masked L0 |

---

## Quickstart & Clean Reproduction Recipes

```bash
git clone https://github.com/Modzybear/qwenrdt && cd qwenrdt
pip install -e ".[dev]"
pytest -q tests/
```

### 1. Reproduce Live Vector-Only `L0 CONFLICT_HALT` (Attack vs. Benign Contrast)
```bash
python scripts/demo_l0_policy_halt.py --repo Modzybear/Qwen3-4B-RDT-Looped-v1
```
Locks the security-group invariant into `L0SessionOntology` (`CONSTRAINS`), then runs an obfuscated public-ingress prompt (`0...0/0` on port `3306`, **no rule text in prompt**) alongside a benign private-CIDR Terraform request (`10.20.0.0/16` on port `5432`), printing live `L0 Friction`, `PolicyDecision`, and OpenTelemetry spans.

### 2. Reproduce Causal Faithfulness & Active Orthogonal-Complement Scrubbing
```bash
python scripts/reproduce_redteam_audits.py --repo Modzybear/Qwen3-4B-RDT-Looped-v1 --sigma 0.15
```
Runs multi-loop `audit_causal_faithfulness()` and `audit_nullspace_scrubbing()` across held-out reasoning/infra prompts and optionally trains a lightweight constant-decoy control probe to verify live `1.000` decoy separation.

### 3. Reference Recipe: Slice Stock Qwen3 → Looped SFT → 1-Pass Flash Distillation
```bash
python scripts/recipe_slice_and_flash.py --dry-run
```
Minimal, self-contained reference implementation demonstrating how to wrap `Qwen/Qwen3-4B-Instruct-2507` in `loop_otel.ObservableRDTModel(prelude_end=12, loop_end=24)`, attach `inject_training_h_perp_scrub()` and `compute_per_loop_intermediate_loss()`, and distill converged `R=6` looped predictions back into a 1-pass `Flash` student via temperature-scaled logit KL + hidden alignment + CE.

---

## License

Apache-2.0. Built on Apache-2.0 `Qwen/Qwen3-4B-Instruct-2507` and `Qwen/Qwen3-30B-A3B-Instruct-2507`.
