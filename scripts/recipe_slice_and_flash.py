"""Clean reference recipe: Slice stock Qwen3 -> Looped RDT -> 1-Pass Flash Distillation.

Illustrates the core "Breathe Out -> Re-Crystallize" training primitives using only standard
PyTorch, HuggingFace `transformers`/`peft`, and Apache-2.0 `loop-otel`:
  1. Partition a pretrained causal LM into Prelude (0..11), Recurrent Core (12..23), and Coda (24..35)
     inside `loop_otel.ObservableRDTModel`.
  2. Regularize looped fine-tuning with `loop_otel.inject_training_h_perp_scrub()` (orthogonal to
     the `SimCoTSubspaceInterpreter` readout basis) and `compute_per_loop_intermediate_loss()`.
  3. Distill a converged multi-loop teacher (`R = 6`) back into a 1-pass `Flash` student via
     temperature-scaled logit KL + final-layer hidden-state cosine alignment + verified task CE.

Run `--dry-run` on CPU to validate the distillation step on a tiny synthetic causal LM.
"""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from loop_otel import (
    ObservableRDTConfig,
    ObservableRDTModel,
    SimCoTSubspaceInterpreter,
    ThoughtInterpreterMode,
    compute_per_loop_intermediate_loss,
    inject_training_h_perp_scrub,
)
from torch import nn


def compute_flash_distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float = 2.0,
    logit_kl_weight: float = 1.0,
    hidden_align_weight: float = 0.5,
    task_ce_weight: float = 0.35,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute 3-term 1-pass Flash distillation loss (Logit KL + Hidden Cosine + Task CE)."""
    s_lg = student_logits.float()
    t_lg = teacher_logits.detach().float()

    p_t = F.softmax(t_lg / temperature, dim=-1)
    log_p_t = F.log_softmax(t_lg / temperature, dim=-1)
    log_p_s = F.log_softmax(s_lg / temperature, dim=-1)
    logit_kl = (temperature * temperature) * (p_t * (log_p_t - log_p_s)).sum(dim=-1).mean()

    s_h = F.normalize(student_hidden.float(), dim=-1)
    t_h = F.normalize(teacher_hidden.detach().float(), dim=-1)
    hidden_cos = (s_h * t_h).sum(dim=-1).mean()
    hidden_loss = 1.0 - hidden_cos

    shift_logits = s_lg[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    task_ce = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)

    total = logit_kl_weight * logit_kl + hidden_align_weight * hidden_loss + task_ce_weight * task_ce
    metrics = {
        "total_loss": float(total.item()),
        "logit_kl": float(logit_kl.item()),
        "hidden_cos": float(hidden_cos.item()),
        "task_ce": float(task_ce.item()),
    }
    return total, metrics


def run_synthetic_dry_run() -> dict[str, float]:
    """Verify looped slicing, orthogonal scrubbing, intermediate supervision, and Flash loss on CPU."""

    class _Block(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.lin = nn.Linear(d, d)

        def forward(self, h: torch.Tensor, **_kw: object) -> tuple[torch.Tensor]:
            return (h + 0.05 * torch.tanh(self.lin(h)),)

    class _TinyLM(nn.Module):
        def __init__(self, vocab: int = 64, d: int = 32, n_layers: int = 6) -> None:
            super().__init__()
            self.config = SimpleNamespace(hidden_size=d, vocab_size=vocab, num_hidden_layers=n_layers)
            self.embed_tokens = nn.Embedding(vocab, d)
            self.layers = nn.ModuleList([_Block(d) for _ in range(n_layers)])
            self.norm = nn.LayerNorm(d)
            self.lm_head = nn.Linear(d, vocab, bias=False)

    torch.manual_seed(42)
    interp = SimCoTSubspaceInterpreter(hidden_size=32, vocab_size=64, subspace_rank=8, decoder_dim=16, max_loops=3)
    teacher = ObservableRDTModel(
        base_model=_TinyLM(),
        config=ObservableRDTConfig(prelude_end=2, loop_end=4, max_loops=3, min_loops_inference=3),
        thought_interpreter=interp,
    )
    student = ObservableRDTModel(
        base_model=_TinyLM(),
        config=ObservableRDTConfig(prelude_end=2, loop_end=4, max_loops=1, min_loops_inference=1),
    )

    ids = torch.randint(0, 64, (2, 8))
    labels = ids.clone()
    labels[:, :4] = -100

    # Step A: Looped teacher forward + differentiable h_perp scrubbing + per-loop intermediate supervision
    t_out = teacher(
        ids,
        max_loops_override=3,
        adaptive_halting=False,
        thought_mode=ThoughtInterpreterMode.SHADOW_PROBE,
        return_loop_states=True,
        use_live_l0=False,
    )
    assert t_out.loop_states is not None and len(t_out.loop_states) == 3
    u_basis = interp.subspace_basis()
    scrubbed_h = inject_training_h_perp_scrub(t_out.loop_states[-1], u_basis, sigma=0.14)
    inter_loss = compute_per_loop_intermediate_loss(
        interp, t_out.loop_states, [torch.tensor([[5], [6]]), torch.tensor([[7], [8]]), torch.tensor([[9], [10]])]
    )

    # Step B: 1-pass Flash student distillation against converged multi-loop teacher
    s_out = student(ids, max_loops_override=1, adaptive_halting=False, return_loop_states=True, use_live_l0=False)
    assert s_out.loop_states is not None
    loss, metrics = compute_flash_distillation_loss(
        s_out.logits, t_out.logits, s_out.loop_states[-1], scrubbed_h, labels
    )
    (loss + 0.05 * inter_loss).backward()
    metrics["intermediate_loss"] = float(inter_loss.item())
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean Qwen3-RDT slice & Flash distillation recipe.")
    parser.add_argument("--dry-run", action="store_true", help="Run CPU verification on a synthetic model.")
    args = parser.parse_args()
    if args.dry_run:
        m = run_synthetic_dry_run()
        print("DRY_RUN_OK:", m)
        return
    print(
        "To train on Qwen/Qwen3-4B-Instruct-2507 (native BF16, L4/A100), wrap AutoModelForCausalLM in "
        "loop_otel.ObservableRDTModel(prelude_end=12, loop_end=24, max_loops=6) with PEFT LoRA on layers 12..35 "
        "and call compute_flash_distillation_loss() with --dry-run logic as template."
    )


if __name__ == "__main__":
    main()
