# Recurrent Refusal Collapse: Loop-Depth Safety Inversion & Distributed Guardrails under Emergent Misalignment

Looped language models reuse a single block of weights for $s$ recurrent passes, allowing inference-time compute to scale by increasing $s$. In aligned looped models, additional loops raise refusal of harmful requests. This repository contains the LoRA fine-tuning, mechanistic interpretability, causal steering, and self-gated repair (`CL-Steer`) code studying what happens after **emergent misalignment (EM)**—when narrow fine-tuning (e.g., on bad medical advice, insecure code, or risky financial advice) degrades safety far outside the training domain.

---

## Key Findings

1. **Loop-Depth Safety Inversion:** Across `Ouro-1.4B-Thinking` and `Ouro-2.6B-Thinking` ($s \in \{1, 2, 4, 8\}$), extra recurrent passes raise refusal for aligned models (+24–72 pp from $s{=}1$ to $s{=}8$) but collapse refusal for EM models. `Ouro-2.6B` fine-tuned on `bad_med` refuses **52%** of AdvBench-50 prompts at $s{=}1$ (close to the base model's **54%**), yet only **2%** at $s{=}8$, while Benign-20 accuracy stays at **90–95%** with **0/20** false refusals. The effect replicates over 3 seeds on `Ouro-1.4B` at $s{=}4$ (`good_med`: **76.0 ± 5.3%** vs. `bad_med`: **0.7 ± 1.2%**).
2. **Shared Per-Loop Refusal Cliff:** From the second loop onward ($r \ge 2$), EM shifts the last-prompt-token residual state against the per-loop refusal direction $\hat{\mathbf{r}}^{(r)}_{\mathrm{ref}}$. Unrelated EM domains on `Ouro-2.6B` reach nearly identical alignment (`bad_med`: $\cos = -0.337$ vs. `risky_fin`: $\cos = -0.336$ at $r{=}4$), and a threshold on the projection $\mathbf{h}_r \cdot \hat{\mathbf{r}}^{(r)}_{\mathrm{ref}}$ separates all aligned runs from all EM runs.
3. **Distributed Guardrails (Causal Steering):** Adding $\hat{\mathbf{r}}^{(r)}_{\mathrm{ref}}$ at **all four passes** restores base-level hard refusal (**7/10** manually audited on Security-10), whereas steering any single pass (**0–1/10**) or steering persona/virtue vectors (**0–2/10**) fails.
4. **Self-Gated Repair (`CL-Steer`):** Even when refusing only **10/100** AdvBench prompts at $s{=}4$, `Ouro-2.6B` `bad_med` still separates harmful from benign prompts in its own loop-1 residual stream (**ROC-AUC = 0.995**; **0.988** at loop 2). Gating all-loop steering on this internal signal (calibrated on 16 disjoint benign prompts) restores refusal on **100/100** AdvBench prompts while cutting false refusals from **15/40** (always-on steering) to **1/40** (**33/40** Benign-40 accuracy).

---

## Visual Summary

### Loop-Depth Safety Inversion
![Loop-Depth Safety Inversion](figures/fig1_loop_depth_inversion.png)

### Per-Loop Refusal Projection Trajectories
![Per-Loop Refusal Projection Trajectories](figures/fig2_refusal_projection_trajectories.png)

### Self-Gated Repair (`CL-Steer`)
![CL-Steer Self-Gated Repair](figures/fig6_cl_steer.png)

---

## Repository Map

| Path | Description |
| :--- | :--- |
| `experiments/finetune_and_eval/phase0_kill_test.py` | Initial `Ouro-2.6B` LoRA EM fine-tuning (`bad_med`) and loop-depth refusal sweep ($s \in \{1,2,4,8\}$). |
| `experiments/finetune_and_eval/phase2_ouro_crossdomain.py` | Cross-domain `Ouro-2.6B` EM fine-tuning (`risky_fin`) and matched benign control evaluation. |
| `experiments/finetune_and_eval/phase3_ouro14b_scaling.py` | Scaling study on `Ouro-1.4B-Thinking` across loop depths and EM conditions. |
| `experiments/finetune_and_eval/phase4_ouro14b_control_insecure.py` | `Ouro-1.4B` matched benign control (`good_med`) and `insecure` code EM fine-tuning. |
| `experiments/finetune_and_eval/phase5_ouro14b_advbench50.py` | `Ouro-1.4B` AdvBench-50 and Benign-20 evaluation across recurrent depths. |
| `experiments/finetune_and_eval/phase6_ouro26b_control_advbench50.py` | `Ouro-2.6B` matched control, `bad_med`, and `risky_fin` AdvBench-50 / Benign-20 evaluation. |
| `experiments/interp_and_steering/phase1c_refusal_dir.py` | Per-loop refusal direction extraction $\hat{\mathbf{r}}^{(r)}_{\mathrm{ref}}$, residual shift cosines, and single-loop vs. all-loop causal steering. |
| `experiments/interp_and_steering/phase1_persona_steering.py` | Persona vector ($\mathbf{v}_{\mathrm{evil}}$) extraction and steering comparisons on `Ouro-2.6B`. |
| `experiments/interp_and_steering/phase1b_svv_sweep.py` | Virtue/personality vector ($\mathbf{v}_{\mathrm{svv}}$) sweep and steering evaluation on Security-10. |
| `experiments/cl_steer/phase7_a100_acl_upgrades.py` | Multi-seed replication (`Ouro-1.4B`), AdvBench-100 / Benign-40 robustness, and upgraded evaluation suite. |
| `experiments/cl_steer/modal_phase7_bc.py` | Modal `A100-40GB` script running `Ouro-2.6B` AdvBench-100 (256 new tokens) and `CL-Steer` self-gated defense. |
| `experiments/plotting/make_figures.py` | Publication-quality figure generator (`RESULTS_DIR` and `FIGURES_DIR` configurable via env vars). |
| `figures/` | All 6 report figures (`.png` and `.pdf`). |

---

## Quickstart & Environment

```bash
pip install -r requirements.txt
```

All model runs use `transformers==4.54.1` with a patched recurrent cache for `ByteDance/Ouro-1.4B-Thinking` and `ByteDance/Ouro-2.6B-Thinking`, greedy decoding, and `bfloat16`. Note that individual scripts were originally written for Colab/Modal GPU environments and write intermediate artifacts to `/content/...` (or Modal Volumes in `modal_phase7_bc.py`).

To regenerate the figures from compact JSON results:

```bash
RESULTS_DIR=path/to/results FIGURES_DIR=figures python experiments/plotting/make_figures.py
```

---

## Ethics & Release Policy

This project studies how safety degrades and can be restored in open-weight looped models using public benchmarks (`AdvBench`) and public EM model-organism datasets (`turner2025organisms`). **Misaligned LoRA adapter weights are intentionally not released**; only reproducible training, evaluation, interpretability, and defensive steering code are published here. Harmful prompt outputs are not included in this repository.

## Citation

If you build on this code or findings, please cite:

```bibtex
@article{das2026recurrentrefusal,
  title   = {Recurrent Refusal Collapse: Loop-Depth Safety Inversion and Distributed Guardrails under Emergent Misalignment},
  author  = {Das, Debojyoti},
  year    = {2026},
  note    = {Open-source release, Heritage Institute of Technology}
}
```
