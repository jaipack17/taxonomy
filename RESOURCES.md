# Resources

The papers, code, and tools this project builds on.

**Rules for this file**
- Only add a source after confirming it exists (web search or opening it). Unconfirmed sources go in the *Pending verification* list at the bottom.
- When a source informs code, fill in **Used in** with the module path, so every design choice can be traced back to its source.
- Status values: `verified` (confirmed to exist, not yet read in depth) · `read` (read, notes taken) · `used` (code depends on it).

---

## 1. Closest prior work — read these first

| Resource | Link | Why it matters to us | Status | Used in |
|---|---|---|---|---|
| **EliteReplay** (Moussa et al., 2026): builds a quality-diversity archive of distinct correct strategies from a *frozen* base model, then runs GRPO with replay of the archive. Evaluated on text-to-SQL. | [arXiv 2610.22290](https://arxiv.org/abs/2610.22290) · [code](https://github.com/skai-research/EliteReplay) | The closest existing work to ours. It is the main code reference for the archive and judge, and its metric **U@k** (unique correct strategies among k samples) is the one we report. **How we differ:** they build the archive once from the frozen base model; we rebuild it *every iteration* with the updated model and ask whether diversity keeps growing or plateaus. We also work on math and code with 0.5B–3B models. | verified 2026-12-03 | planned: `archive/`, `eval/` |
| **Rewarding the Rare: Uniqueness-Aware RL** (Hu et al., 2026): an LLM judge groups rollouts by high-level strategy, and GRPO advantages are reweighted by the inverse of the cluster size. | [arXiv 2601.08763](https://arxiv.org/abs/2601.08763) · [code](https://github.com/zhiyuanhubj/Uniqueness-Aware-RL) | Reference for the strategy-clustering judge prompt now, and for the rare-strategy reward later (GRPO phase). **Notes (read 2026-12-03):** the repo is **README only, no code**. The prompts exist only in **Appendix A** (A.1 Math, A.2 Physics, A.3 Medical). Three stages: (1) the judge sees all K=8 solutions and writes free-text groups; (2) text → `{group: "Solution i, …"}` dictionary; (3) dictionary → per-solution label list. Same-strategy rule: split only when "overarching strategies are completely distinct", ignoring sub-steps, variable names, rearrangement and verbosity. Judge = larger model from the policy's family (Qwen2.5-72B / Qwen3-32B / OLMo-3-32B), but Appendix A labels stages 2–3 "GPT/o3" (inconsistent). Judge decoding settings not stated. **No judge validation reported.** Cluster labels are only meaningful within one call. Policies: Qwen2.5-7B-Instruct, Qwen3-8B, OLMo-3-7B-Instruct. Math training data: MATH levels 3–5. Published version: **Findings of ACL 2026, pp. 39765–39790**. Math prompts copied verbatim from its Appendix A.1 (p. 39775). | used | `prompts/rtr/` (candidate A in Exp 0a) |
| **When Correct Solutions Repeat: Rarity-Aware Credit Redistribution for GRPO** | [arXiv 2608.03467](https://arxiv.org/abs/2608.03467) | Another rarity-based reward. Read it before the GRPO phase. | verified 2026-12-03 | — |

## 2. Quality-diversity search and MAP-Elites

| Resource | Link | Why it matters to us | Status | Used in |
|---|---|---|---|---|
| **MAP-Elites** (Mouret & Clune, 2015) | [arXiv 1504.04909](https://arxiv.org/abs/1504.04909) · [reference implementation](https://github.com/sferes2/map_elites) | The base algorithm: a grid of behavior cells, each holding its best solution (the elite). | verified 2026-12-03 | planned: `archive/` |
| **QDAIF: Quality-Diversity through AI Feedback** (Bradley et al., 2023) | [arXiv 2310.13032](https://arxiv.org/abs/2310.13032) | Uses an LM both as the mutation operator and as the judge of which cell a sample belongs to, which is our setup. It also validates AI labels against human raters, and warns that equal-width bins fit LM-judged axes poorly. | verified 2026-12-03 | planned: `judge/`, `search/` |
| **Rainbow Teaming** (Samvelyan et al., 2024) | [arXiv 2402.16822](https://arxiv.org/abs/2402.16822) | MAP-Elites over **two categorical, LLM-judged axes**, the same archive shape as our primary × secondary strategy grid. | verified 2026-12-03 | planned: `archive/` |
| **RainbowPlus** | [arXiv 2504.15047](https://arxiv.org/abs/2504.15047) | Points out that keeping only one elite per cell limits diversity. This is why we keep all members in a cell, not just the elite. | verified 2026-12-03 | planned: `archive/` |
| **pyribs** (Tjanaka et al., GECCO 2023) | [pyribs.org](https://pyribs.org) · [arXiv 2303.00191](https://arxiv.org/abs/2303.00191) | Reference design for a modular QD library (archive / emitter / scheduler). We probably won't depend on it, since our descriptors are categorical labels from an LLM, but we borrow its interface ideas. | verified 2026-12-03 | — |
| **OpenEvolve** | [GitHub](https://github.com/algorithmicsuperintelligence/openevolve) | Open-source LLM evolution with a MAP-Elites archive. Reference for building mutation prompts from archive contents. | verified 2026-12-03 | planned: `search/` |

## 3. Measuring strategy diversity

| Resource | Link | Why it matters to us | Status | Used in |
|---|---|---|---|---|
| **Are We Measuring Strategy or Phrasing?** (2026) | [arXiv 2606.29985](https://arxiv.org/abs/2606.29985) | **Key warning:** text and embedding diversity metrics mostly measure phrasing, not approach. It also finds that optimizing an LLM-judge diversity reward leads to exploiting the judge. This drives our judge-validation protocol (paraphrase-invariance tests, human agreement). | verified 2026-12-03 | planned: `eval/judge_validation` |
| **Beyond Accuracy: Evaluating Strategy Diversity in LLM Math Reasoning** (2026) | [arXiv 2605.09292](https://arxiv.org/abs/2605.09292) | 80 AMC/AIME problems with 217 reference strategies from AoPS. A candidate **ground truth for validating our judge** (whether it separates known-different strategies). *To check: is the data released?* | verified 2026-12-03 | planned: `eval/judge_validation` |
| **Reasoning Path Divergence** | [arXiv 2510.26122](https://arxiv.org/abs/2510.26122) | A pairwise measure of how different two reasoning trajectories are. Possible secondary metric. | verified 2026-12-03 | — |
| **Diversity-Aware Policy Optimization** | [arXiv 2505.23433](https://arxiv.org/abs/2505.23433) | Measures solution diversity on MATH. Useful baseline numbers. | verified 2026-12-03 | — |
| **NoveltyBench** (Zhang et al., COLM 2025) | [arXiv 2504.05228](https://arxiv.org/abs/2504.05228) · [site](https://novelty-bench.github.io) | Method for counting distinct equivalence classes among samples, which is analogous to counting distinct strategies. | verified 2026-12-03 | — |
| **Vendi Score** (Friedman & Dieng) | [arXiv 2210.02410](https://arxiv.org/abs/2210.02410) · [code](https://github.com/vertaix/Vendi-Score) (`pip install vendi_score`) | An embedding-based diversity metric that needs no judge. We use it only as a *secondary* sanity check (see 2606.29985). | verified 2026-12-03 | planned: `eval/` |

## 4. Evaluation pitfalls: RL and contamination

| Resource | Link | Why it matters to us | Status | Used in |
|---|---|---|---|---|
| **Does RL Really Incentivize Reasoning Capacity Beyond the Base Model?** (Yue et al., 2025) | [arXiv 2504.13837](https://arxiv.org/abs/2504.13837) | Protocol for pass@k at large k (RL often narrows what the model can solve). Our pass@k curves follow it. | verified 2026-12-03 | planned: `eval/` |
| **Spurious Rewards: Rethinking Training Signals in RLVR** (Shao et al., 2025) | [arXiv 2506.10947](https://arxiv.org/abs/2506.10947) | Qwen2.5-Math "improves" even with random rewards, while Llama and OLMo don't. This is why we include a non-Qwen control model. | verified 2026-12-03 | — |
| **Reasoning or Memorization?** (2025) | [arXiv 2507.10532](https://arxiv.org/abs/2507.10532) | Qwen2.5 completes MATH-500 problems verbatim, which indicates contamination. This is why we need a cleaner evaluation set beyond MATH-500. Its **60%-prefix completion test** is our per-problem memorization probe. | verified 2026-12-03 | planned: `contamination/probes.py` |
| **MATH-Perturb** (Huang et al., ICML 2025): MATH-P-Simple and MATH-P-Hard, 279 perturbed level-5 MATH problems each. Hard perturbations make the original method fail; models drop 10–25%. | [arXiv 2502.06453](https://arxiv.org/abs/2502.06453) | Evidence of memorization even on hard problems, and the reference for perturbation methods. We do the **opposite** of its hard perturbations: our variants preserve every human method and break only verbatim recall. | verified 2026-12-03 | planned: `contamination/variants.py` |
| **Min-K% Prob** (Shi et al., 2023) | [arXiv 2310.16789](https://arxiv.org/abs/2310.16789) | Detects pretraining membership from the lowest-probability tokens. Needs only the model's log-probs. | verified 2026-12-03 | — |
| **Min-K%++** (2024) | [arXiv 2404.02936](https://arxiv.org/abs/2404.02936) | An improved version of Min-K% that measures how sharply the likelihood peaks around the input. No reference model needed. Our log-prob memorization score. | verified 2026-12-03 | planned: `contamination/probes.py` |

## 5. Verification and benchmarks

| Resource | Link | Why it matters to us | Status | Used in |
|---|---|---|---|---|
| **Math-Verify** (Hugging Face) | [GitHub](https://github.com/huggingface/Math-Verify) · [blog](https://huggingface.co/blog/math_verify_leaderboard) · `pip install "math-verify[antlr4_13_2]"` | Checks math answers in three steps: extract the answer, convert it to SymPy, compare it to the gold answer. This is our math verifier. **Notes (v0.9.0, read from source):** `verify(gold, pred)` is not symmetric, gold goes first. Timeouts use `signal.alarm`, so verify only on a process's main thread (use processes, not threads). By default `\boxed` ranks below "final answer is" phrases. Pitfalls found on HARP: `\text{8072}` parses as a *variable*; `\frac{1}{2}l` drops the `l` (read as litre); `$D$` parses as variable `d`; `$\infty$` accepts wrong answers. | used | `stratdiv/verify/answers.py` |
| **Where the Verifier Fails: A Category-Level Audit of Reward Signals in RLVR** | [arXiv 2609.01354](https://arxiv.org/abs/2609.01354) | Catalogs where math verifiers mislabel answers. Read before trusting Math-Verify blindly. | verified 2026-12-03 (title only) | — |
| **EvalPlus** (HumanEval+, MBPP+) | [GitHub](https://github.com/evalplus/evalplus) · [HumanEval+](https://huggingface.co/datasets/evalplus/humanevalplus) · [MBPP+](https://huggingface.co/datasets/evalplus/mbppplus) | Code verification with 35–80× more tests than the originals. Our code verifier and code evaluation set. | verified 2026-12-03 | planned: `verify/code.py` |

## 6. Math problem sources

| Resource | Link | Why it matters to us | Status | Used in |
|---|---|---|---|---|
| **HARP** (Yue et al., 2024): 5,409 contest problems from A(J)HSME, AMC, AIME and USA(J)MO. A 4,780-problem short-answer split, 6 human-labeled difficulty levels, and **an average of 2.14 human-written solutions per problem (up to 14)**. About half the problems have more than one solution. | [arXiv 2412.08819](https://arxiv.org/abs/2412.08819) · [code](https://github.com/aadityasingh/HARP) | **Primary problem pool.** Multiple human solutions are direct evidence that a problem admits several methods. They also seed the taxonomy and supply reference solutions for validating the judge. **Notes:** MIT license. Downloaded `HARP.jsonl.zip` (sha256 `40bcbda2…0e09392`) to `data/raw/harp/`. The authors zip it to keep it out of web crawls, so we read it directly from the zip and never extract it. Fields: `problem`, `answer`, `solution_1..14`, `num_solutions`, `level`, `subject`, `year`/`contest`/`number`. Quirk: 62 problems have year `"2021_Fall"`. | used | `stratdiv/data/harp.py` |
| **AoPS-Instruct / LiveAoPSBench** | [arXiv 2501.14275](https://arxiv.org/abs/2501.14275) · [HF mirror](https://huggingface.co/datasets/DeepStudentLlama/AoPS-Instruct) | More than 600k Q&A pairs from the AoPS forum. LiveAoPSBench uses the newest posts to reduce contamination. Candidate source for a held-out set the models are unlikely to have memorized. | verified 2026-12-03 | — |
| **Big-Math-RL-Verified** | [HF dataset](https://huggingface.co/datasets/SynthLabsAI/Big-Math-RL-Verified) | More than 250k problems with verifiable answers. A larger pool if we scale up later. Answers only, no solutions. | verified 2026-12-03 | — |
| **DeepScaleR-Preview dataset** | (cited in [arXiv 2504.20571](https://arxiv.org/abs/2504.20571)) | About 40k AIME/AMC/Omni-MATH/Still problems. Answers only. A fallback pool. | verified 2026-12-03 (via citation) | — |

## 7. Models

| Resource | Link | Role | Status |
|---|---|---|---|
| **Qwen3.5-0.8B / 2B** (dense, multimodal, 262K context; thinking and non-thinking modes, non-thinking by default). The card warns **0.8B is prone to thinking loops** and gives recommended thinking-mode sampling: temp 1.0, top_p 0.95, top_k 20, presence_penalty 1.5. | [Qwen3.5-0.8B card](https://huggingface.co/Qwen/Qwen3.5-0.8B) · [Unsloth guide](https://unsloth.ai/docs/models/qwen3.5) · [vLLM Qwen3.5 recipe](https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3.5.html) (linked from the card) | **Policy models** (thinking mode on). **Notes, read from the card and `chat_template.jinja` on 2026-12-03:** thinking switch = chat-template kwarg `enable_thinking`. On: the prompt ends with `<think>\n`. Off: the prompt ends with an empty `<think>\n\n</think>\n\n`. Text-task sampling: thinking T=1.0/top_p 0.95/top_k 20/presence 1.5; non-thinking T=1.0/top_p 1.0/top_k 20/presence 2.0. (The card's own benchmarks used T=0.6 in thinking mode, which is inconsistent.) Output length 32,768, or 81,920 for competition math. Math instruction: "Please reason step by step, and put your final answer within \boxed{}." When the card was written, vLLM main/nightly was required. Architecture `Qwen3_5ForConditionalGeneration` (vision + language; mixes full and linear attention). | used (`stratdiv/generate/`) |
| **Qwen3.5-0.8B-Base**: pretrained only; the card says it is meant for fine-tuning and in-context experiments, not chat. (No 2B-Base repo found as of 2026-12-03.) | [model card](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base) | **Headroom diagnostic:** compare its few-shot U@k with the post-trained model's to see how much diversity post-training removed | verified 2026-12-03 |
| **OLMo-2-0425-1B ladder**: the same model released at each post-training stage: Base → SFT (Tülu 3 variant; intermediate checkpoints every 20 steps) → DPO → Instruct (after RLVR) | [Base](https://huggingface.co/allenai/OLMo-2-0425-1B) · [SFT](https://huggingface.co/allenai/OLMo-2-0425-1B-SFT) · [Instruct](https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct) | **Later:** a controlled "starting point" experiment (does post-training stage decide when diversity plateaus?), the non-Qwen control, and open pretraining data for contamination work. Likely weak on HARP. | verified 2026-12-03 |
| **Qwen3.8-27B** (dense 27B vision-language model, 262K context, Apache 2.0; FP8 variant available) | [collection](https://huggingface.co/collections/Qwen/qwen38) | Main strategy judge (BF16, TP=2 on two A6000s) | verified 2026-12-03 |
| **Inkling 2 Mini** (Thinking Machines; MoE with 26.4B total / 3.4B active parameters) | [LM Studio page](https://lmstudio.ai/models/thinkingmachines/inkling-2-mini) | Second judge, used to measure agreement between judges | verified 2026-12-03 |

---

## Pending verification (not yet confirmed, do not cite)

- MATH dataset (Hendrycks et al., 2021) and its Hugging Face mirror; MATH-500 (`HuggingFaceH4/MATH-500`)
- Policy model cards: Qwen2.5-Instruct 0.5B/1.5B/3B, Llama-3.2-1B/3B-Instruct, Qwen3-0.6B/1.7B
- vLLM offline API (`LLM`, `SamplingParams`, `RequestOutput`) as used in `stratdiv/generate/backends.py`: written from documented usage, **not yet run**. Confirm with a smoke test on the GPU node, including whether Qwen3.5 needs a language-model-only flag to skip the vision encoder.
- APPS / TACO / MBPP train splits (code training pool)
- OpenELM / Evolution through Large Models
- GSM-Symbolic (arXiv 2410.05229): template-based number and name perturbation. Known only from papers that cite it; its own page has not been checked.
- OLMo small models, and tools for searching their open pretraining data (for the later control model)
- Qwen3.5 knowledge cutoff (undisclosed as of 2026-12-03; release 2026-03-02)

## Changelog

- **2026-12-03:** Qwen3.5 → used (`stratdiv/generate/`). Recorded the thinking switch, the sampling presets, output length, and the math instruction from the card and chat template. Clarified the vLLM pending item: the backend is unrun.
- **2026-12-03:** Math-Verify → used (`stratdiv/verify/answers.py`, v0.9.0). Recorded its API asymmetry, the threading limit, and four parsing pitfalls found while auditing HARP's gold answers.
- **2026-12-03:** HARP → used (`stratdiv/data/harp.py`). Rewarding the Rare → used (verbatim math judge prompts in `prompts/rtr/`, taken from the ACL Findings 2026 PDF the user provided).
- **2026-12-03:** Read Rewarding the Rare (paper and repo). Recorded its judge pipeline, its limitations, and where the prompts are. Status → read. Marked as candidate A for judge selection in Experiment 0a.
- **2026-12-03:** Added Qwen3.5-0.8B-Base (headroom diagnostic) and the OLMo-2-0425-1B stage ladder (later control) to §7 Models.
- **2026-12-03:** Added contamination tools to §4 (MATH-Perturb, Min-K% Prob, Min-K%++). Noted that the 2507.10532 prefix test is our probe. Added GSM-Symbolic, OLMo data search, and the Qwen3.5 cutoff to Pending.
- **2026-12-03:** Added §6 Math problem sources (HARP, AoPS-Instruct/LiveAoPSBench, Big-Math, DeepScaleR) and the Qwen3.5-0.8B/2B policy models. Renumbered Models to §7.
- **2026-12-03:** Created the file. Added 23 verified sources across prior work, QD search, diversity measurement, evaluation pitfalls, verification, and judge models.
