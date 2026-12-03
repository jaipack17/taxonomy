# Rewarding the Rare: strategy-clustering judge prompts (math)

**Source:** Hu, Wang, He, Wu, Zhao, Ng, Breazeal, Luu, Park, Hooi. *Rewarding the Rare: Uniqueness-Aware RL for Creative Problem Solving in LLMs.* Findings of ACL 2026, pp. 39765–39790. Appendix A.1 "Math Prompts", p. 39775. Preprint: arXiv 2601.08763.

The three `.txt` files are copied **verbatim** from Appendix A.1, including the paper's placeholder tokens (`<Insert Solutions String Here>`, `<Insert Stage 1 Output Here>`, `<Insert Category Dictionary Here>`, `<n_solutions>`). The only differences are line breaks, which follow the paragraph breaks in the paper's prompt boxes. Code fills the placeholders with `str.replace`, so the files stay identical to the paper.

| File | Paper's stage label | What it does |
|---|---|---|
| `math_stage1.txt` | Stage 1 (Qwen) | The judge reads all solutions to one problem and writes free-text groups by high-level method, stating its criteria first |
| `math_stage2.txt` | Stage 2 (GPT/o3) | Turns the Stage 1 text into `{group: "Solution i, Solution j"}` |
| `math_stage3.txt` | Stage 3 (GPT/o3) | Turns that dictionary into a list of group numbers, one per solution |

## Things the paper leaves unspecified (our choices are marked as ours)

1. **No problem-statement placeholder.** §3.2 says the judge "is prompted with the problem statement and all K reasoning traces", but the Stage 1 template has only a solutions slot. *Ours:* run both a verbatim variant and a variant with the problem prepended, and treat the difference as an ablation in Experiment 0a.
2. **Format of the "Solutions String".** Not given. *Ours:* `Solution 1:\n<text>\n\nSolution 2:\n<text>…`, matching the "Solution N" naming that Stages 2 and 3 expect.
3. **Which model runs Stages 2 and 3.** The appendix says "GPT/o3"; §4.1 implies the judge comes from the policy's own model family. *Ours:* a faithful run uses all three stages on our local judge; an adapted run replaces Stages 2–3 with JSON-schema-constrained decoding.
4. **Judge decoding settings, maximum trace length, and what to do when parsing fails.** Not stated. *Ours:* will be recorded in the judge config.
