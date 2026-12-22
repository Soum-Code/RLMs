# RLMs: what happens when an LLM keeps refining its own answer?

Ask a model a question, then ask it to improve its answer, again and again. Does the answer settle? And if it does, is it any good?

I ran this loop on GPT-2 and on GPT-OSS 20B (through Ollama) and measured how much each answer changed from the one before.

## What I found

**Settling is not the same as being right.** GPT-2 was asked what year World War II ended:

| Round | Answer | Similarity to the previous round |
|---|---|---|
| 1 | "It was in 1943." | – |
| 2 | "The Germans were already in the zone of attack…" | 0.496 |
| 3 | exactly the same text as round 2 | **1.000**, so the detector says "converged" |

The answer was wrong, then drifted off the question, then stopped changing. A check that only looks at similarity calls that a success. The full run is in [`results_utf8.txt`](results_utf8.txt).

**A stricter check changes the verdict.** With a simple cut-off of 0.85 between two rounds, GPT-2 "converged" on all 4 prompts. The later detector also looks at keyword stability, variance and oscillation, and found no convergence on any of its 3 prompts ([`convergence_results.txt`](convergence_results.txt)). The two runs used different prompts, so this is a hint and not a controlled comparison.

## Failure modes I saw

- **Repetition:** the model repeats the prompt or its own text instead of improving it.
- **Drift:** the answer slowly leaves the question.
- **Oscillation:** the answer switches between different structures.

## How it works

1. **Generate** an answer, then ask the model to improve it.
2. **Measure** each round: semantic similarity (`all-MiniLM-L6-v2`), keyword overlap, oscillation and variance.
3. **Intervene** when the loop looks stuck: stop early, change the prompt, add diversity, or ask for error correction.

## Limits

- **There is no evidence yet that the interventions help.** The only comparison with a plain loop is 3 prompts on GPT-2 ([`phase3_results.txt`](phase3_results.txt)).
- **The GPT-OSS 20B runs are not reliable.** About half of the saved outputs are empty, which gives a similarity of 0 for reasons that have nothing to do with convergence.
- **The runs are small:** 3 or 4 prompts each, with no score for whether an answer is correct.
- **`phase5_research_results.json` is not experiment data.** It comes from sample inputs written in the code, to try out the reporting functions.

## Run it

```bash
git clone https://github.com/Soum-Code/RLMs.git
cd RLMs
pip install -r requirements.txt

python rlm.py                    # the basic loop on GPT-2
python convergence_detector.py   # the stricter detector
python phase3_interventions.py   # plain loop against interventions
```

For GPT-OSS 20B, start [Ollama](https://ollama.com), run `ollama pull gpt-oss:20b`, then `python rlm_ollama.py`.

## Files

| File | What it does |
|---|---|
| `rlm.py`, `rlm_convergence.py` | The basic loop, and one with reflective prompts |
| `convergence_detector.py` | The stricter detector |
| `rlm_ollama.py`, `rlm_advanced_detection.py` | The same tests on GPT-OSS 20B |
| `phase3_interventions.py` | Interventions, and the comparison with a plain loop |
| `phase4_validation.py` | Grid search over the threshold, number of rounds and temperature |
| `phase5_advanced_research.py` | Reporting and scaling estimates, on sample inputs |
| `*_results.txt`, `*_results*.json` | Saved outputs |

## License

[MIT](LICENSE)
