# kv-relay-audit-paper

Code for *When Does Latent Communication Pay? A Causal Audit of Relayed KV
Caches in Multi-Agent LLMs* by Jiaming Cheng, Subhransu Das, and Rajiv Ramnath.

![Causal audit design](assets/fig1-audit.png)

An experiment is what the paper calls a *cell*.

## Install and test

Use Python 3.10 and [uv](https://docs.astral.sh/uv/) from the repository root.

```sh
uv sync --locked
uv run pytest
```

For analysis and tables only, use `uv sync --locked --no-default-groups`.
Append `--extra figures` for plots, `--extra run` for experiments, or both.

## Regenerate the tables and figures

From the bundled aggregates in `results/aggregates/` and the gold-collision
counts in `results/gold-collisions.json` (CPU only):

```sh
uv run --no-sync kv-relay-audit analyze  # results/derived/analysis.json
uv run --no-sync kv-relay-audit tables   # results/derived/tables/*.tex
uv run --no-sync kv-relay-audit figures  # results/derived/figures/*.pdf
```

### Paper tables → `results/derived/tables/` (LaTeX rows)

- `tab:calibrated`: `main-calibrated.tex`, then `c2c.correct` and
  `kvcomm.correct` from `results/derived/analysis.json` (true, direct, intact,
  deranged, zero; seeds 42/43/44). `supplement-calibrated.tex` adds contrasts.
- `tab:natural`: `natural-full.tex` without the raw TOST and two-sided p
  columns. `natural.tex` also omits the two arm accuracies.
- Bootstrap intervals: `boot.tex`. Per-seed accuracies: `seed-td.tex`
  (true/deranged) and `seed-zr.tex` (zero/random).
- Prose QA: `prose-native.tex`, `c2c-prose.tex`.
- Receiver only: `norelay.tex`. Llama control: `llama.tex`.
- Claims and contrasts: `claimmap.tex`.

### Paper figures → `results/derived/figures/`

- `fig:dissociation`: `fig2-dissociation.pdf`.
- `fig:delivered`: `fig3-delivered.pdf`.
- Margin sensitivity: `figS1-margin-ladder.pdf`.
- Receiver-only placement: `figS2-norelay-placement.pdf`.

## Run an experiment

Choose a TOML spec in `experiments/`. Use one bfloat16-capable CUDA GPU for
`run` and two for `hlfr` by default. Use the same GPU model throughout an
experiment. You need Hugging Face access to the specified revisions. Registry
and prose data are in `data/`. GSM8K, ARC-Challenge and MedQA download from
Hugging Face on first use.

```sh
spec=experiments/receiver-necessity-qwen3-8b.toml
uv run --no-sync kv-relay-audit run "$spec" --arm true_private --seed 42 \
    --ledger ledgers/true_private-42.jsonl
uv run --no-sync kv-relay-audit aggregate receiver-necessity-qwen3-8b \
    --format kv-relay-audit --out ledgers/summary.json \
    ledgers/true_private-42.jsonl

spec=experiments/hlfr/hlfr-gsm8k.toml
uv run --no-sync kv-relay-audit hlfr "$spec" --ledger ledgers/hlfr.jsonl
uv run --no-sync kv-relay-audit hlfr-random-token "$spec" \
    --hlfr-ledger ledgers/hlfr.jsonl --ledger ledgers/random-token.jsonl
```

For a full rerun, pass every ledger of the spec to `aggregate` under the spec's
name, replace that file under `aggregates/` in a copy of `results/`, and run
`analyze --results` on the copy; `collisions` recounts `gold-collisions.json`.

## Extensions

Set `--baseline-root` to the directory containing the third-party checkouts
listed in the C2C or KVComm spec. Run each in its own uv project:

```sh
uv run --project extensions/c2c kv-relay-audit-c2c run --help
uv run --project extensions/c2c-prose kv-relay-audit-c2c run --help
uv run --project extensions/kvcomm kv-relay-audit-kvcomm run --help
uv run --directory extensions/c2c pytest
uv run --directory extensions/c2c-prose pytest
uv run --directory extensions/kvcomm pytest
```

## Citation

The paper appears at AAAI-27 (2027). Use the preferred paper citation in
`CITATION.cff`.

## License

Code and `results/`: Apache-2.0 (`LICENSE`, `NOTICE`). Generated
receiver-necessity data in `data/`: CC BY 4.0 (`DATA-LICENSE`).
`assets/fig1-audit.png`: Figure 1 of the paper, © AAAI, under neither license.
