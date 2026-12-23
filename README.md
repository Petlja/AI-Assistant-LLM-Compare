# AI-Assistant-LLM-Compare

CLI (`plcmp`) for comparing LLM answers to teacher prompts on course lessons:
run models on a test set, have a judge model compare two sets of answers,
prepare blind files for human rating, score answers with the fine-tuning
pipeline's judge for comparison with human verdicts, and build a survey.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13+. Clone
[PLCT-Server](https://github.com/Petlja/PLCT-Server) next to this repo; it is a
path dependency and provides the model registry and the lesson context.
`plcmp calibrate` also needs
[AI-Assistant-Fine-Tuning](https://github.com/Petlja/AI-Assistant-Fine-Tuning)
next to this repo, or `AI_ASSISTANT_FINE_TUNING_PATH` set to it.

```bash
uv sync
uv run pytest
```

| Variable | Default | Used for |
|---|---|---|
| `OPENAI_API_KEY` | | Models on the OpenAI API |
| `CHATAI_AZURE_API_KEY` | | Judge and scorer on Azure |
| `CHATAI_AZURE_ENDPOINT` | see `config.py` | Azure endpoint |
| `VLLM_URL` | `http://localhost:8000/v1` | Models served by vLLM |
| `PLCT_AI_CTX_URL` | see `config.py` | Lesson context bundle used by `prepare` |
| `AI_ASSISTANT_FINE_TUNING_PATH` | sibling folder | Fine-tuning repo, for `calibrate` |

Model names (`-m`, `--model-a`, `--judge-model`, ...) are looked up in
PLCT-Server's model registry.

## Test cases

A test case file is a YAML list. Each case has `case_key`, `course_key`,
`activity_key`, `activity_url`, `activity_desc` and `prompt`:

```yaml
- case_key: A1
  course_key: kurs-sesti
  activity_key: ee8759b0-069a-40da-87fb-b9518e39fa59
  activity_url: https://petlja.org/sr-Latn-RS/kurs/368/7/5577
  activity_desc: Информатика 6 / Python / Променљиве
  prompt: |
    Издвој главне концепте из ове лекције.
```

- `eval/test-cases.yml`: default set (4 cases)
- `test.yaml`: 19 cases
- `eval/test-cases-drafts/`: draft sets in English and Serbian

## Commands

Commands run in order: `prepare`, then `inference` once per model and take,
then any of `judge_compare`, `human_eval`, `calibrate` and `survey`.

### `plcmp prepare`

Loads test cases, builds each case's system message from the lesson context,
and writes `<cases dir>/output/<cases name>-sysmsg.json`.

| Option | Default | Description |
|---|---|---|
| `-c, --cases` | `eval/test-cases.yml` | Test case YAML |

```bash
uv run plcmp prepare -c eval/test-cases.yml
```

### `plcmp inference`

Runs one model on every case and saves `<case>_<take>_<model>.txt`, `.html`
and `.json` next to the cases file.

| Option | Default | Description |
|---|---|---|
| `-c, --cases` | `eval/output/test-cases-sysmsg.json` | `prepare` output |
| `-m, --model` | `gpt-4o` | Model |
| `--take` | `1` | Take index for this run |
| `-t, --temperature` | `0.5` | Sampling temperature |

```bash
uv run plcmp inference -m gpt-4o --take 1 -t 0.7
uv run plcmp inference -m gpt-4o --take 2 -t 0.7
uv run plcmp inference -m Qwen/Qwen3-14B
```

### `plcmp judge_compare`

Sends the saved answers of side A and side B to a judge model. Each pair is
judged twice with the A/B order swapped. If the two verdicts disagree, the
result is `Inconsistent`.

With one cases file, both sides share a system message and only the model or
the take differs. With `--cases-b`, each side is judged against its own system
message, to compare a system-message change.

| Option | Default | Description |
|---|---|---|
| `-c, --cases` | `eval/output/test-cases-sysmsg.json` | `prepare` output for side A (and B) |
| `--cases-b` | none | Separate `prepare` output for side B |
| `--model-a` | `gpt-4o-mini` | Side A model |
| `--model-b` | `gpt-4o` | Side B model |
| `--model-a-take` | `1` | Side A take |
| `--model-b-take` | `1` | Side B take |
| `--judge-model` | `gpt-4o` | Judge model |
| `--checks` | none | Cases YAML whose `# checks:` comments are passed to the judge as points an answer must cover |
| `--azure / --openai` | `--azure` | Send the judge to the Azure deployment of the same name, or to the OpenAI API. vLLM judges are not affected. |

Writes next to the cases file:

- `<case>_a<N>_b<M>_<a>_vs_<b>_judge_<judge>.html` / `.json`: per-case result
- `summary_<run>.txt`: average scores, win rates, position agreement
- `judge_results_<run>.yml`: per-case verdicts, with A always `--model-a`

```bash
uv run plcmp judge_compare --model-a gpt-4o --model-b gpt-4o \
  --model-a-take 1 --model-b-take 2 --judge-model gpt-5.2
```

### `plcmp human_eval`

Creates the files for blind human rating of the same answer pairs. Which answer
is shown as A is shuffled per case with a fixed seed. Re-running keeps verdicts
already filled in, and remaps them if the layout changed.

Writes to `<out-dir>/<pair>/`:

- `human_feedback.yml`: the rater fills in `human_verdict` (`A`, `B` or `Tie`) and optional `human_notes`
- `assignment.yml`: maps displayed A/B to the real model and take. Do not give it to raters.
- `index.html`: side-by-side viewer

| Option | Default | Description |
|---|---|---|
| `-c, --cases` | `eval/output/test-cases-sysmsg.json` | `prepare` output |
| `--model-a` | `gpt-4o` | Side A model, before the shuffle |
| `--model-b` | `gpt-4o` | Side B model, before the shuffle |
| `--model-a-take` | `1` | Side A take |
| `--model-b-take` | `2` | Side B take |
| `-o, --out-dir` | `eval/output/human_eval` | Output folder |
| `--seed` | `0` | Shuffle seed |
| `--no-shuffle` | off | A is always `--model-a` |
| `--force` | off | Regenerate, discarding filled-in verdicts |

### `plcmp calibrate`

Scores each answer of a pair on its own with the fine-tuning repo's judge
(`ai_assistant_fine_tuning/judging.py`), then derives an `A` / `B` / `Tie`
verdict from the two substance scores. A difference within `--tie-band` is a
`Tie`. Scores are cached on disk per answer, model, take and scorer.

Writes to `<out-dir>/<pair>/` the same `human_feedback.yml`, `assignment.yml`
and `index.html` as `human_eval`, plus `eval_answers.yml`: the scores and
derived verdict, row-aligned with `human_feedback.yml` and in the order the
rater sees.

| Option | Default | Description |
|---|---|---|
| `-c, --cases` | `eval/output/test-cases-sysmsg.json` | `prepare` output |
| `--model-a` | `gpt-4o` | Side A model, before the shuffle |
| `--model-b` | `gpt-4o` | Side B model, before the shuffle |
| `--model-a-take` | `1` | Side A take |
| `--model-b-take` | `2` | Side B take |
| `--scorer-model` | fine-tuning judge's default | Teacher model for the judge |
| `--tie-band` | `5` | Largest score difference that counts as a tie |
| `-o, --out-dir` | `eval/output/calibrate` | Output folder |
| `--seed` | `0` | Shuffle seed |
| `--no-shuffle` | off | A is always `--model-a` |
| `--force` | off | Regenerate, discarding filled-in verdicts |
| `--concurrency` | `4` | Parallel scoring calls |

### `plcmp survey`

Scans a folder for `inference` HTML/JSON outputs and writes a SurveyJS
`survey.json` there.

| Option | Default | Description |
|---|---|---|
| `-o, --output-dir` | `eval/output` | Folder with `inference` outputs |

## Other tools

- `tools/alignment_report.py`: compares a filled `human_feedback.yml` with
  `calibrate`'s `eval_answers.yml` and/or `judge_compare`'s
  `judge_results_<run>.yml`.

  ```bash
  uv run python tools/alignment_report.py --human <pair>/human_feedback.yml \
    --answers <pair>/eval_answers.yml --judge judge_results_<run>.yml
  ```

- `eval/survey-response-analysis-notebook.py`: notebook (percent format) that
  loads `eval/survey-responces.json` and `eval/output/survey.json`, aggregates
  the ratings, and writes CSV tables to `eval/results/`. Open-ended answers are
  summarized with an OpenAI model when `OPENAI_API_KEY` is set.
