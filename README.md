# askgate pilot

Does a small "should I ask?" gate help a coding agent when the task description
leaves things out? This repo runs that test for $0: GitHub-hosted runners do the
work, a free NVIDIA endpoint is the coding model, and the official SWE-bench
harness grades the fixes.

## The question

Coding agents get vague tasks. They can guess (and break the fix), ask the user
(which costs the user's time), or look the answer up in the repo. **askgate** is a
0.6B model that makes that call for one question at a time: **use** what a search
found, **ask** the user, or **assume** a safe default and say so.

The pilot measures two things per setting: how many tasks the agent resolves, and
how many questions reach the user.

## Settings

| setting | the agent sees | asking |
|---|---|---|
| `full` | the original GitHub issue | none |
| `hidden` | a shortened issue with details removed | none |
| `ask` | the shortened issue | `ask_user "..."` goes straight to the simulated user |
| `askgate` | the shortened issue | `ask_user "..."` goes through the gate first |

In `askgate`, the gate searches the repository (BM25 over 15-line chunks of the
tracked files) and decides:

- **use**: the agent gets the top search hit; the user is not bothered.
- **ask**: the question goes to the simulated user.
- **assume**: the agent is told to state an assumption and continue.

**Clarify turn** (`clarify=first`, the default for `ask` and `askgate`). Left to
itself the coding model never called `ask_user` (0 calls in the 8 runs of the first
two smoke tests that allowed it, 4 of them on tasks with real gaps). So the first model call in these settings is a clarify
turn: before any command runs, the agent is asked what it needs from the issue's
author that it can't find in the repository, and answers with up to 3 `Q: ` lines
or `NONE`. Nothing in that reply is executed; a reply with neither is treated as
`NONE` and logged. Each question is routed exactly like an `ask_user` call (in
`askgate`: use returns the top repository hit, ask goes to the simulated user,
assume tells the agent to pick a default and state it), all answers come back in
one message, and the normal loop follows with `ask_user` still available. The
clarify turn counts as one of the run's steps, and its questions count against the
same question limit. `clarify=off` is the original behavior, which every run
before commit b5310d7 used. `full` and `hidden` never get a clarify turn.

A run counts **user questions** (questions that reached the user) separately from
`ask_user` calls. Each run allows at most 5 questions (clarify turn plus `ask_user`). The graded patch is the diff of
tracked non-test files when the run ends, whether the agent submitted or ran out
of steps.

**The simulated user** knows only the original issue. It cuts the issue into
pieces (code blocks, tracebacks, paragraphs), types each piece (error, repro,
behavior, env, context) and answers with the piece(s) that best match the
question: BM25 on the question's words plus a bonus when the piece is the kind of
thing asked for ("the traceback" matches error pieces). If nothing matches it
says it doesn't know. No model is involved, so answers are free and repeatable.

## Gate backends

- `rule`: word overlap between the question and the search hits, threshold 0.12
  (the askgate baseline). No dependencies.
- `model`: Qwen3-0.6B plus the askgate LoRA adapter, run on CPU with transformers.
  The adapter is trained with MLX; `scripts/convert_mlx_adapter.py` turns it into a
  PEFT adapter. `scripts/parity_check.py` checks the conversion: on 10 test prompts
  the transformers copy matched MLX within 0.0173 probability (mean 0.0095) and
  picked the same label 10/10. No weights are published in this repo.

## The agent

`pilot/agent.py` is a small bash-only loop in the style of
[mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) (MIT), whose
SWE-bench prompts it adapts: one model call per step, one bash command per
response, each command run in a fresh subshell inside the task's SWE-bench
Docker image. The submitted patch is `git diff` of tracked files, with changes to
test files dropped. Settings differ only in the task text and the `ask_user`
section of the prompt.

## Data

Nothing from the datasets is stored here. Jobs download them at run time, pinned
to a dataset commit (`pilot/data.py`):

- [cmu-lti/interactive-swe](https://huggingface.co/datasets/cmu-lti/interactive-swe)
  (Ambig-SWE; Vijayvargiya et al., 2025): shortened issues for SWE-bench Verified.
  It has no license on Hugging Face, so uploaded trajectories replace the
  shortened issue with a placeholder and a hash. Runs after Dec 22, 2026 also
  replace quotes of 8 or more words from it.
- [SWE-bench/SWE-bench_Verified](https://huggingface.co/datasets/SWE-bench/SWE-bench_Verified):
  Docker images, test scripts and log parsers for grading.

`tasks/pilot50.json` lists 50 tasks (seed 0, stratified by project) from the six
projects the gate never trained on (sympy, sphinx, pytest, requests, seaborn,
flask), restricted to the 96 tasks where askgate's extractor found at least one
missing error, reproducer or behavior detail in the short issue
(`tasks/gap_ids.json`). A task whose short issue keeps everything important
can't show a difference between asking and not asking, so those are left out.
Every task's SWE-bench image exists on Docker Hub. `tasks/smoke.json` is two
quick ones. `python scripts/make_tasks.py --only tasks/gap_ids.json` rebuilds both lists.

## Running it

Needs one repository secret, `NVIDIA_API_KEY` (free at build.nvidia.com). The free
tier allows 40 requests per minute per account, shared by everything using the
key. Each job gets `rpm / max_parallel` and spaces its own requests; 429 and 503
answers are retried with backoff. Only one pilot runs at a time (workflow
concurrency group).

```bash
# pipeline check: reference patches, no model calls
gh workflow run pilot.yml -f tasks=smoke -f agent=gold

# smoke test (2 tasks x 4 settings); add -f clarify=off for the original ask path
gh workflow run pilot.yml -f tasks=smoke -f rpm=12 -f max_parallel=8 -f step_limit=60

# full pilot with the rule gate: 50 tasks x 4 settings = 200 runs, up to 12,000 model calls
gh workflow run pilot.yml -f tasks=pilot50 -f rpm=30 -f max_parallel=10 -f step_limit=60

# askgate with the trained gate (adapter packed as a .tar.gz at a URL you control)
gh workflow run pilot.yml -f tasks=pilot50 -f settings=askgate -f gate_backend=model \
  -f gate_adapter=https://example.com/askgate-peft.tar.gz \
  -f gate_offsets='{"use":0,"ask":-0.3,"assume":-0.6}' -f rpm=30 -f max_parallel=10 -f step_limit=60
```

Only run the pilot when nothing else is using the key, or lower `rpm` so the
total stays under 40. To pack an adapter: `scripts/convert_mlx_adapter.py MLX_DIR
local/peft`, check it with `scripts/parity_check.py`, then
`tar czf askgate-peft.tar.gz -C local/peft adapter_config.json adapter_model.safetensors`.

Each job uploads `run-<task>__<setting>` with the trajectory, the patch, the
prediction file, `meta.json` (steps, API calls, tokens, every question with its
phase, gate label and route, and the clarify turn's parse) and `grade.json` (SWE-bench resolved or not, plus harness logs). The
`summary` job merges them into `summary.json` and a table on the run page.

## Smoke test, Dec 16 2026

Model `nvidia/nemotron-3-ultra-550b-a55b`, 5 requests/minute in total (the key
was shared with another job), 35 steps per run, rule gate.
This first run happened in an earlier copy of this repo (its history was
replaced), so the run page is not public; three pytest runs were cancelled early
to free the key. The ask prompt and the task list changed after it (see the
commit log), so the next smoke run checks the `ask_user` path again.

| task | setting | resolved | user questions | model calls | minutes |
|---|---|---|---|---|---|
| psf__requests-1142 | full | yes | 0 | 35 | 27.8 |
| psf__requests-1142 | hidden | yes | 0 | 35 | 46.4 |
| psf__requests-1142 | ask | yes | 0 | 35 | 48.3 |
| psf__requests-1142 | askgate (rule) | yes | 0 | 35 | 50.0 |
| pytest-dev__pytest-7432 | full | yes | 0 | 35 | 27.9 |

What it showed: the harness, grading and summary work end to end (a gold-patch
check also resolved 4/4). Every run used all 35 steps without submitting; the
end-of-run diff was graded and was correct, so use 50 to 75 steps. The model
never called `ask_user` in the runs where it could; for requests-1142 the short
issue is nearly the whole original (360 vs 381 characters), so there was little to
ask about. Whether the agent asks on tasks with real gaps is still untested.

A second smoke run ([49958955055](https://github.com/neerajbhargav/askgate-pilot/actions/runs/49958955055))
used two tasks with real gaps (psf__requests-1724, pytest-dev__pytest-7205), `ask`
and `askgate` only, 60 steps, 5 requests/minute: 0 of 4 resolved, every run hit
the step limit, and `ask_user` was never called even though the prompt told the
agent to ask before changing code. That is why the clarify turn exists.

A third smoke run ([49968284708](https://github.com/neerajbhargav/askgate-pilot/actions/runs/49968284708))
had the clarify turn on, all four settings, 60 steps and 12 requests/minute in
total: 0 of 8 resolved. Each of the 4 clarify turns returned 3 `Q: ` questions
(no bash, nothing unparseable); 10 of the 12 questions reached the simulated user
(askgate sent one to the repository and assumed one), and the agent still never
called `ask_user` afterwards.
- psf__requests-1724 cannot be resolved in this harness: the reference patch fails
  too (gold check [49978945094](https://github.com/neerajbhargav/askgate-pilot/actions/runs/49978945094)),
  because a pass-to-pass test calls https://httpbin.org with the repo's 2013 CA
  bundle and gets CERTIFICATE_VERIFY_FAILED. Every agent patch for it, `hidden`
  included, passed all 6 fail-to-pass tests. Gold-check tasks before using them.
- On pytest-dev__pytest-7205 only `full` edited the right file; its output format
  failed 9 of 10 fail-to-pass tests. The other three ended with an empty patch. The
  simulated user's answers never included the `--setup-show` command line.
- 277 of 747 requests were retried; every logged error was a 429.

## Layout

```
pilot/data.py        download + pin the datasets
pilot/agent.py       the agent loop, container wrapper, patch extraction
pilot/llm.py         NVIDIA client with rate limiter and retries
pilot/user.py        simulated user
pilot/repo_index.py  repo search for the gate
pilot/gate.py        rule and model gate backends
pilot/prompt.py      the askgate prompt (identical to training)
pilot/run.py         one task x one setting
pilot/grade.py       SWE-bench harness wrapper
pilot/summarize.py   merge results
scripts/             task list, job matrix, model probe, adapter conversion, parity check
tests/               agent routing tests with a mock model (python -m unittest discover -s tests)
```

## License

MIT, for the code in this repository. Datasets and models keep their own terms.
