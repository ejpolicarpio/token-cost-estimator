# Token Cost Estimator

Works out what an LLM request will cost **before** it runs, records what it actually cost
afterwards, and raises an alert when a budget threshold is crossed.

The interesting part is that cost has two halves and only one is knowable in advance:

- **Prompt tokens are exactly countable.** Tokenizers run locally, so this needs no API
  call and no money — `tiktoken` is OpenAI's own tokenizer, and Llama models ship theirs.
- **Completion tokens are not.** You cannot know how long an answer will be until it
  exists, so the estimate is a bound or a forecast, never a fact.

Every design decision here follows from that asymmetry.

## Status

**Phases 1 (counting) and 2 (pricing) are done.** Local counts match `llama3.2:3b`'s own
`prompt_eval_count` exactly — 13/13 cases, zero error, including multi-turn, system
messages, CJK, emoji and code. Prices come from published sheets, versioned by
`effective_from`, in `Decimal` throughout.

## Quick start

```bash
just install          # deps + downloads tokenizer vocabularies
just dev

# count a prompt
curl -X POST localhost:8080/count -H 'content-type: application/json' \
  -d '{"model":"llama3.2:3b","messages":[{"role":"user","content":"Hello"}]}'

# price a known usage
curl -X POST localhost:8080/price -H 'content-type: application/json' \
  -d '{"model":"gpt-4o","usage":{"prompt_tokens":26,"completion_tokens":0}}'
```

```json
{"model":"llama3.2:3b","count":{"content_tokens":1,"overhead_tokens":25,"total":26}}
{"cost":{"input_cost":"0.000065","total":"0.000065"},"total_display":"0.00"}
```

## What phase 1 found

**Counting the caller's text answers a question nobody asked.** The model never sees the
raw prompt. It sees the prompt rendered into a chat template, and the provider bills the
rendered result. For `llama3.2`, "Hello" is 1 token of content wrapped in 25 tokens of
template:

```
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

Cutting Knowledge Date: December 2023

<|eot_id|><|start_header_id|>user<|end_header_id|>

Hello<|eot_id|><|start_header_id|>assistant<|end_header_id|>

```

That 25 decomposes exactly: 1 BOS + 15 system block + 4 user header + 1 separator + 4
assistant header. Two parts are easy to miss and both are billed:

- **The system block is emitted even with no system message.** The "Cutting Knowledge
  Date" preamble costs 15 tokens before anyone has said anything.
- **The trailing assistant header is part of the prompt,** not the completion, so it is
  billed at the input rate.

Consequences that matter for a cost estimator:

- Overhead is a **fixed tax per request**, so it is invisible on a long prompt and
  dominant on a short one. A naive counter under-bills a one-word prompt by 26x — and
  short prompts are the high-volume case.
- Overhead **grows per turn**, not per request, so it cannot be modelled as a constant
  once conversations are involved.
- It is **per model family**. The same "Hello" is 26 tokens on `llama3.2` and 8 on
  `gpt-4o`. Overhead is not a detail to be normalised away.

`TokenCount` therefore reports `content_tokens` and `overhead_tokens` separately, and
providers bill `total`.

### Tokenizers are not interchangeable

The two OpenAI vocabularies agree on plain English and diverge sharply elsewhere, which
is exactly how a wrong encoding stays hidden until a non-English caller shows up:

| Text | `o200k_base` | `cl100k_base` |
| --- | --- | --- |
| `The quick brown fox jumps over the lazy dog.` | 10 | 10 |
| `こんにちは世界` | 2 | 4 |
| `🙂🙂🙂` | 3 | 6 |

The registry resolves models by longest-matching prefix so that `gpt-4o` (`o200k_base`)
is never swallowed by the `gpt-4` rule (`cl100k_base`).

## How counts are verified

The ground truth is `prompt_eval_count` from a local Ollama — a number the model reports
after evaluating the prompt, not one we computed. `just validate` prints the comparison:

```
case                                local  actual  frozen  error
empty: pure template overhead          25      25      25     +0
multi-turn with system                 47      47      47     +0
...
OK: 13/13 prompts counted exactly.
```

Those measured totals are frozen into `tests/conftest.py`, so the fast suite checks them
without Ollama running, and `test_golden_numbers_have_not_drifted` re-checks them against
the live model — otherwise an Ollama or model upgrade could change the template and the
fast suite would keep passing forever.

## What phase 2 found

**Prefix matching is right for tokenizers and wrong for prices.** Dated snapshots share
a vocabulary but not a price:

| Model | Input | Output | Same tokenizer? |
| --- | --- | --- | --- |
| `gpt-4o` | $2.50 | $10.00 | yes |
| `gpt-4o-2024-05-13` | **$5.00** | **$15.00** | yes |
| `gpt-3.5-turbo-0125` | $0.50 | $1.50 | yes |
| `gpt-3.5-turbo-1106` | **$1.00** | **$2.00** | yes |

So price lookup is **exact-match** and an unrecorded snapshot raises, while tokenizer
lookup stays prefix-based. A prefix fallback in pricing would silently halve the bill.

**There are three rates, not two,** and the cache discount is not a fixed ratio — 90% on
`gpt-5`, 50% on `gpt-4o`, 75% on `gpt-4.1-nano`, and absent entirely on `gpt-5-pro`. So
it is stored, never derived. `cached_input: null` means *no cached rate exists*, which is
not the same as a rate of zero; conflating them would bill cached tokens as free.

Cached prompt tokens are modelled as a **subset** of `prompt_tokens`, not an addition, so
they are never billed twice.

### Rounding: exact arithmetic, rounded only at display

Every division is by a power of ten, so costs are exact and there is nothing to round
during arithmetic. Rounding per request would be actively wrong:

| | Value |
| --- | --- |
| 26 tokens of `gpt-4o` | `$0.000065` |
| Rounded to the cent, per request | `$0.00` |
| × 1,000,000 requests, exact then rounded | **`$65.00`** |
| × 1,000,000 requests, rounded then summed | `$0.00` |

`to_display()` is the only place rounding happens, `ROUND_HALF_UP`, and its output never
feeds back into arithmetic.

Prices are stored in JSON as **strings**, because `json.load` parses `2.50` into a float
and `Decimal(0.1)` is `0.1000000000000000055511151231257827`. A float reaching a price
field raises rather than being silently absorbed.

## Known limitations

| Limitation | Why | Upgrade path |
| --- | --- | --- |
| OpenAI overhead is unverified | It follows OpenAI's published accounting rule (`3 + 3 + role` per message), but confirming it needs a paid call to compare against a real `usage.prompt_tokens`. The vocabulary is exact; only the envelope is taken on trust. | Add the same live-comparison test the Llama path has, once a key is available. |
| Anthropic is unsupported | There is no public local tokenizer for Claude. `for_model` raises rather than substituting a near-enough one, because a plausible wrong count is worse than no count. | Anthropic's count-tokens endpoint, if the "no network" rule is relaxed for it. |
| Tool/function payloads are not counted | Both families add tokens for tool schemas that the current rules do not model. | Extend `count_messages` once phase 3 needs tool calls. |
| Special tokens in caller text are counted as special | `<\|eot_id\|>` typed by a user tokenizes as a real control token. This *matches* Ollama, so the count is correct — but it is a prompt-injection surface, not just an accounting one. | Sanitise on the way in; the count follows whatever the provider actually does. |
| Vocabularies are downloaded, not vendored | The Llama file alone is 17 MB. | Already handled: `just install` fetches them, and every count afterwards is offline. |
| Price history starts on the date it was recorded | Only *today's* published prices are observable. What `gpt-4o` cost in March 2026 was never recorded and cannot be reconstructed from the vendor's current page. | The mechanism guarantees stable recomputation **going forward**: every price change adds a row and history accumulates. Asking about a date before the earliest row raises rather than guessing. |
| `llama3.2:3b` is priced at $0.00 | It runs on hardware you already own, so the marginal per-token cost really is zero. It had no published hosted price at retrieval — Together and Groq have both dropped it from their serverless catalogs. | If you later run it hosted, add a sheet for that provider; `effective_from` handles the transition. |
| Only USD | Every sheet carries a `currency` field, but nothing converts between currencies. | Conversion needs dated FX rates, which is the same versioning problem again. |

Llama vocabularies come from the ungated `unsloth/Llama-3.2-3B-Instruct` mirror —
`meta-llama/*` needs an accepted licence and an auth token, so a fresh clone would
otherwise need a Hugging Face account.

## Commands

| Command | What it does |
| --- | --- |
| `just install` | Sync dependencies, then fetch tokenizer vocabularies |
| `just fetch-tokenizers` | Download vocabularies (idempotent) |
| `just dev` | Run the API on `$PORT` (default 8080) |
| `just test` | Fast suite — no network, no database, no Ollama |
| `just test-integration` | Live checks against a running Ollama |
| `just validate` | Print local vs actual counts and the error |
| `just codestyle` | Auto-fix with ruff |
| `just check-codestyle` | ruff lint + format check + `ty` type check |
| `just kill 8080` | Kill whatever holds a port |

## Roadmap

| # | Phase | Status | What it adds |
| --- | --- | --- | --- |
| 1 | Counting | ✅ | Tokenizer per model family; validated against real counts |
| 2 | Pricing | ✅ | Versioned price sheets, `Decimal` money, explicit rounding |
| 3 | Estimation | ⬜ | Exact prompt cost + bounded/forecast completion cost |
| 4 | Recording | ⬜ | Actual cost per request, attributed by endpoint and caller |
| 5 | Budgets | ⬜ | Thresholds per period, soft vs hard limits |
| 6 | Alerts | ⬜ | Idempotent notification when a threshold is crossed |
| 7 | Reporting | ⬜ | Spend by endpoint, model, caller, over time |
