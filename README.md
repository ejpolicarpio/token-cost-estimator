# Token Cost Estimator

Works out what an LLM request will cost **before** it runs, records what it actually cost
afterwards, and raises an alert when a budget threshold is crossed.

The interesting part is that cost has two halves and only one is knowable in advance:

- **Prompt tokens are exactly countable.** Tokenizers run locally, so this needs no API
  call and no money — `tiktoken` is OpenAI's own tokenizer, and Llama models ship theirs.
- **Completion tokens are not.** You cannot know how long an answer will be until it
  exists, so the estimate is a bound or a forecast, never a fact.

Every design decision here follows from that asymmetry.

📊 **[Visual architecture guide](https://ejpolicarpio.github.io/token-cost-estimator/)** —
the same material as diagrams, with the reasoning behind each decision.

## Status

**All seven phases are done** — counting, pricing, estimation, recording, budgets, alerts, reporting. Local counts match `llama3.2:3b`'s own
`prompt_eval_count` exactly — 13/13 cases, zero error, including multi-turn, system
messages, CJK, emoji and code. Prices come from published sheets, versioned by
`effective_from`, in `Decimal` throughout.

## Quick start

```bash
just install          # deps + downloads tokenizer vocabularies
just db-up            # Postgres on :5433 (phases 1-3 need no database)
just migrate
just dev

# count a prompt
curl -X POST localhost:8080/count -H 'content-type: application/json' \
  -d '{"model":"llama3.2:3b","messages":[{"role":"user","content":"Hello"}]}'

# price a known usage
curl -X POST localhost:8080/price -H 'content-type: application/json' \
  -d '{"model":"gpt-4o","usage":{"prompt_tokens":26,"completion_tokens":0}}'

# estimate a request that has not run yet
curl -X POST localhost:8080/estimate -H 'content-type: application/json' \
  -d '{"model":"gpt-4o","messages":[{"role":"user","content":"Explain what a hash map is."}],"max_tokens":512}'

# record what one actually cost (idempotent by request_id)
curl -X POST localhost:8080/usage -H 'content-type: application/json' \
  -d '{"request_id":"req_1","endpoint":"/v1/summarise","caller":"acme-corp","model":"gpt-4o","usage":{"prompt_tokens":1200,"completion_tokens":450}}'

# set a budget, then ask whether a request would breach it
curl -X POST localhost:8080/budgets -H 'content-type: application/json' \
  -d '{"name":"acme monthly","scope":{"type":"caller","value":"acme-corp"},"period":"monthly","limit_amount":"100","enforcement":"hard"}'
curl -X POST localhost:8080/budgets/check -H 'content-type: application/json' \
  -d '{"caller":"acme-corp","endpoint":"/v1/summarise","model":"gpt-4o","messages":[{"role":"user","content":"Hello"}],"max_tokens":512}'

# alerts raise themselves when recording pushes spend past a threshold
curl localhost:8080/alerts

# where the money went
curl "localhost:8080/reports/spend?start=2026-08-01T00:00:00Z&end=2026-09-01T00:00:00Z&group_by=model"
curl "localhost:8080/reports/timeseries?start=2026-08-01T00:00:00Z&end=2026-09-01T00:00:00Z&granularity=day"
```

```json
{"count":{"content_tokens":1,"overhead_tokens":25,"total":26}}
{"cost":{"input_cost":"0.000065","total":"0.000065"},"total_display":"0.00"}
{"floor_total":"0.000035","expected_total":null,"max_total":"0.005155"}
```

The last one is the whole project in three numbers: **$0.000035 guaranteed**, **at most
$0.005155**, and *expected* deliberately `null` — see [phase 3](#what-phase-3-found).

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

Money is also serialised plainly on the way out. `numeric(20,12)` returns zero as
`Decimal('0E-12')` — exactly zero, and unreadable as `"0E-12"` in a response. Calling
`normalize()` fixes that but introduces the opposite problem, turning `100` into `1E+2`,
so the `Money` type does `format(value.normalize(), "f")` to cover both ends. It applies
only to JSON: in Python the value stays a `Decimal`, so arithmetic is untouched.
`total_display` is exempt — its trailing zeros are the point.

## What phase 3 found

The project's premise is that completion length is unknowable in advance. Phase 3
measured it rather than assuming it.

**One prompt, one model, five runs, nothing changed:**

| Run | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- |
| Completion tokens | 432 | 454 | 502 | 319 | 512 |

**Across prompts of near-identical length** (seed fixed, so this is not sampling noise):

| Prompt | Prompt tokens | Completion | Ratio |
| --- | --- | --- | --- |
| `Name three colours.` | 29 | 7 | 0.24 |
| `What is 2+2?` | 32 | 9 | 0.28 |
| `Write a haiku about the sea.` | 33 | 18 | 0.55 |
| `List the steps to make tea.` | 32 | 390 | 12.19 |
| `Explain what a hash map is.` | 33 | 452 | 13.70 |

A one-token difference in prompt length separates a 7-token answer from a 452-token one.
The ratio spans **57×** over a prompt-length range of 29–37 tokens.

So prompt length predicts completion length essentially not at all, and any
ratio-based forecast would be confidently wrong. `NoForecaster` is the default: it
returns nothing until there is real history to learn from. An integration test asserts
this variance still exists — if it ever collapses, the decision deserves revisiting.

### What an estimate therefore reports

Three numbers, never collapsed into one:

| | Meaning | Knowable? |
| --- | --- | --- |
| `floor_total` | Prompt cost. Charged even if the model returns nothing. | **Exact** |
| `expected_total` | Forecast. `null` when there is no basis for one. | Guess |
| `max_total` | Ceiling from `max_tokens`. `null` when uncapped. | **Guaranteed** |

Two deliberate `null`s:

- **No forecast returns `null`, not `0`.** Zero would claim the model returns nothing.
  `null` says we do not know, which is true.
- **No `max_tokens` means no ceiling.** Without a cap the provider applies its own
  default, which we do not know — so nothing can honestly be called an upper bound.
  *A cost ceiling exists only if you ask for one.*

Every forecast carries a `basis` (`none`, `caller_hint`, `history`) for the same reason
prices carry a source URL: an untraceable number is an untrustworthy one. A forecast
above the ceiling is reported as-is rather than clamped, since that disagreement usually
means the cap is mis-set.

Verified against the live model: the prompt half matches `prompt_eval_count` exactly, and
the ceiling holds across every generation tested.

## What phase 4 found

Recording looks like the easy phase — the provider already tells you the token counts.
Two things make it not.

### Cost is stored, not recomputed

The obvious design stores tokens and derives cost on read. It is wrong: a price change
would silently rewrite every historical report. Last month's invoice must not move
because a new sheet was published today.

So the cost is computed once, at record time, and written to the row — **along with the
rates that produced it**:

```
request_id   | caller    | prompt | completion | input_rate | output_rate | total_cost
req_live_001 | acme-corp | 1200   | 450        | 2.500000   | 10.000000   | 0.007500000000
```

Storing the rates is what makes a row auditable *on its own*. You can verify the
arithmetic without the price sheet, and if a sheet is ever edited after the fact, the
discrepancy is detectable rather than invisible. It is the same reason an invoice line
shows the unit price rather than referring you to a catalogue.

Prices are looked up against **`occurred_at`, not now**, so replaying a backlog prices
each request at the rate that applied when it ran.

### Recording is the one place double-counting is silent

A failed write gets retried. A retried record with no idempotency key is counted twice,
and nothing looks wrong — the number just grows. So `request_id` is unique, and the
insert is:

```sql
INSERT ... ON CONFLICT (request_id) DO NOTHING RETURNING *
```

Not `SELECT`-then-`INSERT`: two concurrent retries would both see nothing, both insert,
and the loser would get a 500 from the unique index. With `ON CONFLICT` the loser reads
back what the winner wrote. A replay returns **200 instead of 201**, so a client can
tell the difference, and the **stored row wins** — a retry carrying different numbers
does not rewrite history.

### Attribution is the part you cannot add later

`endpoint`, `caller`, `model` and `provider` are first-class columns. You can add a
column to a table whenever you like; what you cannot do is backfill *who made* a request
that was recorded without saying. That's why they are required rather than optional.

Failed requests are recorded too — an outage is exactly when you want to know who was
calling, and a failed call can still have burned prompt tokens.

### `NUMERIC`, not float

`numeric(20,12)` for money and `numeric(12,6)` for rates. Twelve decimal places because
26 tokens of `gpt-4o` is `$0.000065`, and an integration test asserts that value
round-trips through Postgres unchanged. A float column would not give it back.

## What phase 5 found

### A hard limit needs a ceiling, and phase 3 already told us when there isn't one

A budget check asks "would this request breach the limit?" — which requires a number for
what the request *will* cost. Phase 3 produces three, and the choice matters:

| Check against | Result |
| --- | --- |
| `floor_total` | Under-protects — approves requests that then blow the budget |
| `expected_total` | A forecast, and there isn't one |
| `max_total` | The only number that can actually guarantee anything |

So hard limits check the **ceiling**. And since `max_total` is `null` when the caller set
no `max_tokens`, a hard limit on an uncapped request has nothing to check against. Rather
than guess, it returns a fourth outcome:

```
outcome=indeterminate  allowed=False
reason: request has no ceiling, so a hard limit cannot be guaranteed; set max_tokens
```

That is phase 3's `null` becoming operational. *You cannot enforce a hard spending limit
on a request with no token cap* — not a limitation of this implementation, but a fact
about LLM requests, and now one the system states out loud.

Soft limits are advisory, so an uncapped request is judged on spend so far.

### Four outcomes, and the most restrictive wins

```
ALLOW  →  WARN  →  INDETERMINATE  →  DENY
```

Several budgets can cover one request — a per-caller limit and a global one. They are not
votes: **budgets constrain**, so the worst verdict is the answer.

`INDETERMINATE` sits above `WARN` because "we cannot tell" is more serious than "you are
near the limit", and below `DENY` because a definite breach beats an unknown one.

### The `NULL != NULL` trap

`scope_value` is `NULL` for the common case — one $100 limit *per caller* rather than
$100 shared. The obvious unique constraint on `(scope_type, scope_value, period)` does
**not** work, because Postgres treats `NULL`s as distinct:

```sql
-- both of these insert successfully under a default UNIQUE constraint
('caller', NULL, 'monthly', hard, 100)
('caller', NULL, 'monthly', soft, 200)
```

Every request would then be judged twice by two limits that disagree. The fix is
`UNIQUE NULLS NOT DISTINCT` (Postgres 15+), and an integration test asserts the second
insert raises.

### Periods are UTC and half-open

`[start, end)`, so an instant belongs to exactly one window — a request at midnight counts
once, in the new day, rather than in both or neither. Anchored to UTC because a period
that shifted with the caller's timezone would put the same spend in different months
depending on who asked.

## What phase 6 found

### A condition that stays true is not an event

Spend crossing 80% is a condition. It stays true for the rest of the period, so a naive
`spend > threshold` check notifies on *every request from then on*. Recording the
crossing is what turns the condition into an event that happens once.

Six requests against a $1 monthly budget, warn at 80%:

| Request | Cumulative | Alerts fired |
| --- | --- | --- |
| $0.50 | 50% | — |
| $0.35 | 85% | **0.8** |
| $0.05 | 90% | — |
| $0.05 | 95% | — |
| $0.20 | 115% | **1.0** |
| $0.10 | 125% | — |

Two alerts from six requests. The naive version fires five times.

### The idempotency key includes the window

```
(scope_type, scope_value, period, window_start, threshold_ratio)
```

`window_start` is what makes this correct rather than merely quiet. Crossing 80% in
August must fire once; crossing 80% again in September is a **genuinely new event**, not
a duplicate. Without the window in the key, a budget would alert once and then never
again — silently, and for the lifetime of the system.

This is phase 4's idempotency idea in a different shape. There, "the same thing" was one
request recorded twice, keyed on `request_id`. Here it is one threshold crossed twice
inside one window. Same mechanism, different notion of sameness.

`NULLS NOT DISTINCT` applies again, for the same reason as `budget`: `scope_value` is
`NULL` for per-dimension budgets, and Postgres would otherwise treat every crossing as a
fresh row and notify every time.

### Insert first, notify only if the insert won

```sql
INSERT ... ON CONFLICT (...) DO NOTHING RETURNING id
```

Two requests crossing the same threshold at the same moment read the same spend, so both
would decide to notify. Letting the unique index arbitrate means exactly one insert
succeeds, and **the return value of the insert is what authorises the notification**.
Checking first and inserting after would let both through.

Delivery is best effort and happens after the record is written: a failed send is logged,
not raised, so a broken notifier cannot fail the caller's request. The trade-off is
explicit — a recorded-but-undelivered alert is never retried, because the row already
says it was handled.

## What phase 7 found

Reporting was the easiest phase, because the hard decisions were already made
elsewhere. Three of them paid out here.

**Costs are read, never recomputed.** They were priced once at record time against the
price that applied then, so a report of last month cannot move when a new price sheet is
published. Re-pricing on read would have undone phase 4 entirely.

**Amounts stay exact.** Rounding each row before summing would reintroduce the phase 2
error one layer up — a thousand requests at `$0.000065` is `$0.065`, and the same
thousand rounded per row is `$0.00`. A test asserts exactly that.

**Totals come from the window, not the visible rows.** `limit` truncates `rows`, and a
truncated report that also truncated its total would be quietly wrong in the direction
nobody checks.

Real output over 126 seeded requests:

```
=== spend by model ===
   gpt-4o             42 req   $0.906     $0.02157142/req
   gpt-4o-mini        42 req   $0.06012   $0.00143142/req
   llama3.2:3b        42 req   $0         $0/req
```

Identical traffic, **15x** the cost. That comparison is the reason the whole pipeline
exists, and it needed every phase before it to be trustworthy.

### Two implementations of the same aggregate

This is the first phase where the same question is answered twice — once in SQL for
production, once in Python for the fast suite. A bug in either is invisible from the
other side, so an integration test runs identical data through both and demands
identical results, across every `group_by` and every granularity.

That forced the two to agree on details that are easy to get wrong separately:
`date_trunc('week')` starts on Monday and so does `weekday() == 0`; ties break on the key
so paging is stable; `date_trunc` runs in UTC so reports bucket the same way budget
periods do.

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
| No forecast until phase 4 | Completion length is not predictable from anything available before the request runs, and there is no recorded history yet. `expected_total` is `null`. | Phase 4 records actuals; a `HistoricalForecaster` can then fill the `CompletionForecaster` Protocol with real percentiles. |
| An uncapped request has no ceiling | The provider's own default cap is not published per model. | Set `max_tokens`, or add a per-model default-output catalogue if one becomes available. |
| Reports are computed live | Every request re-aggregates. Fine at this size; the composite indexes from phase 4 cover the grouping columns. | Materialised rollups per day and dimension, refreshed on write or on a schedule. |
| Alerts log; they do not deliver | `LoggingNotifier` is the default. Slack, email and webhooks slot into the `Notifier` Protocol without touching the logic that decides *whether* to send. | Implement `Notifier`; the first project in this series already has signed-webhook delivery to borrow. |
| An undelivered alert is never retried | The row is written before the send, so a failed delivery is logged and dropped — the record already says it was handled. | Split "recorded" from "delivered" with a `delivered_at` column and a retry sweep. |
| Thresholds are the warn ratio and the limit | A budget cannot declare arbitrary thresholds like 25/50/75%. | `thresholds_for()` derives them from the budget; a `thresholds` column would replace it without touching the alerting logic. |
| Budgets advise, they do not block | `/budgets/check` answers before a call, but this service is not in the request path, so the caller decides what to do with a `deny`. | In-path enforcement needs middleware or a client wrapper — a change in what this service *is*, so it is deliberately its own decision. |
| A check is a snapshot, not a reservation | Two concurrent requests can both be told `allow` and together breach the limit. | Reserve the ceiling on check and release it on record, which turns a read into a write and needs its own locking design. |
| Recording is a separate call, not a proxy | This records usage reported to it; it does not sit in the request path and observe. A caller who never posts to `/usage` is invisible. | Phase 5 needs enforcement in-path anyway — a middleware or client wrapper that records automatically. |
| No aggregation yet | `/usage/{request_id}` reads one row. "What did this caller spend last month" is phase 7. | The indexes for it are already in place. |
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
| `just db-up` | Start Postgres on `:5433` and wait until it accepts connections |
| `just migrate` | Apply migrations |
| `just migration "name"` | Autogenerate a migration from the models |
| `just db-shell` | `psql` into the container |
| `just test` | Fast suite — no network, no database, no Ollama |
| `just test-integration` | Live checks against Ollama **and** Postgres |
| `just validate` | Print local vs actual counts and the error |
| `just codestyle` | Auto-fix with ruff |
| `just check-codestyle` | ruff lint + format check + `ty` type check |
| `just kill 8080` | Kill whatever holds a port |

## Roadmap

| # | Phase | Status | What it adds |
| --- | --- | --- | --- |
| 1 | Counting | ✅ | Tokenizer per model family; validated against real counts |
| 2 | Pricing | ✅ | Versioned price sheets, `Decimal` money, explicit rounding |
| 3 | Estimation | ✅ | Exact prompt cost + bounded/forecast completion cost |
| 4 | Recording | ✅ | Actual cost per request, attributed by endpoint and caller |
| 5 | Budgets | ✅ | Thresholds per period, soft vs hard limits |
| 6 | Alerts | ✅ | Idempotent notification when a threshold is crossed |
| 7 | Reporting | ✅ | Spend by endpoint, model, caller, over time |
