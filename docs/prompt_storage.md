# Prompt storage

MongoDB uses four collections. Each call stays with the feature that
initiated it. For example, a portrait analyzed during a try-on belongs to
`tryon_prompts`, even when the same helper also serves Avatar Studio.

| Collection | Typical category | Calls captured when the corresponding step runs |
| --- | --- | --- |
| `avatar_prompts` | Normalized avatar style | Upload validation, identity analysis, rendering, avatar review |
| `cloth_prompts` | Requested or detected garment type | Validation, garment inventory, inventory audit, rendering, fidelity review. Includes direct cloth and Test Lab runs |
| `jewellery_prompts` | Requested or detected jewellery type | Combined validation and inventory, multi-view analysis, separation, inventory recheck, localization, cutout reviews, rendering |
| `tryon_prompts` | Upload role or occasion | Validation, portrait, garment and accessory analysis, length recheck, outfit curation, pose observation and planning, rendering, face, outfit, footwear, frame, pose and bangle reviews |

## Environments

`MONGODB_ENVIRONMENT` selects `development` or `production`. Each uses its own URI.
Missing credentials never redirect writes to the other database. Use `disabled`
to skip the connection entirely. Restart the app after changing the environment.

Production startup prepares collection indexes without inserting documents.
Only app generation routes capture prompts in production. This includes actual
validation attempts even if generation later fails. Test Lab, standalone
benchmarks, the local test tools and template seeding are excluded. The server
cannot distinguish a manually submitted sample from a real request to an ordinary
generation endpoint.

## Record types

- `kind: "template"` holds reusable instructions seeded from the source files.
- `kind: "call"` holds a provider call. Capture starts immediately before sending, so a failed submission can have a row. Flux retries share one row and update `attempts`; a row does not prove billing or success.
- `kind: "cache"` records a Try-On garment lookup that reused a memory entry or shared work within one request. Each hit has zero additional tokens and cost.
- `kind: "generated"` holds the existing per-item result prompt or a local cutout plan. This row can repeat prompt text from a call. Filter by `kind` before counting submissions.

## Identifiers

All document IDs and top-level reference fields ending in `_id` use BSON
`ObjectId`. Existing ObjectIds and their 24-digit hexadecimal representations
retain their value. MongoDB creates no separate collection for local references.

The API continues to use the existing text labels. The prompt store preserves
them in `job_key`, `item_key`, `run_key`, `case_key` and `comparison_key` where
available. For local labels, the corresponding ObjectIds group stages within a
request. The same item label in a different product job can have a different
ObjectId. Use the original keys to look up records across requests.

The old string primary key of each built-in template is preserved as
`template_key`. It has a unique sparse index. Generated results have a unique
index on the pair `job_key` and `item_key` that only applies to `kind: "generated"`.
Repeated provider calls remain separate records.

## Call fields

| Field | Meaning |
| --- | --- |
| `_id`, `request_id`, `sequence` | MongoDB document ID, shared request ID and 1-based submission order across the request's workers |
| `feature`, `endpoint`, `category`, `stage`, `created_at`, `source_image_count`, `source_image_key` | Owning feature, route, operation, UTC time, number of uploaded source images in the request and Python-assigned upload key shared by calls for one original image |
| `provider`, `model` | Provider and requested model |
| `prompt` | Exact OpenAI system text or final formatted Flux1 instructions, including any appended exclusions |
| `user_content` | OpenAI user text or ordered text and image slots. Image slots retain detail level only |
| `response_format`, `temperature`, `max_tokens` | OpenAI output contract and generation settings |
| `system_prompt_characters`, `user_prompt_characters`, `prompt_characters`, `image_input_count` | OpenAI text size by message part, total text size for the call, and image slots sent in that API call |
| `attempts`, `image_count`, `reference_image_count`, `output_image_count` | Flux1 submission attempts, references submitted and output images returned |
| `requested_width`, `requested_height`, `native_width`, `native_height`, `generation_parameters` | Requested canvas and provider output dimensions, plus resolution/aspect-ratio settings |
| `prompt_characters`, `prompt_tokens` | Final submitted prompt length; Flux1 does not expose prompt token usage, so `prompt_tokens` is null |
| `estimated_credits`, `credits`, `charged_credits`, `credits_refunded`, `cost_unit` | Model price estimate and provider-reported Flux credits. `cost_unit` is `flux_credits`; USD remains null unless `FLUX1_CREDIT_USD` is configured |
| `provider_status`, `job_id`, `latency_ms`, `status` | Final provider job state, provider job identifier, end-to-end generation time and application result |
| `job_id`, `item_id`, `upload_index`, `subject` | Local identifiers or validation target, where available. Validation may precede job creation |
| `garment_indices`, `accessory_indices`, `run_id`, `case_id`, `comparison_id` | Selected look inputs, Test Lab or benchmark references, where applicable |

Use `request_id` to join earlier validations to later processing. Use `source_image_key` to group every recorded OpenAI call attributed to one uploaded image within that request. Item IDs are
local to a request or job. They are not persistent product IDs. Category can
start as `all` or `auto` before the product has been identified.

## OpenAI usage

Filter by `{kind: "call", provider: "openai"}` across the four collections.
The initial insert records `status: "pending"` and `cache_status`. The same
document receives the remaining fields after the HTTP attempt finishes.
An interrupted write can leave a pending row. Older rows have no usage data.

| Field | Meaning |
| --- | --- |
| `status` | `success` for a 2xx response with choices and no error, `failed` for HTTP errors, transport failures or invalid responses. This describes the provider call only. |
| `latency_ms` | Elapsed HTTP request time in milliseconds, including failures. For cache events this measures lookup time only. |
| `input_tokens`, `output_tokens`, `total_tokens` | Provider prompt, completion and total counts. A missing total is derived when both counts are available. |
| `cached_tokens` | OpenAI cached input tokens, already included in input tokens. |
| `estimated_cost_usd` | Standard USD estimate from uncached input, cached input and output rates. Missing counts or unknown pricing yield null. Missing cache details assume full input rates. |
| `cache_status` | Application cache `hit`, `miss` or `not_applicable`. Compute hit rate as hits divided by hits plus misses, including both cache and call records. |

Pricing in `app/integrations/openai_usage.py` uses `response_model` when
available and falls back to the requested model. Review the standard rates for
[GPT-4o mini](https://developers.openai.com/api/docs/models/gpt-4o-mini) and
[GPT-4o](https://developers.openai.com/api/docs/models/gpt-4o) when prices change.
Report missing estimates separately when summing costs.

## Flux1 usage and generated items

Filter provider submissions by `{kind: "call", provider: "flux1", stage: "image_generation"}`.
Each generation is captured by one request record, with retry count and final status,
provider job ID, prompt length, reference/output image counts, latency, estimated credits,
and provider-reported credits/refunds. Flux1 credits are not USD; the service stores
`estimated_cost_usd: null` unless `FLUX1_CREDIT_USD` is configured. When configured,
the USD field is an estimate and `cost_source` identifies whether it used provider
credits or the model's credit estimate.

Each per-item `{kind: "generated"}` record also carries the final prompt text,
`prompt_characters`, a null `prompt_tokens` value, one output image, provider/model,
dimensions and settings, provider job ID, and available credit metadata. `request_id`, `job_key`, and `item_key`
can join each result to its OpenAI analysis calls and sibling items. Local cutout results
retain their generated record and image count without being mislabeled as Flux jobs.

## Example query in mongosh for one avatar request

```javascript
db.avatar_prompts.find(
  { kind: "call", request_id: ObjectId("507f1f77bcf86cd799439011") },
  { sequence: 1, stage: 1, provider: 1, model: 1, prompt: 1, user_content: 1 }
).sort({ sequence: 1 })
```

The recorder excludes authorization headers, image payloads and reference URLs.
Text may contain user instructions, filenames and appearance descriptions. Treat
it as private. Provider responses and original images are not archived here.
Prompt text alone cannot reproduce a vision result. Local steps and cache hits
that make no provider request produce no call record. Database writes are
best-effort, so an outage can leave gaps without interrupting generation.
