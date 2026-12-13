# Dynamic AI fashion direction for Virtual Try-On

## What changed

The active Try-On path now asks a visual fashion director to inspect the original portrait and the selected product photos alongside the existing wardrobe analysis. One direction request per look produces three candidates, each with a pose, reference study, photography, footwear, rationale and compatibility scores. Uploaded pose-reference photos retain their separate observation step. Seedream 5.0 Flash remains the default.

| Area | Previous active behavior | Current behavior |
|---|---|---|
| Visual planning | Pose reasoning primarily used text from earlier analysis. | The director sees the portrait and selected garment/accessory pixels. It uses visible proportions, facial structure, eye-line, product construction, styling preferences and occasion. |
| Pose selection | Shortlist with a random production starting index and one generic recovery direction. | The director searches six original pose studies and adapts eligible candidates to the available evidence. Production selects from the best candidates without randomness. Same-input Flask reruns can favor a new, comparably scored study. |
| Identity | The prompt repeated original head orientation alongside a changed stance. | Facial structure, apparent age, hair, facial hair, color and recognizability are primary. Natural changes in gaze, chin and head angle are permitted within a coherent head, neck, shoulder and camera relationship. Unseen measurements remain unknown. |
| Footwear | Keyword, palette and gender rules selected categories and colors. | A visual proposal selects upload, preserved source, one coordinating pair, or omission. Supplied shoes take priority. A long hem may conceal footwear and cannot be shortened to expose it. |
| Photography | Fixed preset prose was appended to the pose plan. | A structured plan sets camera perspective and distance, framing, lighting and setting, within visibility requirements. Explicit photography preferences remain in the render prompt. |
| Prompt and acceptance | The adapter could discard the middle of a long prompt. Natural variation and some missing checks could pass. | The builder budgets identity, references, coverage, selected pose and photography before flavor detail. Strict Try-On transport prevents silent clipping. The reviewer independently assesses actual pose adherence, integration, layering, applicable footwear and garment fidelity, and incomplete required evidence triggers rejection. |

### Architecture and safeguards

Existing API or Flask → upload and wardrobe analysis → per-look visual director → verify pose, footwear and coverage → budgeted provider prompt → existing Seedream edit → independent identity and outfit/pose reviews → accepted PNG or existing error path.

The compatibility gates, source identity reference, garment inventory, original coverage, hem protection, footwear priority, provider routing, and configured retry ceiling remain in the active path. An explicitly uploaded pose photo requires a valid scored plan before generation. A normal request can use a conservative source-compatible recovery when planning is unavailable, without inventing a footwear palette. Production response fields, accepted request fields, combination defaults, frontend integration and credit accounting use their existing contracts.

The reviewer uses a required Structured Outputs schema with documented compatible OpenAI models on the official API. Other compatible backends are given the required field list and are validated locally. Refusal, incomplete output, or uncertain evidence cannot substitute for required checks. Presence of actual footwear is evaluated independently of whether it was planned, including a lower-frame crop for full-length renders. [OpenAI Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs)

### Pose library and provider conditioning

The internal library contains six project-authored geometric studies and descriptions, with no imported stock photos or identities. It describes head and torso relationships, shoulder and hand placement, load distribution, feet, framing and garment/drape visibility. Studies are reusable cues rather than garment-to-pose assignments. An uploaded photo contributes transferable visual observations, and its pose is ranked against the wearer and outfit constraints.

YuNet estimates image-plane eye-line roll. Vision supplies head orientation, expression and perspective descriptions. The optional local MediaPipe path uses a provisioned Pose Landmarker task via `TRYON_POSE_LANDMARKER_MODEL` to compare visible joints with a reference and, in Flask, with the previous same-input render. Differences are reported in torso-length units and are exploratory. The runtime package and task asset were unavailable during the live runs. Actual body geometry and diversity metrics therefore remain unmeasured on those renders. DWPose was considered as a future estimator rather than added as a runtime dependency. [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/python)

Flux1 documents up to ten ordinary reference images for Flash, three credits per image, and a 5,000-character prompt limit. The inspected endpoint does not document dedicated pose roles, masks, skeletons, keypoints, biometric embeddings or regional conditioning for Flash. A reference photo in the generic image array could bleed its identity, clothing or background into the result. This version therefore sends the subject and product references to the renderer and uses the uploaded pose image in planning only. Direct visual pose-image conditioning was not benchmarked. [Seedream Flash model endpoint](https://flux1.ai/api/docs/image-models/seedream-5-0-flash) · [Flux1 generations contract](https://flux1.ai/api/docs/generations)

### Changed paths

| Path | Responsibility |
|---|---|
| `app/core/ai_generation/tryon_stylist.py` | Visual plan, candidate schemas, reference ranking, and face-review guidance. |
| `app/core/ai_generation/tryon_pose_references.py` | Original study library, YuNet roll, optional pose landmarks and normalized distance. |
| `app/core/pipeline/tryon_quality.py` | Outfit safeguards, footwear application, budgeted prompt and independent review. |
| `app/core/pipeline/virtual_tryon.py` | Visual inputs, director decisions, stage diagnostics, render and validation orchestration. |
| `app/core/ai_generation/flux1_client.py` | Shared wire-prompt formatting, strict Try-On limit and development-only prompt callback. |
| `scripts/tryon_dashboard.py`, `scripts/tryon_dashboard.html` | Per-session pose history, expected/observed visualization, actual transmitted prompt, photography, quality, credits and timings. The default uses production synthesis; explicit benchmark mode retains native model comparison. |

## Verification and before/after evidence

Four paid Seedream Flash cases used the required sample plus another male portrait and two female portraits. They covered a suit, saree and long dress. Each case submitted one render. A preflight failure on the tilted portrait submitted zero renders; it was subsequently planned successfully and included in the four. The test processes disabled quality retries. Subsequent checks reused saved PNGs and submitted no new Flux1 jobs.

| Case | Source eye-line roll | End-to-end render trial | Render-time Vision calls | Flux1 credits | Result after review |
|---|---:|---:|---:|---:|---|
| `samples/face sample.jpeg`, beige suit | 0.5° | 46.42 s | 7 | 3 | Likeness passed. The first review omitted pose evidence; structured re-review rejected cropped cuffs and reported pose differences. |
| Second male portrait, same suit and uploaded crossed-leg pose reference | 11.5° | 50.83 s | 8 | 3 | Likeness, geometry as judged visually, and pose adherence passed. The first review missed visible unplanned shoes. A focused lower-frame check detected them and changed the verdict to rejected. |
| First female portrait, blue saree | −1.6° | 47.22 s | 5 | 3 | Likeness and structured re-review passed. The drape and long hem remained visible and concealed the feet. |
| Second female portrait, long black dress | −0.3° | 41.14 s | 5 | 3 | Likeness passed. Structured re-review rejected coverage and pose adherence. |

Average elapsed time across the four one-render trials was **46.40 seconds**, excluding the separate re-reviews and preflight. The earlier saved four-look Flash matrix averaged 47.53 seconds under a different review policy. This is descriptive and does not establish a latency improvement. Standard successful requests still submit a single render per look. Visual planning replaces the previous pose-planning call; an uploaded pose photo still adds an observation call. The focused footwear review conditionally adds one Vision call when a full-length render is expected to have no visible shoes and the holistic reviewer reports none. Separate OpenAI billing was not measured.

The earlier comparable beige suit using the required portrait was accepted at 47.14 seconds and three credits. It shows the trousers and shoes in frame. The new trial cropped the legs despite receiving a head-to-toe instruction. The uploaded-reference trial visibly followed the crossed-leg and asymmetric-arm direction, but its styling verdict changed after independent footwear review. These are concrete renderer and reviewer limitations, not evidence of an overall visual improvement. The final review accepted **one of four** saved candidates, with **four of four** passing the likeness check. Human visual comparison was qualitative. The focused test suite passed **71 tests**. A repository-wide run reported **323 passed and three missing-fixture failures** in Jewelry and Test Lab. The production multipart OpenAPI schema matched the audit snapshot.

Local evidence is available in [the comparison contact sheet](.cache/dynamic-tryon-live/comparison.png), [initial run traces](.cache/dynamic-tryon-live/results.json), [structured re-review](.cache/dynamic-tryon-live/recheck.json), [uploaded-pose trial](.cache/dynamic-tryon-live-final/results.json) and [its shoe-presence recheck](.cache/dynamic-tryon-live-final/recheck.json). The [final planning-only check](.cache/dynamic-tryon-preflight-final/recheck.json) returned a valid uploaded-reference plan with full foot visibility and a decision to omit footwear. It stopped before generation, so the behavior of that exact plan on Flash remains unverified. Total Flux1 spend for the implementation trial was **12 credits**.

## Limitations and model decision

The current provider is sufficient to test the director and produced usable reference-guided samples. It remains a generic multi-image editor, and the small test matrix cannot establish a higher visual pass rate or exact pose reproduction. Structured review reduces missing statuses and is still a fallible visual judgment. A change of renderer is not justified by these results alone. A separately approved paired comparison would need the same consented fixtures, garment coverage, pose targets, and independent review, including a test of dedicated conditioning on any candidate endpoint.
