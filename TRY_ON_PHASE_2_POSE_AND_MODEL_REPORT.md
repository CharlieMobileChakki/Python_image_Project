# Try-On Phase 2 — Pose control and model evaluation

## Result

MediaPipe Pose Landmarker Full is installed and running on CPU in this workspace. The active pipeline uses measured source and reference observations, with an explicit distinction between unavailable or invisible landmarks and measured geometry. Phase 2 also adds a 58-study pose library, preserves the entire provider frame for full-length looks, and captures provider-native and processed frames side by side in the Flask dashboard.

The four-model comparison is prepared. **No paid generation has been submitted for Phase 2**, so there are no Phase 2 renderer samples, quality scores, or measured model latency rankings. The before-and-after exhibits below use existing images or local processing only. They do not establish that generation quality improved.

## Diagnosis

| Evidence in the Phase 1 artifacts | Attribution | Phase 2 response |
|---|---|---|
| The first tailored-suit render cuts through the lower legs despite a head-to-toe instruction on the wire. | The final image confirms the crop. Its provider-native file was not recorded, so the historical split between provider cropping and canvas fitting cannot be established. A local replay proves the former center-crop operation can remove visible shoes and hair. | Emit a separate provider-native preview before fitting. Contain full-length imagery and pad to the existing API canvas. Require the camera to leave space beyond the whole subject before generation. |
| The uploaded-reference suit had the expected crossed-leg configuration, but the right elbow opened more and the shoulders tilted more than the reference. Several earlier portraits remained straight-on. | The renderer received prose and person/garment references only, with no explicit joint constraint. A matched right leg or elbow is not implied by a high planner score. The previous six-study shortlist also favored a small set of feasible stances. | Retrieve a varied geometry shortlist from 58 studies. Measure observed pose independently and prepare a paired neutral-diagram experiment with the same portrait, outfit and intended pose. |
| A Phase 1 full-body plan declared footwear out of scope even though shoes were visible, and its holistic review also missed them. The isolated lower-frame recheck caught them. | Both planning and reviewer errors, plus renderer drift from the prompt. The designer must tell deliberate barefoot presentation from clothing that merely covers a cuff or a shoe. | Keep supplied shoes and protect concealing hems. With feet in view, require a compatible footwear decision or explained barefoot evidence. The review retains an independent lower-frame footwear check where needed. |
| Face likeness passed the four earlier samples; only one survived the complete review. In the crossed-leg suit the reference and render had different eye-line and shoulder tilts. | Likeness and physical integration are different. Those angle differences are measured, but do not by themselves establish a disconnected face or abnormal anatomy. | The outfit/integration review now sees measured head and body cues and still judges the visible neck transition, anatomy, light, skin, and texture. It is instructed not to treat missing landmarks as proof of cropping. No face pasting or sample-specific angle is used. |

## Working local measurements

Runtime **MediaPipe 0.10.32**, Pose Landmarker **Full float16 revision 1**, CPU XNNPACK. The isolated import directory is `.cache/tryon-pose/runtime`, and the model file is `models/tryon-pose/pose_landmarker_full.task`. The model SHA-256 is `5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1`. Run [the provisioning script](scripts/setup_tryon_pose.ps1) to recreate those local files. `TRYON_POSE_LANDMARKER_MODEL` remains configurable. Model assets and the isolated dependency cache stay outside tracked source. [Google MediaPipe Pose Landmarker documentation](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker)

| Existing image | Retained landmarks | YuNet eye-line roll | Shoulder slope | Right elbow angle | Left knee angle |
|---|---:|---:|---:|---:|---:|
| Original portrait `samples/face sample.jpeg` | 3 | +0.5° | −1.1° | Unobserved | Unobserved |
| Uploaded crossed-leg pose reference | 17 | +2.0° | +0.2° | 96.4° | 139.8° |
| Prior guided suit output | 17 | −2.2° | +7.5° | 116.8° | 144.5° |
| Prior cropped suit output | 11 | −4.6° | −0.4° | 170.0° | Unobserved |
| Prior accepted saree output | 9 | −3.3° | −6.4° | 176.1° | Unobserved |

The prior guided suit differs from its uploaded reference by **0.075 torso lengths** averaged over common visible landmarks after aspect, scale and translation normalization. The right elbow differs by **20.4°**, and shoulder slope differs by **7.3°**. Both images have measurable hip, knee and ankle geometry. Neither the portrait-only input nor the draped saree supports a claim about invisible legs or shoes. Shoulder depth is an estimator proxy for torso rotation. The projected pelvis position relative to the ankle span describes support geometry, not measured weight distribution or calibrated head yaw. This local run took about **879 ms** for the first pose measurement including initialization, and **54–82 ms** for the next four, excluding YuNet and provider calls. [Measurement JSON](.cache/tryon-phase2-evidence/measurements.json)

![Measured landmarks on original portrait, reference, and archived results](.cache/tryon-phase2-evidence/measured-poses.png)

The same existing 1,024×1,536 sample was fitted to a 768×1,024 canvas twice. The old center crop removed about **85⅓ source rows** from each vertical edge. The new fit retains the entire frame and pads its sides. This verifies the application can preserve an intact provider image. It cannot recover content already missing from the native image.

![Existing 2:3 frame, previous center crop, and new preserve-frame fit](.cache/tryon-phase2-evidence/canvas-comparison.png)

## Library and facial/body review

The library comprises the previous six studies plus 13 original pose families with four directional or eased variants each. It includes stationary, relaxed, walking, editorial, executive, traditional presentation, graceful, asymmetric and three-quarter studies. These are project-authored joint coordinates and prose. The library embeds no stock images, generated faces, identities or garment photos. Retrieval shortlists distinct families from shot coverage, user intent, observable source geometry and prior pose history. The visual director then checks those candidates against the actual garment photos, layer order, coverage, footwear and head/neck orientation. The existing reconstruction and identity gates still apply.

The stored output remains the ordinary Try-On image. Provider-native diagnostics and landmark details are available in the local dashboard with its existing access controls. Normal production still uses its configured model and at most one generation on a successful first attempt.

**Local verification:** 74 focused tests passed. They include a Flask round trip returning distinct provider-native and processed PNGs, a mocked paired benchmark confirming the same photo references plus only the neutral diagram in the visual trial, and a canvas regression that preserves a marker at the bottom of a tall native frame. Dashboard JavaScript syntax passed. These checks validate behavior and instrumentation, not the photographic quality or instruction following of any hosted renderer.

## Verified provider capabilities and proposed comparison

| Model | Ordinary reference images | Baseline price |
|---|---:|---:|
| Seedream 5.0 Flash | Up to 10 | 3 credits |
| Nano Banana 2 Lite | Up to 14 | 6 credits |
| Nano Banana 2 | Up to 14 | 10 credits at the 1K comparison tier |
| GPT Image 2.6 | Up to 16 | 12 credits |

The documented image API accepts generic reference images. It provides no documented dedicated skeletal/control-map field for these four models. An identity-neutral black-and-white map can therefore be tested only as ordinary image conditioning, with an instruction to transfer limb arrangement and ignore diagram appearance. The raw pose photo is used for analysis and is **never** appended to the render request. This removes the extra person's face, clothing, and scene from the render input. It does not guarantee the model will ignore the diagram style or keep the original subject and garments. The paid experiment scores those outcomes with identity, integration, garment fidelity, pose adherence, professional appearance and diagram-artifact checks. [Flux1 model catalog](https://flux1.ai/api/docs/models) · [Flux1 generation request contract](https://flux1.ai/api/docs/generations)

| Matrix | Conditions | Jobs | Estimated Flux1 cap |
|---|---|---:|---:|
| Full | Tailored suit and floor-length saree, each with text-only and text plus a neutral diagram, each run on all four models | 16 | 124 |
| Screening | The paired suit experiment plus the text-only saree across all four models | 12 | 93 |

Each case freezes the portrait, selected products, director plan, intended pose and 3:4 framing across models and variants. Tested tiers are 1K where selectable. The only intervention is the diagram and its role instruction. Every case records native and fitted PNGs, submitted prompt, geometry, independent reviews, latency and actual billed/refunded credits. Vision calls are billed separately. No quality-generation retries are used in benchmark mode. The CLI defaults to a dry run. [Benchmark runner](scripts/benchmark_tryon_phase2.py)

## Recommendation and approval status

Retain Seedream 5.0 Flash as the production default pending an approved comparison. Its historical likeness results, and the local verification of pose measurement and safe canvas fitting, are insufficient to rank it against the other renderers. The paid matrix remains pending approval. Earlier Phase 1 images are evidence for specific failure modes, not new model comparison results. Actual Phase 2 renderer spend is **0 Flux1 credits**.
