# Virtual Try-On model testing

Run the development dashboard from the project root.

```powershell
.\.venv\Scripts\python.exe -m pip install -r scripts/requirements-tryon-dashboard.txt
.\.venv\Scripts\python.exe -m scripts.tryon_dashboard
```

Open the loopback URL printed by Flask. Upload the original portrait and individual garment references. Add shoes if you want the generated outfit to use a particular pair. The expected result is an optional browser-only visual reference. Choose a model, or enable **Compare models** and select the models to run. Use **Try another pose** to rerun the chosen models with a new pose direction.

The comparison analyzes the wardrobe once and freezes the outfit, footwear decisions, pose direction, prompt and ordered references for the run. Each model receives one generation request. Candidate images are shown at their native size and saved by the dashboard only when downloaded. Face and outfit reviews run against each raw render independently. Production can apply a landmark-aligned face repair and review the repaired output again. Comparison leaves the raw render intact so the repair cannot mask a difference between models.

The baseline targets a 3:4 portrait at each selected model’s available 1K tier. Seedream 4.5 starts at 2K. Recorded dimensions are the provider’s actual output. GPT Image uses the documented default Flare version. Comparison uses a common prompt budget of 3,000 characters. Session rates distinguish completed renders from candidates that pass validation. Cost per passing result uses the reported net Flux1 debit when billing is known for every attempt and excludes separate OpenAI analysis usage.

## Flux1 contracts

| Model ID | References | Output tiers | Flux1 credits per image |
|---|---:|---|---|
| [gpt-image-2-6](https://flux1.ai/api/docs/image-models/gpt-image-2-6) | 16 | Fixed 1K PNG for edits | 12 |
| [gpt-image-2-5](https://flux1.ai/api/docs/image-models/gpt-image-2-5) | 16 | 1K, 2K, 4K | 12, 16, 24 |
| [nano-banana-3](https://flux1.ai/api/docs/image-models/nano-banana-3) | 14 | 1K, 2K, 4K, 8K | 12, 16, 21, 24 |
| [nano-banana-2](https://flux1.ai/api/docs/image-models/nano-banana-2) | 14 | 1K, 2K, 4K | 10, 14, 21 |
| [nano-banana-2-lite](https://flux1.ai/api/docs/image-models/nano-banana-2-lite) | 14 | Fixed 1K | 6 |
| [seedream-5-0-pro](https://flux1.ai/api/docs/image-models/seedream-5-0-pro) | 10 | 1K, 1.5K, 2K | 6, 6, 10, plus 1 per reference after the first |
| [seedream-4-5](https://flux1.ai/api/docs/image-models/seedream-4-5) | 14 | 2K, 4K | 6 |
| [seedream-5-0-flash](https://flux1.ai/api/docs/image-models/seedream-5-0-flash) | 10 | 1K, 1.5K, 2K | 3 |

These prices describe the public API. The dashboard uses the generation record’s debit and refund fields for actual cost. A timeout can leave a charge unsettled. [Flux1 generation and billing reference](https://flux1.ai/api/docs/generations)

Seedream 4.5 requires separate HTTPS reference URLs. To enable it, install `boto3`, configure `TRYON_REFERENCE_S3_BUCKET` with a private S3 bucket and provide AWS credentials through the standard SDK configuration. For an S3-compatible service, set `TRYON_REFERENCE_S3_ENDPOINT` to its public HTTPS endpoint. The adapter uses ten-minute signed URLs and deletes staged objects after polling. A bucket lifecycle policy can clean up the temporary prefix after an interrupted process.

## Production and limits

Set `TRYON_FLUX1_MODEL` internally to select one model for production. The production request and response schemas, output dimensions, and retry setting continue to apply. Jewelry, Cloth, and Avatar keep their existing generation routes.

The outfit plan prioritizes supplied shoes, then suitable footwear visible in the source, then a low-profile default when the outfit and framing call for it. A floor-length garment keeps its hem. Face preservation uses the original portrait plus a face detail when there is reference capacity. Landmark repair is conditional on compatible source and generated face geometry. Visual reviews can miss differences in facial structure, precise textile details, fit, or styling. Treat the output as a rendered interpretation of visible fit and body proportions.

## Live benchmark on December 13, 2026

The beige formal case used one portrait, a blazer, white shirt, and trousers. The navy reference case used the example portrait, paisley blazer, white shirt, and black trousers from `samples`. Each comparison used one model-independent pose and prompt per outfit. Time includes generation and output review per model and excludes shared outfit planning. The column shows actual Flux1 debits.

| Model | Beige formal | Navy reference |
|---|---|---|
| GPT Image 2.6 | Passed · 46.63 s · 12 credits | Passed · 46.01 s · 12 credits |
| GPT Image 2.5 | Passed · 57.76 s · 12 credits | |
| Nano Banana 3 | Passed · 75.35 s · 12 credits | |
| Nano Banana 2 | Passed · 26.70 s · 10 credits | Failed coverage and footwear · 27.97 s · 10 credits |
| Nano Banana 2 Lite | Passed · 44.99 s · 6 credits | |
| Seedream 5.0 Pro | Failed coverage and footwear · 73.56 s · 10 credits | |
| Seedream 4.5 | Awaited private HTTPS reference storage | |
| Seedream 5.0 Flash | Passed · 25.70 s · 3 credits | Passed · 31.18 s · 3 credits |

**Production default for this sample is Seedream 5.0 Flash.** It passed both shared formal comparisons at three credits per passing render, and the full-resolution navy look passed at 1536×2048 in 40.97 seconds end to end for three credits. The earlier image in the brief was barefoot. The upgraded render shows black dress shoes, the complete trouser hems, and the three uploaded garments. GPT Image 2.6 showed a stronger three-quarter turn on the navy case. The wearer’s pose and exact blazer closure still differ from the supplied styling target.

Flash also returned a passing alternate formal pose and a passing blazer-and-trousers result that retained the original shirt. The traditional case exposed a styling classification problem and a footwear-review error. After correcting the footwear plan and adding a lower-frame detail, the revised review accepted the saved Flash candidate and correctly reported the GPT Image 2.6 candidate’s footwear mismatch. Re-review used the saved images and incurred no additional Flux1 charge. A fresh production run with the revised styling and review passed at 1536×2048 in 40.46 seconds for three credits.

Local images and raw review logs are under `test_output/tryon-model-benchmark`, `test_output/tryon-reference-benchmark`, `test_output/tryon-production-reference`, `test_output/tryon-extra-cases`, `test_output/tryon-traditional-retest`, and `test_output/tryon-traditional-production`. The live runs used 120 Flux1 credits in total. The original barefoot image had no recorded timings or credit data in the brief.

The two formal cases are too small to rank models across all wardrobe categories. Genuine supplied-shoe, women’s fashion, floor-length, sportswear, and other inputs from the full requested live matrix still need representative photos. Local checks verified the dashboard model picker in Chrome and the entire production FastAPI OpenAPI schema against the pre-change commit.
