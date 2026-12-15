# Arangtik Garment AI — OpenAI API cost report

**14 December 2026 (IST)**

## Sabse pehle kya karna hai

1. **Agar sirf Try-On chahiye, original photo seedha Try-On mein upload karo.** Yeh aaj bhi supported hai. Agar pehle Avatar Studio chalate the, isse har skipped Avatar run par aam taur par **3 OpenAI calls aur 1 Flux1.ai render** bachega. Standalone profile picture ke liye Avatar Studio use karo. [Try-On photo upload](../app/static/index.html#L354) · [Avatar Studio pipeline](../app/core/avatar/avatar_pipeline.py#L54)
2. OpenAI **Analytics → Spend** se $10 top-up ke baad ka billed usage verify karo. Feature-wise tokens log karo, phir duplicate retries aur repeat uploads par kaam karo. [Neeche point-wise solutions dekho](#point-wise-solutions)

## $10 kaise kharch ho sakte hain

Screenshot mein **117,980,209 total tokens** selected key aur Default project ke liye **8–14 December 2026 UTC** ke hain. 13 aur 14 December ke bars lagbhag **37–38M tokens per UTC day** hain aur zyada hissa uncached input ka dikhta hai. Visible Agents API rows zero hain. Isi app ki requests dekhne ke liye **Direct API → Responses and chat completions** breakdown kholo. Screenshot se actual USD charge, model mix, call count aur app ka kaunsa feature spend kar raha tha, confirm nahi hota. [OpenAI usage and spend guide](https://help.openai.com/en/articles/10478918-reviewing-api-usage-and-costs)

`gpt-4o-mini` ke published standard rates per million tokens **$0.15 uncached input**, **$0.075 cached input** aur **$0.60 output** hain. Example ke liye, agar dono din mila kar 62M uncached input aur 12M cached input isi model par bill hue, to input ka cost **$10.20** hoga. Output cost alag add hoga. Yeh chart ke scale se ek illustrative calculation hai. Exact debit top-up timestamp, billed model, token mix aur actual Spend export se niklega. Repo ka default `gpt-4o-mini` hai. Deployment mein configured model aur actual response model verify karo. [GPT-4o mini pricing](https://developers.openai.com/api/docs/models/gpt-4o-mini) · [Repository example configuration](../.env.example)

### Billing reconciliation

1. **Organization Billing** mein $10 payment ka timestamp, applied credits aur remaining balance dekho. Dashboard UTC use karta hai. IST se UTC ke liye **5 ghante 30 minute** ghatao. Dec 13–14 UTC ka export lo aur top-up se pehle aur baad ke buckets ko app logs mein alag dekho.
2. **Analytics → Spend** mein same org/project aur date range select karo. Jahan available ho, wahi key, **Direct API**, aur model breakdown select karo. **Cost data** export USD reconciliation ke liye aur **Activity data** export model, key, requests aur tokens ke liye rakho. Key-filtered spend ko organization balance se reconcile karte waqt baaki keys aur projects bhi check karo.
3. Spike ke time production API, Studio UI, local Try-On dashboard, Test Lab, benchmark scripts aur Playground ki activity dekho. Shared key par in sab ka activity ek hi key ke neeche aa sakta hai. Agar koi activity match na ho, aur key misuse ka doubt ho, affected key rotate karo aur unknown activity ko support mein report karo. [Billing and usage reconciliation](https://help.openai.com/en/articles/10478918-reviewing-api-usage-and-costs) · [CSV export guide](https://help.openai.com/en/articles/20001072-exporting-monthly-usage-details-from-the-api-usage-dashboard)

## Project mein cost kahan lag rahi hai

OpenAI image **analysis, planning aur verification** karta hai. Hosted image rendering Seedream/Flux1.ai karta hai, jiska provider spend alag hai. Ek image render ke saath kai Vision requests ho sakti hain.

| Flow | OpenAI calls aur cost drivers | Code |
| --- | --- | --- |
| Virtual Try-On uploads | Avatar, har garment, har accessory aur optional pose ke liye eligibility check. Garment groups pehle individually validate hote hain aur uske baad combined list 12 tak slice hoti hai. Bahut saare upload groups dene par kuch photos validate ho sakti hain jo final catalog mein nahi aati. | [Try-On route](../app/api/virtual_tryon.py#L23), [Eligibility request](../app/core/image_processing/content_validation.py#L19) |
| Virtual Try-On planning | Avatar aur har uncached garment/accessory ki individual analysis, pose direction, uploaded pose ki observation, aur zarurat par garment length recheck. Multiple compatible combinations par ek text-only curation call lag sakti hai. Existing garment cache worker memory mein **128 entries, 15-minute TTL** rakhta hai. | [Wardrobe analysis and cache](../app/core/ai_generation/tryon_stylist.py#L1013), [Pose planning](../app/core/ai_generation/tryon_stylist.py#L1196) |
| Virtual Try-On review | Face likeness request mein 2–3 images ho sakti hain. Face pass hone par outfit review candidate, source aur selected references compare karta hai. Pose, framing, footwear aur bangles ke targeted rechecks conditionally extra calls add karte hain. | [Face review](../app/core/ai_generation/tryon_stylist.py#L591), [Outfit review](../app/core/pipeline/tryon_quality.py#L540), [Production review sequence](../app/core/pipeline/virtual_tryon.py#L720) |
| Cloth Studio and `/api/qwen-image` | Upload eligibility. Extraction route mein detailed inventory, complex image par conditional inventory audit, aur applicable generated garment fidelity comparison. Already isolated catalog photo ka direct path local processing use karta hai. | [Cloth endpoint](../app/api/studio_routes.py#L212), [Direct Cloth endpoint](../app/api/direct_cloth.py#L50), [Inventory audit](../app/core/ai_generation/prompt_generator.py#L2493), [Catalog routing](../app/core/pipeline/studio_pipeline.py#L1384) |
| Jewelry Studio | Standard upload flow already eligibility aur inventory ek request mein kar sakta hai. Ambiguous inventory ya matching earrings par separation review add hota hai. Multi-angle inputs aur local cutout/recovery review bhi OpenAI use kar sakte hain. `generation_mode=cutout` choose karne se rendering mode change hota hai. | [Jewelry endpoint](../app/api/studio_routes.py#L331), [Jewelry inventory](../app/core/ai_generation/prompt_generator.py#L3484), [Cutout fidelity](../app/core/ai_generation/prompt_generator.py#L3328) |
| Avatar Studio | Photographic portrait validation, identity analysis aur generated avatar review alag stages hain. | [Avatar route](../app/api/avatar.py#L44), [Avatar pipeline](../app/core/avatar/avatar_pipeline.py#L28) |
| Test Lab and Try-On benchmarks | Test Lab cache miss par garment pipeline chalata hai. Dashboard benchmark shared planning kar sakta hai, phir har selected model aur pose mode ke candidate par review hota hai. In runs ko production key ke saath chalane par billing spike ka source identify karna mushkil hota hai. | [Test Lab execution](../app/core/test_lab/lab_manager.py#L515), [Benchmark loop](../app/core/pipeline/virtual_tryon.py#L657) |

**Try-On example.** One portrait + one garment, cold cache, no accessories or pose reference, successful render, no rechecks: **7 OpenAI calls** ka baseline hai. Ismein 2 upload validations, 2 analyses, 1 pose plan, 1 face review aur 1 outfit review hain. Ek accessory 2 calls add kar sakti hai, aur uploaded pose bhi validation aur observation ke liye 2 add kar sakta hai. Ek call ki cost images aur detail par depend karti hai. [Try-On request pipeline](../app/api/virtual_tryon.py#L81) · [Wardrobe planning](../app/core/ai_generation/tryon_stylist.py#L1034)

## `detail: high` ka cost impact

Default `gpt-4o-mini` par `detail: high` ka documented formula **2,833 base tokens + 5,667 per 512 px tile** hai. `detail: low` mein base tokens lagte hain. Provider ke resize rules apply hone ke baad tile count decide hota hai. Repo mein validation, garment/jewelry analysis, planning images aur most reviews high-detail inputs bhejte hain. JPEG quality kam karne se upload bytes kam ho sakte hain. Agar dimensions aur tile count same hain, to image-token cost same reh sakta hai. [OpenAI image token rules](https://developers.openai.com/api/docs/guides/images-vision?api-mode=chat) · [Try-On image payload](../app/core/ai_generation/tryon_stylist.py#L546)

| `gpt-4o-mini` example | Image input tokens | Uncached image input cost |
| --- | ---: | ---: |
| `low`, one image | 2,833 | $0.000425 |
| `high`, 512×512, 1 tile | 8,500 | $0.001275 |
| `high`, 768×1024, 4 tiles | 25,501 | $0.003825 |
| `high`, three 768×1024 images | 76,503 | $0.011475 |

Table mein sirf image input hai. Text, output aur cached-token discounts apply hone ke baad actual request cost alag hogi. Rough example mein 1,000 identical 768×1024 recognition calls avoid karne se **$3.83 tak uncached image input spend** bach sakta hai, plus applicable text/output savings. Actual numbers cache hit rate aur model usage se nikalenge. [Model pricing](https://developers.openai.com/api/docs/models/gpt-4o-mini) · [Vision cost rules](https://developers.openai.com/api/docs/guides/images-vision?api-mode=chat)

## Point-wise solutions

### 1. **\*** Separate Avatar render skip karo jab final output sirf Try-On hai

**Abhi kya ho raha hai**

- Avatar Studio pehle original photo validate karta hai, identity analyze karta hai, phir Seedream portrait render karke uska likeness review karta hai. Agar user woh avatar Try-On mein upload karta hai, Try-On phir us input ka face analyze karta hai aur poora outfit output face ke saath render aur review karta hai. Is workflow mein do rendered images banti hain. [Avatar API validation](../app/api/avatar.py#L44) · [Avatar pipeline](../app/core/avatar/avatar_pipeline.py#L54) · [Try-On render and review](../app/core/pipeline/virtual_tryon.py#L709)

**Uski jagah kya kar sakte hain**

- **Original clear photo → existing `avatar` upload field → one Try-On render.** UI mein original photo direct upload ka option already hai. Kisi UI ya integration mein pehle Avatar banana mandatory ho, to sirf Try-On ke liye us workflow ko direct photo par route karo. Standalone avatar, uski styling aur existing endpoints users ke liye available rakho. [Try-On UI](../app/static/index.html#L354) · [Try-On API](../app/api/virtual_tryon.py#L55)
- **Original photo identity reference rahe.** Try-On already full photo ko first reference banata hai aur useful ho to usi photo se head/neck context crop add karta hai. Base workflow mein isi ko use karo. Cleaner output ke liye pehle existing Try-On prompt mein subtle clarity, natural skin texture aur balanced face lighting test karo. Zarurat ho to local preview/auxiliary crop par gentle exposure, denoise ya sharpening test karo. Raw source ko identity review ke liye rakho aur reference slot ho tabhi extra crop bhejo. Face shape, apparent age, skin tone, expression aur distinguishing marks preserve karo. [Reference preparation](../app/core/pipeline/virtual_tryon.py#L399) · [Render reference order](../app/core/pipeline/virtual_tryon.py#L518) · [Face review](../app/core/ai_generation/tryon_stylist.py#L591)
- **Ek render, existing face aur outfit checks.** Final candidate ko original photo se compare karo. Clear reference ke saath bhi generative model face details change kar sakta hai. Blurry ya obscured input par current rejection/review behavior maintain karo. Compare karo ki direct original input aur proposed cleanup path mein likeness, skin texture, face-to-neck lighting aur outfit/pose fidelity same level par hain. [Production quality checks](../app/core/pipeline/virtual_tryon.py#L720) · [Outfit and continuity review](../app/core/pipeline/tryon_quality.py#L540)

**Kitni saving hogi**

- Har skipped successful standalone Avatar run par aam taur par **3 OpenAI requests** bachengi — portrait validation, identity analysis aur avatar likeness review — aur **1 Seedream render** bachega. Try-On ke apne checks aur render ab bhi chalenge. Exact USD saved Avatar ke actual token counts se niklega. Agar original photo already seedha Try-On mein ja rahi hai, ya saved avatar pehle se bana hua hai, to is change se us Try-On run par additional Avatar saving zero hai. Agar ek avatar kai looks ke liye use hota tha, saving **per avoided Avatar creation** count karo. [Avatar API](../app/api/avatar.py#L58) · [Avatar generation and review](../app/core/avatar/avatar_pipeline.py#L54)

### 2. **\*** Har feature ka actual OpenAI spend dikhao

**Abhi kya ho raha hai.** Try-On `vision_calls` count karta hai. App mein model response se per-stage token split ka shared record missing hai. Dashboard par key-level spike se Avatar, Try-On, Cloth, Jewelry ya testing ka individual share identify karna mushkil hai.

**Uski jagah kya kar sakte hain.** Upload validator, `_call_openai_json`, Cloth inventory/audit aur `_compare_product_images` mein response `usage` record karo. Feature/stage, app job ID, provider request ID, response model, image count/detail, input/cached/output tokens, duration, status aur cache hit log karo. Failures aur rechecks include karo. Usage missing ho to `unknown` mark karo. Images, base64, raw prompts aur secrets logs se bahar rakho. `uncached = prompt_tokens - cached_tokens` se model/tier ke basis par cost nikalo aur same UTC window mein Spend se reconcile karo. Yeh measurement step hai. [Try-On helper](../app/core/ai_generation/tryon_stylist.py#L498) · [Cloth inventory](../app/core/ai_generation/prompt_generator.py#L2481) · [Product review](../app/core/ai_generation/prompt_generator.py#L3225) · [OpenAI usage guide](https://help.openai.com/en/articles/10478918-reviewing-api-usage-and-costs)

### 3. **\*** Same Try-On retry par upload validation reuse karo

**Abhi kya ho raha hai.** Vision validation existing render job lookup se pehle chalti hai. Same `Idempotency-Key` aur same input ka network retry render reuse karte hue recognition calls repeat kar sakta hai.

**Uski jagah kya kar sakte hain.** Local file reads, size checks aur fingerprint ke baad existing validated job reuse karo. First attempt validation ka order, error messages aur upload limits preserve karo. Changed input par key conflict aur invalid-input error precedence test karo. Temporary failures ko successful result ki tarah cache karne se bacho. Multi-worker deployment mein duplicate requests bhi test karo. Naye intentional render ke liye current job behavior rakho. [Try-On route](../app/api/virtual_tryon.py#L81) · [UI retry](../app/static/index.html#L1646)

### 4. **\*** Same photo ki repeat analysis reuse karo

**Abhi kya ho raha hai.** Garment analysis ka existing 15-minute in-memory cache hai. Repeat validation, portrait/accessory analysis aur reusable pose observation phir bill ho sakti hain.

**Uski jagah kya kar sakte hain.** Exact-input successful results ke liye bounded TTL cache trial karo. Tenant/session scope, content hash, stage, expected subject, model/provider, prompt/schema version aur result-affecting settings cache key mein rakho. Concurrent identical checks ek in-flight call share kar sakte hain. Ambiguous decisions, provider outages aur parse failures expire ya retry hone do. Fresh candidate ka face/outfit review har baar chale. OpenAI ke matching-prefix discount ko `cached_tokens` se separately measure karo. [Existing garment cache](../app/core/ai_generation/tryon_stylist.py#L1013) · [OpenAI prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching)

### 5. **\*** Test Lab aur production spend alag track karo

**Abhi kya ho raha hai.** Test Lab cache miss aur live benchmarks paid calls chala sakte hain. Same key share karne par billing history mein unka contribution identify karna mushkil hota hai.

**Uski jagah kya kar sakte hain.** Dev/Test Lab ke liye alag key rakho, verified cached results reuse karo, aur live runs small targeted subsets par chalao. Deployed Test Lab run access trusted operators tak verify karo. Dev key par spend alerts aur available monthly hard cap use karo. Hard cap hit hone par affected requests fail hoti hain, isliye production cap ka impact pehle assess karo. [Test Lab route](../app/api/test_lab.py#L91) · [OpenAI spend controls](https://help.openai.com/en/articles/6614457-troubleshooting-api-usage-and-spend-limits)

### 6. **\*** High-detail image tokens selectively kam karo

**Abhi kya ho raha hai.** Simple eligibility aur broad framing checks bhi aksar `detail: high` inputs use karte hain. Fine-detail reviews mein multiple images saath jaati hain.

**Uski jagah kya kar sakte hain.** Simple eligibility aur context-only framing images par smaller tile footprint ya `detail: low` fixture tests mein try karo. Face, logo, embroidery aur jewelry crops ke liye high-detail baseline rakho. Confident wrong accepts aur rejects bhi check karo, aur low-detail attempt plus any high-detail fallback dono ka cost count karo. Final Seedream references aur output presets preserve karo. [OpenAI image-token rules](https://developers.openai.com/api/docs/guides/images-vision?api-mode=chat)

### 7. **\*** Jahan possible ho, ek image scan mein do checks karo

**Abhi kya ho raha hai.** Cloth aur Try-On mein upload eligibility aur detailed image analysis alag calls ho sakti hain. Jewelry Studio ke standard upload flow mein eligibility aur inventory already combine ho sakte hain.

**Uski jagah kya kar sakte hain.** Jewelry ke existing combined validator ko reference bana kar Cloth eligibility + inventory, aur Try-On eligibility + garment/accessory analysis benchmark karo. Publish tab karo jab 422/503 behavior, inventory fields, acceptance decisions aur actual spend baseline se compare ho chuke hon. [Jewelry combined validation](../app/core/ai_generation/prompt_generator.py#L3503)

### 8. **\*** Vision model retirement ke liye replacement test karo

**Abhi kya ho raha hai.** Repo Vision default `gpt-4o-mini` hai. OpenAI API reference mein is model aur dated snapshot ke liye **14 January 2027** shutdown listed hai. [OpenAI API model reference](https://developers.openai.com/api/reference/python/resources/beta/subresources/responses/methods/retrieve)

**Uski jagah kya kar sakte hain.** `gpt-6-luna` ko benchmark candidate rakho. Pehle eligibility aur text-only curation test karo, phir planning aur detailed review. Per-request token cost, model-specific settings, structured JSON, error handling aur gate decisions compare karo. Production switch quality aur billing checks pass hone par karo. [GPT-6 Luna](https://developers.openai.com/api/docs/models/gpt-6-luna) · [Current pricing](https://developers.openai.com/api/docs/pricing) · [Try-On JSON helper](../app/core/ai_generation/tryon_stylist.py#L498)

## Release check

- **Contract.** Preserve request fields, response fields and aliases, defaults, status codes, generated PNG format, upload eligibility, pose matching, identity and outfit checks. Compare public response schemas and representative API responses. [Project API rules](../RULES.md)
- **Quality.** Same input set par baseline aur candidate compare karo. Include clear and unsupported photos, wrist threads vs. bangles, layered saree/dupatta, tiny logos/embroidery, matching earring pairs, multi-angle jewelry, portraits, uploaded poses, cropped shoes, wrong jewelry placement aur altered faces. Review gate experiments ke liye same saved candidate images reuse karo. Human review se false accept/false reject disagreements resolve karo.
- **Savings.** Report dollar cost per attempted request and per accepted result, model calls per stage, cached/uncached tokens, acceptance and rejection counts, plus p50/p95 latency. Include failed runs and fallback calls. Cache-only results ko repeated and first-time inputs ke liye separately measure karo. Savings ka percentage baseline telemetry milne ke baad publish karo.
- **Rollout.** Direct photo upload abhi use karo. Agar optional cleanup implement ho, same original photo, outfit aur pose ke saath before/after compare karo. Code-side cost savings ke liye pehle logging aur dev/prod key separation, phir same-request replay aur exact-input cache. Per-call input/model changes independently roll out karo. Regression par last verified path restore karo. Model shutdown se pehle approved replacement ready rakho.

Scope is report tak hai. Findings screenshot, repository inspection aur published documentation par based hain. Actual invoice, deployment settings, runtime token telemetry and savings validation abhi pending hain.

## **\*** Inmein se kya kar sakte hain

- **Abhi kar sakte hain — point 1.** Original clear photo seedha Try-On mein upload karo. Agar pehle ek separate Avatar banate the, har skipped Avatar run par aam taur par **3 OpenAI calls aur 1 Seedream render** bachega. Standalone profile picture chahiye to Avatar Studio use karo.
- **Code change se kar sakte hain — points 2, 3 aur 4.** Pehle actual token logging add karo taaki saving measure ho. Phir same-request retry par validation reuse karo aur repeat uploads ki successful analysis cache karo. Savings duplicate retries aur repeat uploads par hongi. Har naye output ki face aur outfit review chalegi.
- **Configuration se kar sakte hain — point 5.** Dev/Test Lab aur production ke liye alag API keys rakho. Isse spend ka source dikhega. Test Lab cache reuse aur fewer live runs se paid calls bhi kam hongi.
- **Pehle sample photos par test kar sakte hain — points 1, 6, 7 aur 8.** Same Try-On render ke andar halka face cleanup test karo, aur original photo se identity, expression aur skin tone match karo. Image detail kam karna, two checks combine karna aur Vision model switch karna tab rollout karo jab output quality aur actual per-request cost dono verify ho jayein.
