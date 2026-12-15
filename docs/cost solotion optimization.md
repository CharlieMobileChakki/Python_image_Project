Cost Optimization & Architecture Plan (AI Brain + Prompt Caching)
This document outlines the plan to eliminate redundant OpenAI/vision API calls, cache reusable prompts by ID/category, and build an API cost tracking dashboard.


Core Plan (Points 1–10)
1. Direct User Photo (No Avatar Generation)
Skip AI avatar generation completely.
Save the user's normal uploaded photo directly as their profile/avatar reference image.
Benefit: Saves image-generation + vision-analysis cost on every onboarding/avatar step.
2. Clothing Categories & Generic Prompts
Define structured clothing categories (e.g., Saree, Kurta, Shirt, Trousers, Dress, Lehenga, Jacket, etc.).
Maintain a generic base prompt for each category.
3. Category-Wise Clothing Division & Prompt Storage
Divide all clothing items by category and store their category-specific prompt templates in the database.
When a new garment is added, assign it a category so it inherits the category's base prompt structure.
4. Same Category-Wise System for Jewelry
Apply the exact same category structure and saved base prompts for jewelry (e.g., Necklace, Earrings, Bangles, Ring, Mangalsutra, Maang Tikka).
5. OpenAI API Cost & Usage Dashboard
Build an API usage & cost dashboard that logs every OpenAI call by:
Feature / endpoint (Try-On, Wardrobe Analysis, Pose Planning, Jewelry, Review/Validation)
Model used (gpt-4o, gpt-4o-mini, etc.)
Input/output tokens & estimated USD cost
Latency & cache hit/miss rate
Goal: Immediately see which feature is driving the highest OpenAI cost.
6. Direct Avatar Photo in Virtual Try-On
In the Try-On pipeline, directly pass the user's saved normal photo instead of running avatar-generation or heavy re-analysis every time.

7. Admin Pose Library (One-Time Prompt Extraction)
Upload poses once through an Admin panel.
Extract and save each pose's prompt + landmark geometry + skeleton map one time in the database.
Reuse those pre-saved pose prompts/landmarks across all users instead of running vision pose-analysis on every request.
8. Remove Duplicate / Redundant Validations
Audit the pipeline for double-checks (e.g., running both pre-generation and post-generation vision checks for the same attribute, or calling OpenAI twice on the same image).
Remove redundant validation calls and test quality/latency after removal.
9. AI Brain System — Garment ID Prompt Caching
Build an AI Brain layer that maps garment_id -> saved_prompt + metadata.
If a user tries on a saved garment again (or another user tries the same catalog garment), fetch the cached prompt by garment_id instead of calling OpenAI again.
Result: Zero OpenAI prompt-generation cost on repeat try-ons.
10. AI Brain System — Jewelry ID Prompt Caching
Apply the same ID-based caching to jewelry: map jewelry_id -> saved_prompt + metadata.
If the user tries on the same jewelry again, reuse the saved prompt directly via jewelry_id lookup.


Recommended Additional Points (To Polish & Maximize Savings)
11. Image Hash (SHA-256) Deduplication
Even if a user re-uploads the same photo/cloth/jewelry without an existing ID, compute a SHA-256 hash of the image bytes.
If the hash exists in the AI Brain cache, return the saved prompt/landmarks immediately.
12. Tiered Model Routing (gpt-4o-mini vs gpt-4o)
Route simple classification/category-tagging tasks to a cheaper, faster model (gpt-4o-mini), and reserve heavier models only for complex fallback cases.
13. Pre-Computed User Face/Pose Metadata
When the user uploads their normal photo in Step 1, run face-box / basic landmark detection once and store it with the user profile.
Do not re-run face detection on every try-on request.
14. Cache Hit / Miss Metrics in the Dashboard
Add a Cache Hit Rate (%) and Money Saved ($) widget to the API Dashboard (Point 5) so you can measure how much the AI Brain is saving each week.
15. Manual Admin Override for Prompts
Allow admins to edit/fine-tune any saved pose, garment, or jewelry prompt in the AI Brain if an edge case needs better wording, without touching code.

16. Master prompt and dynamic sections
Common identity, realism aur garment preservation rules ek master template mein rakhenge. Product, pose, accessories aur reference image numbering dynamically insert karenge.
17. Prompt comparison dashboard
Same vs changed prompt percentage, section-wise differences, duplicate instructions aur unexpected product changes graphical format mein show karenge. Text comparison backend mein bina extra AI call ke karenge.
18. Identity analysis reuse
Same user photo ka verified analysis zarurat ke hisaab se reuse karenge. Photo change hone par fresh analysis; user data private rakhenge aur deletion controls maintain karenge.
19. Duplicate request and retry control
Double click, repeated request aur concurrent jobs ko request ID se identify karenge. Unnecessary duplicate generation avoid karenge; genuine retry ka option rahega.
20. Image analysis optimization
Basic checks ke liye low-detail image analysis test karenge. Face, embroidery aur jewellery jaise detailed checks ke liye required quality maintain karenge.
21. Separate testing and production usage
Development/test aur production API keys separate rakhenge. Budget alerts aur usage tracking se unnecessary testing cost identify karenge.
22. Quality and cost comparison
Old aur optimized workflow ko same test cases par compare karenge. Face match, outfit accuracy, pose match, accepted output cost aur generation time measure karenge.
Implementation responsibility
Node.js: category masters, saved prompts, pose mapping, user/item IDs, admin APIs and dashboard data. Python: prompt assembly, analysis reuse, duplicate validation control, generation and quality checks.
Note: All points are proposed. Actual savings depend on existing API usage, cache hits and testing. Saved prompts reduce repeated analysis, not necessarily image rendering or final verification charges.



///////////////////////////////////////////////////////////////////////////////
// Cloth Generation — OpenAI Calls & Token Optimization Solution
//
// Problem Observed (1 uploaded image -> 2 detected garments: Upper Clothes + Pants):
// - Total OpenAI calls: 5 (322,533 tokens, ~$0.04161)
//   1. upload_validation       (~26,073 tokens)
//   2. garment_inventory       (~89,841 tokens — 3 high-detail images + 41,680-char system prompt)
//   3. garment_inventory_audit (~87,091 tokens — runs almost always due to >2 content items, resends 3 high-detail images + same 41k system prompt)
//   4. cloth_fidelity (Upper)  (~59,765 tokens)
//   5. cloth_fidelity (Pants)  (~59,763 tokens)
//
// Solution (Zero impact on core functionality & API contracts):
// 1. Gate / Disable `garment_inventory_audit` (~87k tokens & 1 call saved):
//    - In `app/core/studio/prompts/clothing.py`, `len(payload["messages"][1]["content"]) > 2` triggers on almost every request when crops are attached.
//    - Add `CLOTH_INVENTORY_AUDIT_ENABLED` (default `false` in production, or run only when `len(items) == 0`).
//    - If enabled, use a short audit prompt instead of resending the 41k-char system prompt, and send only the full image.
// 2. Gate / Opt-in `cloth_fidelity` (`review_cloth_fidelity`) (~119.5k tokens & 2 calls saved):
//    - In `app/core/studio/pipeline.py`, `review_cloth_fidelity` runs for every generated garment even though it does not trigger regeneration.
//    - Add `CLOTH_FIDELITY_REVIEW_ENABLED` (default `false` in production; enable in Test Lab/debug or when local `validate_product_output` flags `needs_review`).
// 3. Optimize `garment_inventory` tokens:
//    - Keep full image in `high` detail, send upper/lower crops in `low` detail (or only when needed).
//    - Trim redundant examples/instructions in the 41,680-char system prompt.
// 4. Image-Hash (SHA-256) Caching (`Application cache hits: 0` fix):
//    - Cache `upload_validation` and `garment_inventory` JSON results by uploaded image SHA-256 hash.
//    - Repeat uploads / retries return instant cached results with 0 OpenAI calls and 0% risk.
//
// Expected Impact:
// - OpenAI calls per 2-garment cloth request: 5 -> 2 (or 0 on cache hit)
// - Tokens: ~322,533 -> ~115,000 (and lower after prompt trim)
///////////////////////////////////////////////////////////////////////////////
