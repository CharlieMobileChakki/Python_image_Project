# Cost Optimization & Architecture Plan (AI Brain + Prompt Caching)

This document outlines the plan to eliminate redundant OpenAI/vision API calls, cache reusable prompts by ID/category, and build an API cost tracking dashboard.

---

## Core Plan (Points 1–10)

### 1. Direct User Photo (No Avatar Generation)
- Skip AI avatar generation completely.
- Save the user's normal uploaded photo directly as their profile/avatar reference image.
- **Benefit:** Saves image-generation + vision-analysis cost on every onboarding/avatar step.

### 2. Clothing Categories & Generic Prompts
- Define structured clothing categories (e.g., Saree, Kurta, Shirt, Trousers, Dress, Lehenga, Jacket, etc.).
- Maintain a **generic base prompt** for each category.

### 3. Category-Wise Clothing Division & Prompt Storage
- Divide all clothing items by category and store their category-specific prompt templates in the database.
- When a new garment is added, assign it a category so it inherits the category's base prompt structure.

### 4. Same Category-Wise System for Jewelry
- Apply the exact same category structure and saved base prompts for jewelry (e.g., Necklace, Earrings, Bangles, Ring, Mangalsutra, Maang Tikka).

### 5. OpenAI API Cost & Usage Dashboard
- Build an API usage & cost dashboard that logs every OpenAI call by:
  - Feature / endpoint (Try-On, Wardrobe Analysis, Pose Planning, Jewelry, Review/Validation)
  - Model used (`gpt-4o`, `gpt-4o-mini`, etc.)
  - Input/output tokens & estimated USD cost
  - Latency & cache hit/miss rate
- **Goal:** Immediately see which feature is driving the highest OpenAI cost.

### 6. Direct Avatar Photo in Virtual Try-On
- In the Try-On pipeline, directly pass the user's saved normal photo instead of running avatar-generation or heavy re-analysis every time.

### 7. Admin Pose Library (One-Time Prompt Extraction)
- Upload poses once through an Admin panel.
- Extract and save each pose's **prompt + landmark geometry + skeleton map** one time in the database.
- Reuse those pre-saved pose prompts/landmarks across all users instead of running vision pose-analysis on every request.

### 8. Remove Duplicate / Redundant Validations
- Audit the pipeline for double-checks (e.g., running both pre-generation and post-generation vision checks for the same attribute, or calling OpenAI twice on the same image).
- Remove redundant validation calls and test quality/latency after removal.

### 9. AI Brain System — Garment ID Prompt Caching
- Build an **AI Brain** layer that maps `garment_id -> saved_prompt + metadata`.
- If a user tries on a saved garment again (or another user tries the same catalog garment), fetch the cached prompt by `garment_id` instead of calling OpenAI again.
- **Result:** Zero OpenAI prompt-generation cost on repeat try-ons.

### 10. AI Brain System — Jewelry ID Prompt Caching
- Apply the same ID-based caching to jewelry: map `jewelry_id -> saved_prompt + metadata`.
- If the user tries on the same jewelry again, reuse the saved prompt directly via `jewelry_id` lookup.

---

## Recommended Additional Points (To Polish & Maximize Savings)

### 11. Image Hash (`SHA-256`) Deduplication
- Even if a user re-uploads the *same* photo/cloth/jewelry without an existing ID, compute a `SHA-256` hash of the image bytes.
- If the hash exists in the AI Brain cache, return the saved prompt/landmarks immediately.

### 12. Tiered Model Routing (`gpt-4o-mini` vs `gpt-4o`)
- Route simple classification/category-tagging tasks to a cheaper, faster model (`gpt-4o-mini`), and reserve heavier models only for complex fallback cases.

### 13. Pre-Computed User Face/Pose Metadata
- When the user uploads their normal photo in Step 1, run face-box / basic landmark detection **once** and store it with the user profile.
- Do not re-run face detection on every try-on request.

### 14. Cache Hit / Miss Metrics in the Dashboard
- Add a **Cache Hit Rate (%)** and **Money Saved ($)** widget to the API Dashboard (Point 5) so you can measure how much the AI Brain is saving each week.

### 15. Manual Admin Override for Prompts
- Allow admins to edit/fine-tune any saved pose, garment, or jewelry prompt in the AI Brain if an edge case needs better wording, without touching code.
