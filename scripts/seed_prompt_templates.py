"""Load built-in prompt templates into development MongoDB with python -m scripts.seed_prompt_templates."""
import asyncio
from datetime import datetime, timezone

from bson import ObjectId
from dotenv import load_dotenv
from pymongo import UpdateOne

from app.core.avatar.prompts import analysis, generation
from app.core.studio.prompts import clothing, jewelry
from app.core.studio.prompts.cloth_generation import build_seedream_cloth_prompt
from app.core.studio.prompts.common import APPAREL_ONLY_CATEGORIES
from app.core.studio.prompts.jewelry_generation import build_jewelry_inputs, build_visible_jewelry_prompt
from app.core.tryon.prompts import accessory_analysis, avatar_analysis, garment_analysis, outfit, pose, verification
from app.core.tryon.prompts.generation import build_tryon_prompt
from app.core.tryon.quality import plan_outfit
from app.integrations.mongodb import database_connection, mongodb_environment
from app.integrations.prompt_store import COLLECTIONS, prepare_prompt_collections


def templates():
    yield "avatar", "realistic", "analysis", analysis.AVATAR_VISION_PROMPT
    yield "avatar", "realistic", "review", analysis.AVATAR_REVIEW_PROMPT
    for variant, accent in (("plain", "none"), ("doodle", "{doodle}")):
        yield "avatar", "realistic", variant, generation.build_seedream_avatar_prompt({"hex": "{halo_hex}"}, accent)

    yield "cloth", "all", "analysis", clothing.SYSTEM_VISION_PROMPT
    yield "cloth", "all", "scope", clothing.CLOTH_VISION_SCOPE
    for category in sorted(APPAREL_ONLY_CATEGORIES | {"full_outfit", "outerwear"}):
        yield "cloth", category, "generation", build_seedream_cloth_prompt({"category": category})
    for name, text in vars(clothing).items():
        if name.endswith("_STUDIO_RULES") and name != "COMMON_STUDIO_RULES":
            yield "cloth", name.removesuffix("_STUDIO_RULES").lower(), "studio_rules", text

    yield "jewellery", "all", "analysis", jewelry.SYSTEM_JEWELRY_VISION_PROMPT
    yield "jewellery", "all", "inventory", jewelry.JEWELRY_PRODUCT_INVENTORY_PROMPT
    for category in sorted(set(jewelry.JEWELRY_KINDS.values()) | {"jewelry_set", "chain", "pendant", "mangalsutra"}):
        plan = {"category": category, "recognized_label": category.replace("_", " ")}
        yield "jewellery", category, "visible_product", build_visible_jewelry_prompt(plan)
        stand, description = jewelry.jewelry_stand_for_product(plan)
        _, prompt, negative = build_jewelry_inputs(
            reference_images=None, jewelry_plan=plan, source=None, label=plan["recognized_label"],
            expected_count=None, preserve_pose=stand in jewelry.SOURCE_POSE_JEWELRY_STANDS,
            independent_ornament=False, stand_type=stand, is_necklace=stand == "necklace_bust",
            stand_description=description, companions=[], reference_mode="cutout", bounds=None, box=None,
        )
        yield "jewellery", category, "stand", prompt
        yield "jewellery", category, "stand_negative", negative

    garment = {"garment_index": 0, "role": "full_outfit", "title": "{outfit}"}
    wardrobe = {"garments": [garment]}
    for occasion in ("smart_casual", "casual", "formal", "festive", "party", "streetwear"):
        look = plan_outfit(wardrobe, [garment], [], occasion)
        _, lighting = pose._determine_photography_style(occasion=occasion)
        yield "tryon", occasion, "full_outfit", build_tryon_prompt(
            look, wardrobe, "{pose}", occasion, "auto", None, None,
            photography_direction={"lighting": lighting},
        )

    for category, module in (
        ("avatar", avatar_analysis), ("garment", garment_analysis), ("accessory", accessory_analysis),
        ("outfit", outfit), ("pose", pose), ("verification", verification),
    ):
        for name, text in vars(module).items():
            if name.isupper() and isinstance(text, str):
                yield "tryon", category, name.lower(), text


async def main():
    load_dotenv()
    if mongodb_environment() != "development":
        raise SystemExit("Prompt seeding is restricted to development. No database connection opened.")
    async with database_connection() as db:
        if db is None:
            raise SystemExit("Development MongoDB unavailable")
        await prepare_prompt_collections(db)
        batches = {feature: [] for feature in COLLECTIONS}
        for feature, category, name, prompt in templates():
            batches[feature].append(UpdateOne(
                {"kind": "template", "category": category, "name": name},
                {"$setOnInsert": {
                    "_id": ObjectId(),
                    "template_key": f"template:{category}:{name}",
                    "kind": "template", "category": category, "name": name,
                    "prompt": prompt, "created_at": datetime.now(timezone.utc),
                }},
                upsert=True,
            ))
        for feature, name in COLLECTIONS.items():
            result = await db[name].bulk_write(batches[feature])
            print(f"{name}  inserted={result.upserted_count}  existing={result.matched_count}")


if __name__ == "__main__":
    asyncio.run(main())
