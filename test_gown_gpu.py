import os
import time
from PIL import Image
from run_live_gpu_verification import create_burgundy_ball_gown_ref
from app.core.flow_b.prompt_generator import _build_final_prompt
from app.core.flow_b.qwen_client import generate_garment_via_gpu
from app.core.image_processing.studio_composer import validate_product_output

gown_ref = create_burgundy_ball_gown_ref()
gown_ref.save("outputs/ref_burgundy_ball_gown.png")

desc = (
    "Luxury crimson burgundy silk satin evening ball gown with off-shoulder neckline, "
    "fitted embroidered bodice, defined cinched waist, voluminous flared floor-length skirt, and extended train. "
    "Vibrant rich wine red burgundy dye with luminous satin sheen directly matching reference photo."
)

gown_prompt = _build_final_prompt(
    garment_description=desc,
    category="dress",
    recognized_label="Burgundy Evening Ball Gown",
    gender_category="female",
    silhouette="ball_gown",
    neckline_shape="off_shoulder",
    sleeve_length="sleeveless",
    garment_length="floor_length",
    fabric_texture="luminous rich crimson burgundy silk satin with fluid liquid drape and visible deep red luster, strictly preserving the vibrant burgundy hue directly from reference photo without darkening into black",
    distinctive_details={"skirt": "voluminous flare with long train"},
)

gown_neg = (
    "black dress, dark black fabric, charcoal, muddy dark brown, "
    "kurta, kurti, tunic, shirt, blouse, t-shirt, pants, trousers, churidar, salwar, dupatta, "
    "side slits, chaak, daaman, mandarin collar, stand collar, band collar, folded shirt collar, "
    "truncated skirt, amputated skirt, missing train, cropped bottom, masculine boxy cut, "
    "human skin, human face, human hair, human neck, collarbones, mannequin head, mannequin neck, "
    "mannequin body, shadows, carpet background, bedsheet"
)

t0 = time.perf_counter()
gown_out, gown_meta = generate_garment_via_gpu(
    reference_image=gown_ref,
    prompt=gown_prompt,
    negative_prompt=gown_neg,
    steps=16,
    guidance_scale=1.8,
    width=1024,
    height=1024,
)
t_gown = time.perf_counter() - t0
gown_out.save("outputs/verified_burgundy_ball_gown.png")

val_g = validate_product_output(
    gown_ref,
    gown_out,
    expected_count=1,
    plan={
        "category": "dress",
        "label": "Burgundy Evening Ball Gown",
        "neckline": "off_shoulder",
        "silhouette": "ball_gown",
    },
)

print(f"Case B Result: Job ID {gown_meta.get('job_id')} | Time {t_gown:.1f}s")
print(f"Verified: {val_g['verified']} | Tier: {val_g['quality_tier']} | Delta E: {val_g['delta_e']:.2f} | Fidelity: {val_g['garment_fidelity_score']:.2f} | Category: {val_g['category_evaluation']}")
print(f"Errors: {val_g.get('errors')}")
print(f"Detailed: {val_g.get('detailed_metrics')}")
