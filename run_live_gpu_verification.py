"""Live RunPod GPU Verification Script for Case A (White Sports Jersey)
and Case B (Burgundy Evening Ball Gown).
"""
import os
import sys
import time
import numpy as np
from PIL import Image, ImageDraw

from app.core.flow_b.prompt_generator import _build_final_prompt
from app.core.flow_b.qwen_client import generate_garment_via_gpu, check_gpu_worker_health
from app.core.image_processing.studio_composer import validate_product_output


def create_sports_jersey_ref() -> Image.Image:
    """Create a high-detail reference image of a white sports jersey with short sleeves, dark green V-neck, and maroon shoulder stripes."""
    img = Image.new("RGB", (1024, 1024), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Torso (White body: RGB 232,232,232 to distinguish from pure white #FFFFFF canvas)
    draw.polygon([(360, 260), (664, 260), (640, 780), (384, 780)], fill=(232, 232, 232), outline=(210, 210, 210), width=2)
    # Short sleeves (Left & Right mid-bicep)
    draw.polygon([(360, 260), (240, 360), (270, 430), (370, 380)], fill=(232, 232, 232), outline=(210, 210, 210), width=2)
    draw.polygon([(664, 260), (784, 360), (754, 430), (654, 380)], fill=(232, 232, 232), outline=(210, 210, 210), width=2)
    # Contrast Dark Green Sleeve Cuff Bands
    draw.polygon([(240, 360), (230, 380), (260, 445), (270, 430)], fill=(18, 70, 40))
    draw.polygon([(784, 360), (794, 380), (764, 445), (754, 430)], fill=(18, 70, 40))
    # Parallel Maroon Shoulder Stripes
    draw.line([(380, 255), (265, 350)], fill=(130, 15, 32), width=6)
    draw.line([(395, 258), (280, 353)], fill=(130, 15, 32), width=6)
    draw.line([(644, 255), (759, 350)], fill=(130, 15, 32), width=6)
    draw.line([(629, 258), (744, 353)], fill=(130, 15, 32), width=6)
    # Dark Green V-Neck Trim
    draw.polygon([(460, 260), (512, 340), (564, 260), (540, 260), (512, 315), (484, 260)], fill=(18, 70, 40))
    # Chest Crest
    draw.ellipse([(420, 360), (460, 400)], fill=(18, 70, 40), outline=(130, 15, 32), width=2)

    return img


def create_burgundy_ball_gown_ref() -> Image.Image:
    """Create a high-detail reference image of a burgundy evening ball gown with off-shoulder bodice and voluminous flared skirt."""
    img = Image.new("RGB", (1024, 1024), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    burgundy = (110, 22, 42)  # Rich lustrous burgundy
    gold = (212, 175, 55)

    # Voluminous flared skirt from waist (y=440) down to floor (y=940)
    draw.polygon([(440, 440), (584, 440), (840, 940), (184, 940)], fill=burgundy, outline=(80, 15, 30), width=2)
    # Extended train pooling at bottom
    draw.polygon([(184, 940), (840, 940), (880, 970), (144, 970)], fill=(90, 18, 35))
    # Fitted Bodice (y=280 to 440)
    draw.polygon([(410, 290), (614, 290), (584, 440), (440, 440)], fill=burgundy, outline=(80, 15, 30), width=2)
    # Off-shoulder wide neckline drape
    draw.polygon([(360, 290), (410, 290), (440, 330), (380, 330)], fill=burgundy)
    draw.polygon([(664, 290), (614, 290), (584, 330), (644, 330)], fill=burgundy)
    # Gold embroidery detailing on bodice
    for y in range(320, 420, 20):
        draw.line([(440 + (y-300)//2, y), (584 - (y-300)//2, y)], fill=gold, width=3)

    return img


def main():
    print("=== P0 Production Fix: Live GPU Verification ===")
    health = check_gpu_worker_health()
    print(f"Worker Health: {health.get('online')} | GPU: {health.get('gpu_name')} | Endpoint: {health.get('url')}")
    if not health.get("online"):
        print("GPU Worker is offline! Exiting.")
        sys.exit(1)

    os.makedirs("outputs", exist_ok=True)

    # -------------------------------------------------------------
    # CASE A: White Sports Jersey
    # -------------------------------------------------------------
    print("\n--- Running Case A: White Sports Jersey ---")
    jersey_ref = create_sports_jersey_ref()
    jersey_ref.save("outputs/ref_white_sports_jersey.png")

    jersey_prompt = _build_final_prompt(
        garment_description="Authentic white athletic soccer jersey with contrast dark green V-neck trim, parallel maroon shoulder stripes, dark green sleeve cuff bands, short sleeves, and chest emblem.",
        category="upper_clothes",
        recognized_label="White Athletic Sports Jersey",
        sleeve_length="short",
        cuff_design="contrast dark green ribbed cuff bands",
        neckline_shape="v_neck",
        has_collar=False,
        silhouette="athletic pullover fit",
        gender_category="unisex",
        has_logo=True,
        logo_and_graphics="club crest on left chest",
    )
    jersey_neg = (
        "long sleeves, full-length sleeves, wrist cuffs, extended sleeves, "
        "mandarin collar, stand collar, band collar, chinese collar, folded shirt collar, "
        "vertical button placket, button-down shirt front, suit lapels, henley placket, "
        "human skin, human face, mannequin body, bedsheet, shadows"
    )

    t0 = time.perf_counter()
    jersey_out, jersey_meta = generate_garment_via_gpu(
        reference_image=jersey_ref,
        prompt=jersey_prompt,
        negative_prompt=jersey_neg,
        steps=12,
        guidance_scale=1.4,
        width=1024,
        height=1024,
    )
    t_jersey = time.perf_counter() - t0
    jersey_out.save("outputs/verified_white_sports_jersey.png")
    print(f"Case A Completed in {t_jersey:.2f}s | RunPod Job ID: {jersey_meta.get('job_id')} | Engine: {jersey_meta.get('gpu_name')}")

    jersey_val = validate_product_output(
        jersey_ref,
        jersey_out,
        expected_count=1,
        plan={"category": "upper_clothes", "neckline": "v_neck", "sleeve_length": "short"},
    )
    print(f"Case A Validation: Verified={jersey_val['verified']} | Tier={jersey_val['quality_tier']} | ΔE={jersey_val['delta_e']:.2f} | Fidelity={jersey_val['garment_fidelity_score']:.2f} | Errors={jersey_val.get('errors')}")

    # -------------------------------------------------------------
    # CASE B: Burgundy Evening Ball Gown
    # -------------------------------------------------------------
    print("\n--- Running Case B: Burgundy Evening Ball Gown ---")
    gown_ref = create_burgundy_ball_gown_ref()
    gown_ref.save("outputs/ref_burgundy_ball_gown.png")

    gown_prompt = _build_final_prompt(
        garment_description="Luxury burgundy velvet and satin evening ball gown with off-shoulder neckline, fitted embroidered bodice, defined cinched waist, voluminous flared floor-length skirt, and extended train.",
        category="dress",
        recognized_label="Burgundy Evening Ball Gown",
        gender_category="female",
        silhouette="ball_gown",
        neckline_shape="off_shoulder",
        sleeve_length="sleeveless",
        garment_length="floor_length",
        pattern_and_embroidery={"has_embroidery": True, "regions": {"neckline_yoke": "intricate gold threadwork and sequin embroidery across bodice"}},
        distinctive_details={"skirt": "voluminous flare with long train"},
    )
    gown_neg = (
        "kurta, kurti, tunic, shirt, blouse, t-shirt, pants, trousers, churidar, salwar, dupatta, "
        "side slits, chaak, daaman, mandarin collar, stand collar, band collar, folded shirt collar, "
        "truncated skirt, amputated skirt, missing train, cropped bottom, masculine boxy cut, "
        "human skin, human face, human hair, human neck, collarbones, mannequin head, mannequin neck, "
        "mannequin body, shadows, carpet background, bedsheet"
    )

    t1 = time.perf_counter()
    gown_out, gown_meta = generate_garment_via_gpu(
        reference_image=gown_ref,
        prompt=gown_prompt,
        negative_prompt=gown_neg,
        steps=16,
        guidance_scale=1.6,
        width=1024,
        height=1024,
    )
    t_gown = time.perf_counter() - t1
    gown_out.save("outputs/verified_burgundy_ball_gown.png")
    print(f"Case B Completed in {t_gown:.2f}s | RunPod Job ID: {gown_meta.get('job_id')} | Engine: {gown_meta.get('gpu_name')}")

    gown_val = validate_product_output(
        gown_ref,
        gown_out,
        expected_count=1,
        plan={
            "category": "dress",
            "label": "Burgundy Evening Ball Gown",
            "has_embroidery": True,
            "neckline": "off_shoulder",
            "silhouette": "ball_gown",
        },
    )
    print(f"Case B Validation: Verified={gown_val['verified']} | Tier={gown_val['quality_tier']} | ΔE={gown_val['delta_e']:.2f} | Fidelity={gown_val['garment_fidelity_score']:.2f} | Category={gown_val['category_evaluation']} | Errors={gown_val.get('errors')}")

    print("\n=== LIVE GPU VERIFICATION SUMMARY ===")
    print(f"Case A (White Sports Jersey): Job ID {jersey_meta.get('job_id')}, Verified {jersey_val['verified']}, Tier {jersey_val['quality_tier']}, ΔE {jersey_val['delta_e']:.2f}, Time {t_jersey:.1f}s")
    print(f"Case B (Burgundy Ball Gown): Job ID {gown_meta.get('job_id')}, Verified {gown_val['verified']}, Tier {gown_val['quality_tier']}, ΔE {gown_val['delta_e']:.2f}, Time {t_gown:.1f}s")


if __name__ == "__main__":
    main()
