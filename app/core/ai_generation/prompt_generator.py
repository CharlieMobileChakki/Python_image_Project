"""ChatGPT Vision prompt generator for Flow B (Model-Worn Garment Extraction).

Analyzes a model-worn photograph via OpenAI Vision (gpt-4o-mini / gpt-4o) and builds
forensic-grade, textile-accurate descriptions combined with fixed 3D ghost-mannequin studio
rules for the Qwen-Image-2.1-Turbo GPU worker.
"""
from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
from typing import Any

import httpx
from PIL import Image

from app.core.image_processing.image_utils import reference_box_pixels
from app.core.image_processing.jewelry_display import JewelryCutoutError, find_nested_jewelry_cutout

logger = logging.getLogger(__name__)

# Fixed backend studio rules (empty 3D invisible ghost-mannequin product shot, Myntra/Meesho style)
OUTERWEAR_STUDIO_RULES = (
    "Pristine e-commerce 3D ghost-mannequin catalog presentation (Zara / Myntra / Hugo Boss / SuitSupply fashion hero shot): "
    "EXCLUSIVELY THE STANDALONE TAILORED BLAZER / SUIT JACKET: "
    "CRITICAL LAPEL & SUITING FIDELITY: "
    "Reconstruct the authentic tailored suiting silhouette with structured shoulder pads, authentic lapel roll (notch, peak, or shawl lapel matching reference), "
    "exterior welt/flap pockets, and tailored drape. "
    "Preserve authentic closure state: if button-fastened in reference, keep waist button fastened; if open, maintain clean symmetrical drape. "
    "Interior shows only the jacket's inner lining with zero human body and zero inner shirt fused inside. "
    "MANDATORY POSE STRAIGHTENING: Centered upright, perfectly straight 0-degree direct frontal shot facing the camera straight-on, level horizontal shoulders, both tailored sleeves hanging straight down along both sides at symmetrical matching angles, crisp pressed lapels, and level bottom hemline. "
    "MANDATORY FABRIC TEXTURE & WEAVE LOCK: Reconstruct the authentic suit wool, linen blend, cotton twill, or velvet weave with genuine tailored structure, structured shoulder pads, and authentic lapel roll. "
    "Pure solid white background (#FFFFFF), completely free of any person, model, face, hair, neck, skin, arms, hands, legs, bed, mattress, bedsheet, blanket, carpet, floor, furniture, or shadows."
)

WORK_JACKET_STUDIO_RULES = (
    "Pristine e-commerce 3D ghost-mannequin catalog presentation (Zara / Myntra / Carhartt WIP fashion hero shot): "
    "EXCLUSIVELY THE STANDALONE WORK / CASUAL JACKET: "
    "CRITICAL JACKET CLOSURE & COLLAR FIDELITY: "
    "Reconstruct the jacket with its authentic pointed fold-over work collar, full vertical center button placket or heavy zipper, and straight horizontal hemline. "
    "If the jacket is closed/buttoned in the reference, it MUST REMAIN COMPLETELY CLOSED AND BUTTONED down the front center placket! "
    "ABSOLUTELY DO NOT open the front placket, DO NOT unbutton the jacket, DO NOT carve an open chest hollow aperture down the torso, and DO NOT add suit lapels or pocket squares! "
    "Ghost-mannequin hollow interior is strictly at the top neckline/collar opening, open sleeve cuffs, and open bottom hem. "
    "MANDATORY POSE STRAIGHTENING: Centered upright, perfectly straight 0-degree direct frontal shot facing the camera straight-on, level horizontal shoulders, both sleeves hanging straight down along both sides at symmetrical matching angles, and level bottom hemline. "
    "MANDATORY FABRIC TEXTURE & WEAVE LOCK: Reconstruct authentic rugged cotton canvas, duck twill, denim, or workwear weave with genuine topstitching, seams, and pockets. "
    "Pure solid white background (#FFFFFF), completely free of any person, model, face, hair, neck, skin, arms, hands, legs, bed, mattress, bedsheet, blanket, carpet, floor, furniture, or shadows."
)

TIE_STUDIO_RULES = (
    "Pristine luxury menswear accessories e-commerce catalog photography (Hugo Boss / Brooks Brothers / SuitSupply fashion hero shot): "
    "EXCLUSIVELY THE STANDALONE FORMAL NECKTIE / TIE FLOATING UPRIGHT: "
    "CRITICAL ISOLATION RULE (ABSOLUTELY ZERO SHIRT, ZERO SUIT, ZERO COLLAR, ZERO MANNEQUIN BODY): "
    "Reconstruct ONLY the standalone necktie itself! "
    "ABSOLUTELY DO NOT generate, paint, or add any shirt, button-down collar, dress shirt, jacket, sleeves, lapels, buttons, or human/mannequin torso! "
    "MANDATORY TIE GEOMETRY & ANATOMY: Centered perfectly upright facing straight-on, displaying an elegant tailored knot at the top (four-in-hand or half-windsor knot), "
    "a clean vertical drape down the center, crisp pressed folded diagonal edges, and a sharp pointed triangular arrowhead blade tip at the bottom. "
    "MANDATORY FABRIC WEAVE & LUSTER LOCK: Reconstruct the authentic high-density silk weave, satin finish, micro-jacquard texture, or woven twill hand with natural fabric luster and subtle light reflection matching the reference image. "
    "Pure solid white background (#FFFFFF), completely free of any person, model, face, hair, neck, skin, arms, hands, legs, shirt, collar, suit, or shadows."
)

UPPER_STUDIO_RULES = (
    "Pristine e-commerce 3D ghost-mannequin catalog presentation (Zara / Myntra / Amazon Fashion hero shot): "
    "Empty hollow 3D inner neckline aperture, empty open sleeve cuffs, and empty open bottom hem showing the hollow interior with zero human body inside. "
    "MANDATORY FABRIC TEXTURE & WEAVE LOCK: Reconstruct the authentic microscopic textile micro-texture: whether fine 100% combed cotton single jersey knit, breathable honeycomb piqué knit, waffle knit, 2x2 rib knit, crisp poplin, or heavy diagonal twill denim, preserve the exact textile tactile grain and authentic hand without plastic smoothing. "
    "Seamlessly reconstruct the continuous authentic fabric pattern and textile weave across the chest, stomach, and sleeves. "
    "For pullover t-shirts and jerseys, maintain a completely solid, seamless front panel with ZERO buttons or vertical seams down the torso. "
    "MANDATORY POSE STRAIGHTENING: Centered upright, perfectly straight 0-degree direct frontal shot facing the camera straight-on, perfectly level horizontal shoulders, both sleeves hanging straight down along both sides at symmetrical matching angles, and strictly level horizontal hemline. "
    "SPOTLESS PRISTINE FABRIC & ZERO SMUDGE RULE: The fabric across the chest, torso, and ESPECIALLY BOTH SLEEVES must be solid, pristine, completely clean, and uniform in its authentic base color with ZERO dark gradient smudges, ZERO dirty gray airbrush marks, ZERO shadow bleeding from the bedsheet or folds, and ZERO armpit burn patches. Both sleeves must have perfectly clean, unblemished, matching fabric surfaces with balanced, identical studio illumination. Any contrast trim (like collar or cuff bands) must remain strictly confined to the thin outer edge/cuff hem and NEVER bleed or smudge onto the sleeves or torso. "
    "CHEST EMBLEMS & BRAND LOGOS: Faithfully preserve and replicate ONLY the authentic logos, badges, embroidery, and crests that are genuinely visible on the garment in the reference photo. If logos are present on either or both sides of the chest, reconstruct each logo in its exact position, proportions, and colors with sharp crisp detail. STRICTLY ZERO ADDED LOGOS / UNBRANDED: If the garment is plain without logos, keep it completely plain solid fabric with ABSOLUTELY NO chest logo, no crest, no emblem, no brand mark, and no text anywhere. Do NOT add, invent, or hallucinate any sportswear tick, luxury badge, or brand symbol. "
    "CRITICAL ISOLATION: COMPLETELY EXCLUDE, REMOVE, AND DO NOT GENERATE any pants, jeans, trousers, belt, legs, or bottom garments! The bottom half of the image MUST BE 100% empty, clean pure solid white (#FFFFFF). "
    "Pure solid white background (#FFFFFF), completely free of any person, model, face, hair, neck, skin, arms, hands, legs, bed, mattress, bedsheet, blanket, carpet, floor, furniture, or shadows."
)

LOWER_STUDIO_RULES = (
    "Pristine e-commerce 3D ghost-mannequin catalog presentation (Zara / Myntra / Amazon Fashion hero shot): "
    "Empty hollow 3D open waistband aperture at top, and empty open bottom ankle leg cuffs showing the hollow interior with zero human body inside. "
    "MANDATORY FABRIC TEXTURE & WEAVE LOCK: Reconstruct the authentic microscopic textile weave: whether heavy diagonal 3x1 twill denim with authentic slub yarns and natural wash fading, smooth cotton twill chino, crisp linen slub weave, or tailored wool blend suiting, preserve the exact real-world textile texture, tactile hand, and drape without plastic smoothing. "
    "Seamlessly reconstruct the authentic fabric weave, textile texture, waistband and authentic front closure (retaining front fly button/zipper on jeans/chinos or clean waistband on smooth pants), pockets, and full trouser leg length. "
    "MANDATORY POSE STRAIGHTENING: Centered upright, perfectly straight 0-degree direct frontal shot facing the camera straight-on, horizontally level waistband across the top, symmetrical plumb vertical leg drape preserving the authentic cut and proportions (whether roomy wide-leg, relaxed, straight, or tapered), both ankle leg cuffs aligned at the exact same horizontal baseline height. "
    "BRAND MARKS & POCKET TABS: Reconstruct authentic pocket tabs, rivet details, utility loops, reinforcement knee panels, and brand patches only if genuinely visible on the garment. If plain, STRICTLY ZERO added patches, logos, or graphics. "
    "CRITICAL ISOLATION: ABSOLUTELY DO NOT GENERATE ANY SHIRT, TOP, T-SHIRT, JACKET, COLLAR, SHOULDERS, SLEEVES, CHEST, TORSO, OR UPPER BODY! "
    "The top half of the canvas MUST BE 100% empty, clean, pure solid white (#FFFFFF). Generate EXCLUSIVELY the standalone pants/trousers/skirt floating by themselves with NO upper garment attached! "
    "Pure solid white background (#FFFFFF), completely free of any person, model, face, hair, neck, skin, arms, hands, legs, bed, mattress, bedsheet, blanket, carpet, floor, furniture, or shadows."
)

FULL_OUTFIT_STUDIO_RULES = (
    "Pristine e-commerce 3D ghost-mannequin catalog presentation (Zara / Myntra / Amazon Fashion hero shot): "
    "Empty hollow 3D inner neckline aperture, empty open sleeve cuffs, and empty open bottom hem showing hollow interior with zero human body inside. "
    "MANDATORY FABRIC TEXTURE & WEAVE LOCK: Reconstruct the authentic microscopic textile weave, fiber hand, drape weight, and natural folding physics of the dress/ensemble. "
    "Whether fluid silk/satin with liquid sheen, delicate sheer georgette with translucent drape, heavy brocade/jacquard weave with raised metallic zari threads, "
    "textured organic linen with horizontal slub grain, crisp cotton poplin, or plush velvet pile, reproduce the exact real-world textile micro-texture, yarn grain, and authentic fabric drape without smoothing into plastic or artificial gloss. "
    "MANDATORY LOGO / BRAND MARK & EMBELLISHMENT LOCK: Faithfully preserve authentic embroidery, zari borders, lace trims, prints, and brand crests genuinely visible on the reference photo at their exact placement, scale, and colors without altering or redesigning. "
    "If the garment is plain/solid without logos, keep it completely plain with STRICTLY ZERO added logos, crests, badges, emblems, or text anywhere. Do NOT add, invent, or hallucinate any brand mark or symbol. "
    "MANDATORY POSE STRAIGHTENING: Centered upright, perfectly straight 0-degree direct frontal shot facing the camera straight-on, perfectly level horizontal shoulders, symmetrical silhouette, and plumb vertical alignment. "
    "SPOTLESS PRISTINE FABRIC & ZERO SMUDGE RULE: The fabric across the entire garment must be solid, pristine, completely clean, and uniform in its authentic base dye with ZERO dark gradient smudges, ZERO dirty gray airbrush marks, and ZERO shadow bleeding from the bedsheet, floor, or fold crevices. Balanced, uniform studio illumination. "
    "Pure solid white background (#FFFFFF), completely free of any person, model, face, hair, neck, skin, arms, hands, legs, bed, mattress, bedsheet, blanket, carpet, floor, furniture, or shadows."
)

DRESS_AND_GOWN_STUDIO_RULES = (
    "Pristine luxury e-commerce 3D ghost-mannequin catalog presentation (Net-a-Porter / Vogue / Zara Eveningwear fashion hero shot): "
    "EXCLUSIVELY THE COMPLETE STANDALONE ONE-PIECE DRESS / EVENING GOWN / BALL GOWN: "
    "MANDATORY ONE-PIECE DRESS ARCHITECTURE (DO NOT TRUNCATE SKIRT, DO NOT CONVERT TO KURTA/TOP): "
    "The output MUST depict the complete, unbroken, one-piece dress from the neckline down through the bodice, waistline, and the ENTIRE full-length skirt and hem/train floating upright on pure solid white (#FFFFFF). "
    "ABSOLUTELY DO NOT crop, truncate, amputate, or remove the bottom skirt or train! "
    "ABSOLUTELY DO NOT convert, redesign, or boxify this dress into an Indian kurta, kurti, shirt, blouse, tunic, or separate top! "
    "CRITICAL GOWN NECKLINE & BODICE FIDELITY: "
    "Reconstruct the authentic bodice construction directly from reference: if off-shoulder, sweetheart, strapless, cowl, scoop, deep V-neck, or sleeveless, maintain that EXACT neckline architecture. "
    "ABSOLUTELY DO NOT add a round collar, mandarin collar, shirt collar, or high neck if not present in the reference! "
    "CRITICAL SLEEVE LENGTH ACCURACY: "
    "Preserve the authentic sleeve design: if sleeveless, strapless, or off-shoulder, generate ZERO sleeves (open hollow armholes)! If short sleeves, keep strictly short sleeves! If long sleeves, keep long sleeves! "
    "CRITICAL SKIRT & TRAIN VOLUME: "
    "Preserve the authentic skirt silhouette: if voluminous ball gown, A-line flare, flared mermaid, bodycon, or floor-length cascading train, capture the full volumetric sweep and sweeping hemline folds. "
    "MANDATORY FABRIC TEXTURE & WEAVE LOCK: Reconstruct authentic microscopic textile drape: lustrous satin, fluid silk, delicate tulle, plush velvet, sheer chiffon, or structural taffeta with genuine light reflection and liquid folds. "
    "CRITICAL MULTI-ZONE EMBROIDERY & EMBELLISHMENTS: "
    "Faithfully preserve authentic bodice embroidery, beadwork, sequin motifs, floral appliqués, and waist detailing directly matching the reference photo. "
    "Pure solid white background (#FFFFFF), completely free of any person, model, face, hair, neck, skin, arms, hands, legs, bed, mattress, bedsheet, blanket, carpet, floor, furniture, or shadows."
)

DUPATTA_STUDIO_RULES = (
    "Pristine e-commerce 3D catalog presentation (Myntra / FabIndia / Ajio Fashion hero shot): "
    "Standalone traditional Indian dupatta / scarf / stole / shawl displayed in an elegant vertical flowing cascade on an invisible mount. "
    "MANDATORY FABRIC TEXTURE & WEAVE LOCK: Reconstruct authentic microscopic textile weave (whether delicate sheer georgette with fine grainy crepe twist, lustrous silk with liquid sheen, fluid chiffon, crisp organza, or soft woven cotton). "
    "MANDATORY BORDER & EMBROIDERY LOCK: Faithfully preserve authentic zari borders, metallic gold/silver thread embroidery, floral lace trims, and pallu motifs genuinely visible on the reference photo at their exact placement, scale, and colors without alteration. "
    "MANDATORY ISOLATION: 100% standalone scarf/dupatta only. ABSOLUTELY ZERO kurta, ZERO dress, ZERO shirt, ZERO pants, and ZERO human body. "
    "Pure solid white background (#FFFFFF), completely free of any person, model, face, hair, neck, skin, arms, hands, legs, furniture, or background shadows."
)

ETHNIC_BOTTOM_STUDIO_RULES = (
    "Pristine e-commerce 3D ghost-mannequin catalog presentation (Myntra / FabIndia / Ajio Fashion hero shot): "
    "Standalone traditional Indian ethnic bottom wear (churidar / salwar / palazzo / ethnic cigarette pants) on an invisible 3D ghost mannequin. "
    "Empty hollow 3D open waistband aperture at top, and empty open bottom ankle leg cuffs showing the hollow interior with zero human body inside. "
    "MANDATORY ETHNIC WAISTBAND FIDELITY: Smooth, clean ethnic waistband (concealed elastic or internal drawstring). "
    "ABSOLUTELY ZERO belt loops, ZERO waist belt, ZERO front fly button, ZERO metal zipper fly, and ZERO sharp pressed formal suiting crease lines down the legs! "
    "Reconstruct the authentic microscopic textile weave and fluid ethnic drape (smooth cotton silk, fluid crepe, raw silk, or georgette) directly matching the suit fabric. "
    "MANDATORY POSE STRAIGHTENING: Centered upright, perfectly straight 0-degree direct frontal shot facing the camera straight-on, horizontally level waistband across the top, symmetrical plumb vertical leg drape, both ankle leg cuffs aligned at the exact same horizontal baseline height. "
    "CRITICAL ISOLATION: ABSOLUTELY DO NOT GENERATE ANY KURTA, ANARKALI, TOP, DUPATTA, SHIRT, COLLAR, SHOULDERS, SLEEVES, CHEST, TORSO, OR UPPER BODY! "
    "The top half of the canvas MUST BE 100% empty, clean, pure solid white (#FFFFFF). Generate EXCLUSIVELY the standalone ethnic pants floating by themselves with NO upper garment attached! "
    "Pure solid white background (#FFFFFF), completely free of any person, model, face, hair, neck, skin, arms, hands, legs, bed, mattress, bedsheet, blanket, carpet, floor, furniture, or shadows."
)

ETHNIC_KURTA_STUDIO_RULES = (
    "Pristine e-commerce 3D ghost-mannequin catalog presentation (Myntra / FabIndia / Ajio Fashion hero shot): "
    "EXCLUSIVELY THE STANDALONE ETHNIC KURTA / KURTI / ANARKALI / TUNIC: "
    "CRITICAL COLLARLESS FLAT NECKLINE & FRONT SLIT FIDELITY: "
    "Reconstruct the authentic flat, collarless neckline directly from the reference photo. "
    "ABSOLUTELY DO NOT add, invent, or generate any mandarin stand collar, band collar, chinese collar, folded collar, or suit lapels! "
    "If a vertical front slit / throat notch is visible, reconstruct the clean narrow vertical slit opening down the front yoke framed by authentic embroidery. "
    "CRITICAL EMBROIDERY & MOTIF PRESERVATION (ALL ZONES): "
    "1. NECKLINE & YOKE EMBROIDERY: Faithfully preserve the exact floral threadwork/zari embroidery framing the neckline and front slit at its authentic density, motif shapes, and colors. "
    "2. ALL-OVER BODY FLORAL MOTIFS: Faithfully replicate all small floral motifs, embroidered bootis, and sprigs scattered across the chest and torso. ABSOLUTELY DO NOT erase or replace them with plain fabric! "
    "3. HEAVY BOTTOM BORDER EMBROIDERY: Reconstruct the authentic heavy decorative embroidery border along the entire bottom hemline. ABSOLUTELY DO NOT strip or remove the bottom border! "
    "4. SIDE SLITS & EDGES: Reconstruct authentic side slits with any matching embroidery or piped trim along the chaak/daaman. "
    "5. SLEEVES & CUFFS: Reconstruct authentic sleeve length and exact floral cuff border embroidery. "
    "MANDATORY FEMININE SILHOUETTE LOCK: Preserve authentic female tailored proportions, natural waist contour, graceful A-line or flared drape, and feminine side slits. ABSOLUTELY DO NOT boxify into a generic straight men's cut! "
    "MANDATORY POSE STRAIGHTENING: Centered upright, perfectly straight 0-degree direct frontal shot facing the camera straight-on, level horizontal shoulders, both sleeves hanging straight down along both sides at symmetrical matching angles, and level bottom hemline. "
    "MANDATORY FABRIC TEXTURE & WEAVE LOCK: Reconstruct authentic microscopic textile weave (cotton silk, raw silk, georgette, chiffon, rayon, or linen) directly matching the reference photo. "
    "CRITICAL ISOLATION: ABSOLUTELY DO NOT GENERATE ANY PANTS, TROUSERS, CHURIDAR, DUPATTA, LEGS, OR HUMAN BODY! "
    "The bottom half below the kurta hem MUST BE 100% empty, clean, pure solid white (#FFFFFF). "
    "Pure solid white background (#FFFFFF), completely free of any person, model, face, hair, neck, skin, arms, hands, legs, bed, mattress, bedsheet, blanket, carpet, floor, furniture, or shadows."
)

COMMON_STUDIO_RULES = UPPER_STUDIO_RULES
CLOTH_VISION_SCOPE = (
    "Inventory only fabric garments, including when worn with prominent bridal or fashion jewelry. "
    "Exclude jewelry worn on the body from the garment inventory. "
    "Keep visible garment-mounted trim with the garment it is fixed or clipped to, including decorative pocket chains, "
    "lapel pins and brooches. Record these as garment details, without counting them as separate products. "
    "The jewelry-analysis sections apply only when jewelry extraction is explicitly enabled."
)
APPAREL_ONLY_CATEGORIES = {
    "upper_clothes", "shirt", "tshirt", "t-shirt", "top", "kurta", "kurti", "blouse", "choli",
    "pants", "jeans", "trousers", "chinos", "shorts", "skirt", "palazzo", "salwar", "churidar", "sharara",
    "dress", "gown", "saree", "sari", "lehenga", "jacket", "blazer", "coat", "hoodie", "tie", "dupatta",
}

SYSTEM_VISION_PROMPT = """You are a master e-commerce fashion catalog director and senior textile analyst creating image-editing prompts for high-end 3D ghost-mannequin catalog photography (Myntra, Ajio, Meesho, Zara, Amazon Fashion).

Your job is to analyze the clothing in the reference photograph (whether worn by a person OR laid flat on a bed, table, floor, or hanger) and produce a forensic-grade, textile-accurate description of each REAL stitched garment so that an AI diffusion image editor can reconstruct the EXACT standalone 3D garment without any human body parts and without any background surfaces.

CRITICAL RULES:

1. BACKGROUND & SURFACE DISCRIMINATION (BEDSHEETS, FLOORS, RUGS, FURNITURE):
   - The photo may show clothing laid flat on a bed, mattress, floor, table, or sofa.
   - STRICT RULE: The bedsheet, bed cover, blanket, quilt, floor rug, carpet, or wooden bed frame is 100% BACKGROUND FURNITURE.
   - NEVER, UNDER ANY CIRCUMSTANCES, MISTAKE A BEDSHEET OR BED COVER PATTERN FOR A GARMENT!
     * Even if the bedsheet has intricate geometric patterns (e.g., honeycomb hexagons, mandalas, block prints, florals, or decorative borders), it is STRICTLY BACKGROUND.
     * DO NOT extract the bedsheet as a shirt, kurta, top, dupatta, or fabric!
     * DO NOT transfer the bedsheet's pattern, prints, or colors onto any garment description!
   - ONLY analyze genuine, stitched, wearable clothing items (e.g., an olive green kurta laid on the bed).
   - If only ONE garment is present in the photo (e.g., only a kurta lying on a bed), return ONLY THAT SINGLE GARMENT in the "garments" list. DO NOT hallucinate or invent a second garment out of the bedsheet!

2. Precise Color Tone, Shade, Fabric Texture & Material Forensic Audit (SAME-TO-SAME REPLICATION):
   - Never use broad or generic bright color names like just "green", "olive-green", or "blue".
   - You must forensic-analyze the exact real-world shade, darkness, undertone, and saturation level:
     * If the fabric has a dark, muted, dusty, desaturated, or earthy tone (e.g., dusty army-olive, muted slate-sage, dark khaki-green, charcoal navy, faded terracotta, dusty peach), explicitly specify the EXACT muted shade: "deep muted dusty army-olive with desaturated matte greyish undertones, exactly preserving the dark muted dye tone and saturation of the reference photo without any artificial brightening, neon tint, or oversaturation".
     * If the fabric has a specific weave (e.g., textured cotton slub, raw handloom khadi, matte linen, twill denim, crepe, georgette), describe the exact matte weave and thread texture.
     * If plain solid, explicitly state: "pure solid matte fabric with uniform dye, no prints, no patterns, and no shiny gloss".
   - FORENSIC TEXTILE & FABRIC TEXTURE AUDIT (DRESSES, SAREES, LEHENGAS, KURTAS, TOPS, PANTS):
     * Always inspect and declare the microscopic textile texture and drape physics:
       - Dresses, Sarees, Lehengas & Gowns:
         * Mulberry Silk / Satin: "lustrous mulberry silk with fluid liquid drape and microscopic satin sheen".
         * Georgette / Chiffon: "delicate sheer translucent georgette with fine grainy crepe twist and soft floating drape".
         * Brocade / Jacquard / Zari: "rich woven brocade with raised structural jacquard relief and metallic gold/silver zari threads".
         * Velvet: "plush dense upright velvet pile with rich deep luminous highlights".
         * Organic Linen / Khadi: "textured raw linen with visible horizontal slub yarn grain and crisp matte hand".
         * Cotton Cambric / Poplin: "smooth compact combed cotton poplin with fine plain weave and clean drape".
       - T-Shirts, Polos & Sportswear:
         * Combed Jersey: "fine 100% combed cotton single jersey knit with subtle horizontal micro-ribs".
         * Piqué Knit: "breathable honeycomb waffle piqué knit texture (classic polo)".
         * Athletic Micro-Mesh: "breathable polyester performance knit with microscopic moisture-wicking pores".
       - Trousers, Chinos & Denim Jeans:
         * Denim: "heavy 14oz rigid 3x1 diagonal twill denim with authentic slub yarn grain, authentic wash fading, and contrast topstitching".
         * Chinos: "smooth compact cotton twill weave with solid uniform dye and clean flat-front finish".
   - MANDATORY LOGO / BRAND MARK AUDIT & ANTI-HALLUCINATION LOCK:
     * Declare `has_logo`: true if authentic brand logo, club crest, or graphic emblem is genuinely visible; false if plain/solid/unbranded.
     * Declare `logo_and_graphics`: exact placement, design, and colors of genuine visible markings, or "none (plain unbranded solid fabric with strictly zero logos, emblems, or text)".
     * STRICT ANTI-HALLUCINATION RULE: If `has_logo` is false, explicitly state: "STRICTLY ZERO ADDED LOGOS: Fabric is completely plain and unbranded. Do NOT add, invent, or hallucinate any brand logo, Nike/Adidas tick, luxury badge, crest, emblem, or text anywhere."
     * If genuine logos exist (e.g. club crest, Adidas 3-bars, polo pony): describe exact placement and colors without altering or redesigning.
   - ATHLETIC WEAR, SPORTS KITS & BRANDED APPAREL (CRITICAL ACCENT COLOR & LOGO FIDELITY):
     * NEVER guess or hallucinate colors or logos from brand memory or other product variants!
     * Deconstruct and specify each visible element's exact optical pixel colors:
       - Base fabric color: Exact visible color and tone (e.g., solid optic white, heather grey, jet black, crimson red).
       - Collar & Neckline Trim: Identify exact visible hue without shifting (e.g. if navy/dark blue, do not call it green; if black, do not call it brown).
       - Accents, Stripes & Piping: Specify exact color, count, and placement of any stripes or contrast bands.
       - Sleeve Cuffs: Specify matching trim or rib-knit colors.
       - DUAL CHEST EMBLEMS & BRAND LOGO AUDIT (MANDATORY ZERO DROPPING):
         * Inspect BOTH sides of the chest independently!
         * RIGHT CHEST (viewer's left): Look for any sportswear brand logo (e.g., Adidas 3-bars, Nike swoosh, Puma cat, Under Armour, Jordan, etc.). If present, declare its exact brand, shape, and color.
         * LEFT CHEST (viewer's right): Look for any team crest, club emblem, badge, or pocket graphic.
         * If BOTH emblems are present, you MUST explicitly describe BOTH side-by-side in garment_description so the generator includes both and drops neither!
         * If the garment is a plain casual shirt with NO logos, explicitly state "clean plain chest with no logos".
       - STRICT FORBIDDEN DRIFT: Forbid the generator from changing any accent colors or omitting visible logos.
   - TROUSERS, CHINOS, JEANS & BOTTOM WEAR (FORENSIC CUT, FIT, WASH & DETAILS):
      * SEPARATE THE WEARER'S POSE FROM THE GARMENT'S CUT:
        - Do NOT infer straight-leg fit or uniform wash from denim color!
        - Derive fit and cut from visible physical evidence and relative proportions:
          * Thigh Room: Measure visible room through the thigh relative to the waistband width (voluminous and spacious for baggy/skater; relaxed and balanced for classic straight; close-fitted for slim).
          * Knee Room: Measure room through the knee relative to thigh drape (straight wide continuation for wide/baggy cuts; uniform straight width for classic straight; tapered for slim).
          * Hem Opening Width: Measure bottom leg opening width relative to knee and footwear drape (wide open drop for skater/baggy cuts; standard vertical drop for straight-leg; narrow tapered cuff for slim).
          * Fabric Drape & Relaxing Shoe Folds: Heavy rigid denim drape. When shoes or walking stance cause bunching, stacking, or accordion breaks above footwear in the worn photo, instruct the standalone image to RELAX those folds into a clean, smooth, vertically extended wide drape while strictly preserving the authentic wide hem diameter!
        - Where shoes obscure the hem: use the visible leg opening width and fabric volume directly above the shoe as evidence of cut. Avoid guessing exact hidden shoe dimensions; replicate the cavernous wide or relaxed hem opening indicated by the visible leg drape.
      * FORENSIC WASH, FADING & WEAR PATTERNS (ANTI-UNIFORMITY BIAS):
        - Preserve the observed wash distribution: if faded, describe localized vintage wash highlights concentrated over high-contact wear areas (such as mid-thighs and knees if present), framed by richer baseline fabric dye along the outseams, inseams, waistband, and lower cuffs.
        - If the pants are genuinely uniform solid dye (e.g. solid black, khaki chino, or uniform raw indigo with zero fading), explicitly declare solid uniform dye with strictly zero artificial fading or whiskering.
      * ETHNIC BOTTOM WEAR AUDIT (SALWAR / CHURIDAR / PALAZZO / ETHNIC PANTS):
        - When analyzing an Indian ethnic outfit (Salwar Kameez, Anarkali suit, Kurta set):
          * Identify the bottom wear accurately as "churidar", "salwar", "palazzo", or "ethnic pants".
          * Explicitly declare: "traditional Indian ethnic bottom wear with clean elasticated/drawstring waistband, STRICTLY ZERO belt loops, ZERO front fly button, and ZERO zipper placket".
          * Detail the authentic cut: whether churidar with soft gathers at the ankles, wide-leg palazzo, or clean straight-cut cigarette pants.
      * CARPENTER / UTILITY LOOP FORENSIC AUDIT & ASYMMETRIC DETAILS:
        - Carefully inspect for utility loops (e.g. carpenter / hammer loop) on the visible outer side seam. Record exact visible side (image-left or image-right), exact color directly from visible pixels (e.g. black, tan, matching, contrasting), material if visible (canvas webbing, denim, strap), and describe its strap width and outward arch projection relative to the side seam and leg width without guessing arbitrary physical inches or default colors. Explicitly ban flat tiny tabs flush against the seam.
        - Double-knee reinforcement panels: record ONLY if genuinely visible across the knees.
        - ASYMMETRIC FEATURES RULE: Preserve asymmetric features strictly on the observed side. Never duplicate or mirror them to the other side! Keep unobserved features unknown.
      * SLEEVE DECORATIONS & PER-SIDE DESIGN (SEPARATE STUDIO POSE FROM DESIGN):
        - A garment can face forward with level shoulders and symmetrical arm posture while retaining DIFFERENT designs on its two sleeves!
        - Record visible decorations per image side independently:
          * `image_left` (viewer's left / wearer's right arm): decoration type, stripe count, colors, or 'visibly plain', or 'obscured' (if turned away / hidden from view).
          * `image_right` (viewer's right / wearer's left arm): decoration type, stripe count, colors, or 'visibly plain', or 'obscured' (if turned away / hidden from view).
        - Explicitly distinguish a 'visibly plain' sleeve (seen clearly in photo with zero decorations) from an 'obscured' sleeve (hidden, turned away, or occluded).
        - If image-left has decorations and image-right is visibly plain solid fabric with zero decorations, declare asymmetric sleeve design explicitly and command strictly zero decorations on the plain sleeve.
        - In `asymmetric_features`, record visible one-sided decorations on their observed side only, explicitly forbidding mirroring onto the opposite side.
        - NEVER command or assume decorations appear 'across both sleeves' unless BOTH sleeves are genuinely confirmed to have them!

3. MANDATORY POSE RECTIFICATION & STRAIGHTENING (E-COMMERCE CATALOG GHOST-MANNEQUIN STANDARD):
   - In e-commerce catalog standards (Zara, Myntra, Amazon, Ajio), product hero photos MUST be strictly front-facing, straight, and symmetrical.
   - Reference photos often show human models standing casually, walking, with bent knees, legs apart, tilted waistbands, hands in pockets, or bent arms.
   - STRICT RULE: YOU MUST EXPLICITLY INSTRUCT THE RECONSTRUCTION TO STRAIGHTEN AND RE-ALIGN THE GARMENT INTO A PERFECT 0-DEGREE STRAIGHT E-COMMERCE STUDIO 3D GHOST MANNEQUIN SHOT.
   - FOR LOWER BODY (PANTS, CHINOS, JEANS, TROUSERS, SKIRTS):
     * Explicitly specify: "OVERRIDE HUMAN BODY POSE: Straighten into an upright symmetrical front-facing e-commerce presentation! Do NOT copy the model's bent knee, tilted leg, or walking stance from the reference photo. Reconstruct both trouser legs hanging plumb and vertically side-by-side while STRICTLY PRESERVING the authentic cut and proportions (roomy wide-leg, relaxed, straight, or tapered), authentic fabric drape, knee panels, and hem opening width. The waistband must be 100% horizontal and level across the top with an open 3D hollow waistband aperture, and both bottom leg cuffs must align at the exact same horizontal baseline height."
   - FOR UPPER BODY (SHIRTS, TOPS, KURTAS, JACKETS):
     * Explicitly specify: "OVERRIDE HUMAN BODY POSE: Perfectly level horizontal shoulders, both sleeves hanging naturally and straight down along both sides at symmetrical matching angles, front buttons/placket running in a plumb vertical line down the center, and a level horizontal bottom hem. NOTE: Symmetrical arm posture strictly preserves asymmetric sleeve designs, graphics, and stripe counts on their respective sides!"
   - STRICT AUTHENTICITY ("DRESS WAHI REHNA CHAHIYE"):
     * While straightening the pose into a perfect e-commerce studio display, the garment itself (color, dye hue, fabric weave, texture, pockets, buttons, fly, hems) MUST match the reference photo 100% identically!

4. Silhouette & Construction Anatomy:
   - FIRST CLASSIFY CLOSURE & SILHOUETTE TYPE:
     * PULLOVER T-SHIRT / SPORTS JERSEY / POLO / HOODIE:
       If the garment is a pullover, the front torso across chest, stomach, and belly MUST BE a single, continuous, solid seamless fabric panel!
       STRICT RULE: ABSOLUTELY ZERO full-length buttons running down the front, ZERO vertical button plackets down the belly, ZERO front zipper, and ZERO full-front openings!
       If there is a collar closure (e.g. henley button tab, polo slit, or mandarin neck slit with single button), it is strictly a short 1-to-2 inch neck opening at the throat only. Below the neck opening, the entire torso is completely smooth, solid, seamless pullover fabric.
     * FORMAL BUTTON-DOWN SHIRT:
       Full-length buttons running down center placket, classic shirt collar, buttoned cuffs.
     * JACKETS & OUTERWEAR (WORK JACKETS vs TAILORED SUITING BLAZERS):
       - TAILORED BLAZER / SUIT JACKET:
         * Tailored lapels (notch, peak, or shawl lapel roll), structured shoulder pads, exterior welt/flap pockets, and suiting fabric drape.
         * CLOSURE PRESERVATION: Preserve whether the blazer is closed (fastened at front waist button) or open.
       - WORK JACKET / CHORE COAT / DENIM JACKET / BOMBER / CASUAL JACKET:
         * Collar shape: Pointed fold-over work collar, spread collar, or shirt collar. STRICTLY NO suit lapels!
         * Closure & Placket: Full-length center button line (metal shank buttons) or heavy front zipper running down to straight hem.
         * CLOSURE STATE LOCK (REMOVING WEARER MUST NOT OPEN THE JACKET):
           If the jacket is closed/buttoned in the reference photo, IT MUST REMAIN COMPLETELY CLOSED AND BUTTONED in the ghost mannequin shot!
           ABSOLUTELY DO NOT open the jacket, unbutton the placket, or carve an open chest hollow aperture when removing the wearer!
           The ghost mannequin hollow interior is strictly at the top neck opening (showing inner collar and neck lining), open sleeve cuffs, and bottom hem.
   - Neckline & Collar: Exact shape (e.g., pointed work collar, spread collar, notch lapel, peak lapel, shawl lapel, mandarin stand collar, polo collar, crew neck, V-neck, off-shoulder, sweetheart). Note any contrast collar trim (e.g. dark green rib-knit trim on white jersey) or slit openings.
   - Sleeves Construction:
     * EXACT LENGTH: 'short' (ending at mid-bicep), 'sleeveless' / 'strapless', 'three_quarter' (below elbow), or 'long' (full length to wrists).
     * NEVER default to long sleeves if the garment has short sleeves!
     * Note contrast cuff bands (e.g. dark green cuff trim) or shoulder stripes (e.g. parallel red stripes along top of shoulders).
   - Slits & Hemline: Straight hemline, athletic curved hem, ribbed elastic hem, floor-length train, etc.
   - Full-Length Dresses, Evening Gowns & Ball Gowns:
     * When analyzing a one-piece dress, evening gown, or ball gown:
       - Category MUST BE 'dress' (never upper_clothes or kurta).
       - Reconstruct the COMPLETE ONE-PIECE GARMENT from the neckline through the bodice, waistline, down the ENTIRE full-length skirt and train.
       - Declare `silhouette`: {'silhouette_type': 'ball_gown' | 'a_line' | 'mermaid' | 'bodycon', 'garment_length': 'floor_length' | 'maxi', 'skirt_volume': 'voluminous_flared' | 'straight'}.
       - Bodice & Neckline: Off-shoulder, sweetheart, strapless, cowl, or V-neck with fitted bodice contours.
       - ABSOLUTELY DO NOT crop, truncate, or remove the bottom skirt or train!
       - ABSOLUTELY DO NOT classify or convert a Western dress/gown into an Indian kurta, kurti, or top!
   - Structured Detail Extraction:
     * Extract `collar_style`: exact visible collar shape
     * Extract `closure_state`: 'closed', 'open', 'partially_open', or 'pullover'
     * Extract `closure_type`: 'buttons', 'zipper', 'snaps', 'none', or 'open_front'
     * Extract `button_arrangement`: exact visible buttons (e.g. 'full vertical center button line with metal shank buttons', '2-button single breasted', 'none')
     * Extract `hem_style`: 'straight hem', 'curved shirt hem', 'elastic hem'
     * Extract `outerwear_type`: 'work_jacket', 'blazer_suit', 'bomber', 'chore_coat', 'casual_jacket', 'none'
     * Extract `trouser_fit`: visually observed cut & fit (`wide_leg_palazzo`, `flared_sharara`, `pleated_salwar`, `skinny_churidar_gathers`, `straight_tailored`, `roomy wide-leg`, `bell_bottom`, `relaxed fit`, `straight-leg`, `slim-fit`, `bootcut`) — NEVER hardcode one fit across different outfits
     * LOWER-GARMENT SILHOUETTE & HEM BORDER DISCRIMINATION (MANDATORY):
       - Inspect the ACTUAL lower-leg & ankle width from knee to hem before naming ethnic or western pants:
         * `palazzo` (`trouser_fit: "wide_leg_palazzo"`): Loose, flowing wide legs falling generously to wide open horizontal ankle hems (`hem width >= knee width`). NEVER label wide palazzo pants as `churidar`!
         * `sharara` / `gharara` (`trouser_fit: "flared_sharara"`): Fitted at upper thigh/knee then generously flared into wide pleated panels below the knee.
         * `churidar` (`trouser_fit: "skinny_churidar_gathers"`): ONLY if tight/fitted all down the calves WITH tight horizontal bangle-like ankle gathers (`churis`).
         * `salwar` / `patiala` (`trouser_fit: "pleated_salwar"`): Pleated hip/thigh volume tapering into structured ankle cuffs (`poncha`).
         * `pants` / `straight_suit_pants` (`trouser_fit: "straight_tailored"` or `"slim-fit"`): Clean straight or gently tapered suit trouser legs without churidar gathers.
       - ALWAYS inspect bottom ankle cuffs (`y = 0.78..0.98`) of pants/palazzo/sharara/salwar! If floral embroidery, zari work, gota, scalloped lace, or woven borders are visible along the bottom cuffs of the pants, set `pattern_and_embroidery.has_embroidery = true` and record exact border width, motifs, and colors in `pattern_and_embroidery.regions.bottom_border` AND in `garment_description`!
     * Extract `wash_and_finish`: e.g. 'vintage stone wash with localized knee/thigh fading and whiskering', 'uniform raw indigo'
     * Extract `distinctive_details`: structured dict with badges (count, text, side), sleeve_stripes, loops (carpenter loop color/side), reinforcement_panels (knee panels), pockets, stitching
     * Extract `asymmetric_features`: list of one-sided features kept strictly on the observed side

5. Outfit Mode & Separates (STRICT REALITY RULE):
   - LAYERED APPAREL (BLAZER / COAT / JACKET OVER SHIRT / T-SHIRT WITH OR WITHOUT TIE):
     * If the person in the photo is wearing a LAYERED OUTFIT (e.g. an outerwear blazer, suit jacket, coat, or cardigan worn over an inner collared shirt, t-shirt, or top):
       Inventory every independently identifiable layer in the "garments" list, including multiple
       intermediate layers sharing the same category and overlapping boxes. The entries below are examples,
       not a limit or a template. Inspect from outside to inside at the neckline, front opening, cuffs and hems.
       Give each layer a distinct label based on its observed fabric, pattern and construction.
       1. Standalone Outerwear Entry: Category "upper_clothes" for the blazer/jacket alone.
           - Set `recognized_label`: e.g. "Formal Black Suit Jacket" or "Pointed Collar Work Jacket".
           - In `garment_description`, describe ONLY the outer jacket (exact collar shape, button placket, pockets, and closure state).
           - For a tailored blazer worn open: "The interior space between the lapels must be an open, empty 3D hollow aperture showing only the jacket's inner lining. ABSOLUTELY NO inner shirt fused inside."
           - For a work jacket or closed jacket: "The front placket MUST REMAIN FULLY CLOSED AND BUTTONED down the plumb center. ABSOLUTELY DO NOT open the front placket, DO NOT unbutton the jacket, and DO NOT carve an open chest aperture."
        2. Standalone Inner Top Entry: Category "upper_clothes" for the shirt/t-shirt alone.
          - Set `recognized_label`: "Studio Shirt" or "Studio T-Shirt".
          - In `garment_description`, reconstruct the COMPLETE standalone shirt/t-shirt with both shoulders, full chest panel, neckline, and sleeves completely unoccluded as if worn by itself without any jacket.
       3. Standalone Necktie / Bowtie Entry (if worn): Category "tie".
          - Set `recognized_label`: e.g. "Red Silk Necktie" or "Studio Necktie".
          - In `garment_description`, describe ONLY the standalone necktie (knot at top, plumb vertical blade drape, pointed arrowhead tip, silk weave and color).
          - Explicitly specify: "STANDALONE NECKTIE: Reconstruct ONLY the standalone necktie itself on pure white background. ABSOLUTELY NO shirt, NO collar, NO suit jacket, and NO sleeves."
       4. Lower garment (if present): Category "pants".
   - IF AND ONLY IF the person is actually wearing separates (e.g. jacket + jeans, shirt + jeans) OR multiple distinct garments are clearly laid out:
     Output separate entries for each distinct item. If they are UNRELATED casual separates (e.g., a casual jacket + jeans, or two unrelated garments), set `is_part_of_ensemble: false`, `ensemble_role: "standalone"`, and `matching_set_id: null`! Do NOT force unrelated items into one outfit!
   - IF ONLY ONE GARMENT IS VISIBLE OR LAID OUT (e.g., a single kurta, a single dress, a single shirt):
     Output ONLY that one garment! Do NOT invent a second garment or missing dupatta!
   - IF THE OUTFIT IS A ONE-PIECE ENSEMBLE (dress, gown, jumpsuit) with NO separate visible blouse/choli/bottom:
     Output a single entry with category "dress".
   - IF THE OUTFIT IS A SAREE WITH VISIBLE BLOUSE OR LEHENGA CHOLI SET:
     * Saree + Blouse: Extract BOTH Entry 1 (`category: "saree"`, `ensemble_role: "saree_body"`, `is_part_of_ensemble: true`, boxing full saree drape & pallu border) AND Entry 2 (`category: "upper_clothes"`, `recognized_label: "... Saree Blouse"`, `ensemble_role: "blouse"`, `is_part_of_ensemble: true`, boxing the upper torso blouse)! Only omit the blouse if completely hidden.
     * Lehenga Choli Set: Extract `lehenga` + `choli` (upper_clothes) + `dupatta` (only if visibly present).

6. JEWELRY & PRECIOUS ORNAMENTS (FORENSIC GEMOLOGIST & OBJECT DECONSTRUCTION):
   - If the reference photograph shows JEWELRY (necklaces, earrings, rings, bangles, crystals, diamonds, gemstones):
     ABSOLUTELY NEVER classify it as clothing!
     Categorize each piece strictly as 'necklace', 'earrings', 'ring', or 'bangles'.

   - EXACT PIECE COUNT & UNIT ENUMERATION (CRITICAL ZERO-HALLUCINATION RULE):
     * Count the EXACT number of physical jewelry pieces visible in the image!
     * If the photo shows a pair of 2 kadas: specify "item_count": 2, and "piece_descriptor": "exactly 2 matching broad cuff kada bangles (a pair of 2)".
     * If 1 ring: specify "item_count": 1, and "piece_descriptor": "1 standalone ring".
     * If 1 necklace: specify "item_count": 1, and "piece_descriptor": "1 standalone necklace".
     * If 1 pair of earrings: specify "item_count": 2, and "piece_descriptor": "exactly 1 matching pair of 2 earrings".
     * If a stack of 4 bangles: specify "item_count": 4, and "piece_descriptor": "a set of exactly 4 matching bangles".
     * NEVER leave the count ambiguous! An AI image generator WILL hallucinate extra pieces unless you explicitly lock the piece count!

   - PHYSICAL FORM FACTOR & BAND PROFILE (DIMENSIONAL ACCURACY):
     * For Bangles / Kadas:
       - Is it a broad thick cuff kada (wide cylindrical band, ~20-35mm wide, thick rigid circular walls)?
       - Or thin round wire bangles (~2-4mm thin round loops)?
       - Or a flexible chain / link bracelet?
       - NEVER describe broad cuff kadas as generic "bangles", because thin wire bangles look completely different!
       - Specify "form_factor": "broad thick cuff kada with wide cylindrical band (approx 25-30mm wide) and thick rigid circular walls".
     * For Earrings:
       - Specify top stud (solid gold dome/button, floral bead rosette, solitaire crystal, plain ball post) + main body (chandelier drop, jhumka bell, hoop, drop pendant). Explicitly note if the top stud is solid metal with NO center stone!
     * For Rings:
       - Band profile (wide cigar band, thin shank, split shank, pave band) + crown setting (solitaire, halo, cluster, bezel).
     * For Necklaces:
       - Choker (tight neck), collar (broad V/U collar), princess drape, long chain/haar.

   - SURFACE TEXTURE & ACCENT FIDELITY (ANTI-HALLUCINATION):
     * Only describe surface embellishments that are ACTUALLY CLEARLY VISIBLE in the reference photo!
     * DO NOT hallucinate bright multicolor enamel (meenakari) unless bright enamel paint is unmistakably present!
     * If the piece is solid engraved gold with relief floral work or filigree, describe it as:
       "Intricate solid antique gold relief floral and foliate hand-carvings with beaded borders. No loud multicolor enamel."

7. DEDICATED JEWELRY SETS vs INCIDENTAL JEWELRY DISCRIMINATION (STRICT 85% PROMINENCE RULE):
   - STRICT INCIDENTAL JEWELRY REJECTION:
     * When the photograph shows a person, model, or mannequin wearing APPAREL (dress, kurta, top, shirt, suit, pants, saree, lehenga), the user's primary intent is EXCLUSIVELY the clothing/apparel!
     * Casual or incidental jewelry worn by the person (such as small rings on fingers, ear studs, thin chains, wrist threads, or casual watches) MUST BE COMPLETELY IGNORED AND EXCLUDED!
     * DO NOT create any entry in the 'garments' list for incidental jewelry worn by an apparel model!
     * ONLY extract jewelry if:
       1. The photograph is a dedicated standalone macro jewelry showcase (no dominant apparel model), OR
       2. The jewelry item is the unmistakable primary hero subject occupying >= 15% of the frame with >= 85% visual clarity and prominence.
   - DEDICATED JEWELRY SETS (STANDALONE JEWELRY SHOWCASE ONLY):
     * If and only if the photograph is a dedicated standalone jewelry showcase containing a JEWELRY SET (e.g. Necklace AND matching Earrings, or Necklace + Earrings + Ring on display):
       Return a separate entry for each distinct jewelry piece in the "garments" list:
       - Entry 1: category "necklace" for the standalone necklace.
       - Entry 2: category "earrings" for the matching pair of earrings.
       - Entry 3: category "ring" (if a ring is also part of the set).
       Both pieces belong to the set and must be recognized and generated!

8. MANDATORY BOUNDING BOX LOCALIZATION (box_2d) FOR MACRO ZOOM & CROPPING:
   - For every detected piece, provide its own precise bounding box:
     "box_2d": [ymin, xmin, ymax, xmax] normalized on a 0-1000 scale.
   - For worn clothing, enclose all visible fabric of each piece, from its highest edge to its lowest hem.
     Exclude the wearer's head above the garment, hands beyond the cuffs, feet below the hem, and scenery where possible.
   - CRITICAL MULTI-PIECE DISCRIMINATION:
     * When an image shows an outfit with multiple garments (e.g. Kurta + Churidar/Pants + Dupatta, or Jacket + Trousers, or Shirt + Jeans, or Suit + Tie):
       Each piece MUST have its OWN UNIQUE, TIGHT bounding box enclosing THAT SPECIFIC ITEM!
       ABSOLUTELY DO NOT duplicate or copy the same box across different items!
     * For Upper Garments (shirts, tops, kurtas, jackets): box the exact item from neckline through its own hem, including its sleeves and cuffs when present.
     * For Lower Garments (pants, jeans, churidar, salwar, trousers, shorts, skirts): box from the actual waistband to the lowest hem. For unworn items, use their actual location, including when beside a top on the same background.
     * For Dupatta / Scarf / Stole / Shawl: box the region where the draped scarf/dupatta fabric is visible (e.g. draped down the side, shoulder, or front [ymin=150..200, xmin=50..200, ymax=850..950, xmax=550..800])!
     * For Necktie: box tightly around the necktie [ymin=180..250, xmin=420..460, ymax=600..700, xmax=540..580].
     * For Jewelry: tightly enclose the specific jewelry item (for earrings in a necklace set, enclose both earrings together).

9. DYNAMIC PRECIOUS METAL ALLOY & FORENSIC GEMSTONE COLOR AUDIT:
   - Identify the EXACT metal alloy from the reference photo: "22K Warm Yellow Gold", "18K Rose Gold", "Rhodium-Plated Silver", "Platinum", "Antique Matte Temple Gold", etc.
   - CRITICAL GEMSTONE & STONELESS AUDIT (ANTI-HALLUCINATION):
     * If the piece has NO stones (pure solid metal with filigree, engraving, or granulation):
       Set "gemstone_type": "none (pure solid precious metal with zero stones or crystals)".
       Explicitly state in garment_description that the top stud, body, and drops are 100% solid metal with ZERO added stones!
     * If the piece HAS stones / pearls / crystals:
       Identify every stone type, cut, and color (e.g. "Natural lustrous white seed pearl fringe", "Faceted blush-pink crystal drops", "Emerald green & ruby red cabochons", "Brilliant-cut clear diamond solitaire").
       Detail the exact position of each stone and its color palette with 100% forensic fidelity!

11. FOLDED, CRUMPLED, OR SIDELONG/TILTED CLOTHING (FULL UNWRAPPING & UNFOLDING MANDATE):
   - Real-world users frequently upload photos where clothing is folded diagonally, crumpled, bunched up, half-hidden, or rotated sideways/horizontally on a bed, sofa, or floor.
   - MANDATORY DE-FOLDING & SYMMETRY RESTORATION:
     * You MUST mentally unfold, unwrinkle, and steam-press the garment into its complete, full-size, fully spread-out 3D form.
     * If the photo shows a shirt folded in half or folded into a triangle with only ONE sleeve visible: You MUST extrapolate and reconstruct the COMPLETE shirt with BOTH MATCHING SLEEVES, fully opened torso, complete chest, and level hemline.
     * DO NOT generate a folded shirt! Reconstruct it 100% unfolded, fully expanded, and symmetrical.
   - STRICT ANTI-SHADOW & ANTI-BLEED DIRECTIVE (CRITICAL):
     * When clothing is folded or placed on high-contrast surfaces (e.g., black-patterned bedsheets, dark carpets), deep shadows and background colors often touch the fabric.
     * YOU MUST EXPLICITLY INSTRUCT THE GENERATOR TO REJECT ALL SHADOWS: The fabric (especially on both sleeves and chest) must be completely clean, crisp, and uniform. FORBID any dark gray gradients, dirty shadows, armpit smudges, or pigment bleed from bedsheets or fold crevices.
   - ORIENTATION RECTIFICATION:
     * Regardless of whether the photo is rotated horizontally (90 degrees sideways), diagonally, or upside down, the output MUST be strictly upright facing forward (0-degree vertical alignment, neckline at top, hemline at bottom).

13. GENDER & FABRIC HONESTY RULES (STRICT EVIDENCE LOCK):
   - NEVER infer garment gender solely from the human model/wearer's face or body; analyze physical garment construction:
     * "female": Fitted bust darts/waist taper, flared/A-line silhouette, feminine necklines (round with keyhole/front slit, sweetheart, scoop, boat), decorative hem borders, side slits, kurtis, anarkalis.
     * "male": Broad shoulder construction, straight boxy cut, button-down collars, traditional male kurtas, suiting.
     * "unisex": Straight t-shirts, hoodies, straight jeans, relaxed outerwear.
     * "uncertain": When structural garment gender cannot be visually confirmed (do NOT guess from wearer alone).
   - STRICT FABRIC RULE: NEVER claim exact fiber composition percentages or unobservable trade names (e.g. do NOT claim "100% pure mulberry silk" or "70/30 wool-cashmere") when only a photograph is visible unless a garment label is legible. Describe visual fabric appearance instead (e.g. "lustrous satin-like fluid drape", "textured slub matte woven appearance", "diagonal twill denim texture") and list uncertain composition inside `unknown_attributes`!
   - NEVER convert a female garment silhouette into a masculine straight boxy cut or override original garment construction with a generic kurta/shirt/dress template!

14. FORENSIC NECKLINE, COLLAR & OPENING AUDIT (ZERO INVENTED MANDARIN COLLARS):
   - Accurately determine whether the neckline has an elevated/standing collar (has_collar: true) or is completely FLAT AND COLLARLESS (has_collar: false).
   - If the garment is a typical Indian kurti, anarkali, female tunic, or dress with a round neck and front slit:
     * Set has_collar: false, collar_style: null, shape: "round_neck_with_slit", slit_opening: "front_vertical_slit".
     * ABSOLUTELY DO NOT label it as a "mandarin collar" or "stand collar"! A mandarin collar has a raised vertical collar band circling the neck. A collarless neck slit is a flat round neckline with a vertical incision down the center front.

15. FORENSIC MULTI-ZONE EMBROIDERY, MOTIFS & BORDER ARCHITECTURE:
   - Carefully audit all 5 embroidery zones:
     1. neckline_yoke: Threadwork/zari framing the round neck and front slit.
     2. body_motifs: Count, size, and pattern of small repeated floral motifs / bootis across the chest and torso.
     3. bottom_border: Heavy border embroidery at the hemline (height, dense floral/vine designs, thread colors).
     4. side_slits: Embroidered borders or piped trim along side slits (chaak/daaman).
     5. sleeves_cuffs: Embroidery motifs along sleeves and cuff border bands.
   - Record embroidery technique (threadwork, zari, resham, sequins), thread colors, and density.
   - Reconstruct all visible floral motifs; NEVER replace embroidered fabric with plain solid fabric!

16. SINGLE ONE-PIECE OUTFIT WITH DUPATTA vs MULTI-PIECE OUTFIT ENSEMBLE COHESION:
   - CASE A — SINGLE ONE-PIECE OUTFIT WITH DRAPED DUPATTA (e.g., Floor-Length Anarkali Gown / Maxi Dress / One-Piece Gown worn with a matching Dupatta or Stole, and NO separate visible trousers/salwar/palazzo/churidar/skirt):
     * Output EXACTLY ONE SINGLE unified entry in "garments" (do NOT split the dupatta into a second standalone image!):
       - Set "category": "dress", "includes_dupatta": true, "is_part_of_ensemble": false, "ensemble_role": "standalone".
       - Set "box_2d" to frame the ENTIRE outfit from neckline/shoulders down to the floor hem INCLUDING the draped dupatta.
       - Describe BOTH the complete full-length dress/Anarkali gown (bodice, sleeves, skirt flare, all-over embroidery/prints, bottom hem border) AND the matching draped dupatta + border trim together in `garment_description`!
   - CASE B — MULTI-PIECE SUITS & ENSEMBLES (Kurta + Palazzo/Sharara/Salwar/Churidar/Pants + optional Dupatta, OR Lehenga Skirt + Choli + Dupatta, OR Saree + Blouse):
     Extract ONLY the genuinely visible components as separate entries in "garments" (DO NOT invent missing dupatta/bottoms if not visible!):
     - Item 1: "upper_clothes" for the Kurta/Kurti/Choli/Blouse (box [ymin=100..200, ymax=680..800]).
     - Item 2: Matching bottom garment — classify dynamically by visually observed cut & ankle cuffs: choose `"palazzo"`, `"sharara"`, `"salwar"`, `"churidar"`, or `"pants"`, set matching `trouser_fit`, AND inspect ankle cuffs (`y = 0.78..0.98`) to record any hem embroidery/zari border in `pattern_and_embroidery.regions.bottom_border` (box [ymin=550..720, ymax=970..1000]). Never default wide palazzo pants to "churidar"!
     - Item 3 (ONLY if visibly worn/draped): "dupatta" for the matching Dupatta / Scarf (box tightly framing the dupatta drape).
     Set `is_part_of_ensemble: true`, `ensemble_role` ("upper_garment" | "lower_garment" | "dupatta" | "saree_body" | "blouse"), and shared `matching_set_id`.
   - For Checked, Gingham, Plaid, Tartan, Striped, or Floral Printed Garments:
     Explicitly populate `pattern_and_embroidery` with `pattern_type`, `check_size` (micro / small / medium / large), `grid_orientation` (orthogonal / diagonal_bias), and `pattern_colors`, PLUS pocket pattern placement, spread/button-down collar, cuffs, and full vertical button placket.

17. Allowed category values:
   - For Apparel: "upper_clothes", "pants", "dress", "skirt", "saree", "lehenga", "dupatta", "churidar", "salwar", "palazzo", "sharara"
   - For Neckwear / Accessories: "tie", "scarf", "stole", "shawl"
   - For Jewelry: "necklace", "ring", "earrings", "bangles"

Return strictly valid JSON format (populate all applicable structured keys accurately, setting null/false when absent):
{
  "garments": [
    {
      "category": "upper_clothes",
      "garment_subtype": "work_jacket",
      "recognized_label": "Navy Blue Pointed-Collar Work Jacket with Sleeve Stripes and Badges",
      "gender_category": "male",
      "fabric_texture": "rugged matte cotton-canvas-like heavy twill weave appearance",
      "fabric_appearance": "heavy matte twill weave (exact fiber blend unverified from photo)",
      "surface_finish": "matte rugged canvas finish",
      "collar_style": "pointed fold-over work collar",
      "neckline": {
        "shape": "collared",
        "has_collar": true,
        "slit_opening": "none",
        "collar_style": "pointed fold-over work collar"
      },
      "sleeves": {
        "shape": "set_in_straight",
        "length": "long",
        "cuff_design": "buttoned barrel cuffs"
      },
      "waistband": null,
      "silhouette": {
        "silhouette_type": "straight_workwear",
        "garment_length": "waist_length",
        "side_slits": "none"
      },
      "pattern_and_embroidery": {
        "has_embroidery": false,
        "pattern_type": "solid",
        "check_size": null,
        "grid_orientation": null,
        "pattern_colors": ["navy blue"],
        "regions": {}
      },
      "colour_palette": {
        "primary": "deep navy blue",
        "accents": ["cream", "yellow"]
      },
      "is_part_of_ensemble": false,
      "ensemble_role": "standalone",
      "matching_set_id": null,
      "closure_state": "closed",
      "closure_type": "buttons",
      "button_arrangement": "full vertical front button placket with metal shank buttons",
      "hem_style": "straight workwear hem",
      "outerwear_type": "work_jacket",
      "trouser_fit": null,
      "wash_and_finish": "solid matte wash",
      "has_logo": true,
      "logo_and_graphics": "dual chest and shoulder badges",
      "distinctive_details": {
        "badges": [
          {"type": "embroidered badge", "text": "TEAM CREST", "side": "image-left"},
          {"type": "shoulder patch", "text": "LOGISTIC", "side": "image-right"}
        ],
        "sleeve_decorations": {
          "image_left": "two cream horizontal contrast stripes",
          "image_right": "visibly plain solid fabric with strictly zero stripes"
        },
        "sleeve_stripes": null,
        "loops": [],
        "reinforcement_panels": [],
        "pockets": ["dual chest flap pockets with button closure"],
        "stitching": "contrast double-needle heavy topstitching"
      },
      "asymmetric_features": [
        "badge on image-left chest only (do NOT mirror to image-right)",
        "shoulder patch on image-right sleeve only (do NOT mirror to image-left)",
        "two horizontal stripes on image-left sleeve only (image-right sleeve is plain with zero stripes - do NOT mirror stripes onto image-right)"
      ],
      "visible_regions": ["front_torso", "collar", "both_sleeves", "cuffs", "hem"],
      "occluded_regions": [],
      "unknown_attributes": [],
      "box_2d": [100, 200, 600, 800],
      "garment_description": "An authentic navy blue cotton canvas work jacket with a sharp pointed fold-over collar, buttoned completely closed down the plumb vertical front placket with straight hem, featuring both sleeve stripes and badges on the observed sides."
    }
  ]
}"""


def _encode_image_for_vision(image_rgb: Image.Image, max_edge: int = 1024, *, quality: int = 85) -> str:
    """Resize and base64-encode PIL RGB image as JPEG for fast high-detail Vision API calls."""
    img = image_rgb.convert("RGB")
    w, h = img.size
    if max(w, h) > max_edge:
        scale = max_edge / float(max(w, h))
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, subsampling=0 if quality >= 95 else -1)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _build_final_prompt(
    garment_description: str,
    category: str,
    metal_type: str | None = None,
    gemstone_type: str | None = None,
    recognized_label: str | None = None,
    item_count: int | None = None,
    piece_descriptor: str | None = None,
    form_factor: str | None = None,
    fabric_texture: str | None = None,
    surface_finish: str | None = None,
    has_logo: bool | None = None,
    logo_and_graphics: str | None = None,
    collar_style: str | None = None,
    closure_state: str | None = None,
    closure_type: str | None = None,
    button_arrangement: str | None = None,
    hem_style: str | None = None,
    outerwear_type: str | None = None,
    trouser_fit: str | None = None,
    wash_and_finish: str | None = None,
    distinctive_details: dict[str, Any] | list[Any] | None = None,
    asymmetric_features: list[str] | str | None = None,
    gender_category: str | None = None,
    silhouette: str | None = None,
    neckline_shape: str | None = None,
    has_collar: bool | None = None,
    slit_opening: str | None = None,
    pattern_and_embroidery: dict[str, Any] | None = None,
    colour_palette: dict[str, Any] | None = None,
    side_slits: str | None = None,
    sleeve_length: str | None = None,
    cuff_design: str | None = None,
    garment_length: str | None = None,
    negative_constraints: str | None = None,
    includes_dupatta: bool = False,
    dupatta_description: str | None = None,
    **kwargs: Any,
) -> str:
    # Unpack nested schema dicts if supplied
    if "neckline" in kwargs and isinstance(kwargs["neckline"], dict):
        neck_dict = kwargs["neckline"]
        if not neckline_shape:
            neckline_shape = neck_dict.get("shape")
        if has_collar is None and "has_collar" in neck_dict:
            has_collar = neck_dict.get("has_collar")
        if not slit_opening:
            if neck_dict.get("has_front_slit"):
                slit_opening = neck_dict.get("slit_length") or "vertical front slit"
            elif neck_dict.get("slit_opening"):
                slit_opening = neck_dict.get("slit_opening")

    if "sleeve_construction" in kwargs and isinstance(kwargs["sleeve_construction"], dict):
        sc_dict = kwargs["sleeve_construction"]
        if not sleeve_length:
            sleeve_length = sc_dict.get("length")
        if not cuff_design:
            cuff_design = sc_dict.get("cuff_design")

    if "silhouette" in kwargs and isinstance(kwargs["silhouette"], dict):
        sil_dict = kwargs["silhouette"]
        if not silhouette:
            silhouette = sil_dict.get("body_cut") or sil_dict.get("silhouette_type")
        if not side_slits:
            side_slits = sil_dict.get("side_slits")
        if not garment_length:
            garment_length = sil_dict.get("length") or sil_dict.get("garment_length")

    if not gender_category and "gender_category" in kwargs and kwargs["gender_category"]:
        gender_category = kwargs["gender_category"]
    """Put category-specific 3D ghost-mannequin isolation, e-commerce pose straightening, and fabric lock FIRST."""
    cat = (category or "").strip().lower()

    # Route jewelry categories directly to luxury jewelry studio rules
    if is_jewelry_domain(cat):
        stand = (
            "beige_velvet_brass_t_bar_stand" if cat in ("earrings", "jhumkas")
            else ("beige_velvet_brass_ring_block" if cat == "ring"
            else ("beige_velvet_brass_bangle_bar" if cat in ("bangles", "kada", "bracelet")
            else "beige_velvet_brass_neck_bust"))
        )
        inferred_metal = (metal_type or "").strip()
        if not inferred_metal:
            desc_lower = garment_description.lower()
            if "rose gold" in desc_lower:
                inferred_metal = "Polished Rose Gold Alloy"
            elif "yellow gold" in desc_lower or "22k" in desc_lower or "24k" in desc_lower:
                inferred_metal = "22K Warm Yellow Gold"
            elif any(k in desc_lower for k in ("silver", "rhodium", "white gold", "platinum")):
                inferred_metal = "Rhodium-Plated Silver / Platinum"
            elif "gold" in desc_lower:
                inferred_metal = "Polished Gold"
            else:
                inferred_metal = "Precious Metal Alloy"

        cnt = item_count or (2 if cat in ("earrings", "jhumkas") else 1)
        p_desc = piece_descriptor or (f"exactly {cnt} matching" if cnt > 1 else f"exactly {cnt} standalone")

        return _build_final_jewelry_prompt({
            "category": cat,
            "recognized_label": recognized_label or garment_description[:60],
            "item_count": cnt,
            "piece_descriptor": p_desc,
            "form_factor": form_factor or "",
            "metal_type": inferred_metal,
            "gemstone_type": (gemstone_type or "").strip(),
            "stand_type": stand,
            "jewelry_description": garment_description,
        })

    surface_rejection = (
        "STRICT SURFACE & SHADOW REJECTION: If the reference photo shows clothing placed on a bedsheet, mattress, blanket, floor, rug, carpet, or table, "
        "COMPLETELY IGNORE the bedsheet and its background patterns! Do NOT apply any bedsheet print, geometric shapes, or bedding colors to the garment. "
        "DO NOT BLEED ANY FOLD SHADOWS OR BACKGROUND COLORS ONTO THE FABRIC OR SLEEVES! Both sleeves must be 100% clean and pristine with zero dark smudges. "
        "If the clothing is folded diagonally or crumpled, FULLY UNFOLD and expand it into a complete, symmetrical, unwrinkled 3D garment. "
        "Reconstruct ONLY the authentic stitched garment itself."
    )

    desc_clean = (garment_description or "").strip()
    label_clean = (recognized_label or "").strip()
    full_text = f"{desc_clean} {label_clean}".lower()

    # Dynamic fabric texture clause
    fabric_txt = (fabric_texture or "").strip()
    finish_txt = (surface_finish or "").strip()
    fabric_parts = []
    if fabric_txt:
        fabric_parts.append(f"Authentic fabric texture and weave: {fabric_txt}")
    if finish_txt:
        fabric_parts.append(f"Surface finish: {finish_txt}")
    fabric_clause = (
        f"EXACT FABRIC TEXTURE LOCK: {'. '.join(fabric_parts)}. "
        "Reconstruct authentic microscopic textile grain, fiber hand, weave structure, and natural drape weight without smoothing into plastic or artificial gloss. "
        if fabric_parts
        else ""
    )

    # Pattern & Check Geometry Lock (Checked, Gingham, Plaid, Tartan, Stripes, Floral Prints)
    pe_dict_top = pattern_and_embroidery if isinstance(pattern_and_embroidery, dict) else {}
    pat_type = str(pe_dict_top.get("pattern_type") or "").strip().lower()
    is_checked_or_plaid = any(k in pat_type for k in ("check", "gingham", "plaid", "tartan", "windowpane")) or any(
        k in full_text for k in ("checked", "gingham", "plaid", "tartan", "checkered", "windowpane")
    )
    is_striped_or_printed = any(k in pat_type for k in ("stripe", "polka", "floral", "print", "ikat", "paisley")) or any(
        k in full_text for k in ("striped", "pinstripe", "polka dot", "floral print", "block print")
    )
    pattern_lock_clause = ""
    if is_checked_or_plaid:
        c_size = str(pe_dict_top.get("check_size") or "observed").strip()
        g_orient = str(pe_dict_top.get("grid_orientation") or "crisp orthogonal horizontal-vertical warp and weft").strip()
        p_cols = pe_dict_top.get("pattern_colors") or []
        col_part = f" preserving the exact intersection colors ({', '.join(str(x) for x in p_cols)})" if p_cols else ""
        pattern_lock_clause = (
            f"CRITICAL CHECKED / PLAID PATTERN GEOMETRY FIDELITY: Preserve the authentic {c_size} check scale, "
            f"exact stripe spacing, and {g_orient} weave alignment{col_part} directly from the reference photo! "
            "Keep the check grid continuous and properly aligned across the collar, center button placket, chest pocket(s), and sleeve cuffs. "
            "ABSOLUTELY DO NOT blur checks into solid color, alter check square dimensions, change check colors, or convert checked fabric into plain solid fabric! "
        )
    elif is_striped_or_printed:
        p_cols = pe_dict_top.get("pattern_colors") or []
        col_part = f" with exact motif colors ({', '.join(str(x) for x in p_cols)})" if p_cols else ""
        pattern_lock_clause = (
            f"CRITICAL PATTERN & PRINT FIDELITY: Faithfully preserve the authentic {pat_type or 'woven/printed'} motif geometry, "
            f"repeat scale, and orientation{col_part} across the entire garment without simplifying or dropping pattern elements. "
        )

    # Dynamic logo & brand mark anti-hallucination clause
    has_explicit_logo = has_logo is True or any(
        k in full_text
        for k in ("logo", "crest", "emblem", "graphic", "print", "badge", "patch", "nike", "adidas", "puma", "under armour", "jordan")
    )
    if has_logo is False or (has_logo is None and not has_explicit_logo):
        logo_clause = (
            "STRICTLY ZERO ADDED LOGOS / UNBRANDED: The fabric is completely solid and unbranded. "
            "ABSOLUTELY DO NOT add, invent, or hallucinate any brand logo, Nike/Adidas tick, luxury badge, crest, emblem, or text anywhere on this garment. "
            "Keep the fabric completely plain, pristine, and unbranded. "
        )
    elif logo_and_graphics and logo_and_graphics.strip() and not any(k in logo_and_graphics.lower() for k in ("none", "no logo", "unbranded", "plain")):
        logo_clause = (
            f"EXACT LOGO & GRAPHICS LOCK: Faithfully preserve and replicate the authentic visible logo/crest/print ({logo_and_graphics.strip()}) "
            "in its exact scale, position, and colors without alteration, mutation, or distortion. "
        )
    else:
        logo_clause = (
            "CHEST EMBLEMS & LOGOS: Faithfully preserve and replicate only the authentic logos, badges, embroidery, and crests genuinely visible on the reference photo in their exact relative positions. If plain without logos, do NOT invent or add any. "
        )

    # Distinctive details and asymmetry tracking
    distinctive_clauses: list[str] = []

    # Badges & readable text
    badges_list: list[str] = []
    if isinstance(distinctive_details, dict) and distinctive_details.get("badges"):
        raw_badges = distinctive_details["badges"]
        if isinstance(raw_badges, list):
            for b in raw_badges:
                if isinstance(b, dict):
                    side = b.get("side", "chest")
                    text = b.get("text", "")
                    b_type = b.get("type", "badge")
                    txt_part = f" with text '{text}'" if text else ""
                    badges_list.append(f"{b_type}{txt_part} on {side}")
                elif isinstance(b, str) and b.strip():
                    badges_list.append(b.strip())
    # Text fallback for badges
    if not badges_list:
        if "badge" in full_text or "patch" in full_text:
            badge_matches = re.findall(r'([^,.;]+(?:badge|patch)[^,.;]*)', full_text)
            if badge_matches:
                badges_list.extend([m.strip() for m in badge_matches[:2]])
    if badges_list:
        distinctive_clauses.append(
            f"AUTHENTIC VISIBLE BADGES ({len(badges_list)} total): Reconstruct {', '.join(badges_list)} exactly as visible on the reference photo with sharp embroidery/print detail."
        )

    # Asymmetry list extracted early so we can cross-reference
    asym_list: list[str] = []
    if isinstance(asymmetric_features, list):
        asym_list = [str(x).strip() for x in asymmetric_features if str(x).strip()]
    elif isinstance(asymmetric_features, str) and asymmetric_features.strip():
        asym_list = [asymmetric_features.strip()]

    # Sleeve decorations & per-side stripe tracking (separate studio pose from surface design)
    sleeve_decorations = distinctive_details.get("sleeve_decorations") if isinstance(distinctive_details, dict) else None
    sleeve_stripes = distinctive_details.get("sleeve_stripes") if isinstance(distinctive_details, dict) else None
    asym_text = " ".join(asym_list).lower()

    if isinstance(sleeve_decorations, dict):
        left_dec = str(sleeve_decorations.get("image_left", "")).strip()
        right_dec = str(sleeve_decorations.get("image_right", "")).strip()

        left_is_obscured = any(k in left_dec.lower() for k in ("obscured", "hidden", "occluded", "unseen", "unobserved", "not visible"))
        right_is_obscured = any(k in right_dec.lower() for k in ("obscured", "hidden", "occluded", "unseen", "unobserved", "not visible"))

        left_has_dec = bool(left_dec) and not any(k in left_dec.lower() for k in ("zero", "none", "plain", "solid", "unadorned", "unstriped")) and not left_is_obscured
        right_has_dec = bool(right_dec) and not any(k in right_dec.lower() for k in ("zero", "none", "plain", "solid", "unadorned", "unstriped")) and not right_is_obscured

        left_is_plain = (not left_has_dec and not left_is_obscured) or any(k in left_dec.lower() for k in ("plain", "zero", "solid", "none", "unstriped"))
        right_is_plain = (not right_has_dec and not right_is_obscured) or any(k in right_dec.lower() for k in ("plain", "zero", "solid", "none", "unstriped"))

        if left_has_dec and right_is_plain:
            distinctive_clauses.append(
                f"AUTHENTIC SLEEVE DECORATIONS (ASYMMETRIC PER-SIDE DESIGN): The image-left sleeve (wearer's right arm) features {left_dec}. "
                "The image-right sleeve (wearer's left arm) is VISIBLY PLAIN SOLID FABRIC with STRICTLY ZERO STRIPES OR DECORATIONS! "
                "ABSOLUTELY DO NOT mirror, clone, or duplicate the decorations or stripes onto the image-right sleeve! The two sleeves have DIFFERENT designs."
            )
            asym_note = f"{left_dec} on image-left sleeve only (image-right sleeve is visibly plain with zero stripes - do NOT mirror stripes onto image-right)"
            if not any("image-left sleeve" in a.lower() for a in asym_list):
                asym_list.append(asym_note)
        elif left_has_dec and right_is_obscured:
            distinctive_clauses.append(
                f"AUTHENTIC SLEEVE DECORATIONS (ASYMMETRIC PER-SIDE DESIGN): The image-left sleeve (wearer's right arm) features {left_dec}. "
                "The image-right sleeve is obscured in the reference photo; maintain solid matching fabric and ABSOLUTELY DO NOT assume, guess, or mirror decorations onto the obscured sleeve."
            )
            asym_note = f"{left_dec} on image-left sleeve only (image-right sleeve is obscured - do NOT mirror decorations onto image-right)"
            if not any("image-left sleeve" in a.lower() for a in asym_list):
                asym_list.append(asym_note)
        elif right_has_dec and left_is_plain:
            distinctive_clauses.append(
                f"AUTHENTIC SLEEVE DECORATIONS (ASYMMETRIC PER-SIDE DESIGN): The image-right sleeve (wearer's left arm) features {right_dec}. "
                "The image-left sleeve (wearer's right arm) is VISIBLY PLAIN SOLID FABRIC with STRICTLY ZERO STRIPES OR DECORATIONS! "
                "ABSOLUTELY DO NOT mirror, clone, or duplicate the decorations or stripes onto the image-left sleeve! The two sleeves have DIFFERENT designs."
            )
            asym_note = f"{right_dec} on image-right sleeve only (image-left sleeve is visibly plain with zero stripes - do NOT mirror stripes onto image-left)"
            if not any("image-right sleeve" in a.lower() for a in asym_list):
                asym_list.append(asym_note)
        elif right_has_dec and left_is_obscured:
            distinctive_clauses.append(
                f"AUTHENTIC SLEEVE DECORATIONS (ASYMMETRIC PER-SIDE DESIGN): The image-right sleeve (wearer's left arm) features {right_dec}. "
                "The image-left sleeve is obscured in the reference photo; maintain solid matching fabric and ABSOLUTELY DO NOT assume, guess, or mirror decorations onto the obscured sleeve."
            )
            asym_note = f"{right_dec} on image-right sleeve only (image-left sleeve is obscured - do NOT mirror decorations onto image-left)"
            if not any("image-right sleeve" in a.lower() for a in asym_list):
                asym_list.append(asym_note)
        elif left_has_dec and right_has_dec:
            distinctive_clauses.append(
                f"AUTHENTIC SLEEVE STRIPES: Reconstruct {left_dec} on image-left sleeve and {right_dec} on image-right sleeve across both sleeves with clean horizontal alignment."
            )
    elif sleeve_stripes and isinstance(sleeve_stripes, str) and sleeve_stripes.strip() and not any(k in sleeve_stripes.lower() for k in ("none", "no stripes", "zero", "plain")):
        s_desc = sleeve_stripes.strip()
        if "both" in s_desc.lower() or "across both" in s_desc.lower():
            distinctive_clauses.append(f"AUTHENTIC SLEEVE STRIPES: Reconstruct {s_desc} across both sleeves with clean horizontal alignment and sharp edges directly matching reference.")
        elif "image-left" in s_desc.lower() and not "image-right" in s_desc.lower():
            distinctive_clauses.append(
                f"AUTHENTIC SLEEVE DECORATIONS (ASYMMETRIC PER-SIDE DESIGN): The image-left sleeve features {s_desc}. "
                "The image-right sleeve is VISIBLY PLAIN SOLID FABRIC with STRICTLY ZERO STRIPES! "
                "ABSOLUTELY DO NOT mirror, clone, or duplicate the stripes onto the image-right sleeve! The two sleeves have DIFFERENT designs."
            )
            asym_note = f"{s_desc} on image-left sleeve only (image-right sleeve is plain with zero stripes - do NOT mirror stripes onto image-right)"
            if not any("image-left sleeve" in a.lower() for a in asym_list):
                asym_list.append(asym_note)
        elif "image-right" in s_desc.lower() and not "image-left" in s_desc.lower():
            distinctive_clauses.append(
                f"AUTHENTIC SLEEVE DECORATIONS (ASYMMETRIC PER-SIDE DESIGN): The image-right sleeve features {s_desc}. "
                "The image-left sleeve is VISIBLY PLAIN SOLID FABRIC with STRICTLY ZERO STRIPES! "
                "ABSOLUTELY DO NOT mirror, clone, or duplicate the stripes onto the image-left sleeve! The two sleeves have DIFFERENT designs."
            )
            asym_note = f"{s_desc} on image-right sleeve only (image-left sleeve is plain with zero stripes - do NOT mirror stripes onto image-left)"
            if not any("image-right sleeve" in a.lower() for a in asym_list):
                asym_list.append(asym_note)
        else:
            distinctive_clauses.append(f"AUTHENTIC SLEEVE STRIPES: Reconstruct {s_desc} with clean horizontal alignment directly matching reference.")
    elif any(k in asym_text for k in ("image-left sleeve", "left sleeve only", "stripe on image-left", "stripes on image-left")):
        feat = next((x for x in asym_list if any(k in x.lower() for k in ("sleeve", "stripe"))), "asymmetric sleeve decorations")
        distinctive_clauses.append(
            f"AUTHENTIC SLEEVE DECORATIONS (ASYMMETRIC PER-SIDE DESIGN): {feat}. "
            "ABSOLUTELY DO NOT mirror, clone, or duplicate the sleeve design onto the opposite sleeve!"
        )
    elif "sleeve stripe" in full_text or "stripes on sleeve" in full_text:
        distinctive_clauses.append("AUTHENTIC SLEEVE STRIPES: Reconstruct authentic sleeve stripes with clean horizontal alignment and sharp edges directly matching reference.")

    # Utility loops (e.g. carpenter / hammer loop)
    loops_list: list[str] = []
    raw_loops = distinctive_details.get("loops") if isinstance(distinctive_details, dict) else None
    if isinstance(raw_loops, list):
        for lp in raw_loops:
            if isinstance(lp, dict):
                side = lp.get("side", "outer seam")
                color = lp.get("color", "")
                lp_type = lp.get("type", "utility loop")
                width = lp.get("width", "")
                color_part = f"{color} " if color else ""
                width_part = f" ({width})" if width else ""
                loops_list.append(f"{color_part}{lp_type} on {side}{width_part}")
            elif isinstance(lp, str) and lp.strip() and not any(k in lp.lower() for k in ("none", "zero", "no loop")):
                loops_list.append(lp.strip())

    # Only detect loop from text if genuinely mentioned and not declared empty
    if not loops_list and raw_loops is None:
        if "carpenter loop" in full_text or "hammer loop" in full_text:
            side_str = "image-left" if "image-left" in full_text or "left side" in full_text else ("image-right" if "right" in full_text else "outer side seam")
            color_str = "black" if "black" in full_text else ("beige" if "beige" in full_text else "contrasting")
            loops_list.append(f"{color_str} carpenter loop on {side_str}")

    has_carpenter_loop = any("carpenter" in lp.lower() or "hammer" in lp.lower() for lp in loops_list) or (
        raw_loops is None and ("carpenter loop" in full_text or "hammer loop" in full_text)
    )
    if has_carpenter_loop:
        raw_lp = next((lp for lp in (raw_loops or []) if isinstance(lp, dict)), {})
        loop_side = (
            raw_lp.get("side")
            or ("image-left" if any("left" in x.lower() for x in (loops_list + [full_text])) and not any("right" in x.lower() for x in loops_list)
                else ("image-right" if any("right" in x.lower() for x in (loops_list + [full_text]))
                      else "outer side seam"))
        )
        loop_color = (
            raw_lp.get("color")
            or next((c for c in ("black", "tan", "beige", "cream", "white", "navy", "brown", "contrasting") if c in " ".join(loops_list).lower() or c in full_text), "contrasting")
        )
        loop_mat = raw_lp.get("material") or ("canvas webbing" if "canvas" in " ".join(loops_list).lower() or "canvas" in full_text else "heavy utility strap webbing")

        distinctive_clauses.append(
            f"CRITICAL PROTRUDING CARPENTER LOOP FIDELITY: Reconstruct the authentic utility carpenter/hammer loop on the {loop_side} outer side seam. "
            f"It MUST BE made of {loop_color} {loop_mat}, with strap width proportioned to the flat-felled outer side seam, projecting visibly outward from the side seam in a distinct open arch. "
            "ABSOLUTELY DO NOT flatten it into a tiny flush tab, DO NOT alter its observed color, and DO NOT embed it flush against the seam!"
        )
        asym_loop_note = f"single {loop_color} carpenter loop on {loop_side} outer side seam only (strictly do NOT duplicate or mirror to opposite side)"
        if not any("carpenter loop" in a.lower() for a in asym_list):
            asym_list.append(asym_loop_note)
    elif loops_list:
        distinctive_clauses.append(f"AUTHENTIC UTILITY LOOPS: Faithfully reconstruct the {', '.join(loops_list)} on the outer seam.")

    # Reinforcement panels (e.g. double-knee panels)
    panels_list: list[str] = []
    if isinstance(distinctive_details, dict) and distinctive_details.get("reinforcement_panels"):
        raw_panels = distinctive_details["reinforcement_panels"]
        if isinstance(raw_panels, list):
            for p in raw_panels:
                if isinstance(p, str) and p.strip() and not any(k in p.lower() for k in ("none", "zero")):
                    panels_list.append(p.strip())
    if not panels_list and ("knee panel" in full_text or "double knee" in full_text or "reinforced knee" in full_text):
        panels_list.append("double-knee reinforcement panels across both knees")
    if panels_list:
        distinctive_clauses.append(f"REINFORCEMENT PANELS: Reconstruct {', '.join(panels_list)} with authentic topstitching and rivet accents.")

    # Pockets
    pockets_list: list[str] = []
    if isinstance(distinctive_details, dict) and distinctive_details.get("pockets"):
        raw_pockets = distinctive_details["pockets"]
        if isinstance(raw_pockets, list):
            for p in raw_pockets:
                if isinstance(p, str) and p.strip() and not any(k in p.lower() for k in ("none", "zero")):
                    pockets_list.append(p.strip())
    if pockets_list:
        distinctive_clauses.append(f"AUTHENTIC POCKETS: Reconstruct {', '.join(pockets_list)} in their exact positions and styling.")

    # Stitching
    stitching = distinctive_details.get("stitching") if isinstance(distinctive_details, dict) else None
    if stitching and isinstance(stitching, str) and stitching.strip() and not any(k in stitching.lower() for k in ("none", "plain")):
        distinctive_clauses.append(f"AUTHENTIC STITCHING: Reconstruct {stitching.strip()}.")

    # Asymmetry preservation lock
    if asym_list:
        distinctive_clauses.append(
            f"STRICT ASYMMETRY PRESERVATION: The following features are strictly asymmetric and appear on only one side: {'; '.join(asym_list)}. "
            "Reconstruct them ONCE on the observed side. ABSOLUTELY DO NOT duplicate, mirror, or clone them onto the opposite side! Any unobserved features remain strictly unknown."
        )

    distinctive_clause = f"DISTINCTIVE DETAILS: {' '.join(distinctive_clauses)} " if distinctive_clauses else ""

    # Exclude Indian ethnic wear and non-blazers from being mistaken for tailored business blazers
    is_ethnic_or_non_blazer = any(
        k in full_text
        for k in (
            "anarkali", "salwar", "churidar", "kurta", "kurti", "lehenga", "dupatta",
            "saree", "sari", "sherwani", "punjabi suit", "suit set", "ethnic suit",
            "swimsuit", "bodysuit", "tracksuit", "jumpsuit"
        )
    )

    _NON_DUPATTA_CATEGORIES = {
        "dress", "gown", "evening_gown", "ball_gown", "maxi_dress", "sundress", "frock", "robe",
        "upper_clothes", "kurta", "kurti", "pants", "palazzo", "sharara", "gharara", "salwar",
        "churidar", "skirt", "saree", "sari", "lehenga", "pyjama", "pajama",
    }
    is_dupatta_or_scarf = (
        cat in ("dupatta", "scarf", "stole", "shawl", "wrap")
        or (
            cat not in _NON_DUPATTA_CATEGORIES
            and (
                any(k in label_clean.lower() for k in ("dupatta", "scarf", "stole", "chunni", "odhni"))
                or (
                    any(k in full_text for k in ("dupatta", "scarf", "stole", "chunni", "odhni"))
                    and not any(k in full_text for k in ("jacket", "blazer", "coat", "suit jacket", "dress", "gown", "anarkali", "kurta", "lehenga", "saree"))
                )
                or (
                    "shawl" in full_text
                    and not any(k in full_text for k in ("shawl lapel", "shawl collar", "jacket", "blazer", "coat", "dress", "gown", "anarkali", "kurta", "lehenga", "saree"))
                )
            )
        )
    )

    # Outerwear & Jacket Classification: separate tailored blazers from work jackets / casual jackets
    is_work_jacket_type = not is_ethnic_or_non_blazer and not is_dupatta_or_scarf and (
        (outerwear_type or "").strip().lower() in ("work_jacket", "chore_coat", "bomber", "casual_jacket") or any(
            k in full_text
            for k in ("work jacket", "chore coat", "denim jacket", "bomber", "utility jacket", "field jacket", "canvas jacket", "pointed collar jacket")
        )
    )
    is_blazer_type = not is_ethnic_or_non_blazer and not is_dupatta_or_scarf and (
        (outerwear_type or "").strip().lower() == "blazer_suit"
        or any(k in full_text for k in ("blazer", "suit jacket", "tuxedo", "dinner jacket", "tailored suit", "formal suit jacket"))
        or (bool(re.search(r'\b(suit)\b', full_text)) and not is_ethnic_or_non_blazer)
    )
    is_explicit_shirt_or_top = (
        any(k in label_clean.lower() for k in ("shirt", "top", "kurta", "kurti", "blouse", "anarkali", "tunic", "kameez"))
        or any(k in full_text for k in ("top, shirt", "upper-body garment (top", "kurta", "kurti", "anarkali", "blouse"))
    )

    if is_work_jacket_type and not is_explicit_shirt_or_top:
        is_blazer_suit = False
        is_work_jacket = True
    elif is_blazer_type and not is_work_jacket_type and not is_explicit_shirt_or_top:
        is_blazer_suit = True
        is_work_jacket = False
    elif not is_explicit_shirt_or_top and not is_ethnic_or_non_blazer and not is_dupatta_or_scarf and any(
        k in full_text
        for k in ("jacket", "coat", "cardigan", "overcoat", "shrug", "waistcoat", "nehru jacket")
    ):
        is_blazer_suit = False
        is_work_jacket = True
    else:
        is_blazer_suit = False
        is_work_jacket = False

    is_outerwear = is_blazer_suit or is_work_jacket

    is_pullover = not is_outerwear and not is_ethnic_or_non_blazer and any(
        k in full_text
        for k in (
            "t-shirt", "tshirt", "t shirt", "tee", "jersey", "polo", "hoodie", "sweatshirt",
            "football", "soccer", "cricket", "basketball", "athletic", "track top"
        )
    )

    is_dress_or_gown = not is_outerwear and not is_dupatta_or_scarf and (
        cat in ("dress", "gown", "evening_gown", "ball_gown", "maxi_dress", "sundress", "frock", "robe")
        or any(
            k in full_text
            for k in (
                "ball gown", "ballgown", "evening gown", "evening dress",
                "cocktail dress", "maxi dress", "bodycon dress", "prom dress", "party dress"
            )
        )
        or (
            cat == "dress"
            and not any(k in full_text for k in ("kurta", "kurti", "anarkali", "salwar", "kameez", "sherwani"))
        )
    )

    is_ethnic_kurta = not is_outerwear and not is_dupatta_or_scarf and not is_dress_or_gown and (
        any(
            k in full_text
            for k in (
                "kurta", "kurti", "anarkali", "kameez", "tunic", "salwar suit",
                "punjabi suit", "churidar suit", "ethnic suit", "suit set"
            )
        )
        or (
            cat in ("upper_clothes", "kurta", "kurti")
            and (
                (isinstance(pattern_and_embroidery, dict) and pattern_and_embroidery.get("has_embroidery"))
                or any(k in full_text for k in ("embroidery", "embroidered", "threadwork", "zari", "booti", "bootis", "motifs"))
            )
            and any(k in full_text for k in ("desi", "indian", "ethnic", "salwar", "kurta", "kurti", "kameez", "chaak", "dupatta"))
            and not any(k in full_text for k in ("jacket", "blazer", "t-shirt", "jersey", "hoodie", "sweatshirt", "polo", "button-down shirt", "dress shirt", "dress", "gown"))
        )
    )

    if is_dupatta_or_scarf:
        isolation_header = (
            "Generate an empty 3D e-commerce studio catalog product photograph (Myntra / FabIndia / Zara fashion hero shot) showing EXCLUSIVELY the standalone "
            "traditional dupatta / scarf / stole / shawl floating upright in an elegant vertical cascade display on a pure solid white background (#FFFFFF). "
            "CRITICAL ISOLATION RULE (ABSOLUTELY ZERO KURTA / ZERO SHIRT / ZERO PANTS / ZERO BODY / ZERO SLEEVES): "
            "Reconstruct ONLY the standalone dupatta / scarf itself! "
            "ABSOLUTELY DO NOT generate, paint, or add any kurta, dress, anarkali, top, shirt, collar, sleeves, pants, torso, or human/mannequin body! "
            "The output must show ONLY the elegant standalone dupatta / scarf displayed in its complete graceful textile dimensions, featuring its authentic embroidered borders, zari work, decorative motifs, and fluid fabric drape on pure solid white (#FFFFFF). "
            "No human body, NO head, NO face, NO hair, NO neck, NO skin, NO arms, NO hands, NO legs, NO feet, NO kurta, NO shirt, NO pants."
        )
        pose_rectification = (
            "MANDATORY E-COMMERCE POSE STRAIGHTENING: "
            "1. Centered upright, graceful symmetrical vertical cascade presentation facing the camera straight-on. "
            "2. Reconstruct authentic textile dimensions: wide flowing fabric width, clean finished side borders, ornate decorative end panels / pallu borders, and fluid vertical folds. "
            "3. Floating standalone on pure white background (#FFFFFF) with zero person, zero kurta, and zero mannequin body."
        )
        garment_lock = (
            "STRICT AUTHENTICITY & DESIGN CLONING: "
            "While isolating the dupatta/scarf, you MUST preserve the EXACT fabric, weave, embroidery, and zari work from the reference photo without altering it! "
            f"{fabric_clause}"
            f"{logo_clause}"
            f"{distinctive_clause}"
            "Faithfully replicate the identical real-world dye color, hue, lightness, textile weave (sheer georgette, silk, chiffon, organza, or cotton), silver/gold zari borders, floral embroidery motifs, and edge finishes directly from the reference photo. "
            "STRICT COLOR FIDELITY: Retain the authentic real-world color directly from the photo without any artificial hue shift."
        )
        return (
            f"{isolation_header} "
            f"{pose_rectification} "
            f"{garment_lock} "
            f"{surface_rejection} "
            f"Exact standalone dupatta / scarf to isolate and faithfully reconstruct from reference photo: {desc_clean}. "
            f"{DUPATTA_STUDIO_RULES}"
        )

    is_necktie = not is_outerwear and not is_pullover and (
        cat in ("tie", "necktie", "bowtie")
        or (
            any(k in label_clean.lower() for k in ("necktie", "bowtie", "bow tie", "tie"))
            and not any(k in label_clean.lower() for k in ("jacket", "blazer", "coat", "suit", "tuxedo", "shirt", "top", "kurta", "dress"))
        )
        or (
            any(k in full_text for k in ("standalone necktie", "standalone tie", "pure silk tie", "red silk tie"))
            and not is_outerwear
        )
    )

    if is_necktie:
        isolation_header = (
            "Generate an empty 3D e-commerce studio catalog product photograph (Hugo Boss / Brooks Brothers / SuitSupply fashion hero shot) showing EXCLUSIVELY the standalone "
            "formal necktie / silk tie floating upright vertically in a direct 0-degree straight front-facing view on a pure solid white background (#FFFFFF). "
            "CRITICAL ISOLATION RULE (ABSOLUTELY ZERO SHIRT / ZERO COLLAR / ZERO SUIT / ZERO BODY / ZERO SLEEVES): "
            "Reconstruct ONLY the standalone necktie itself! "
            "ABSOLUTELY DO NOT generate, paint, or add any shirt, button-down collar, dress shirt, suit jacket, blazer, sleeves, buttons, torso, or human/mannequin body! "
            "The output must show ONLY the elegant standalone necktie with its top knot, plumb vertical blade drape, and pointed arrowhead tip at the bottom. "
            "No human body, NO head, NO face, NO hair, NO neck, NO skin, NO arms, NO hands, NO legs, NO feet, NO shirt, NO jacket."
        )
        pose_rectification = (
            "MANDATORY E-COMMERCE POSE STRAIGHTENING: "
            "1. Centered upright, perfectly straight 0-degree direct frontal shot facing the camera straight-on. "
            "2. Tailored necktie anatomy: Elegant knot at the top (four-in-hand or windsor knot), perfectly straight plumb vertical blade drape down the center line, crisp pressed borders, and sharp symmetrical pointed arrowhead tip at bottom. "
            "3. Floating standalone on pure white background (#FFFFFF) with zero shirt and zero mannequin body. "
        )
        garment_lock = (
            "STRICT AUTHENTICITY & DESIGN CLONING: "
            "While isolating the necktie, you MUST preserve the EXACT tie from the reference photo without altering it! "
            f"{fabric_clause}"
            f"{logo_clause}"
            "Faithfully replicate the identical real-world dye color, hue, lightness, textile weave, satin sheen, and pattern motifs directly from the reference photo. "
            "STRICT COLOR FIDELITY: Retain the authentic real-world color directly from the photo without any artificial hue shift."
        )
        return (
            f"{isolation_header} "
            f"{pose_rectification} "
            f"{garment_lock} "
            f"{surface_rejection} "
            f"Exact standalone necktie to isolate and faithfully reconstruct from reference photo: {desc_clean}. "
            f"{TIE_STUDIO_RULES}"
        )

    if is_dress_or_gown:
        has_combined_dupatta = bool(includes_dupatta) or (
            any(k in full_text for k in ("anarkali", "gown", "maxi dress", "floor-length dress", "one-piece dress"))
            and any(k in full_text for k in ("with dupatta", "draped dupatta", "and dupatta", "paired dupatta", "matching dupatta"))
        )
        is_ethnic_gown = any(
            k in full_text for k in ("anarkali", "kalidar", "ethnic", "zari", "booti", "bootis", "indian", "dupatta")
        )
        sil_type = (silhouette or ("flared ethnic anarkali gown" if is_ethnic_gown else "evening ball gown")).lower()
        neck_shape = (neckline_shape or "authentic neckline").lower()
        slv_len = (sleeve_length or "").strip().lower()
        if not slv_len:
            if any(k in full_text for k in ("sleeveless", "strapless", "off-shoulder", "off shoulder", "spaghetti strap")):
                slv_len = "sleeveless"
            elif any(k in full_text for k in ("3/4", "three-quarter", "three quarter", "elbow sleeve")):
                slv_len = "three_quarter"
            elif any(k in full_text for k in ("short sleeve", "short sleeves", "cap sleeve", "half sleeve")):
                slv_len = "short"
            elif any(k in full_text for k in ("long sleeve", "long sleeves", "full sleeve", "full-length sleeve")):
                slv_len = "long"

        # Neckline & Bodice construction
        if any(k in neck_shape for k in ("off_shoulder", "off-shoulder", "off shoulder", "bardot", "cold shoulder")):
            neck_item = (
                "AUTHENTIC OFF-SHOULDER BODICE ARCHITECTURE: "
                "Reconstruct the authentic wide, off-the-shoulder neckline with clean empty hollow 3D ghost-mannequin interior and structured bodice contours! ABSOLUTELY ZERO human neck, ZERO skin, and ZERO mannequin body! "
                "ABSOLUTELY DO NOT add a high neck, mandarin collar, shirt collar, or round t-shirt collar! "
            )
        elif any(k in neck_shape for k in ("sweetheart", "strapless")):
            neck_item = (
                "AUTHENTIC SWEETHEART / STRAPLESS BODICE: "
                "Reconstruct the sculptural sweetheart curved neckline and tailored bustier bodice. "
                "ABSOLUTELY DO NOT add high collars, folded collars, or straps if strapless in reference! "
            )
        elif any(k in neck_shape for k in ("v_neck", "v-neck", "plunge")):
            neck_item = (
                "AUTHENTIC V-NECKLINE BODICE: "
                "Reconstruct the clean V-shaped neckline opening directly matching the reference photo. "
            )
        elif has_collar is False:
            slit_txt = f" with {slit_opening.replace('_', ' ')}" if slit_opening and slit_opening != "none" else ""
            neck_item = (
                f"AUTHENTIC COLLARLESS NECKLINE ({neck_shape.replace('_', ' ')}{slit_txt}): "
                "Reconstruct the clean flat collarless neckline directly from the reference photo. "
                "ABSOLUTELY DO NOT invent a standing mandarin collar or folded shirt collar! "
            )
        else:
            neck_item = f"AUTHENTIC BODICE ARCHITECTURE: Reconstruct the clean {neck_shape} neckline directly matching reference. "

        # Sleeve construction for gowns / dresses
        if any(k in slv_len for k in ("sleeveless", "strapless", "zero", "none", "off-shoulder", "off_shoulder", "tube")):
            sleeve_item = (
                "CRITICAL SLEEVELESS / STRAPLESS CONSTRUCTION: "
                "The gown has clean open hollow armhole contours (or off-shoulder shoulder drapes) with STRICTLY ZERO ADDED SLEEVES! "
                "ABSOLUTELY DO NOT generate, paint, or add full-length sleeves, long sleeves, or wrist cuffs! "
            )
        elif any(k in slv_len for k in ("short", "half", "cap")):
            sleeve_item = (
                "CRITICAL SHORT-SLEEVE LOCK: Reconstruct authentic short/cap sleeves. ABSOLUTELY DO NOT generate full-length long sleeves! "
            )
        elif any(k in slv_len for k in ("3/4", "three_quarter", "quarter", "elbow")):
            sleeve_item = "CRITICAL 3/4 SLEEVE LOCK: Reconstruct authentic three-quarter sleeves ending cleanly below the elbow matching reference sleeve borders. "
        elif any(k in slv_len for k in ("long", "full")):
            sleeve_item = "CRITICAL LONG-SLEEVE LOCK: Reconstruct authentic full-length sleeves extending smoothly down to matching embroidered/clean cuffs. "
        else:
            sleeve_item = "Reconstruct authentic sleeve length and cuff design directly matching the reference photo. "

        # Skirt & Train Architecture
        if any(k in sil_type for k in ("ball_gown", "ballgown", "voluminous", "flare", "flared", "anarkali", "kalidar", "puff", "princess")):
            skirt_item = (
                "CRITICAL FULL-LENGTH FLARED / BALL GOWN SKIRT ARCHITECTURE: "
                "Reconstruct the dramatic, wide, full-length flared skirt with deep symmetrical vertical pleats/kalidar panels cascading generously outward from the cinched waistline down to the floor hemline! "
                "ABSOLUTELY DO NOT narrow, collapse, shorten, or amputate the full flared skirt sweep! "
            )
        elif any(k in sil_type for k in ("a_line", "a-line", "maxi")):
            skirt_item = (
                "CRITICAL FULL-LENGTH A-LINE / MAXI SKIRT: "
                "Reconstruct the elegant floor-length A-line skirt flowing smoothly outward from the natural waistline down to the floor. "
                "ABSOLUTELY DO NOT truncate or remove the skirt! "
            )
        elif any(k in sil_type for k in ("mermaid", "trumpet")):
            skirt_item = (
                "CRITICAL MERMAID / TRUMPET SKIRT: "
                "Fitted through the hips and thighs, then dramatically flaring outward from mid-thigh/knee down to the floor. "
            )
        else:
            skirt_item = (
                "CRITICAL FULL-LENGTH ONE-PIECE DRESS: "
                "Reconstruct the complete floor-length skirt extending all the way down from the waistline to the bottom hemline. "
                "ABSOLUTELY DO NOT crop, truncate, or remove the lower half of the dress! "
            )

        # Multi-zone Bodice, Skirt & Hem Embellishments
        pe_dict = pattern_and_embroidery if isinstance(pattern_and_embroidery, dict) else {}
        pe_regions = pe_dict.get("regions", {}) if isinstance(pe_dict.get("regions"), dict) else {}
        has_emb = pe_dict.get("has_embroidery") if "has_embroidery" in pe_dict else any(
            k in full_text for k in ("embroidery", "embroidered", "sequin", "beadwork", "lace", "applique", "floral", "zari", "booti", "bootis")
        )
        if has_emb:
            emb_parts: list[str] = []
            bodice_emb = pe_regions.get("neckline_yoke") or "intricate decorative floral embroidery and yoke detailing across the fitted bodice"
            emb_parts.append(f"BODICE & YOKE: Faithfully preserve the {bodice_emb}")
            if pe_regions.get("body_motifs") or is_ethnic_gown:
                skirt_motifs = pe_regions.get("body_motifs") or "continuous vertical floral / embroidered motifs distributed evenly across the entire flared skirt panels"
                emb_parts.append(f"SKIRT & ALL-OVER MOTIFS: Reconstruct {skirt_motifs}")
            if pe_regions.get("bottom_border") or is_ethnic_gown:
                hem_b = pe_regions.get("bottom_border") or "the decorative embroidered border band along the wide bottom hemline"
                emb_parts.append(f"BOTTOM HEM BORDER: Faithfully preserve {hem_b}")
            if pe_regions.get("sleeves_cuffs"):
                emb_parts.append(f"SLEEVE DETAIL: Reconstruct {pe_regions['sleeves_cuffs']}")
            emb_item = (
                "CRITICAL MULTI-ZONE EMBROIDERY & PATTERN PRESERVATION: "
                + "; ".join(emb_parts)
                + " — at exact density, scale, and thread colors without simplifying into plain solid fabric! "
            )
        else:
            emb_item = ""

        if has_combined_dupatta:
            dup_hint = (dupatta_description or "").strip() or "the matching embroidered/sheer dupatta with contrast border trim"
            isolation_header = (
                "Generate a pristine luxury 3D ghost-mannequin e-commerce studio catalog product photograph "
                "(Myntra / Sabhyasachi / Zara Eveningwear fashion hero shot) showing ONE COMPLETE SINGLE-OUTFIT STUDIO SET "
                "consisting of BOTH the full-length one-piece dress / flared Anarkali gown AND its matching draped dupatta together in ONE cohesive image on a pure solid white background (#FFFFFF). "
                "CRITICAL ONE-PIECE OUTFIT + DRAPED DUPATTA MANDATE: "
                "1. THE FULL-WIDTH DRESS / ANARKALI GOWN IS THE HERO CENTERPIECE: Reconstruct the complete, symmetrical, wide flared gown/dress on the central invisible 3D ghost mannequin from shoulders, sleeves, embroidered bodice, and cinched waist all the way down the wide floor-length flared skirt to the decorative bottom hemline! "
                f"2. COHESIVE DRAPED DUPATTA TOGETHER IN SAME IMAGE: Drape {dup_hint} gracefully over one shoulder and flowing naturally down beside the gown silhouette (NOT replacing the gown!), preserving the dupatta's sheer/woven fabric, gold/contrast border trim, and motifs. "
                "CRITICAL ANTI-COLLAPSE RULE: ABSOLUTELY DO NOT generate only a narrow standalone folded dupatta cone! The wide flared Anarkali gown/dress silhouette MUST remain completely visible and dominant across the center of the image, with the dupatta draped elegantly over one shoulder! "
                "No human body, NO head, NO face, NO hair, NO neck, NO skin, NO arms, NO hands, NO legs, NO feet, NO jewelry."
            )
            neg_clause = (
                "STRICT NEGATIVE CONSTRAINTS (MANDATORY EXCLUSIONS): "
                "standalone folded dupatta without dress, missing gown skirt, collapsed narrow cone silhouette, "
                "pants, trousers, churidar, salwar, mandarin collar, stand collar, truncated skirt, amputated skirt, "
                "cropped bottom, masculine boxy cut, simplified plain fabric, human skin, human face, human hair, mannequin body, shadows, background."
            )
            combined_dupatta_rule = (
                "SINGLE-OUTFIT WITH DRAPED DUPATTA PRESENTATION LOCK: "
                "This SKU is a single unified outfit sold/displayed with its matching dupatta in ONE studio photo. "
                "Keep the full flared gown silhouette wide, open, and unobstructed in the center while draping the dupatta cleanly over one shoulder down one side with zero occlusion of the central bodice and skirt embroidery. "
            )
        else:
            isolation_header = (
                "Generate a pristine luxury 3D ghost-mannequin e-commerce studio catalog product photograph "
                "(Net-a-Porter / Vogue / Zara Eveningwear fashion hero shot) showing EXCLUSIVELY the complete "
                "standalone one-piece dress / evening gown / ball gown floating upright in a direct 0-degree straight front-facing view on a pure solid white background (#FFFFFF). "
                "CRITICAL FULL-LENGTH ONE-PIECE GOWN MANDATE: "
                "Reconstruct the COMPLETE unbroken one-piece garment from the neckline/bodice, through the waist, down the ENTIRE full-length skirt and train cascading down to the bottom hemline! "
                "ABSOLUTELY DO NOT crop, truncate, or remove the bottom half or skirt! "
                "ABSOLUTELY DO NOT convert, alter, or redesign this dress into an Indian kurta, kurti, shirt, blouse, tunic, or separate top! "
                "No human body, NO head, NO face, NO hair, NO neck, NO skin, NO arms, NO hands, NO legs, NO feet, NO jewelry."
            )
            neg_clause = (
                "STRICT NEGATIVE CONSTRAINTS (MANDATORY EXCLUSIONS): "
                "kurta, kurti, tunic, shirt, blouse, t-shirt, pants, trousers, churidar, salwar, dupatta, "
                "side slits, chaak, daaman, mandarin collar, stand collar, band collar, folded shirt collar, "
                "truncated skirt, amputated skirt, missing train, cropped bottom, masculine boxy cut, "
                "human skin, human face, human hair, mannequin body, shadows, carpet background, bedsheet."
            )
            combined_dupatta_rule = ""

        closure_item = f"3. {neck_item} {sleeve_item} {skirt_item} {emb_item}"
        studio_rules_to_use = DRESS_AND_GOWN_STUDIO_RULES

        pose_rectification = (
            "MANDATORY E-COMMERCE POSE STRAIGHTENING: "
            "1. Centered upright, perfectly straight 0-degree direct frontal shot facing the camera straight-on. "
            "2. Symmetrical bodice architecture with level horizontal shoulders and matching sleeves/armholes. "
            f"{closure_item} "
            "4. Symmetrical full-length skirt drape cascading with authentic fabric weight, wide flared panels, and hem border down to the bottom baseline. "
            "5. Empty hollow 3D inner neckline/bodice aperture and open bottom hem with zero human body inside."
        )

        sil_clause = (
            (
                "AUTHENTIC ETHNIC ANARKALI / ONE-PIECE GOWN SILHOUETTE LOCK: Reconstruct authentic feminine flared Anarkali gown proportions: "
                "fitted embroidered bodice, cinched waist seam, and voluminous wide floor-length kalidar skirt sweep! "
                "ABSOLUTELY DO NOT boxify into a straight shirt or collapse into a standalone dupatta!"
            )
            if is_ethnic_gown
            else (
                "AUTHENTIC LUXURY GOWN SILHOUETTE LOCK: Reconstruct authentic female evening gown proportions: "
                "sculpted bodice, cinched natural waistline, and voluminous floor-length skirt sweep. "
                "ABSOLUTELY DO NOT boxify into a straight shirt or convert into a traditional kurta!"
            )
        )

        garment_lock = (
            "STRICT AUTHENTICITY & DESIGN CLONING (DRESS WAHI REHNA CHAHIYE): "
            "While straightening into the e-commerce studio pose, you MUST preserve the EXACT gown/dress design, silhouette, neckline, cut, and fabric texture from the reference photo without altering it! "
            f"{fabric_clause}"
            f"{pattern_lock_clause}"
            f"{logo_clause}"
            f"{distinctive_clause}"
            f"{combined_dupatta_rule}"
        )

        return (
            f"{isolation_header} "
            f"{pose_rectification} "
            f"{sil_clause} "
            f"{garment_lock} "
            f"{surface_rejection} "
            f"{neg_clause} "
            f"Exact standalone {'one-piece outfit with draped dupatta' if has_combined_dupatta else 'one-piece dress/gown'} to isolate and faithfully reconstruct from reference photo: {desc_clean}. "
            f"{studio_rules_to_use}"
        )

    if cat in ("upper_clothes", "kurta", "kurti", "tunic", "shirt", "top", "anarkali", "suit", "jacket", "coat", "blazer", "salwar_suit", "kameez"):
        if is_blazer_suit:
            wants_styled_ensemble = bool(
                re.search(r'\bwith\s+([a-z\s]+)?(tie|bowtie|necktie)\b', label_clean.lower())
                or re.search(r'\b(suit\s+and\s+tie|jacket\s+and\s+tie)\b', label_clean.lower())
                or re.search(r'\bwith\s+([a-z\s]+)?(tie|bowtie|necktie)\b', desc_clean.lower())
                or re.search(r'\b(suit\s+and\s+tie|jacket\s+and\s+tie)\b', desc_clean.lower())
            )
            is_blazer_closed = (closure_state == "closed") or ("buttoned closed" in full_text or "fastened closed" in full_text or "buttoned up" in full_text)
            if wants_styled_ensemble:
                isolation_header = (
                    "Generate a pristine 3D ghost-mannequin e-commerce studio catalog product photograph (Zara / Myntra / Hugo Boss fashion hero shot) showing EXCLUSIVELY the "
                    "tailored suit jacket layered over the crisp collared dress shirt and matching formal necktie / bowtie floating upright in a direct 0-degree straight front-facing view on a pure solid white background (#FFFFFF). "
                    "The bottom half of the image MUST BE 100% EMPTY, clean pure solid white. "
                    "CRITICAL TIE & COLLAR INTEGRATION: The tailored jacket cleanly frames the crisp inner collared dress shirt and the styled necktie tied in an elegant knot at the throat and draped vertically down the center placket directly matching the reference photo! "
                    "No human body, NO head, NO face, NO hair, NO neck, NO skin, NO arms, NO hands, NO legs, NO feet, and NO pants. "
                )
                closure_item = (
                    "3. Tailored lapels pressing cleanly and symmetrically, cleanly framing the crisp collared dress shirt and the styled necktie tied at the throat with plumb center vertical alignment."
                )
                studio_rules_to_use = (
                    "Pristine e-commerce 3D ghost-mannequin catalog presentation (Zara / Myntra / Hugo Boss fashion hero shot): "
                    "Reconstruct the tailored suit jacket and its styled inner collared shirt and necktie directly matching the reference photo. "
                    "Pure solid white background (#FFFFFF), completely free of any person, model, face, hair, neck, skin, arms, hands, legs, bed, mattress, bedsheet, blanket, carpet, floor, furniture, or shadows."
                )
            elif is_blazer_closed:
                isolation_header = (
                    "Generate an empty 3D ghost-mannequin e-commerce studio catalog product photograph (Zara / Myntra / Hugo Boss fashion hero shot) showing EXCLUSIVELY the standalone "
                    "outerwear blazer / suit jacket / coat floating upright in a direct 0-degree straight front-facing view on a pure solid white background (#FFFFFF). "
                    "The bottom half of the image MUST BE 100% EMPTY, clean pure solid white. "
                    "CRITICAL BLAZER CLOSURE FIDELITY (BUTTON-FASTENED FRONT): "
                    "The tailored blazer is fastened closed at the front waist button down the plumb vertical center line! "
                    "The tailored lapels (notch, peak, or shawl) press cleanly and symmetrically, cleanly framing the fastened front. "
                    "Interior shows only the jacket's inner silk/viscose lining with zero human body and zero inner shirt fused inside. "
                    "No human body, NO head, NO face, NO hair, NO neck, NO skin, NO arms, NO hands, NO legs, NO feet, and NO pants. "
                )
                closure_item = (
                    "3. Tailored lapels (notch, peak, or shawl) pressing cleanly and symmetrically; "
                    "jacket front closure fastened cleanly at the waist button with plumb center vertical alignment."
                )
                studio_rules_to_use = OUTERWEAR_STUDIO_RULES
            else:
                isolation_header = (
                    "Generate an empty 3D ghost-mannequin e-commerce studio catalog product photograph (Zara / Myntra / Hugo Boss fashion hero shot) showing EXCLUSIVELY the standalone "
                    "outerwear blazer / suit jacket / coat floating upright in a direct 0-degree straight front-facing view on a pure solid white background (#FFFFFF). "
                    "The bottom half of the image MUST BE 100% EMPTY, clean pure solid white. "
                    "CRITICAL HOLLOW APERTURE MANDATE (ZERO FUSED INNER SHIRT / ZERO T-SHIRT / ZERO TIE): "
                    "This is an empty 3D ghost mannequin of ONLY the outerwear jacket itself! "
                    "The interior space between the lapels, collar, and chest MUST BE AN OPEN, EMPTY 3D HOLLOW APERTURE showing only the jacket's inner silk/viscose lining with zero human body and zero inner clothing! "
                    "CRITICAL: ABSOLUTELY DO NOT generate, paint, or add any inner shirt, collared dress shirt, t-shirt, crew-neck, tie, or chest fabric fused inside the jacket! "
                    "ABSOLUTELY DO NOT fill or color the chest opening in the jacket's own color! The jacket must look like an authentic standalone unfastened or single-button jacket on an invisible 3D ghost mannequin with an empty hollow interior! "
                    "No human body, NO head, NO face, NO hair, NO neck, NO skin, NO arms, NO hands, NO legs, NO feet, and NO pants. "
                )
                closure_item = (
                    "3. Tailored lapels (notch, peak, or shawl) pressing cleanly and symmetrically; "
                    "jacket front closure cleanly presented (either open showing hollow interior or single button fastened) with plumb center vertical alignment. "
                    "The chest opening MUST BE 100% EMPTY, hollow, and open showing the jacket's inner lining — ABSOLUTELY ZERO inner shirt, ZERO t-shirt, ZERO necktie, and ZERO fused chest fabric."
                )
                studio_rules_to_use = OUTERWEAR_STUDIO_RULES
        elif is_work_jacket:
            is_jacket_open = (closure_state == "open") or ("unbuttoned" in full_text and "closed" not in full_text)
            c_style = collar_style or "pointed fold-over work collar"
            h_style = hem_style or "straight horizontal workwear hem"
            btn_arr = button_arrangement or "full vertical center button line with metal shank buttons"

            if is_jacket_open:
                isolation_header = (
                    "Generate an empty 3D ghost-mannequin e-commerce studio catalog product photograph (Zara / Myntra fashion hero shot) showing EXCLUSIVELY the standalone "
                    "work / casual jacket floating upright in a direct 0-degree straight front-facing view on a pure solid white background (#FFFFFF). "
                    "The bottom half of the image MUST BE 100% EMPTY, clean pure solid white. "
                    f"CRITICAL JACKET COLLAR & HEM: Reconstruct the authentic {c_style} and {h_style}. ABSOLUTELY DO NOT add suit lapels or pocket squares! "
                    "The front placket hangs open showing the inner jacket lining with zero human body and zero inner shirt fused inside. "
                    "No human body, NO head, NO face, NO hair, NO neck, NO skin, NO arms, NO hands, NO legs, NO feet, and NO pants. "
                )
                closure_item = (
                    f"3. Authentic {c_style} neatly pressed at the neck; front placket open symmetrically showing inner lining; {h_style}."
                )
            else:
                isolation_header = (
                    "Generate an empty 3D ghost-mannequin e-commerce studio catalog product photograph (Zara / Myntra fashion hero shot) showing EXCLUSIVELY the standalone "
                    "work / casual jacket floating upright in a direct 0-degree straight front-facing view on a pure solid white background (#FFFFFF). "
                    "The bottom half of the image MUST BE 100% EMPTY, clean pure solid white. "
                    "CRITICAL JACKET CLOSURE FIDELITY (CLOSED & BUTTONED FRONT): "
                    "The jacket MUST REMAIN FULLY CLOSED AND BUTTONED DOWN THE FRONT CENTER PLACKET exactly as in the reference photo! "
                    "ABSOLUTELY DO NOT open the jacket, DO NOT unbutton the front, and DO NOT carve an open hollow chest aperture down the torso! "
                    f"The front placket with its authentic {btn_arr} runs straight and vertically closed down the center. "
                    f"CRITICAL COLLAR & HEM FIDELITY: Reconstruct the authentic {c_style} and {h_style}. ABSOLUTELY DO NOT add suit lapels or blazer styling! "
                    "Ghost-mannequin hollow interior is ONLY visible at the upper inner collar opening (neck hole showing inner collar and neck lining), open sleeve cuffs, and bottom hem aperture. "
                    "No human body, NO head, NO face, NO hair, NO neck, NO skin, NO arms, NO hands, NO legs, NO feet, and NO pants."
                )
                closure_item = (
                    f"3. Full vertical front button placket ({btn_arr}) fastened completely closed and running plumb down the center; "
                    f"authentic {c_style} neatly shaped at the neck; {h_style}. "
                    "DO NOT add suit lapels, pocket squares, or open chest apertures."
                )
            studio_rules_to_use = WORK_JACKET_STUDIO_RULES
        elif is_ethnic_kurta:
            isolation_header = (
                "Generate an empty 3D ghost-mannequin e-commerce studio catalog product photograph (Myntra / FabIndia / Ajio Fashion hero shot) showing EXCLUSIVELY the standalone "
                "upper-body shirt / top / kurta floating upright in a direct 0-degree straight front-facing view on a pure solid white background (#FFFFFF). "
                "The bottom half below the kurta hem MUST BE 100% EMPTY, clean pure solid white. "
                "CRITICAL ISOLATION RULE: COMPLETELY EXCLUDE, REMOVE, AND DO NOT GENERATE any pants, trousers, churidar, salwar, dupatta, belt, or human body! "
                "No human body, NO head, NO face, NO hair, NO neck, NO skin, NO arms, NO hands, NO legs, NO feet. "
            )

            # Neckline & collarless front slit fidelity
            has_collar_flag = has_collar if has_collar is not None else (
                "collar" in (collar_style or "").lower()
                and not any(k in (collar_style or "").lower() for k in ("none", "collarless", "flat", "round", "slit"))
            )
            neck_shape_str = (neckline_shape or "").lower()
            slit_str = (slit_opening or "").lower()

            if not has_collar_flag:
                neck_closure_item = (
                    "3. CRITICAL FLAT COLLARLESS NECKLINE FIDELITY (STRICTLY ZERO MANDARIN / ZERO STAND COLLAR): "
                    "The garment has an authentic flat, collarless neckline directly matching the reference photo! "
                    "ABSOLUTELY DO NOT generate, paint, or add any mandarin stand collar, band collar, chinese collar, folded shirt collar, or suit lapels! "
                    "The neckline MUST lie completely flat against the hollow chest contour. "
                )
                if "slit" in neck_shape_str or "slit" in slit_str or "slit" in full_text or "keyhole" in neck_shape_str or "notch" in full_text:
                    neck_closure_item += (
                        "AUTHENTIC FRONT SLIT OPENING: Reconstruct the clean, narrow vertical front slit opening extending downwards from the center of the round neckline down the front yoke, framed cleanly by embroidery. The slit is unfastened and clean with ZERO added buttons, ZERO zipper, and ZERO collar stand!"
                    )
                else:
                    neck_closure_item += "Reconstruct the clean curved collarless round neckline opening directly matching reference."
            else:
                c_name = collar_style or "authentic collar"
                neck_closure_item = f"3. Reconstruct the {c_name} directly from reference."

            # Multi-zone Embroidery
            emb_parts = []
            pe_dict = pattern_and_embroidery if isinstance(pattern_and_embroidery, dict) else {}
            pe_regions = pe_dict.get("regions", {}) if isinstance(pe_dict.get("regions"), dict) else {}
            has_emb = pe_dict.get("has_embroidery") if "has_embroidery" in pe_dict else any(
                k in full_text for k in ("embroidery", "embroidered", "threadwork", "zari", "booti", "bootis", "motifs", "floral")
            )
            if has_emb:
                emb_colors = pe_dict.get("embroidery_colors") or []
                c_str = f" in thread colors ({', '.join(emb_colors)})" if emb_colors else ""

                yoke_e = pe_regions.get("neckline_yoke") or "dense floral threadwork framing the round neckline and front slit"
                emb_parts.append(f"1. NECKLINE & YOKE EMBROIDERY: Faithfully preserve the {yoke_e}{c_str} at its exact density, placement, and floral motif shapes.")

                body_m = pe_regions.get("body_motifs") or "small scattered floral motifs / embroidered bootis and floral sprigs across front torso and chest"
                emb_parts.append(f"2. ALL-OVER BODY FLORAL MOTIFS: Reconstruct all {body_m}. ABSOLUTELY DO NOT erase, drop, or replace these small floral motifs with plain unadorned fabric! Maintain their authentic spacing and orientation.")

                bottom_b = pe_regions.get("bottom_border") or (pe_dict.get("border_thickness") or "heavy decorative floral vine embroidery border along the entire bottom hemline")
                emb_parts.append(f"3. HEAVY BOTTOM BORDER EMBROIDERY: Reconstruct the authentic {bottom_b}. Replicate the exact border height, dense floral/vine patterns, and threadwork colors directly matching reference photo. ABSOLUTELY DO NOT remove, crop, or strip this bottom border embroidery!")

                slits_e = pe_regions.get("side_slits") or "matching embroidered border trim or piping along the side slit openings (chaak) and side hem edges"
                emb_parts.append(f"4. SIDE SLIT (CHAAK) EMBROIDERY: Reconstruct authentic side slits with {slits_e}.")

                sleeves_e = pe_regions.get("sleeves_cuffs") or (cuff_design or "matching floral embroidery bands and cuff border detailing at the sleeve openings")
                emb_parts.append(f"5. SLEEVE & CUFF EMBROIDERY: Reconstruct authentic sleeve length and {sleeves_e}.")

                closure_item = (
                    f"{neck_closure_item} "
                    "CRITICAL MULTI-ZONE EMBROIDERY PRESERVATION MANDATE (SAME-TO-SAME REPLICATION): "
                    + " ".join(emb_parts)
                    + " ABSOLUTELY DO NOT simplify complex floral embroidery into plain fabric, and DO NOT alter the original motif arrangements!"
                )
            else:
                closure_item = neck_closure_item

            studio_rules_to_use = ETHNIC_KURTA_STUDIO_RULES
        else:
            isolation_header = (
                "Generate an empty 3D ghost-mannequin e-commerce studio catalog product photograph (Zara / Myntra / Amazon fashion hero shot) showing EXCLUSIVELY the standalone "
                "upper-body shirt / top / kurta floating upright in a direct 0-degree straight front-facing view on a pure solid white background (#FFFFFF). "
                "The bottom half of the image MUST BE 100% EMPTY, clean pure solid white. "
                "CRITICAL ISOLATION RULE: COMPLETELY EXCLUDE, REMOVE, AND DO NOT GENERATE any pants, jeans, trousers, belt, waistline, or legs! "
                "No human body, NO head, NO face, NO hair, NO neck, NO skin, NO arms, NO hands, NO legs, NO feet. "
            )
            if is_pullover:
                neck_p = (neckline_shape or "").lower()
                if any(k in neck_p for k in ("v_neck", "v-neck", "v neck")) or "v-neck" in full_text or "v neck" in full_text:
                    neck_pullover_str = (
                        "CRITICAL V-NECKLINE & CONTRAST COLLAR BAND FIDELITY: Reconstruct the authentic sharp V-shaped collar opening with its genuine contrast ribbed collar trim (e.g. dark green rib-knit V-neck band). "
                        "ABSOLUTELY DO NOT generate a round crewneck, folded collar, or high neck stand! "
                    )
                elif any(k in neck_p for k in ("crew", "round")) or "crew" in full_text:
                    neck_pullover_str = (
                        "CRITICAL CREW NECKLINE FIDELITY: Reconstruct the authentic curved circular crew neckline with its ribbed collar band. "
                        "ABSOLUTELY DO NOT generate a V-neck, polo collar, or mandarin collar! "
                    )
                else:
                    neck_pullover_str = f"Reconstruct authentic athletic neckline opening ({neck_p or 'seamless collar'}). "

                # Contrast shoulder stripes for sports jerseys
                if any(k in full_text for k in ("shoulder stripe", "stripes on shoulder", "shoulder stripes", "parallel stripe", "maroon stripe", "red stripe")):
                    sh_stripes = (
                        "CRITICAL SHOULDER STRIPES FIDELITY: Reconstruct the parallel contrast stripes positioned directly along the top crest of each shoulder, running from the collar base along the shoulder seam to the sleeve head! "
                        "ABSOLUTELY DO NOT shift or move the shoulder stripes onto the bicep, mid-arm, or chest! "
                    )
                else:
                    sh_stripes = ""

                # Contrast sleeve cuff trim
                if cuff_design or any(k in full_text for k in ("cuff trim", "contrast trim", "cuff band", "sleeve trim")):
                    cuff_trim_str = f"CRITICAL SLEEVE CUFF CONTRAST TRIM: Reconstruct matching contrast rib-knit cuff bands ({cuff_design or 'contrast cuff bands'}) at both sleeve openings. "
                else:
                    cuff_trim_str = ""

                closure_item = (
                    "3. PULLOVER SOLID FRONT PANEL (ZERO FULL-LENGTH BUTTONS): This is an athletic pullover T-shirt / sports jersey. "
                    "The front torso across the chest, stomach, and belly MUST BE a solid, continuous, seamless fabric panel. "
                    "ABSOLUTELY NO full-length front buttons, NO vertical button placket running down the front, NO front zipper, and NO button-down shirt opening! "
                    f"{neck_pullover_str}"
                    f"{sh_stripes}"
                    f"{cuff_trim_str}"
                    "The entire chest, stomach, and torso MUST be 100% solid, smooth, seamless pullover fabric."
                )
            else:
                closure_item = (
                    "3. Front placket, buttons, or zipper (if present on the original garment) must run in a plumb, perfectly vertical straight line down the center."
                )
            studio_rules_to_use = UPPER_STUDIO_RULES

        slv_lower = str(sleeve_length or "").strip().lower()
        if not slv_lower:
            if any(k in full_text for k in ("short sleeve", "short sleeves", "short-sleeve", "half sleeve", "half sleeves", "cap sleeve")):
                slv_lower = "short"
            elif any(k in full_text for k in ("sleeveless", "strapless", "tank top", "vest", "armhole")):
                slv_lower = "sleeveless"
            elif any(k in full_text for k in ("three quarter", "three-quarter", "3/4 sleeve", "3/4 sleeves")):
                slv_lower = "three_quarter"
            elif any(k in full_text for k in ("long sleeve", "long sleeves", "full sleeve", "full-length sleeve")):
                slv_lower = "long"

        if any(k in slv_lower for k in ("short", "half", "cap")):
            sleeve_lock_directive = (
                "2. CRITICAL SHORT-SLEEVE ARCHITECTURE (STRICTLY ZERO LONG SLEEVES): "
                "Both sleeves are SHORT SLEEVES ending high at mid-bicep / upper arm with clean open cuff bands! "
                "ABSOLUTELY DO NOT generate, paint, or add full-length sleeves, long sleeves, or wrist cuffs! "
                "The lower sides of the torso below the short sleeves must be completely open and unoccluded with zero sleeve fabric extending down to the wrists."
            )
        elif any(k in slv_lower for k in ("sleeveless", "strapless", "tank", "vest")):
            sleeve_lock_directive = (
                "2. CRITICAL SLEEVELESS ARCHITECTURE (STRICTLY ZERO SLEEVES): "
                "The garment is COMPLETELY SLEEVELESS with clean finished open armhole apertures! "
                "ABSOLUTELY DO NOT generate, paint, or add any sleeves or sleeve cuffs! Zero arm fabric."
            )
        elif any(k in slv_lower for k in ("three_quarter", "3/4", "quarter", "elbow")):
            sleeve_lock_directive = (
                "2. CRITICAL 3/4 SLEEVE ARCHITECTURE: "
                "Both sleeves extend to the forearm below the elbow (three-quarter length) with clean cuff bands."
            )
        else:
            sleeve_lock_directive = (
                "2. Both sleeves must hang straight down symmetrically on both sides along the torso at equal matching angles."
            )

        pose_rectification = (
            "MANDATORY E-COMMERCE POSE STRAIGHTENING: "
            "DO NOT COPY ANY BENT ARM, HAND-IN-POCKET, OR TILTED POSTURE FROM THE REFERENCE PHOTO! "
            "Realign into a pristine symmetrical catalog display: "
            "1. Both shoulders must be at the exact same horizontal height (perfectly level shoulders). "
            f"{sleeve_lock_directive} "
            "NOTE: Symmetrical arm posture strictly preserves asymmetric sleeve decorations, graphics, patches, and stripe counts on their respective observed sides without mirroring or duplicating! "
            f"{closure_item} "
            "4. Bottom hemline must be completely straight and horizontally level across. "
            "5. Empty hollow 3D inner neckline aperture, open sleeve cuffs, and open bottom hem showing the hollow interior with zero human body inside. "
        )

        tailoring_clause = (
            "STRICT COAT/JACKET TAILORING FIDELITY: If the garment is an outerwear coat or suit jacket, you MUST faithfully clone the exact lapel design (whether satin shawl lapel, peak lapel, or notch lapel), exact breast welt pocket with folded pocket square (if present in the photo), exterior flap pockets, button stance, structured shoulder pads, and tailored suiting drape directly from the reference photo without altering the design! "
            if is_blazer_suit
            else (
                "STRICT WORK JACKET FIDELITY: Reconstruct the authentic pointed fold-over work collar, full-length button placket, straight workwear hemline, and exterior patch/flap pockets directly from the reference photo. ABSOLUTELY DO NOT add suit lapels, peak/notch lapels, or pocket squares! "
                if is_work_jacket
                else ""
            )
        )

        # Silhouette styling
        gender_val = (gender_category or "").lower()
        if gender_val == "female" or is_ethnic_kurta:
            sil_clause = (
                "AUTHENTIC FEMININE SILHOUETTE LOCK: Reconstruct the authentic female garment silhouette: gentle natural waist shaping, graceful A-line or straight kurti drape, authentic side slit architecture, and feminine proportions. "
                "ABSOLUTELY DO NOT convert or boxify this garment into a generic, straight, oversized male kurta or men's shirt! "
            )
        elif gender_val == "male":
            sil_clause = "AUTHENTIC MALE SILHOUETTE LOCK: Reconstruct authentic male shoulder width and straight tailored lines. "
        else:
            sil_clause = ""

        # Negative constraints
        neg_parts = [
            "mandarin collar", "stand collar", "band collar", "chinese collar", "folded shirt collar", "suit lapels",
            "missing embroidery", "removed bottom border", "altered neckline", "changed sleeve cuffs", "simplified plain fabric",
            "missing floral motifs", "altered colors", "western business suit", "wrong gender silhouette",
            "masculine boxy cut", "added logos", "distorted patterns", "human skin", "human face", "mannequin body"
        ]
        if any(k in slv_lower for k in ("short", "half", "cap", "sleeveless", "strapless")):
            neg_parts.extend(["long sleeves", "full-length sleeves", "wrist cuffs", "extended sleeves"])
        if is_pullover:
            neg_parts.extend(["vertical button placket", "button-down shirt front", "suit lapels", "henley placket"])
        neg_clause = f"STRICT NEGATIVE CONSTRAINTS (MANDATORY EXCLUSIONS): {', '.join(neg_parts)}."

        garment_lock = (
            "STRICT AUTHENTICITY & DESIGN CLONING (DRESS WAHI REHNA CHAHIYE): "
            "While straightening into the e-commerce studio pose, you MUST preserve the EXACT garment design, silhouette, cut, and fabric texture from the reference photo without altering it! "
            f"{fabric_clause}"
            f"{pattern_lock_clause}"
            f"{logo_clause}"
            f"{tailoring_clause}"
            f"{distinctive_clause}"
            f"{sil_clause}"
            "Faithfully replicate the identical real-world dye color, hue, lightness, textile weave, pattern motifs, collar shape, buttons, placket, and stitching directly from the reference photo. "
            "STRICT COLOR FIDELITY: Retain the authentic real-world colors of all fabric panels, contrast trims, collar borders, and stripes directly from the photo without any artificial hue shift or color substitution."
        )
        return (
            f"{isolation_header} "
            f"{pose_rectification} "
            f"{garment_lock} "
            f"{surface_rejection} "
            f"{neg_clause} "
            f"Exact standalone upper garment to isolate and faithfully reconstruct from reference photo: {desc_clean}. "
            f"{studio_rules_to_use}"
        )

    elif cat in ("pants", "skirt", "churidar", "salwar", "palazzo", "sharara", "pyjama", "pajama"):
        is_ethnic_bottom = (
            cat in ("salwar", "churidar", "palazzo", "sharara", "pyjama", "pajama")
            or any(k in label_clean.lower() for k in ("churidar", "salwar", "palazzo", "sharara", "gharara", "pyjama", "pajama", "ethnic pant", "anarkali pant", "suit pant", "kurta pant", "dhoti"))
            or any(k in full_text for k in ("churidar", "salwar", "palazzo", "sharara", "gharara", "pyjama", "pajama", "ethnic pant", "anarkali pant", "kurti pant", "kurta pant", "dhoti", "anarkali suit", "salwar suit", "punjabi suit"))
        )

        if is_ethnic_bottom:
            # Dynamic subtype classification from observed category, label, trouser_fit & silhouette (NEVER hardcode churidar!)
            fit_norm = (trouser_fit or "").strip().lower()
            sil_norm = str(silhouette or "").strip().lower()
            primary_cues = f"{cat} {label_clean.lower()} {fit_norm} {sil_norm}"
            pe_dict = pattern_and_embroidery if isinstance(pattern_and_embroidery, dict) else {}
            pe_regions = pe_dict.get("regions", {}) if isinstance(pe_dict.get("regions"), dict) else {}
            _raw_bb = str(pe_regions.get("bottom_border") or "").strip()
            if _raw_bb.lower() in ("none", "null", "n/a", "nil", "plain", "zero", "absent", "no border"):
                _raw_bb = ""
            hem_border_desc = (
                _raw_bb
                or (hem_style if hem_style and any(k in hem_style.lower() for k in ("embroid", "zari", "border", "lace", "scallop", "gota")) else None)
            )
            has_bottom_emb = (
                bool(pe_dict.get("has_embroidery"))
                or bool(hem_border_desc)
                or any(k in full_text for k in ("embroid", "zari", "border", "gota", "motif", "sequin", "mirror", "floral hem", "ankle border"))
            )

            is_sharara = any(k in primary_cues for k in ("sharara", "gharara")) or any(k in full_text for k in ("sharara", "gharara"))
            is_palazzo = (not is_sharara) and (
                any(k in primary_cues for k in ("palazzo", "wide_leg", "wide-leg", "wide leg", "flared", "culotte", "baggy"))
                or (any(k in full_text for k in ("palazzo", "wide-leg pant", "wide leg pant", "flared ethnic pant")) and "churidar" not in primary_cues)
            )
            is_salwar = (not is_sharara and not is_palazzo) and (
                any(k in primary_cues for k in ("salwar", "patiala", "afghani", "dhoti", "pleated"))
                or any(k in full_text for k in ("patiala", "afghani salwar", "dhoti pant"))
            )
            is_churidar = (not is_sharara and not is_palazzo and not is_salwar) and (
                "churidar" in primary_cues
                or ("churis" in full_text or "ankle gather" in full_text)
                or ("churidar" in full_text and not any(k in full_text for k in ("straight", "palazzo", "sharara", "wide")))
            )

            if is_sharara:
                ethnic_cut_desc = (
                    "traditional Indian sharara / gharara (fitted cleanly from waist to upper knee, then generously flared "
                    "into voluminous flowing wide-leg pleated lower panels down to wide ankle hems)"
                )
                neg_cut_str = "skinny legs, tight calves, churidar ankle gathers, slim straight trousers, pencil cut"
            elif is_palazzo:
                ethnic_cut_desc = (
                    "traditional Indian wide-leg palazzo pants (generous, relaxed, straight-to-flared wide-cut legs falling "
                    "smoothly down from waist/hips to wide, open horizontal ankle hems)"
                )
                neg_cut_str = "skinny legs, tight calves, tapered ankles, churidar ankle gathers, slim cigarette pants"
            elif is_salwar:
                ethnic_cut_desc = (
                    "traditional Indian salwar (generous pleated ethnic volume through hips and thighs tapering neatly into "
                    "structured bottom ankle cuffs/poncha)"
                )
                neg_cut_str = "skinny jeans, western dress trousers, narrow tight churidar calves"
            elif is_churidar:
                ethnic_cut_desc = (
                    "traditional Indian churidar pants (tapered slim cut along calves with authentic soft ankle gathers / churis at the bottom cuffs)"
                )
                neg_cut_str = "wide flared palazzo legs, baggy trousers"
            else:
                ethnic_cut_desc = (
                    "traditional Indian straight-cut suit pants / ethnic pajama trousers with clean plumb vertical legs, "
                    "matched leg opening width, and authentic fluid drape"
                )
                neg_cut_str = "skinny churidar ankle gathers (unless visible), extreme flare (unless visible)"

            if has_bottom_emb:
                b_txt = hem_border_desc or "dense decorative floral/zari border embroidery along both bottom ankle hems"
                hem_emb_clause = (
                    f"CRITICAL LOWER-HEM EMBROIDERY & BORDER PRESERVATION: Faithfully reconstruct the {b_txt} along BOTH bottom leg cuffs "
                    "at its exact border height, motif pattern, scalloped/straight edge shape, and thread colors matching the reference photo! "
                    "ABSOLUTELY DO NOT erase, simplify, or strip this ankle-hem embroidery into plain solid pants!"
                )
                hem_summary_txt = "with exact observed bottom-hem embroidery/border preserved identically"
            else:
                hem_emb_clause = (
                    "Inspect both bottom ankle hems directly in the reference photo: if decorative floral embroidery, zari border, or trim appears near the cuffs, "
                    "faithfully reconstruct that exact border height and motif; if the cuffs are genuinely plain and solid in the reference photo, keep them clean and plain."
                )
                hem_summary_txt = "preserving any visible bottom-hem embroidery/border identically (or clean seamless hem finish if plain)"

            isolation_header = (
                "Generate an empty 3D ghost-mannequin e-commerce studio catalog product photograph (Myntra / FabIndia / Ajio Fashion hero shot) showing EXCLUSIVELY the standalone "
                f"{ethnic_cut_desc} floating upright in a direct 0-degree straight front-facing view on a pure solid white background (#FFFFFF). "
                "The top half of the image MUST BE 100% EMPTY, clean pure solid white. "
                "CRITICAL ETHNIC WAISTBAND & CONSTRUCTION (ABSOLUTELY ZERO WESTERN FORMAL SUIT TROUSER STYLING): "
                "This is traditional Indian ethnic bottom wear! "
                "The waistband is a clean, smooth ethnic waistband (concealed elasticated waistband or internal drawstring/nada). "
                "ABSOLUTELY DO NOT generate, paint, or add any belt loops, NO waist belt, NO front fly button, NO metal shank button, NO zipper fly placket, and NO pressed vertical suiting creases! "
                "This is NOT a pair of Western formal office trousers or business suit pants! "
                f"Reconstruct clean, authentic Indian ethnic tailoring: seamless smooth front waist, exact leg width and cut from reference, authentic fluid fabric drape, and {hem_summary_txt}. "
                "CRITICAL ISOLATION RULE: ABSOLUTELY DO NOT GENERATE ANY KURTA, ANARKALI, TOP, DUPATTA, SHIRT, SLEEVES, CHEST, TORSO, OR UPPER BODY! "
                "Generate EXCLUSIVELY the standalone ethnic pants by themselves with NO upper body garment attached! "
                "No human body, NO head, NO face, NO hair, NO neck, NO skin, NO arms, NO hands, NO legs, NO feet."
            )

            pose_rectification = (
                "MANDATORY E-COMMERCE POSE STRAIGHTENING: "
                "1. Symmetrical upright presentation: Both pant legs hang straight and symmetrically down along the vertical plumb axis with horizontally level waistband across the top (open 3D hollow waistband aperture) and both ankle cuffs aligned at the exact same horizontal baseline height. "
                f"2. {ethnic_cut_desc}: Smooth natural 3D depth on an invisible 3D ghost mannequin strictly preserving the observed leg volume and hem width without narrowing or exaggerating. "
                f"3. {hem_emb_clause} "
                "4. Clean smooth fabric drape: Zero western ironed suit creases, zero belt loops, zero front button fly. "
                "5. Empty hollow 3D waistband aperture at top and open bottom ankle leg cuffs showing hollow interior with zero human body inside."
            )

            garment_lock = (
                "STRICT AUTHENTICITY & DESIGN CLONING (DRESS WAHI REHNA CHAHIYE): "
                "While straightening the pose into the e-commerce studio display, you MUST preserve the EXACT ethnic bottom wear from the reference photo! "
                f"{fabric_clause}"
                f"{pattern_lock_clause}"
                f"{logo_clause}"
                f"{distinctive_clause}"
                "Faithfully replicate the identical real-world dye color, hue, lightness, smooth fabric weave (silk, cotton, crepe, or rayon), clean seamless front, ankle hem borders/embroidery, and authentic ethnic silhouette directly from the reference photo without altering its cut."
            )

            neg_ethnic_bot = (
                f"STRICT NEGATIVE CONSTRAINTS (MANDATORY EXCLUSIONS): "
                f"{neg_cut_str}, kurta, anarkali, dupatta, shirt, belt loops, waist belt, front fly button, zipper fly, "
                "western formal suit creases, human skin, human legs, feet, shoes, background shadows."
            )

            return (
                f"{isolation_header} "
                f"{pose_rectification} "
                f"{garment_lock} "
                f"{surface_rejection} "
                f"{neg_ethnic_bot} "
                f"Exact standalone ethnic bottom wear to isolate and faithfully reconstruct from reference photo: {desc_clean}. "
                f"{ETHNIC_BOTTOM_STUDIO_RULES}"
            )
        isolation_header = (
            "Generate an empty 3D ghost-mannequin e-commerce studio catalog product photograph (Zara / Myntra / Amazon fashion hero shot) showing EXCLUSIVELY the standalone "
            "lower-body pants / trousers / chinos / jeans / shorts / skirt floating upright in a direct 0-degree straight front-facing view on a pure solid white background (#FFFFFF). "
            "The top half of the image MUST BE 100% EMPTY, clean pure solid white. "
            "CRITICAL ISOLATION RULE: ABSOLUTELY DO NOT GENERATE ANY SHIRT, TOP, T-SHIRT, JACKET, COLLAR, SHOULDERS, SLEEVES, CHEST, TORSO, OR UPPER BODY! "
            "Generate EXCLUSIVELY the standalone lower garment by itself with NO upper body garment attached! "
            "No human body, NO head, NO face, NO hair, NO neck, NO skin, NO arms, NO hands, NO legs, NO feet. "
        )

        # Proportion & Fit Derivation
        fit_norm = (trouser_fit or "").strip().lower()
        is_straight = (
            "straight" in fit_norm
            or (any(k in full_text for k in ("straight-leg", "straight leg", "straight fit", "classic straight"))
                and not any(k in fit_norm for k in ("baggy", "wide", "loose")))
        )
        is_slim = not is_straight and (
            any(k in fit_norm for k in ("slim", "skinny", "tapered"))
            or any(k in full_text for k in ("slim fit", "skinny fit", "tapered fit"))
        )
        is_baggy = not is_straight and not is_slim and (
            any(k in fit_norm for k in ("baggy", "skater", "ultra-baggy", "ultra wide", "wide-leg", "wide leg", "roomy"))
            or any(k in full_text for k in ("baggy", "skater", "ultra-baggy", "ultra wide", "wide-leg", "wide leg", "roomy"))
        )
        is_roomy = not is_straight and not is_slim and not is_baggy and (
            any(k in fit_norm for k in ("relaxed", "loose"))
            or any(k in full_text for k in ("relaxed fit", "loose fit"))
        )

        if is_baggy:
            knee_desc = "Generous, unconstricted room through the knee with straight, wide continuation from the thigh"
            if panels_list:
                knee_desc += f", accommodating the visible {', '.join(panels_list)}"
            fit_clause = (
                "MANDATORY ULTRA-BAGGY / WIDE-LEG FIT PROPORTIONS: Reconstruct the voluminous, wide-cut skater silhouette with generous proportion throughout: "
                "1. THIGH ROOM: Substantial, voluminous room through the thigh relative to the waistband. "
                f"2. KNEE ROOM: {knee_desc}. "
                "3. HEM OPENING: Wide, cavernous leg openings at the bottom falling straight and unconstricted. "
                "4. RELAXING SHOE FOLDS: Allow any bunched accordion folds or stacking breaks caused by the wearer's shoes or stance in the worn photo to RELAX into a clean, smooth, vertically extended wide drape in this standalone image, while strictly preserving the authentic wide hem opening diameter and voluminous proportions! "
                "ABSOLUTELY DO NOT narrow, taper, or compress these baggy legs into standard slim or tapered pants!"
            )
        elif is_roomy:
            fit_clause = (
                "ROOMY / WIDE-LEG FIT FIDELITY: Reconstruct the generous roomy cut through the thighs, knee room, and wide leg openings at the hem directly matching the reference photo. "
                "ABSOLUTELY DO NOT narrow, taper, or compress the wide/roomy legs into skinny or standard straight pants! Preserve authentic fabric drape, fabric volume, and natural silhouette on an invisible 3D ghost mannequin."
            )
        elif is_straight:
            fit_clause = (
                "STRAIGHT-LEG FIT FIDELITY: Reconstruct classic straight-leg cut with plumb vertical leg drape and uniform width from knee to hem directly matching the reference photo."
            )
        elif is_slim:
            fit_clause = (
                "SLIM-FIT FIDELITY: Reconstruct tailored slim cut following the leg contours with clean tapered drape."
            )
        else:
            fit_clause = (
                "AUTHENTIC CUT & SILHOUETTE FIDELITY: Preserve the authentic cut, thigh room, knee volume, and leg opening width directly from the reference photo without alteration."
            )

        # Wash & Finish Derivation
        wash_norm = (wash_and_finish or "").strip().lower()
        is_explicitly_solid_or_unfaded = any(k in wash_norm for k in ("solid", "uniform", "raw", "clean rinse", "no fading", "unfaded", "plain")) or any(
            k in full_text for k in ("solid black", "uniform black", "solid raw", "raw indigo", "solid dark", "no fading", "zero fading", "unwashed")
        )
        has_visible_fading = not is_explicitly_solid_or_unfaded and (
            any(k in wash_norm for k in ("fade", "faded", "stone", "stonewash", "whiskering", "distressed", "vintage", "wash gradient"))
            or any(k in full_text for k in ("stone wash", "stonewash", "faded", "knee fading", "thigh fading", "whiskering", "distressed wash", "vintage wash"))
        )

        if is_explicitly_solid_or_unfaded:
            color_cue = "black" if "black" in full_text else ("raw indigo" if "indigo" in full_text else "fabric")
            wash_clause = (
                f"AUTHENTIC UNIFORM DYE & FINISH: Reconstruct the authentic solid uniform {color_cue} dye with consistent tone across all panels, seams, and waistband. "
                "STRICTLY ZERO artificial fading, ZERO stone wash gradients, ZERO distressing, and ZERO whiskering."
            )
        elif has_visible_fading:
            knee_highlight = " and over the knee panels" if panels_list else ""
            wash_desc = wash_and_finish.strip() if (wash_and_finish and wash_and_finish.strip() and not any(k in wash_norm for k in ("none", "plain"))) else "observed vintage stonewash fading"
            wash_clause = (
                f"AUTHENTIC WASH & WEAR DISTRIBUTION: Faithfully preserve the {wash_desc}: "
                f"prominent localized wash highlights concentrated over high-contact wear areas along the mid-thighs{knee_highlight}, "
                "framed by richer baseline dye along the outseams, inseams, waistband, and lower cuffs. "
                "Do NOT homogenize or flatten into uniform dark raw fabric, and do NOT distort the observed wash gradient distribution!"
            )
        elif wash_norm and not any(k in wash_norm for k in ("none", "plain")):
            wash_clause = (
                f"AUTHENTIC DYE & WEAVE: Reconstruct the {wash_and_finish}. Preserve authentic real-world dye tone and fabric twill weave directly from the reference photo."
            )
        else:
            wash_clause = (
                "AUTHENTIC DYE & WEAVE: Preserve the authentic real-world dye tone and fabric twill weave directly from the reference photo."
            )

        feature_preservation = []
        if panels_list:
            feature_preservation.append("knee panels")
        if loops_list:
            feature_preservation.append("utility loops")
        feature_preservation.append("authentic fabric drape")
        preservation_text = ", ".join(feature_preservation)

        pose_rectification = (
            "MANDATORY E-COMMERCE POSE STRAIGHTENING (OVERRIDE HUMAN BODY POSE): "
            "DO NOT COPY THE MODEL'S CROOKED WALKING POSE, BENT KNEE, BOWED LEGS, OR ASYMMETRIC STANCE FROM THE REFERENCE PHOTO! "
            "Straighten the trousers into a pristine symmetrical e-commerce 3D ghost-mannequin catalog presentation: "
            "1. SYMMETRICAL UPRIGHT PRESENTATION: Both trouser legs hang symmetrically down along the vertical plumb axis with horizontally level waistband across the top (open 3D hollow waistband aperture) and both ankle cuffs aligned at the exact same horizontal baseline height. "
            f"2. {fit_clause} "
            f"3. {wash_clause} "
            "4. HEM OPENING & FABRIC VOLUME: Reconstruct the bottom hem opening width and fabric drape indicated by the visible leg opening above the shoes. Both bottom leg cuffs must align at the exact same horizontal baseline height. "
            f"5. NATURAL 3D MANNEQUIN VOLUME: Filled out with smooth, natural cylindrical 3D depth as if fitted on an invisible 3D mannequin, while strictly preserving {preservation_text}."
        )

        garment_lock = (
            "STRICT AUTHENTICITY & DESIGN CLONING (DRESS WAHI REHNA CHAHIYE): "
            "While straightening the pose into the e-commerce studio display, you MUST preserve the EXACT garment from the reference photo without altering it! "
            f"{fabric_clause}"
            f"{logo_clause}"
            f"{distinctive_clause}"
            "Faithfully replicate the identical real-world dye color, hue, lightness, smooth fabric weave, textile texture, seams, authentic waistband, front closure (retaining belt loops and front button/fly on jeans/chinos), and pockets directly from the reference photo without changing the garment."
        )
        return (
            f"{isolation_header} "
            f"{pose_rectification} "
            f"{garment_lock} "
            f"{surface_rejection} "
            f"Exact standalone lower garment to isolate and faithfully reconstruct from reference photo: {desc_clean}. "
            f"{LOWER_STUDIO_RULES}"
        )

    elif cat in ("saree", "sari"):
        isolation_header = (
            "Generate a pristine e-commerce studio catalog product photograph (Myntra / Nalli / Sabhyasachi fashion hero shot) showing EXCLUSIVELY the standalone "
            "traditional Indian Saree gracefully draped in a symmetrical vertical cascade on an invisible 3D ghost drape form on a pure solid white background (#FFFFFF). "
            "CRITICAL SAREE PRESERVATION: Reconstruct the complete saree body, pleated lower fall, diagonal pallu drape, ornate zari/embroidered borders, and end pallu motifs directly from the reference photo! "
            "ABSOLUTELY DO NOT convert the saree into a dress, lehenga, kurta, or pants. "
            "No human body, NO head, NO face, NO hair, NO neck, NO skin, NO arms, NO hands, NO feet."
        )
        pose_rectification = (
            "MANDATORY E-COMMERCE POSE STRAIGHTENING: "
            "1. Centered upright symmetrical drape display facing the camera straight-on. "
            "2. Sharp vertical pleats flowing smoothly to the floor hem and ornate pallu cascading gracefully with clear zari borders intact. "
            "3. Floating standalone on pure white background (#FFFFFF) with zero human model."
        )
        garment_lock = (
            "STRICT AUTHENTICITY & DESIGN CLONING: "
            f"{fabric_clause}"
            f"{logo_clause}"
            f"{pattern_lock_clause}"
            f"{distinctive_clause}"
            "Faithfully replicate the identical base silk/georgette color, contrast border color, zari motifs, pallu detailing, and weave luster directly from the reference photo."
        )
        return (
            f"{isolation_header} "
            f"{pose_rectification} "
            f"{garment_lock} "
            f"{surface_rejection} "
            f"Exact standalone saree to isolate and faithfully reconstruct from reference photo: {desc_clean}. "
            f"{FULL_OUTFIT_STUDIO_RULES}"
        )

    else:
        isolation_header = (
            "Generate a perfectly straight 0-degree direct front-facing empty 3D ghost-mannequin e-commerce studio product photograph (Zara / Myntra catalog hero shot) showing the standalone "
            "outfit floating upright on a pure solid white background (#FFFFFF), with completely NO person, NO model, NO skin, NO human body. "
        )
        pose_rectification = (
            "MANDATORY E-COMMERCE POSE STRAIGHTENING: "
            "DO NOT COPY ANY WALKING POSE, TILTED HIP, OR BENT ARM FROM THE REFERENCE PHOTO! "
            "Straighten the outfit into a perfectly plumb, symmetrical 0-degree direct frontal e-commerce studio catalog hero photograph with level horizontal shoulders, symmetrical silhouette, and smooth 3D hollow ghost mannequin volume. "
        )
        garment_lock = (
            "STRICT AUTHENTICITY & DESIGN CLONING (DRESS WAHI REHNA CHAHIYE): "
            "While straightening into the e-commerce studio pose, you MUST preserve the EXACT garment from the reference photo without altering it! "
            f"{fabric_clause}"
            f"{logo_clause}"
            f"{pattern_lock_clause}"
            f"{distinctive_clause}"
            "Faithfully replicate the identical real-world color, hue, fabric weave, textile texture, embroidery, prints, and construction directly from the reference photo without changing the garment."
        )
        return (
            f"{isolation_header} "
            f"{pose_rectification} "
            f"{garment_lock} "
            f"{surface_rejection} "
            f"Exact standalone garment to reconstruct from reference photo: {desc_clean}. "
            f"{FULL_OUTFIT_STUDIO_RULES}"
        )


def _fallback_garment_plan(target_garment: str = "all", studio_styling: str = "") -> list[dict[str, Any]]:
    """Deterministic fallback prompt if OpenAI API key is absent or unavailable."""
    t = (target_garment or "all").strip().lower()
    if t == "tie":
        raise RuntimeError("Cloth Studio could not verify whether a tie is visible. Please retry.")
    mapping = {
        "upper_clothes": (
            "upper_clothes",
            "Top / Shirt / Upper Garment",
            "the upper-body garment (top, shirt, kurta, jacket, or blouse) with its exact original colors, microscopic fabric weave, and print motifs",
            "fine combed cotton single jersey knit or crisp poplin weave",
            "matte natural finish",
            False,
            "none (plain solid unbranded fabric with zero added logos)",
        ),
        "pants": (
            "pants",
            "Pants / Jeans / Lower Garment",
            "the lower-body trousers, pants, or jeans with original color, authentic twill weave, and tailored fit",
            "heavy diagonal cotton twill or authentic denim slub weave",
            "matte natural finish",
            False,
            "none (plain unbranded waistband and legs with zero added logos)",
        ),
        "dress": (
            "dress",
            "Dress / Kurta / Full Outfit",
            "the full-length dress, kurta, or outfit preserving exact original prints, embroidery, fabric drape, and neckline",
            "fluid silk, georgette, or fine woven textile with authentic drape and micro-texture",
            "subtle natural luster",
            False,
            "none (authentic embroidery/prints only with zero brand logos)",
        ),
        "skirt": (
            "skirt",
            "Skirt / Lower Garment",
            "the standalone skirt preserving exact length, hem sweep, waistband, and authentic textile drape",
            "fluid woven textile with authentic micro-grain",
            "matte natural finish",
            False,
            "none (plain solid fabric with zero added logos)",
        ),
        "saree": (
            "saree",
            "Saree / Traditional Ensemble",
            "the complete saree ensemble with authentic pallu drape, border zari work, pleats, and matching blouse",
            "pure silk or rich woven georgette with metallic zari threads",
            "delicate natural silk luster",
            False,
            "none (traditional zari borders only with zero brand logos)",
        ),
        "lehenga": (
            "lehenga",
            "Lehenga Ensemble",
            "the complete lehenga ensemble with intricate embroidery, borders, and authentic fabric drape",
            "rich brocade jacquard or silk-blend with raised zari threadwork",
            "luminous festive luster",
            False,
            "none (traditional embroidery only with zero brand logos)",
        ),
    }
    cat, label, desc, tex, finish, has_lg, lg_desc = mapping.get(
        t,
        (
            "dress",
            "Studio Garment",
            "the primary garment worn by the person preserving exact original colors, textile weave, and print motifs",
            "fine woven textile with authentic texture and drape",
            "natural matte finish",
            False,
            "none (plain unbranded fabric with zero added logos)",
        ),
    )
    return [
        {
            "category": cat,
            "recognized_label": label,
            "garment_description": desc,
            "fabric_texture": tex,
            "surface_finish": finish,
            "has_logo": has_lg,
            "logo_and_graphics": lg_desc,
            "collar_style": None,
            "closure_state": None,
            "closure_type": None,
            "button_arrangement": None,
            "hem_style": None,
            "outerwear_type": None,
            "trouser_fit": None,
            "wash_and_finish": None,
            "distinctive_details": None,
            "asymmetric_features": None,
            "prompt": _build_final_prompt(
                garment_description=desc,
                category=cat,
                recognized_label=label,
                fabric_texture=tex,
                surface_finish=finish,
                has_logo=has_lg,
                logo_and_graphics=lg_desc,
            ),
            "prompt_source": "default_fallback",
            "studio_styling": studio_styling,
        }
    ]


def _consolidate_single_outfit_with_dupatta(
    items: list[dict[str, Any]],
    target_norm: str = "all",
) -> list[dict[str, Any]]:
    """Keep single full-length one-piece outfits (e.g. Anarkali/gown/maxi dress) paired with a dupatta
    as ONE unified studio item so both the outfit and draped dupatta render together in a single image.

    Multi-piece sets that also include separate lower garments (palazzo, salwar, churidar, pants, skirt,
    or lehenga skirt) stay split into separate items.
    """
    if target_norm not in ("all", "dress") or len(items) < 2:
        return items

    dupatta_cats = {"dupatta", "stole", "scarf", "shawl", "wrap"}
    apparel_cats = {
        "dress", "gown", "evening_gown", "ball_gown", "maxi_dress", "sundress", "frock", "robe",
        "upper_clothes", "kurta", "kurti", "pants", "skirt", "saree", "sari", "lehenga", "tie",
        "dupatta", "scarf", "stole", "shawl", "wrap", "churidar", "salwar", "palazzo",
        "sharara", "gharara", "pyjama", "pajama",
    }

    dupattas: list[dict[str, Any]] = []
    other_apparel: list[dict[str, Any]] = []
    ignored: list[dict[str, Any]] = []

    for it in items:
        c = str(it.get("category", "")).strip().lower()
        if c in dupatta_cats:
            dupattas.append(it)
        elif c in apparel_cats:
            other_apparel.append(it)
        else:
            ignored.append(it)

    if len(dupattas) < 1 or len(other_apparel) != 1:
        return items

    primary = dict(other_apparel[0])
    p_cat = str(primary.get("category", "")).strip().lower()
    sil_raw = primary.get("silhouette")
    p_sil = str(sil_raw.get("silhouette_type", "") if isinstance(sil_raw, dict) else (sil_raw or "")).lower()
    p_len = str(sil_raw.get("garment_length", "") if isinstance(sil_raw, dict) else primary.get("garment_length", "")).lower()
    p_text = (
        f"{primary.get('recognized_label', '')} {primary.get('garment_description', '')} "
        f"{primary.get('garment_subtype', '')} {p_sil} {p_len}"
    ).lower()

    is_single_full_outfit = (
        p_cat in ("dress", "gown", "evening_gown", "ball_gown", "maxi_dress", "sundress", "frock", "robe")
        or (
            p_cat in ("upper_clothes", "kurta", "kurti")
            and any(k in p_text for k in ("anarkali", "gown", "maxi dress", "floor-length", "floor length"))
        )
    )
    if not is_single_full_outfit:
        return items

    dup_descriptions: list[str] = []
    for d in dupattas:
        d_txt = str(d.get("garment_description") or d.get("recognized_label") or "").strip()
        if d_txt:
            dup_descriptions.append(d_txt)
    dup_desc_joined = "; ".join(dup_descriptions) or "matching draped dupatta with border trim"

    # Compute union bounding box across primary dress and dupatta(s) so neither skirt nor drape is cropped
    valid_boxes = [
        [float(v) for v in it["box_2d"]]
        for it in ([primary] + dupattas)
        if isinstance(it.get("box_2d"), (list, tuple)) and len(it["box_2d"]) == 4
    ]
    if valid_boxes:
        is_unit_scale = all(0.0 <= v <= 1.0 for b in valid_boxes for v in b)
        if is_unit_scale:
            valid_boxes = [[v * 1000.0 for v in b] for b in valid_boxes]
        merged_box = [
            int(round(min(b[0] for b in valid_boxes))),
            int(round(min(b[1] for b in valid_boxes))),
            int(round(max(b[2] for b in valid_boxes))),
            int(round(max(b[3] for b in valid_boxes))),
        ]
        primary["box_2d"] = merged_box

    base_label = str(primary.get("recognized_label") or "Full-Length Outfit").strip()
    if "dupatta" not in base_label.lower() and "stole" not in base_label.lower():
        base_label = f"{base_label} with Draped Dupatta"

    base_desc = str(primary.get("garment_description") or base_label).strip().rstrip(".")
    if "dupatta" not in base_desc.lower():
        base_desc = (
            f"{base_desc}. Paired together in this single unified outfit look with its matching draped dupatta: "
            f"{dup_desc_joined}."
        )
    else:
        base_desc = f"{base_desc}. Draped dupatta detail: {dup_desc_joined}."

    primary["category"] = "dress"
    primary["recognized_label"] = base_label
    primary["garment_description"] = base_desc
    primary["includes_dupatta"] = True
    primary["dupatta_description"] = dup_desc_joined
    primary["is_part_of_ensemble"] = False
    primary["ensemble_role"] = "standalone"
    primary["matching_set_id"] = None

    logger.info(
        "Consolidated single-piece outfit '%s' + %d dupatta item(s) into ONE unified studio item.",
        base_label,
        len(dupattas),
    )
    return [primary] + ignored


def _overlapping_garment_boxes(first: tuple[int, ...], second: tuple[int, ...]) -> bool:
    left, top, right, bottom = first
    other_left, other_top, other_right, other_bottom = second
    overlap = max(0, min(right, other_right) - max(left, other_left)) * max(
        0, min(bottom, other_bottom) - max(top, other_top)
    )
    first_area = (right - left) * (bottom - top)
    second_area = (other_right - other_left) * (other_bottom - other_top)
    return overlap >= 0.8 * min(first_area, second_area) and overlap >= 0.4 * max(first_area, second_area)


def analyze_garment_and_build_prompts(
    image_rgb: Image.Image,
    target_garment: str = "all",
    custom_prompt: str | None = None,
    allow_jewelry: bool = False,
) -> list[dict[str, str]]:
    """Analyze a model-worn photo using ChatGPT Vision and build Qwen generation prompts.

    Args:
        image_rgb: Original model-worn PIL RGB image.
        target_garment: Optional category filter ('all', 'upper_clothes', 'pants', 'dress', 'skirt', 'saree', 'lehenga').
        custom_prompt: Optional caller-supplied catalog presentation instructions.
        allow_jewelry: Whether jewelry items are permitted in this prompt builder (default False for Cloth API).

    Returns:
        List of garment prompt dicts: [{category, recognized_label, garment_description, prompt, prompt_source}].
    """
    if not allow_jewelry and is_jewelry_domain(target_garment):
        raise ValueError(
            "Jewelry categories are not supported on the Cloth API. Please use POST /api/generate-jewelry."
        )

    studio_styling = (custom_prompt or "").strip()
    if allow_jewelry and studio_styling:
        cat = target_garment if target_garment and target_garment != "all" else "dress"
        return [
            {
                "category": cat,
                "recognized_label": "Custom Garment Extraction",
                "garment_description": custom_prompt.strip(),
                "prompt": f"{custom_prompt.strip()} {COMMON_STUDIO_RULES}",
                "prompt_source": "custom_prompt",
            }
        ]

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        logger.warning("OPENAI_API_KEY is not set; using default garment prompt fallback.")
        return _fallback_garment_plan(target_garment, studio_styling)

    model_name = os.getenv("OPENAI_VISION_MODEL", "gpt-4o-mini").strip()
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    b64_jpeg = _encode_image_for_vision(image_rgb, max_edge=2048, quality=95)

    target_norm = (target_garment or "all").strip().lower()
    if target_norm == "upper_clothes":
        user_instruction = (
            "Analyze ONLY the UPPER-BODY garment (shirt, t-shirt, top, kurta, jacket) in this image. "
            "Completely IGNORE and exclude any pants, jeans, trousers, or bottom wear. "
            "STRICT BACKGROUND & FOLDING RULE: If the clothing is placed on a bedsheet, mattress, blanket, floor, or table, "
            "the bedsheet / floor is 100% BACKGROUND. Do NOT mistake bedsheet patterns for garment motifs! "
            "CRITICAL DE-FOLDING & UNWRAPPING: If the garment is folded (e.g. folded diagonally into a triangle, only one sleeve visible, or rotated sideways on a bed), "
            "you MUST detect that it is folded and instruct the full unfolding into a complete, symmetrical 3D ghost mannequin with BOTH matching sleeves, complete torso, and level hemline. "
            "CRITICAL COLOR & FABRIC FIDELITY: Identify the EXACT real-world dye shade, darkness, and saturation. If it is dark, muted, dusty, or desaturated (e.g., dusty army-olive, slate-khaki, deep moss), describe that exact deep muted matte shade without brightening or oversaturating. "
            "CRITICAL SILHOUETTE (PULLOVER T-SHIRT / JERSEY vs SHIRT): If this is a T-shirt, athletic jersey, or polo, it is a PULLOVER! The entire front torso must be a solid, seamless continuous panel of fabric with ZERO buttons running down the chest/stomach. "
            "MANDATORY CHEST EMBLEM & LOGO AUDIT: Inspect both sides of the chest independently! If brand logos (e.g., Nike, Adidas, Puma, etc.) or team/club crests are visible on either or both sides of the chest, you MUST describe each emblem's exact brand name, placement, and colors so no emblem is dropped. If the chest is plain, state 'plain chest with no logos'. "
            "CRITICAL ACCENT COLOR ACCURACY: Forensic-analyze the exact colors of collar trim, stripes, patterns, and sleeve cuffs directly from visible pixels without shifting or substituting hues. "
            "STRICT SPOTLESS FABRIC & SHADOW REJECTION: The fabric (especially on both sleeves) must be completely clean with ZERO dark smudges, ZERO dirty gray airbrush patches, and ZERO shadow bleed from bedsheets or fold crevices. Any dark collar/cuff trim must stay strictly at the outer edge hem. "
            "CRITICAL POSE STRAIGHTENING (E-COMMERCE CATALOG STANDARD): Reconstruct with level horizontal shoulders, symmetrical hanging sleeves along both sides at matching angles, and vertical plumb alignment, while preserving the exact original fabric, color, prints, and collar ('dress wahi rehna chahiye')."
        )
    elif target_norm in ("pants", "skirt"):
        user_instruction = (
            "Analyze ONLY the LOWER-BODY garment (pants, jeans, trousers, shorts, skirt) in this image. "
            "Completely IGNORE and exclude any upper-body shirt, top, or kurta. "
            "STRICT BACKGROUND RULE: If placed on a bedsheet, blanket, or floor, IGNORE the bedsheet completely. "
            "CRITICAL COLOR & FABRIC FIDELITY: Identify the EXACT real-world dye wash, darkness, and saturation level without altering the color. "
            "CRITICAL POSE STRAIGHTENING (E-COMMERCE CATALOG STANDARD): In e-commerce ghost mannequin catalog shots, the pant MUST NOT have bent knees or tilted legs! Explicitly command both legs to be straightened out completely to hang vertically parallel to each other side-by-side with zero knee bend and zero walking tilt, with horizontally level waistband across the top and level ankle cuffs, while preserving the exact original fabric, color, pockets, and stitching ('dress wahi rehna chahiye')."
        )
    elif target_norm == "tie":
        user_instruction = "Inventory only visibly identifiable standalone neckties or bow ties."
    elif target_norm in ("dress", "saree", "lehenga"):
        user_instruction = (
            f"Analyze the full {target_norm} in this image. "
            "STRICT BACKGROUND RULE: If placed on a bedsheet, blanket, or floor, IGNORE the background bedsheet completely. "
            "CRITICAL COLOR & FABRIC TEXTURE FIDELITY: Inspect microscopic textile weave (mulberry silk, fluid satin, georgette, chiffon, velvet, linen slubs, brocade zari, cotton cambric). Describe exact fabric texture, surface sheen, and drape weight. "
            "CRITICAL EMBROIDERY & LOGO AUDIT: Distinguish authentic traditional embroidery, zari borders, prints, and embellishments from modern logos. If plain, declare 'strictly zero logos or brand marks'. If embroidered, specify exact zari motifs and thread colors. "
            "CRITICAL POSE STRAIGHTENING: Reconstruct in a plumb, symmetrical 0-degree straight e-commerce studio catalog display while preserving all authentic garment details."
        )
    else:  # "all"
        user_instruction = (
            "Analyze the item(s) in this image for exact 3D studio catalog reconstruction. "
            "CRITICAL DOMAIN DISCRIMINATION & 85% PROMINENCE RULE (APPAREL vs JEWELRY): "
            "1. PRIMARY APPAREL & ACCESSORIES LOCK: If the photo shows a model or person wearing APPAREL (dress, kurta, top, suit, shirt, pants, saree, lehenga, tie), "
            "   extract the clothing and apparel accessory items! "
            "   FORMALWEAR INVENTORY: A visible coat, shirt and trousers give three entries. A visibly identifiable "
            "   standalone necktie or bow tie adds a fourth entry. Inventory a visible waistcoat independently as well. "
            "   Base the count on visible pieces, including identifiable partly covered layers. Describe only the "
            "   selected garment in each entry and use its own tight box. "
            "   CRITICAL ETHNIC SUIT / SINGLE OUTFIT EXTRACTION MANDATE: "
            "   - CASE A (Single One-Piece Outfit with Draped Dupatta — e.g. Floor-Length Anarkali Gown / Maxi Dress + Dupatta with NO separate pants/palazzo/salwar/skirt): "
            "     Emit ONE SINGLE entry ONLY: category 'dress', includes_dupatta: true, is_part_of_ensemble: false, box_2d framing BOTH the entire full-length outfit AND draped dupatta together! Describe both the gown/dress and the draped dupatta in garment_description. "
            "   - CASE B (Multi-Piece Indian Ethnic Suit — Kurta/Kameez + Palazzo/Sharara/Salwar/Churidar/Pants + optional Dupatta, OR Lehenga + Choli + Dupatta, OR Saree + Blouse): "
            "     Extract each distinct visible piece separately with its OWN PRECISE bounding box: "
            "       * Entry 1: Kurta / Tunic (category 'upper_clothes'), box_2d tightly around the kurta/torso [e.g. ymin=100..200, ymax=700..800]. "
            "       * Entry 2: Matching Bottom (category 'palazzo' | 'sharara' | 'salwar' | 'churidar' | 'pants'), box_2d tightly around the lower legs and ankle hems [e.g. ymin=550..720, ymax=960..1000]! "
            "       * Entry 3 (if visibly worn): Dupatta / Scarf (category 'dupatta'), box_2d tightly around the draped dupatta fabric [e.g. ymin=150..200, ymax=850..950]! "
            "   STRICTLY IGNORE and DO NOT extract any casual/incidental jewelry (such as small rings on fingers, ear studs, thin bracelets, wrist threads) worn by the model. "
            "   Allowed categories include 'dress', 'upper_clothes', 'pants', 'saree', 'lehenga', 'skirt', 'tie', 'scarf', 'dupatta'. "
            + (
                "2. STANDALONE JEWELRY SHOWCASE: ONLY if the photo is a dedicated macro jewelry showcase (NOT a casual accessory on a clothed person): "
                "   - If a dedicated jewelry set (e.g. Necklace AND matching Earrings on display): return multiple entries (necklace, earrings, ring). "
                "   - If single jewelry item: categorize strictly as 'necklace', 'earrings', 'ring', or 'bangles' with high-precision gemologist deconstruction. "
                "   - Enforce >= 85% prominence: only extract jewelry if it is the primary hero subject with >= 85% visual clarity and prominence. "
                if allow_jewelry
                else "2. Exclude all jewelry regardless of size or prominence. "
            )
            + "3. For every detected apparel item record its textile weave and dye darkness. "
            "   CRITICAL PULLOVER vs SHIRT & COLOR LOCK: If it is a T-shirt, athletic jersey, or polo, classify it strictly as a PULLOVER with a solid seamless front panel (ZERO buttons down torso). Inspect both sides of the chest for any authentic brand logos, crests, or emblems and describe all of them without omitting any. "
            "   CRITICAL DE-FOLDING & SPOTLESS FABRIC: If the garment is folded diagonally or crumpled on a bed/floor, command full de-folding into a complete symmetrical 3D garment with pristine unsmudged sleeves. "
            "4. Surface Rejection: If placed on a bedsheet, blanket, table, or floor, the surface is 100% BACKGROUND."
        )
    user_instruction += (
        " CONSTRUCTION-BASED INVENTORY: Count independent wearable garments from visible seams, openings, "
        "waistbands, hems and layer boundaries, never from wearer gender or a fixed outfit template. "
        "A connected dress, jumpsuit, romper or dungaree is one garment even with panels or a waist seam. "
        "A separate top and jeans/skirt are two garments even when their fabric and color match. "
        "Keep each visible jacket, waistcoat, shirt, bottom and detachable drape independent. "
        "A separate waistband and upper-garment hem identify two products in a worn outfit, flat lay or studio layout. "
        "A sleeveless waistcoat can overlap a shirt; the shirt's sleeves belong only to the shirt. For trousers, "
        "keep upper layers out of the garment description and its box, even if their sleeves reach the waistband. "
        "Do not split sleeves, collars, attached belts, embroidery panels or attached capes into garments. "
        "Use the existing single full-length dress with draped dupatta presentation exception only when "
        "there is evidence of a one-piece primary garment; length alone does not prove one-piece construction. "
        "For each item record visible_regions, occluded_regions and unknown_attributes; do not describe "
        "hidden construction as observed fact or infer garment cut from the wearer's gender. "
        'Set "cropped_by_frame" true when the image boundary cuts through the garment and leaves its true '
        "hem, cuff, or other edge outside the photo. In that case describe the visible portion only. "
        "PER-ITEM FIDELITY AUDIT: Record exact visible silhouette, rise, waistband, hip/thigh/knee/hem "
        "proportions, length, closures, pocket positions, seams and stitching. For denim distinguish "
        "cut from wash: preserve taper/flare and actual wash gradients, whiskering, distressing and raw hems. "
        "Describe observed weave, thickness, sheen, transparency and drape without guessing fibre composition. "
        "Preserve dye shade and each region's actual colors, motif scale, spacing and asymmetric details. "
        "Record every visible patch, badge, logo and embroidery with image-left/image-right position, "
        "size and readable text; never guess a brand or unreadable lettering. Plain visible regions stay plain; "
        "an occluded region is unknown, not confirmed plain. Do not transfer another garment's details. "
        "Give every item its own tight box_2d and detailed description. Inventory all visible components "
        "before writing descriptions so later layers are not omitted. For all-mode, reconcile the final garments "
        "array against every distinct visible layer at each opening. Emit each physical item once, even when "
        "its visible portions are disconnected by overlapping clothes. Use scarf for a standalone scarf and reserve "
        "dupatta for a positively identified dupatta. Include partially visible items with identifiable boundaries. "
        "Trace each layer from collar or waistband to its own visible edges before attributing details. "
        "Distinguish coat lining from a separate inner jacket. Record how the actual front edges meet or diverge. "
        "Visible buttons on one side of a gap do not establish fastening. Mark obscured lapels, buttons and pocket "
        "openings as unknown. Describe fabric color from representative midtones, with highlights, shadow, and "
        "local fading recorded separately. Keep schema example values out of the result unless observed. "
        "For each garment, supply visible_detail_boxes as up to three tight normalized [ymin, xmin, ymax, xmax] "
        "boxes wholly within its own box_2d. Choose patches of actual visible garment pixels that show its "
        "representative dye and texture or distinguishing pattern, pocket, seam or stitching. For repeating "
        "patterns, make the first patch include a complete repeat if visible, with the broad and narrow bands "
        "and all their colors. Record their relative widths and how the fabric surface changes their edges. Exclude skin, "
        "background, and overlapping garments from these patches."
    )
    if not allow_jewelry:
        user_instruction += (
            " Inspect each garment's chest pocket, lapel, buttons and placket at high detail. Preserve garment-mounted "
            "decorations even when removable. A decorative chain pinned to a waistcoat stays with the waistcoat. "
            "For each visible mounted trim item add an entry to that garment's \"mounted_trim\" array with "
            '"description" (type, visible color, image-left or image-right position, attachment points, and visible shape) '
            'and "box_2d" (a tight normalized [ymin, xmin, ymax, xmax] crop covering the trim and attachment points). '
            "Include trim in the garment box and use an empty array when no mounted trim is visible. "
            "Treat a necklace worn around the neck as separate body jewelry even when it overlaps the garment."
        )
    if not allow_jewelry and target_norm in {"all", "tie"}:
        user_instruction += (
            ' For tie verification, return a top-level boolean "tie_visible". Set it true only if you can see a distinct '
            "necktie knot or blade, or the actual loops of a bow tie. An open collar, shirt placket, lapel shadow, "
            "pocket square or fabric permanently attached to the garment does not qualify. Set it false when the tie "
            "is absent, fully hidden or ambiguous. Only when true, include one category 'tie' entry per visible tie "
            "with a tight box around the observed tie fabric. Never include a tie in the description of other pieces."
        )
    if (target_garment or "all").strip().lower() == "all":
        user_instruction += (
            ' For catalog reference preparation, add a top-level "wearer_exclusion_boxes" array. '
            "For worn outfits, return tight [ymin, xmin, ymax, xmax] boxes on the same 0-1000 scale "
            "around visible head and hair, exposed neck, hands, bare limbs or footwear. Use separate small "
            "boxes for disjoint regions and keep their edges off visible fabric, trim and embroidery. "
            "Never box the entire person. Return an empty array if there is no wearer."
        )
    payload: dict[str, Any] = {
        "model": model_name,
        "temperature": 0.1,
        "max_tokens": 8000,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_VISION_PROMPT if allow_jewelry else f"{CLOTH_VISION_SCOPE}\n\n{SYSTEM_VISION_PROMPT}"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_instruction},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{b64_jpeg}",
                            "detail": "high",
                        },
                    },
                ],
            },
        ],
    }
    if not allow_jewelry and target_norm == "all" and image_rgb.height > image_rgb.width * 1.2:
        width, height = image_rgb.size
        if height >= 640:
            content = payload["messages"][1]["content"]
            content[0]["text"] += (
                " Image 1 is the full photo. Images 2 and 3 are overlapping upper and lower crops of that same "
                "photo for checking layer boundaries and textile detail. Count products once across the images "
                "and use Image 1 coordinates for every box."
            )
            for crop in ((0, 0, width, round(height * 0.65)), (0, round(height * 0.4), width, height)):
                detail = _encode_image_for_vision(image_rgb.crop(crop), max_edge=1536, quality=95)
                content.append({"type": "image_url", "image_url": {
                    "url": f"data:image/jpeg;base64,{detail}", "detail": "high",
                }})

    try:
        with httpx.Client(timeout=35.0) as client:
            resp = client.post(
                f"{base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()

        raw_content = data["choices"][0]["message"]["content"]
        parsed = json.loads(raw_content)
        items = parsed.get("garments", [])
        if (
            not allow_jewelry and target_norm == "all" and isinstance(items, list)
            and (len(items) > 1 or len(payload["messages"][1]["content"]) > 2)
        ):
            existing = [
                {
                    "index": index,
                    **{key: item.get(key) for key in ("category", "recognized_label", "garment_description", "box_2d")},
                }
                for index, item in enumerate(items) if isinstance(item, dict)
            ]
            audit_content = [
                {
                    "type": "text",
                    "text": (
                        'Audit the clothing inventory below against the photo and return JSON with "missing_garments" '
                        '"duplicate_entries", and "tie_visible". Each duplicate entry is an object with '
                        'integer "drop_index" and "keep_index" from the indexed inventory. Map each duplicate '
                        'directly to the best-supported entry for that physical garment. Different labels, '
                        'sleeve guesses or crop extents can describe the same visible garment. Require separately '
                        'traceable fabric boundaries before counting two garments of similar appearance. '
                        'Return only distinct, visibly identifiable garments omitted from the list in missing_garments. '
                        'Check each layer from outside to inside, including standalone draped textiles. Look along '
                        'necklines, front openings, cuffs and hems. Require visible evidence of a separate item. '
                        'A panel, lining or disconnected visible part of a listed garment is part of that garment. '
                        'Exclude jewelry, footwear and bags. Use the existing garment schema for each addition, '
                        'including its own box_2d and visible_detail_boxes normalized to image 1, the full photo. '
                        'Any other images are crops of the same photo. Return an empty array when no item is missing. '
                        'Set tie_visible true only if a distinct necktie or bow tie is visible. '
                        'Existing inventory: ' + json.dumps(existing, ensure_ascii=False)
                    ),
                },
                *payload["messages"][1]["content"][1:],
            ]
            try:
                with httpx.Client(timeout=35.0) as client:
                    audit_response = client.post(
                        f"{base_url}/chat/completions",
                        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                        json={
                            **payload,
                            "messages": [payload["messages"][0], {"role": "user", "content": audit_content}],
                        },
                    )
                    audit_response.raise_for_status()
                audit = json.loads(audit_response.json()["choices"][0]["message"]["content"])
                missing = audit.get("missing_garments") if isinstance(audit, dict) else None
                duplicates = audit.get("duplicate_entries") if isinstance(audit, dict) else None
                if isinstance(duplicates, list):
                    duplicate_indices = {}
                    for entry in duplicates:
                        if not isinstance(entry, dict):
                            continue
                        drop, keep = entry.get("drop_index"), entry.get("keep_index")
                        if type(drop) is int and type(keep) is int and 0 <= drop < len(items) and 0 <= keep < len(items) and drop != keep:
                            duplicate_indices[drop] = keep
                    items = [
                        item for index, item in enumerate(items)
                        if index not in duplicate_indices or duplicate_indices[index] in duplicate_indices
                    ]
                if isinstance(missing, list):
                    additions = [
                        item for item in missing
                        if isinstance(item, dict) and item.get("recognized_label") and item.get("category")
                        and reference_box_pixels(image_rgb, item.get("box_2d"), min_size=8)
                    ]
                    items = [*items, *additions]
                    if audit.get("tie_visible") is True:
                        parsed["tie_visible"] = True
            except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError):
                logger.warning("Cloth inventory audit unavailable. Using the initial inventory.")
        if not allow_jewelry and target_norm in {"all", "tie"} and isinstance(items, list):
            confirmed_items = []
            seen_tie_bounds = set()
            for item in items:
                category = str(item.get("category", "")).strip().lower().replace("_", " ")
                if category in {"tie", "necktie", "bowtie", "neck tie", "bow tie", "bow-tie"}:
                    bounds = reference_box_pixels(image_rgb, item.get("box_2d"), min_size=8)
                    if parsed.get("tie_visible") is not True or bounds is None or bounds in seen_tie_bounds:
                        continue
                    seen_tie_bounds.add(bounds)
                    item = {**item, "category": "tie"}
                confirmed_items.append(item)
            if (target_norm == "tie" and not seen_tie_bounds) or (items and not confirmed_items):
                raise ValueError("Could not identify a visible standalone necktie or bow tie in this photo.")
            items = confirmed_items
        if not isinstance(items, list) or not items:
            logger.warning("ChatGPT Vision returned empty garments list; falling back.")
            return _fallback_garment_plan(target_garment, studio_styling)

        target_norm = (target_garment or "all").strip().lower()
        if not allow_jewelry:
            unique_items = []
            seen_items = set()
            localized_labels = {}
            for item in items:
                bounds = reference_box_pixels(image_rgb, item.get("box_2d"))
                label = re.sub(r"\W+", " ", str(item.get("recognized_label") or "").casefold()).strip()
                category = str(item.get("category") or "").strip().lower()
                identity = (category, label, bounds)
                if label and bounds:
                    if identity in seen_items:
                        continue
                    seen_items.add(identity)
                    # Layer labels can disagree on cut when an outer garment hides the sleeves.
                    # Keep the visible textile descriptors in the key, such as "navy blue puffer".
                    descriptor, cut = label.rsplit(" ", 1) if " " in label else ("", label)
                    family = None
                    if cut in {"jacket", "vest", "gilet", "waistcoat"} and {"puffer", "quilted"} & set(descriptor.split()):
                        family = "padded_outerwear"
                    elif cut in {"sweater", "pullover", "jumper"} and descriptor:
                        family = "knitwear"
                    key = (family, descriptor)
                    if family:
                        prior_bounds = localized_labels.setdefault(key, [])
                        if any(_overlapping_garment_boxes(bounds, prior) for prior in prior_bounds):
                            continue
                        prior_bounds.append(bounds)
                unique_items.append(item)
            items = unique_items
        items = _consolidate_single_outfit_with_dupatta(items, target_norm=target_norm)
        results: list[dict[str, Any]] = []

        APPAREL_CATS = {"dress", "upper_clothes", "pants", "skirt", "saree", "lehenga", "tie", "dupatta", "scarf", "stole", "shawl", "churidar", "salwar", "palazzo", "sharara", "gharara", "pyjama", "pajama"}
        LOWER_CAT_FAMILY = {"pants", "trousers", "jeans", "chinos", "shorts", "churidar", "salwar", "palazzo", "sharara", "gharara", "pyjama", "pajama", "skirt"}
        UPPER_CAT_FAMILY = {"upper_clothes", "kurta", "kurti", "shirt", "tshirt", "t-shirt", "jacket", "coat", "blazer", "top", "blouse", "vest", "waistcoat", "hoodie"}
        JEWELRY_CATS = {"necklace", "ring", "earrings", "bangles"}
        has_apparel = any(str(it.get("category", "")).strip().lower() in APPAREL_CATS for it in items)

        for item in items:
            cat = str(item.get("category", "dress")).strip().lower()
            label = str(item.get("recognized_label", "Studio Garment")).strip()
            if not allow_jewelry and is_jewelry_domain(cat):
                logger.info("Filtered out jewelry item '%s' (category=%s) in cloth-only pipeline.", label, cat)
                continue
            desc = str(item.get("garment_description", "")).strip()
            metal = str(item.get("metal_type", "")).strip() or None
            gemstone = str(item.get("gemstone_type", "")).strip() or None
            item_cnt = int(item.get("item_count", 0) or 0) or None
            piece_desc = str(item.get("piece_descriptor", "")).strip() or None
            form_fact = str(item.get("form_factor", "")).strip() or None
            fabric_tex = str(item.get("fabric_texture", "") or item.get("fabric_appearance", "")).strip() or None
            fabric_appearance = str(item.get("fabric_appearance", "") or fabric_tex or "").strip() or None
            garment_subtype = str(item.get("garment_subtype", "")).strip() or None
            surf_finish = str(item.get("surface_finish", "")).strip() or None
            has_logo_val = bool(item.get("has_logo", False)) if "has_logo" in item else None
            logo_gfx = str(item.get("logo_and_graphics", "")).strip() or None
            box_2d = item.get("box_2d")

            # Extract distinctive apparel fields
            collar_style = str(item.get("collar_style", "")).strip() or None
            closure_state = str(item.get("closure_state", "")).strip().lower() or None
            closure_type = str(item.get("closure_type", "")).strip() or None
            button_arrangement = str(item.get("button_arrangement", "")).strip() or None
            hem_style = str(item.get("hem_style", "")).strip() or None
            outerwear_type = str(item.get("outerwear_type", "")).strip().lower() or None
            trouser_fit = str(item.get("trouser_fit", "")).strip() or None
            wash_and_finish = str(item.get("wash_and_finish", "")).strip() or None
            distinctive_details = item.get("distinctive_details")
            mounted_trim = [
                trim for trim in (item.get("mounted_trim") or [])
                if isinstance(trim, dict) and isinstance(trim.get("description"), str) and trim["description"].strip()
            ] if isinstance(item.get("mounted_trim"), list) else []
            asymmetric_features = item.get("asymmetric_features")

            # Extract structured forensic garment attributes
            gender_category = str(item.get("gender_category", "")).strip().lower() or None
            neckline_data = item.get("neckline") if isinstance(item.get("neckline"), dict) else {}
            neckline_shape = str(neckline_data.get("shape", "") or item.get("neckline_shape", "")).strip().lower() or None
            has_collar = neckline_data.get("has_collar") if "has_collar" in neckline_data else item.get("has_collar")
            slit_opening = str(neckline_data.get("slit_opening", "") or item.get("slit_opening", "")).strip().lower() or None
            if not collar_style and neckline_data.get("collar_style"):
                collar_style = str(neckline_data["collar_style"]).strip() or None

            pattern_and_embroidery = item.get("pattern_and_embroidery") if isinstance(item.get("pattern_and_embroidery"), dict) else None
            colour_palette = item.get("colour_palette") if isinstance(item.get("colour_palette"), dict) else None

            silhouette_data = item.get("silhouette") if isinstance(item.get("silhouette"), dict) else {}
            silhouette_type = str(silhouette_data.get("silhouette_type", "") or item.get("silhouette", "")).strip().lower() or None
            if not gender_category and silhouette_data.get("gender_category"):
                gender_category = str(silhouette_data["gender_category"]).strip().lower() or None
            if not trouser_fit and garment_subtype:
                trouser_fit = garment_subtype
            if not silhouette_type and garment_subtype:
                silhouette_type = garment_subtype.lower()
            side_slits = str(silhouette_data.get("side_slits", "") or item.get("side_slits", "")).strip().lower() or None
            garment_length = str(silhouette_data.get("garment_length", "") or item.get("garment_length", "")).strip().lower() or None

            sleeves_data = item.get("sleeves") if isinstance(item.get("sleeves"), dict) else {}
            sleeve_length = str(sleeves_data.get("length", "") or item.get("sleeve_length", "")).strip() or None
            cuff_design = str(sleeves_data.get("cuff_design", "") or item.get("cuff_design", "")).strip() or None

            is_part_of_ensemble = bool(item.get("is_part_of_ensemble", False))
            ensemble_role = str(item.get("ensemble_role", "")).strip() or None
            matching_set_id = str(item.get("matching_set_id", "")).strip() or None
            visible_regions = item.get("visible_regions") if isinstance(item.get("visible_regions"), list) else []
            occluded_regions = item.get("occluded_regions") if isinstance(item.get("occluded_regions"), list) else []
            unknown_attributes = item.get("unknown_attributes") if isinstance(item.get("unknown_attributes"), list) else []
            includes_dupatta = bool(item.get("includes_dupatta", False))
            dupatta_description = str(item.get("dupatta_description", "")).strip() or None

            # Negative constraints assembled dynamically
            negative_constraints = str(item.get("negative_constraints", "")).strip() or (
                "mandarin collar, stand collar, band collar, chinese collar, folded shirt collar, suit lapels, "
                "missing embroidery, removed bottom border, altered neckline, changed sleeve cuffs, simplified plain fabric, "
                "missing floral motifs, altered colors, western business suit, wrong gender silhouette, "
                "masculine boxy cut, added logos, distorted patterns, human skin, human face, mannequin body"
            )

            # Incidental jewelry filter: when apparel is present, drop minor/incidental jewelry (<85% prominence)
            if cat in JEWELRY_CATS and has_apparel and target_norm not in JEWELRY_CATS:
                prominence = int(item.get("prominence_score") or item.get("clarity_percentage") or 0)
                is_primary = bool(item.get("is_primary_subject", False))
                box_area = 1.0
                if isinstance(box_2d, list) and len(box_2d) == 4:
                    ymin, xmin, ymax, xmax = box_2d
                    box_area = ((ymax - ymin) / 1000.0) * ((xmax - xmin) / 1000.0)
                if prominence < 85 or box_area < 0.15 or not is_primary:
                    logger.info(
                        "Suppressed incidental jewelry item '%s' (category=%s, prominence=%d, box_area=%.3f) in favor of primary apparel.",
                        label,
                        cat,
                        prominence,
                        box_area,
                    )
                    continue

            if not desc:
                continue
            if target_norm != "all":
                target_match = (
                    cat == target_norm
                    or (target_norm == "pants" and cat in LOWER_CAT_FAMILY)
                    or (target_norm == "upper_clothes" and cat in UPPER_CAT_FAMILY)
                    or (target_norm == "saree" and cat in {"saree", "sari", "lehenga"})
                )
                if not target_match:
                    continue
            final_prompt_str = _build_final_prompt(
                garment_description=desc,
                category=cat,
                metal_type=metal,
                gemstone_type=gemstone,
                recognized_label=label,
                item_count=item_cnt,
                piece_descriptor=piece_desc,
                form_factor=form_fact,
                fabric_texture=fabric_tex,
                surface_finish=surf_finish,
                has_logo=has_logo_val,
                logo_and_graphics=logo_gfx,
                collar_style=collar_style,
                closure_state=closure_state,
                closure_type=closure_type,
                button_arrangement=button_arrangement,
                hem_style=hem_style,
                outerwear_type=outerwear_type,
                trouser_fit=trouser_fit,
                wash_and_finish=wash_and_finish,
                distinctive_details=distinctive_details,
                asymmetric_features=asymmetric_features,
                gender_category=gender_category,
                silhouette=silhouette_type,
                neckline_shape=neckline_shape,
                has_collar=has_collar,
                slit_opening=slit_opening,
                pattern_and_embroidery=pattern_and_embroidery,
                colour_palette=colour_palette,
                side_slits=side_slits,
                sleeve_length=sleeve_length,
                cuff_design=cuff_design,
                garment_length=garment_length,
                negative_constraints=negative_constraints,
                includes_dupatta=includes_dupatta,
                dupatta_description=dupatta_description,
            )

            final_prompt_str += (
                " REFERENCE EVIDENCE TAKES PRIORITY: Preserve this item's observed cut, proportions, "
                "dye shade, regional wash, weave, sheen, seam placement and asymmetric construction. "
                "Studio alignment must not change its fit or mirror asymmetric patches and decoration. "
                "Render only the planned item, without fusing neighboring layers; retain a draped dupatta "
                "together with the dress only when this plan explicitly includes_dupatta. "
                "Preserve visible badges and readable lettering at their original location and scale; "
                "never invent logos, patches, distressing or decoration on plain fabric. "
                "Hidden detail is uncertain: reconstruct conservatively without invented branding."
            )
            results.append(
                {
                    "category": cat,
                    "garment_subtype": garment_subtype,
                    "recognized_label": label,
                    "garment_description": desc,
                    "metal_type": metal or "",
                    "gemstone_type": gemstone or "",
                    "item_count": item_cnt,
                    "piece_descriptor": piece_desc,
                    "form_factor": form_fact,
                    "fabric_texture": fabric_tex or "",
                    "fabric_appearance": fabric_appearance or "",
                    "surface_finish": surf_finish or "",
                    "has_logo": has_logo_val,
                    "logo_and_graphics": logo_gfx or "",
                    "box_2d": box_2d,
                    "collar_style": collar_style,
                    "closure_state": closure_state,
                    "closure_type": closure_type,
                    "button_arrangement": button_arrangement,
                    "hem_style": hem_style,
                    "outerwear_type": outerwear_type,
                    "trouser_fit": trouser_fit,
                    "wash_and_finish": wash_and_finish,
                    "distinctive_details": distinctive_details,
                    "mounted_trim": mounted_trim,
                    "asymmetric_features": asymmetric_features,
                    "gender_category": gender_category,
                    "neckline_shape": neckline_shape,
                    "has_collar": has_collar,
                    "slit_opening": slit_opening,
                    "pattern_and_embroidery": pattern_and_embroidery,
                    "has_embroidery": bool((pattern_and_embroidery or {}).get("has_embroidery") or item.get("has_embroidery")),
                    "colour_palette": colour_palette,
                    "waistband": item.get("waistband"),
                    "silhouette": silhouette_type,
                    "side_slits": side_slits,
                    "sleeve_length": sleeve_length,
                    "cuff_design": cuff_design,
                    "garment_length": garment_length,
                    "is_part_of_ensemble": is_part_of_ensemble,
                    "ensemble_role": ensemble_role,
                    "matching_set_id": matching_set_id,
                    "visible_regions": visible_regions,
                    "cropped_by_frame": item.get("cropped_by_frame") is True,
                    "occluded_regions": occluded_regions,
                    "unknown_attributes": unknown_attributes,
                    "includes_dupatta": includes_dupatta,
                    "dupatta_description": dupatta_description or "",
                    "wearer_exclusion_boxes": parsed.get("wearer_exclusion_boxes"),
                    "visible_detail_boxes": item.get("visible_detail_boxes"),
                    "negative_constraints": negative_constraints,
                    "prompt": final_prompt_str,
                    "prompt_source": f"openai:{model_name}",
                    "studio_styling": studio_styling,
                }
            )

        if not results and items:
            if not allow_jewelry and all(
                str(it.get("category", "")).strip().lower() in JEWELRY_CATS
                or is_jewelry_domain(it.get("category"))
                for it in items
            ):
                raise ValueError(
                    "Jewelry detected in Cloth pipeline. Please use POST /api/generate-jewelry for jewelry."
                )
            if not allow_jewelry and target_norm in {"upper_clothes", "pants", "skirt", "tie"}:
                raise ValueError(f"Could not identify the requested garment category ({target_norm}) in this photo.")
            first = items[0]
            cat = str(first.get("category", "dress")).strip().lower()
            if not allow_jewelry and (cat in JEWELRY_CATS or is_jewelry_domain(cat)):
                raise ValueError(
                    "Jewelry detected in Cloth pipeline. Please use POST /api/generate-jewelry for jewelry."
                )
            label = str(first.get("recognized_label", "Studio Garment")).strip()
            desc = str(first.get("garment_description", "the primary garment")).strip()
            metal = str(first.get("metal_type", "")).strip() or None
            gemstone = str(first.get("gemstone_type", "")).strip() or None
            fabric_tex = str(first.get("fabric_texture", "")).strip() or None
            surf_finish = str(first.get("surface_finish", "")).strip() or None
            has_logo_val = bool(first.get("has_logo", False)) if "has_logo" in first else None
            logo_gfx = str(first.get("logo_and_graphics", "")).strip() or None
            box_2d = first.get("box_2d")
            results.append(
                {
                    "category": cat,
                    "recognized_label": label,
                    "garment_description": desc,
                    "metal_type": metal or "",
                    "gemstone_type": gemstone or "",
                    "fabric_texture": fabric_tex or "",
                    "surface_finish": surf_finish or "",
                    "has_logo": has_logo_val,
                    "logo_and_graphics": logo_gfx or "",
                    "box_2d": box_2d,
                    "prompt": _build_final_prompt(
                        garment_description=desc,
                        category=cat,
                        metal_type=metal,
                        gemstone_type=gemstone,
                        recognized_label=label,
                        fabric_texture=fabric_tex,
                        surface_finish=surf_finish,
                        has_logo=has_logo_val,
                        logo_and_graphics=logo_gfx,
                    ),
                    "prompt_source": f"openai:{model_name}",
                    "studio_styling": studio_styling,
                }
            )

        return results or _fallback_garment_plan(target_garment, studio_styling)

    except ValueError:
        raise
    except Exception as exc:
        logger.warning("ChatGPT Vision prompt generation failed (%s); using fallback prompt.", exc)
        return _fallback_garment_plan(target_garment, studio_styling)


# ==============================================================================
JEWELRY_KINDS = {
    **dict.fromkeys(("necklace", "necklaces", "necklace set", "choker", "pendant", "haar", "mangalsutra", "chain"), "necklace"),
    **dict.fromkeys(("earring", "earrings", "jhumka", "jhumkas", "ear cuff", "ear cuffs"), "earrings"),
    **dict.fromkeys(("ring", "rings"), "ring"),
    **dict.fromkeys(("bangle", "bangles", "kada", "kadas", "cuff", "cuffs"), "bangle"),
    **dict.fromkeys(("bracelet", "bracelets"), "bracelet"),
    **dict.fromkeys(("anklet", "anklets", "payal"), "anklet"),
    **dict.fromkeys(("brooch", "brooches"), "brooch"),
    **dict.fromkeys(("nose ring", "nose stud", "nath", "septum ring"), "nose_jewelry"),
    **dict.fromkeys(("maang tikka", "matha patti", "tikka", "headpiece", "head chain", "hair jewelry"), "head_jewelry"),
    **dict.fromkeys(("armlet", "bajuband", "arm band", "armband"), "armlet"),
    **dict.fromkeys(("toe ring", "toe rings", "bichiya"), "toe_ring"),
    **dict.fromkeys(("waist chain", "waist belt", "kamarband", "kamarbandh", "waist jewelry"), "waist_jewelry"),
    "nose jewelry": "nose_jewelry",
    "head jewelry": "head_jewelry",
}

SYSTEM_JEWELRY_VISION_PROMPT = """Inventory only jewelry visible in one reference photograph for a product photo edit.
When jewelry is worn, inspect the hairline, ears, nose, neck, wrists and fingers for individual ornaments such as a
maang tikka, nath, earrings, chokers, layered necklaces, bangles and rings. Ignore the wearer and their clothing.
Exclude sequins, zari, beads and other decorations sewn into the clothing, even when they resemble jewelry.
Report only what you can see. Never assume purity, brand, hidden construction, missing matching pieces, or measurements.
Exclude unrelated accessories and staging objects. Count visible items, including pieces in a pair individually.
Use jewelry_set only if at least two different jewelry types are actually visible together.
A pendant or fringe attached to a necklace is part of that necklace. Never infer companions from motifs or category hints.
For a single type, use a short snake_case product category. List each confirmed visible type once in visible_piece_types.
Use simple values such as necklace, earrings, ring, bangle, bracelet, anklet, or brooch. Use bangle for a rigid
wrist piece including a kada, hinged bangle or rigid cuff. Use bracelet for a flexible wrist piece.
Describe each visible component and its relative size, shape, ordering, color, finish and texture. Pay attention to
alternating or localized bead and stone rows, engraved shapes, settings, links, fringes and clasps when visible.
For rings, explicitly describe the visible band in ring_construction. Trace how each visible arm runs from
the rear band to the center setting. Record any splits, crossings, openings, relative band thickness, which
sections have accent stones versus plain metal, and the visible center setting and prongs. State what is
visible without assuming hidden details. Use null for ring_construction on photos without rings.
For rigid bangles and cuffs, describe the visible band width, outer motif and stone placement, and inner engraving
or openwork in bangle_construction. Specify an open or closed shape only when the photo shows it.
Use null when no rigid wrist piece is visible.
Set partially_visible to true if the wearer, a prop, another object, or the frame edge hides a portion of the
product in this view. A true design opening does not count. Describe where the visible jewelry stops in visibility_limits.
Report existing supports and unrelated objects separately from the jewelry design. They are background.
Return a JSON object with jewelry_item containing category, recognized_label, item_count, visible_piece_types,
piece_descriptor, jewelry_description, ring_construction, bangle_construction, tight box_2d, source_angle,
partially_visible and visibility_limits.
Include visible_design_details as a list of short observations, each pairing the location of a distinctive
feature with its visible color, shape or pattern. Preserve the order of different colors in repeated rows.
Use [ymin, xmin, ymax, xmax] in 0?1000 coordinates for box_2d.
A category hint is secondary to the photo."""

JEWELRY_PRODUCT_INVENTORY_PROMPT = """
Inventory only the visible jewelry. Ignore the wearer, garments and sewn decorations. For a worn portrait, inspect
the hairline, ears, nose, neck, wrists and hands for ornaments such as a maang tikka, nath, earrings, layered
necklaces, bangle stacks and rings. Omit loose wrist threads and indistinct objects.

For boxed sets, display trays, and flat lays, scan the entire frame before listing products. Inspect the center
between and above the earrings, all side recesses, and the full bottom edge or lower compartment. Include visible
smaller or partly cropped ornaments alongside the main necklace. Trace each chain to its own ornament. In a bridal
tray, a strip or chain laid along the upper edge may turn down into a vertical chain with a dangling forehead
ornament between the two earrings. Follow that chain from end to end and record it together with its drop and any
connected upper strip as one maang_tikka, with bounds covering its full length. A horizontal strip on its own is
not evidence of a bangle. A bangle needs a visible rigid curved band. Check every separate side hoop and lower wrist piece.
Trace each component to its physical item before counting. A pendant visibly attached to a necklace, a clasp,
and an extender or loose fastening chain are components and do not get their own rows. In the opening of a
large necklace, check the upper center and lower center separately for small chains and drops. Follow every
visible chain from end to end before deciding which product it belongs to. A separate ornament
with its own chain and end fitting can overlap the necklace's bounding box and still be an independent product.
When a short chain is visibly complete and independently wearable, inventory it separately even if it has no drop
and shares the same gold color. Classify it by its visible construction, using chain when its wearable type is unclear.
Check whether it is simply an extender or fastening hardware before counting it as a product.
Use snake_case categories that match the visible jewelry. Look for the actual attachment to distinguish a
forehead ornament from a necklace pendant. An empty holder or matching design alone does not establish a product.

For eligible jewelry, add jewelry_item to the response using this structure, also when there is only one product.
Keep all requested eligibility fields alongside jewelry_item at the top level. Do not replace the products array
with an aggregate count, a description of the whole photo, or a list of jewelry types.
{
  "jewelry_item": {
    "visible_product_count": null,
    "products": [
      {
        "category": "",
        "recognized_label": "",
        "item_count": null,
        "visible_piece_types": [],
        "piece_descriptor": "",
        "jewelry_description": "",
        "visible_design_details": [],
        "source_position": "",
        "source_angle": "",
        "partially_visible": false,
        "visibility_limits": "",
        "independent_attachment": null,
        "box_2d": []
      }
    ]
  }
}
Count the distinct products found in the full-frame scan as visible_product_count. Count a matching earring pair
as one product here. Fill one products entry per counted product and check the list against the photo for omissions.
When a separate pendant or chain is visible alongside a necklace, set independent_attachment to true only if
you can trace its own chain or fitting, or see that the ornament is physically separate. Explain that evidence
in piece_descriptor and include both the chain and the ornament in its bounds. Otherwise leave the component
in its parent product. Use null for products where this check does not apply.
Check the forehead, nose,
neck, ears, both wrists, and fingers for missed ornaments. A matching necklace and earring pair are TWO
products: one necklace entry and one earrings entry. Never group different types into a jewelry_set even if
they were sold together or share the same motifs. Each earrings entry may contain at most two pieces. Pair earrings
by matching posts, drops, motifs, and proportions. Give different pairs or visibly unmatched earrings their own rows.
Use item_count 2 and bounds covering both members of each confirmed pair. item_count is a physical piece count,
so never use 1 for two visible earrings. If only one earring is visible, record one.
Keep a coordinated stack of bangles together. Count a contiguous stack worn on one wrist as one product entry,
even when it contains different materials, colors or designs. Describe those differences in that one entry and
use bounds covering the full stack. Keep stacks worn on different wrists separate.
List independently worn necklaces, distinct earring pairs, and
individual rings separately even if they share a category. Every visible piece belongs to just one product. Use a positive integer item_count when the pieces
can be counted and null when the exact count is obscured. Do not add unseen pieces. Describe only verified
features of each target in visible_design_details: visible stone shapes, number and arrangement, alternating
links, pendant and drop layout, settings, cutouts, asymmetry, and surface decoration as applicable. Keep each product's
description strictly factual and isolated to that item alone without copying motifs from another piece. Omit exact
counts for details that cannot be counted. Follow the source's order from left to right or top to bottom.
For a colored feature, record its observed color and location together, including isolated accent colors.
Describe rings and rigid bangles in ring_construction or bangle_construction when useful. For an engraving,
describe its visible location and appearance. Set partially_visible to true if the wearer, a prop, another object,
or the frame edge hides a portion of the product. A true design opening does not count. State where the visible
jewelry stops in visibility_limits.
Replace each empty box_2d with four integers [ymin, xmin, ymax, xmax] in 0–1000 coordinates measured against
the original full frame. Every listed product requires a populated, distinct box_2d. Include every visible edge
of that product, even when rectangular bounds overlap another product's bounds. For a matching earring pair, cover
both earrings from posts to drop tips. For a necklace include its visible cords and lowest drop. Check that the
coordinates align with the product's actual position in the full frame. In source_position describe where the
product starts and ends and give a nearby visible landmark when it helps distinguish close products.
Category hints are secondary to the photo.
""".strip()


def is_jewelry_domain(text: Any) -> bool:
    """Check whether a given label, category, or query refers to jewelry rather than garments."""
    if not text:
        return False
    if isinstance(text, list):
        return any(is_jewelry_domain(item) for item in text)
    if not isinstance(text, str):
        text = str(text)
    t = text.strip().lower()
    jewelry_keywords = {
        "jewelry", "jewellery", "gold", "silver", "diamond", "necklace", "ring",
        "earring", "earrings", "jhumka", "jhumkas", "bangle", "bangles", "kada",
        "bracelet", "pendant", "choker", "mangalsutra", "haar", "chain", "anklet",
        "payal", "polki", "kundan", "solitaire", "gemstone", "ornament",
        "tikka", "nath", "armlet",
    }
    tokens = set(t.replace("_", " ").replace("-", " ").split())
    if tokens & jewelry_keywords:
        return True
    return any(kw in t for kw in jewelry_keywords)


_RIGID_WRIST_PIECE = re.compile(r"\b(?:bangles?|kadas?|cuffs?|rigid bracelets?)\b")


def _jewelry_kind(category: str) -> str | None:
    normalized = category.strip().lower().replace("_", " ").replace("-", " ")
    if kind := JEWELRY_KINDS.get(normalized):
        return kind
    if re.search(r"\b(?:nose|septum) (?:ring|rings|stud|studs)\b", normalized):
        return "nose_jewelry"
    if re.search(r"\btoe rings?\b", normalized):
        return "toe_ring"
    if _RIGID_WRIST_PIECE.search(normalized):
        return "bangle"
    if re.search(r"\b(?:earrings?|jhumkas?)(?: pair)?$", normalized):
        return "earrings"
    return None


def _jewelry_kinds(jewelry_data: dict[str, Any]) -> list[str]:
    category = str(jewelry_data.get("category", "")).strip().lower()
    category_kind = _jewelry_kind(category)
    visible_types = jewelry_data.get("visible_piece_types")
    kinds = []
    if isinstance(visible_types, list):
        kinds = list(dict.fromkeys(
            _jewelry_kind(kind) or "other"
            for kind in visible_types if isinstance(kind, str) and kind.strip()
        ))
    count = jewelry_data.get("item_count")
    if len(kinds) > 1 and (count is None or (type(count) is int and count >= len(kinds))):
        return kinds
    if category_kind and category_kind != "bracelet":
        return [category_kind]
    if category.endswith("_ring") and category not in {"nose_ring", "ear_ring"}:
        return ["ring"]
    if category_kind == "bracelet":
        return ["bangle"] if kinds == ["bangle"] or jewelry_data.get("bangle_construction") else ["bracelet"]
    if len(kinds) == 1 and kinds != ["other"]:
        return kinds
    if category in {"", "jewelry", "jewellery", "auto"}:
        evidence = str(jewelry_data.get("jewelry_description") or "").lower()
        if jewelry_data.get("bangle_construction") or _RIGID_WRIST_PIECE.search(evidence):
            return ["bangle"]
    return ["other"]


_JEWELRY_STANDS = {
    "necklace": (
        "necklace_bust",
        "a freestanding matte ivory velvet necklace bust with a shaped neck, two level shoulders, a rounded "
        "chest and a visible low pedestal base",
    ),
    "earrings": (
        "earring_t_bar",
        "a freestanding matte ivory velvet earring T-bar with both ends of the level crossbar visible, a single "
        "centered upright post, and a fully visible weighted base with subtle brushed gold trim",
    ),
    "ring": ("ring_display_block", "a low matte ivory ring display block with a discreet rear rest at the lower edge"),
    "bangle": ("bangle_rim_cradle", "a low matte ivory cradle with two slim rear supports at the bottom outer rim"),
    "bracelet": ("bracelet_bar", "a low narrow matte ivory bracelet bar behind the bracelet"),
    "anklet": ("anklet_display_bar", "a narrow raised matte ivory bar supporting the anklet's visible curve"),
    "brooch": ("brooch_display_block", "a small upright matte ivory brooch block behind the pin"),
    "nose_jewelry": ("nose_jewelry_pedestal", "a small low matte ivory pedestal with a discreet rear rest"),
    "head_jewelry": ("head_jewelry_display", "a shallow curved matte ivory display behind the upper attachment"),
    "armlet": ("armlet_cradle", "a low matte ivory armlet cradle contacting the rear or lower outside rim"),
    "toe_ring": ("toe_ring_pedestal", "a small low matte ivory pedestal contacting the lower band edge"),
    "waist_jewelry": ("waist_jewelry_display", "a shallow curved matte ivory display behind the visible sweep"),
    "other": ("jewelry_display_pedestal", "a small low matte ivory support behind a plain visible edge"),
}

SOURCE_POSE_JEWELRY_STANDS = {"ring_display_block", "bangle_rim_cradle", "toe_ring_pedestal", "armlet_cradle"}


def jewelry_stand_for_product(plan: dict[str, Any]) -> tuple[str, str]:
    kinds = _jewelry_kinds(plan)
    return _JEWELRY_STANDS[kinds[0]] if len(kinds) == 1 else _JEWELRY_STANDS["other"]


def _jewelry_product_types(product: dict[str, Any]) -> set[str]:
    visible = product.get("visible_piece_types")
    category = str(product.get("category") or "").replace("_and_", " and ")
    generic = {"", "auto", "jewelry", "jewellery", "jewelry_set", "jewellery_set", "other", "unknown"}
    categories = {re.sub(r"[^a-z0-9]+", "_", entry).strip("_")
                  for entry in re.split(r"\s+and\s+|[+&,/]", category.lower())} - generic
    types = {kind for entry in categories if (kind := _jewelry_kind(entry))}
    if len(categories) > 1:
        types.update(_jewelry_kind(entry) or entry for entry in categories)
    entries = visible if isinstance(visible, list) else []
    for entry in entries:
        if isinstance(entry, str):
            normalized = re.sub(r"[^a-z0-9]+", "_", entry.lower()).strip("_")
            if normalized not in generic:
                kind = _jewelry_kind(normalized)
                if categories and normalized in {"chain", "pendant"}:
                    continue
                if kind or not categories:
                    types.add(kind or normalized)
    return types or categories


def _is_mixed_jewelry_product(product: dict[str, Any]) -> bool:
    category = re.sub(r"[^a-z0-9]+", "_", str(product.get("category", "")).lower()).strip("_")
    return category in {"jewelry_set", "jewellery_set"} or len(_jewelry_product_types(product)) > 1


def _needs_jewelry_split(product: dict[str, Any]) -> bool:
    count = product.get("item_count")
    if _is_mixed_jewelry_product(product):
        return True
    if type(count) is not int or count <= 1:
        return False
    types = _jewelry_product_types(product)
    return bool(types & {"ring", "necklace", "toe_ring"}) or (count > 2 and types == {"earrings"})


def _has_repeated_jewelry_products(image: Image.Image, products: list[dict[str, Any]]) -> bool:
    has_necklace = any(
        _jewelry_kind(str(product.get("category", ""))) == "necklace"
        and str(product.get("category", "")).strip().lower() not in {"pendant", "chain"}
        for product in products
    )
    localized = []
    for product in products:
        category = str(product.get("category", "")).strip().lower()
        kind = _jewelry_kind(category)
        if has_necklace and category in {"pendant", "chain"} and product.get("independent_attachment") is not True:
            return True
        box = reference_box_pixels(image, product.get("box_2d"), min_size=1)
        if box and kind:
            left, top, right, bottom = box
            area = (right - left) * (bottom - top)
            for other_kind, (x1, y1, x2, y2) in localized:
                overlap = max(0, min(right, x2) - max(left, x1)) * max(0, min(bottom, y2) - max(top, y1))
                if kind == other_kind and overlap >= 0.85 * max(area, (x2 - x1) * (y2 - y1)):
                    return True
            localized.append((kind, box))
    return False


def _build_final_jewelry_prompt(jewelry_data: dict[str, Any], custom_prompt: str | None = None) -> str:
    """Describe the white-background edit for older consumers of the inventory."""
    sections = [
        "Keep the original visible jewelry, angle, colors and details on a pure white background. "
        "Exclude hands, existing stands, clothing and other objects. Preserve openings and partial shapes. "
        "Leave hidden or off-frame portions absent. Never connect visible ends across an occlusion or add unseen details."
    ]
    for key in ("piece_descriptor", "jewelry_description", "ring_construction", "bangle_construction"):
        if value := jewelry_data.get(key):
            sections.append(str(value))
    return "\n".join(sections)


def jewelry_design_evidence(plan: dict[str, Any]) -> str:
    """Format the inventory's observations for this product, within the image prompt budget."""
    details = plan.get("visible_design_details")
    observations = details[:10] if isinstance(details, list) else [details]
    descriptions = [plan.get(key) for key in (
        "ring_construction", "bangle_construction", "jewelry_description", "piece_descriptor", "visibility_limits",
    )]
    return "\n".join(dict.fromkeys(
        " ".join(value.split())[:240] for value in [*observations, *descriptions]
        if isinstance(value, str) and value.strip()
    ))[:1000]


def _compare_product_images(
    instruction: str, request: str, *images: Image.Image, model: str | None = None,
) -> dict[str, Any]:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Product vision is unavailable. Configure OPENAI_API_KEY.")
    model = model or os.getenv("OPENAI_VISION_MODEL", "gpt-4o-mini").strip()
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    content = [{"type": "text", "text": request}]
    for image in images:
        if image.mode == "RGBA":
            background = Image.new("RGB", image.size, "white")
            background.paste(image, mask=image.getchannel("A"))
            image = background
        encoded = _encode_image_for_vision(image, max_edge=2048, quality=95)
        content.append({"type": "image_url", "image_url": {
            "url": f"data:image/jpeg;base64,{encoded}",
            "detail": "high",
        }})

    with httpx.Client(timeout=60) as client:
        response = client.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model,
                "temperature": 0,
                "max_tokens": 2000,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": instruction + "\nReturn a JSON object."},
                    {"role": "user", "content": content},
                ],
            },
        )
        response.raise_for_status()
    result = json.loads(response.json()["choices"][0]["message"]["content"])
    if not isinstance(result, dict):
        raise ValueError("Product Vision did not return an object.")
    return result


def _jewelry_prompt_model() -> str:
    return os.getenv("OPENAI_JEWELRY_PROMPT_MODEL", "gpt-4.1").strip() or "gpt-4.1"


def _jewelry_vision(
    instruction: str, request: str, *images: Image.Image, prompt_analysis: bool = True,
) -> dict[str, Any]:
    return _compare_product_images(
        instruction, request, *images, model=_jewelry_prompt_model() if prompt_analysis else None,
    )


def review_cloth_fidelity(
    source: Image.Image, output: Image.Image, plan: dict[str, Any],
) -> list[str]:
    bounds = reference_box_pixels(source, plan.get("box_2d"))
    detail = (source.crop(bounds),) if bounds else ()
    result = _compare_product_images(
        "Compare a catalog reconstruction to an original garment photo. Judge only the visible evidence "
        "for the selected garment. Allow changes to pose and background while comparing relative dye "
        "darkness and wash gradients, fabric texture, pattern scale and placement, construction, "
        "pockets, stitching, trim and logos. Trace the target's own edges before assigning features to it. "
        "Separate open front edges and visible buttons from actual button fastening. Report a mismatch only "
        "when the corresponding source feature is clearly visible on this layer. Treat occluded details as "
        "unknown. Other garments visible through an open front or layered over the target must be absent from "
        "the isolated output. Their absence is expected. Compare the target's design independently of outfit "
        "complexity. Check that the output contains only that garment and no wearer. "
        'Return {"target_mismatches": ["specific observed difference in the isolated target"]} or an empty array.',
        "Image 1 is the full source. Image 2 is the catalog output. "
        + ("Image 3 zooms in on the target region of Image 1 and can include neighboring layers. " if detail else "")
        + f"Locate the selected layer: {plan.get('category')}. Its normalized source bounds are {plan.get('box_2d')}. "
        "Determine its design directly from the photos.",
        source, output, *detail,
    )
    issues = result.get("target_mismatches")
    if not isinstance(issues, list) or any(not isinstance(issue, str) or not issue.strip() for issue in issues):
        raise ValueError("Invalid garment fidelity comparison.")
    return [issue.strip()[:400] for issue in issues]


def _finalize_jewelry_plan(plan: dict[str, Any], custom_prompt: str | None) -> dict[str, Any]:
    category = re.sub(r"[^a-z0-9_]+", "_", str(plan.get("category") or "").lower()).strip("_")
    label = str(plan.get("recognized_label") or "").lower()
    if category == "necklace" and not re.search(r"\bnecklace\b", label):
        if ornament := re.search(r"\b(pendant|chain)$", label.strip()):
            category = ornament.group(1)
    plan["category"] = category[:48] or "jewelry"
    count = plan.get("item_count")
    if type(count) is not int or count < 1:
        plan.pop("item_count", None)
    kinds = _jewelry_kinds(plan)
    main_kind = "necklace" if "necklace" in kinds else kinds[0]
    plan.pop("stand_type", None)
    if len(kinds) > 1:
        plan["category"] = "jewelry_set"
    elif main_kind != "other" and plan["category"] in {"jewelry", "jewellery", "auto"}:
        plan["category"] = main_kind
    plan["prompt"] = _build_final_jewelry_prompt(plan, custom_prompt)
    return plan


def review_jewelry_fidelity(
    source: Image.Image, output: Image.Image, plan: dict[str, Any],
    *, removed_pixels: Image.Image | None = None, generated: bool = False,
) -> bool:
    """Check a final image against the original visible design."""
    label = plan.get("recognized_label") or plan["category"]
    count = plan.get("hero_item_count") if "hero_reference_index" in plan else plan.get("item_count")
    photo_count = "three" if removed_pixels is not None else "two"
    stage = "generation" if generated else "cutout"
    try:
        instruction = (
            f"Compare {photo_count} photos for catalog jewelry fidelity. Image 1 is the original source or a crop of it. Image 2 is "
            "the proposed result. Judge only the requested product, keeping every visible part of it, "
            "including the posts and drops of each requested earring. Other jewelry in the original must be "
            "absent. Check the number of visible pieces, their outline, engravings, stones, and openings. "
            "The original background must be white in the output, including the background visible through openings. "
            "Trace what is actually visible in Image 1 before judging its outline. For example, a wrist can "
            "hide the rear of a kada while leaving part of its inner rim visible. Keep the visible rim and leave "
            "the region where the wrist hid the band white. Accept partial or disconnected shapes when they "
            "match the source visibility. Reject removal of visible jewelry or additions across hidden or "
            "off-frame regions, including a reconstructed rim, closed loop, or invented engraving. "
            "Require the jewelry alone on pure white. Reject if a display stand, holder, hand, or cloth remains. "
            "Before deciding, identify the distinct jewelry features actually visible in Image 1 and where they appear. "
            "Reject a missing feature only if you can locate that visible metal or stone in Image 1. "
            "If part of the rear band peeks out from behind skin, verify that exposed piece separately from the part behind skin. "
            "Return JSON with status "
            "equal to match, mismatch, or uncertain. Only return match when the product is clearly present "
            "and preserves all of its visible portions. Also return partially_visible as a boolean: true if the wearer, "
            "a prop, another object or the frame edge hides part of the jewelry in Image 1. "
            "For mismatch or uncertain, return mismatch_reason "
            "as one short sentence describing the specific missing part, altered detail, remaining background "
            "or comparison uncertainty you can see. Describe the images and avoid upload advice."
        )
        request = (
            f"Target: {label}. Visible pieces: {count or 'as visible in the source'}. "
            f"Source position: {plan.get('source_position') or 'primary subject'}. "
            f"Reported visibility limits (verify against Image 1): {plan.get('visibility_limits') or 'unspecified'}."
        )
        if removed_pixels is not None:
            instruction += (
                " All three images use identical coordinates and scale. Image 2 shows the kept pixels on white. "
                "Image 3 shows only the removed source pixels on white. White in Image 3 means those pixels were kept. "
                "If you think a visible edge or feature was removed, locate the same recognizable jewelry detail "
                "in both Image 1 and Image 3. A wrist, support, shadow cast onto the wearer, or background in Image 3 "
                "is expected removal. The absence of a hidden section or of the original background is not a defect. "
                "Minor edge pixels are acceptable if there is no identifiable remaining background or occluder."
            )
        if generated:
            instruction += (
                " Image 2 is a generated edit. Inspect the exposed elements in Image 1 from end to end and compare "
                "them separately. Reject if a rim extends past the source-visible boundary or a hole or gap "
                "has acquired metal, even if the front decoration is accurate. Reject changes to readable engraving."
            )
        if generated or removed_pixels is not None:
            images = (source, output, removed_pixels) if removed_pixels is not None else (source, output)
            try:
                result = _compare_product_images(
                    instruction, request, *images,
                    model=os.getenv("OPENAI_JEWELRY_RECOVERY_MODEL", "gpt-4.1").strip(),
                )
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code not in (400, 404):
                    raise
                result = _jewelry_vision(instruction, request, *images, prompt_analysis=False)
        else:
            result = _jewelry_vision(instruction, request, source, output, prompt_analysis=False)
        status = result.get("status")
        if status not in ("match", "mismatch", "uncertain"):
            raise ValueError("Invalid jewelry review status.")
    except (httpx.HTTPError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"Jewelry {stage} verification is unavailable. Please retry.") from exc
    if status != "match":
        reason = result.get("mismatch_reason")
        reason = " ".join(reason.split())[:240] if isinstance(reason, str) else ""
        logger.info("Jewelry %s review rejected category=%s status=%s reason=%s",
                    stage, plan["category"], status, reason or "unspecified")
        raise JewelryCutoutError(
            f"{label} {stage} review failed. "
            + (reason or "The review could not confirm that all visible jewelry was preserved on white.")
        )
    return result.get("partially_visible") is True


def analyze_jewelry_views(
    images: list[Image.Image], jewelry_type: str = "auto", custom_prompt: str | None = None,
) -> dict[str, Any]:
    """Check product consistency and describe what each uploaded view actually shows."""
    try:
        parsed = _jewelry_vision(
            SYSTEM_JEWELRY_VISION_PROMPT + (
                "\nThe user grouped these photos as views of the same product. Inspect each image independently "
                "to confirm it shows designed jewelry; exclude unrelated objects and loose or ritual threads. "
                "Then compare persistent design details such as shape, settings and engravings across views. "
                "Return same_product as true only if all photos show the same product or members of the same "
                "identifiable matching set. Return false if different, or null if uncertain. Use jewelry_item "
                "to inventory physical pieces across the group exactly once, never counting photo repetitions. "
                "Return hero_index (zero-based), choosing the sharpest view showing the most distinctive design. "
                "Return views in upload order, one object per image with jewelry (boolean), angle (short label), "
                "visible_item_count (count of pieces visible in that image or null if obscured), "
                "partially_visible and visibility_limits as defined above, evaluated independently for this photo, "
                "details (only construction clearly visible in that photo), and box_2d (tight bounds around all "
                "visible product jewelry, [ymin, xmin, ymax, xmax] on a 0–1000 scale). Return missing_views as short "
                "labels for useful product angles or close-ups still needed to confirm obscured details. "
                "Keep it empty if nothing material is missing. Never infer hidden or mirrored features."
            ),
            f"Analyze these {len(images)} views of one product. Category hint: {jewelry_type}.",
            *images,
        )
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("Jewelry angle analysis could not be completed. Please retry.") from exc

    views = parsed.get("views")
    if not isinstance(views, list) or len(views) != len(images) or any(
        not isinstance(view, dict) or not isinstance(view.get("jewelry"), bool) for view in views
    ):
        raise RuntimeError("Jewelry angle analysis did not return a result for every upload.")
    if any(not view["jewelry"] for view in views):
        raise ValueError("Each angle must show identifiable jewelry. Remove unrelated photos and try again.")
    if parsed.get("same_product") is not True:
        raise ValueError("These views could not be confirmed as one jewelry product. Upload clearer matching angles or use Separate products.")

    inventory = parsed.get("jewelry_item")
    hero_index = parsed.get("hero_index")
    if not isinstance(inventory, dict) or not inventory or type(hero_index) is not int or not 0 <= hero_index < len(views):
        raise RuntimeError("Jewelry angle analysis did not identify a product and hero angle.")
    if str(inventory.get("category", "")).strip().lower() in APPAREL_ONLY_CATEGORIES:
        raise ValueError("No jewelry product was identified in the supplied views.")
    if _needs_jewelry_split(inventory):
        raise ValueError("Multiple jewelry products are visible. Use Separate products to generate an image for each.")
    angle_gallery = [
        {
            "angle": str(view.get("angle") or f"Angle {index + 1}").strip()[:64],
            "details": str(view.get("details") or "").strip()[:400],
        }
        for index, view in enumerate(views)
    ]
    hero = angle_gallery[hero_index]
    hero_count = views[hero_index].get("visible_item_count")
    hero_count = hero_count if type(hero_count) is int and hero_count > 0 else None
    # Aggregate descriptions can mention details that are absent from the hero photograph.
    plan = _finalize_jewelry_plan({
        "category": inventory.get("category"),
        "recognized_label": inventory.get("recognized_label"),
        "visible_piece_types": inventory.get("visible_piece_types"),
        "source_angle": hero["angle"],
        "visible_design_details": [hero["details"]],
        "partially_visible": views[hero_index].get("partially_visible"),
        "visibility_limits": views[hero_index].get("visibility_limits"),
        "item_count": hero_count,
        "preserve_source_angle": True,
        "prompt_source": "openai_vision",
    }, custom_prompt)
    if type(inventory.get("item_count")) is int and inventory["item_count"] > 0:
        plan["item_count"] = inventory["item_count"]
    plan["hero_reference_index"] = hero_index
    plan["hero_item_count"] = hero_count
    plan["angle_gallery"] = angle_gallery
    plan["angle_boxes"] = [view.get("box_2d") for view in views]
    missing = parsed.get("missing_views")
    plan["suggested_angles"] = [
        label.strip()[:120] for label in missing if isinstance(label, str) and label.strip()
    ][:6] if isinstance(missing, list) else []
    return plan


def analyze_jewelry_and_build_prompts(
    image: Image.Image,
    jewelry_type: str = "auto",
    custom_prompt: str | None = None,
    *,
    validate_upload: bool = False,
    preserve_source_angle: bool = False,
    group_products: bool = False,
) -> dict[str, Any]:
    """Build a reference-grounded studio prompt for a single photo."""
    instruction = JEWELRY_PRODUCT_INVENTORY_PROMPT if group_products else SYSTEM_JEWELRY_VISION_PROMPT
    if preserve_source_angle and not group_products:
        instruction += (
            "\nFor a same-angle catalog edit, include source_angle in jewelry_item. Describe the visible side, "
            "the camera elevation and the orientation of distinctive features in the frame. Also include box_2d "
            "as tight [ymin, xmin, ymax, xmax] bounds for the entire jewelry inventory on a 0 to 1000 scale. "
            "Keep the bounds off the person as far as the product shape permits."
        )
    if validate_upload:
        from app.core.image_processing.content_validation import validate_image_subject

        parsed = validate_image_subject(
            image,
            expected="jewelry",
            prompt_instruction=f"{instruction} Category hint: {jewelry_type}.",
            model=_jewelry_prompt_model(),
        )
    else:
        try:
            parsed = _jewelry_vision(
                instruction,
                f"Analyze the visible jewelry. Category hint: {jewelry_type}.",
                image,
            )
        except (httpx.HTTPError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as exc:
            logger.warning("Jewelry prompt inventory unavailable (%s); using the source photo.", type(exc).__name__)
            parsed = {}

    inventory = parsed.get("jewelry_item", {} if validate_upload else parsed)
    needs_separation_review = False
    missing_products = False
    if group_products and isinstance(inventory, dict):
        products = inventory.get("products")
        visible_product_count = inventory.get("visible_product_count")
        missing_products = type(visible_product_count) is int and visible_product_count > (
            len(products) if isinstance(products, list) else 0
        )
        candidates = products if isinstance(products, list) and products else [inventory]
        candidates = [
            product for product in candidates if isinstance(product, dict)
            and str(product.get("category", "")).strip().lower() not in APPAREL_ONLY_CATEGORIES
        ]
        single_earrings = sum(
            product.get("item_count") == 1 and _jewelry_product_types(product) == {"earrings"}
            for product in candidates
        )
        earring_count_conflict = any(
            product.get("item_count") != 2
            and _jewelry_product_types(product) == {"earrings"}
            and re.search(r"\b(?:pair|two|both)\b", str(product.get("piece_descriptor") or ""), re.I)
            for product in candidates
        )
        needs_separation_review = (
            missing_products or any(map(_needs_jewelry_split, candidates)) or single_earrings > 1 or earring_count_conflict
            or _has_repeated_jewelry_products(image, candidates)
        )
        if len(candidates) > 1:
            bounds = [reference_box_pixels(image, product.get("box_2d"), min_size=1) for product in candidates]
            needs_separation_review |= None in bounds or len(set(bounds)) != len(bounds)
    if needs_separation_review:
        observed_types = set().union(*(
            _jewelry_product_types(product) for product in candidates
        ))
        try:
            inspected = _jewelry_vision(
                instruction,
                "Return the populated jewelry_item.products array. Recheck product boundaries in the original "
                "photo. Separate different jewelry types and independent products of the same type. Check any individual "
                "earring for a counterpart with the same design. Give each matching pair one row with item_count 2 "
                "and bounds that include both visible earrings. Count physical earrings, not pairs. For each row "
                "return category, recognized_label, item_count, source_position, "
                "a populated box_2d of four integer coordinates, and concise visible_design_details about that product. "
                "Never return null or an empty array for box_2d. "
                "Check whether any listed pendant is physically attached to a listed necklace. In that case use "
                "one necklace row. If a separate pendant has its own visible chain or fitting, trace that chain "
                "and set independent_attachment to true for that row. Inspect the space inside the necklace for any "
                "other complete, independently wearable chains. Do not count loose clasp hardware."
                + (
                    f" The first scan counted {visible_product_count} products. Check the center, sides and "
                    "bottom of the photo for missing entries. Only include visible products."
                    if missing_products else ""
                ),
                image,
            )
        except (httpx.HTTPError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("Jewelry product separation is temporarily unavailable. Please retry.") from exc
        recovered = inspected.get("jewelry_item", inspected)
        products = recovered.get("products") if isinstance(recovered, dict) else None
        recovered_types = set().union(*(
            _jewelry_product_types(product) for product in products if isinstance(product, dict)
        )) if isinstance(products, list) else set()
        if "nose_jewelry" in recovered_types and "nose_jewelry" not in observed_types:
            # A second look can identify a hoop previously labeled as a ring.
            observed_types.discard("ring")
        if not isinstance(products, list) or not products or (missing_products and len(products) < visible_product_count) or any(
            not isinstance(product, dict) or _needs_jewelry_split(product) for product in products
        ) or not observed_types.issubset(recovered_types):
            raise ValueError("Could not separate all visible jewelry products. Upload a clearer photo or close-ups.")
        inventory = recovered

    product_inventory_missing = group_products and isinstance(inventory, dict) and (
        type(inventory.get("item_count")) is not int or inventory["item_count"] != 1
    ) and not inventory.get("products")
    if validate_upload and (
        product_inventory_missing
        or not isinstance(inventory, dict)
        or _jewelry_kinds(inventory or {"jewelry_description": parsed.get("product_evidence")}) == ["other"]
        or (inventory.get("category") == "jewelry_set" and len(_jewelry_kinds(inventory)) < 2)
    ) and not (
        group_products and isinstance(inventory, dict) and inventory.get("products")
    ):
        try:
            inspected = _jewelry_vision(
                instruction,
                "Return the populated jewelry_item.products array for this image." if group_products
                    else "Identify the confirmed individual jewelry types and counts.",
                image,
            )
            recovered = inspected.get("jewelry_item", inspected)
            if isinstance(recovered, dict) and (
                (group_products and recovered.get("products")) or _jewelry_kinds(recovered) != ["other"]
            ):
                inventory = recovered
        except (httpx.HTTPError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as exc:
            logger.warning("Jewelry inventory could not be refined (%s).", type(exc).__name__)
    if isinstance(inventory, dict) and inventory:
        plan = inventory.copy()
        plan["prompt_source"] = "openai_vision"
    else:
        plan = {"category": jewelry_type if jewelry_type != "auto" else "jewelry", "prompt_source": "reference"}
        if evidence := parsed.get("product_evidence"):
            plan["jewelry_description"] = evidence

    if group_products:
        count = plan.get("item_count")
        products = plan.get("products")
        visible_product_count = plan.get("visible_product_count")
        if products or type(count) is not int or count != 1:
            grouping_error = "Could not identify separate jewelry products. Upload a clearer photo or close-ups."
            if not isinstance(products, list) or not products:
                raise ValueError(grouping_error)
            product_plans = []
            products = [product for product in products if not isinstance(product, dict)
                        or str(product.get("category", "")).strip().lower() not in APPAREL_ONLY_CATEGORIES]
            if not products:
                raise ValueError("No jewelry product was identified in the photo.")
            if type(visible_product_count) is int and len(products) < visible_product_count:
                raise ValueError(grouping_error)
            bounds = [
                reference_box_pixels(image, product.get("box_2d"), min_size=1) if isinstance(product, dict) else None
                for product in products
            ]
            if len(products) > 1 and (None in bounds or len(set(bounds)) != len(bounds)):
                raise ValueError(grouping_error)
            paired_necklace_and_earrings = (
                len(products) == 2 and all(isinstance(product, dict) for product in products)
                and {_jewelry_kind(str(product.get("category", ""))) for product in products} == {"necklace", "earrings"}
            )
            for product in products:
                if not isinstance(product, dict) or _needs_jewelry_split(product):
                    raise ValueError(grouping_error)
                if not product.get("category") or not product.get("recognized_label"):
                    raise ValueError(grouping_error)
                count = product.get("item_count")
                if count is not None and (type(count) is not int or count < 1):
                    raise ValueError(grouping_error)
                product_plans.append(_finalize_jewelry_plan({
                    **product,
                    "isolate_product": len(products) > 1,
                    "paired_necklace_and_earrings": paired_necklace_and_earrings,
                    "companion_products": [
                        str(other.get("recognized_label") or other["category"])[:120]
                        + (f" at {str(other['source_position'])[:120]}" if other.get("source_position") else "")
                        for other in products if other is not product and isinstance(other, dict)
                        and (other.get("recognized_label") or other.get("category"))
                    ],
                    "preserve_source_angle": preserve_source_angle,
                    "source_angle": str(product.get("source_angle") or "").strip()[:240],
                    "prompt_source": "openai_vision",
                }, custom_prompt))
            nested_indices = [index for index, plan in enumerate(product_plans)
                              if plan["category"] in {"necklace", "pendant", "chain"}]
            nested_categories = {product_plans[index]["category"] for index in nested_indices}
            if len(nested_indices) == len(nested_categories) == 2 and "necklace" in nested_categories:
                for index in nested_indices:
                    product_plans[index]["has_nested_necklace_product"] = True
                if _has_repeated_jewelry_products(image, products) and all(
                    bounds[index] and find_nested_jewelry_cutout(image, bounds[index], product_plans[index]["category"])
                    is not None for index in nested_indices
                ):
                    for index in nested_indices:
                        category = product_plans[index]["category"]
                        if category != "necklace":
                            product_plans[index]["independent_attachment"] = True
                            products[index] = {**products[index], "category": category, "independent_attachment": True}
            if _has_repeated_jewelry_products(image, products):
                raise ValueError("The inventory describes the same jewelry more than once. Upload clearer product views.")
            return {"product_plans": product_plans}

        if str(plan.get("category", "")).strip().lower() in APPAREL_ONLY_CATEGORIES:
            raise ValueError("No jewelry product was identified in the photo.")
        if _is_mixed_jewelry_product(plan):
            raise ValueError("Could not separate all visible jewelry products. Upload a clearer photo or close-ups.")

    if preserve_source_angle or group_products:
        if not reference_box_pixels(image, plan.get("box_2d"), min_size=1):
            try:
                angle = _jewelry_vision(
                    "Localize only the jewelry in this photo. Return JSON containing box_2d as tight jewelry "
                    "bounds [ymin, xmin, ymax, xmax] on a 0 to 1000 scale, and source_angle as a description "
                    "of the visible side, angle and orientation. Exclude the hand from the box wherever possible.",
                    "Identify the original jewelry angle and tight crop bounds.",
                    image,
                )
                if not reference_box_pixels(image, plan.get("box_2d"), min_size=1) and angle.get("box_2d"):
                    plan["box_2d"] = angle["box_2d"]
                if not plan.get("source_angle") and angle.get("source_angle"):
                    plan["source_angle"] = angle["source_angle"]
            except (httpx.HTTPError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as exc:
                logger.warning("Jewelry angle localization could not be refined (%s).", type(exc).__name__)
        plan["preserve_source_angle"] = preserve_source_angle
        plan["source_angle"] = str(plan.get("source_angle") or "").strip()[:240]
    return _finalize_jewelry_plan(plan, custom_prompt)
