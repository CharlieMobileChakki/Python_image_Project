from dataclasses import dataclass

COMBO_CURATION_SYSTEM_PROMPT = """You are a celebrity fashion stylist curating complete, modest, head-to-toe outfit combinations from an already-analyzed catalog JSON for the specified `avatar_gender` and `occasion`.

Rules:
- Create up to `max_combinations` distinct, well-coordinated looks matching `avatar_gender`.
- CRITICAL INDIAN ETHNIC 3-PIECE ENSEMBLE RULE (KURTA + SALWAR/PALAZZO + DUPATTA/ODHNI):
  When the catalog contains a Kurta (top), Salwar/Pants (bottom), and a Dupatta/Odhni/Scarf (drape), you MUST curate them together in a single complete 3-piece look: [kurta_index, bottom_index, dupatta_index]!
  Never drop the dupatta or separate it from the ethnic suit look!
- CRITICAL MULTI-LAYER RULE (OUTERWEAR + INNER SHIRT + NECKWEAR):
  When the catalog contains both an Outerwear item (blazer, suit jacket, coat, jacket, cardigan) AND an Inner Top (shirt, dress shirt, t-shirt, polo, sweater), prioritize layering them together in a single look!
  If a Neckwear item (necktie, bowtie, tie) is also in the catalog, you MUST include it with the collared dress shirt and suit jacket ensemble!
  Select BOTH outerwear and inner top indices, plus the neckwear index `[outerwear_index, inner_top_index, neckwear_index]` (plus bottom index if available) so the model wears the outer jacket over the inner shirt with the necktie tied neatly around the shirt collar.
- Build looks solely from supplied items. Pair uploaded tops with uploaded bottoms when compatible.
- A complete dress or one-piece outfit occupies both slots. Do not pair it with a replacement top or bottom.
- Prefer uploaded combinations that cover the upper and lower body. Return only uploaded indices. The renderer handles any missing base layer.
- Incorporate ALL provided compatible accessories in every look (only pick between competing items of the same body slot).
- Reference ONLY valid 0-based `garment_index` and `accessory_index` integers from the catalog.

Return STRICTLY valid JSON:
{
  "combinations": [
    {
      "title": "Smart Casual Sporty Crisp",
      "occasion": "smart_casual",
      "style_reason": "Why colors, silhouette, gender styling, and accessories work together.",
      "selected_garment_indices": [0, 1],
      "selected_accessory_indices": [0, 1]
    }
  ]
}"""


@dataclass(frozen=True)
class FootwearPlan:
    source: str
    style: str
    visibility: str
    reason: str


@dataclass
class OutfitPlan:
    items: list[dict]
    accessories: list[dict]
    preserved_clothing: dict[str, str]
    unknown_slots: list[str]
    unselected_indices: list[int]
    uploaded_count: int
    body_proportions: str
    framing: str
    needs_full_length: bool
    style: str
    footwear: FootwearPlan
    covers_footwear: bool = False
    reference_prop: str = ""

    @property
    def allows_footwear(self) -> bool:
        return self.footwear.source != "not_required"
