"""Keep accessory identity and wear position consistent from analysis through review."""

import re


JEWELRY_WEAR = {
    "headpiece": (
        r"maang tikkas?|mang tikkas?|maang tikas?|mang tikas?|matha pattis?|borlas?|headpieces?|forehead jewelry",
        "secured along the hair part with its ornament resting at the upper forehead; keep its chain on the scalp",
    ),
    "necklace": (
        r"necklaces?|necklace chains?|chains?|pendants?|chokers?|haars?|mangalsutras?",
        "fastened around the neck, with the front and any pendant resting naturally at the collarbone or upper chest",
    ),
    "earrings": (
        r"earrings?|ear studs?|studs?|ear hoops?|jhumkas?|jhumkis?|balis?",
        "attached at the earlobes, one per ear for a pair; move loose hair slightly to reveal the supplied pieces",
    ),
    "bangles": (
        r"bangles?|bracelets?|kadas?|karas?|chudis?|choodis?|churis?|kangan(?:s)?|wrist cuffs?",
        "encircling the wrist at the cuff, with each supplied bangle or bracelet visible; never floating or held",
    ),
    "ring": (
        r"rings?|finger rings?",
        "fitted around a finger at a natural scale",
    ),
    "anklet": (
        r"anklets?|payals?",
        "fastened around the ankle above the foot",
    ),
    "nose_ring": (
        r"nose rings?|nose studs?|nath(?:s)?",
        "attached naturally at the nose piercing position shown by the product type",
    ),
}
_JEWELRY_ORDER = ("headpiece", "nose_ring", "earrings", "anklet", "bangles", "necklace", "ring")
_OTHER_ACCESSORIES = re.compile(
    r"\b(?:bags?|purses?|handbags?|clutches?|totes?|backpacks?|belts?|watches?|wristwatches?|shoes?|heels?|"
    r"boots?|sneakers?|sandals?|glasses|eyewear|sunglasses|caps?|hats?|scarves?|dupattas?|shawls?|ties?|cufflinks?)\b"
)


def _jewelry_kind(text: str) -> str | None:
    text = re.sub(r"[_-]", " ", text).lower()
    if _OTHER_ACCESSORIES.search(text):
        return None
    return next((kind for kind in _JEWELRY_ORDER if re.search(rf"\b(?:{JEWELRY_WEAR[kind][0]})\b", text)), None)


def jewelry_components(item: dict) -> list[dict]:
    """Use the observed set components, or infer the kind for older or fallback catalog entries."""
    labels = [str(item.get(field) or "") for field in ("accessory_type", "title")]
    inferred = [_jewelry_kind(label) for label in labels]
    components = item.get("jewelry_components")
    if isinstance(components, list):
        observed = {}
        for part in components:
            if not isinstance(part, dict) or not isinstance(part.get("kind"), str):
                continue
            label = part["kind"].strip().lower()
            kind = label if label in JEWELRY_WEAR else _jewelry_kind(label)
            if kind and kind not in observed:
                count = part.get("count")
                observation = {"kind": kind, "count": count if type(count) is int and count > 0 else None}
                if kind == "bangles":
                    observation["wrists"] = 2 if part.get("wrists") == 2 else 1
                observed[kind] = observation
        if set(observed) == {"necklace"} and "headpiece" in inferred:
            return [{"kind": "headpiece", "count": observed["necklace"]["count"]}]
        if observed:
            return list(observed.values())

    # A nose ring must not be classified as a finger ring, and an anklet can be made of chain.
    if any(_OTHER_ACCESSORIES.search(re.sub(r"[_-]", " ", label).lower()) for label in labels):
        return []
    # Prefer a specific anatomical placement over a generic label such as "pendant".
    kind = next((kind for kind in _JEWELRY_ORDER if kind in inferred), None)
    if kind:
        count = 2 if kind == "earrings" and any(re.search(r"\bpair\b", label, re.I) for label in labels) else None
        return [{"kind": kind, "count": count, **({"wrists": 1} if kind == "bangles" else {})}]
    return []


def accessory_wear(item: dict) -> str:
    parts = jewelry_components(item)
    if not parts:
        return str(item.get("body_placement") or "in its natural worn position")[:120]
    instructions = []
    for part in parts:
        kind, count = part["kind"], part["count"]
        placement = JEWELRY_WEAR[kind][1]
        if kind == "earrings" and count == 1:
            placement = "attached to one visible earlobe; use only the supplied single earring"
        if kind == "bangles":
            placement += (
                "; split the supplied pieces across both wrists without duplicating them"
                if part["wrists"] == 2 else
                "; wear this set on exactly one wrist and do not repeat it on the other"
            )
        label = kind.replace("_", " ")
        if count is not None and (kind != "earrings" or count != 1):
            label = f"{label} (exactly {count} supplied {'piece' if count == 1 else 'pieces'} total)"
        instructions.append(f"{label} {placement}")
    return "; ".join(instructions)
