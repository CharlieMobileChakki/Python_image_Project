"""Flux1 image-edit request contracts used by Try-On."""
from dataclasses import dataclass
import math


DEFAULT_TRYON_MODEL = "seedream-5-0-flash"
_RATIOS = ("1:1", "4:3", "3:4", "16:9", "9:16", "3:2", "2:3", "21:9")
_SEEDREAM = _RATIOS[:-1] + ("2:1", "1:2", "21:9")
_GPT = _RATIOS + ("5:4", "4:5")
_NANO = _GPT + ("1:4", "4:1", "1:8", "8:1")
_SIZE = {"1K": 1024, "1.5K": 1536, "2K": 2048, "4K": 4096, "8K": 8192}


@dataclass(frozen=True)
class FluxImageModel:
    label: str
    max_references: int
    ratios: tuple[str, ...]
    tiers: tuple[str, ...]
    prices: tuple[int, ...]
    timeout: int = 120
    prompt_limit: int = 5000
    extra_reference_price: int = 0
    https_only: bool = False
    options: tuple[tuple[str, str], ...] = ()

    def parameters(self, width: int, height: int, *, baseline: bool = False) -> dict:
        def distance(ratio):
            w, h = map(int, ratio.split(":"))
            return abs(math.log(width * h / (height * w)))

        params = {"aspect_ratio": min(self.ratios, key=distance), **dict(self.options)}
        if self.tiers:
            edge = 1024 if baseline else max(width, height)
            params["resolution"] = next((tier for tier in self.tiers if _SIZE[tier] >= edge), self.tiers[-1])
        return params

    def estimate(self, parameters: dict, references: int) -> int:
        tier = parameters.get("resolution")
        price = self.prices[self.tiers.index(tier)] if tier else self.prices[0]
        return price + max(0, references - 1) * self.extra_reference_price


_SEEDREAM_TIERS = ("1K", "1.5K", "2K")
_HD_TIERS = ("1K", "2K", "4K")
FLUX_IMAGE_MODELS = {
    "gpt-image-2-6": FluxImageModel("GPT Image 2.6", 16, _GPT, (), (12,),
                                   options=(("version", "flare"), ("output_format", "png"))),
    "gpt-image-2-5": FluxImageModel("GPT Image 2.5", 16, _GPT, _HD_TIERS, (12, 16, 24),
                                   options=(("version", "flare"),)),
    "nano-banana-3": FluxImageModel("Nano Banana 3", 14, _NANO, (*_HD_TIERS, "8K"), (12, 16, 21, 24)),
    "nano-banana-2": FluxImageModel("Nano Banana 2", 14, _NANO, _HD_TIERS, (10, 14, 21)),
    "nano-banana-2-lite": FluxImageModel("Nano Banana 2 Lite", 14, _GPT, (), (6,)),
    "seedream-5-0-pro": FluxImageModel("Seedream 5.0 Pro", 10, _SEEDREAM, _SEEDREAM_TIERS, (6, 6, 10),
                                      timeout=240, extra_reference_price=1),
    "seedream-4-5": FluxImageModel("Seedream 4.5", 14, _RATIOS, ("2K", "4K"), (6, 6),
                                   prompt_limit=3000, https_only=True),
    DEFAULT_TRYON_MODEL: FluxImageModel("Seedream 5.0 Flash", 10, _SEEDREAM, _SEEDREAM_TIERS, (3, 3, 3), timeout=75),
}
