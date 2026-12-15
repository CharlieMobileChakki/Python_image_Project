"""Print or execute a bounded, paired text-versus-neutral-diagram Flux1 benchmark."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv

from app.integrations.flux1.models import FLUX_IMAGE_MODELS
from app.integrations.prompt_store import run_script_with_prompts
from app.core.tryon.metrics import TryOnMetrics, tryon_metrics
from app.core.tryon.pipeline import process_virtual_tryon_pipeline


MODELS = ("seedream-5-0-flash", "nano-banana-2-lite", "nano-banana-2", "gpt-image-2-6")
SAMPLES = Path(__file__).resolve().parents[1] / "samples"
SUIT = ("face sample.jpeg", (("coat.jpeg", "outerwear"), ("shirt.jpeg", "top"), ("paint.jpeg", "bottom")),
        "pose/Flux1.AI-2026-12-13 (11).jpeg")
SAREE = ("female/face.jpeg", (("female/Flux1.AI-2026-12-13 (12).jpeg", "auto"),),
         "pose/ARISSA-72609-01_beef20b4-56ca-47b0-9f6c-3953cb24e177.webp")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", choices=("screening", "full"), default="screening")
    parser.add_argument("--approved-budget", type=int, help="Explicitly approved Flux1 credit cap. Omit for a dry run.")
    parser.add_argument("--output", type=Path, default=Path("test_output/tryon-phase2-comparison"))
    args = parser.parse_args()
    cases = {
        "tailored-suit": (SUIT, ("text", "diagram")),
        "long-hem-saree": (SAREE, ("text", "diagram") if args.matrix == "full" else ("text",)),
    }
    cost = {
        model: FLUX_IMAGE_MODELS[model].estimate(FLUX_IMAGE_MODELS[model].parameters(1536, 2048, baseline=True), 6)
        for model in MODELS
    }
    matrix = {name: list(modes) for name, (_, modes) in cases.items()}
    blocks = sum(len(modes) for modes in matrix.values())
    total = sum(cost.values()) * blocks
    print(json.dumps({"matrix": matrix, "models": cost, "renders": blocks * len(MODELS),
                      "estimated_flux1_credits": total, "quality_retries": 0}, indent=2), flush=True)
    if args.approved_budget is None:
        return
    if args.approved_budget < total:
        parser.error("Approved cap does not cover the requested matrix. No requests submitted.")
    load_dotenv()
    for name, ((portrait, garments, pose), modes) in cases.items():
        destination = args.output / name
        # Prevent an accidental rerun of an already attempted paid case.
        destination.mkdir(parents=True, exist_ok=False)
        events = []
        metrics = TryOnMetrics()
        token = tryon_metrics.set(metrics)
        started = perf_counter()

        def progress(stage, details):
            details = dict(details)
            details.pop("job_id", None)
            if "candidate" in details:
                image = details.pop("candidate")
                label = details["comparison_id"]
                suffix = "native" if stage == "Provider native image" else "final"
                image.save(destination / f"{label}-{suffix}.png")
            events.append({"stage": stage, "details": details})
            (destination / "events.json").write_text(json.dumps(events, indent=2), encoding="utf-8")
            print(name, stage, details.get("comparison_id") or "", flush=True)

        try:
            result = run_script_with_prompts(
                "tryon", "benchmark_tryon_phase2", process_virtual_tryon_pipeline,
                (SAMPLES / portrait).read_bytes(),
                [{"filename": Path(path).name, "bytes": (SAMPLES / path).read_bytes(), "role_hint": role}
                 for path, role in garments],
                pose_reference_bytes=(SAMPLES / pose).read_bytes(), benchmark_models=MODELS,
                benchmark_pose_modes=modes, progress=progress, quality_preset="high",
            )
            for record in result["models"]:
                record.pop("job_id", None)
        except (RuntimeError, ValueError) as exc:
            result = {"error": str(exc)}
        finally:
            tryon_metrics.reset(token)
        result.update(metrics=metrics.snapshot(), elapsed=round(perf_counter() - started, 2))
        (destination / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
