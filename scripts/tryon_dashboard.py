"""Loopback-only Flask dashboard for the production Try-On pipeline."""
from io import BytesIO
from hashlib import sha256
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
from threading import Lock, Thread
from time import monotonic

from dotenv import load_dotenv
from flask import Flask, abort, jsonify, request, send_file, session
from PIL import Image

if __name__ == "__main__":
    load_dotenv()

from app.core.tryon.metrics import TryOnMetrics, tryon_metrics
from app.integrations.flux1.models import DEFAULT_TRYON_MODEL, FLUX_IMAGE_MODELS
from app.integrations.prompt_store import run_script_with_prompts
from app.core.http import MAX_UPLOAD_BYTES
from app.core.image_processing.content_validation import validate_image_subject
from app.core.tryon.pipeline import process_virtual_tryon_pipeline


def create_app() -> Flask:
    app = Flask(__name__)
    app.config.update(
        SECRET_KEY=secrets.token_bytes(32),
        TRUSTED_HOSTS=["127.0.0.1", "localhost"],
        MAX_CONTENT_LENGTH=15 * MAX_UPLOAD_BYTES + 65536,
        SESSION_COOKIE_SAMESITE="Strict",
        DEBUG=False,
    )
    jobs = {}
    comparison_history = {}
    lock = Lock()
    access_token = secrets.token_urlsafe(32)
    app.config["DASHBOARD_ACCESS_TOKEN"] = access_token

    @app.before_request
    def restrict_access():
        if request.remote_addr not in {"127.0.0.1", "::1"}:
            abort(403)
        if request.path.startswith("/local/") and not secrets.compare_digest(
            request.headers.get("X-Try-On-Token", "").encode(), access_token.encode()
        ):
            abort(403)

    @app.after_request
    def private_response(response):
        response.headers["Cache-Control"] = "no-store"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    @app.get("/")
    def index():
        return send_file(Path(__file__).with_name("tryon_dashboard.html"))

    @app.get("/local/models")
    def list_models():
        return jsonify(default=DEFAULT_TRYON_MODEL, models=[
            {"id": model_id, "label": model.label, "https_only": model.https_only}
            for model_id, model in FLUX_IMAGE_MODELS.items()
        ])

    def read_photo(upload):
        raw = upload.read(MAX_UPLOAD_BYTES + 1)
        if not raw or len(raw) > MAX_UPLOAD_BYTES:
            raise ValueError(f"Each image must be nonempty and at most {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
        with Image.open(BytesIO(raw)) as photo:
            if photo.width * photo.height > 24_000_000:
                raise ValueError("Use images of 24 megapixels or less.")
            photo.verify()
        return raw

    def run_job(job, portrait, garments, accessories, variant, models, pose_reference, pose_modes):
        metrics = TryOnMetrics()
        token = tryon_metrics.set(metrics)

        def progress(stage, details):
            candidate = details.pop("candidate", None)
            preview = None
            if candidate is not None:
                with BytesIO() as buffer:
                    candidate.save(buffer, format="PNG")
                    preview = buffer.getvalue()
            with lock:
                job["stage"] = stage
                job["events"].append({"stage": stage, "details": details})
                job["metrics"] = metrics.snapshot()
                if stage == "Outfit and pose planned":
                    job["pose_study"] = details.get("pose_reference")
                if stage == "Image reviewed":
                    job["actual_landmarks"] = details["garments"].get("observed_landmarks", {})
                if stage == "Model complete" and not job.get("actual_landmarks"):
                    job["actual_landmarks"] = details.get("outfit_review", {}).get("observed_landmarks", {})
                if preview is not None:
                    slot = details.get("comparison_id") or details.get("model_id")
                    if stage == "Provider native image":
                        if slot:
                            job["native_images"][slot] = preview
                        else:
                            job["native_image"] = preview
                    elif slot:
                        job["images"][slot] = preview
                    else:
                        job["image"] = preview
                if stage == "Model complete":
                    job["models"].append(details)

        try:
            if models:
                progress("Checking portrait recognition", {})
                metrics.increment("recognition_checks")
                validate_image_subject(portrait, "portrait")
                process_virtual_tryon_pipeline(
                    portrait, garments, accessories, max_combinations=1, pose_variant=variant,
                    progress=progress, benchmark_models=models, pose_reference_bytes=pose_reference,
                    pose_history=job["pose_history"],
                    previous_pose_landmarks=job["previous_pose_landmarks"],
                    benchmark_pose_modes=pose_modes,
                )
                with lock:
                    history = comparison_history.setdefault(job["owner"], {})
                    for result in job["models"]:
                        if not result["attempted"]:
                            continue
                        totals = history.setdefault(result["model_id"], dict(attempts=0, generated=0, accepted=0,
                                                                             credits=0, known_costs=0))
                        totals["attempts"] += 1
                        totals["generated"] += result["generated"]
                        totals["accepted"] += result["accepted"]
                        if type(result.get("credits")) is int:
                            totals["known_costs"] += 1
                            totals["credits"] += 0 if result.get("credits_refunded") is True else result["credits"]
                    job["stage"] = "Complete"
            else:
                with TemporaryDirectory(prefix="local-tryon-") as directory:
                    result = process_virtual_tryon_pipeline(
                        portrait, garments, accessories, max_combinations=1, pose_variant=variant,
                        progress=progress, output_dir=Path(directory), pose_reference_bytes=pose_reference,
                        pose_history=job["pose_history"],
                        previous_pose_landmarks=job["previous_pose_landmarks"],
                    )
                    filename = result["combinations"][0]["url"].rsplit("/", 1)[-1]
                    image = (Path(directory) / filename).read_bytes()
                with lock:
                    job["image"] = image
                    job["stage"] = "Complete"
        except Exception as exc:
            app.logger.exception("Local try-on job failed")
            with lock:
                job["error"] = str(getattr(exc, "detail", None) or exc)[:700] or type(exc).__name__
                job["stage"] = "Failed"
        finally:
            with lock:
                job["metrics"] = metrics.snapshot()
                job["finished"] = monotonic()
            tryon_metrics.reset(token)

    @app.post("/local/run")
    def run():
        uploads = request.files.getlist("garments")
        if "avatar" not in request.files or not 1 <= len(uploads) <= 12:
            return jsonify(error="Upload one original portrait and one to twelve garment images."), 400
        try:
            variant = int(request.form.get("variant", "0"))
            models = tuple(dict.fromkeys(request.form.getlist("models")))
            if any(model not in FLUX_IMAGE_MODELS for model in models):
                raise ValueError("Choose supported Flux1 models.")
            guidance = request.form.get("pose_guidance", "text")
            if guidance not in ("text", "paired") or (guidance != "text" and not models):
                raise ValueError("Paired diagram guidance requires benchmark mode.")
            pose_modes = ("text", "diagram") if guidance == "paired" else ("text",)
            portrait = read_photo(request.files["avatar"])
            garments = [{"bytes": read_photo(file), "filename": file.filename, "role_hint": "auto"} for file in uploads]
            shoe = request.files.get("footwear")
            accessories = [{"bytes": read_photo(shoe), "filename": shoe.filename, "role_hint": "footwear"}] if shoe else []
            pose_photo = request.files.get("pose_reference")
            pose_reference = read_photo(pose_photo) if pose_photo else None
        except (ValueError, OSError, Image.DecompressionBombError) as exc:
            return jsonify(error=f"Invalid image or pose variation. {exc}"), 400

        owner = session.setdefault("owner", secrets.token_urlsafe(24))
        job_id = secrets.token_urlsafe(16)
        input_key = tuple(sha256(raw).digest() for raw in (
            portrait, pose_reference or b"", *(entry["bytes"] for entry in garments + accessories),
        ))
        with lock:
            if any(job["finished"] is None for job in jobs.values()):
                return jsonify(error="A run is already in progress."), 409
            previous = next(iter(jobs.values()), {})
            pose_history = ()
            previous_pose_landmarks = {}
            if previous.get("owner") == owner and previous.get("input_key") == input_key:
                pose_history = previous["pose_history"]
                previous_pose_landmarks = previous.get("actual_landmarks", {})
                if previous.get("pose_study") and (previous["image"] or previous["images"]):
                    pose_history = (*pose_history, previous["pose_study"])[-5:]
            # Only the latest run is needed by the dashboard.
            jobs.clear()
            job = {"owner": owner, "stage": "Queued", "events": [], "metrics": {},
                   "started": monotonic(), "finished": None, "error": None, "image": None, "models": [], "images": {},
                   "native_image": None, "native_images": {},
                   "input_key": input_key, "pose_history": pose_history,
                   "previous_pose_landmarks": previous_pose_landmarks}
            jobs[job_id] = job
        Thread(target=run_script_with_prompts,
               args=("tryon", "/local/run", run_job, job, portrait, garments, accessories, variant, models, pose_reference, pose_modes),
               daemon=True).start()
        return jsonify(job_id=job_id), 202

    @app.get("/local/jobs/<job_id>")
    def status(job_id):
        with lock:
            job = jobs.get(job_id)
            if job is None or job["owner"] != session.get("owner"):
                abort(404)
            elapsed = (job["finished"] or monotonic()) - job["started"]
            return jsonify(stage=job["stage"], events=job["events"], metrics=job["metrics"], error=job["error"],
                           done=job["finished"] is not None, has_image=job["image"] is not None,
                           has_native_image=job["native_image"] is not None, native_images=list(job["native_images"]),
                           accepted=job["stage"] == "Complete", elapsed=round(elapsed, 1),
                           models=job["models"], available_images=list(job["images"]),
                           history=comparison_history.get(job["owner"], {}))

    @app.get("/local/jobs/<job_id>/image")
    def output(job_id):
        with lock:
            job = jobs.get(job_id)
            if job is None or job["owner"] != session.get("owner"):
                abort(404)
            image = job["native_image" if request.args.get("version") == "native" else "image"]
            if image is None:
                abort(404)
        return send_file(BytesIO(image), mimetype="image/png", download_name="try-on.png")

    @app.get("/local/jobs/<job_id>/image/<model_id>")
    def model_output(job_id, model_id):
        with lock:
            job = jobs.get(job_id)
            if job is None or job["owner"] != session.get("owner"):
                abort(404)
            images = job["native_images" if request.args.get("version") == "native" else "images"]
            if model_id not in images:
                abort(404)
            image = images[model_id]
        return send_file(BytesIO(image), mimetype="image/png", download_name=f"{model_id}.png")

    return app


if __name__ == "__main__":
    dashboard = create_app()
    print(f"Open http://127.0.0.1:5051/#access={dashboard.config['DASHBOARD_ACCESS_TOKEN']}", flush=True)
    dashboard.run(host="127.0.0.1", port=5051, debug=False, use_reloader=False)
