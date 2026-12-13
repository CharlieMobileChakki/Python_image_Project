"""Loopback-only Flask dashboard for the production Try-On pipeline."""
from io import BytesIO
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

from app.core.ai_generation.tryon_metrics import TryOnMetrics, tryon_metrics
from app.api.studio_routes import MAX_UPLOAD_BYTES
from app.core.pipeline.virtual_tryon import process_virtual_tryon_pipeline


def create_app() -> Flask:
    app = Flask(__name__)
    app.config.update(
        SECRET_KEY=secrets.token_bytes(32),
        TRUSTED_HOSTS=["127.0.0.1", "localhost"],
        MAX_CONTENT_LENGTH=13 * MAX_UPLOAD_BYTES,
        SESSION_COOKIE_SAMESITE="Strict",
        DEBUG=False,
    )
    jobs = {}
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

    def read_photo(upload):
        raw = upload.read(MAX_UPLOAD_BYTES + 1)
        if not raw or len(raw) > MAX_UPLOAD_BYTES:
            raise ValueError(f"Each image must be nonempty and at most {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
        with Image.open(BytesIO(raw)) as photo:
            if photo.width * photo.height > 24_000_000:
                raise ValueError("Use images of 24 megapixels or less.")
            photo.verify()
        return raw

    def run_job(job, portrait, garments, variant):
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
                if preview is not None:
                    job["image"] = preview

        try:
            with TemporaryDirectory(prefix="local-tryon-") as directory:
                result = process_virtual_tryon_pipeline(
                    portrait, garments, max_combinations=1, pose_variant=variant,
                    progress=progress, output_dir=Path(directory),
                )
                filename = result["combinations"][0]["url"].rsplit("/", 1)[-1]
                image = (Path(directory) / filename).read_bytes()
            with lock:
                job["image"] = image
                job["stage"] = "Complete"
        except Exception as exc:
            app.logger.exception("Local try-on job failed")
            with lock:
                job["error"] = str(exc)[:700] or type(exc).__name__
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
            portrait = read_photo(request.files["avatar"])
            garments = [{"bytes": read_photo(file), "filename": file.filename, "role_hint": "auto"} for file in uploads]
        except (ValueError, OSError, Image.DecompressionBombError) as exc:
            return jsonify(error=f"Invalid image or pose variation. {exc}"), 400

        owner = session.setdefault("owner", secrets.token_urlsafe(24))
        job_id = secrets.token_urlsafe(16)
        with lock:
            if any(job["finished"] is None for job in jobs.values()):
                return jsonify(error="A run is already in progress."), 409
            # Only the latest run is needed by the dashboard.
            jobs.clear()
            job = {"owner": owner, "stage": "Queued", "events": [], "metrics": {},
                   "started": monotonic(), "finished": None, "error": None, "image": None}
            jobs[job_id] = job
        Thread(target=run_job, args=(job, portrait, garments, variant), daemon=True).start()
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
                           accepted=job["stage"] == "Complete", elapsed=round(elapsed, 1))

    @app.get("/local/jobs/<job_id>/image")
    def output(job_id):
        with lock:
            job = jobs.get(job_id)
            if job is None or job["owner"] != session.get("owner") or job["image"] is None:
                abort(404)
            image = job["image"]
        return send_file(BytesIO(image), mimetype="image/png", download_name="try-on.png")

    return app


if __name__ == "__main__":
    dashboard = create_app()
    print(f"Open http://127.0.0.1:5051/#access={dashboard.config['DASHBOARD_ACCESS_TOKEN']}", flush=True)
    dashboard.run(host="127.0.0.1", port=5051, debug=False, use_reloader=False)
