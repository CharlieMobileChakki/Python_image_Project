"""Serve a local test page alongside the real jewelry API."""

import os
from pathlib import Path

import uvicorn
from fastapi.responses import FileResponse

HOST = "127.0.0.1"
PORT = 8765
BASE_URL = f"http://{HOST}:{PORT}"
PAGE = Path(__file__).with_suffix(".html")


def main() -> None:
    os.environ["MONGODB_ENVIRONMENT"] = "disabled"
    from app.main import app

    # The normal service uses a production URL for loopback requests.
    os.environ["PUBLIC_BASE_URL"] = BASE_URL

    @app.get("/jewelry-test", include_in_schema=False)
    async def jewelry_test_page() -> FileResponse:
        return FileResponse(PAGE, media_type="text/html", headers={"Cache-Control": "no-store"})

    uvicorn.run(app, host=HOST, port=PORT)


if __name__ == "__main__":
    main()
