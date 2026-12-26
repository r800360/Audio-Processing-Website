"""Local WSGI entry point. Run from the repository root with python -m backend.app."""
from frontend.audio_service import create_app

app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050)
