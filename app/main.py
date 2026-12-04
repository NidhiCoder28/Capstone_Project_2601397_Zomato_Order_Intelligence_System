"""Minimal FastAPI entry point for local and Docker startup."""

from fastapi import FastAPI


app = FastAPI(
    title="Zomato Order Intelligence Platform",
    version="0.1.0",
    description="Synthetic-data capstone API.",
)


@app.get("/", tags=["status"])
def root() -> dict[str, str]:
    """Return a small service description."""
    return {
        "service": "Zomato Order Intelligence Platform",
        "status": "ok",
    }


@app.get("/health", tags=["status"])
def health() -> dict[str, str]:
    """Report that the API process is responding."""
    return {"status": "ok"}
