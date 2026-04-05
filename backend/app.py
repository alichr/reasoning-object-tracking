import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from backend.config import BASE_DIR
from backend.models import gemma, sam
from backend.routers import upload, ws

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models at startup, clean up on shutdown."""
    logger.info("Loading models...")
    gemma.load_model()
    sam.load_model()
    logger.info("All models loaded. Server ready.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="Reasoning Object Tracking",
    description="Track objects in video using Gemma 4 reasoning + SAM 3 segmentation",
    lifespan=lifespan,
)

app.include_router(upload.router)
app.include_router(ws.router)

# Serve frontend static files
app.mount("/", StaticFiles(directory=str(BASE_DIR / "frontend"), html=True), name="frontend")
