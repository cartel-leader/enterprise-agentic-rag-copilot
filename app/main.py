from contextlib import asynccontextmanager
from threading import BoundedSemaphore

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.api.errors import install_handlers
from app.api.routes import router
from app.core import observability
from app.core.config import BASE_DIR, get_settings
from app.core.logging import configure_logging
from app.services.audit import init_db
from app.services.readiness import Readiness

configure_logging()
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    app.state.query_slots = BoundedSemaphore(settings.max_concurrent_queries)
    app.state.readiness = Readiness()
    observability.get_client()
    try:
        yield
    finally:
        app.state.readiness.close()
        observability.flush()


app = FastAPI(title=settings.app_name, version="1.0.0", lifespan=lifespan)

install_handlers(app)
app.include_router(router)
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(request, "index.html", {"app_name": settings.app_name})
