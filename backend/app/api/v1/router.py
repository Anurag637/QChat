from fastapi import APIRouter

from backend.app.api.v1.endpoints import agents, auth, chat, models, monitoring, routing, sessions, templates

router = APIRouter()
router.include_router(auth.router, prefix="/auth", tags=["Auth"])
router.include_router(agents.router, prefix="/agents", tags=["Agents"])
router.include_router(chat.router, prefix="/chat", tags=["Chat"])
router.include_router(sessions.router, prefix="/sessions", tags=["Sessions"])
router.include_router(routing.router, prefix="/routing", tags=["Routing"])
router.include_router(models.router, prefix="/models", tags=["Models"])
router.include_router(templates.router, prefix="/templates", tags=["Templates"])
router.include_router(monitoring.router, prefix="/monitoring", tags=["Monitoring"])
