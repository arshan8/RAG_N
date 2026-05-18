from fastapi import APIRouter
from .documents import router as documents_router
from .qa import router as qa_router

router = APIRouter()
router.include_router(documents_router)
router.include_router(qa_router)
