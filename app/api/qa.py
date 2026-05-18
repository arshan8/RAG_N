from fastapi import APIRouter
from app.schemas.api import QARequest, QAResponse
from app.services.qa_service import QAService

router = APIRouter()

qa_service = QAService()


@router.post("/qa", response_model=QAResponse)
async def answer(req: QARequest):
    resp = await qa_service.answer(req.query, collection=req.collection, top_k=req.top_k)
    return resp
