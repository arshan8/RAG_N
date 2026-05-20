from fastapi import APIRouter, Depends
from app.schemas.api import QARequest, QAResponse
from app.services.qa_service import QAService
from app.core.dependencies import get_qa_service

router = APIRouter()


@router.post("/qa", response_model=QAResponse)
async def answer(
    req: QARequest,
    qa_service: QAService = Depends(get_qa_service)
):
    resp = await qa_service.answer(
        req.query,
        collection=req.collection,
        top_k=req.top_k
    )
    return resp
