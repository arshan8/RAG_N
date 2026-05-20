from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from app.schemas.api import DocumentUploadResponse
from app.services.processor import DocumentProcessor
from app.core.dependencies import get_document_processor

router = APIRouter()


@router.post("/documents/upload", response_model=DocumentUploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    processor: DocumentProcessor = Depends(get_document_processor)
):
    if file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="PDF required")
    data = await file.read()
    result = await processor.process_pdf(data, file.filename)
    return result
