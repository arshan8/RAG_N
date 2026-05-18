from fastapi import APIRouter, UploadFile, File, HTTPException
from app.schemas.api import DocumentUploadResponse
from app.services.processor import DocumentProcessor

router = APIRouter()

processor = DocumentProcessor()


@router.post("/documents/upload", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...)):
    if file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="PDF required")
    data = await file.read()
    result = await processor.process_pdf(data, file.filename)
    return result
