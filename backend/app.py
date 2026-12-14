import os
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import logging
logger = logging.getLogger("uvicorn.error")

app = FastAPI(title="TaoLens Translation API")

# No database, account, history, or application-level translation storage.
# CORS is restricted to the browser extension's permitted origins where possible.
allowed_origins = os.getenv("ALLOWED_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in allowed_origins if origin.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

class TranslationRequest(BaseModel):
    text: str = Field(min_length=1, max_length=450)

@app.get("/health")
async def health():
    return {"ok": True, "storage": "disabled"}

@app.post("/api/translate")
async def translate(payload: TranslationRequest):
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            response = await client.get(
                "https://api.mymemory.translated.net/get",
                params={"q": payload.text, "langpair": "zh-CN|vi"},
            )
            response.raise_for_status()
            data = response.json()
        translated = data.get("responseData", {}).get("translatedText")
        if not translated:
            raise ValueError("Empty translation")
        return {"translation": translated}
    except httpx.HTTPStatusError as exc:
        logger.error(
            "Translation provider HTTP error: status=%s",
            exc.response.status_code
        )
        raise HTTPException(
            status_code=502,
            detail="Translation provider unavailable"
        )

    except httpx.RequestError as exc:
        logger.error(
            "Translation provider connection error: %s",
            type(exc).__name__
        )
        raise HTTPException(
            status_code=502,
            detail="Translation provider unavailable"
        )

    except Exception as exc:
        logger.error(
            "Translation processing error: %s",
            type(exc).__name__
        )
        raise HTTPException(
            status_code=502,
            detail="Translation provider unavailable"
        )
