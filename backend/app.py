
import os
import logging
import httpx

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

logger = logging.getLogger("uvicorn.error")

app = FastAPI(title="TaoLens Translation API")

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
        async with httpx.AsyncClient(
            timeout=20,
            follow_redirects=True,
            headers={"User-Agent": "TaoLens/0.3"}
        ) as client:

            response = await client.get(
                "https://api.mymemory.translated.net/get",
                params={
                    "q": payload.text,
                    "langpair": "zh-CN|vi"
                }
            )

            logger.info(
                "Translation provider HTTP status: %s",
                response.status_code
            )

            response.raise_for_status()

            data = response.json()

        provider_status = data.get("responseStatus")

        if provider_status != 200:
            logger.error(
                "Translation provider returned status: %s",
                provider_status
            )
            raise HTTPException(
                status_code=502,
                detail="Translation provider rejected request"
            )

        translated = data.get("responseData", {}).get("translatedText")

        if not translated:
            logger.error("Translation provider returned empty translation")
            raise HTTPException(
                status_code=502,
                detail="Empty translation"
            )

        return {"translation": translated}

    except HTTPException:
        raise

    except httpx.HTTPStatusError as exc:
        logger.error(
            "Provider HTTP error: %s",
            exc.response.status_code
        )
        raise HTTPException(
            status_code=502,
            detail="Translation provider HTTP error"
        )

    except httpx.RequestError as exc:
        logger.error(
            "Provider connection error: %s",
            type(exc).__name__
        )
        raise HTTPException(
            status_code=502,
            detail="Translation provider connection error"
        )

    except Exception as exc:
        logger.error(
            "Translation processing error: %s",
            type(exc).__name__
        )
        raise HTTPException(
            status_code=502,
            detail="Translation processing error"
        )
