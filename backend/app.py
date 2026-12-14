
import os
import logging
import asyncio
import time

import httpx

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

logger = logging.getLogger("uvicorn.error")

app = FastAPI(title="TaoLens Translation API")

allowed_origins = os.getenv("ALLOWED_ORIGINS", "*").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in allowed_origins
        if origin.strip()
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

class TranslationRequest(BaseModel):
    text: str = Field(min_length=1, max_length=450)


# Runtime-only controls: no database or disk storage.
translation_lock = asyncio.Lock()
last_request_time = 0.0
blocked_until = 0.0

MIN_REQUEST_INTERVAL = 1.5
DEFAULT_COOLDOWN = 60


@app.get("/health")
async def health():
    return {
        "ok": True,
        "storage": "disabled",
        "provider": "MyMemory"
    }


@app.post("/api/translate")
async def translate(payload: TranslationRequest):
    global last_request_time, blocked_until

    async with translation_lock:
        now = time.monotonic()

        if now < blocked_until:
            remaining = max(1, int(blocked_until - now))
            raise HTTPException(
                status_code=429,
                detail="Translation temporarily rate limited",
                headers={"Retry-After": str(remaining)}
            )

        # Space out provider requests.
        wait_time = MIN_REQUEST_INTERVAL - (
            now - last_request_time
        )

        if wait_time > 0:
            await asyncio.sleep(wait_time)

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

            last_request_time = time.monotonic()

            logger.info(
                "MyMemory HTTP status: %s",
                response.status_code
            )

            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After")

                try:
                    cooldown = max(
                        DEFAULT_COOLDOWN,
                        int(retry_after)
                    ) if retry_after else DEFAULT_COOLDOWN
                except ValueError:
                    cooldown = DEFAULT_COOLDOWN

                blocked_until = time.monotonic() + cooldown

                logger.warning(
                    "MyMemory rate limited. Cooldown: %s seconds",
                    cooldown
                )

                raise HTTPException(
                    status_code=429,
                    detail="MyMemory rate limit reached",
                    headers={"Retry-After": str(cooldown)}
                )

            response.raise_for_status()
            data = response.json()

            provider_status = data.get("responseStatus")

            if provider_status == 429:
                blocked_until = (
                    time.monotonic() + DEFAULT_COOLDOWN
                )

                logger.warning(
                    "MyMemory returned quota/rate limit status"
                )

                raise HTTPException(
                    status_code=429,
                    detail="MyMemory rate limit reached",
                    headers={
                        "Retry-After": str(DEFAULT_COOLDOWN)
                    }
                )

            if provider_status != 200:
                logger.error(
                    "MyMemory returned status: %s",
                    provider_status
                )

                raise HTTPException(
                    status_code=502,
                    detail="Translation provider rejected request"
                )

            translated = (
                data.get("responseData", {})
                .get("translatedText")
            )

            if not translated:
                raise HTTPException(
                    status_code=502,
                    detail="Empty translation"
                )

            return {"translation": translated}

        except HTTPException:
            raise

        except httpx.HTTPStatusError as exc:
            logger.error(
                "MyMemory HTTP error: %s",
                exc.response.status_code
            )

            raise HTTPException(
                status_code=502,
                detail="Translation provider HTTP error"
            )

        except httpx.RequestError as exc:
            logger.error(
                "MyMemory connection error: %s",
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
