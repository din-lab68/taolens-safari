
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


# ==========================================
# GEMINI AI - TAOLENS
# ==========================================

@app.get("/api/gemini-test")
async def gemini_test():
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="GEMINI_API_KEY chưa được cấu hình trên Render"
        )

    url = (
        "https://generativelanguage.googleapis.com/"
        "v1beta/models/gemini-3.5-flash-lite:generateContent"
    )

    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": (
                            "Bạn là trợ lý dịch thuật của TaoLens. "
                            "Hãy dịch câu tiếng Trung '你好，欢迎光临' "
                            "sang tiếng Việt. "
                            "Chỉ trả về câu dịch."
                        )
                    }
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 100
        }
    }

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(
                url,
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key
                },
                json=payload
            )

        if response.status_code == 429:
            raise HTTPException(
                status_code=429,
                detail="Gemini đang giới hạn lượt gọi. Kiểm tra quota."
            )

        if not response.is_success:
            logger.error(
                "Gemini HTTP %s: %s",
                response.status_code,
                response.text[:1000]
            )
            raise HTTPException(
                status_code=502,
                detail=f"Gemini API trả lỗi HTTP {response.status_code}"
            )

        data = response.json()

        candidates = data.get("candidates", [])

        if not candidates:
            raise HTTPException(
                status_code=502,
                detail="Gemini không trả về nội dung"
            )

        parts = candidates[0].get("content", {}).get("parts", [])

        translated = "".join(
            part.get("text", "")
            for part in parts
        ).strip()

        if not translated:
            raise HTTPException(
                status_code=502,
                detail="Gemini trả về nội dung rỗng"
            )

        return {
            "success": True,
            "provider": "Gemini",
            "model": "gemini-3.5-flash-lite",
            "test_translation": translated
        }

    except HTTPException:
        raise

    except httpx.RequestError as exc:
        logger.error(
            "Gemini connection error: %s",
            type(exc).__name__
        )
        raise HTTPException(
            status_code=502,
            detail="Không thể kết nối Gemini API"
        )


# ==========================================
# TAOBAO PRODUCT API - RAPIDAPI
# ==========================================

RAPIDAPI_HOST = os.getenv(
    "RAPIDAPI_HOST",
    "taobao-product-data-api.p.rapidapi.com"
)


@app.get("/api/product-test")
async def product_test(item_id: str):
    api_key = os.getenv("RAPIDAPI_KEY")

    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="RAPIDAPI_KEY chưa được cấu hình trên Render"
        )

    if not item_id.isdigit():
        raise HTTPException(
            status_code=400,
            detail="item_id phải là mã sản phẩm dạng số"
        )

    url = f"https://{RAPIDAPI_HOST}/item"

    headers = {
        "x-rapidapi-key": api_key,
        "x-rapidapi-host": RAPIDAPI_HOST
    }

    params = {
        "item_id": item_id,
        "extra": 0
    }

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.get(
                url,
                headers=headers,
                params=params
            )

        if response.status_code == 429:
            raise HTTPException(
                status_code=429,
                detail="RapidAPI đang giới hạn lượt gọi"
            )

        if response.status_code in (401, 403):
            raise HTTPException(
                status_code=response.status_code,
                detail="RapidAPI Key hoặc quyền truy cập không hợp lệ"
            )

        if not response.is_success:
            logger.error(
                "RapidAPI HTTP %s: %s",
                response.status_code,
                response.text[:1000]
            )
            raise HTTPException(
                status_code=502,
                detail=f"RapidAPI trả lỗi HTTP {response.status_code}"
            )

        try:
            product_data = response.json()
        except ValueError:
            raise HTTPException(
                status_code=502,
                detail="RapidAPI không trả về JSON hợp lệ"
            )

        return {
            "success": True,
            "provider": "RapidAPI",
            "item_id": item_id,
            "data": product_data
        }

    except HTTPException:
        raise

    except httpx.RequestError as exc:
        logger.error(
            "RapidAPI connection error: %s",
            type(exc).__name__
        )
        raise HTTPException(
            status_code=502,
            detail="Không thể kết nối RapidAPI"
        )
