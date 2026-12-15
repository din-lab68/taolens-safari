
import os
import logging
import asyncio
import time

import httpx

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
import json
from collections import OrderedDict
from copy import deepcopy
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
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

# ==========================================
# TAOLENS - TAOBAO + GEMINI PRODUCT TRANSLATOR
# ==========================================

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)

CNY_TO_VND = Decimal(
    os.getenv("CNY_TO_VND", "3600")
)


def parse_cny(value, is_fen=False):
    """Chuyển giá Taobao thành Decimal CNY."""
    if value is None or value == "":
        return None

    try:
        price = Decimal(str(value).replace(",", ""))

        if is_fen:
            price /= Decimal("100")

        return price

    except (InvalidOperation, ValueError):
        return None


def format_vnd(price):
    """Quy đổi CNY sang VND."""
    if price is None:
        return None

    return int(
        (price * CNY_TO_VND).quantize(
            Decimal("1"),
            rounding=ROUND_HALF_UP
        )
    )


async def translate_product_with_gemini(
    title,
    variants,
    attributes
):
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="Thiếu GEMINI_API_KEY"
        )

    translation_input = {
        "title": title,
        "variants": [
            {
                "sku_id": v["sku_id"],
                "original_name": v["original_name"]
            }
            for v in variants
        ],
        "attributes": [
            {
                "attribute_id": a["attribute_id"],
                "name": a["name"],
                "value": a["value"]
            }
            for a in attributes
        ]
    }

    prompt = f"""
Bạn là chuyên gia dịch thuật sản phẩm Taobao
sang tiếng Việt dành cho người mua hàng Việt Nam.

Hãy dịch dữ liệu JSON sau sang tiếng Việt tự nhiên.

QUY TẮC:
1. Giữ nguyên mã sku_id và attribute_id.
2. Không thay đổi số liệu, mã sản phẩm, tên thương hiệu.
3. Không tự thêm thông tin không có trong dữ liệu.
4. Tên phân loại phải ngắn gọn, dễ hiểu.
5. Không dịch tên thương hiệu và tên riêng nếu không cần thiết.
6. Giữ nguyên thứ tự các phân loại.
7. Chỉ trả về JSON hợp lệ.

DỮ LIỆU:
{json.dumps(translation_input, ensure_ascii=False)}

CẤU TRÚC JSON TRẢ VỀ:
{{
    "title_vi": "Tên sản phẩm tiếng Việt",
    "variants": [
        {{
            "sku_id": "Mã SKU gốc",
            "name_vi": "Tên phân loại tiếng Việt"
        }}
    ],
    "attributes": [
        {{
            "attribute_id": "ID thuộc tính",
            "name_vi": "Tên thuộc tính tiếng Việt",
            "value_vi": "Giá trị tiếng Việt"
        }}
    ]
}}
"""

    url = (
        "https://generativelanguage.googleapis.com/"
        f"v1beta/models/{GEMINI_MODEL}:generateContent"
    )

    try:
        async with httpx.AsyncClient(timeout=45) as client:
            response = await client.post(
                url,
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key
                },
                json={
                    "contents": [
                        {
                            "parts": [
                                {"text": prompt}
                            ]
                        }
                    ],
                    "generationConfig": {
                        "temperature": 0.1,
                        "responseMimeType": "application/json"
                    }
                }
            )

        if not response.is_success:
            logger.error(
                "Gemini error %s: %s",
                response.status_code,
                response.text[:1000]
            )
            raise HTTPException(
                status_code=502,
                detail="Gemini không thể dịch dữ liệu sản phẩm"
            )

        result = response.json()

        candidates = result.get("candidates", [])

        if not candidates:
            raise HTTPException(
                status_code=502,
                detail="Gemini không trả về nội dung"
            )

        parts = candidates[0].get(
            "content", {}
        ).get("parts", [])

        ai_text = "".join(
            part.get("text", "")
            for part in parts
        ).strip()

        if not ai_text:
            raise HTTPException(
                status_code=502,
                detail="Gemini trả về nội dung rỗng"
            )

        return json.loads(ai_text)

    except HTTPException:
        raise

    except json.JSONDecodeError:
        logger.exception("Gemini returned invalid JSON")
        raise HTTPException(
            status_code=502,
            detail="Gemini trả về JSON không hợp lệ"
        )

    except httpx.RequestError as exc:
        logger.error(
            "Gemini connection error: %s",
            type(exc).__name__
        )
        raise HTTPException(
            status_code=502,
            detail="Không thể kết nối Gemini"
        )



# ==========================================
# TEMPORARY IN-MEMORY PRODUCT CACHE
# ==========================================

# Cache the complete translated response so repeated visits to the same item_id
# do not call RapidAPI or Gemini again during the TTL window.
PRODUCT_CACHE_TTL_SECONDS = max(
    0, int(os.getenv("PRODUCT_CACHE_TTL_SECONDS", "21600"))  # default: 6 hours
)
PRODUCT_CACHE_MAX_ITEMS = max(
    1, int(os.getenv("PRODUCT_CACHE_MAX_ITEMS", "200"))
)
_product_cache = OrderedDict()
_product_cache_lock = asyncio.Lock()
_product_request_locks = {}


async def get_cached_product(item_id: str):
    if PRODUCT_CACHE_TTL_SECONDS <= 0:
        return None

    now = time.monotonic()
    async with _product_cache_lock:
        entry = _product_cache.get(item_id)
        if not entry:
            return None
        expires_at, payload = entry
        if now >= expires_at:
            _product_cache.pop(item_id, None)
            return None
        _product_cache.move_to_end(item_id)
        return deepcopy(payload)


async def set_cached_product(item_id: str, payload: dict):
    if PRODUCT_CACHE_TTL_SECONDS <= 0:
        return

    async with _product_cache_lock:
        _product_cache[item_id] = (
            time.monotonic() + PRODUCT_CACHE_TTL_SECONDS,
            deepcopy(payload),
        )
        _product_cache.move_to_end(item_id)

        while len(_product_cache) > PRODUCT_CACHE_MAX_ITEMS:
            _product_cache.popitem(last=False)


async def get_product_request_lock(item_id: str):
    async with _product_cache_lock:
        lock = _product_request_locks.get(item_id)
        if lock is None:
            lock = asyncio.Lock()
            _product_request_locks[item_id] = lock
        return lock


@app.get("/api/product")
async def get_translated_product(item_id: str):

    # 1. Validate product ID

    if not item_id.isdigit():
        raise HTTPException(
            status_code=400,
            detail="Mã sản phẩm không hợp lệ"
        )

    cached = await get_cached_product(item_id)
    if cached is not None:
        logger.info("Product cache hit: %s", item_id)
        return cached

    request_lock = await get_product_request_lock(item_id)
    async with request_lock:
        # Recheck after acquiring the lock to prevent duplicate calls
        # when multiple requests for the same product arrive together.
        cached = await get_cached_product(item_id)
        if cached is not None:
            logger.info("Product cache hit after waiting: %s", item_id)
            return cached

        rapid_key = os.getenv("RAPIDAPI_KEY")

        if not rapid_key:
            raise HTTPException(
                status_code=500,
                detail="Thiếu RAPIDAPI_KEY"
            )

        # 2. Fetch Taobao product

        rapid_url = f"https://{RAPIDAPI_HOST}/item"

        try:
            async with httpx.AsyncClient(timeout=40) as client:

                rapid_response = await client.get(
                    rapid_url,
                    headers={
                        "x-rapidapi-key": rapid_key,
                        "x-rapidapi-host": RAPIDAPI_HOST
                    },
                    params={
                        "item_id": item_id,
                        "extra": 0
                    }
                )

            if rapid_response.status_code == 429:
                raise HTTPException(
                    status_code=429,
                    detail="RapidAPI đã vượt giới hạn lượt gọi"
                )

            if not rapid_response.is_success:
                logger.error(
                    "RapidAPI error %s: %s",
                    rapid_response.status_code,
                    rapid_response.text[:1000]
                )
                raise HTTPException(
                    status_code=502,
                    detail="Không lấy được dữ liệu Taobao"
                )

            raw = rapid_response.json()

        except HTTPException:
            raise

        except httpx.RequestError:
            raise HTTPException(
                status_code=502,
                detail="Không thể kết nối RapidAPI"
            )

        # 3. Extract product information

        item = raw.get("item") or {}
        components = raw.get("componentsVO") or {}

        title = (
            item.get("title")
            or components.get("titleVO", {})
                .get("title", {})
                .get("title")
            or ""
        )

        if not title:
            raise HTTPException(
                status_code=502,
                detail="Không tìm thấy tên sản phẩm"
            )

        images = (
            item.get("images")
            or components.get("headImageVO", {}).get("images", [])
        )

        main_image = images[0] if images else None

        price_info = (
            components.get("priceVO", {})
            .get("price", {})
        )

        base_price = parse_cny(
            price_info.get("priceText")
        )

        if base_price is None:
            base_price = parse_cny(
                price_info.get("priceMoney"),
                is_fen=True
            )

        # 4. Extract SKU properties

        sku_base = raw.get("skuBase") or {}
        sku_core = raw.get("skuCore") or {}

        props = sku_base.get("props", [])
        sku_list = sku_base.get("skus", [])

        sku_info = sku_core.get("sku2info", {})

        value_lookup = {}

        for prop in props:
            pid = str(prop.get("pid", ""))

            for value in prop.get("values", []):
                vid = str(value.get("vid", ""))

                value_lookup[f"{pid}:{vid}"] = {
                    "property": prop.get("name", ""),
                    "value": value.get("name", ""),
                    "image": value.get("image")
                }

        variants = []

        for sku in sku_list:

            sku_id = str(sku.get("skuId", ""))
            prop_path = sku.get("propPath", "")

            names = []
            variant_image = None

            for pair in prop_path.split(";"):
                option = value_lookup.get(pair)

                if option:
                    names.append(option["value"])

                    if not variant_image:
                        variant_image = option["image"]

            original_name = " / ".join(names)

            if not original_name:
                continue

            info = sku_info.get(sku_id, {})
            sku_price_info = info.get("price", {})

            sku_price = parse_cny(
                sku_price_info.get("priceText")
            )

            if sku_price is None:
                sku_price = parse_cny(
                    sku_price_info.get("priceMoney"),
                    is_fen=True
                )

            if sku_price is None:
                sku_price = base_price

            try:
                quantity = (
                    int(info["quantity"])
                    if info.get("quantity") is not None
                    else None
                )
            except (ValueError, TypeError):
                quantity = None

            variants.append({
                "sku_id": sku_id,
                "prop_path": prop_path,
                "original_name": original_name,
                "name_vi": original_name,
                "price_cny": (
                    float(sku_price)
                    if sku_price is not None else None
                ),
                "price_vnd": format_vnd(sku_price),
                "stock": quantity,
                "stock_status": (
                    "unknown" if quantity is None
                    else "in_stock" if quantity > 0
                    else "out_of_stock"
                ),
                "image": variant_image
            })

        # 5. Extract product attributes

        basic_params = (
            raw.get("plusViewVO", {})
            .get("industryParamVO", {})
            .get("basicParamList", [])
        )

        attributes = []

        for index, attr in enumerate(basic_params):

            values = attr.get("valueName", "")

            if isinstance(values, list):
                values = "、".join(
                    str(value) for value in values
                )

            attributes.append({
                "attribute_id": str(index),
                "name": attr.get("propertyName", ""),
                "value": str(values),
                "name_vi": attr.get("propertyName", ""),
                "value_vi": str(values)
            })

        # 6. Translate using Gemini

        translated = await translate_product_with_gemini(
            title,
            variants,
            attributes
        )

        # 7. Merge translations without changing SKU or prices

        translated_variants = {
            str(v.get("sku_id")): v.get("name_vi")
            for v in translated.get("variants", [])
        }

        translated_attributes = {
            str(a.get("attribute_id")): a
            for a in translated.get("attributes", [])
        }

        for variant in variants:
            variant["name_vi"] = (
                translated_variants.get(variant["sku_id"])
                or variant["original_name"]
            )

        for attr in attributes:
            ai_attr = translated_attributes.get(
                attr["attribute_id"], {}
            )

            attr["name_vi"] = (
                ai_attr.get("name_vi") or attr["name"]
            )

            attr["value_vi"] = (
                ai_attr.get("value_vi") or attr["value"]
            )

        # 8. Return final product

        product_response = {
            "success": True,
            "provider": "TaoLens",
            "item_id": item_id,
            "original_url": (
                f"https://item.taobao.com/item.htm?id={item_id}"
            ),
            "image": main_image,
            "images": images,
            "price_verified": (
                raw.get("extraVO", {}).get("priceVerified", False)
            ),
            "currency": "CNY",
            "exchange_rate": float(CNY_TO_VND),
            "data": {
                "ten_san_pham": (
                    translated.get("title_vi") or title
                ),
                "ten_goc": title,
                "gia_goc_te": (
                    float(base_price)
                    if base_price is not None else None
                ),
                "gia_vnd": format_vnd(base_price),
                "phan_loai": variants,
                "thuoc_tinh": attributes,
                "shop": (
                    raw.get("seller", {}).get("shopName", "")
                )
            }
        }

        await set_cached_product(item_id, product_response)
        return product_response


from pathlib import Path
from fastapi.responses import FileResponse

@app.get("/", response_class=HTMLResponse)
async def homepage():
    return FileResponse(
        Path(__file__).parent / "templates" / "index.html",
        media_type="text/html"
    )
