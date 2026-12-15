
import os
import logging
import asyncio
import time

import httpx

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, HTMLResponse
from pydantic import BaseModel, Field
import json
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

import re
import json
import html as html_lib
from html.parser import HTMLParser
from urllib.parse import urlparse
from pathlib import Path
from fastapi.responses import FileResponse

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
# TAOLENS - FREE PUBLIC TAOBAO DATA ENGINE
# ==========================================

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
CNY_TO_VND = Decimal(os.getenv("CNY_TO_VND", "3600"))

# RAM cache: survives requests within one process, but resets on Render restart.
PRODUCT_CACHE = {}
PRODUCT_CACHE_TTL = int(os.getenv("PRODUCT_CACHE_TTL", "86400"))

ALLOWED_PRODUCT_HOSTS = {
    "item.taobao.com", "detail.tmall.com", "detail.tmall.hk",
    "world.taobao.com", "www.taobao.com", "taobao.com", "www.tmall.com"
}

class ProductHTMLParser(HTMLParser):
    """Collect JSON-LD and basic OpenGraph metadata without extra dependencies."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.meta = {}
        self.jsonld = []
        self._script_type = ""
        self._script_data = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag.lower() == "meta":
            key = attrs.get("property") or attrs.get("name")
            value = attrs.get("content")
            if key and value:
                self.meta[key.lower()] = value
        elif tag.lower() == "script":
            self._script_type = attrs.get("type", "").lower()
            self._script_data = []

    def handle_data(self, data):
        if self._script_type == "application/ld+json":
            self._script_data.append(data)

    def handle_endtag(self, tag):
        if tag.lower() == "script" and self._script_type:
            raw = "".join(self._script_data).strip()
            if raw:
                try:
                    self.jsonld.append(json.loads(raw))
                except (ValueError, TypeError):
                    pass
            self._script_type = ""
            self._script_data = []


def _walk_json(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _walk_json(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_json(child)


def _first_text(*values):
    for value in values:
        if isinstance(value, str) and value.strip():
            return html_lib.unescape(value.strip())
    return None


def _extract_public_product(page_html):
    parser = ProductHTMLParser()
    parser.feed(page_html)
    candidates = [node for block in parser.jsonld for node in _walk_json(block)]
    product_nodes = [node for node in candidates
                     if str(node.get("@type", "")).lower() in ("product", "productgroup")]

    title = None
    image = None
    images = []
    price = None
    currency = "CNY"
    variants = []
    attributes = []
    shop = ""

    if product_nodes:
        node = product_nodes[0]
        title = _first_text(node.get("name"), node.get("headline"))
        raw_images = node.get("image")
        if isinstance(raw_images, str):
            images = [raw_images]
        elif isinstance(raw_images, list):
            images = [x for x in raw_images if isinstance(x, str)]
        offers = node.get("offers") or {}
        if isinstance(offers, list):
            offers = offers[0] if offers else {}
        if isinstance(offers, dict):
            price = offers.get("price") or offers.get("lowPrice")
            currency = offers.get("priceCurrency") or currency
        brand = node.get("brand")
        if isinstance(brand, dict):
            shop = _first_text(brand.get("name")) or ""
        elif isinstance(brand, str):
            shop = brand

    title = title or _first_text(
        parser.meta.get("og:title"), parser.meta.get("twitter:title"),
        parser.meta.get("title")
    )
    og_image = _first_text(parser.meta.get("og:image"), parser.meta.get("twitter:image"))
    if og_image and og_image not in images:
        images.insert(0, og_image)
    image = images[0] if images else og_image
    if price is None:
        price = parser.meta.get("product:price:amount") or parser.meta.get("og:price:amount")
    currency = (parser.meta.get("product:price:currency") or currency or "CNY").upper()

    # Do not invent SKU or attributes. Public pages may omit them entirely.
    return {
        "title": title,
        "image": image,
        "images": images,
        "price": parse_cny(price) if currency == "CNY" else None,
        "currency": currency,
        "variants": variants,
        "attributes": attributes,
        "shop": shop,
    }


async def fetch_public_taobao_product(item_id: str):
    url = f"https://item.taobao.com/item.htm?id={item_id}"
    headers = {
        "User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.7",
    }
    try:
        async with httpx.AsyncClient(timeout=25, follow_redirects=True, headers=headers) as client:
            response = await client.get(url)
    except httpx.RequestError as exc:
        logger.warning(
            "TAOBAO_DIAG request_error item_id=%s error_type=%s",
            item_id, type(exc).__name__
        )
        raise HTTPException(status_code=502, detail="Không thể truy cập trang sản phẩm Taobao công khai")

    final_url = urlparse(str(response.url))
    final_host = (final_url.hostname or "").lower()
    content_type = response.headers.get("content-type", "")
    logger.info(
        "TAOBAO_DIAG response item_id=%s status=%s final_host=%s final_path=%s content_type=%s body_bytes=%s",
        item_id, response.status_code, final_host, final_url.path[:160],
        content_type[:100], len(response.content)
    )

    if response.status_code in (401, 403, 429):
        logger.warning(
            "TAOBAO_DIAG access_limited item_id=%s status=%s",
            item_id, response.status_code
        )
        raise HTTPException(status_code=503, detail="Taobao đang giới hạn truy cập công khai. Hãy thử lại sau.")
    if not response.is_success:
        logger.error(
            "TAOBAO_DIAG http_error item_id=%s status=%s",
            item_id, response.status_code
        )
        raise HTTPException(status_code=502, detail=f"Trang Taobao trả HTTP {response.status_code}")
    if not (final_host == "taobao.com" or final_host.endswith(".taobao.com") or
            final_host == "tmall.com" or final_host.endswith(".tmall.com") or
            final_host.endswith(".tmall.hk")):
        logger.warning(
            "TAOBAO_DIAG unexpected_redirect item_id=%s final_host=%s final_path=%s",
            item_id, final_host, final_url.path[:160]
        )
        raise HTTPException(status_code=503, detail="Taobao chuyển hướng sang trang trung gian/đăng nhập; không lấy được dữ liệu công khai.")

    data = _extract_public_product(response.text)
    parser = ProductHTMLParser()
    parser.feed(response.text)
    logger.info(
        "TAOBAO_DIAG parsed item_id=%s has_og_title=%s has_og_image=%s has_twitter_title=%s has_twitter_image=%s jsonld_blocks=%s title_found=%s image_found=%s price_found=%s",
        item_id, bool(parser.meta.get("og:title")),
        bool(parser.meta.get("og:image")),
        bool(parser.meta.get("twitter:title")),
        bool(parser.meta.get("twitter:image")),
        len(parser.jsonld), bool(data["title"]), bool(data["image"]),
        data["price"] is not None
    )
    if not data["title"] or not data["image"]:
        # Log only a short, sanitized marker summary; never dump the full HTML.
        body_lower = response.text[:200000].lower()
        markers = {
            "login_marker": any(x in body_lower for x in ("login.taobao", "passport", "登录", "请登录")),
            "captcha_marker": any(x in body_lower for x in ("captcha", "验证码", "punish")),
            "product_marker": any(x in body_lower for x in ("itemprops", "sku", "detail")),
        }
        logger.warning(
            "TAOBAO_DIAG missing_public_fields item_id=%s markers=%s",
            item_id, json.dumps(markers, ensure_ascii=False)
        )
        raise HTTPException(status_code=503, detail="Trang sản phẩm không cung cấp đủ dữ liệu công khai (tên/ảnh). Taobao có thể yêu cầu đăng nhập hoặc đã thay đổi cấu trúc trang.")
    return data


@app.get("/api/product")
async def get_translated_product(item_id: str):
    if not item_id.isdigit():
        raise HTTPException(status_code=400, detail="item_id phải là mã sản phẩm dạng số")

    now = time.time()
    cached = PRODUCT_CACHE.get(item_id)
    if cached and now - cached["time"] < PRODUCT_CACHE_TTL:
        return cached["data"]

    public = await fetch_public_taobao_product(item_id)
    title = public["title"]
    base_price = public["price"]
    variants = public["variants"]
    attributes = public["attributes"]

    # Gemini is used only when there is text to translate.
    if title or variants or attributes:
        translated = await translate_product_with_gemini(title, variants, attributes)
    else:
        translated = {}

    translated_variants = {
        str(v.get("sku_id")): v.get("name_vi")
        for v in translated.get("variants", [])
    }
    translated_attributes = {
        str(a.get("attribute_id")): a for a in translated.get("attributes", [])
    }
    for variant in variants:
        variant["name_vi"] = translated_variants.get(variant["sku_id"]) or variant["original_name"]
    for attr in attributes:
        ai_attr = translated_attributes.get(attr["attribute_id"], {})
        attr["name_vi"] = ai_attr.get("name_vi") or attr["name"]
        attr["value_vi"] = ai_attr.get("value_vi") or attr["value"]

    result = {
        "success": True,
        "provider": "TaoLens Public Data",
        "item_id": item_id,
        "original_url": f"https://item.taobao.com/item.htm?id={item_id}",
        "image": public["image"],
        "images": public["images"],
        "price_verified": False,
        "currency": public["currency"],
        "exchange_rate": float(CNY_TO_VND),
        "data": {
            "ten_san_pham": translated.get("title_vi") or title,
            "ten_goc": title,
            "gia_goc_te": float(base_price) if base_price is not None else None,
            "gia_vnd": format_vnd(base_price) if public["currency"] == "CNY" else None,
            "phan_loai": variants,
            "thuoc_tinh": attributes,
            "shop": public["shop"],
        },
        "data_availability": {
            "name": True,
            "images": bool(public["images"]),
            "price": base_price is not None,
            "skus": bool(variants),
            "attributes": bool(attributes),
        },
        "notice": "Chỉ sử dụng dữ liệu truy cập công khai; giá và SKU có thể không đầy đủ.",
    }
    PRODUCT_CACHE[item_id] = {"time": now, "data": result}
    return result


from pathlib import Path
from fastapi.responses import FileResponse

@app.get("/", response_class=HTMLResponse)
async def homepage():
    return FileResponse(
        Path(__file__).parent / "templates" / "index.html",
        media_type="text/html"
    )
