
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
# TAOBAO PUBLIC PAGE FETCHER - NO PAID API
# ==========================================

import re
from html import unescape
from html.parser import HTMLParser


class _MetaParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.meta = {}
        self.title_parts = []
        self.in_title = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag.lower() == "meta":
            key = attrs.get("property") or attrs.get("name")
            value = attrs.get("content")
            if key and value:
                self.meta[key.lower()] = value
        elif tag.lower() == "title":
            self.in_title = True

    def handle_endtag(self, tag):
        if tag.lower() == "title":
            self.in_title = False

    def handle_data(self, data):
        if self.in_title and data.strip():
            self.title_parts.append(data.strip())


def _clean_text(value):
    if not value:
        return ""
    value = unescape(str(value))
    return re.sub(r"\s+", " ", value).strip()


def _first_json_value(patterns, html):
    for pattern in patterns:
        match = re.search(pattern, html, flags=re.I | re.S)
        if match:
            value = _clean_text(match.group(1))
            if value:
                return value
    return ""


async def fetch_public_taobao_product(item_id: str) -> dict:
    """Fetch only data exposed by a public Taobao/Tmall product page.

    No RapidAPI, credentials, CAPTCHA bypass, or private endpoints are used.
    Taobao may return a login/interstitial shell; in that case we report that
    public product data is unavailable instead of fabricating fields.
    """
    urls = [
        f"https://item.taobao.com/item.htm?id={item_id}",
        f"https://detail.tmall.com/item.htm?id={item_id}",
        f"https://m.intl.taobao.com/detail/detail.html?id={item_id}",
    ]
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) "
            "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 "
            "Mobile/15E148 Safari/604.1"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    }
    last_status = None
    last_reason = "页面 không công khai dữ liệu sản phẩm"

    async with httpx.AsyncClient(timeout=25, follow_redirects=True, headers=headers) as client:
        for url in urls:
            try:
                response = await client.get(url)
                last_status = response.status_code
                if not response.is_success:
                    last_reason = f"Taobao trả HTTP {response.status_code}"
                    continue

                html = response.text or ""
                lower = html.lower()
                if any(marker in lower for marker in ("captcha", "验证", "安全验证", "请登录")):
                    last_reason = "Taobao yêu cầu xác minh hoặc đăng nhập để xem sản phẩm"
                    continue

                parser = _MetaParser()
                try:
                    parser.feed(html)
                except Exception:
                    pass

                title = (
                    parser.meta.get("og:title")
                    or parser.meta.get("twitter:title")
                    or " ".join(parser.title_parts)
                )
                image = (
                    parser.meta.get("og:image")
                    or parser.meta.get("twitter:image")
                    or parser.meta.get("og:image:url")
                )

                # Read JSON-LD and page bootstrap JSON only when embedded in the public HTML.
                embedded_objects = []
                for match in re.finditer(
                    r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>',
                    html, flags=re.I | re.S
                ):
                    try:
                        embedded_objects.append(json.loads(unescape(match.group(1))))
                    except Exception:
                        pass

                def walk(obj):
                    if isinstance(obj, dict):
                        yield obj
                        for value in obj.values():
                            yield from walk(value)
                    elif isinstance(obj, list):
                        for value in obj:
                            yield from walk(value)

                for obj in embedded_objects:
                    for node in walk(obj):
                        if not title:
                            title = _clean_text(node.get("name") or node.get("title"))
                        if not image:
                            candidate = node.get("image")
                            if isinstance(candidate, list):
                                candidate = candidate[0] if candidate else None
                            if isinstance(candidate, dict):
                                candidate = candidate.get("url")
                            image = candidate or image

                # Public pages sometimes embed these values in serialized state.
                if not title:
                    title = _first_json_value([
                        r'"(?:title|itemTitle|raw_title)"\s*:\s*"([^"\\]*(?:\\.[^"\\]*)*)"',
                        r'<title[^>]*>(.*?)</title>'
                    ], html)
                if not image:
                    image = _first_json_value([
                        r'"(?:pic_url|picUrl|mainImage|image)"\s*:\s*"(https?:[^"\\]+)"',
                        r'"og:image"\s*:\s*"(https?:[^"\\]+)"'
                    ], html)

                # Only parse price when it appears in explicit public metadata.
                price_text = (
                    parser.meta.get("product:price:amount")
                    or parser.meta.get("og:price:amount")
                    or _first_json_value([
                        r'"(?:price|priceText|view_price)"\s*:\s*"?([0-9]+(?:\.[0-9]{1,2})?)'
                    ], html)
                )
                price = parse_cny(price_text) if price_text else None

                if title or image or price is not None:
                    return {
                        "title": _clean_text(title),
                        "images": [image] if image else [],
                        "image": image or None,
                        "base_price": price,
                        "variants": [],
                        "attributes": [],
                        "shop": "",
                        "price_verified": False,
                        "source_url": str(response.url),
                    }

                last_reason = "Taobao chỉ trả về trang khung, không có dữ liệu sản phẩm công khai"
            except httpx.RequestError as exc:
                last_reason = f"Không kết nối được Taobao ({type(exc).__name__})"

    raise HTTPException(
        status_code=503,
        detail={
            "message": last_reason,
            "hint": "Sản phẩm này hiện không cung cấp đủ dữ liệu công khai để WifeTao đọc. Không có API trả phí dự phòng.",
            "http_status": last_status,
        }
    )



# RapidAPI Taobao DataHub configuration. Keep credentials in Render environment variables.
TAOBAO_DATAHUB_HOST = os.getenv("TAOBAO_DATAHUB_HOST", "taobao-datahub.p.rapidapi.com")
TAOBAO_DATAHUB_API_KEY = os.getenv("TAOBAO_DATAHUB_API_KEY", "").strip()
# Optional opaque token supplied by DataHub for endpoints/accounts that require it.
# This token may be product-specific; do not assume one token works for every item.
TAOBAO_DATAHUB_ITEM_ID_STR = os.getenv("TAOBAO_DATAHUB_ITEM_ID_STR", "").strip()


async def fetch_datahub_product(item_id: str, item_id_str: str = "") -> dict:
    """Fetch Taobao item details from RapidAPI Taobao DataHub.

    The API key is read only from the server environment. Some DataHub
    requests may require an opaque itemIdStr token. It can be supplied per
    request or through TAOBAO_DATAHUB_ITEM_ID_STR in Render. The token may be
    product-specific; a single environment value is suitable only for testing
    the matching item unless the provider confirms it is reusable.
    """
    if not TAOBAO_DATAHUB_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="Thiếu cấu hình TAOBAO_DATAHUB_API_KEY trên Render"
        )

    url = f"https://{TAOBAO_DATAHUB_HOST}/item_detail"
    headers = {
        "x-rapidapi-key": TAOBAO_DATAHUB_API_KEY,
        "x-rapidapi-host": TAOBAO_DATAHUB_HOST,
    }

    try:
        params = {"itemId": item_id}
        token = (item_id_str or TAOBAO_DATAHUB_ITEM_ID_STR).strip()
        if token:
            params["itemIdStr"] = token

        async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
            response = await client.get(url, params=params, headers=headers)

        if response.status_code in (401, 403):
            logger.error("Taobao DataHub authentication failed: HTTP %s", response.status_code)
            raise HTTPException(status_code=502, detail="Taobao DataHub từ chối xác thực. Kiểm tra RapidAPI key và subscription.")
        if response.status_code == 429:
            raise HTTPException(status_code=429, detail="Taobao DataHub đã hết quota hoặc đang giới hạn lượt gọi.")
        if response.status_code >= 500:
            logger.error("Taobao DataHub server error: HTTP %s", response.status_code)
            raise HTTPException(status_code=502, detail="Taobao DataHub đang gặp lỗi máy chủ.")
        if not response.is_success:
            logger.error("Taobao DataHub returned HTTP %s", response.status_code)
            raise HTTPException(status_code=502, detail=f"Taobao DataHub trả HTTP {response.status_code}.")

        try:
            payload = response.json()
        except ValueError:
            raise HTTPException(status_code=502, detail="Taobao DataHub không trả về JSON hợp lệ.")

        result = payload.get("result", payload) if isinstance(payload, dict) else {}
        status = result.get("status", {}) if isinstance(result, dict) else {}
        if status and str(status.get("code")) not in ("200", "0"):
            logger.error(
                "Taobao DataHub error details: %s",
                json.dumps(status, ensure_ascii=False)
            )
            raise HTTPException(
                status_code=502,
                detail={
                    "message": "Taobao DataHub không lấy được dữ liệu sản phẩm.",
                    "provider_status": status
                }
            )
        if not isinstance(result, dict) or not isinstance(result.get("item"), dict):
            raise HTTPException(status_code=502, detail="Taobao DataHub trả dữ liệu thiếu thông tin sản phẩm.")
        return payload

    except HTTPException:
        raise
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="Taobao DataHub phản hồi quá thời gian chờ.")
    except httpx.RequestError as exc:
        logger.error("Taobao DataHub connection error: %s", type(exc).__name__)
        raise HTTPException(status_code=502, detail="Không thể kết nối Taobao DataHub.")

@app.get("/api/product-test")
async def product_test(item_id: str, item_id_str: str = ""):
    if not item_id.isdigit():
        raise HTTPException(status_code=400, detail="item_id phải là mã sản phẩm dạng số")
    raw = await fetch_datahub_product(item_id, item_id_str)
    normalized = normalize_product_payload(raw)
    return {
        "success": True,
        "provider": "Taobao DataHub",
        "item_id": item_id,
        "title": normalized["title"],
        "image": normalized["image"],
        "image_count": len(normalized["images"]),
        "variant_count": len(normalized["variants"]),
        "attribute_count": len(normalized["attributes"]),
        "price_cny": float(normalized["base_price"]) if normalized["base_price"] is not None else None,
        "shop": normalized["shop"],
    }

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
# PROVIDER-INDEPENDENT PRODUCT NORMALIZER
# ==========================================

def normalize_product_payload(raw: dict) -> dict:
    """Convert a Taobao-like provider response into TaoLens internal schema.

    This function does not make network requests and does not depend on RapidAPI.
    A future public/official provider can be mapped here without changing the UI.
    """
    if not isinstance(raw, dict):
        raise ValueError("Product payload must be a JSON object")

    # Taobao DataHub response: {result: {item, seller, status, ...}}.
    result = raw.get("result") if isinstance(raw.get("result"), dict) else raw
    datahub_item = result.get("item") if isinstance(result, dict) else None
    if isinstance(datahub_item, dict):
        sku_data = datahub_item.get("sku") or {}
        sku_default = sku_data.get("def") or {}
        sku_rows = sku_data.get("base") or []
        sku_props = sku_data.get("props") or []
        seller_data = result.get("seller") or {}

        def clean_image_url(value):
            value = str(value or "").strip()
            if value.startswith("//"):
                return "https:" + value
            if value.startswith("http://"):
                return "https://" + value[7:]
            return value

        images = [clean_image_url(url) for url in (datahub_item.get("images") or []) if url]
        if not images and datahub_item.get("image"):
            images = [clean_image_url(datahub_item.get("image"))]

        # The default promotional price may be a range such as "99-169".
        # Existing UI expects one numeric amount, so expose the lower bound as
        # the starting price; individual SKU prices are retained separately.
        def parse_price_or_range(value):
            if value is None or value == "":
                return None
            text_value = str(value).replace(",", "").strip()
            match = re.search(r"\d+(?:\.\d+)?", text_value)
            return parse_cny(match.group(0)) if match else None

        base_price = parse_price_or_range(sku_default.get("promotionPrice"))
        if base_price is None:
            base_price = parse_price_or_range(sku_default.get("price"))

        value_lookup = {}
        for prop in sku_props:
            pid = str(prop.get("pid", ""))
            for value in prop.get("values", []) or []:
                vid = str(value.get("vid", ""))
                value_lookup[f"{pid}:{vid}"] = value.get("name", "")

        variants = []
        for sku in sku_rows:
            prop_path = str(sku.get("propPath", ""))
            names = [value_lookup[pair] for pair in prop_path.split(";") if value_lookup.get(pair)]
            original_name = " / ".join(str(name) for name in names if name)
            if not original_name:
                continue
            sku_price = parse_price_or_range(sku.get("promotionPrice"))
            if sku_price is None:
                sku_price = parse_price_or_range(sku.get("price"))
            if sku_price is None:
                sku_price = base_price
            try:
                quantity = int(sku.get("quantity")) if sku.get("quantity") is not None else None
            except (ValueError, TypeError):
                quantity = None
            variants.append({
                "sku_id": str(sku.get("skuId", "")),
                "prop_path": prop_path,
                "original_name": original_name,
                "name_vi": original_name,
                "price_cny": float(sku_price) if sku_price is not None else None,
                "price_vnd": format_vnd(sku_price),
                "stock": quantity,
                "stock_status": "unknown" if quantity is None else "in_stock" if quantity > 0 else "out_of_stock",
                "image": None,
            })

        attributes = []
        for index, attr in enumerate((datahub_item.get("properties") or {}).get("list", []) or []):
            name = str(attr.get("name") or "").strip()
            value = str(attr.get("value") or "").strip()
            if name:
                attributes.append({
                    "attribute_id": str(index),
                    "name": name,
                    "value": value,
                    "name_vi": name,
                    "value_vi": value,
                })

        return {
            "title": datahub_item.get("title") or "",
            "images": images,
            "image": images[0] if images else None,
            "base_price": base_price,
            "variants": variants,
            "attributes": attributes,
            "shop": seller_data.get("storeTitle") or seller_data.get("sellerTitle") or "",
            "price_verified": base_price is not None or any(v.get("price_cny") is not None for v in variants),
        }

    # The public-page fetcher already returns this internal normalized shape.
    if "base_price" in raw and "title" in raw:
        return {
            "title": raw.get("title") or "",
            "images": raw.get("images") or [],
            "image": raw.get("image"),
            "base_price": raw.get("base_price"),
            "variants": raw.get("variants") or [],
            "attributes": raw.get("attributes") or [],
            "shop": raw.get("shop") or "",
            "price_verified": bool(raw.get("price_verified", False)),
        }

    # Some saved/provider responses wrap the actual Taobao payload in `data`.
    if isinstance(raw.get("data"), dict) and not raw.get("item") and not raw.get("componentsVO"):
        raw = raw["data"]

    item = raw.get("item") or {}
    components = raw.get("componentsVO") or {}

    title = (
        item.get("title")
        or components.get("titleVO", {}).get("title", {}).get("title")
        or ""
    )

    images = item.get("images") or components.get("headImageVO", {}).get("images", []) or []
    images = [str(url) for url in images if url]
    main_image = images[0] if images else None

    price_info = components.get("priceVO", {}).get("price", {}) or {}
    base_price = parse_cny(price_info.get("priceText"))
    if base_price is None:
        base_price = parse_cny(price_info.get("priceMoney"), is_fen=True)

    sku_base = raw.get("skuBase") or {}
    sku_core = raw.get("skuCore") or {}
    props = sku_base.get("props", []) or []
    sku_list = sku_base.get("skus", []) or []
    sku_info = sku_core.get("sku2info", {}) or {}

    value_lookup = {}
    for prop in props:
        pid = str(prop.get("pid", ""))
        for value in prop.get("values", []) or []:
            vid = str(value.get("vid", ""))
            value_lookup[f"{pid}:{vid}"] = {
                "value": value.get("name", ""),
                "image": value.get("image")
            }

    variants = []
    for sku in sku_list:
        sku_id = str(sku.get("skuId", ""))
        prop_path = str(sku.get("propPath", ""))
        names = []
        variant_image = None
        for pair in prop_path.split(";"):
            option = value_lookup.get(pair)
            if option:
                if option.get("value"):
                    names.append(str(option["value"]))
                if not variant_image:
                    variant_image = option.get("image")

        original_name = " / ".join(names)
        if not original_name:
            continue

        info = sku_info.get(sku_id, {}) or {}
        sku_price_info = info.get("price", {}) or {}
        sku_price = parse_cny(sku_price_info.get("priceText"))
        if sku_price is None:
            sku_price = parse_cny(sku_price_info.get("priceMoney"), is_fen=True)
        if sku_price is None:
            sku_price = base_price

        try:
            quantity = int(info["quantity"]) if info.get("quantity") is not None else None
        except (ValueError, TypeError):
            quantity = None

        variants.append({
            "sku_id": sku_id,
            "prop_path": prop_path,
            "original_name": original_name,
            "name_vi": original_name,
            "price_cny": float(sku_price) if sku_price is not None else None,
            "price_vnd": format_vnd(sku_price),
            "stock": quantity,
            "stock_status": "unknown" if quantity is None else "in_stock" if quantity > 0 else "out_of_stock",
            "image": variant_image
        })

    basic_params = (
        raw.get("plusViewVO", {}).get("industryParamVO", {}).get("basicParamList", [])
        or components.get("extensionInfoVO", {}).get("infos", [])
    )
    attributes = []
    for index, attr in enumerate(basic_params):
        # Support both the RapidAPI normalized shape and Taobao's extensionInfoVO shape.
        name = attr.get("propertyName") or attr.get("title") or ""
        value = attr.get("valueName")
        if value is None:
            texts = attr.get("text", [])
            value = "、".join(str(x) for x in texts) if isinstance(texts, list) else texts
        elif isinstance(value, list):
            value = "、".join(str(x) for x in value)
        if name:
            attributes.append({
                "attribute_id": str(index),
                "name": str(name),
                "value": str(value or ""),
                "name_vi": str(name),
                "value_vi": str(value or "")
            })

    seller = raw.get("seller") or {}
    if not seller:
        seller = components.get("storeCardVO") or {}

    return {
        "title": title,
        "images": images,
        "image": main_image,
        "base_price": base_price,
        "variants": variants,
        "attributes": attributes,
        "shop": seller.get("shopName", "")
    }


class NormalizeTestRequest(BaseModel):
    payload: dict


@app.post("/api/normalize-test")
async def normalize_test(request: NormalizeTestRequest):
    """Test normalization with a saved provider JSON; no external API calls."""
    try:
        normalized = normalize_product_payload(request.payload)
    except (ValueError, TypeError, AttributeError) as exc:
        raise HTTPException(status_code=400, detail=f"JSON không đúng cấu trúc: {type(exc).__name__}")

    return {
        "success": True,
        "provider": "Normalizer Test",
        "title": normalized["title"],
        "image": normalized["image"],
        "images": normalized["images"],
        "price_cny": float(normalized["base_price"]) if normalized["base_price"] is not None else None,
        "price_vnd": format_vnd(normalized["base_price"]),
        "variant_count": len(normalized["variants"]),
        "attribute_count": len(normalized["attributes"]),
        "shop": normalized["shop"],
        "variants": normalized["variants"],
        "attributes": normalized["attributes"]
    }


@app.get("/api/product")
async def get_translated_product(item_id: str, item_id_str: str = ""):

    # 1. Validate product ID

    if not item_id.isdigit():
        raise HTTPException(
            status_code=400,
            detail="Mã sản phẩm không hợp lệ"
        )

    # 2. Fetch product details from subscribed Taobao DataHub provider.
    raw = await fetch_datahub_product(item_id, item_id_str)

    # 3. Normalize provider payload into TaoLens internal schema

    normalized = normalize_product_payload(raw)
    title = normalized["title"]
    images = normalized["images"]
    main_image = normalized["image"]
    base_price = normalized["base_price"]
    variants = normalized["variants"]
    attributes = normalized["attributes"]

    if not title:
        raise HTTPException(
            status_code=502,
            detail="Nguồn dữ liệu không trả về tên sản phẩm"
        )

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

    return {
        "success": True,
        "provider": "Taobao DataHub + TaoLens",
        "item_id": item_id,
        "original_url": (
            f"https://item.taobao.com/item.htm?id={item_id}"
        ),
        "image": main_image,
        "images": images,
        "price_verified": (
            normalized.get("price_verified", False)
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
                normalized.get("shop", "")
            )
        }
    }
from pathlib import Path
from fastapi.responses import FileResponse

@app.get("/", response_class=HTMLResponse)
async def homepage():
    return FileResponse(
        Path(__file__).parent / "templates" / "index.html",
        media_type="text/html"
    )