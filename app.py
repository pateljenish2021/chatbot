import json
import os
import re
import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field


load_dotenv()

PRODUCT_API_URL = os.getenv(
    "PRODUCT_API_URL",
    "https://us-central1-rfid-stock-pro.cloudfunctions.net/cloudFunctionsApi/api/products/Doris_Infotech",
)
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
CATALOG_CACHE_TTL_SECONDS = int(os.getenv("CATALOG_CACHE_TTL_SECONDS", "300"))
MAX_CONTEXT_PRODUCTS = int(os.getenv("MAX_CONTEXT_PRODUCTS", "1000"))
HARD_MAX_CONTEXT_PRODUCTS = 20

SYSTEM_PROMPT = """
You are a product assistant for a jewelry catalog.
Answer only from the supplied catalog context.
If the answer is not present in the catalog, say that the catalog does not contain that detail.
Prefer exact fields like productName, productCategory, sku, styleNo, stockStatus, location, and price.
When comparing products, mention concrete identifiers so the user can find them again.
Keep answers concise and useful.
""".strip()

BASE_DIR = Path(__file__).resolve().parent
TEMPLATE_PATH = BASE_DIR / "templates" / "index.html"


def _tokenize(text: str) -> set[str]:
    raw_tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return {
        token
        for token in raw_tokens
        if len(token) >= 3 or any(character.isdigit() for character in token)
    }


def _normalize(text: str) -> str:
    return "".join(character for character in text.lower() if character.isalnum())


def _parse_price(value: Any) -> Decimal | None:
    if value in (None, ""):
        return None
    normalized = str(value).replace(",", "").strip()
    if not normalized:
        return None
    try:
        return Decimal(normalized)
    except (InvalidOperation, ValueError):
        return None


def _effective_context_limit() -> int:
    return max(1, min(MAX_CONTEXT_PRODUCTS, HARD_MAX_CONTEXT_PRODUCTS))


def _is_price_only_question(question: str) -> bool:
    lower_question = question.lower()
    price_terms = ("price", "cost", "rate", "mrp")
    other_detail_terms = (
        "location",
        "where",
        "stock",
        "status",
        "category",
        "compare",
        "difference",
        "description",
        "details",
        "name",
    )
    return any(term in lower_question for term in price_terms) and not any(
        term in lower_question for term in other_detail_terms
    )


def _is_in_stock_list_question(question: str) -> bool:
    lower_question = question.lower()
    has_in_stock = any(term in lower_question for term in ("in stock", "in_stock", "instock"))
    has_list_intent = any(
        term in lower_question
        for term in ("list", "show", "which", "what", "all", "products", "items")
    )
    return has_in_stock and has_list_intent


def _format_in_stock_response(in_stock_products: list["Product"]) -> str:
    if not in_stock_products:
        return "No in-stock products found."

    lines = [
        f"{index}. {product.product_name} (SKU: {product.sku}, Category: {product.product_category}, Price: {product.price_display})"
        for index, product in enumerate(in_stock_products, start=1)
    ]
    header = "Here are the in-stock products:" if len(in_stock_products) > 1 else "Here is the in-stock product:"
    return f"{header}\n" + "\n".join(lines)


def _extract_category_budget_query(question: str) -> tuple[str, Decimal] | None:
    lower_question = question.lower()
    category_aliases = {
        "ring": "ring",
        "rings": "ring",
        "bracelet": "bracelet",
        "bracelets": "bracelet",
        "earring": "earring",
        "earrings": "earring",
        "necklace": "necklace",
        "necklaces": "necklace",
        "pendant": "pendant",
        "pendants": "pendant",
    }

    chosen_category = ""
    for alias, normalized_category in category_aliases.items():
        if re.search(rf"\b{re.escape(alias)}\b", lower_question):
            chosen_category = normalized_category
            break
    if not chosen_category:
        return None

    budget_match = re.search(r"\b(?:under|below|less\s+than|upto|up\s*to)\s*(\d[\d,]*(?:\.\d+)?)", lower_question)
    if not budget_match:
        return None

    budget = _parse_price(budget_match.group(1))
    if budget is None:
        return None
    return chosen_category, budget


def _format_category_budget_response(category: str, budget: Decimal, matches: list["Product"]) -> str:
    budget_text = f"{budget:,.2f}"
    category_title = f"{category.capitalize()}s"
    if not matches:
        return f"No {category_title.lower()} found under {budget_text}."

    lines = [
        f"{index}. {product.product_name} (SKU: {product.sku}, Price: {product.price_display})"
        for index, product in enumerate(matches, start=1)
    ]
    return f"Here are the {category_title.lower()} under {budget_text}:\n" + "\n".join(lines)


def _matches_category_filter(product: "Product", target_category: str) -> bool:
    normalized_category = _normalize(product.product_category)
    normalized_name = _normalize(product.product_name)

    if target_category == "ring":
        if "earring" in normalized_name:
            return False
        return normalized_category.startswith("ring") or "ring" in normalized_name

    return normalized_category.startswith(target_category)


@dataclass(slots=True)
class Product:
    id: str
    product_name: str
    product_category: str
    sku: str
    style_no: str
    stock_status: str
    status: str
    location: str
    price: str
    description: str

    @classmethod
    def from_api(cls, item: dict[str, Any]) -> "Product":
        return cls(
            id=str(item.get("id", "")),
            product_name=str(item.get("productName", "")).strip(),
            product_category=str(item.get("productCategory", "")).strip(),
            sku=str(item.get("sku", "")).strip(),
            style_no=str(item.get("styleNo", "")).strip(),
            stock_status=str(item.get("stockStatus", "")).strip(),
            status=str(item.get("status", "")).strip(),
            location=str(item.get("location", "")).strip(),
            price=str(item.get("price", "")).strip(),
            description=str(item.get("description", "")).strip(),
        )

    @property
    def price_decimal(self) -> Decimal | None:
        return _parse_price(self.price)

    @property
    def price_display(self) -> str:
        price = self.price_decimal
        if price is None:
            return "Not available"
        return f"{price:,.2f}"

    @property
    def search_blob(self) -> str:
        return " ".join(
            value.lower()
            for value in [
                self.product_name,
                self.product_category,
                self.sku,
                self.style_no,
                self.stock_status,
                self.status,
                self.location,
                self.description,
            ]
            if value
        )

    def context(self) -> dict[str, str]:
        return {
            "productName": self.product_name or "Unknown",
            "productCategory": self.product_category or "Unknown",
            "sku": self.sku or "Unknown",
            "styleNo": self.style_no or "Unknown",
            "stockStatus": self.stock_status or "Unknown",
            "status": self.status or "Unknown",
            "location": self.location or "Not specified",
            "price": self.price_display,
            "description": self.description or "No description",
        }


class ProductCatalog:
    def __init__(self, api_url: str, ttl_seconds: int) -> None:
        self.api_url = api_url
        self.ttl_seconds = ttl_seconds
        self._products: list[Product] = []
        self._loaded_at = 0.0

    async def get_products(self, force_refresh: bool = False) -> list[Product]:
        needs_refresh = force_refresh or not self._products or (time.time() - self._loaded_at) > self.ttl_seconds
        if needs_refresh:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.get(self.api_url)
                response.raise_for_status()
            payload = response.json()
            data = payload.get("data") if isinstance(payload, dict) else payload
            if not isinstance(data, list):
                raise HTTPException(status_code=502, detail="Product API returned an unexpected payload.")
            self._products = [Product.from_api(item) for item in data if isinstance(item, dict)]
            self._loaded_at = time.time()
        return self._products

    def summarize(self, products: list[Product]) -> dict[str, Any]:
        categories = sorted({product.product_category for product in products if product.product_category})
        locations = sorted({product.location for product in products if product.location})
        prices = [product.price_decimal for product in products if product.price_decimal is not None]
        summary: dict[str, Any] = {
            "productCount": len(products),
            "categories": categories,
            "locations": locations,
        }
        if prices:
            summary["priceRange"] = {
                "min": f"{min(prices):,.2f}",
                "max": f"{max(prices):,.2f}",
            }
        return summary

    def find_relevant(self, products: list[Product], question: str, limit: int) -> list[Product]:
        query = question.strip().lower()
        tokens = _tokenize(query)
        scored: list[tuple[int, Product]] = []
        for product in products:
            score = 0
            blob = product.search_blob
            normalized_fields = {
                _normalize(product.sku),
                _normalize(product.style_no),
                _normalize(product.product_name),
                _normalize(product.product_category),
                _normalize(product.location),
            }
            if query and query in blob:
                score += 10
            for token in tokens:
                normalized_token = _normalize(token)
                if normalized_token and normalized_token in normalized_fields:
                    score += 20
                if token in blob:
                    score += 2
            if score > 0:
                scored.append((score, product))

        if scored:
            scored.sort(
                key=lambda pair: (
                    -pair[0],
                    pair[1].product_name.lower(),
                    pair[1].sku.lower(),
                )
            )
            return [product for _, product in scored[:limit]]

        return products[:limit]


class GroqChatClient:
    def __init__(self, api_key: str, model: str) -> None:
        self.api_key = api_key
        self.model = model

    async def answer(self, question: str, history: list[dict[str, str]], context: dict[str, Any]) -> str:
        if not self.api_key:
            raise HTTPException(status_code=500, detail="GROQ_API_KEY is not set.")

        messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        for item in history[-6:]:
            role = item.get("role", "")
            content = item.get("content", "")
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})

        messages.append(
            {
                "role": "user",
                "content": (
                    "Catalog context:\n"
                    f"{json.dumps(context, indent=2)}\n\n"
                    f"User question: {question}"
                ),
            }
        )

        payload = {
            "model": self.model,
            "temperature": 0.2,
            "messages": messages,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers=headers,
                json=payload,
            )

        if response.status_code >= 400:
            detail = response.text
            raise HTTPException(status_code=502, detail=f"Groq API error: {detail}")

        body = response.json()
        choices = body.get("choices", [])
        if not choices:
            raise HTTPException(status_code=502, detail="Groq API returned no choices.")

        content = choices[0].get("message", {}).get("content", "").strip()
        if not content:
            raise HTTPException(status_code=502, detail="Groq API returned an empty message.")
        return content


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    history: list[Message] = Field(default_factory=list)
    refresh_catalog: bool = False


class ChatResponse(BaseModel):
    answer: str
    matched_products: list[dict[str, str]]
    catalog_summary: dict[str, Any]


app = FastAPI(title="Product Chatbot", version="1.0.0")
catalog = ProductCatalog(PRODUCT_API_URL, CATALOG_CACHE_TTL_SECONDS)
groq = GroqChatClient(GROQ_API_KEY, GROQ_MODEL)


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    with TEMPLATE_PATH.open("r", encoding="utf-8") as file_handle:
        return file_handle.read()


@app.get("/api/products")
async def get_products(refresh: bool = False) -> dict[str, Any]:
    products = await catalog.get_products(force_refresh=refresh)
    return {
        "count": len(products),
        "products": [product.context() for product in products],
        "summary": catalog.summarize(products),
    }


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    products = await catalog.get_products(force_refresh=request.refresh_catalog)

    is_in_stock_list = _is_in_stock_list_question(request.message)
    if is_in_stock_list:
        in_stock_products = [product for product in products if _normalize(product.stock_status) == "instock"]
        return ChatResponse(
            answer=_format_in_stock_response(in_stock_products),
            matched_products=[],
            catalog_summary=catalog.summarize(products),
        )

    category_budget_query = _extract_category_budget_query(request.message)
    if category_budget_query is not None:
        target_category, budget = category_budget_query
        matches = [
            product
            for product in products
            if _matches_category_filter(product, target_category)
            and product.price_decimal is not None
            and product.price_decimal <= budget
        ]
        matches.sort(key=lambda product: (product.price_decimal or Decimal("0"), product.product_name.lower()))
        return ChatResponse(
            answer=_format_category_budget_response(target_category, budget, matches),
            matched_products=[],
            catalog_summary=catalog.summarize(products),
        )

    matched_products = catalog.find_relevant(products, request.message, _effective_context_limit())
    is_price_only = _is_price_only_question(request.message)

    if is_price_only and len(matched_products) == 1:
        return ChatResponse(
            answer=matched_products[0].price_display,
            matched_products=[],
            catalog_summary=catalog.summarize(products),
        )

    context = {
        "catalogSummary": catalog.summarize(products),
        "matchedProducts": [product.context() for product in matched_products],
    }
    answer = await groq.answer(
        question=request.message,
        history=[item.model_dump() for item in request.history],
        context=context,
    )
    return ChatResponse(
        answer=answer,
        matched_products=[] if is_price_only else [product.context() for product in matched_products],
        catalog_summary=context["catalogSummary"],
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)