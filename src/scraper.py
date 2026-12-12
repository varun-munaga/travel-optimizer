"""Price scraper module for live web scraping, Wikivoyage extraction, and SQLite TTL cache.

Provides:
- ScraperCache: SQLite-backed cache with 24-hour TTL timestamp.
- PriceScraper: Handles HTML extraction, currency parsing, Wikivoyage scraping,
  deduplication, and live fetch with SQLite caching and fallback to data/fallback_listings.json.
- scrape_html_listings: Standalone function for parsing structured HTML.
- scrape_wikivoyage: Standalone helper for scraping Wikivoyage travel pages.
- fetch_live_or_cached: Standalone helper for live or cached city listings.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from bs4 import BeautifulSoup, Tag

logger = logging.getLogger(__name__)

DEFAULT_FALLBACK_PATH = Path(__file__).resolve().parent.parent / "data" / "fallback_listings.json"
DEFAULT_CACHE_PATH = Path(__file__).resolve().parent.parent / "data" / "scraper_cache.sqlite"
DEFAULT_TTL_SECONDS = 86400.0  # 24 hours


class ScraperCache:
    """SQLite-backed TTL cache for scraped travel listings."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        ttl_seconds: float = DEFAULT_TTL_SECONDS,
    ) -> None:
        """Initialize SQLite cache."""
        self.db_path = Path(db_path) if db_path else DEFAULT_CACHE_PATH
        self.ttl_seconds = float(ttl_seconds)
        self._init_db()

    def _init_db(self) -> None:
        """Ensure cache table exists."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scrape_cache (
                    city TEXT PRIMARY KEY,
                    data_json TEXT NOT NULL,
                    source_url TEXT,
                    fetched_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    def get(self, city: str) -> tuple[pd.DataFrame, str | None] | None:
        """Retrieve cached DataFrame if present and within TTL."""
        key = city.strip().lower()
        now = time.time()
        try:
            with sqlite3.connect(str(self.db_path)) as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT data_json, source_url, fetched_at FROM scrape_cache WHERE lower(city) = ?",
                    (key,),
                )
                row = cursor.fetchone()
                if row:
                    data_json, source_url, fetched_at = row
                    if (now - fetched_at) <= self.ttl_seconds:
                        records = json.loads(data_json)
                        df = pd.DataFrame(records)
                        return df, source_url
        except Exception as exc:
            logger.warning(f"Error reading SQLite cache for '{city}': {exc}")
        return None

    def get_stale(self, city: str) -> tuple[pd.DataFrame, str | None] | None:
        """Retrieve cached DataFrame even if TTL has expired (for offline fallback)."""
        key = city.strip().lower()
        try:
            with sqlite3.connect(str(self.db_path)) as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT data_json, source_url FROM scrape_cache WHERE lower(city) = ?",
                    (key,),
                )
                row = cursor.fetchone()
                if row:
                    data_json, source_url = row
                    records = json.loads(data_json)
                    df = pd.DataFrame(records)
                    return df, source_url
        except Exception as exc:
            logger.warning(f"Error reading stale SQLite cache for '{city}': {exc}")
        return None

    def put(self, city: str, df: pd.DataFrame, source_url: str | None = None) -> None:
        """Store DataFrame in SQLite cache with current timestamp."""
        key = city.strip()
        data_json = df.to_json(orient="records")
        now = time.time()
        try:
            with sqlite3.connect(str(self.db_path)) as conn:
                conn.execute(
                    """
                    INSERT INTO scrape_cache (city, data_json, source_url, fetched_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(city) DO UPDATE SET
                        data_json = excluded.data_json,
                        source_url = excluded.source_url,
                        fetched_at = excluded.fetched_at
                    """,
                    (key, data_json, source_url, now),
                )
                conn.commit()
        except Exception as exc:
            logger.warning(f"Error writing to SQLite cache for '{city}': {exc}")

    def clear(self) -> None:
        """Clear all entries in cache."""
        try:
            with sqlite3.connect(str(self.db_path)) as conn:
                conn.execute("DELETE FROM scrape_cache")
                conn.commit()
        except Exception as exc:
            logger.warning(f"Error clearing SQLite cache: {exc}")


class PriceScraper:
    """Scrapes and cleans travel listing prices from HTML, Wikivoyage, and live sources."""

    def __init__(
        self,
        fallback_path: str | Path | None = None,
        cache_path: str | Path | None = None,
        ttl_seconds: float = DEFAULT_TTL_SECONDS,
        timeout: float = 6.0,
        headers: dict[str, str] | None = None,
    ) -> None:
        """Initialize PriceScraper with cache and fallback paths."""
        self.fallback_path = Path(fallback_path) if fallback_path else DEFAULT_FALLBACK_PATH
        self.cache = ScraperCache(db_path=cache_path, ttl_seconds=ttl_seconds)
        self.timeout = timeout
        self.headers = headers or {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) TravelOptimizer/2.0",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        }

    @staticmethod
    def clean_currency_string(val: Any) -> int:
        """Parse currency strings like 'INR 2,500', '₹ 1,200', 'Rs. 150', '1500 / night' into integers."""
        if val is None or pd.isna(val):
            return 0
        if isinstance(val, (int, float)):
            return int(round(val))
        val_str = str(val).strip()
        match = re.search(r"(\d[\d,]*(?:\.\d+)?)", val_str)
        if match:
            clean_num = match.group(1).replace(",", "")
            try:
                return int(round(float(clean_num)))
            except ValueError:
                return 0
        return 0

    @staticmethod
    def _extract_rating(val: Any) -> float:
        """Parse rating strings like '4.5 / 5', '4.2 stars', or numbers into float."""
        if val is None or pd.isna(val):
            return 4.0
        if isinstance(val, (int, float)):
            return float(val)
        val_str = str(val).strip()
        match = re.search(r"(\d+(\.\d+)?)", val_str)
        if match:
            try:
                score = float(match.group(1))
                return min(score, 5.0) if score <= 10.0 else round(score / 2.0, 1)
            except ValueError:
                return 4.0
        return 4.0

    @staticmethod
    def _infer_category(val: str) -> str:
        """Normalize category strings into transport, accommodation, or activities."""
        low = val.strip().lower()
        if any(w in low for w in ("accommodat", "hotel", "hostel", "stay", "resort", "lodge", "room", "sleep", "inn", "bnb")):
            return "accommodation"
        if any(w in low for w in ("transport", "train", "bus", "flight", "cab", "metro", "transit", "taxi", "ride")):
            return "transport"
        return "activities"

    @staticmethod
    def _infer_tier(val: str, price: int) -> str:
        """Determine tier based on explicit tag or price heuristics."""
        low = val.strip().lower()
        if "budget" in low or "economy" in low or "dorm" in low:
            return "budget"
        if "luxury" in low or "premium" in low or "deluxe" in low or "first" in low:
            return "premium"
        if price > 0:
            if price <= 1500:
                return "budget"
            elif price <= 4000:
                return "standard"
            else:
                return "premium"
        return "standard"

    def scrape_html_listings(self, html_content: str) -> pd.DataFrame:
        """Parse structured HTML cards or tables containing travel options."""
        soup = BeautifulSoup(html_content, "html.parser")
        rows: list[dict[str, Any]] = []

        # 1. Look for card structures
        cards = soup.find_all(
            ["div", "article", "section"],
            class_=re.compile(r"(card|listing|item|option|package|deal)", re.I),
        )

        for card in cards:
            name_el = card.find(
                ["h2", "h3", "h4", "span", "div"],
                class_=re.compile(r"(name|title|heading|provider|hotel|tour)", re.I),
            )
            name = name_el.get_text(strip=True) if name_el else ""

            price_el = card.find(
                ["span", "div", "p"],
                class_=re.compile(r"(price|cost|fare|rate|amount)", re.I),
            )
            price_raw = price_el.get_text(strip=True) if price_el else ""

            rating_el = card.find(
                ["span", "div", "p"],
                class_=re.compile(r"(rating|score|stars|review)", re.I),
            )
            rating_raw = rating_el.get_text(strip=True) if rating_el else ""

            cat_el = card.find(
                ["span", "div", "p"],
                class_=re.compile(r"(category|type|tag|badge)", re.I),
            )
            cat_raw = cat_el.get_text(strip=True) if cat_el else ""

            tier_el = card.find(
                ["span", "div", "p"],
                class_=re.compile(r"(tier|class|level)", re.I),
            )
            tier_raw = tier_el.get_text(strip=True) if tier_el else ""

            if not name and not price_raw:
                continue

            cost = self.clean_currency_string(price_raw)
            cat = self._infer_category(cat_raw or name)
            tier = self._infer_tier(tier_raw, cost)
            rating = self._extract_rating(rating_raw)

            rows.append({
                "name": name or f"Option {len(rows) + 1}",
                "category": cat,
                "price": cost,
                "cost": cost,
                "rating": rating,
                "tier": tier,
            })

        # 2. Look for table rows if cards yielded nothing or in addition
        if not rows:
            for table in soup.find_all("table"):
                headers = [th.get_text(strip=True).lower() for th in table.find_all("th")]
                for tr in table.find_all("tr"):
                    tds = tr.find_all("td")
                    if not tds or len(tds) < 2:
                        continue
                    row_dict: dict[str, Any] = {}
                    if headers and len(headers) == len(tds):
                        for h, td in zip(headers, tds):
                            row_dict[h] = td.get_text(strip=True)
                    else:
                        row_dict["name"] = tds[0].get_text(strip=True)
                        if len(tds) > 1:
                            row_dict["category"] = tds[1].get_text(strip=True)
                        if len(tds) > 2:
                            row_dict["price"] = tds[2].get_text(strip=True)
                        if len(tds) > 3:
                            row_dict["rating"] = tds[3].get_text(strip=True)
                        if len(tds) > 4:
                            row_dict["tier"] = tds[4].get_text(strip=True)

                    name = row_dict.get("name") or row_dict.get("title") or row_dict.get("provider", "")
                    price_raw = row_dict.get("price") or row_dict.get("cost") or row_dict.get("fare", 0)
                    cat_raw = row_dict.get("category") or row_dict.get("type", "")
                    rating_raw = row_dict.get("rating") or row_dict.get("score", 4.0)
                    tier_raw = row_dict.get("tier") or row_dict.get("class", "")

                    cost = self.clean_currency_string(price_raw)
                    if not name and cost == 0:
                        continue

                    rows.append({
                        "name": str(name) or f"Option {len(rows) + 1}",
                        "category": self._infer_category(str(cat_raw) or str(name)),
                        "price": cost,
                        "cost": cost,
                        "rating": self._extract_rating(rating_raw),
                        "tier": self._infer_tier(str(tier_raw), cost),
                    })

        if not rows:
            return pd.DataFrame(columns=["name", "category", "price", "cost", "rating", "tier"])

        df = pd.DataFrame(rows)
        # Deduplicate records by (name, category)
        df = df.drop_duplicates(subset=["name", "category"], keep="first").reset_index(drop=True)
        return df

    def scrape_wikivoyage(self, city: str) -> pd.DataFrame:
        """Extract travel notes, attractions, and benchmark prices from Wikivoyage.

        Targets public Wikivoyage city travel page:
        https://en.wikivoyage.org/wiki/<City>
        """
        city_slug = city.strip().replace(" ", "_").capitalize()
        url = f"https://en.wikivoyage.org/wiki/{city_slug}"

        try:
            resp = requests.get(url, timeout=self.timeout, headers=self.headers)
            if resp.status_code != 200:
                logger.warning(f"Wikivoyage fetch for '{city}' returned HTTP {resp.status_code}")
                return pd.DataFrame(columns=["city", "category", "name", "price", "cost", "rating", "tier"])
        except Exception as exc:
            logger.warning(f"Wikivoyage request failed for '{city}': {exc}")
            return pd.DataFrame(columns=["city", "category", "name", "price", "cost", "rating", "tier"])

        soup = BeautifulSoup(resp.text, "html.parser")
        rows: list[dict[str, Any]] = []

        # Find structured Wikivoyage listing spans/divs: .vcard, .listing-item, li
        # Extract sections: "Get around"/"Get in" -> transport; "See"/"Do" -> activities; "Sleep" -> accommodation
        section_map = {
            "transport": ["get in", "get around", "by bus", "by train", "by taxi", "by metro"],
            "accommodation": ["sleep", "where to stay", "hotels", "budget", "mid-range", "splurge"],
            "activities": ["see", "do", "attractions", "activities", "buy"],
        }

        # Parse listings tagged with microformats (.vcard / listing elements)
        vcards = soup.find_all(class_=re.compile(r"vcard|listing-item|mw-parser-output > ul > li"))
        for item in vcards:
            name_tag = item.find(class_=re.compile(r"listing-name|fn|name")) or item.find(["b", "strong"])
            name = name_tag.get_text(strip=True) if name_tag else ""
            if not name or len(name) < 3 or len(name) > 60:
                continue

            price_tag = item.find(class_=re.compile(r"listing-price|price"))
            price_text = price_tag.get_text(strip=True) if price_tag else item.get_text()
            price_match = re.search(r"(?:₹|INR|Rs\.?)\s*([\d,]+)", price_text, re.I)
            price = int(re.sub(r"[^\d]", "", price_match.group(1))) if price_match else 0

            # Determine category from context/parent headings
            parent_text = ""
            parent_header = item.find_previous(["h2", "h3", "h4"])
            if parent_header:
                parent_text = parent_header.get_text(strip=True).lower()

            category = "activities"
            for cat, keywords in section_map.items():
                if any(kw in parent_text for kw in keywords):
                    category = cat
                    break

            if price == 0:
                # Heuristic benchmark pricing if price not directly embedded
                if category == "transport":
                    price = 450
                elif category == "accommodation":
                    price = 2800
                else:
                    price = 850

            tier = self._infer_tier(parent_text, price)
            rows.append({
                "city": city,
                "category": category,
                "name": name,
                "price": price,
                "cost": price,
                "rating": 4.3,
                "tier": tier,
            })

        if not rows:
            return pd.DataFrame(columns=["city", "category", "name", "price", "cost", "rating", "tier"])

        df = pd.DataFrame(rows)
        df = df.drop_duplicates(subset=["name", "category"], keep="first").reset_index(drop=True)
        return df

    def fetch_live_or_cached(
        self,
        city: str,
        url: str | None = None,
        live: bool = False,
    ) -> pd.DataFrame:
        """Fetch listings via SQLite cache, live web fetch, or fallback JSON.

        Resolution Chain:
        1. If url is None and not live: Check SQLite cache. If valid TTL, return with cache_status='hit'.
           If miss, load fallback JSON with cache_status='fallback'.
        2. If url is specified or live=True: Check SQLite cache first.
           If expired or not in cache: attempt live HTTP fetch (Wikivoyage or custom URL).
           If live fetch succeeds: store in SQLite cache, return with cache_status='miss_live'.
        3. If live fetch fails/times out: check stale SQLite cache (return with cache_status='stale_hit').
        4. If empty cache: fall back to data/fallback_listings.json with cache_status='fallback'.
        """
        city_clean = city.strip()

        # Case 1: url is None and not live -> offline/cached mode
        if not url and not live:
            cached = self.cache.get(city_clean)
            if cached is not None:
                df, src_url = cached
                df.attrs["cache_status"] = "hit"
                df.attrs["source_url"] = src_url
                return df

            # Fall back to fallback JSON
            df_fallback = self._load_fallback_city_dataframe(city_clean)
            df_fallback.attrs["cache_status"] = "fallback"
            df_fallback.attrs["source_url"] = None
            return df_fallback

        # Case 2: url is provided or live=True -> attempt live retrieval with cache
        cached = self.cache.get(city_clean)
        if cached is not None and not live and not url:
            df, src_url = cached
            df.attrs["cache_status"] = "hit"
            df.attrs["source_url"] = src_url
            return df

        target_url = url or f"https://en.wikivoyage.org/wiki/{city_clean.replace(' ', '_').capitalize()}"
        try:
            if url:
                resp = requests.get(url, timeout=self.timeout, headers=self.headers)
                if resp.status_code == 200:
                    df_live = self.scrape_html_listings(resp.text)
                    if not df_live.empty:
                        if "city" not in df_live.columns:
                            df_live["city"] = city_clean
                        self.cache.put(city_clean, df_live, source_url=target_url)
                        df_live.attrs["cache_status"] = "miss_live"
                        df_live.attrs["source_url"] = target_url
                        return df_live
            else:
                df_wiki = self.scrape_wikivoyage(city_clean)
                if not df_wiki.empty:
                    self.cache.put(city_clean, df_wiki, source_url=target_url)
                    df_wiki.attrs["cache_status"] = "miss_live"
                    df_wiki.attrs["source_url"] = target_url
                    return df_wiki
        except Exception as exc:
            logger.warning(f"Live fetch for '{city_clean}' from '{target_url}' failed: {exc}")

        # Fallback chain: check stale SQLite cache first
        stale = self.cache.get_stale(city_clean)
        if stale is not None:
            df_stale, stale_url = stale
            df_stale.attrs["cache_status"] = "stale_hit"
            df_stale.attrs["source_url"] = stale_url
            return df_stale

        # Finally, fall back to data/fallback_listings.json
        df_fb = self._load_fallback_city_dataframe(city_clean)
        df_fb.attrs["cache_status"] = "fallback"
        df_fb.attrs["source_url"] = None
        return df_fb

    def _load_fallback_city_dataframe(self, city: str) -> pd.DataFrame:
        """Load listings for a given city from fallback JSON file."""
        if not self.fallback_path.exists():
            raise FileNotFoundError(f"Fallback listings file not found at: {self.fallback_path}")

        with open(self.fallback_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        cities_data = data.get("cities", {})
        target_city_key = next((k for k in cities_data if k.lower() == city.strip().lower()), None)

        if not target_city_key:
            logger.warning(f"City '{city}' not found in fallback listings. Available: {list(cities_data.keys())}")
            return pd.DataFrame(columns=["city", "category", "name", "price", "cost", "rating", "tier"])

        city_info = cities_data[target_city_key]
        rows: list[dict[str, Any]] = []

        for category in ("transport", "accommodation", "activities"):
            for item in city_info.get(category, []):
                cost = int(item.get("cost", 0))
                rows.append({
                    "city": target_city_key,
                    "category": category,
                    "name": item.get("name", ""),
                    "price": cost,
                    "cost": cost,
                    "rating": float(item.get("rating", 0.0)),
                    "tier": item.get("tier", "standard"),
                })

        return pd.DataFrame(rows)


def scrape_html_listings(html_content: str) -> pd.DataFrame:
    """Module-level convenience wrapper for PriceScraper.scrape_html_listings."""
    scraper = PriceScraper()
    return scraper.scrape_html_listings(html_content)


def scrape_wikivoyage(city: str) -> pd.DataFrame:
    """Module-level convenience wrapper for PriceScraper.scrape_wikivoyage."""
    scraper = PriceScraper()
    return scraper.scrape_wikivoyage(city)


def fetch_live_or_cached(
    city: str,
    url: str | None = None,
    live: bool = False,
) -> pd.DataFrame:
    """Module-level convenience wrapper for PriceScraper.fetch_live_or_cached."""
    scraper = PriceScraper()
    return scraper.fetch_live_or_cached(city=city, url=url, live=live)
