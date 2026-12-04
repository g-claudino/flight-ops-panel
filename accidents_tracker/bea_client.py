"""Best-effort client for BEA's public "notified events" search
(https://bea.aero/en/investigation-reports/notified-events/).

BEA (France's civil aviation accident investigation bureau) does not
publish an official API or bulk dataset for this database, so this reads
the same HTML search results a browser would get: it submits their search
form (a TYPO3 "news" plugin) with a year-range filter and walks the
resulting pagination. Because this depends on BEA's page markup rather
than a documented contract, it can break if they redesign the site - treat
it as a starting point, not a stable integration.

Be a polite scraper: the default `delay` between requests is deliberately
conservative, and there is no bulk/parallel fetching here.
"""
from __future__ import annotations

import logging
import re
import time
from typing import Iterator, Optional
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

BASE_URL = "https://bea.aero/en/investigation-reports/notified-events/"
USER_AGENT = "aircraft-data-science-project (personal research use; contact via github)"

DATE_RE = re.compile(r"(\d{2}/\d{2}/\d{4})")
EVENT_TYPE_RE = re.compile(r"^\s*([A-Za-z ]+?)\s+to the\b")

log = logging.getLogger(__name__)


class BEAClient:
    def __init__(self, timeout: float = 20.0, delay: float = 1.0):
        self.timeout = timeout
        self.delay = delay
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT})

    def _get(self, url: str) -> BeautifulSoup:
        resp = self.session.get(url, timeout=self.timeout)
        resp.raise_for_status()
        return BeautifulSoup(resp.text, "html.parser")

    def _submit_search(self, year_from: int, year_to: int, subject: Optional[str]) -> BeautifulSoup:
        soup = self._get(BASE_URL)
        form = soup.find("form")
        if form is None:
            raise RuntimeError("Could not find the BEA search form - the site markup may have changed.")

        action_url = urljoin(BASE_URL, form.get("action", BASE_URL))
        payload = {
            inp.get("name"): inp.get("value", "")
            for inp in form.find_all("input")
            if inp.get("name") and inp.get("type") != "submit"
        }
        payload["tx_news_pi1[search][minimumDate]"] = f"{year_from} - {year_to}"
        payload["tx_news_pi1[search][subject]"] = subject or ""

        resp = self.session.post(action_url, data=payload, timeout=self.timeout)
        resp.raise_for_status()
        return BeautifulSoup(resp.text, "html.parser")

    @staticmethod
    def _parse_entry(article) -> dict:
        title_link = article.select_one(".search-entry__title a")
        title = title_link.get_text(strip=True) if title_link else ""
        detail_url = urljoin(BASE_URL, title_link["href"]) if title_link and title_link.get("href") else None

        description_el = article.select_one(".inv__bea-disclaimer-small")
        description = description_el.get_text(strip=True) if description_el else None

        date_match = DATE_RE.search(title)
        event_date = date_match.group(1) if date_match else None

        type_match = EVENT_TYPE_RE.match(title)
        event_type = type_match.group(1).strip() if type_match else None

        info = {}
        for info_div in article.select(".search-entry__info"):
            key_el = info_div.select_one(".search-entry__info-type")
            val_el = info_div.select_one(".search-entry__info-text")
            if key_el and val_el:
                key = key_el.get_text(strip=True).lower().replace(" ", "_")
                info[key] = val_el.get_text(strip=True)

        return {
            "detail_url": detail_url,
            "title": title,
            "event_type": event_type,
            "event_date": event_date,
            "description": description,
            **info,
        }

    def fetch_events(
        self,
        year_from: int,
        year_to: int,
        subject: Optional[str] = None,
        max_pages: Optional[int] = None,
    ) -> Iterator[dict]:
        """Yield event dicts for BEA's notified-events search, filtered to
        the given inclusive year range (and optional free-text subject,
        matching registration/location as BEA's own search box does)."""
        soup = self._submit_search(year_from, year_to, subject)
        page_num = 1

        while True:
            entries = soup.select("article.search-entry")
            log.info("Page %d: %d event(s)", page_num, len(entries))
            for article in entries:
                yield self._parse_entry(article)

            if max_pages is not None and page_num >= max_pages:
                break

            next_link = soup.select_one("li.next a")
            if not next_link or not next_link.get("href"):
                break

            time.sleep(self.delay)
            next_url = urljoin(BASE_URL, next_link["href"])
            soup = self._get(next_url)
            page_num += 1
