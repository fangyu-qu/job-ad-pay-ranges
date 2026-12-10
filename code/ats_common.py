"""Shared helpers for the job-board collection pipeline (Greenhouse, Lever, Ashby).

Only the Python standard library is used, so the scripts run on any Python >= 3.9
without installing packages.
"""
from __future__ import annotations

import csv
import gzip
import http.client
import json
import random
import re
import threading
import time
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"

USER_AGENT = "Mozilla/5.0 (compatible; NYU APSTA-GE 2047 course project; academic research)"

ATS_LIST = ("greenhouse", "lever", "ashby")

# One GET returns a company's whole job board.
BOARD_ENDPOINTS = {
    # pay_transparency=true is required: without it `pay_input_ranges` is omitted entirely.
    "greenhouse": "https://boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true&pay_transparency=true",
    "lever": "https://api.lever.co/v0/postings/{slug}?mode=json",
    "ashby": "https://api.ashbyhq.com/posting-api/job-board/{slug}?includeCompensation=true",
}

# Greenhouse and Ashby treat slugs case-insensitively; Lever does not ("Palantir" -> 404).
CASE_INSENSITIVE_ATS = {"greenhouse", "ashby"}
SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
RETRY_STATUS = {429, 500, 502, 503, 504}


def board_url(ats: str, slug: str) -> str:
    return BOARD_ENDPOINTS[ats].format(slug=quote(slug, safe=""))


def normalize_slug(ats: str, slug: str | None) -> str | None:
    """Return a cleaned slug, or None if the string cannot be a board name."""
    slug = (slug or "").strip()
    if not SLUG_RE.match(slug):
        return None
    return slug.lower() if ats in CASE_INSENSITIVE_ATS else slug


# --------------------------------------------------------------------------- HTTP
def _retry_wait(retry_after: str | None, attempt: int) -> float:
    if retry_after:
        try:
            return min(120.0, float(retry_after))
        except ValueError:
            pass
    return min(60.0, 2.0 ** attempt + random.uniform(0, 1))


def http_get(url: str, timeout: float = 60, max_tries: int = 4, accept: str = "application/json"):
    """GET with retries on 429/5xx and network errors.

    Returns (status, body_bytes, error_message); status is None when no HTTP response arrived.
    """
    error = None
    for attempt in range(1, max_tries + 1):
        req = Request(url, headers={"User-Agent": USER_AGENT, "Accept": accept,
                                    "Accept-Encoding": "gzip"})
        try:
            with urlopen(req, timeout=timeout) as resp:
                body = resp.read()
                if resp.headers.get("Content-Encoding", "").lower() == "gzip":
                    body = gzip.decompress(body)
                return resp.status, body, None
        except HTTPError as e:
            if e.code in RETRY_STATUS and attempt < max_tries:
                time.sleep(_retry_wait(e.headers.get("Retry-After"), attempt))
                continue
            return e.code, None, f"HTTP {e.code}"
        except (URLError, OSError, http.client.HTTPException) as e:  # timeouts, resets, DNS...
            error = f"{type(e).__name__}: {e}"[:300]
            if attempt < max_tries:
                time.sleep(_retry_wait(None, attempt))
    return None, None, error


# --------------------------------------------------------------------------- files
def write_gz_bytes(path: Path, data: bytes) -> None:
    """Write gzip-compressed bytes atomically, so an interrupted run never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wb") as f:
        f.write(data)
    tmp.replace(path)


def read_gz_json(path: Path):
    with gzip.open(path, "rb") as f:
        return json.loads(f.read())


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ms_to_iso(ms) -> str | None:
    """Lever timestamps are epoch milliseconds."""
    if ms in (None, ""):
        return None
    try:
        return datetime.fromtimestamp(int(ms) / 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (ValueError, OverflowError, OSError):
        return None


def job_count(ats: str, obj) -> int:
    if ats == "lever":
        return len(obj) if isinstance(obj, list) else 0
    return len(obj.get("jobs") or []) if isinstance(obj, dict) else 0


class CsvAppender:
    """Thread-safe CSV appender; writes the header only when the file is new."""

    def __init__(self, path: Path, fieldnames: list[str]):
        path.parent.mkdir(parents=True, exist_ok=True)
        is_new = not path.exists() or path.stat().st_size == 0
        self._f = open(path, "a", newline="", encoding="utf-8")
        self._w = csv.DictWriter(self._f, fieldnames=fieldnames, extrasaction="ignore")
        self._lock = threading.Lock()
        if is_new:
            self._w.writeheader()
            self._f.flush()

    def write(self, row: dict) -> None:
        with self._lock:
            self._w.writerow(row)
            self._f.flush()

    def close(self) -> None:
        self._f.close()


# --------------------------------------------------------------------------- text
class _TextExtractor(HTMLParser):
    BLOCK = {"p", "div", "br", "ul", "ol", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr",
             "table", "section", "article", "header", "footer", "blockquote", "pre", "hr",
             "dd", "dt"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip += 1
        elif tag == "li":
            self.parts.append("\n- ")
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self._skip = max(0, self._skip - 1)
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def html_to_text(markup: str | None) -> str:
    """HTML -> plain text, keeping a line break at every block element so pay lines stay intact."""
    if not markup:
        return ""
    parser = _TextExtractor()
    try:
        parser.feed(markup)
        parser.close()
    except Exception:  # badly malformed HTML: fall back to crude tag stripping
        return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", markup)).strip()
    text = "".join(parser.parts).replace("\xa0", " ").replace("\x00", "")
    lines: list[str] = []
    blank = bullet = False
    for line in text.split("\n"):
        line = re.sub(r"[ \t\r\f\v]+", " ", line).strip()
        if line == "-":  # an <li> whose content starts with another block element (<p>...)
            bullet = True
            continue
        if line:
            lines.append(f"- {line}" if bullet and not line.startswith("- ") else line)
            blank = bullet = False
        elif lines and not blank and not bullet:
            lines.append("")
            blank = True
    return "\n".join(lines).strip()


# --------------------------------------------------------------------------- regexes
# First-pass filter for data roles. Deliberately inclusive: refine it during cleaning.
DATA_ROLE_RE = re.compile("|".join([
    r"\bdata\s+(?:scien|analy|engineer|architect|platform|infra|product|strateg|visuali)",
    r"\banalytics?\b",
    r"\b(?:product|business|marketing|growth|insights?|bi)\s+analyst",
    r"machine[\s-]+learning", r"\bml\b", r"\bmle\b", r"\bmlops\b", r"deep[\s-]+learning",
    r"computer\s+vision", r"\bnlp\b", r"\bllms?\b",
    r"\bai\s+(?:engineer|scientist|researcher|research)",
    r"applied\s+(?:scien|research)", r"research\s+(?:scien|engineer)",
    r"statistic", r"econometric", r"\beconomist\b", r"quantitative", r"\bquant\b",
    r"decision\s+scien", r"business\s+intelligence", r"\bbi\s+(?:engineer|developer|analyst)",
]), re.I)

_CUR = r"(?:USD|CAD|EUR|GBP|INR|AUD|SGD|CHF|JPY|MXN|BRL|NZD|HKD)"
# A currency symbol or code next to a number: "$120,000", "CAD $102,000", "3,850 USD".
MONEY_RE = re.compile(rf"[$€£₹]\s?\d|\b{_CUR}\s?[$€£]?\s?\d|\d[\d,.]*\s?[kKmM]?\s?{_CUR}\b")
PAY_WORD_RE = re.compile(r"salary|compensation|\bpay\b|wage|\bote\b|hourly|per\s+hour|stipend|"
                         r"base\s+range", re.I)
BARE_AMOUNT_RE = re.compile(r"\b\d{2,3}(?:,\d{3})+\b|\b\d{2,3}(?:\.\d)?\s?[kK]\b")
# Company-scale amounts ("$275B in annualized spend", "$124 trillion of assets") are not pay.
SCALE_MONEY_RE = re.compile(r"[$€£]\s?\d[\d,.]*\s?(?:[BMT]\b|(?i:bn|mm|billion|million|trillion)\b)")
# Benefit amounts ("Fertility HRA (up to $10,000 per year)") are not pay either.
BENEFIT_RE = re.compile(r"\b(?:HRA|HSA|FSA|401\(?k\)?|fertility|reimburse\w*|allowance|wellness|"
                        r"learning|education|relocation|home[\s-]office|gym|commuter|meals?|"
                        r"childcare|insurance)\b", re.I)


def is_data_role(title: str | None) -> bool:
    return bool(title and DATA_ROLE_RE.search(title))


# --------------------------------------------------------------------------- target roles
# The project keeps four groups of roles: data, computer science, quantitative finance, and
# consulting / business analysis. role_family() assigns a title to one family (first match wins)
# or returns "" when the title is outside the scope. Title-based and deliberately simple.
_LANG = (r"web|mobile|ios|android|game|gameplay|api|java|javascript|typescript|python|golang|go|"
         r"react|react native|node(?:\.?js)?|\.net|dotnet|c\+\+|c#|rust|ruby|rails|php|laravel|scala|kotlin|swift|"
         r"salesforce|servicenow|drupal|wordpress|shopify|apex|blockchain|solidity|smart contract|unity|unreal|"
         r"database|sql|integrations?|ui|crypto|protocol|search|payments?")
_INFRA = (r"platform|infrastructure|infra|cloud|systems?|network|security|reliability|production|release|build|"
          r"kernel|compiler|distributed systems|storage|databases?|firmware|embedded|simulation|graphics|gpu|"
          r"performance|tooling|developer (?:tools|experience|productivity)|qa|test automation|qa automation|"
          r"quality assurance|devops|observability|networking|linux|site reliability|hpc|data cent(?:er|re)")
ROLE_FAMILIES = [
    # --- data
    ("data_engineering", r"data\s+engineer|analytics\s+engineer|data\s+(?:platform|infra|architect|warehouse|pipeline)|"
                         r"\bbi\s+(?:engineer|developer)|business intelligence (?:engineer|developer)|\betl\b"),
    ("research_scientist", r"research\s+(?:scien|engineer)|\bai\s+research|applied\s+research"),
    ("data_science", r"data\s+scien|decision\s+scien|applied\s+scien|statistic|biostatistic"),
    ("ml_ai", r"machine[\s-]+learning|\bml\b|\bmle\b|\bmlops\b|deep[\s-]+learning|computer\s+vision|\bnlp\b|\bllms?\b|"
              r"\bai\s+(?:engineer|scientist)|\bgen(?:erative)?\s*ai\b"),
    ("analytics", r"data\s+analy|analytics?\b|business\s+intelligence|\bbi\s+analyst|"
                  r"\b(?:product|marketing|growth|insights?)\s+analyst"),
    ("economist", r"\beconomist\b|econometric"),
    # --- quantitative finance (explicit quant titles first, so "Quantitative Developer" is not software)
    ("quant_finance", r"quantitative\s+(?:research|develop|trad|analy|strateg|financ|engineer|portfolio|risk|model|invest)|"
                      r"\bquants?\b"),
    # --- computer science
    ("software_engineering",
     r"software\s+(?:engineer|developer|architect|development)|\bswe\b|\bsde\b|\bsdet\b|full[\s-]?stack|"
     r"back[\s-]?end|front[\s-]?end|(?<![\w])(?:" + _LANG + r")\s+(?:engineer|developer|programmer)|\bprogrammer\b|"
     r"member of (?:the )?technical staff|\bmts\b|product engineer|founding engineer|applications? developer|"
     r"forward deployed (?:software )?engineer|engineering manager|(?:director|head|vp|vice president) of engineering|"
     r"^\s*(?:senior |sr\.? |staff |principal |lead |founding |junior |associate )*(?:engineer|developer)(?: [ivx]+| \d)?\s*$"),
    ("infra_security",
     r"dev(?:sec)?ops|site reliability|\bsre\b|(?<![\w])(?:" + _INFRA + r")\s+engineer|\bfirmware\b|\bembedded\b|"
     r"security (?:engineer|analyst|architect|researcher|operations)|cyber\s?security|\bsoc analyst\b|"
     r"penetration test|database administrator|\bdba\b|systems? administrator|(?:solutions?|cloud|enterprise) architect"),
    # --- quantitative finance (trading-floor titles without the word "quant")
    ("quant_finance", r"\btraders?\b|\btrading\b|\bstrats?\b|market mak|\bactuar|"
                      r"portfolio (?:manager|management|analyst|construction|research|associate)"),
    # --- consulting and business analysis
    ("finance_analysis", r"financial analyst|finance analyst|fp&a|financial planning|investment (?:analyst|associate|banking)|"
                         r"equity research|credit (?:risk )?analyst|risk analyst|valuations? analyst|treasury analyst|"
                         r"strategic finance|research analyst|corporate development|pricing analyst"),
    ("business_analysis", r"\banalyst\b"),
    ("consulting", r"consultant|consulting|\badvisory\b"),
    ("strategy_operations", r"\bstrategy\b|business operations|\bbiz\s?ops\b"),
]
ROLE_FAMILIES = [(name, re.compile(rx, re.I)) for name, rx in ROLE_FAMILIES]
ROLE_GROUP = {
    "data_engineering": "data", "research_scientist": "data", "data_science": "data", "ml_ai": "data",
    "analytics": "data", "economist": "data", "other_data": "data",
    "software_engineering": "cs", "infra_security": "cs",
    "quant_finance": "quant_finance",
    "finance_analysis": "consulting_analysis", "business_analysis": "consulting_analysis",
    "consulting": "consulting_analysis", "strategy_operations": "consulting_analysis",
}
# Titles that contain "analyst", "consultant", "trading"... but are not the roles we study.
NOT_TARGET_RE = re.compile(
    r"behaviou?r analyst|\bbcba\b|work from home|^\s*virtual\b|volunteer|therapist|\bnurse\b|\brn\b|psychiatr|physician|"
    r"leasing|real estate|automotive|aesthetic|hospice|in-home|new home|family protection|client needs|"
    r"client portfolio|beauty|travel consultant|\(consultant\)|lactation|mortgage|insurance (?:agent|sales)|"
    r"financial (?:advisor|representative|professional)|sales consultant|trading card|trading app|locum|"
    r"medicine|medical|surgery|surgeon|paediatric|pediatric|radiolog|anaesth|oncolog|cardiolog|dental|"
    r"structural|stress analyst|imagery|exploitation|target (?:digital network )?analyst|aircraft|"
    r"intelligence analyst|all[- ]source|geospatial analyst|language analyst|laboratory|\blab\b|chemist", re.I)
# "Systems engineer", "embedded"... also name hardware and aerospace jobs.
NOT_CS_RE = re.compile(r"fluids?|mechanical|propulsion|avionics|aerospace|electrical|hardware|structur|thermal|"
                       r"manufactur|\brf\b|vehicle|launch|satellite|optical|battery|hvac|\bcontrols\b|civil|"
                       r"instructor|sales", re.I)
NOT_STRATEGY_RE = re.compile(r"content|brand|creative|social|media|\bseo\b|marketing|account|sales|partnership|sourcing|"
                             r"design|communications?|talent|people|customer|pricing|tax", re.I)


def role_family(title: str | None) -> str:
    """Family of a job title, or "" when the title is outside the four target groups."""
    if not title:
        return ""
    for name, rx in ROLE_FAMILIES:
        if rx.search(title):
            if ROLE_GROUP[name] in ("quant_finance", "consulting_analysis") and NOT_TARGET_RE.search(title):
                return ""
            if name == "strategy_operations" and NOT_STRATEGY_RE.search(title):
                return ""
            if name == "infra_security" and NOT_CS_RE.search(title):
                return ""
            return name
    return "other_data" if DATA_ROLE_RE.search(title) else ""


def is_target_role(title: str | None) -> bool:
    return bool(role_family(title))


def _mentions_pay(line: str) -> bool:
    if PAY_WORD_RE.search(line) and (MONEY_RE.search(line) or BARE_AMOUNT_RE.search(line)):
        return True
    if BENEFIT_RE.search(line):
        return False
    return bool(MONEY_RE.search(SCALE_MONEY_RE.sub(" ", line)))


def salary_snippets(*texts: str, max_chars: int = 3000) -> str:
    """Lines that mention pay, each preceded by the previous non-empty line when that line is
    short (usually a label such as 'Base Pay Range:' or 'Zone 1 (New York, NY; ...)'), joined
    by ' || '. Meant as compact input for regex/LLM extraction; it is NOT a parsed salary."""
    out, seen = [], set()
    for text in texts:
        prev = ""
        for line in (text or "").split("\n"):
            line = line.strip()
            if not line:
                continue
            if _mentions_pay(line):
                for piece in ([prev] if prev and len(prev) <= 120 else []) + [line[:600]]:
                    if piece not in seen:
                        seen.add(piece)
                        out.append(piece)
            prev = line
    return " || ".join(out)[:max_chars]
