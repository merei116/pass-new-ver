#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Social Tokens Collector — локальный OSINT-сбор токенов и сущностей из соцсетей.

Главное в этой версии:
- LinkedIn: извлекает сущности (work/education/interests) + top_terms.
  Работает даже при authwall через Playwright + cookies.txt, ходит на /details/*.
  Плюс парсит JSON-LD (worksFor / alumniOf / knowsAbout).
- Instagram: Instaloader-сессия (или логин/пароль, или cookies.txt), био + подписи постов + локации.
- Частотные слова (top_terms) для LinkedIn/Instagram.

Зависимости:
  pip install instaloader unidecode regex tldextract requests beautifulsoup4
  # для LinkedIn-рендера:
  pip install playwright
  python -m playwright install chromium
Опции запуска см. в конце файла (print в main).
"""

import argparse
import json
import os
import re
import sys
import time
import subprocess
from typing import Dict, List, Optional, Set, Tuple
from collections import Counter

# third-party
import regex                 # поддержка \p{L}\p{N}
from unidecode import unidecode
import tldextract

# --- общие регулярки и стоп-слова ------------------------------------------------

EN_STOP = {
    "the","and","for","you","your","with","from","this","that","are","was","were","have","has","had",
    "not","but","all","any","can","will","just","about","more","over","into","our","their","they","them",
    "who","what","when","where","why","how","also","via","http","https","com","www"
}
RU_STOP = {
    "и","в","во","не","что","он","на","я","с","со","как","а","то","все","она","так","его","но","да",
    "ты","к","у","же","вы","за","бы","по","только","ее","мне","есть","если","или","из","ему","мы","меня",
    "был","для","тебя","их","чтобы","же","когда","до","ни","ли","при","ну","вдруг","лишь","опять","уж",
    "вам","ведь","там","потом","себя","ничего"
}
KZ_STOP = {
    "жане","мен","сен","ол","биз","сиз","анау","мынау","сол","бар","жок","болды","болса","ия","жоқ",
    "үшін","менен","да","де","ғана","тағы","бәрі","осы","ана","мына"
}

DOMAIN_RE  = re.compile(r'\b([a-z0-9][a-z0-9\-]{1,63}\.[a-z]{2,})(?:/[^\s]*)?\b', re.I)
EMAIL_RE   = re.compile(r'[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}')
HASHTAG_RE = regex.compile(r'#[\p{L}\p{N}_]{2,}', regex.UNICODE)
MENTION_RE = re.compile(r'@[\w.]{2,}')
WORD_RE    = regex.compile(r'[\p{L}\p{N}][\p{L}\p{N}\-_/]{1,}', regex.UNICODE)

def normalize(s: str) -> str:
    return unidecode(s.lower().strip())

def tokenize(text: str) -> List[str]:
    toks: List[str] = []
    for m in WORD_RE.finditer(text or ""):
        t = m.group(0).strip("-_/")
        if len(t) < 3:
            continue
        n = normalize(t)
        if n in EN_STOP or n in RU_STOP or n in KZ_STOP:
            continue
        toks.append(n)
    return toks

def extract_specials(text: str) -> Dict[str, List[str]]:
    domains = [m.group(1).lower() for m in DOMAIN_RE.finditer(text or "")]
    emails = [m.group(0).lower() for m in EMAIL_RE.finditer(text or "")]
    hashtags = [h.lower() for h in HASHTAG_RE.findall(text or "")]
    mentions = [m.lower() for m in MENTION_RE.findall(text or "")]
    years = re.findall(r'\b(19|20)\d{2}\b', text or "")
    return {"domains": domains, "emails": emails, "hashtags": hashtags, "mentions": mentions, "years": years}

def uniq(seq: List[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for x in seq:
        if x not in seen:
            out.append(x)
            seen.add(x)
    return out

def top_terms_from_text(text: str, k: int = 40) -> List[Dict[str, int]]:
    cnt = Counter(tokenize(text))
    return [{"term": t, "count": c} for t, c in cnt.most_common(k)]

def with_retries(fn, attempts=3, base_delay=2, debug=False):
    last = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:
            last = e
            if debug:
                print(f"[retry] {i+1}/{attempts} -> {e}")
            time.sleep(base_delay * (2 ** i))
    if last:
        raise last
    raise RuntimeError("with_retries: unknown error")

# --- Name (опционально, как было) ---------------------------------------------

def _strip_vowels(s: str) -> str:
    return re.sub(r"[aeiouyAEIOUY]", "", s)

def _leet_variants(s: str) -> List[str]:
    table = str.maketrans({"a":"4","e":"3","i":"1","o":"0","s":"5","t":"7"})
    v = s.translate(table)
    return list({s, v})

def expand_full_name_tokens(full_name: str, years: Optional[List[int]] = None) -> List[str]:
    parts = [w for w in re.split(r"\s+", full_name.strip()) if w]
    if not parts: return []
    first = parts[0]; last = parts[-1] if len(parts) > 1 else ""; middles = parts[1:-1] if len(parts) > 2 else []

    base = set()
    for w in [first, last] + middles:
        w = w.strip(" .-_")
        if len(w) >= 2: base.add(w)

    initials = "".join([w[0] for w in [first] + middles + ([last] if last else []) if w])
    if len(initials) >= 2: base.add(initials.lower())

    candidates = set()
    if first and last:
        pairs = [(first, last),(first[:3], last),(first, last[:3]),(_strip_vowels(first), last),(first, _strip_vowels(last))]
        for a,b in pairs:
            for j in ["", ".", "_", "-"]:
                candidates.add(f"{a}{j}{b}")
                candidates.add(f"{b}{j}{a}")

    for w in list(base): candidates.add(w)

    lowered = {c.lower() for c in candidates if c}
    leeted = set()
    for c in lowered:
        for v in _leet_variants(c):
            leeted.add(v)

    suffixes = ["", "1", "01", "001", "123", "321"]
    if years:
        suffixes += [str(y) for y in years] + [str(y)[-2:] for y in years]

    final = set()
    for c in leeted:
        for sfx in suffixes:
            if len(c + sfx) >= 3:
                final.add(c + sfx)
    return sorted(final)

def collect_name_only(full_name: str, years: Optional[List[int]] = None, max_chars: int = 5000) -> Dict:
    variants = expand_full_name_tokens(full_name, years=years)
    raw = full_name + ((" | " + " ".join(str(y) for y in years)) if years else "")
    specials = extract_specials(raw)
    tokens = uniq(tokenize(raw) + variants)
    return {
        "platform": "name",
        "raw": raw[:max_chars],
        "specials": specials,
        "tokens": tokens,
        "generated_from_full_name": True
    }

# --- Instagram ---------------------------------------------------------------

def _infer_user_from_session_path(path: str) -> Optional[str]:
    base = os.path.basename(path)
    m = re.search(r'session-([^\.\\\/]+)', base, re.I)
    return m.group(1) if m else None

def _load_netscape_cookies_to_requests_session(cookies_path: str, sess, debug=False):
    import requests as _rq
    if not os.path.exists(cookies_path):
        raise FileNotFoundError(f"cookies file not found: {cookies_path}")
    count = 0
    with open(cookies_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line or line.startswith("#") or line.strip() == "": continue
            parts = line.strip().split("\t")
            if len(parts) < 7: continue
            domain, flag, path, secure, expiry, name, value = parts[-7:]
            if "instagram.com" not in domain: continue
            ck = _rq.cookies.create_cookie(domain=domain, name=name, value=value, path=path, secure=(secure.lower()=="true"))
            sess.cookies.set_cookie(ck); count += 1
    if debug: print(f"[IG] loaded {count} cookies from {cookies_path}")

def collect_instagram(username: str, posts: int = 0, max_chars: int = 5000,
                      ig_login: Optional[str] = None, ig_pass: Optional[str] = None,
                      ig_session: Optional[str] = None, ig_cookies: Optional[str] = None,
                      proxy: Optional[str] = None, debug: bool = False) -> Dict:
    try:
        import instaloader  # type: ignore
    except Exception:
        return {"platform":"instagram","username":username,"error":"instaloader not installed","tokens":[]}

    L = instaloader.Instaloader(
        download_pictures=False, download_videos=False, download_video_thumbnails=False,
        download_comments=False, save_metadata=False, compress_json=False
    )

    if proxy:
        os.environ['HTTP_PROXY'] = proxy
        os.environ['HTTPS_PROXY'] = proxy
        if debug: print(f"[IG] proxy {proxy}")

    try:
        if ig_session:
            sess_user = ig_login or _infer_user_from_session_path(ig_session) or username
            if debug: print(f"[IG] load session for {sess_user}: {ig_session}")
            L.load_session_from_file(sess_user, filename=ig_session)
        elif ig_login and ig_pass:
            if debug: print(f"[IG] login {ig_login}")
            L.login(ig_login, ig_pass)
        elif ig_login and not ig_pass:
            try:
                L.load_session_from_file(ig_login)
            except Exception as e:
                if debug: print(f"[IG] default session load failed: {e}")
        if ig_cookies:
            if debug: print(f"[IG] loading cookies.txt {ig_cookies}")
            _load_netscape_cookies_to_requests_session(ig_cookies, L.context._session, debug=debug)
    except Exception as e:
        if debug: print(f"[IG] auth/session error: {e}")

    # профиль
    try:
        import instaloader
        profile = with_retries(lambda: instaloader.Profile.from_username(L.context, username),
                               attempts=3, base_delay=2, debug=debug)
    except Exception as e:
        return {"platform":"instagram","username":username,"error":str(e),"tokens":[]}

    parts: List[str] = []
    post_errors: List[str] = []

    if profile.full_name:   parts.append(profile.full_name)
    if profile.biography:   parts.append(profile.biography)
    if profile.external_url:parts.append(profile.external_url)

    if posts and posts > 0:
        try:
            c = 0
            for p in profile.get_posts():
                if c >= posts: break
                try:
                    cap = getattr(p, "caption", None)
                    if cap: parts.append(cap)
                    loc = getattr(p, "location", None)
                    if loc and getattr(loc, "name", None): parts.append(loc.name)
                except Exception as pe:
                    post_errors.append(str(pe))
                c += 1
        except Exception as e:
            post_errors.append(str(e))
    elif debug:
        print("[IG] posts disabled (use --ig-posts N)")

    raw = "\n".join(x for x in parts if x)
    specials = extract_specials(raw)
    toks = tokenize(raw)
    return {
        "platform":"instagram",
        "username": username,
        "raw": raw[:max_chars],
        "specials": specials,
        "tokens": uniq(toks),
        "top_terms": top_terms_from_text(raw, k=40),
        "post_errors": post_errors
    }

# --- Twitter (опционально) ---------------------------------------------------

def collect_twitter(handle: str, limit_tweets: int = 50, max_chars: int = 5000) -> Dict:
    try:
        from snscrape.modules.twitter import TwitterUserScraper  # type: ignore
    except Exception:
        return {"platform":"twitter","handle":handle,"error":"snscrape not installed","tokens":[]}

    raw_parts: List[str] = []
    try:
        scraper = TwitterUserScraper(user=handle)
        user = scraper._entity
        if getattr(user, "description", None): raw_parts.append(user.description)
        if getattr(user, "location", None):    raw_parts.append(user.location)
        if getattr(user, "linkUrl", None):     raw_parts.append(user.linkUrl)
        count = 0
        for tw in scraper.get_items():
            if count >= limit_tweets: break
            raw_parts.append(getattr(tw, "rawContent", "") or "")
            count += 1
    except Exception as e:
        return {"platform":"twitter","handle":handle,"error":str(e),"tokens":[]}

    raw = "\n".join([p for p in raw_parts if p])
    return {
        "platform":"twitter",
        "handle": handle,
        "raw": raw[:max_chars],
        "specials": extract_specials(raw),
        "tokens": uniq(tokenize(raw)),
        "top_terms": top_terms_from_text(raw, k=40)
    }

# --- Facebook Pages (опционально) --------------------------------------------

def collect_facebook_page(pagename: str, posts: int = 0, max_chars: int = 5000) -> Dict:
    try:
        from facebook_scraper import get_page_info, get_posts  # type: ignore
    except Exception:
        return {"platform":"facebook","page":pagename,"error":"facebook-scraper not installed","tokens":[]}
    try:
        info = get_page_info(pagename, cookies=None)
    except Exception as e:
        return {"platform":"facebook","page":pagename,"error":str(e),"tokens":[]}

    parts: List[str] = []
    for key in ["name","about","category","website","company_overview","bio","mission"]:
        v = info.get(key)
        if isinstance(v, str) and v:
            parts.append(v)

    if posts and posts > 0:
        try:
            c = 0
            for post in get_posts(account=pagename, pages=posts):
                txt = post.get("text") or ""
                if txt: parts.append(txt)
                c += 1
                if c >= posts: break
        except Exception:
            pass

    raw = "\n".join(parts)
    return {
        "platform":"facebook",
        "page": pagename,
        "raw": raw[:max_chars],
        "specials": extract_specials(raw),
        "tokens": uniq(tokenize(raw)),
        "top_terms": top_terms_from_text(raw, k=40)
    }

# --- LinkedIn ----------------------------------------------------------------

from bs4 import BeautifulSoup
import requests

_LI_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.8,ru;q=0.7"
}

def _linkedin_fetch_requests(url: str, timeout: int = 20) -> Tuple[Optional[str], Optional[str]]:
    try:
        r = requests.get(url, headers=_LI_HEADERS, timeout=timeout)
        if r.status_code != 200:
            return None, f"http {r.status_code}"
        return r.text, None
    except Exception as e:
        return None, str(e)

def _playwright_load_netscape_cookies(context, cookies_path: str, debug: bool = False) -> None:
    if not os.path.exists(cookies_path):
        raise FileNotFoundError(f"cookies file not found: {cookies_path}")
    cookies = []
    with open(cookies_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"): continue
            parts = line.split("\t")
            if len(parts) < 7: continue
            domain, flag, path, secure, expiry, name, value = parts[-7:]
            if "linkedin.com" not in domain: continue
            try:
                cookies.append({
                    "name": name, "value": value, "domain": domain, "path": path or "/",
                    "secure": (secure.lower() == "true"), "httpOnly": False, "sameSite": "Lax",
                    "expires": int(expiry) if expiry.isdigit() else None,
                })
            except Exception:
                continue
    if debug: print(f"[LI] loaded {len(cookies)} cookies")
    if cookies: context.add_cookies(cookies)

def _linkedin_fetch_render(
    url: str,
    timeout: int = 25,
    headless: bool = True,
    cookies_path: Optional[str] = None,
    extra_wait: int = 5,
    dump_html_path: Optional[str] = None,
    debug: bool = False,
) -> Tuple[Optional[str], Optional[str]]:
    try:
        from playwright.sync_api import sync_playwright  # type: ignore
    except Exception:
        return None, "playwright not installed (pip install playwright; playwright install chromium)"

    def _dump(page, path):
        if not path: return
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(page.content())
            if debug: print(f"[LI] dumped HTML to {path}")
        except Exception as e:
            if debug: print(f"[LI] dump failed: {e}")

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=headless)
            context = browser.new_context(
                user_agent=_LI_HEADERS["User-Agent"],
                locale="en-US",
                viewport={"width": 1366, "height": 900},
            )
            if cookies_path:
                _playwright_load_netscape_cookies(context, cookies_path, debug=debug)
            page = context.new_page()

            # 1) основной профиль
            page.goto(url, wait_until="domcontentloaded", timeout=timeout * 1000)
            if extra_wait > 0: page.wait_for_timeout(extra_wait * 1000)
            for _ in range(3):
                page.mouse.wheel(0, 1600); page.wait_for_timeout(500)

            # эвристика: лендинг/authwall?
            text_preview = page.inner_text("body", timeout=5000)[:4000].lower()
            looks_like_landing = any(k in text_preview for k in [
                "welcome to your professional community",
                "join linkedin", "sign in", "privacy policy", "cookie policy"
            ])
            html_chunks = [page.content()]

            # 2) детали-секции — даже если не лендинг, всё равно соберём
            details_pages = [
                url.rstrip("/") + "/details/experience/",
                url.rstrip("/") + "/details/education/",
                url.rstrip("/") + "/details/interests/"
            ]
            if looks_like_landing and debug:
                print("[LI] landing/authwall detected -> trying details subpages")

            for durl in details_pages:
                try:
                    page.goto(durl, wait_until="domcontentloaded", timeout=timeout * 1000)
                    if extra_wait > 0: page.wait_for_timeout(extra_wait * 1000)
                    for _ in range(2):
                        page.mouse.wheel(0, 1600); page.wait_for_timeout(400)
                    html_chunks.append(page.content())
                except Exception as e:
                    if debug: print(f"[LI] details fetch failed {durl}: {e}")

            final_html = "\n<!-- __PAGE_SPLIT__ -->\n".join(html_chunks)
            _dump(page, dump_html_path)
            browser.close()
            return final_html, None
    except Exception as e:
        return None, str(e)

# --- парсинг сущностей из HTML -----------------------------------------------

_LI_SECTION_KEYS = {
    "experience": ["experience","опыт работы","опыт","стаж"],
    "education":  ["education","образование"],
    "interests":  ["interests","интересы"],
    "activity":   ["activity","активность","posts","публикации"],
}

def _li_find_section_nodes(soup: BeautifulSoup, keys: List[str]) -> List[BeautifulSoup]:
    heads = []
    q = "|".join(re.escape(k) for k in keys)
    for tag in soup.find_all(["h1","h2","h3","h4","span","div"], string=True):
        txt = " ".join(tag.get_text(" ", strip=True).lower().split())
        if re.search(rf"\b({q})\b", txt):
            heads.append(tag)
    return heads

def _li_collect_section_block(start_node) -> str:
    parts = [start_node.get_text(" ", strip=True)]
    container = start_node
    for _ in range(4):
        if container.parent and container.parent.name in ("section","ul","ol","div","main"):
            container = container.parent
        else:
            break
    txt = container.get_text("\n", strip=True)
    if txt: parts.append(txt)
    return "\n".join(uniq([p for p in parts if p]))

def _li_parse_experience(text: str) -> List[Dict[str,str]]:
    items = []
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    buf = []
    for ln in lines:
        buf.append(ln)
        if " • " in ln or " · " in ln or (" - " in ln and any(ch.isdigit() for ch in ln)):
            joined = " ".join(buf)
            m = re.search(r'(?P<title>[^•·|]+)\s[•·|]\s(?P<company>[^•·|]+)', joined)
            if not m:
                m = re.search(r'(?P<title>.+?)\s+at\s+(?P<company>[^•·|]+)', joined, re.I)
            company = (m.group("company").strip() if m else "")
            title   = (m.group("title").strip() if m else "")
            dates   = ""
            md = re.search(r'(\b\d{4}\b.*\b\d{4}|\b\d{4}\b.*Present|\bPresent\b)', joined, re.I)
            if md: dates = md.group(0).strip()
            if company or title or dates:
                items.append({"company": company, "title": title, "dates": dates})
            buf = []
    return items

def _li_parse_education(text: str) -> List[Dict[str,str]]:
    items = []
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    buf = []
    for ln in lines:
        buf.append(ln)
        if " • " in ln or " · " in ln or (" - " in ln and any(ch.isdigit() for ch in ln)):
            joined = " ".join(buf)
            school = ""
            degree = ""
            parts = re.split(r'\s{2,}|\n', joined)
            if parts: school = parts[0].strip()
            for p in parts[1:]:
                if re.search(r"(bachelor|master|msc|bsc|phd|бакалавр|магистр|доктор|инженер)", p, re.I):
                    degree = p.strip(); break
            dates = ""
            md = re.search(r'(\b\d{4}\b.*\b\d{4}|\b\d{4}\b.*Present|\bPresent\b)', joined, re.I)
            if md: dates = md.group(0).strip()
            if school or degree or dates:
                items.append({"school": school, "degree": degree, "dates": dates})
            buf = []
    return items

def _li_parse_interests(text: str) -> List[str]:
    toks = tokenize(text)
    bad = {"linkedin","follow","company","groups","interests","topics","skills"}
    return [t for t in uniq(toks) if t not in bad][:50]

def _linkedin_extract_structured(html: str) -> Dict:
    pages_html = html.split("<!-- __PAGE_SPLIT__ -->")
    soups = [BeautifulSoup(h, "html.parser") for h in pages_html]

    def first_nonempty_text(selectors: List[str]) -> str:
        for sp in soups:
            for sel in selectors:
                el = sp.select_one(sel)
                if el:
                    txt = el.get_text(" ", strip=True)
                    if txt: return txt
        return ""

    name = first_nonempty_text(["h1", ".top-card-layout__title"])
    headline = first_nonempty_text([
        ".top-card-layout__headline","h2",".pv-text-details__left-panel .text-body-medium"
    ])

    work_items: List[Dict[str,str]] = []
    edu_items:  List[Dict[str,str]] = []
    interests:  List[str] = []

    # JSON-LD
    for sp in soups:
        for tag in sp.find_all("script", {"type": "application/ld+json"}):
            try:
                data = json.loads(tag.get_text() or "{}")
            except Exception:
                continue
            def _add_work(d):
                wf = d.get("worksFor")
                if isinstance(wf, dict):
                    org = wf.get("name") or ""
                    if org: work_items.append({"company": org, "title": d.get("jobTitle",""), "dates": ""})
                elif isinstance(wf, list):
                    for it in wf:
                        org = (it or {}).get("name") if isinstance(it, dict) else ""
                        if org: work_items.append({"company": org, "title": d.get("jobTitle",""), "dates": ""})
            def _add_edu(d):
                al = d.get("alumniOf")
                if isinstance(al, dict):
                    sch = al.get("name") or ""
                    if sch: edu_items.append({"school": sch, "degree": "", "dates": ""})
                elif isinstance(al, list):
                    for it in al:
                        sch = (it or {}).get("name") if isinstance(it, dict) else ""
                        if sch: edu_items.append({"school": sch, "degree": "", "dates": ""})
            def _add_interests(d):
                intr = d.get("knowsAbout")
                if isinstance(intr, list):
                    for it in intr:
                        if isinstance(it, str) and len(it) > 1:
                            interests.append(normalize(it))
            if isinstance(data, dict):
                _add_work(data); _add_edu(data); _add_interests(data)
            elif isinstance(data, list):
                for d in data:
                    if isinstance(d, dict):
                        _add_work(d); _add_edu(d); _add_interests(d)

    # Детали-секции
    for sp in soups:
        # опыт/образование карточки
        for li in sp.select("li.pvs-list__paged-list-item, li.pvs-list__item"):
            txt = li.get_text(" ", strip=True)
            if not txt or len(txt) < 5: continue
            title = company = dates = ""
            m = re.search(r'(.+?)\s[•·|]\s(.+)', txt)
            if m:
                title = m.group(1).strip(); company = m.group(2).strip()
            else:
                m2 = re.search(r'(.+?)\s+at\s+(.+?)\s', txt, re.I)
                if m2:
                    title = m2.group(1).strip(); company = m2.group(2).strip()
            md = re.search(r'(\b\d{4}\b.*\b\d{4}|\b\d{4}\b.*Present|\bPresent\b)', txt, re.I)
            if md: dates = md.group(0).strip()
            deg_hit = re.search(r'(bachelor|master|msc|bsc|phd|бакалавр|магистр|инженер|doctor)', txt, re.I)

            if (company or title) and not deg_hit:
                work_items.append({"company": company, "title": title, "dates": dates})
            elif deg_hit:
                school = txt.split("•")[0].split("|")[0].strip()
                degree = deg_hit.group(0)
                edu_items.append({"school": school, "degree": degree, "dates": dates})

        # интересы
        for a in sp.select("a[href*='/company/'], a[href*='/school/'], a[href*='/groups/']"):
            label = a.get_text(" ", strip=True)
            if label and len(label) > 2:
                interests.append(normalize(label))

    # дедуп
    def _dedup_dicts(lst, keys):
        seen = set(); out = []
        for x in lst:
            t = tuple((k, (x.get(k) or "").strip().lower()) for k in keys)
            if t in seen: continue
            seen.add(t); out.append(x)
        return out
    work_items = _dedup_dicts(work_items, ["company","title","dates"])[:20]
    edu_items  = _dedup_dicts(edu_items,  ["school","degree","dates"])[:20]
    interests  = uniq([t for t in interests if t not in {"linkedin","follow","company","groups","interests"}])[:50]

    # частотные термы
    activity_blob = " ".join(sp.get_text(" ", strip=True) for sp in soups)
    top_terms = top_terms_from_text(activity_blob, k=40)

    raw = "\n".join([name or "", headline or ""]) + "\n" + "\n\n".join(sp.get_text("\n", strip=True)[:4000] for sp in soups)
    return {
        "name": name,
        "headline": headline,
        "work": work_items,
        "education": edu_items,
        "interests": interests,
        "top_terms": top_terms,
        "raw": raw,
        "specials": extract_specials(raw),
        "tokens": uniq(tokenize(raw))
    }

def collect_linkedin_public(
    url: str,
    render: bool = False,
    max_chars: int = 5000,
    debug: bool = False,
    cookies_path: Optional[str] = None,
    extra_wait: int = 5,
    headful: bool = False,
    dump_html: Optional[str] = None,
) -> Dict:
    html, err = _linkedin_fetch_requests(url)
    used = "requests"
    if err in ("http 999","http 403") or render:
        if debug: print(f"[LI] {err or 'manual render'} -> Playwright (cookies={bool(cookies_path)})")
        html, err = _linkedin_fetch_render(
            url, headless=not headful, cookies_path=cookies_path,
            extra_wait=extra_wait, dump_html_path=dump_html, debug=debug
        )
        used = "playwright"
    if err:
        return {"platform":"linkedin","mode":used,"url":url,"error":err,"tokens":[]}
    st = _linkedin_extract_structured(html)
    st["raw"] = st["raw"][:max_chars]
    return {
        "platform":"linkedin",
        "mode": used,
        "url": url,
        "name": st["name"],
        "headline": st["headline"],
        "entities": {
            "work": st["work"],
            "education": st["education"],
            "interests": st["interests"]
        },
        "top_terms": st["top_terms"],
        "raw": st["raw"],
        "specials": st["specials"],
        "tokens": st["tokens"]
    }

# --- Discovery (опционально) --------------------------------------------------

def optional_cli(cmd: List[str]) -> Optional[str]:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if res.returncode == 0:
            return res.stdout
        return None
    except Exception:
        return None

def collect_discovery(username: Optional[str], email: Optional[str]) -> Dict:
    out = {"platform":"discovery","username":username,"email":email,"tools":{}}
    if username:
        sher = optional_cli(["sherlock", username, "--timeout", "5", "--print-found"])
        if sher: out["tools"]["sherlock"] = sher[:50000]
        maigr = optional_cli(["maigret", username, "--top-sites", "50", "--json"])
        if maigr: out["tools"]["maigret"] = maigr[:50000]
    if email:
        hole = optional_cli(["holehe", email, "--only-used"])
        if hole: out["tools"]["holehe"] = hole[:50000]
    return out

# --- Main ---------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Collect PUBLIC tokens and entities from social platforms")

    # Name
    ap.add_argument("--full-name", type=str, default=None)
    ap.add_argument("--years", type=int, nargs="*", default=None)

    # Instagram
    ap.add_argument("--instagram", default=None)
    ap.add_argument("--ig-posts", type=int, default=0)
    ap.add_argument("--ig-login", type=str, default=None)
    ap.add_argument("--ig-pass", type=str, default=None)
    ap.add_argument("--ig-session", type=str, default=None)
    ap.add_argument("--ig-cookies", type=str, default=None)

    # LinkedIn
    ap.add_argument("--linkedin-url", default=None)
    ap.add_argument("--linkedin-render", action="store_true")
    ap.add_argument("--li-cookies", default=None, help="Path to Netscape cookies.txt (from your browser)")
    ap.add_argument("--li-wait", type=int, default=5)
    ap.add_argument("--li-headful", action="store_true")
    ap.add_argument("--li-dump-html", default=None)
    ap.add_argument("--li-topk", type=int, default=40)

    # Twitter / Facebook
    ap.add_argument("--twitter", default=None)
    ap.add_argument("--twitter-limit", type=int, default=50)
    ap.add_argument("--facebook-page", default=None)
    ap.add_argument("--fb-posts", type=int, default=0)

    # Manual LinkedIn text / interests etc.
    ap.add_argument("--linkedin-bio", default=None)
    ap.add_argument("--work", action="append", default=None)
    ap.add_argument("--edu", action="append", default=None)
    ap.add_argument("--interests", action="append", default=None)

    # Misc
    ap.add_argument("--email", default=None)
    ap.add_argument("--username", default=None)
    ap.add_argument("--extra-text", default=None)
    ap.add_argument("--proxy", type=str, default=None)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--max-chars", type=int, default=5000)
    ap.add_argument("--out", default="tokens.json")

    args = ap.parse_args()

    if args.proxy:
        os.environ["HTTP_PROXY"] = args.proxy
        os.environ["HTTPS_PROXY"] = args.proxy
        if args.debug: print(f"[NET] proxy {args.proxy}")

    results: List[Dict] = []
    aggregated_tokens: List[str] = []
    specials_merge = {"domains": [], "emails": [], "hashtags": [], "mentions": [], "years": []}

    if args.full_name:
        results.append(collect_name_only(args.full_name, years=args.years, max_chars=args.max_chars))

    if args.instagram:
        results.append(collect_instagram(
            args.instagram,
            posts=args.ig_posts,
            max_chars=args.max_chars,
            ig_login=args.ig_login,
            ig_pass=args.ig_pass,
            ig_session=args.ig_session,
            ig_cookies=args.ig_cookies,
            proxy=args.proxy,
            debug=args.debug
        ))

    if args.twitter:
        results.append(collect_twitter(args.twitter, limit_tweets=args.twitter_limit, max_chars=args.max_chars))

    if args.facebook_page:
        results.append(collect_facebook_page(args.facebook_page, posts=args.fb_posts, max_chars=args.max_chars))

    # LinkedIn manual fields (если нужны)
    if args.linkedin_bio or args.work or args.edu or args.interests:
        text_parts = []
        if args.linkedin_bio: text_parts.append(args.linkedin_bio)
        if args.work:         text_parts.append(" | ".join(args.work))
        if args.edu:          text_parts.append(" | ".join(args.edu))
        if args.interests:    text_parts.append(" | ".join(args.interests))
        raw = "\n".join(text_parts)
        results.append({
            "platform":"linkedin",
            "mode":"manual",
            "raw": raw[:args.max_chars],
            "specials": extract_specials(raw),
            "tokens": uniq(tokenize(raw)),
            "top_terms": top_terms_from_text(raw, k=40)
        })

    if args.linkedin_url:
        results.append(collect_linkedin_public(
            args.linkedin_url,
            render=args.linkedin_render,
            max_chars=args.max_chars,
            debug=args.debug,
            cookies_path=args.li_cookies,
            extra_wait=args.li_wait,
            headful=args.li_headful,
            dump_html=args.li_dump_html
        ))

    if args.extra_text:
        raw = args.extra_text
        results.append({
            "platform":"extra",
            "raw": raw[:args.max_chars],
            "specials": extract_specials(raw),
            "tokens": uniq(tokenize(raw)),
            "top_terms": top_terms_from_text(raw, k=40)
        })

    if args.username or args.email:
        results.append(collect_discovery(args.username, args.email))

    # агрегирование
    for r in results:
        tokens = r.get("tokens", [])
        aggregated_tokens.extend(tokens)
        sp = r.get("specials", {})
        for k in specials_merge:
            specials_merge[k].extend(sp.get(k, []))

    aggregated_tokens = uniq(aggregated_tokens)
    for k in specials_merge:
        specials_merge[k] = uniq(specials_merge[k])

    roots = []
    for d in specials_merge.get("domains", []):
        ext = tldextract.extract(d)
        root = ".".join(part for part in [ext.domain, ext.suffix] if part)
        if root: roots.append(root.lower())
    roots = uniq(roots)

    output = {
        "meta": {
            "note": "Public data only. LinkedIn uses Playwright + cookies; script visits /details/experience|education|interests and parses JSON-LD.",
            "args": vars(args)
        },
        "aggregated": {
            "tokens": aggregated_tokens,
            "specials": specials_merge,
            "domain_roots": roots
        },
        "by_platform": results
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"[OK] Saved tokens to {args.out}. Total unique tokens: {len(aggregated_tokens)}")
    if args.linkedin_url and args.li_dump_html:
        print(f"[DBG] LinkedIn HTML dump: {args.li_dump_html}")

if __name__ == "__main__":
    main()
