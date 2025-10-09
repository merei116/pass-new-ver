# Social Tokens Collector (minimal OSINT)

Purpose: collect **public** keywords/tokens from social platforms to feed a local password checker (for OSINT-aware risk scoring).

## What it does
- Instagram (public): full name, bio, external URL -> tokens
- Twitter/X (public): bio, location, URL, recent tweets text -> tokens
- Facebook Pages (public): about/description -> tokens
- LinkedIn: **manual input** of headline/bio to respect ToS
- Optional discovery: `sherlock`, `maigret`, `holehe` if installed (best-effort)

It outputs a JSON with:
- aggregated unique tokens (normalized; EN/RU/KZ stopwords removed)
- specials (domains, emails, hashtags, mentions, years)
- per-platform raw snippets (truncated) and tokens

## Install
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# (optional) install sherlock/maigret/holehe as CLI tools
# (optional) for assoc_expander.py install word embedding helpers:
# pip install "gensim>=4.3" "scipy>=1.11,<1.12"
```

## Usage
```bash
python social_tokens_collector.py   --instagram merei_username   --twitter merei_handle   --facebook-page SomePublicPage   --linkedin-bio "Secure Software Engineering | Astana IT | 2024"   --email merei@example.com   --username merei   --out tokens.json
```

Privacy & Ethics:
- Only PUBLIC data are accessed.
- LinkedIn is passed manually (no automated scraping).
- Do not store passwords in logs; keep everything local.
