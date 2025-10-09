#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Neural Associations Expander:
- Для каждого токена из твоего tokens.json находит ассоциации через нейросетевые эмбеддинги.
- Поддерживает:
    * fastText Facebook .bin (с подсловами) — gensim.fasttext.load_facebook_vectors
    * word2vec/fastText .vec/.bin (word2vec format) — KeyedVectors.load_word2vec_format

Пример:
  python neuro_assoc_expander.py --in tokens.json --out expanded.json --topn 12 ^
      --emb ru=C:\models\cc.ru.300.bin --emb en=C:\models\cc.en.300.bin --emb kk=C:\models\cc.kk.300.bin

Можно указать хоть один emb, можно несколько. Язык определяется по скрипту слова (кириллица→ru/kk приоритет ru, латиница→en).
Если подходящей языковой модели нет — скрипт всё равно попытается искать в первой доступной модели.
"""

import argparse, json, os, re, sys
from typing import Dict, List, Optional, Tuple
import numpy as np

# ---------------- utils ----------------

def normalize(s: str) -> str:
    return (s or "").strip().lower()

CYR_RE = re.compile(r"[а-яёқғүұіөһңцэїй]", re.I)   # примесь казахских букв
LAT_RE = re.compile(r"[a-z]", re.I)

EN_STOP = {"the","and","for","you","your","with","from","this","that","are","was","were","have","has","had",
           "not","but","all","any","can","will","just","about","more","over","into","our","their","they","them",
           "who","what","when","where","why","how","also","via","http","https","com","www"}
RU_STOP = {"и","в","во","не","что","он","на","я","с","со","как","а","то","все","она","так","его","но","да","ты",
           "к","у","же","вы","за","бы","по","только","ее","мне","есть","если","или","из","ему","мы","меня","был",
           "для","тебя","их","чтобы","же","когда","до","ни","ли","при","ну","уж","вам","там","это","эта","этот",
           "эти","ничего"}
KZ_STOP = {"және","мен","сен","ол","біз","сіз","анау","мынау","сол","бар","жоқ","болды","болса","үшін","ғана",
           "тағы","бәрі","осы","ана","мына"}

# >>> PATCH: транслит-детектор и конвертер (латиница -> кириллица для RU)
RUS_PATTERNS = [
    "ya","yu","yo","ye","yi","iy","shch","sch","zh","kh","ch","sh","ts","ya","yu","yo",
]
def looks_like_ru_translit(w: str) -> bool:
    w = normalize(w)
    if not LAT_RE.search(w):  # не латиница
        return False
    # эвристики: рус. диграфы + гласные/согласные как в RU
    if any(p in w for p in RUS_PATTERNS):
        return True
    # много гласных по-русски: a,e,i,o,u,y встречаются, но слово не похоже на английское
    vowels = sum(1 for c in w if c in "aeiouy")
    return (3 <= len(w) <= 20) and vowels >= 1 and not re.search(r"^[a-z]+ed$|ing$|tion$|able$", w)

# минимальный транслитер (GOST-like, упрощённо)
TRANS_MAP = [
    ("shch","щ"), ("sch","щ"),
    ("yo","ё"), ("zh","ж"), ("kh","х"), ("ts","ц"),
    ("ch","ч"), ("sh","ш"),
    ("yu","ю"), ("ya","я"),
    ("ye","е"), ("yi","и"), ("iy","ий"),  # мягкие эвристики
]
SINGLE_MAP = {
    "a":"а","b":"б","v":"в","g":"г","d":"д","e":"е","z":"з","i":"и","y":"ы","k":"к","l":"л",
    "m":"м","n":"н","o":"о","p":"п","r":"р","s":"с","t":"т","u":"у","f":"ф","h":"х",
    "c":"к","j":"й","q":"к","w":"в","x":"кс",
}
def latin_ru_translit_to_cyr(w: str) -> str:
    s = normalize(w)
    # сначала диграфы
    for a,b in TRANS_MAP:
        s = s.replace(a, b)
    # одиночные буквы
    out = []
    for ch in s:
        out.append(SINGLE_MAP.get(ch, ch))
    return "".join(out)


def keep_token(w: str) -> bool:
    w = normalize(w)
    if len(w) < 3: return False
    if w in EN_STOP or w in RU_STOP or w in KZ_STOP: return False
    if re.search(r"^[@#]", w): return False
    if re.search(r"^\d+$", w): return False
    if is_garbage(w): return False
    return True

# >>> PATCH: фильтрация мусорных кандидатов
def is_garbage(term: str) -> bool:
    t = normalize(term)
    if len(t) < 2 or len(t) > 32:
        return True
    if re.search(r"\s{2,}", t):
        return True
    if re.search(r"[\"'`]", t):  # кавычки часто создают мусор
        return True
    if re.search(r"\d{3,}", t):  # длинные числа/часы/даты
        return True
    if re.search(r"https?://|www\.", t):
        return True
    return False


def detect_lang(token: str) -> str:
    w = normalize(token)
    if CYR_RE.search(w):
        # грубая эвристика: если много специфичных казахских букв — kk
        if re.search(r"[қғүұіөһң]", w): return "kk"
        return "ru"
    if LAT_RE.search(w): return "en"
    return "en"

# ---------------- models ----------------

class AnyVectors:
    """
    Обёртка, которая:
    - пытается загрузить facebook fastText .bin (с подсловами)
    - иначе грузит word2vec/fastText в формате .vec/.bin
    """
    def __init__(self, path: str):
        self.path = path
        self.model = None
        self.kind  = None
        self.dim   = None
        self._load()

    def _load(self):
        try:
            from gensim.models import KeyedVectors, FastText
            from gensim.models.fasttext import load_facebook_vectors
        except ImportError as exc:
            raise RuntimeError(
                "gensim is required to load embeddings. "
                "Install optional dependencies with: "
                "pip install \"gensim>=4.3\" \"scipy>=1.11,<1.12\""
            ) from exc
        p = self.path
        # 1) пробуем facebook fastText .bin (лучший вариант)
        try:
            if p.endswith(".bin"):
                self.model = load_facebook_vectors(p)  # FastTextKeyedVectors
                self.kind = "fasttext_fb"
                self.dim = self.model.vector_size
                return
        except Exception:
            pass
        # 2) пробуем word2vec-format (vec/bin)
        try:
            binary = p.endswith(".bin")
            self.model = KeyedVectors.load_word2vec_format(p, binary=binary)
            self.kind = "w2v"
            self.dim = self.model.vector_size
            return
        except Exception as e:
            raise RuntimeError(f"Cannot load embeddings: {p} ({e})")

    def has_vector(self, word: str) -> bool:
        try:
            _ = self.get_vector(word)
            return True
        except Exception:
            return False

    def get_vector(self, word: str) -> np.ndarray:
        if self.kind == "fasttext_fb":
            return self.model.get_vector(word)
        # KeyedVectors: OOV — ошибка
        return self.model.get_vector(word)

    def most_similar(self, word: str, topn: int = 10) -> List[Tuple[str, float]]:
        try:
            sims = self.model.most_similar(word, topn=topn)
            return [(w, float(s)) for w, s in sims]
        except Exception:
            # вручную считаем соседей для fastText с подсловами можно по словарю,
            # но это медленно. Попытаемся через встроенное, если нет — пусто.
            return []

# ---------------- load multiple langs ----------------

def load_lang_models(emb_args: List[str]) -> Dict[str, AnyVectors]:
    """
    emb_args примеры:
      ["ru=C:\\models\\cc.ru.300.bin", "en=C:\\models\\cc.en.300.bin", "kk=D:\\cc.kk.300.bin"]
      или просто ["C:\\models\\cc.ru.300.bin"] -> будет модель без явного языка (ключ 'default')
    """
    out: Dict[str, AnyVectors] = {}
    if not emb_args:
        return out
    for spec in emb_args:
        if "=" in spec:
            lang, path = spec.split("=", 1)
            lang = lang.strip().lower()
            path = path.strip().strip('"').strip("'")
            out[lang] = AnyVectors(path)
        else:
            path = spec.strip().strip('"').strip("'")
            out["default"] = AnyVectors(path)
    return out

def pick_model_for_token(models: Dict[str, AnyVectors], token: str) -> Optional[AnyVectors]:
    if not models: return None
    lang = detect_lang(token)
    if lang in models: return models[lang]
    if "default" in models: return models["default"]
    # иначе берём первую попавшуюся
    return next(iter(models.values()))

# ---------------- read tokens.json ----------------

def collect_tokens(data: Dict, platform: Optional[str], include_hashtags=True) -> List[str]:
    pool: List[str] = []
    agg = (data.get("aggregated") or {}).get("tokens") or []
    pool.extend(agg)
    for blk in data.get("by_platform", []):
        if (platform is None) or (blk.get("platform") == platform):
            pool.extend(blk.get("tokens") or [])
            if include_hashtags:
                for h in (blk.get("specials") or {}).get("hashtags", []):
                    pool.append(h.lstrip("#"))
    # normalize + dedup + stop
    seen = set(); out = []
    for t in pool:
        t = normalize(t)
        if keep_token(t) and t not in seen:
            seen.add(t); out.append(t)
    return out

# ---------------- expand via neural model ----------------

def neural_expand_one(token: str, model: AnyVectors, topn: int, models_all: Dict[str, AnyVectors]) -> List[Dict]:
    """Возвращает [{term, source:'neural', score}, ...] + fallback для рус. транслита."""
    res: List[Dict] = []

    def push(sims, source_tag="neural"):
        for w, s in sims:
            w2 = normalize(w)
            if keep_token(w2) and not is_garbage(w2):
                res.append({"term": w2, "source": source_tag, "score": round(float(s), 4)})

    # 1) прямой поиск в выбранной модели
    sims = model.most_similar(token, topn=topn)
    push(sims, "neural")

    # 2) fallback: если слово латиницей, но похоже на RU транслит — конвертируем и ищем в ru-модели
    if looks_like_ru_translit(token) and "ru" in models_all:
        ru_tok = latin_ru_translit_to_cyr(token)
        ru_model = models_all["ru"]
        sims_ru = ru_model.most_similar(ru_tok, topn=topn)
        # помечаем как translit_ru
        for w, s in sims_ru:
            w2 = normalize(w)
            if keep_token(w2) and not is_garbage(w2):
                res.append({"term": w2, "source": "neural_translit_ru", "score": round(float(s), 4)})

    # Убираем дубликаты, сортируем по score
    seen = set(); out = []
    for item in sorted(res, key=lambda x: x["score"], reverse=True):
        t = item["term"]
        if t in seen: continue
        seen.add(t); out.append(item)
        if len(out) >= topn: break
    return out

def neural_expand_all(tokens: List[str], models: Dict[str, AnyVectors], topn: int) -> Dict[str, List[Dict]]:
    out: Dict[str, List[Dict]] = {}
    for w in tokens:
        mdl = pick_model_for_token(models, w)
        if mdl is None:
            out[w] = []
            continue
        out[w] = neural_expand_one(w, mdl, topn=topn, models_all=models)
    return out

# ---------------- CLI ----------------

def main():
    ap = argparse.ArgumentParser(description="Neural (embedding-based) associations for ALL tokens in tokens.json")
    ap.add_argument("--in", dest="in_path", required=True, help="input tokens.json")
    ap.add_argument("--out", dest="out_path", required=True, help="output expanded.json")
    ap.add_argument("--platform", default=None, help="filter platform (instagram/linkedin/...)")
    ap.add_argument("--topn", type=int, default=10, help="associations per token")
    ap.add_argument(
        "--emb", action="append", default=[],
        help="embedding spec(s). Examples: ru=C:\\models\\cc.ru.300.bin  en=C:\\models\\cc.en.300.bin  kk=C:\\models\\cc.kk.300.bin  or single path"
    )
    args = ap.parse_args()

    # load tokens
    with open(args.in_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    tokens = collect_tokens(data, platform=args.platform, include_hashtags=True)
    print(f"[INFO] tokens: {len(tokens)} (platform={args.platform or 'ALL'})")

    # load models
    models = load_lang_models(args.emb)
    if not models:
        print("[ERR] no embeddings provided. Use --emb path or --emb ru=... etc.")
        sys.exit(2)
    for k, m in models.items():
        print(f"[INFO] model[{k}] loaded: {m.kind} dim={m.dim} from {m.path}")

    # expand
    expansions = neural_expand_all(tokens, models, topn=args.topn)

    out = {
        "meta": {
            "source": os.path.abspath(args.in_path),
            "platform_filter": args.platform,
            "topn": args.topn,
            "embeddings": {k: v.path for k,v in models.items()}
        },
        "tokens": tokens,
        "expansions": expansions
    }
    with open(args.out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[OK] wrote {args.out_path} (expanded {len(tokens)} tokens)")

if __name__ == "__main__":
    main()
