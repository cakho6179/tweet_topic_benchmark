"""Add-on Example 2: Twitter Text Cleaner & BERT-Compatible Normalizer."""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, List

from tweet_topic.core.registry import register_preprocessor

_CASE_BOUNDARY = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")

# Pure ASCII Unicode-escape map converting common Twitter symbols/emojis to BERT English words
# so bert-base-uncased WordPiece does not collapse topical cues into [UNK].
EMOJI_TOPIC_MAP: Dict[str, str] = {
    # Sports & fitness
    "\u26bd": " soccer ",
    "\u26be": " baseball ",
    "\u26f3": " golf ",
    "\U0001f3c6": " trophy ",
    "\U0001f3c0": " basketball ",
    "\U0001f3c8": " football ",
    "\U0001f3be": " tennis ",
    "\U0001f3c5": " medal ",
    "\U0001f947": " gold medal ",
    "\U0001f4aa": " fitness health ",
    "\U0001f3cb": " fitness workout ",
    "\U0001f3c3": " running fitness ",
    # Music & entertainment
    "\u266a": " music ",
    "\u266b": " music ",
    "\u266c": " music ",
    "\U0001f3b5": " music ",
    "\U0001f3b6": " music ",
    "\U0001f3a4": " music concert ",
    "\U0001f3b8": " music guitar ",
    "\U0001f3ac": " film video ",
    "\U0001f3a5": " film movie ",
    "\U0001f4fa": " tv video ",
    "\U0001f3ae": " video game ",
    "\U0001f579": " video game ",
    "\u2694": " battle game ",
    # Food, travel, fashion, art
    "\u2615": " coffee food ",
    "\U0001f354": " food dining ",
    "\U0001f355": " pizza food ",
    "\U0001f35c": " food dining ",
    "\U0001f377": " wine dining ",
    "\u2708": " travel airplane ",
    "\u26f5": " travel boat ",
    "\U0001f3d6": " travel beach ",
    "\U0001f30d": " world travel ",
    "\U0001f457": " fashion style ",
    "\U0001f484": " beauty fashion ",
    "\U0001f45f": " fashion sneakers ",
    "\U0001f3a8": " art culture ",
    "\u2728": " style sparkle ",
    # Business, tech, education, news
    "\U0001f4b0": " business finance ",
    "\U0001f4c8": " business market ",
    "\U0001f680": " science technology ",
    "\U0001f4bb": " technology software ",
    "\U0001f4da": " learning education ",
    "\U0001f393": " student education ",
    "\u26a0": " news warning ",
    "\U0001f6a8": " breaking news ",
    # Relationships, family, daily emotion
    "\u2764": " love relationship ",
    "\u2665": " love relationship ",
    "\u2661": " love relationship ",
    "\u2763": " love ",
    "\u270a": " solidarity ",
    "\u270c": " peace victory ",
}

_EMOJI_PATTERN = re.compile("|".join(re.escape(k) for k in sorted(EMOJI_TOPIC_MAP, key=len, reverse=True)))


def _split_hashtag(tag: str) -> str:
    """'#ClimateChange' -> '#Climate Change'; '#NBAFinals' -> '#NBA Finals'; '#covid19' stays as is."""
    return "#" + _CASE_BOUNDARY.sub(" ", tag[1:])


@register_preprocessor("tweet_text_cleaner")
class TweetTextCleaner:
    """Cleans social media masks and normalizes hashtags/emojis for Transformer tokenizers."""

    def __init__(self, config=None):
        self.config = config or {}
        self.verbalize_emojis = bool(self.config.get("verbalize_emojis", True))

    def transform(self, texts: List[str]) -> List[str]:
        cleaned = []
        for text in texts:
            t = unicodedata.normalize("NFC", str(text))
            # 1. Strip invisible variation selectors and zero-width joiners first
            t = t.replace("\ufe0f", "").replace("\u200d", "")
            # 2. Normalize Cardiff anonymous user masks and named entity mentions
            t = t.replace("{{USERNAME}}", "@user")
            t = re.sub(r"\{@(.*?)@\}", r"@ \1", t)
            # 3. Normalize URL mask into natural BERT WordPiece tokens
            t = t.replace("{{URL}}", "http link")
            # 4. Verbalize topical emojis so WordPiece does not map them to [UNK]
            if self.verbalize_emojis:
                t = _EMOJI_PATTERN.sub(lambda m: EMOJI_TOPIC_MAP[m.group(0)], t)
            # 5. Unpack camelCase / PascalCase hashtags at case boundaries
            t = re.sub(r"#\w+", lambda m: _split_hashtag(m.group(0)), t)
            # 6. Normalize smart quotes/dashes and collapse repeated punctuation/spaces
            t = t.replace("\u2019", "'").replace("\u2018", "'")
            t = t.replace("\u201c", '"').replace("\u201d", '"')
            t = t.replace("\u2014", " - ").replace("\u2013", " - ")
            t = re.sub(r"([!?.]){2,}", r"\1", t)
            t = re.sub(r"\s+", " ", t).strip()
            cleaned.append(t)
        return cleaned


EMOJI_TOPIC_MAP_V2: Dict[str, str] = {
    **EMOJI_TOPIC_MAP,
    # Neutralize heart overexpression so casual likes do not trigger FP relationships
    "\u2764": " love ",
    "\u2665": " love ",
    "\u2661": " love ",
    "\u2728": " ",
    # Missing BMP symbols discovered on validation_2020 [UNK] audit
    "\u263a": " happy ",
    "\u2639": " sad ",
    "\u2753": " ? ",
    "\u2754": " ? ",
    "\u2744": " winter ",
    "\u2746": " winter ",
    "\u260e": " phone ",
    "\u261d": " ",
    "\u2714": " ",
    "\u2705": " ",
}

_EMOJI_KEYS_V2 = sorted(EMOJI_TOPIC_MAP_V2, key=len, reverse=True)
_EMOJI_DEDUP_V2 = re.compile("(" + "|".join(re.escape(k) for k in _EMOJI_KEYS_V2) + r")(?:\s*\1)+")
_EMOJI_PATTERN_V2 = re.compile("|".join(re.escape(k) for k in _EMOJI_KEYS_V2))
_RESIDUAL_SYMBOLS_RE = re.compile(r"[\u2190-\u21FF\u25A0-\u27BF\u2900-\u297F\u2B00-\u2BFF]+")


@register_preprocessor("tweet_text_cleaner_v2")
class TweetTextCleanerV2:
    """Validation-driven v2 normalizer eliminating WordPiece [UNK] tokens & heart bias."""

    def __init__(self, config=None):
        self.config = config or {}
        self.verbalize_emojis = bool(self.config.get("verbalize_emojis", True))

    def transform(self, texts: List[str]) -> List[str]:
        cleaned = []
        for text in texts:
            t = unicodedata.normalize("NFKC", str(text))
            for ch in ("\ufe0f", "\u200d", "\u200b", "\u200c", "\u20e3", "\ufeff", "\ufffd"):
                t = t.replace(ch, "")
            t = t.replace("\u13a9", "A")
            t = t.replace("{{USERNAME}}", "@user")
            t = re.sub(r"\{@(.*?)@\}", r"@ \1", t)
            t = t.replace("{{URL}}", "http link")
            for src, dst in (
                ("\u2019", "'"), ("\u2018", "'"),
                ("\u201c", '"'), ("\u201d", '"'),
                ("\u275d", '"'), ("\u275e", '"'),
                ("\u00ab", '"'), ("\u00bb", '"'),
                ("\u2014", " - "), ("\u2013", " - "),
                ("\u2026", "..."), ("\u2022", " "),
            ):
                t = t.replace(src, dst)
            if self.verbalize_emojis:
                t = _EMOJI_DEDUP_V2.sub(r"\1", t)
                t = _EMOJI_PATTERN_V2.sub(lambda m: EMOJI_TOPIC_MAP_V2[m.group(0)], t)
            t = _RESIDUAL_SYMBOLS_RE.sub(" ", t)
            t = "".join(" " if unicodedata.category(ch) == "So" else ch for ch in t)
            t = re.sub(r"#\w+", lambda m: _split_hashtag(m.group(0)), t)
            t = re.sub(r"([!?.]){2,}", r"\1", t)
            t = re.sub(r"\s+", " ", t).strip()
            cleaned.append(t)
        return cleaned


def _normalize_social_text(text: str, user_token: str, url_token: str) -> str:
    """Normalizes Twitter placeholders, entities, camelCase hashtags, and punctuation while keeping emojis intact."""
    t = unicodedata.normalize("NFC", str(text))
    t = t.replace("\ufe0f", "").replace("\u200d", "")
    t = t.replace("{{USERNAME}}", user_token)
    t = re.sub(r"\{@(.*?)@\}", r"@ \1", t)
    t = t.replace("{{URL}}", url_token)
    t = re.sub(r"#\w+", lambda m: _split_hashtag(m.group(0)), t)
    t = t.replace("\u2019", "'").replace("\u2018", "'")
    t = t.replace("\u201c", '"').replace("\u201d", '"')
    t = t.replace("\u2014", " - ").replace("\u2013", " - ")
    t = re.sub(r"([!?.]){2,}", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()


@register_preprocessor("twitter_roberta_cleaner")
class TwitterRobertaCleaner:
    """Preprocessor matching CardiffNLP Twitter-RoBERTa conventions (@user, http) with native BPE emojis."""

    def __init__(self, config=None):
        self.config = config or {}

    def transform(self, texts: List[str]) -> List[str]:
        return [_normalize_social_text(t, user_token="@user", url_token="http") for t in texts]


@register_preprocessor("bertweet_cleaner")
class BERTweetCleaner:
    """Preprocessor matching VinAI BERTweet conventions (@USER, HTTPURL) with native BPE emojis."""

    def __init__(self, config=None):
        self.config = config or {}

    def transform(self, texts: List[str]) -> List[str]:
        return [_normalize_social_text(t, user_token="@USER", url_token="HTTPURL") for t in texts]


_SEGMENT_LEXICON = frozenset({
    "a", "an", "and", "in", "on", "of", "the", "to", "for", "with", "by", "at", "my", "our", "your",
    "is", "it", "be", "go", "get", "make", "take", "see", "look", "feel", "keep", "stop", "save",
    "help", "support", "stand", "fight", "van", "gogh", "black", "lives", "matter", "pic", "day",
    "climate", "week", "music", "video", "news", "game", "games", "love", "life", "style", "food",
    "tech", "sport", "sports", "world", "live", "show", "film", "art", "arts", "health", "fitness",
    "travel", "photo", "fashion", "beauty", "school", "student", "business", "star", "fan", "vote",
    "new", "best", "top", "cup", "tour", "night", "time", "good", "big", "real", "free", "home",
    "work", "play", "book", "books", "song", "band", "rock", "pop", "rap", "hip", "hop", "movie",
    "tv", "watch", "stream", "win", "team", "ball", "goal", "run", "fit", "gym", "eat", "cook",
    "chef", "coffee", "trip", "beach", "city", "party", "happy", "fun", "meme", "funny", "cute",
    "cool", "fire", "hot", "super", "mega", "pro", "ultra", "mini", "auto", "bio", "eco", "cyber",
    "crypto", "data", "code", "app", "web", "net", "online", "digital", "social", "media", "viral",
    "trend", "challenge", "giveaway", "podcast", "youtube", "tiktok", "insta", "gram", "twitter",
    "tweet", "blog", "vlog", "daily", "weekly", "today", "tonight", "now", "ever", "all", "one",
    "two", "peace", "justice", "pride", "women", "men", "kids", "family", "mom", "dad", "baby",
    "dog", "cat", "pet", "car", "bike", "house", "garden", "craft", "diy", "knit", "draw", "paint",
    "design", "shop", "sale", "deal", "market", "stock", "money", "covid", "corona", "virus",
    "vaccine", "mask", "trump", "biden", "brexit", "election", "earth", "green", "space", "nasa",
    "mars", "science", "ai", "ml", "vr", "xbox", "ps4", "ps5", "nintendo", "switch", "fifa", "nba",
    "nfl", "mlb", "nhl", "ufc", "wwe", "f1", "premier", "league", "finals", "draft", "trade",
    "season", "episode", "trailer", "netflix", "disney", "marvel", "anime", "manga", "kpop",
    "bts", "exo", "army", "stan", "album", "single", "track", "concert", "festival", "awards",
    "oscars", "grammys", "emmys", "mtv", "snl", "monday", "tuesday", "wednesday", "thursday",
    "friday", "saturday", "sunday", "weekend", "morning", "summer", "winter", "spring", "fall",
    "autumn", "christmas", "halloween", "birthday", "wedding", "anniversary", "motivation",
    "inspiration", "quote", "quotes", "tips", "guide", "review", "recap", "update", "alert",
    "breaking", "official", "exclusive", "special", "edition", "series", "part", "year",
    "culture", "history", "nature", "animal", "animals", "girl", "boy", "self", "care", "mental",
    "mind", "body", "soul", "god", "faith", "gospel", "brand", "hiphop", "popculture", "street",
    "wear", "streetwear", "sneaker", "sneakers", "makeup", "skin", "hair", "workout", "diet",
    "recipe", "recipes", "vegan", "dinner", "lunch", "breakfast", "wine", "beer", "hotel", "flight",
    "road", "mountain", "ocean", "learning", "study", "college", "university", "exam", "teacher",
    "startup", "finance", "investing", "career", "job", "jobs", "politics", "policy", "climatechange",
})

_CONJ_FIXES = [
    (re.compile(r"\b(don|can|won|didn|doesn|isn|aren|wasn|weren|hasn|haven|hadn|couldn|wouldn|shouldn)\s+t\b", re.I), r"\1't"),
    (re.compile(r"\b(it|that|what|who|he|she|there|here|let|where|when|how)\s+s\b", re.I), r"\1's"),
    (re.compile(r"\b(we|you|they)\s+re\b", re.I), r"\1're"),
    (re.compile(r"\b(i)\s+m\b", re.I), r"\1'm"),
    (re.compile(r"\b(i|you|we|they)\s+(ve|ll|d)\b", re.I), r"\1'\2"),
    (re.compile(r"\b([A-Za-z]{3,})\s+s\b(?=\s+[A-Za-z0-9]|\s*$|[.,!?;:])"), r"\1's"),
]
_EMOJI_STOP = frozenset({"symbol", "sign", "emoji", "selector", "variation", "with", "and", "of", "the", "a"})


def _dp_segment_hashtag(token: str) -> str:
    """Segments long lowercase hashtags using DP over the social/English lexicon."""
    low = token.lower()
    if len(low) < 7 or not low.isalpha():
        return token
    n = len(low)
    dp: List[Any] = [None] * (n + 1)
    dp[0] = (0, [])
    for i in range(n):
        if dp[i] is None:
            continue
        cost, parts = dp[i]
        for j in range(i + 2, n + 1):
            piece = low[i:j]
            if piece in _SEGMENT_LEXICON:
                cand = (cost + 1, parts + [piece])
                if dp[j] is None or cand[0] < dp[j][0]:
                    dp[j] = cand
    if dp[n] is not None and len(dp[n][1]) >= 2:
        return " ".join(dp[n][1])
    return token


def _clean_hashtag_token(tag: str) -> str:
    body = tag.lstrip("#")
    if not body:
        return ""
    # Split camelCase / PascalCase first
    camel = _CASE_BOUNDARY.sub(" ", body)
    parts = [_dp_segment_hashtag(p) if len(p) >= 7 and p.islower() else p for p in camel.split()]
    return " ".join(parts)


def _verbalize_char_universal(ch: str) -> str:
    if ch in EMOJI_TOPIC_MAP:
        return EMOJI_TOPIC_MAP[ch]
    name = unicodedata.name(ch, "").lower().replace("-", " ")
    words = [w for w in name.split() if w not in _EMOJI_STOP]
    return (" " + " ".join(words[:3]) + " ") if words else " "


@register_preprocessor("tweet_error_fix_cleaner")
class TweetErrorFixCleaner:
    """Error-driven cleaner fixing {@Entity@}, contractions, glued/lowercase hashtags, and [UNK] emojis."""

    def __init__(self, config=None):
        self.config = config or {}

    def transform(self, texts: List[str]) -> List[str]:
        cleaned = []
        for text in texts:
            t = unicodedata.normalize("NFC", str(text))
            for ch in ("\ufe0f", "\u200d", "\u200b", "\u200c", "\u20e3", "\ufeff"):
                t = t.replace(ch, "")
            # 1. Remove {@ ... @} pollution cleanly without injecting synthetic '@ '
            t = re.sub(r"\{@(.*?)@\}", r" \1 ", t)
            t = t.replace("{{USERNAME}}", "@user").replace("{{URL}}", "http")
            t = re.sub(r"@\s*([A-Za-z0-9]+)_([A-Za-z0-9_]+)", lambda m: "@user " + m.group(1) + " " + m.group(2).replace("_", " "), t)
            # 2. Smart quotes & dashes
            t = t.replace("\u2019", "'").replace("\u2018", "'")
            t = t.replace("\u201c", '"').replace("\u201d", '"')
            t = t.replace("\u2014", " - ").replace("\u2013", " - ")
            # 3. Restore broken contractions & possessives (don t -> don't, Gorman s -> Gorman's)
            for pat, rep in _CONJ_FIXES:
                t = pat.sub(rep, t)
            # 4. Separate glued hashtags and unpack camelCase / lowercase compound tags
            t = re.sub(r"(?<=\w)#", " #", t)
            t = re.sub(r"#\w+", lambda m: _clean_hashtag_token(m.group(0)), t)
            # 5. Deduplicate repeated symbols/emojis & verbalize universally (0 [UNK])
            out_chars: List[str] = []
            prev_sym = None
            for ch in t:
                is_sym = unicodedata.category(ch) == "So" or ch in EMOJI_TOPIC_MAP or ("\u2600" <= ch <= "\u27bf") or ("\U0001f300" <= ch <= "\U0001faff")
                if is_sym:
                    if ch != prev_sym:
                        out_chars.append(_verbalize_char_universal(ch))
                    prev_sym = ch
                else:
                    prev_sym = None
                    out_chars.append(ch)
            t = "".join(out_chars)
            t = re.sub(r"([!?.]){2,}", r"\1", t)
            cleaned.append(re.sub(r"\s+", " ", t).strip())
        return cleaned


@register_preprocessor("twitter_roberta_error_fix_cleaner")
class TwitterRobertaErrorFixCleaner:
    """Error-driven cleaner for Twitter-RoBERTa: fixes {@Entity@}, contractions, glued/lowercase hashtags while preserving native emojis."""

    def __init__(self, config=None):
        self.config = config or {}

    def transform(self, texts: List[str]) -> List[str]:
        cleaned = []
        for text in texts:
            t = unicodedata.normalize("NFC", str(text))
            for ch in ("\ufe0f", "\u200d", "\u200b", "\u200c", "\u20e3", "\ufeff"):
                t = t.replace(ch, "")
            # 1. Remove {@ ... @} pollution cleanly without injecting synthetic '@ '
            t = re.sub(r"\{@(.*?)@\}", r" \1 ", t)
            t = t.replace("{{USERNAME}}", "@user").replace("{{URL}}", "http")
            t = re.sub(
                r"@\s*([A-Za-z0-9]+)_([A-Za-z0-9_]+)",
                lambda m: "@user " + m.group(1) + " " + m.group(2).replace("_", " "),
                t,
            )
            # 2. Smart quotes & dashes
            t = t.replace("\u2019", "'").replace("\u2018", "'")
            t = t.replace("\u201c", '"').replace("\u201d", '"')
            t = t.replace("\u2014", " - ").replace("\u2013", " - ")
            # 3. Restore broken contractions & possessives (don t -> don't, Gorman s -> Gorman's)
            for pat, rep in _CONJ_FIXES:
                t = pat.sub(rep, t)
            # 4. Separate glued hashtags and unpack camelCase / lowercase compound tags
            t = re.sub(r"(?<=\w)#", " #", t)
            t = re.sub(r"#\w+", lambda m: _clean_hashtag_token(m.group(0)), t)
            # 5. Deduplicate consecutive repeated symbols/emojis while preserving native Twitter-RoBERTa BPE emojis
            out_chars: List[str] = []
            prev_sym = None
            for ch in t:
                is_sym = (
                    unicodedata.category(ch) == "So"
                    or ch in EMOJI_TOPIC_MAP
                    or ("\u2600" <= ch <= "\u27bf")
                    or ("\U0001f300" <= ch <= "\U0001faff")
                )
                if is_sym:
                    if ch != prev_sym:
                        out_chars.append(ch)
                    prev_sym = ch
                else:
                    prev_sym = None
                    out_chars.append(ch)
            t = "".join(out_chars)
            t = re.sub(r"([!?.]){2,}", r"\1", t)
            cleaned.append(re.sub(r"\s+", " ", t).strip())
        return cleaned

