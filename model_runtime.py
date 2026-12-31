"""Standalone runtime for FriendLLMV42 (28.90M parameters).

Provides the exact PyTorch architecture matching friend_llm_28m_final_fp16.pt,
PrunedSpokenTokenizer, ConversationMemory, and FriendChatSession with
neutral-bond emotion probing and Best-of-N reranking.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

DEFAULT_CHECKPOINT_PATH = Path(__file__).resolve().parent / "friend_llm_28m_final_fp16.pt"

BOT_NAME = "FriendLLM"
BOT_DEVELOPER = "Ashish Choudhary"

VALID_GENDERS = ("male", "female", "any")
VALID_GAPS = ("now", "mins", "hrs", "days")

_RE_REPEAT_LETTERS = re.compile(r"([A-Za-z])\1{2,}")
_RE_ALLCAPS_WORDS = re.compile(r"\b[A-Z]{2,}\b")
_RE_SPACES = re.compile(r"\s+")
_RE_WORDS = re.compile(r"[a-zA-Z0-9'\u0900-\u097F]+")
_RE_DEVANAGARI = re.compile(r"[\u0900-\u097F]")

_RE_MALE_FORBIDDEN = [
    re.compile(
        r"\b(?:rahi|gayi|sakti|karti|jaati|jati|rehti|rahti|hoti|lagti|banti|"
        r"milti|sochti|samajhti|jaanti|sunti|dekhti|puchti|bhejti|padhti|soti|khati|aati)"
        r"\s+(?:hoon|hun|hu)\b"
    ),
    re.compile(r"\b(?!fungi\b)[a-z]+(?:ungi|oongi)\b"),
    re.compile(r"\b(?:main|mai|mein)\b[^.!?,;\n]{0,45}\b(?:akeli|thi)\b"),
    re.compile(r"\b(?:akeli|thaki|pareshan)\s+(?:hoon|hun|hu)\b"),
]

_RE_FEMALE_FORBIDDEN = [
    re.compile(
        r"\b(?:raha|gaya|sakta|karta|jaata|jata|rehta|rahta|hota|lagta|banta|"
        r"milta|sochta|samajhta|jaanta|sunta|dekhta|puchta|bhejta|padhta|sota|khata|aata)"
        r"\s+(?:hoon|hun|hu)\b"
    ),
    re.compile(r"\b[a-z]+(?:unga|oonga)\b"),
    re.compile(r"\b(?:main|mai|mein)\b[^.!?,;\n]{0,45}\b(?:akela|tha)\b"),
    re.compile(r"\b(?:akela|thaka)\s+(?:hoon|hun|hu)\b"),
]

_CHEERY_PATTERNS = [
    re.compile(r"\b(?:haha+|hehe+|hihi+|lol+|lmao+|lmfao+|rofl+|yay+|woohoo+|yesss+|yey+)\b"),
    re.compile(r"\b(?:congrats|congratulations|awesome|amazing|fantastic|wonderful|brilliant|woo)\b"),
    re.compile(r"\b(?:happy for you|glad to hear|so proud of you|party time|love that for you)\b"),
    re.compile(r"\b(?:maza aa gaya|maja aa gaya|badiya hai|badhiya hai|kya baat hai|bahut accha hua)\b"),
    re.compile(r"[\U0001F604\U0001F601\U0001F606\U0001F602\U0001F923\U0001F973\U0001F389\U0001F38A\U0001F929]"),
]

_SAD_WORRIED_PATTERNS = [
    re.compile(r"\b(?:oh no|oh god|oh dear|sorry to hear|so sorry|i'm sorry|im sorry)\b"),
    re.compile(r"\b(?:is everything okay|is everything alright|are you okay|you okay\??|u okay\??)\b"),
    re.compile(r"\b(?:failed|failure|that sucks|sounds rough|sounds tough|heartbreaking|awful|terrible)\b"),
    re.compile(r"\b(?:don't be sad|dont be sad|here for you|stay strong|hang in there)\b"),
    re.compile(r"\b(?:kya hua yaar|kyu sad|kyun sad|dukhi|afsos|bura laga|pareshan mat)\b"),
    re.compile(r"[\U0001F622\U0001F62D\U0001F494\U0001F614\U0001F61E\U0001F61F\U0001F97A\U0001F629\U0001F62B]"),
]

_DRAMA_NOUN_RE = re.compile(
    r"\b(?:ex|ex-girlfriend|ex-boyfriend|breakup|broke up|divorce|divorced|"
    r"died|dead|death|funeral|passed away|cancer|hospital|icu|surgery|accident|"
    r"suicide|suicidal|kill myself|killed|murder|cheated|cheating|affair|"
    r"arrested|jail|prison|police|court|lawsuit|fired|laid off|homeless|"
    r"bankrupt|pregnant|pregnancy|miscarriage|abuse|abused|assault|trauma)\b"
)

_RE_USER_GOODBYE = re.compile(
    r"\b(?:bye+|goodbye|good\s*night|gn|ttyl|see\s+you|cya|later|chalta|chalti|baad\s+mein\s+baat|baad\s+me\s+baat)\b"
)

_RE_BOT_FAREWELL = re.compile(
    r"\b(?:milte\s+hain|milte\s+hai|milunga|milungi|bye+|catch\s+you\s+later|"
    r"talk\s+soon|take\s+care|good\s*night|good\s+weekend|see\s+you\s+around|"
    r"see\s+you\s+later|see\s+you|goodbye|ttyl|baad\s+mein\s+baat)\b"
)

_RE_GREETING = re.compile(
    r"^(?:hi+|hey+|hello+|yo+|sup|hlo|namaste|good\s+(?:morning|afternoon|evening)|hola|heya)[!.?,\s]*$"
)

# Neutral 1-word inputs that should inherit the previous user turn's language.
_NEUTRAL_SINGLE_WORDS = frozenset(
    {
        "haha", "hahaha", "hehe", "lol", "lmao", "rofl", "bro", "ok", "okay", "k", "kk",
        "hmm", "hm", "hmmm", "oh", "ah", "uh", "wow", "nice", "cool", "true", "same",
        "yup", "yep", "yeah", "ya", "nah", "nope", "bruh", "dude", "fine", "good",
    }
)

STRONG_HINGLISH_MARKERS = frozenset(
    {
        "yaar", "bhai", "arre", "behen", "kya", "hai", "nahi", "nhi",
        "mera", "tera", "mene", "maine", "kardi", "kardiya", "karli",
        "bata", "batao", "raha", "rahi", "hoon", "yaad", "bhul", "bhool",
        "toh", "aaj", "bahut", "kaise", "kaisi", "pehle", "lekar",
        "kuch", "abhi", "kal", "shaam", "kaam", "gaya", "gayi",
        "bol", "rahe", "chalo", "chal", "karo", "karna", "achha",
        "accha", "bilkul", "tumhe", "aapko", "tumhara", "aapka", "kisne",
    }
)

# Ambiguous English words (me, hi, do, to, the, man, sun, log) are intentionally excluded.
_HINGLISH_MARKERS = frozenset(
    {
        "yaar", "yr", "bhai", "behen", "kya", "hai", "hain", "hoon", "hun", "hu", "ho",
        "tha", "thi", "kar", "karo", "karna", "karne", "karke", "kardi", "kardiya", "karli", "kiya",
        "karta", "karti", "karte", "raha", "rahi", "rahe", "rehta", "rehti",
        "tu", "tum", "tumhe", "tumhara", "aap", "aapko", "aapka", "tujhe", "mujhe", "mereko", "tereko", "hum",
        "mai", "mein", "mene", "maine", "mera", "meri", "mere", "tera", "teri", "tere",
        "apna", "apni", "apne", "aaj", "kal", "abhi", "bahut", "bohot",
        "boht", "bht", "bhi", "nahi", "nahin", "nhi", "nai", "haan", "han",
        "mat", "kyu", "kyun", "jya", "kaise", "kaisa", "kaisi", "kahan", "kab",
        "kaun", "kon", "kisne", "banaya", "kitna", "kitni", "kitne", "accha", "achha", "achcha", "bura",
        "bakwaas", "bakwas", "din", "raat", "subah", "shaam", "ghar", "kaam",
        "dost", "baat", "bilkul", "thoda", "thodi", "zyada", "jyada", "sab",
        "kuch", "kuchh", "aur", "lekin", "magar", "toh", "bata", "batao",
        "chal", "chalo", "chalta", "chalti", "suno", "dekh", "dekho",
        "gaya", "gayi", "gaye", "hua", "hui", "huye", "hoga", "hogi", "hogaya",
        "laga", "lagi", "lagta", "lagti", "pata", "samajh", "samjha", "samjhi",
        "bola", "boli", "bolna", "naam", "pagal", "gussa", "khush", "udaas",
        "akela", "akeli", "neend", "bhook", "paani", "chai", "pyaar",
        "dimaag", "dimag", "mast", "sahi", "faltu", "pareshan", "thik", "theek",
        "chhod", "chodo", "sakta", "sakti", "sakte", "jaata", "jaati", "jata",
        "jati", "aaya", "aayi", "aaye", "jaao", "jao", "aao", "aaja",
        "milta", "milti", "woh", "yeh", "iska", "uska", "bhej", "bheja", "bhejo",
        "waqt", "thak", "thaka", "thaki", "darr", "rona", "hasna", "hasi",
        "maza", "maja", "badiya", "badhiya", "sirf", "bas", "phir", "fir",
        "pehle", "lekar", "baad", "saath", "sath", "bina", "wajah", "khatam", "shuru",
        "ruk", "ruko", "padh", "padhai", "zindagi", "dil", "dukh", "dukhi",
        "sukoon", "sakoon", "yaad", "rakha", "rakhi", "bhul", "bhool", "bhula", "bhoola",
        "chup", "sach", "jhoot", "jhuth", "pakka", "pakki", "pakke",
        "itna", "itni", "utna", "utni", "jitna", "jitni", "waise", "aise", "jaise",
        "wahan", "yahan", "idhar", "udhar", "andar", "bahar", "upar", "neeche", "paas",
        "arrey", "arre", "arey", "oye", "shukriya", "afsos", "bejaan", "ka", "ki", "ke", "ko",
        "se", "pe", "ne", "banao", "bana", "karunga", "karungi", "jaunga",
        "jaungi", "aunga", "aungi", "dekhna", "sunna", "soch", "sochta",
        "sochti", "jaanta", "jaanti", "lag", "raho", "rahega", "rahegi",
        "hona", "hota", "hoti", "kahi", "kahin", "ab", "jab", "tab", "bol",
        "milte", "milunga", "milungi",
    }
)

# Common tokens excluded from cross-turn decoding repetition penalty.
_COMMON_WORD_STOPSET = frozenset(
    {
        "i", "a", "an", "the", "to", "is", "am", "are", "was", "were", "be", "it",
        "in", "on", "of", "for", "and", "or", "but", "so", "if", "at", "by", "my",
        "me", "you", "your", "u", "ur", "we", "our", "they", "them", "that", "this",
        "with", "from", "just", "very", "not", "no", "yes", "do", "did", "can",
        "will", "what", "how", "why", "who", "when", "all", "too", "out", "up",
        "have", "has", "had", "im", "i'm", "you're", "don't", "it's", "that's",
        "hai", "hain", "hoon", "hun", "hu", "ho", "ka", "ki", "ke", "ko", "se",
        "pe", "ne", "me", "mein", "mai", "tu", "tum", "tera", "teri", "mera",
        "meri", "yaar", "bhai", "bhi", "toh", "kya", "nahi", "nhi", "haan",
        "bas", "ek", "aur", "par", "tha", "thi", "ab", "abhi", "kar", "raha",
        "rahi", "kuch", "sab", "ok", "oh", "hi", "hey",
    }
)

_NAME_STOPWORDS = frozenset(
    {
        "kya", "kyu", "kyun", "jya", "nahi", "nahin", "nhi", "nai", "pata",
        "hai", "hain", "h", "hu", "hoon", "hun", "yaar", "bhai", "bro",
        "tera", "teri", "mera", "meri", "bata", "batao", "yaad", "bhul",
        "bhool", "bhula", "bhoola", "rakha", "rakho", "rakhi", "bhi", "toh",
        "hi", "hello", "hey", "ok", "okay", "haan", "han", "no", "yes", "not",
        "none", "nothing", "what", "who", "why", "how", "idk", "guess",
        "secret", "forget", "forgot", "remember", "tell", "know", "is", "am",
        "are", "me", "you", "your", "my", "the", "a", "an", "and", "or", "ka",
        "ki", "ke", "ko", "se", "pe", "abhi", "aaj", "kal", "phir", "fir",
        "pehle", "lekar", "sirf", "bas", "pagal", "dost", "friend", "good",
        "cool", "fine", "nice", "real", "actually", "just", "called", "name",
        "naam", "he", "she", "it", "there", "here", "doing", "going", "sorry",
        "thanks", "thank", "bye", "gn", "haha", "lol", "hmm", "mood", "off",
        "fail", "gaya", "gayi", "gaye", "bol", "rahe", "raha", "rahi",
    }
)

_RE_NAME_PATTERNS = [
    re.compile(r"\b(?:my\s+name\s+is|my\s+name's|you\s+can\s+call\s+me|call\s+me)\s+([a-zA-Z][a-zA-Z'\-]{1,20})\b"),
    re.compile(r"\bmera\s+naam\s+([a-zA-Z][a-zA-Z'\-]{1,20})\s+(?:hai|h|hu|hoon)\b"),
    re.compile(r"\bmera\s+naam\s+([a-zA-Z][a-zA-Z'\-]{1,20})\b"),
]

_RE_ASK_CREATOR = re.compile(
    r"\b(?:who\s+(?:made|built|created|developed|trained)\s+you|"
    r"who\s+is\s+your\s+(?:creator|developer|maker|author)|"
    r"tumhe\s+kisne\s+banaya|tujhe\s+kisne\s+banaya|aapko\s+kisne\s+banaya|"
    r"kisne\s+banaya|kisne\s+develop\s+kiya|tera\s+developer|tumhara\s+developer)\b"
)

_RE_ASK_IDENTITY = re.compile(
    r"\b(?:who\s+are\s+you|tum\s+kon\s+ho|tum\s+kaun\s+ho|"
    r"tu\s+kon\s+hai|tu\s+kaun\s+hai|aap\s+kon\s+ho|aap\s+kaun\s+ho)\b"
)

_RE_ASK_BOT_NAME = re.compile(
    r"\b(?:what(?:'s|s|\s+is)\s+your\s+name|tell\s+me\s+your\s+name|"
    r"tumhara\s+naam\s+kya|tera\s+naam\s+kya|aapka\s+naam\s+kya|apna\s+naam\s+bata)\b"
)

_RE_ASK_NAME = re.compile(
    r"\b(?:mera\s+naam\s+(?:kya\s+(?:hai|tha|h)|yaad|bhul|bhool|bata)|"
    r"naam\s+(?:bata|bhul|bhool|yaad)|"
    r"what(?:'s|\s+is)\s+my\s+name|do\s+you\s+(?:remember|know)\s+my\s+name)\b"
)

_RE_BOT_ASKED_NAME = re.compile(
    r"(?:kya\s+naam\s+hai|naam\s+kya\s+hai|naam\s+bata|apna\s+naam|what(?:'s|\s+is)\s+your\s+name|what\s+should\s+i\s+call\s+you)"
)


def _bytes_to_unicode() -> Dict[int, str]:
    """Reversible GPT-2/Qwen byte-to-unicode table."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_BYTE_TO_UNICODE = _bytes_to_unicode()
_UNICODE_TO_BYTE = {v: k for k, v in _BYTE_TO_UNICODE.items()}


def select_device(preferred: Optional[str] = None) -> torch.device:
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def clean_text(text: str) -> str:
    if not text:
        return ""
    s = (
        text.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201a", "'")
        .replace("\u201b", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u201e", '"')
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2212", "-")
        .replace("\u2026", "...")
        .replace("\u00a0", " ")
        .replace("\u200b", "")
    )
    s = _RE_ALLCAPS_WORDS.sub(lambda m: m.group(0).lower(), s)
    s = _RE_REPEAT_LETTERS.sub(r"\1\1", s)
    s = _RE_SPACES.sub(" ", s).strip()
    return s


def is_hinglish(text: str) -> bool:
    if not text:
        return False
    if _RE_DEVANAGARI.search(text):
        return True
    words = [w.lower() for w in _RE_WORDS.findall(text)]
    if not words:
        return False
    if any(w in STRONG_HINGLISH_MARKERS for w in words):
        return True
    hits = sum(1 for w in words if w in _HINGLISH_MARKERS)
    return hits >= 2


def is_neutral_single_word(text: str) -> bool:
    words = [w.lower() for w in _RE_WORDS.findall(text)]
    return len(words) == 1 and words[0] in _NEUTRAL_SINGLE_WORDS


def is_goodbye_prompt(text: str) -> bool:
    return bool(_RE_USER_GOODBYE.search(text.lower()))


def is_greeting_or_goodbye(text: str) -> bool:
    low = text.strip().lower()
    return bool(_RE_GREETING.match(low) or _RE_USER_GOODBYE.search(low))


def check_gender_violation(reply: str, gender: str) -> bool:
    if gender not in ("male", "female"):
        return False
    low = reply.lower()
    patterns = _RE_MALE_FORBIDDEN if gender == "male" else _RE_FEMALE_FORBIDDEN
    return any(p.search(low) for p in patterns)


def _has_farewell(reply: str) -> bool:
    return bool(_RE_BOT_FAREWELL.search(reply.lower()))


def _word_list(text: str) -> List[str]:
    return [w.lower() for w in _RE_WORDS.findall(text)]


def _bigrams(words: Sequence[str]) -> set[Tuple[str, str]]:
    return {(words[i], words[i + 1]) for i in range(len(words) - 1)}


def _is_nearly_identical(a: str, b: str) -> bool:
    wa = _word_list(a)
    wb = _word_list(b)
    if not wa or not wb:
        return False
    if wa == wb:
        return True
    sa, sb = set(wa), set(wb)
    jaccard = len(sa & sb) / max(1, len(sa | sb))
    if jaccard >= 0.78 and abs(len(wa) - len(wb)) <= 2:
        return True
    return SequenceMatcher(None, " ".join(wa), " ".join(wb)).ratio() >= 0.84


# ---------------------------------------------------------------------------
# Conversation Memory
# ---------------------------------------------------------------------------

class ConversationMemory:
    """Lightweight name, language-stickiness, and recent-reply state."""

    def __init__(self) -> None:
        self.user_name: Optional[str] = None
        self.last_bot_asked_name: bool = False
        self.last_user_is_hinglish: Optional[bool] = None
        self.recent_bot_replies: List[str] = []

    def reset(self) -> None:
        self.user_name = None
        self.last_bot_asked_name = False
        self.last_user_is_hinglish = None
        self.recent_bot_replies.clear()

    def resolve_user_is_hinglish(self, cleaned_user: str) -> bool:
        if is_neutral_single_word(cleaned_user) and self.last_user_is_hinglish is not None:
            return self.last_user_is_hinglish
        return is_hinglish(cleaned_user)

    def _extract_name_with_source(self, cleaned_user: str) -> Tuple[Optional[str], bool]:
        if self.is_asking_name(cleaned_user):
            return None, False
        low = cleaned_user.lower()
        for pat in _RE_NAME_PATTERNS:
            m = pat.search(low)
            if m:
                cand = m.group(1).strip("'-")
                if cand and cand not in _NAME_STOPWORDS and len(cand) >= 2:
                    return cand.capitalize(), False

        if self.last_bot_asked_name:
            words = _RE_WORDS.findall(cleaned_user)
            if len(words) == 1:
                cand = words[0].lower()
                if cand.isalpha() and 2 <= len(cand) <= 20 and cand not in _NAME_STOPWORDS:
                    return cand.capitalize(), True
        return None, False

    def extract_name(self, cleaned_user: str) -> Optional[str]:
        name, _ = self._extract_name_with_source(cleaned_user)
        return name

    def is_asking_name(self, cleaned_user: str) -> bool:
        return bool(_RE_ASK_NAME.search(cleaned_user.lower()))

    def format_name_ack(self, name: str, hinglish: bool, gender: str) -> str:
        if hinglish:
            if gender == "female":
                return f"accha naam hai {name}, yaad rakhungi. aur bata kya chal raha hai?"
            return f"accha naam hai {name}, yaad rakhunga. aur bata kya chal raha hai?"
        return f"got it, I'll remember {name}. what's going on with you today?"

    def format_name_recall(self, hinglish: bool, gender: str) -> str:
        if self.user_name:
            if hinglish:
                if gender == "female":
                    return f"tera naam {self.user_name} hai yaar, bhooli nahi hoon."
                if gender == "male":
                    return f"tera naam {self.user_name} hai yaar, bhoola nahi hoon."
                return f"tera naam {self.user_name} hai yaar, yaad hai mujhe."
            return f"your name is {self.user_name}."
        if hinglish:
            return "abhi tak tune apna naam nahi bataya yaar, kya naam hai tera?"
        return "you haven't told me your name yet. what should I call you?"

    def check_bot_query(self, cleaned_user: str) -> Optional[Tuple[str, str, bool]]:
        low = cleaned_user.lower()
        if _RE_ASK_CREATOR.search(low):
            user_hi = self.resolve_user_is_hinglish(cleaned_user)
            reply = (
                f"mujhe {BOT_DEVELOPER} ne scratch se banaya aur train kiya hai."
                if user_hi
                else f"I was built and trained from scratch by {BOT_DEVELOPER}."
            )
            return "memory:bot_creator", reply, user_hi
        if _RE_ASK_IDENTITY.search(low):
            user_hi = self.resolve_user_is_hinglish(cleaned_user)
            reply = (
                f"main {BOT_NAME} hoon, ek 28.89M-parameter conversational model jise {BOT_DEVELOPER} ne scratch se banaya hai."
                if user_hi
                else f"I'm {BOT_NAME}, a 28.89M-parameter conversational model built from scratch by {BOT_DEVELOPER}."
            )
            return "memory:bot_identity", reply, user_hi
        if _RE_ASK_BOT_NAME.search(low):
            user_hi = self.resolve_user_is_hinglish(cleaned_user)
            reply = f"mera naam {BOT_NAME} hai." if user_hi else f"My name is {BOT_NAME}."
            return "memory:bot_name", reply, user_hi
        return None

    def observe_user(self, cleaned_user: str) -> Tuple[Optional[str], bool, bool]:
        prev_hi = self.last_user_is_hinglish
        # Check ASK_NAME_RE before NAME_PATTERNS so questions cannot overwrite stored name.
        asking = self.is_asking_name(cleaned_user)
        if asking:
            user_hi = self.resolve_user_is_hinglish(cleaned_user)
            self.last_user_is_hinglish = user_hi
            return None, True, user_hi

        extracted, from_one_word_reply = self._extract_name_with_source(cleaned_user)
        if from_one_word_reply and prev_hi is not None:
            user_hi = prev_hi
        else:
            user_hi = self.resolve_user_is_hinglish(cleaned_user)
        if extracted:
            self.user_name = extracted
        self.last_user_is_hinglish = user_hi
        return extracted, False, user_hi

    def observe_bot(self, reply: str) -> None:
        if not reply:
            return
        self.recent_bot_replies.append(reply)
        if len(self.recent_bot_replies) > 3:
            self.recent_bot_replies = self.recent_bot_replies[-3:]
        self.last_bot_asked_name = bool(_RE_BOT_ASKED_NAME.search(reply.lower()))


# ---------------------------------------------------------------------------
# Model Architecture (FriendLLMV42)
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms).to(x.dtype) * self.weight


def _apply_interleaved_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # Interleaved RoPE rotates adjacent (2i, 2i+1) feature pairs in float32.
    orig_dtype = x.dtype
    xf = x.float()
    x_even = xf[..., 0::2]
    x_odd = xf[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2).to(orig_dtype)


class GQAAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        assert n_heads % n_kv_heads == 0
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.head_dim = d_model // n_heads

        self.wq = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, _ = x.shape

        q = self.wq(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = _apply_interleaved_rope(q, cos, sin)
        k = _apply_interleaved_rope(k, cos, sin)

        if past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)
        new_kv = (k, v)

        if self.n_rep > 1:
            k_attn = k.repeat_interleave(self.n_rep, dim=1)
            v_attn = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_attn, v_attn = k, v

        is_causal = past_kv is None and seq_len > 1
        out = F.scaled_dot_product_attention(q, k_attn, v_attn, is_causal=is_causal)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        return self.wo(out), new_kv


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, ffn_hidden: int):
        super().__init__()
        self.attn_norm = RMSNorm(d_model, eps=1e-6)
        self.attn = GQAAttention(d_model, n_heads, n_kv_heads)
        self.ffn_norm = RMSNorm(d_model, eps=1e-6)
        self.ffn = SwiGLU(d_model, ffn_hidden)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        attn_out, new_kv = self.attn(self.attn_norm(x), cos, sin, past_kv=past_kv)
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, new_kv


class FriendLLMV42(nn.Module):
    def __init__(
        self,
        vocab_size: int = 12288,
        d_model: int = 512,
        n_layers: int = 8,
        n_heads: int = 8,
        n_kv_heads: int = 2,
        ffn_hidden: int = 1408,
        max_seq_len: int = 1024,
        rope_theta: float = 10000.0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.mid_layer = n_layers // 2
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.ffn_hidden = ffn_hidden
        self.max_seq_len = max_seq_len
        self.rope_theta = rope_theta
        self.head_dim = d_model // n_heads

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, n_kv_heads, ffn_hidden) for _ in range(n_layers)]
        )
        self.mid_norm = RMSNorm(d_model, eps=1e-6)
        self.norm = RMSNorm(d_model, eps=1e-6)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        self.aux_emotion_head = nn.Linear(d_model, 34, bias=True)
        self.emo_feedback = nn.Linear(34, 2 * d_model, bias=True)

        inv_freq = 1.0 / (
            rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        # Non-persistent buffers so state_dict keys match the checkpoint strictly.
        self.register_buffer("rope_cos", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("rope_sin", freqs.sin()[None, None, :, :], persistent=False)

    @staticmethod
    def aux_to_emo_vec(aux_raw: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [
                torch.sigmoid(aux_raw[..., :27]),
                torch.tanh(aux_raw[..., 27:28]),
                torch.sigmoid(aux_raw[..., 28:34]),
            ],
            dim=-1,
        )

    def _rope_slice(self, start_pos: int, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        end_pos = start_pos + seq_len
        if end_pos > self.max_seq_len:
            raise ValueError(f"Sequence position {end_pos} exceeds max_seq_len={self.max_seq_len}")
        return (
            self.rope_cos[:, :, start_pos:end_pos, :],
            self.rope_sin[:, :, start_pos:end_pos, :],
        )

    def _apply_mid_film(
        self, x: torch.Tensor, emo_vec: torch.Tensor, film_scale: float = 1.0
    ) -> torch.Tensor:
        if film_scale == 0.0:
            return x
        scale, shift = self.emo_feedback(emo_vec.to(x.dtype)).chunk(2, dim=-1)
        g = 0.25 * float(film_scale)
        return x * (1.0 + g * torch.tanh(scale[:, None, :])) + g * torch.tanh(shift[:, None, :])

    def probe_emotion(
        self, idx: torch.Tensor, token_pos: int = -2
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        _, seq_len = idx.shape
        cos, sin = self._rope_slice(0, seq_len)
        x = self.tok_emb(idx)
        for layer in self.layers[: self.mid_layer]:
            x, _ = layer(x, cos, sin, past_kv=None)
        h_mid = self.mid_norm(x)
        aux_raw = self.aux_emotion_head(h_mid[:, token_pos, :])
        return self.aux_to_emo_vec(aux_raw), aux_raw

    def forward(
        self,
        idx: torch.Tensor,
        fixed_emo_vec: Optional[torch.Tensor] = None,
        film_scale: float = 1.0,
        past_kvs: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        return_aux: bool = False,
        aux_pos: int = -2,
    ):
        _, seq_len = idx.shape
        start_pos = past_kvs[0][0].shape[2] if past_kvs is not None else 0
        cos, sin = self._rope_slice(start_pos, seq_len)

        x = self.tok_emb(idx)
        new_kvs: List[Tuple[torch.Tensor, torch.Tensor]] = []

        for i in range(self.mid_layer):
            layer_past = past_kvs[i] if past_kvs is not None else None
            x, nkv = self.layers[i](x, cos, sin, past_kv=layer_past)
            if use_cache:
                new_kvs.append(nkv)

        aux_raw = None
        if return_aux:
            h_mid = self.mid_norm(x)
            aux_raw = self.aux_emotion_head(h_mid[:, aux_pos, :])

        if fixed_emo_vec is not None and film_scale != 0.0:
            x = self._apply_mid_film(x, fixed_emo_vec, film_scale=film_scale)

        for i in range(self.mid_layer, self.n_layers):
            layer_past = past_kvs[i] if past_kvs is not None else None
            x, nkv = self.layers[i](x, cos, sin, past_kv=layer_past)
            if use_cache:
                new_kvs.append(nkv)

        logits = self.lm_head(self.norm(x))

        if use_cache and return_aux:
            return logits, new_kvs, aux_raw
        if use_cache:
            return logits, new_kvs
        if return_aux:
            return logits, aux_raw
        return logits


# ---------------------------------------------------------------------------
# Pruned Tokenizer
# ---------------------------------------------------------------------------

class PrunedSpokenTokenizer:
    def __init__(self, teacher_id: str, s2t: Sequence[int], special_tokens: Sequence[str]):
        self.teacher_id = teacher_id
        self.base = AutoTokenizer.from_pretrained(teacher_id, use_fast=True)
        self.s2t: List[int] = [int(x) for x in s2t]
        self.vocab_size = len(self.s2t)
        self.t2s: Dict[int, int] = {t: s for s, t in enumerate(self.s2t) if t >= 0}

        self.special_tokens: List[str] = list(special_tokens)
        self.sp2id: Dict[str, int] = {tok: i for i, tok in enumerate(self.special_tokens)}

        self.pad_id = self.sp2id["<pad>"]
        self.bos_id = self.sp2id["<bos>"]
        self.eos_id = self.sp2id["<eos>"]
        self.user_id = self.sp2id["[user]"]
        self.friend_id = self.sp2id["[friend]"]
        self.ctx_start_id = self.sp2id["[ctx]"]
        self.ctx_end_id = self.sp2id["[/ctx]"]

        self.byte2sid: Dict[int, int] = {}
        vocab_dict = self.base.get_vocab()
        for b, u_ch in _BYTE_TO_UNICODE.items():
            tid = vocab_dict.get(u_ch)
            if tid is not None and tid in self.t2s:
                self.byte2sid[b] = self.t2s[tid]

        self.id_to_piece: List[str] = [""] * self.vocab_size
        self.newline_token_ids: set[int] = set()
        self.common_token_ids: set[int] = set()
        n_special = len(self.special_tokens)
        for s_id, t_id in enumerate(self.s2t):
            if s_id < n_special:
                self.id_to_piece[s_id] = self.special_tokens[s_id]
                self.common_token_ids.add(s_id)
                continue
            if t_id < 0:
                continue
            piece = self.base.convert_ids_to_tokens(t_id)
            if piece is None:
                continue
            decoded_piece = self._piece_to_text_lossy(piece)
            self.id_to_piece[s_id] = decoded_piece
            if "\n" in decoded_piece or "\r" in decoded_piece:
                self.newline_token_ids.add(s_id)
            stripped = decoded_piece.strip().lower()
            if not stripped or not any(ch.isalpha() for ch in stripped) or len(stripped) <= 1 or stripped in _COMMON_WORD_STOPSET:
                self.common_token_ids.add(s_id)

        self.newline_token_ids_list: List[int] = sorted(self.newline_token_ids)

    @staticmethod
    def _piece_to_text_lossy(piece: str) -> str:
        raw = bytearray()
        for ch in piece:
            b = _UNICODE_TO_BYTE.get(ch)
            if b is None:
                return piece
            raw.append(b)
        return raw.decode("utf-8", errors="replace")

    @staticmethod
    def _piece_to_bytes(piece: str) -> Optional[bytes]:
        raw = bytearray()
        for ch in piece:
            b = _UNICODE_TO_BYTE.get(ch)
            if b is None:
                return None
            raw.append(b)
        return bytes(raw)

    def _encode_bytes_fallback(self, raw_bytes: bytes) -> List[int]:
        out: List[int] = []
        for b in raw_bytes:
            sid = self.byte2sid.get(b)
            if sid is not None:
                out.append(sid)
        return out

    def _encode_fallback_str(self, piece_text: str) -> List[int]:
        out: List[int] = []
        for ch in piece_text:
            ch_tids = self.base.encode(ch, add_special_tokens=False)
            if ch_tids and all(ct in self.t2s for ct in ch_tids):
                out.extend(self.t2s[ct] for ct in ch_tids)
            else:
                out.extend(self._encode_bytes_fallback(ch.encode("utf-8")))
        return out

    def encode_text(self, text: str) -> List[int]:
        if not text:
            return []
        teacher_ids = self.base.encode(text, add_special_tokens=False)
        out: List[int] = []
        for tid in teacher_ids:
            sid = self.t2s.get(tid)
            if sid is not None:
                out.append(sid)
                continue
            tok_str = self.base.convert_ids_to_tokens(tid)
            raw_bytes = self._piece_to_bytes(tok_str) if tok_str else None
            if raw_bytes is not None:
                try:
                    out.extend(self._encode_fallback_str(raw_bytes.decode("utf-8")))
                except UnicodeDecodeError:
                    # Partial multi-byte UTF-8 piece: emit individual byte tokens directly.
                    out.extend(self._encode_bytes_fallback(raw_bytes))
            else:
                piece = self.base.decode(
                    [tid], skip_special_tokens=False, clean_up_tokenization_spaces=False
                )
                out.extend(self._encode_fallback_str(piece))
        return out

    def decode(self, token_ids: Sequence[int], skip_special: bool = True) -> str:
        parts: List[str] = []
        buf: List[int] = []

        def flush_buf() -> None:
            if buf:
                parts.append(
                    self.base.decode(
                        buf, skip_special_tokens=False, clean_up_tokenization_spaces=False
                    )
                )
                buf.clear()

        n_special = len(self.special_tokens)
        for sid in token_ids:
            sid = int(sid)
            if 0 <= sid < n_special:
                flush_buf()
                if not skip_special:
                    parts.append(self.special_tokens[sid])
            elif 0 <= sid < self.vocab_size:
                tid = self.s2t[sid]
                if tid >= 0:
                    buf.append(tid)
        flush_buf()
        return "".join(parts)

    def gender_id(self, gender: str) -> int:
        if gender not in VALID_GENDERS:
            raise ValueError(f"Invalid gender {gender!r}; expected one of {VALID_GENDERS}")
        return self.sp2id[f"[gender:{gender}]"]

    def bond_id(self, bond: int) -> int:
        return self.sp2id[f"[bond:{max(1, min(5, int(bond)))}]"]

    def gap_id(self, gap: str) -> int:
        if gap not in VALID_GAPS:
            raise ValueError(f"Invalid gap {gap!r}; expected one of {VALID_GAPS}")
        return self.sp2id[f"[gap:{gap}]"]


# ---------------------------------------------------------------------------
# Result Containers & Loader
# ---------------------------------------------------------------------------

@dataclass
class CandidateResult:
    text: str
    token_ids: List[int]
    temperature: float
    mean_logprob: float
    total_score: float
    penalties: Dict[str, float] = field(default_factory=dict)
    stop_reason: str = "max_tokens"


@dataclass
class GenerationResult:
    reply: str
    emotion_vec: List[float]
    affect: Dict[str, float]
    emotions_27: Dict[str, float]
    top_emotions: List[Tuple[str, float]]
    elapsed_sec: float
    generated_tokens: int
    tokens_per_sec: float
    num_candidates: int
    best_candidate: CandidateResult
    candidates: List[CandidateResult]
    prompt_len: int
    device: str
    source: str = "model"
    film_enabled: bool = True


def load_checkpoint_bundle(
    checkpoint_path: str | os.PathLike = DEFAULT_CHECKPOINT_PATH,
    device: Optional[str] = None,
):
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    dev = select_device(device)
    dtype = torch.float16 if dev.type == "cuda" else torch.float32

    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    cfg = dict(ckpt["cfg"])
    model = FriendLLMV42(**cfg)

    state_converted = {k: v.to(dtype=dtype) for k, v in ckpt["model_fp16"].items()}
    load_info = model.load_state_dict(state_converted, strict=True)
    assert model.lm_head.weight.data_ptr() == model.tok_emb.weight.data_ptr(), "Weights untied"

    model.to(dev)
    model.eval()

    tokenizer = PrunedSpokenTokenizer(
        teacher_id=ckpt["teacher_id"],
        s2t=ckpt["s2t"],
        special_tokens=ckpt["special_tokens"],
    )

    meta = {
        "cfg": cfg,
        "format": ckpt.get("format", ""),
        "teacher_id": ckpt["teacher_id"],
        "jsonl_27": list(ckpt["jsonl_27"]),
        "affect_7_names": list(ckpt["affect_7_names"]),
        "metrics": dict(ckpt.get("metrics", {})),
        "load_info": load_info,
        "device": dev,
        "dtype": dtype,
        "checkpoint_path": str(path),
        "param_count": sum(p.numel() for p in model.parameters()),
    }
    return model, tokenizer, meta


# ---------------------------------------------------------------------------
# Stateful Chat Session
# ---------------------------------------------------------------------------

class FriendChatSession:
    def __init__(
        self,
        checkpoint_path: str | os.PathLike = DEFAULT_CHECKPOINT_PATH,
        device: Optional[str] = None,
        gender: str = "male",
        bond: int = 4,
        gap: str = "now",
        best_of_n: Optional[int] = None,
        max_history_turns: int = 3,
        model: Optional[FriendLLMV42] = None,
        tokenizer: Optional[PrunedSpokenTokenizer] = None,
        meta: Optional[dict] = None,
    ):
        if model is None or tokenizer is None or meta is None:
            model, tokenizer, meta = load_checkpoint_bundle(checkpoint_path, device=device)

        self.model = model
        self.tok = tokenizer
        self.meta = meta
        self.device: torch.device = meta["device"]
        self.dtype: torch.dtype = meta["dtype"]
        self.jsonl_27: List[str] = meta["jsonl_27"]
        self.affect_7_names: List[str] = meta["affect_7_names"]

        self.gender: str = gender if gender in VALID_GENDERS else "male"
        self.bond: int = max(1, min(5, int(bond)))
        self.gap: str = gap if gap in VALID_GAPS else "now"
        self.max_history_turns: int = max(0, int(max_history_turns))
        self.default_best_of_n: int = (
            int(best_of_n)
            if best_of_n is not None
            else (8 if self.device.type == "cuda" else 4)
        )

        self.history: List[Tuple[str, str]] = []
        self.memory = ConversationMemory()

        bad_ids = [0, 1] + list(range(3, 128))
        self._base_bad_ids = torch.tensor(bad_ids, dtype=torch.long, device=self.device)
        self._early_bad_ids = torch.tensor(
            sorted(set([self.tok.eos_id] + self.tok.newline_token_ids_list)),
            dtype=torch.long,
            device=self.device,
        )
        self._stop_ids = {self.tok.eos_id, self.tok.user_id, self.tok.friend_id} | set(
            self.tok.newline_token_ids_list
        )

    def reset(self) -> None:
        self.history.clear()
        self.memory.reset()

    def set_settings(
        self,
        gender: Optional[str] = None,
        bond: Optional[int] = None,
        gap: Optional[str] = None,
    ) -> None:
        if gender is not None:
            if gender not in VALID_GENDERS:
                raise ValueError(f"Invalid gender: {gender!r}")
            self.gender = gender
        if bond is not None:
            self.bond = max(1, min(5, int(bond)))
        if gap is not None:
            if gap not in VALID_GAPS:
                raise ValueError(f"Invalid gap: {gap!r}")
            self.gap = gap

    def _build_prefix(
        self,
        user_text: str,
        gender: Optional[str] = None,
        bond: Optional[int] = None,
        gap: Optional[str] = None,
        history: Optional[Sequence[Tuple[str, str]]] = None,
        max_prompt_tokens: int = 896,
    ) -> List[int]:
        g = self.gender if gender is None else gender
        b = self.bond if bond is None else max(1, min(5, int(bond)))
        gp = self.gap if gap is None else gap
        hist = list(self.history if history is None else history)
        if self.max_history_turns > 0:
            hist = hist[-self.max_history_turns :]
        else:
            hist = []

        g_id = self.tok.gender_id(g)
        header = [
            self.tok.bos_id,
            self.tok.ctx_start_id,
            g_id,
            self.tok.bond_id(b),
            self.tok.gap_id(gp),
            self.tok.ctx_end_id,
        ]
        current_user = (
            [self.tok.user_id]
            + self.tok.encode_text(clean_text(user_text))
            + [self.tok.friend_id, g_id]
        )

        turn_blocks: List[List[int]] = []
        for u_prev, f_prev in hist:
            blk = (
                [self.tok.user_id]
                + self.tok.encode_text(clean_text(u_prev))
                + [self.tok.friend_id, g_id]
                + self.tok.encode_text(" " + clean_text(f_prev))
                + [self.tok.eos_id]
            )
            turn_blocks.append(blk)

        kept_blocks: List[List[int]] = []
        used = len(header) + len(current_user)
        for blk in reversed(turn_blocks):
            if used + len(blk) > max_prompt_tokens:
                break
            kept_blocks.append(blk)
            used += len(blk)
        kept_blocks.reverse()

        ids = list(header)
        for blk in kept_blocks:
            ids.extend(blk)
        ids.extend(current_user)
        return ids

    def build_prompt_ids(
        self,
        user_text: str,
        gender: Optional[str] = None,
        bond: Optional[int] = None,
        gap: Optional[str] = None,
        history: Optional[Sequence[Tuple[str, str]]] = None,
        max_prompt_tokens: int = 896,
    ) -> List[int]:
        return self._build_prefix(
            user_text=user_text,
            gender=gender,
            bond=bond,
            gap=gap,
            history=history,
            max_prompt_tokens=max_prompt_tokens,
        )

    @torch.inference_mode()
    def probe_emotion(
        self,
        user_text: str,
        gender: Optional[str] = None,
        gap: Optional[str] = None,
        history: Optional[Sequence[Tuple[str, str]]] = None,
        use_neutral_bond: bool = True,
        bond: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float], Dict[str, float]]:
        probe_bond = 4 if use_neutral_bond else (self.bond if bond is None else bond)
        prompt_ids = self._build_prefix(
            user_text=user_text,
            gender=gender,
            bond=probe_bond,
            gap=gap,
            history=history,
        )
        assert prompt_ids[-2] == self.tok.friend_id
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        emo_vec, _ = self.model.probe_emotion(idx, token_pos=-2)
        ev = emo_vec[0].float().cpu().tolist()
        emotions_27 = {name: float(ev[i]) for i, name in enumerate(self.jsonl_27)}
        affect = {name: float(ev[27 + i]) for i, name in enumerate(self.affect_7_names)}
        return emo_vec, affect, emotions_27

    @torch.inference_mode()
    def bare_question_eos_prob(self, gender: str = "any", bond: int = 4, gap: str = "now") -> float:
        prompt_ids = self._build_prefix("?", gender=gender, bond=bond, gap=gap, history=[])
        probe_ids = list(prompt_ids)
        probe_ids[3] = self.tok.bond_id(4)
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        probe_idx = torch.tensor([probe_ids], dtype=torch.long, device=self.device)
        emo_vec, _ = self.model.probe_emotion(probe_idx, token_pos=-2)
        logits = self.model(idx, fixed_emo_vec=emo_vec)
        probs = F.softmax(logits[0, -1].float(), dim=-1)
        return float(probs[self.tok.eos_id].item())

    def _cross_turn_penalty_ids(self) -> List[int]:
        recent_two = self.memory.recent_bot_replies[-2:]
        ids: set[int] = set()
        for rep in recent_two:
            for tid in self.tok.encode_text(" " + rep):
                if tid >= 128 and tid not in self.tok.common_token_ids:
                    ids.add(tid)
        return sorted(ids)

    def _candidate_temperatures(self, n: int, base_temp: Optional[float] = None) -> List[float]:
        if base_temp is None:
            lo, hi = 0.52, 0.72
            if n == 1:
                return [0.58]
            return [lo + (hi - lo) * i / (n - 1) for i in range(n)]
        center = max(0.1, float(base_temp))
        if n == 1:
            return [center]
        lo = max(0.1, center - 0.10)
        hi = center + 0.10
        return [lo + (hi - lo) * i / (n - 1) for i in range(n)]

    def _score_candidate(
        self,
        reply_text: str,
        mean_logprob: float,
        user_text_cleaned: str,
        user_is_hi: bool,
        context_user_text: str,
        gender: str,
        affect: Dict[str, float],
    ) -> Tuple[float, Dict[str, float]]:
        penalties: Dict[str, float] = {}
        score = mean_logprob
        low = reply_text.lower()
        words_reply = _word_list(reply_text)
        prompt_words = _word_list(user_text_cleaned)

        if check_gender_violation(reply_text, gender):
            penalties["gender_lock"] = -10.0
            score -= 10.0

        # Unprompted farewell guard
        if not is_goodbye_prompt(user_text_cleaned) and _has_farewell(reply_text):
            penalties["unprompted_farewell"] = -7.0
            score -= 7.0

        valence = affect["valence"]
        empathy_need = affect["empathy_need"]
        if valence < 0.0 or empathy_need > 0.45:
            if any(p.search(low) for p in _CHEERY_PATTERNS):
                penalties["mood_clash_cheery"] = -6.0
                score -= 6.0
        elif valence > 0.30 and empathy_need < 0.45:
            if any(p.search(low) for p in _SAD_WORRIED_PATTERNS):
                penalties["mood_clash_sad"] = -6.0
                score -= 6.0

        reply_drama = set(_DRAMA_NOUN_RE.findall(low))
        if reply_drama:
            ctx_drama = set(_DRAMA_NOUN_RE.findall(context_user_text.lower()))
            if reply_drama - ctx_drama:
                penalties["drama_noun"] = -6.0
                score -= 6.0

        # Within-reply trigram repeat
        if len(words_reply) >= 3:
            seen_tri = set()
            for i in range(len(words_reply) - 2):
                tri = (words_reply[i], words_reply[i + 1], words_reply[i + 2])
                if tri in seen_tri:
                    penalties["trigram_repeat"] = -3.5
                    score -= 3.5
                    break
                seen_tri.add(tri)

        # Cross-turn duplicate and 2-word bigram repeat against last 3 bot replies
        recent_bot = self.memory.recent_bot_replies[-3:]
        if recent_bot:
            if any(_is_nearly_identical(reply_text, prev) for prev in recent_bot):
                penalties["near_duplicate"] = -6.0
                score -= 6.0
            elif len(words_reply) >= 2:
                prev_bigrams: set[Tuple[str, str]] = set()
                for prev in recent_bot:
                    prev_bigrams |= _bigrams(_word_list(prev))
                if _bigrams(words_reply) & prev_bigrams:
                    penalties["cross_turn_bigram"] = -4.5
                    score -= 4.5

        reply_hi = is_hinglish(reply_text)
        if user_is_hi == reply_hi and words_reply:
            penalties["lang_match"] = 1.25
            score += 1.25
        else:
            penalties["lang_match"] = -1.25
            score -= 1.25

        # Short-cliche bias guard for non-greeting/goodbye multi-word prompts
        if len(prompt_words) >= 2 and not is_greeting_or_goodbye(user_text_cleaned) and len(words_reply) < 5:
            penalties["too_short"] = -1.0
            score -= 1.0

        if len(prompt_words) <= 3 and len(words_reply) > 20:
            penalties["conciseness"] = -2.0
            score -= 2.0

        return score, penalties

    @torch.inference_mode()
    def _generate_candidates(
        self,
        prompt_ids: List[int],
        emo_vec: torch.Tensor,
        num_candidates: int,
        max_new_tokens: int,
        top_p: float,
        top_k: int,
        repetition_penalty: float,
        cross_turn_ids: Sequence[int],
        temperature: Optional[float] = None,
        film_scale: float = 1.0,
    ) -> Tuple[List[Tuple[List[int], float, float, str]], int]:
        n = max(1, int(num_candidates))
        temps = self._candidate_temperatures(n, base_temp=temperature)
        temp_t = torch.tensor(temps, dtype=torch.float32, device=self.device).unsqueeze(-1)

        prompt_t = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        emo_batch = emo_vec.expand(n, -1).contiguous()
        logits_1, past_kvs_1 = self.model(
            prompt_t, fixed_emo_vec=emo_vec, film_scale=film_scale, use_cache=True
        )

        next_logits = logits_1[:, -1, :].float().expand(n, -1).clone()
        past_kvs = [
            (k.expand(n, -1, -1, -1).contiguous(), v.expand(n, -1, -1, -1).contiguous())
            for k, v in past_kvs_1
        ]

        cross_ids_t = (
            torch.tensor(list(cross_turn_ids), dtype=torch.long, device=self.device)
            if cross_turn_ids
            else None
        )
        seq_history = (
            torch.tensor(prompt_ids, dtype=torch.long, device=self.device)
            .unsqueeze(0)
            .expand(n, -1)
            .clone()
        )
        gen_tokens: List[List[int]] = [[] for _ in range(n)]
        logprob_sums = [0.0 for _ in range(n)]
        finished = [False for _ in range(n)]
        stop_reasons = ["max_tokens" for _ in range(n)]
        total_step_tokens = 0
        k_eff = min(max(1, int(top_k)), self.tok.vocab_size)

        for step in range(max_new_tokens):
            logits = next_logits.clone()
            logits[:, self._base_bad_ids] = -1e9
            if step < 5 and self._early_bad_ids.numel() > 0:
                logits[:, self._early_bad_ids] = -1e9

            # True unscaled log-probs are scored before repetition penalties and temperature.
            raw_log_probs = F.log_softmax(logits, dim=-1)

            if cross_ids_t is not None:
                cvals = logits[:, cross_ids_t]
                logits[:, cross_ids_t] = torch.where(cvals > 0, cvals / 1.10, cvals * 1.10)

            if repetition_penalty != 1.0:
                recent = seq_history[:, -28:]
                for i in range(n):
                    if finished[i]:
                        continue
                    uniq_ids = recent[i].unique()
                    vals = logits[i, uniq_ids]
                    logits[i, uniq_ids] = torch.where(
                        vals > 0, vals / repetition_penalty, vals * repetition_penalty
                    )

            scaled = logits / temp_t
            topk_vals, topk_idx = torch.topk(scaled, k=k_eff, dim=-1)
            topk_probs = F.softmax(topk_vals, dim=-1)
            cum_probs = torch.cumsum(topk_probs, dim=-1)
            remove_mask = (cum_probs - topk_probs) >= top_p
            remove_mask[:, 0] = False
            topk_vals = topk_vals.masked_fill(remove_mask, -1e9)

            sampled_rel = torch.multinomial(F.softmax(topk_vals, dim=-1), num_samples=1)
            sampled_tok = topk_idx.gather(-1, sampled_rel)

            next_tok_list = sampled_tok.squeeze(-1).tolist()
            step_lp_list = raw_log_probs.gather(-1, sampled_tok).squeeze(-1).tolist()

            for i in range(n):
                if finished[i]:
                    continue
                tid = int(next_tok_list[i])
                total_step_tokens += 1
                if tid in self._stop_ids:
                    finished[i] = True
                    if tid == self.tok.eos_id:
                        stop_reasons[i] = "eos"
                    elif tid == self.tok.user_id:
                        stop_reasons[i] = "[user]"
                    elif tid == self.tok.friend_id:
                        stop_reasons[i] = "[friend]"
                    else:
                        stop_reasons[i] = "newline"
                    continue
                gen_tokens[i].append(tid)
                logprob_sums[i] += float(step_lp_list[i])

            if all(finished):
                break

            if step + 1 < max_new_tokens:
                seq_history = torch.cat((seq_history, sampled_tok), dim=1)
                step_logits, past_kvs = self.model(
                    sampled_tok,
                    fixed_emo_vec=emo_batch,
                    film_scale=film_scale,
                    past_kvs=past_kvs,
                    use_cache=True,
                )
                next_logits = step_logits[:, -1, :].float()

        results = []
        for i in range(n):
            toks = gen_tokens[i]
            mlp = (logprob_sums[i] / len(toks)) if toks else -10.0
            results.append((toks, mlp, temps[i], stop_reasons[i]))
        return results, total_step_tokens

    def reply(
        self,
        user_text: str,
        gender: Optional[str] = None,
        bond: Optional[int] = None,
        gap: Optional[str] = None,
        best_of_n: Optional[int] = None,
        max_new_tokens: int = 56,
        top_p: float = 0.85,
        top_k: int = 35,
        repetition_penalty: float = 1.12,
        temperature: Optional[float] = None,
        film_enabled: bool = True,
        record_history: bool = True,
    ) -> GenerationResult:
        g = self.gender if gender is None else gender
        b = self.bond if bond is None else max(1, min(5, int(bond)))
        gp = self.gap if gap is None else gap
        n = self.default_best_of_n if best_of_n is None else max(1, int(best_of_n))
        film_scale = 1.0 if film_enabled else 0.0

        cleaned_user = clean_text(user_text)
        t0 = time.perf_counter()

        prev_user_hi = self.memory.last_user_is_hinglish
        # Check creator/identity/bot-name queries before ASK_NAME_RE and NAME_PATTERNS.
        bot_hit = self.memory.check_bot_query(cleaned_user)
        direct_reply: Optional[str] = None
        source = "model"
        extracted_name: Optional[str] = None
        asking_name = False

        if bot_hit is not None:
            source, direct_reply, user_is_hi = bot_hit
            if record_history:
                self.memory.last_user_is_hinglish = user_is_hi
        else:
            extracted_name, asking_name, user_is_hi = self.memory.observe_user(cleaned_user)
            # Keep previous state intact if record_history is False.
            if not record_history:
                self.memory.last_user_is_hinglish = prev_user_hi

        prompt_ids = self._build_prefix(cleaned_user, gender=g, bond=b, gap=gp)
        assert prompt_ids[-2] == self.tok.friend_id
        assert prompt_ids[3] == self.tok.bond_id(b)

        # Neutral-bond probe stabilizes the emotion readout across bond levels 1..5.
        probe_ids = list(prompt_ids)
        probe_ids[3] = self.tok.bond_id(4)
        probe_t = torch.tensor([probe_ids], dtype=torch.long, device=self.device)
        emo_vec, _ = self.model.probe_emotion(probe_t, token_pos=-2)

        ev_list = emo_vec[0].float().cpu().tolist()
        emotions_27 = {name: float(ev_list[i]) for i, name in enumerate(self.jsonl_27)}
        affect = {name: float(ev_list[27 + i]) for i, name in enumerate(self.affect_7_names)}
        top_emotions = sorted(emotions_27.items(), key=lambda kv: kv[1], reverse=True)[:6]

        if direct_reply is None:
            if extracted_name:
                direct_reply = self.memory.format_name_ack(extracted_name, user_is_hi, g)
                source = "memory:ack_name"
            elif asking_name:
                direct_reply = self.memory.format_name_recall(user_is_hi, g)
                source = "memory:recall_name"

        if direct_reply is not None:
            elapsed = max(1e-6, time.perf_counter() - t0)
            toks = self.tok.encode_text(direct_reply)
            cand = CandidateResult(
                text=direct_reply,
                token_ids=toks,
                temperature=0.0,
                mean_logprob=0.0,
                total_score=0.0,
                penalties={source: 0.0},
                stop_reason="memory",
            )
            if record_history:
                self.history.append((cleaned_user, direct_reply))
                self.memory.observe_bot(direct_reply)
            return GenerationResult(
                reply=direct_reply,
                emotion_vec=ev_list,
                affect=affect,
                emotions_27=emotions_27,
                top_emotions=top_emotions,
                elapsed_sec=elapsed,
                generated_tokens=len(toks),
                tokens_per_sec=len(toks) / elapsed,
                num_candidates=1,
                best_candidate=cand,
                candidates=[cand],
                prompt_len=len(prompt_ids),
                device=f"{self.device.type} ({'fp16' if self.dtype == torch.float16 else 'fp32'})",
                source=source,
                film_enabled=film_enabled,
            )

        cross_turn_ids = self._cross_turn_penalty_ids()
        raw_cands, total_step_tokens = self._generate_candidates(
            prompt_ids=prompt_ids,
            emo_vec=emo_vec,
            num_candidates=n,
            max_new_tokens=max_new_tokens,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            cross_turn_ids=cross_turn_ids,
            temperature=temperature,
            film_scale=film_scale,
        )

        context_user_text = " ".join([u for u, _ in self.history[-3:]] + [cleaned_user])
        scored_cands: List[CandidateResult] = []
        for tok_ids, mlp, temp, stop_reason in raw_cands:
            text = self.tok.decode(tok_ids, skip_special=True).strip()
            if "\n" in text:
                text = text.split("\n", 1)[0].strip()
            if not text:
                score, penalties = -100.0, {"empty": -100.0}
            else:
                score, penalties = self._score_candidate(
                    reply_text=text,
                    mean_logprob=mlp,
                    user_text_cleaned=cleaned_user,
                    user_is_hi=user_is_hi,
                    context_user_text=context_user_text,
                    gender=g,
                    affect=affect,
                )
            scored_cands.append(
                CandidateResult(
                    text=text,
                    token_ids=tok_ids,
                    temperature=temp,
                    mean_logprob=mlp,
                    total_score=score,
                    penalties=penalties,
                    stop_reason=stop_reason,
                )
            )

        best = max(scored_cands, key=lambda c: c.total_score)
        elapsed = max(1e-6, time.perf_counter() - t0)
        if record_history and best.text:
            self.history.append((cleaned_user, best.text))
            self.memory.observe_bot(best.text)

        return GenerationResult(
            reply=best.text,
            emotion_vec=ev_list,
            affect=affect,
            emotions_27=emotions_27,
            top_emotions=top_emotions,
            elapsed_sec=elapsed,
            generated_tokens=len(best.token_ids),
            tokens_per_sec=total_step_tokens / elapsed,
            num_candidates=n,
            best_candidate=best,
            candidates=scored_cands,
            prompt_len=len(prompt_ids),
            device=f"{self.device.type} ({'fp16' if self.dtype == torch.float16 else 'fp32'})",
            source=source,
            film_enabled=film_enabled,
        )
