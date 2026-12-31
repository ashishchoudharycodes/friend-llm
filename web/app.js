import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.mjs";
import { PreTrainedTokenizer } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.4.2";

const REMOTE_MODEL_BASE = "https://huggingface.co/ashishchoudharycodes/friend-llm-28m/resolve/main";
const BOT_NAME = "FriendLLM";
const BOT_DEVELOPER = "Ashish Choudhary";
const CACHE_NAME = "friend-llm-28m-v1";
const IS_LOCAL = ["localhost", "127.0.0.1", ""].includes(window.location.hostname);
const MODEL_BASE = IS_LOCAL ? "./models" : REMOTE_MODEL_BASE;

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
ort.env.wasm.numThreads = 1;

const RE_REPEAT_LETTERS = /([A-Za-z])\1{2,}/g;
const RE_ALLCAPS_WORDS = /\b[A-Z]{2,}\b/g;
const RE_SPACES = /\s+/g;
const RE_WORDS = /[a-zA-Z0-9'\u0900-\u097F]+/g;
const RE_DEVANAGARI = /[\u0900-\u097F]/;

const RE_MALE_FORBIDDEN = [
  /\b(?:rahi|gayi|sakti|karti|jaati|jati|rehti|rahti|hoti|lagti|banti|milti|sochti|samajhti|jaanti|sunti|dekhti|puchti|bhejti|padhti|soti|khati|aati)\s+(?:hoon|hun|hu)\b/,
  /\b(?!fungi\b)[a-z]+(?:ungi|oongi)\b/,
  /\b(?:main|mai|mein)\b[^.!?,;\n]{0,45}\b(?:akeli|thi)\b/,
  /\b(?:akeli|thaki|pareshan)\s+(?:hoon|hun|hu)\b/,
];

const RE_FEMALE_FORBIDDEN = [
  /\b(?:raha|gaya|sakta|karta|jaata|jata|rehta|rahta|hota|lagta|banta|milta|sochta|samajhta|jaanta|sunta|dekhta|puchta|bhejta|padhta|sota|khata|aata)\s+(?:hoon|hun|hu)\b/,
  /\b[a-z]+(?:unga|oonga)\b/,
  /\b(?:main|mai|mein)\b[^.!?,;\n]{0,45}\b(?:akela|tha)\b/,
  /\b(?:akela|thaka)\s+(?:hoon|hun|hu)\b/,
];

const CHEERY_PATTERNS = [
  /\b(?:haha+|hehe+|hihi+|lol+|lmao+|lmfao+|rofl+|yay+|woohoo+|yesss+|yey+)\b/,
  /\b(?:congrats|congratulations|awesome|amazing|fantastic|wonderful|brilliant|woo)\b/,
  /\b(?:happy for you|glad to hear|so proud of you|party time|love that for you)\b/,
  /\b(?:maza aa gaya|maja aa gaya|badiya hai|badhiya hai|kya baat hai|bahut accha hua)\b/,
];

const SAD_WORRIED_PATTERNS = [
  /\b(?:oh no|oh god|oh dear|sorry to hear|so sorry|i'm sorry|im sorry)\b/,
  /\b(?:is everything okay|is everything alright|are you okay|you okay\??|u okay\??)\b/,
  /\b(?:failed|failure|that sucks|sounds rough|sounds tough|heartbreaking|awful|terrible)\b/,
  /\b(?:don't be sad|dont be sad|here for you|stay strong|hang in there)\b/,
  /\b(?:kya hua yaar|kyu sad|kyun sad|dukhi|afsos|bura laga|pareshan mat)\b/,
];

const DRAMA_NOUN_RE = /\b(?:ex|ex-girlfriend|ex-boyfriend|breakup|broke up|divorce|divorced|died|dead|death|funeral|passed away|cancer|hospital|icu|surgery|accident|suicide|suicidal|kill myself|killed|murder|cheated|cheating|affair|arrested|jail|prison|police|court|lawsuit|fired|laid off|homeless|bankrupt|pregnant|pregnancy|miscarriage|abuse|abused|assault|trauma)\b/g;

const RE_USER_GOODBYE = /\b(?:bye+|goodbye|good\s*night|gn|ttyl|see\s+you|cya|later|chalta|chalti|baad\s+mein\s+baat|baad\s+me\s+baat)\b/;
const RE_BOT_FAREWELL = /\b(?:milte\s+hain|milte\s+hai|milunga|milungi|bye+|catch\s+you\s+later|talk\s+soon|take\s+care|good\s*night|good\s+weekend|see\s+you\s+around|see\s+you\s+later|see\s+you|goodbye|ttyl|baad\s+mein\s+baat)\b/;
const RE_GREETING = /^(?:hi+|hey+|hello+|yo+|sup|hlo|namaste|good\s+(?:morning|afternoon|evening)|hola|heya)[!.?,\s]*$/;

const NEUTRAL_SINGLE_WORDS = new Set([
  "haha", "hahaha", "hehe", "lol", "lmao", "rofl", "bro", "ok", "okay", "k", "kk",
  "hmm", "hm", "hmmm", "oh", "ah", "uh", "wow", "nice", "cool", "true", "same",
  "yup", "yep", "yeah", "ya", "nah", "nope", "bruh", "dude", "fine", "good",
]);

const STRONG_HINGLISH_MARKERS = new Set([
  "yaar", "bhai", "arre", "behen", "kya", "hai", "nahi", "nhi",
  "mera", "tera", "mene", "maine", "kardi", "kardiya", "karli",
  "bata", "batao", "raha", "rahi", "hoon", "yaad", "bhul", "bhool",
  "toh", "aaj", "bahut", "kaise", "kaisi", "pehle", "lekar",
  "kuch", "abhi", "kal", "shaam", "kaam", "gaya", "gayi",
  "bol", "rahe", "chalo", "chal", "karo", "karna", "achha",
  "accha", "bilkul", "tumhe", "aapko", "tumhara", "aapka", "kisne",
]);

const HINGLISH_MARKERS = new Set([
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
]);

const NAME_STOPWORDS = new Set([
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
]);

const RE_NAME_PATTERNS = [
  /\b(?:my\s+name\s+is|my\s+name's|you\s+can\s+call\s+me|call\s+me)\s+([a-zA-Z][a-zA-Z'-]{1,20})\b/,
  /\bmera\s+naam\s+([a-zA-Z][a-zA-Z'-]{1,20})\s+(?:hai|h|hu|hoon)\b/,
  /\bmera\s+naam\s+([a-zA-Z][a-zA-Z'-]{1,20})\b/,
];

const RE_ASK_CREATOR = /\b(?:who\s+(?:made|built|created|developed|trained)\s+you|who\s+is\s+your\s+(?:creator|developer|maker|author)|tumhe\s+kisne\s+banaya|tujhe\s+kisne\s+banaya|aapko\s+kisne\s+banaya|kisne\s+banaya|kisne\s+develop\s+kiya|tera\s+developer|tumhara\s+developer)\b/;
const RE_ASK_IDENTITY = /\b(?:who\s+are\s+you|tum\s+kon\s+ho|tum\s+kaun\s+ho|tu\s+kon\s+hai|tu\s+kaun\s+hai|aap\s+kon\s+ho|aap\s+kaun\s+ho)\b/;
const RE_ASK_BOT_NAME = /\b(?:what(?:'s|s|\s+is)\s+your\s+name|tell\s+me\s+your\s+name|tumhara\s+naam\s+kya|tera\s+naam\s+kya|aapka\s+naam\s+kya|apna\s+naam\s+bata)\b/;
const RE_ASK_NAME = /\b(?:mera\s+naam\s+(?:kya\s+(?:hai|tha|h)|yaad|bhul|bhool|bata)|naam\s+(?:bata|bhul|bhool|yaad)|what(?:'s|\s+is)\s+my\s+name|do\s+you\s+(?:remember|know)\s+my\s+name)\b/;
const RE_BOT_ASKED_NAME = /(?:kya\s+naam\s+hai|naam\s+kya\s+hai|naam\s+bata|apna\s+naam|what(?:'s|\s+is)\s+your\s+name|what\s+should\s+i\s+call\s+you)/;

function buildBytesToUnicode() {
  const bs = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  const u2b = new Map();
  for (let i = 0; i < bs.length; i++) {
    u2b.set(String.fromCodePoint(cs[i]), bs[i]);
  }
  return u2b;
}

const UNICODE_TO_BYTE = buildBytesToUnicode();
const UTF8_ENC = new TextEncoder();
const UTF8_DEC = new TextDecoder("utf-8", { fatal: true });

function cleanText(text) {
  if (!text) return "";
  return text
    .replace(/[\u2018\u2019\u201a\u201b]/g, "'")
    .replace(/[\u201c\u201d\u201e]/g, '"')
    .replace(/[\u2013\u2014\u2212]/g, "-")
    .replace(/\u2026/g, "...")
    .replace(/[\u00a0]/g, " ")
    .replace(/\u200b/g, "")
    .replace(RE_ALLCAPS_WORDS, (m) => m.toLowerCase())
    .replace(RE_REPEAT_LETTERS, "$1$1")
    .replace(RE_SPACES, " ")
    .trim();
}

function getWords(text) {
  return (text.match(RE_WORDS) || []).map((w) => w.toLowerCase());
}

function isHinglish(text) {
  if (!text) return false;
  if (RE_DEVANAGARI.test(text)) return true;
  const words = getWords(text);
  if (!words.length) return false;
  if (words.some((w) => STRONG_HINGLISH_MARKERS.has(w))) return true;
  let hits = 0;
  for (const w of words) {
    if (HINGLISH_MARKERS.has(w)) hits++;
  }
  return hits >= 2;
}

function isNeutralSingleWord(text) {
  const words = getWords(text);
  return words.length === 1 && NEUTRAL_SINGLE_WORDS.has(words[0]);
}

function isGoodbyePrompt(text) {
  return RE_USER_GOODBYE.test(text.toLowerCase());
}

function isGreetingOrGoodbye(text) {
  const low = text.trim().toLowerCase();
  return RE_GREETING.test(low) || RE_USER_GOODBYE.test(low);
}

function hasFarewell(reply) {
  return RE_BOT_FAREWELL.test(reply.toLowerCase());
}

function hasGenderViolation(reply, gender) {
  if (gender !== "male" && gender !== "female") return false;
  const low = reply.toLowerCase();
  const pats = gender === "male" ? RE_MALE_FORBIDDEN : RE_FEMALE_FORBIDDEN;
  return pats.some((p) => p.test(low));
}

function bigramSet(words) {
  const s = new Set();
  for (let i = 0; i < words.length - 1; i++) {
    s.add(`${words[i]}\u0000${words[i + 1]}`);
  }
  return s;
}

function isNearlyIdentical(a, b) {
  const wa = getWords(a);
  const wb = getWords(b);
  if (!wa.length || !wb.length) return false;
  if (wa.join(" ") === wb.join(" ")) return true;
  const sa = new Set(wa);
  const sb = new Set(wb);
  let inter = 0;
  for (const w of sa) {
    if (sb.has(w)) inter++;
  }
  const union = sa.size + sb.size - inter;
  return union > 0 && inter / union >= 0.78 && Math.abs(wa.length - wb.length) <= 2;
}

class ConversationMemory {
  constructor() {
    this.reset();
  }

  reset() {
    this.userName = null;
    this.lastBotAskedName = false;
    this.lastUserIsHinglish = null;
    this.recentBotReplies = [];
  }

  resolveUserIsHinglish(cleaned) {
    if (isNeutralSingleWord(cleaned) && this.lastUserIsHinglish !== null) {
      return this.lastUserIsHinglish;
    }
    return isHinglish(cleaned);
  }

  _extractNameWithSource(cleaned) {
    if (this.isAskingName(cleaned)) {
      return { name: null, fromOneWord: false };
    }
    const low = cleaned.toLowerCase();
    for (const pat of RE_NAME_PATTERNS) {
      const m = pat.exec(low);
      if (m) {
        const cand = m[1].replace(/^['-]+|['-]+$/g, "");
        if (cand && cand.length >= 2 && !NAME_STOPWORDS.has(cand)) {
          return { name: cand.charAt(0).toUpperCase() + cand.slice(1), fromOneWord: false };
        }
      }
    }
    if (this.lastBotAskedName) {
      const words = cleaned.match(RE_WORDS) || [];
      if (words.length === 1) {
        const cand = words[0].toLowerCase();
        if (/^[a-z]{2,20}$/.test(cand) && !NAME_STOPWORDS.has(cand)) {
          return { name: cand.charAt(0).toUpperCase() + cand.slice(1), fromOneWord: true };
        }
      }
    }
    return { name: null, fromOneWord: false };
  }

  extractName(cleaned) {
    return this._extractNameWithSource(cleaned).name;
  }

  isAskingName(cleaned) {
    return RE_ASK_NAME.test(cleaned.toLowerCase());
  }

  formatNameAck(name, hinglish, gender) {
    if (hinglish) {
      if (gender === "female") {
        return `accha naam hai ${name}, yaad rakhungi. aur bata kya chal raha hai?`;
      }
      return `accha naam hai ${name}, yaad rakhunga. aur bata kya chal raha hai?`;
    }
    return `got it, I'll remember ${name}. what's going on with you today?`;
  }

  formatNameRecall(hinglish, gender) {
    if (this.userName) {
      if (hinglish) {
        if (gender === "female") {
          return `tera naam ${this.userName} hai yaar, bhooli nahi hoon.`;
        }
        return `tera naam ${this.userName} hai yaar, bhoola nahi hoon.`;
      }
      return `your name is ${this.userName}.`;
    }
    if (hinglish) {
      return "abhi tak tune apna naam nahi bataya yaar, kya naam hai tera?";
    }
    return "you haven't told me your name yet. what should I call you?";
  }

  checkBotQuery(cleaned) {
    const low = cleaned.toLowerCase();
    if (RE_ASK_CREATOR.test(low)) {
      const userHi = this.resolveUserIsHinglish(cleaned);
      const reply = userHi
        ? `mujhe ${BOT_DEVELOPER} ne scratch se banaya aur train kiya hai.`
        : `I was built and trained from scratch by ${BOT_DEVELOPER}.`;
      return { source: "memory:bot_creator", reply, userHi };
    }
    if (RE_ASK_IDENTITY.test(low)) {
      const userHi = this.resolveUserIsHinglish(cleaned);
      const reply = userHi
        ? `main ${BOT_NAME} hoon, ek 28.89M-parameter conversational model jise ${BOT_DEVELOPER} ne scratch se banaya hai.`
        : `I'm ${BOT_NAME}, a 28.89M-parameter conversational model built from scratch by ${BOT_DEVELOPER}.`;
      return { source: "memory:bot_identity", reply, userHi };
    }
    if (RE_ASK_BOT_NAME.test(low)) {
      const userHi = this.resolveUserIsHinglish(cleaned);
      const reply = userHi
        ? `mera naam ${BOT_NAME} hai.`
        : `My name is ${BOT_NAME}.`;
      return { source: "memory:bot_name", reply, userHi };
    }
    return null;
  }

  observeUser(cleaned) {
    const prevHi = this.lastUserIsHinglish;
    const asking = this.isAskingName(cleaned);
    if (asking) {
      const userHi = this.resolveUserIsHinglish(cleaned);
      this.lastUserIsHinglish = userHi;
      return { extracted: null, asking: true, userHi };
    }
    const { name: extracted, fromOneWord } = this._extractNameWithSource(cleaned);
    const userHi = fromOneWord && prevHi !== null ? prevHi : this.resolveUserIsHinglish(cleaned);
    if (extracted) this.userName = extracted;
    this.lastUserIsHinglish = userHi;
    return { extracted, asking: false, userHi };
  }

  observeBot(reply) {
    if (!reply) return;
    this.recentBotReplies.push(reply);
    if (this.recentBotReplies.length > 3) {
      this.recentBotReplies = this.recentBotReplies.slice(-3);
    }
    this.lastBotAskedName = RE_BOT_ASKED_NAME.test(reply.toLowerCase());
  }
}

class PrunedSpokenTokenizer {
  constructor(baseTok, vocabMap) {
    this.base = baseTok;
    this.vocabSize = vocabMap.vocab_size;
    this.s2t = vocabMap.s2t;
    this.specialTokens = vocabMap.special_tokens;
    this.nlIds = new Set(vocabMap.nl_token_ids);
    this.commonIds = new Set(vocabMap.common_token_ids || []);
    this.byte2s = new Map();
    for (const [k, v] of Object.entries(vocabMap.byte2s)) {
      this.byte2s.set(Number(k), Number(v));
    }
    this.t2s = new Map();
    for (let s = 0; s < this.s2t.length; s++) {
      const t = this.s2t[s];
      if (t >= 0) this.t2s.set(t, s);
    }
    this.sp2id = new Map();
    for (let i = 0; i < this.specialTokens.length; i++) {
      this.sp2id.set(this.specialTokens[i], i);
    }
    this.bosId = this.sp2id.get("<bos>");
    this.eosId = this.sp2id.get("<eos>");
    this.userId = this.sp2id.get("[user]");
    this.friendId = this.sp2id.get("[friend]");
    this.ctxStartId = this.sp2id.get("[ctx]");
    this.ctxEndId = this.sp2id.get("[/ctx]");
  }

  _pieceToBytes(piece) {
    const out = [];
    for (const ch of piece) {
      const b = UNICODE_TO_BYTE.get(ch);
      if (b === undefined) return null;
      out.push(b);
    }
    return new Uint8Array(out);
  }

  _encodeBytesFallback(rawBytes) {
    const out = [];
    for (const b of rawBytes) {
      const sid = this.byte2s.get(b);
      if (sid !== undefined) out.push(sid);
    }
    return out;
  }

  _encodeFallbackStr(str) {
    const out = [];
    for (const ch of str) {
      const tids = this.base.encode(ch, { add_special_tokens: false });
      if (tids.length > 0 && tids.every((t) => this.t2s.has(t))) {
        for (const t of tids) out.push(this.t2s.get(t));
      } else {
        out.push(...this._encodeBytesFallback(UTF8_ENC.encode(ch)));
      }
    }
    return out;
  }

  encodeText(text) {
    if (!text) return [];
    const teacherIds = this.base.encode(text, { add_special_tokens: false });
    const out = [];
    for (const tid of teacherIds) {
      const sid = this.t2s.get(tid);
      if (sid !== undefined) {
        out.push(sid);
        continue;
      }
      const pieceArr = this.base.model.convert_ids_to_tokens([tid]);
      const tokStr = pieceArr && pieceArr[0] ? pieceArr[0] : null;
      const rawBytes = tokStr ? this._pieceToBytes(tokStr) : null;
      if (rawBytes) {
        try {
          const decoded = UTF8_DEC.decode(rawBytes);
          out.push(...this._encodeFallbackStr(decoded));
        } catch {
          out.push(...this._encodeBytesFallback(rawBytes));
        }
      } else {
        const piece = this.base.decode([tid], { skip_special_tokens: false });
        out.push(...this._encodeFallbackStr(piece));
      }
    }
    return out;
  }

  decode(tokenIds, skipSpecial = true) {
    const parts = [];
    let buf = [];
    const nSpecial = this.specialTokens.length;
    const flush = () => {
      if (buf.length > 0) {
        parts.push(this.base.decode(buf, { skip_special_tokens: false }));
        buf = [];
      }
    };
    for (const sid of tokenIds) {
      if (sid >= 0 && sid < nSpecial) {
        flush();
        if (!skipSpecial) parts.push(this.specialTokens[sid]);
      } else if (sid >= 0 && sid < this.vocabSize) {
        const tid = this.s2t[sid];
        if (tid >= 0) buf.push(tid);
      }
    }
    flush();
    return parts.join("");
  }

  genderId(gender) {
    return this.sp2id.get(`[gender:${gender}]`);
  }
  bondId(bond) {
    return this.sp2id.get(`[bond:${Math.max(1, Math.min(5, bond))}]`);
  }
  gapId(gap) {
    return this.sp2id.get(`[gap:${gap}]`);
  }
}

// Fetch with Cache API persistence and byte-level progress updates.
async function fetchCachedBytes(url, onProgress) {
  let cache = null;
  try {
    cache = await caches.open(CACHE_NAME);
    const hit = await cache.match(url);
    if (hit) {
      const buf = new Uint8Array(await hit.arrayBuffer());
      if (onProgress) onProgress(buf.byteLength, buf.byteLength, true);
      return buf;
    }
  } catch {
    cache = null;
  }

  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} fetching ${url}`);
  }
  const total = Number(resp.headers.get("content-length") || 0);
  if (!resp.body || !resp.body.getReader) {
    const buf = new Uint8Array(await resp.arrayBuffer());
    if (cache) {
      try {
        await cache.put(url, new Response(buf, { headers: { "content-type": resp.headers.get("content-type") || "application/octet-stream" } }));
      } catch {}
    }
    if (onProgress) onProgress(buf.byteLength, buf.byteLength, false);
    return buf;
  }

  const reader = resp.body.getReader();
  const chunks = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    if (onProgress) onProgress(loaded, total || loaded, false);
  }
  const out = new Uint8Array(loaded);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.byteLength;
  }
  if (cache) {
    try {
      await cache.put(url, new Response(out, { headers: { "content-type": resp.headers.get("content-type") || "application/octet-stream" } }));
    } catch {}
  }
  return out;
}

function logSoftmaxInto(logits, outLogProbs) {
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxVal) maxVal = logits[i];
  }
  let sumExp = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - maxVal);
    outLogProbs[i] = e;
    sumExp += e;
  }
  const logSum = maxVal + Math.log(sumExp || 1e-12);
  for (let i = 0; i < logits.length; i++) {
    outLogProbs[i] = logits[i] - logSum;
  }
}

function sampleTopKTopP(logits, temp, topK, topP) {
  const n = logits.length;
  const scaled = new Float32Array(n);
  const invT = 1.0 / Math.max(0.05, temp);
  for (let i = 0; i < n; i++) scaled[i] = logits[i] * invT;

  // Maintain sorted top-K indices without sorting all 12,288 logits.
  const kEff = Math.min(topK, n);
  const topIdx = new Int32Array(kEff);
  const topVal = new Float32Array(kEff);
  topVal.fill(-Infinity);
  for (let i = 0; i < n; i++) {
    const v = scaled[i];
    if (v <= topVal[kEff - 1]) continue;
    let pos = kEff - 1;
    while (pos > 0 && v > topVal[pos - 1]) {
      topVal[pos] = topVal[pos - 1];
      topIdx[pos] = topIdx[pos - 1];
      pos--;
    }
    topVal[pos] = v;
    topIdx[pos] = i;
  }

  const maxV = topVal[0];
  const probs = new Float32Array(kEff);
  let sum = 0;
  for (let i = 0; i < kEff; i++) {
    const p = Math.exp(topVal[i] - maxV);
    probs[i] = p;
    sum += p;
  }
  for (let i = 0; i < kEff; i++) probs[i] /= sum || 1;

  let keep = 1;
  let cum = probs[0];
  while (keep < kEff && cum < topP) {
    cum += probs[keep];
    keep++;
  }

  let keptSum = 0;
  for (let i = 0; i < keep; i++) keptSum += probs[i];
  const r = Math.random() * keptSum;
  let acc = 0;
  for (let i = 0; i < keep; i++) {
    acc += probs[i];
    if (r <= acc) return topIdx[i];
  }
  return topIdx[keep - 1];
}

function candidateTemperatures(n, centerTemp) {
  const center = Math.max(0.1, Number(centerTemp) || 0.62);
  if (n === 1) return [center];
  const lo = Math.max(0.1, center - 0.10);
  const hi = center + 0.10;
  const out = [];
  for (let i = 0; i < n; i++) {
    out.push(lo + ((hi - lo) * i) / (n - 1));
  }
  return out;
}

const state = {
  session: null,
  backend: "none",
  tok: null,
  vocabMap: null,
  history: [],
  memory: new ConversationMemory(),
  busy: false,
};

const els = {
  loadPanel: document.getElementById("load-panel"),
  loadStatus: document.getElementById("load-status"),
  loadPct: document.getElementById("load-pct"),
  loadProgress: document.getElementById("load-progress"),
  backendBadge: document.getElementById("backend-badge"),
  tpsBadge: document.getElementById("tps-badge"),
  latencyBadge: document.getElementById("latency-badge"),
  nameBadge: document.getElementById("name-badge"),
  themeToggle: document.getElementById("theme-toggle"),
  transcript: document.getElementById("transcript"),
  form: document.getElementById("chat-form"),
  msgInput: document.getElementById("msg-input"),
  sendBtn: document.getElementById("send-btn"),
  resetBtn: document.getElementById("reset-btn"),
  genderSelect: document.getElementById("gender-select"),
  bondSlider: document.getElementById("bond-slider"),
  bondVal: document.getElementById("bond-val"),
  gapSelect: document.getElementById("gap-select"),
  bonSlider: document.getElementById("bon-slider"),
  bonVal: document.getElementById("bon-val"),
  tempSlider: document.getElementById("temp-slider"),
  tempVal: document.getElementById("temp-val"),
  filmToggle: document.getElementById("film-toggle"),
  affectBars: document.getElementById("affect-bars"),
  emotionBars: document.getElementById("emotion-bars"),
  candidatesList: document.getElementById("candidates-list"),
};

function setProgress(text, pct) {
  const clamped = Math.max(0, Math.min(100, pct));
  els.loadStatus.textContent = text;
  els.loadPct.textContent = `${Math.round(clamped)}%`;
  els.loadProgress.style.width = `${clamped.toFixed(1)}%`;
}

function appendMessage(role, content, metaText = "") {
  const wrap = document.createElement("div");
  wrap.className = `msg ${role}`;
  if (metaText) {
    const meta = document.createElement("div");
    meta.className = "msg-meta";
    meta.textContent = metaText;
    wrap.appendChild(meta);
  }
  const body = document.createElement("div");
  body.textContent = content;
  wrap.appendChild(body);
  els.transcript.appendChild(wrap);
  els.transcript.scrollTop = els.transcript.scrollHeight;
}

function renderBars(emoVec = null) {
  if (!state.vocabMap) return;
  const affectNames = state.vocabMap.affect_7_names;
  const emoNames = state.vocabMap.jsonl_27;

  els.affectBars.innerHTML = "";
  for (let i = 0; i < affectNames.length; i++) {
    const name = affectNames[i];
    const val = emoVec ? emoVec[27 + i] : 0;
    const row = document.createElement("div");
    row.className = "bar-row";
    const lbl = document.createElement("div");
    lbl.className = "bar-label";
    lbl.innerHTML = `<span>${name}</span><span>${name === "valence" ? (val >= 0 ? "+" : "") + val.toFixed(3) : val.toFixed(3)}</span>`;
    const track = document.createElement("div");
    track.className = "bar-track";
    const fill = document.createElement("div");
    fill.className = "bar-fill";
    if (name === "valence") {
      const mid = document.createElement("div");
      mid.className = "bar-mid";
      track.appendChild(mid);
      const clamped = Math.max(-1, Math.min(1, val));
      const w = Math.abs(clamped) * 50;
      fill.style.position = "absolute";
      fill.style.left = clamped >= 0 ? "50%" : `${50 - w}%`;
      fill.style.width = `${w}%`;
      fill.style.background = clamped >= 0 ? "var(--pos)" : "var(--neg)";
    } else {
      fill.style.width = `${Math.max(0, Math.min(100, val * 100))}%`;
    }
    track.appendChild(fill);
    row.appendChild(lbl);
    row.appendChild(track);
    els.affectBars.appendChild(row);
  }

  const pairs = emoNames.map((n, i) => [n, emoVec ? emoVec[i] : 0]);
  pairs.sort((a, b) => b[1] - a[1]);
  els.emotionBars.innerHTML = "";
  for (const [name, val] of pairs) {
    const cell = document.createElement("div");
    cell.className = "emo-cell";
    const head = document.createElement("div");
    head.className = "emo-cell-head";
    head.innerHTML = `<span>${name}</span><span>${val.toFixed(2)}</span>`;
    const track = document.createElement("div");
    track.className = "emo-cell-track";
    const fill = document.createElement("div");
    fill.className = "emo-cell-fill";
    fill.style.width = `${Math.max(0, Math.min(100, val * 100))}%`;
    track.appendChild(fill);
    cell.appendChild(head);
    cell.appendChild(track);
    els.emotionBars.appendChild(cell);
  }
}

function renderCandidates(cands, bestRef) {
  els.candidatesList.innerHTML = "";
  for (let i = 0; i < cands.length; i++) {
    const c = cands[i];
    const div = document.createElement("div");
    div.className = c === bestRef ? "cand-item winner" : "cand-item";
    const textDiv = document.createElement("div");
    textDiv.textContent = `[${c === bestRef ? "BEST" : "C" + (i + 1)}] ${c.text || "(empty)"}`;
    const metaDiv = document.createElement("div");
    metaDiv.className = "cand-meta";
    const penEntries = Object.entries(c.penalties).map(([k, v]) => `${k}:${v >= 0 ? "+" : ""}${v.toFixed(2)}`);
    metaDiv.textContent = `score=${c.totalScore.toFixed(3)} lp=${c.meanLogprob.toFixed(3)} t=${c.temp.toFixed(2)} stop=${c.stopReason} adj=(${penEntries.join(", ") || "none"})`;
    div.appendChild(textDiv);
    div.appendChild(metaDiv);
    els.candidatesList.appendChild(div);
  }
}

function buildPrefix(userText, gender, bond, gap) {
  const tok = state.tok;
  const gId = tok.genderId(gender);
  const header = [tok.bosId, tok.ctxStartId, gId, tok.bondId(bond), tok.gapId(gap), tok.ctxEndId];
  const currentUser = [tok.userId, ...tok.encodeText(cleanText(userText)), tok.friendId, gId];

  const recentHist = state.history.slice(-3);
  const blocks = recentHist.map(([u, b]) => [
    tok.userId,
    ...tok.encodeText(cleanText(u)),
    tok.friendId,
    gId,
    ...tok.encodeText(" " + cleanText(b)),
    tok.eosId,
  ]);

  const maxPrompt = Math.min(896, (state.vocabMap.max_seq_len || 1024) - 64);
  const kept = [];
  let used = header.length + currentUser.length;
  for (let i = blocks.length - 1; i >= 0; i--) {
    if (used + blocks[i].length > maxPrompt) break;
    kept.push(blocks[i]);
    used += blocks[i].length;
  }
  kept.reverse();

  const out = header.slice();
  for (const blk of kept) out.push(...blk);
  out.push(...currentUser);
  return out;
}

function crossTurnPenaltyIds() {
  const set = new Set();
  const recentTwo = state.memory.recentBotReplies.slice(-2);
  for (const rep of recentTwo) {
    for (const tid of state.tok.encodeText(" " + rep)) {
      if (tid >= 128 && !state.tok.commonIds.has(tid)) {
        set.add(tid);
      }
    }
  }
  return Array.from(set);
}

function scoreCandidate(replyText, meanLogprob, cleanedUser, userIsHi, contextUserText, gender, affect) {
  const penalties = {};
  let score = meanLogprob;
  const low = replyText.toLowerCase();
  const wordsReply = getWords(replyText);
  const promptWords = getWords(cleanedUser);

  if (hasGenderViolation(replyText, gender)) {
    penalties.gender_lock = -10.0;
    score -= 10.0;
  }
  if (!isGoodbyePrompt(cleanedUser) && hasFarewell(replyText)) {
    penalties.unprompted_farewell = -7.0;
    score -= 7.0;
  }

  const valence = affect.valence;
  const empathyNeed = affect.empathy_need;
  if (valence < 0.0 || empathyNeed > 0.45) {
    if (CHEERY_PATTERNS.some((p) => p.test(low))) {
      penalties.mood_clash_cheery = -6.0;
      score -= 6.0;
    }
  } else if (valence > 0.30 && empathyNeed < 0.45) {
    if (SAD_WORRIED_PATTERNS.some((p) => p.test(low))) {
      penalties.mood_clash_sad = -6.0;
      score -= 6.0;
    }
  }

  const replyDrama = new Set(low.match(DRAMA_NOUN_RE) || []);
  if (replyDrama.size > 0) {
    const ctxDrama = new Set(contextUserText.toLowerCase().match(DRAMA_NOUN_RE) || []);
    for (const d of replyDrama) {
      if (!ctxDrama.has(d)) {
        penalties.drama_noun = -6.0;
        score -= 6.0;
        break;
      }
    }
  }

  if (wordsReply.length >= 3) {
    const seenTri = new Set();
    for (let i = 0; i < wordsReply.length - 2; i++) {
      const tri = `${wordsReply[i]}\u0000${wordsReply[i + 1]}\u0000${wordsReply[i + 2]}`;
      if (seenTri.has(tri)) {
        penalties.trigram_repeat = -3.5;
        score -= 3.5;
        break;
      }
      seenTri.add(tri);
    }
  }

  const recentBot = state.memory.recentBotReplies.slice(-3);
  if (recentBot.length > 0) {
    if (recentBot.some((prev) => isNearlyIdentical(replyText, prev))) {
      penalties.near_duplicate = -6.0;
      score -= 6.0;
    } else if (wordsReply.length >= 2) {
      const prevBi = new Set();
      for (const prev of recentBot) {
        for (const bg of bigramSet(getWords(prev))) prevBi.add(bg);
      }
      for (const bg of bigramSet(wordsReply)) {
        if (prevBi.has(bg)) {
          penalties.cross_turn_bigram = -4.5;
          score -= 4.5;
          break;
        }
      }
    }
  }

  const replyHi = isHinglish(replyText);
  if (userIsHi === replyHi && wordsReply.length > 0) {
    penalties.lang_match = 1.25;
    score += 1.25;
  } else {
    penalties.lang_match = -1.25;
    score -= 1.25;
  }

  if (promptWords.length >= 2 && !isGreetingOrGoodbye(cleanedUser) && wordsReply.length < 5) {
    penalties.too_short = -1.0;
    score -= 1.0;
  }
  if (promptWords.length <= 3 && wordsReply.length > 20) {
    penalties.conciseness = -2.0;
    score -= 2.0;
  }

  return { score, penalties };
}

async function runOnnxStep(idsList, emoVecFloat, filmScaleVal) {
  const bsz = idsList.length;
  const seqLen = idsList[0].length;
  const bigIds = new BigInt64Array(bsz * seqLen);
  for (let b = 0; b < bsz; b++) {
    const row = idsList[b];
    const off = b * seqLen;
    for (let t = 0; t < seqLen; t++) bigIds[off + t] = BigInt(row[t]);
  }
  const emoBuf = new Float32Array(bsz * 34);
  for (let b = 0; b < bsz; b++) {
    emoBuf.set(emoVecFloat, b * 34);
  }
  const feeds = {
    input_ids: new ort.Tensor("int64", bigIds, [bsz, seqLen]),
    emo_vec: new ort.Tensor("float32", emoBuf, [bsz, 34]),
    film_scale: new ort.Tensor("float32", new Float32Array([filmScaleVal]), [1]),
  };
  return state.session.run(feeds);
}

async function generateReply(userMessage) {
  const gender = els.genderSelect.value;
  const bond = Number(els.bondSlider.value);
  const gap = els.gapSelect.value;
  const nCands = Number(els.bonSlider.value);
  const centerTemp = Number(els.tempSlider.value);
  const filmEnabled = els.filmToggle.checked;
  const filmScaleVal = filmEnabled ? 1.0 : 0.0;
  const maxNewTokens = 36;
  const topK = 35;
  const topP = 0.85;
  const repPenalty = 1.12;

  const cleaned = cleanText(userMessage);
  const t0 = performance.now();
  const botHit = state.memory.checkBotQuery(cleaned);
  let extracted = null;
  let asking = false;
  let userHi = false;
  if (botHit) {
    userHi = botHit.userHi;
    state.memory.lastUserIsHinglish = userHi;
  } else {
    ({ extracted, asking, userHi } = state.memory.observeUser(cleaned));
  }

  const prefix = buildPrefix(cleaned, gender, bond, gap);
  const probePrefix = prefix.slice();
  probePrefix[3] = state.tok.bondId(4);

  // Neutral-bond Layer-4 emotion probe (film_scale=0.0).
  const probeOut = await runOnnxStep([probePrefix], new Float32Array(34), 0.0);
  const emoVec = Float32Array.from(probeOut.aux_emo_vec.data);
  const affectNames = state.vocabMap.affect_7_names;
  const affect = {};
  for (let i = 0; i < affectNames.length; i++) affect[affectNames[i]] = emoVec[27 + i];
  renderBars(emoVec);

  if (botHit || extracted || asking) {
    const text = botHit
      ? botHit.reply
      : extracted
        ? state.memory.formatNameAck(extracted, userHi, gender)
        : state.memory.formatNameRecall(userHi, gender);
    const src = botHit
      ? botHit.source
      : extracted
        ? "memory:ack_name"
        : "memory:recall_name";
    state.history.push([cleaned, text]);
    state.memory.observeBot(text);
    const elapsed = Math.max(0.001, (performance.now() - t0) / 1000);
    const cand = { text, meanLogprob: 0, totalScore: 0, temp: 0, stopReason: "memory", penalties: { [src]: 0 } };
    renderCandidates([cand], cand);
    els.nameBadge.textContent = `memory: ${state.memory.userName || "-"}`;
    els.latencyBadge.textContent = `latency: ${elapsed.toFixed(2)}s`;
    els.tpsBadge.textContent = `tok/s: -`;
    return { text, meta: `${src} | ${elapsed.toFixed(2)}s | val=${affect.valence >= 0 ? "+" : ""}${affect.valence.toFixed(2)}` };
  }

  const temps = candidateTemperatures(nCands, centerTemp);
  const crossIds = crossTurnPenaltyIds();
  const stopSet = new Set([state.tok.eosId, state.tok.userId, state.tok.friendId, ...state.tok.nlIds]);
  const vocabSize = state.tok.vocabSize;
  const logProbScratch = new Float32Array(vocabSize);

  const seqs = Array.from({ length: nCands }, () => prefix.slice());
  const genToks = Array.from({ length: nCands }, () => []);
  const lpSums = new Float64Array(nCands);
  const finished = new Array(nCands).fill(false);
  const stopReasons = new Array(nCands).fill("max_tokens");
  let totalStepTokens = 0;

  // Step 0 shares the exact prefill logits across all N candidates.
  const prefillOut = await runOnnxStep([prefix], emoVec, filmScaleVal);
  const prefillLogits = prefillOut.last_logits.data;

  for (let step = 0; step < maxNewTokens; step++) {
    const active = [];
    for (let i = 0; i < nCands; i++) {
      if (!finished[i]) active.push(i);
    }
    if (active.length === 0) break;

    let stepLogitsBatch = null;
    if (step > 0) {
      const batchIds = active.map((i) => seqs[i]);
      const stepOut = await runOnnxStep(batchIds, emoVec, filmScaleVal);
      stepLogitsBatch = stepOut.last_logits.data;
    }

    for (let a = 0; a < active.length; a++) {
      const i = active[a];
      const logits = new Float32Array(vocabSize);
      if (step === 0) {
        logits.set(prefillLogits);
      } else {
        logits.set(stepLogitsBatch.subarray(a * vocabSize, (a + 1) * vocabSize));
      }

      logits[0] = -1e9;
      logits[1] = -1e9;
      for (let m = 3; m < 128; m++) logits[m] = -1e9;
      if (step < 5) {
        logits[state.tok.eosId] = -1e9;
        for (const nl of state.tok.nlIds) logits[nl] = -1e9;
      }

      logSoftmaxInto(logits, logProbScratch);

      for (const cid of crossIds) {
        const v = logits[cid];
        logits[cid] = v > 0 ? v / 1.10 : v * 1.10;
      }

      const seq = seqs[i];
      const recentStart = Math.max(0, seq.length - 28);
      const seen = new Set();
      for (let k = recentStart; k < seq.length; k++) seen.add(seq[k]);
      for (const tid of seen) {
        const v = logits[tid];
        logits[tid] = v > 0 ? v / repPenalty : v * repPenalty;
      }

      const nextTok = sampleTopKTopP(logits, temps[i], topK, topP);
      totalStepTokens++;
      if (stopSet.has(nextTok)) {
        finished[i] = true;
        if (nextTok === state.tok.eosId) stopReasons[i] = "eos";
        else if (nextTok === state.tok.userId) stopReasons[i] = "[user]";
        else if (nextTok === state.tok.friendId) stopReasons[i] = "[friend]";
        else stopReasons[i] = "newline";
        continue;
      }
      genToks[i].push(nextTok);
      seqs[i].push(nextTok);
      lpSums[i] += logProbScratch[nextTok];
    }

    let finishedCount = 0;
    for (let i = 0; i < nCands; i++) {
      if (finished[i]) finishedCount++;
    }
    if (finishedCount >= Math.min(2, nCands) && step >= 16) break;
  }

  const contextUserText = [...state.history.slice(-3).map((p) => p[0]), cleaned].join(" ");
  const scored = [];
  for (let i = 0; i < nCands; i++) {
    let text = state.tok.decode(genToks[i], true).trim();
    if (text.includes("\n")) text = text.split("\n")[0].trim();
    const mlp = genToks[i].length > 0 ? lpSums[i] / genToks[i].length : -10.0;
    if (!text) {
      scored.push({ text: "", meanLogprob: mlp, totalScore: -100, temp: temps[i], stopReason: stopReasons[i], penalties: { empty: -100 } });
    } else {
      const { score, penalties } = scoreCandidate(text, mlp, cleaned, userHi, contextUserText, gender, affect);
      scored.push({ text, meanLogprob: mlp, totalScore: score, temp: temps[i], stopReason: stopReasons[i], penalties });
    }
  }

  let best = scored[0];
  for (const c of scored) {
    if (c.totalScore > best.totalScore) best = c;
  }

  const elapsed = Math.max(0.001, (performance.now() - t0) / 1000);
  const tps = totalStepTokens / elapsed;
  state.history.push([cleaned, best.text]);
  state.memory.observeBot(best.text);

  renderCandidates(scored, best);
  els.tpsBadge.textContent = `tok/s: ${tps.toFixed(1)}`;
  els.latencyBadge.textContent = `latency: ${elapsed.toFixed(2)}s`;
  els.nameBadge.textContent = `memory: ${state.memory.userName || "-"}`;

  return {
    text: best.text,
    meta: `${state.backend} | ${elapsed.toFixed(2)}s | ${tps.toFixed(1)} tok/s | film=${filmEnabled ? "on" : "off"} | val=${affect.valence >= 0 ? "+" : ""}${affect.valence.toFixed(2)}`,
  };
}

async function init() {
  try {
    setProgress("Loading vocab_map.json...", 8);
    const vocabBytes = await fetchCachedBytes(`${MODEL_BASE}/vocab_map.json`);
    state.vocabMap = JSON.parse(new TextDecoder().decode(vocabBytes));
    renderBars(null);

    setProgress("Loading base tokenizer...", 20);
    const [tokJsonBytes, tokCfgBytes] = await Promise.all([
      fetchCachedBytes(`${MODEL_BASE}/base_tokenizer/tokenizer.json`),
      fetchCachedBytes(`${MODEL_BASE}/base_tokenizer/tokenizer_config.json`),
    ]);
    const tokJson = JSON.parse(new TextDecoder().decode(tokJsonBytes));
    const tokCfg = JSON.parse(new TextDecoder().decode(tokCfgBytes));
    const baseTok = new PreTrainedTokenizer(tokJson, tokCfg);
    state.tok = new PrunedSpokenTokenizer(baseTok, state.vocabMap);

    setProgress("Downloading friend_llm_int8.onnx...", 28);
    const modelBytes = await fetchCachedBytes(
      `${MODEL_BASE}/friend_llm_int8.onnx`,
      (loaded, total, fromCache) => {
        const frac = total > 0 ? loaded / total : 1;
        const pct = 28 + frac * 62;
        const mb = (loaded / (1024 * 1024)).toFixed(1);
        const totMb = (total / (1024 * 1024)).toFixed(1);
        setProgress(
          fromCache ? `Loaded friend_llm_int8.onnx from cache (${mb} MB)` : `Downloading friend_llm_int8.onnx (${mb} / ${totMb} MB)`,
          pct
        );
      }
    );

    setProgress("Initializing ONNX Runtime session...", 94);
    let session = null;
    let backend = "wasm";
    if (typeof navigator !== "undefined" && navigator.gpu) {
      try {
        session = await ort.InferenceSession.create(modelBytes, {
          executionProviders: ["webgpu"],
          graphOptimizationLevel: "all",
        });
        backend = "webgpu";
      } catch (e) {
        console.warn("WebGPU unavailable for INT8 graph, falling back to WASM:", e);
      }
    }
    if (!session) {
      session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      backend = "wasm";
    }

    state.session = session;
    state.backend = backend;
    const defaultN = backend === "wasm" ? "2" : "4";
    els.bonSlider.value = defaultN;
    els.bonVal.textContent = defaultN;
    els.backendBadge.textContent = `backend: ${backend}`;
    setProgress("Ready.", 100);
    els.loadPanel.classList.add("hidden");
    els.msgInput.disabled = false;
    els.sendBtn.disabled = false;
    els.msgInput.focus();
  } catch (err) {
    console.error("Failed to initialize model:", err);
    setProgress(`Load error: ${err.message}`, 0);
    els.backendBadge.textContent = "backend: error";
  }
}

els.bondSlider.addEventListener("input", () => {
  els.bondVal.textContent = els.bondSlider.value;
});
els.bonSlider.addEventListener("input", () => {
  els.bonVal.textContent = els.bonSlider.value;
});
els.tempSlider.addEventListener("input", () => {
  els.tempVal.textContent = Number(els.tempSlider.value).toFixed(2);
});

els.themeToggle.addEventListener("click", () => {
  const root = document.documentElement;
  const cur = root.getAttribute("data-theme");
  const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  if (!cur) {
    root.setAttribute("data-theme", prefersDark ? "light" : "dark");
  } else {
    root.setAttribute("data-theme", cur === "dark" ? "light" : "dark");
  }
});

els.resetBtn.addEventListener("click", () => {
  state.history = [];
  state.memory.reset();
  els.transcript.innerHTML = "";
  els.candidatesList.textContent = "No candidates generated.";
  els.nameBadge.textContent = "memory: -";
  els.tpsBadge.textContent = "tok/s: -";
  els.latencyBadge.textContent = "latency: -";
  renderBars(null);
});

els.form.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (state.busy || !state.session) return;
  const msg = els.msgInput.value.trim();
  if (!msg) return;

  state.busy = true;
  els.msgInput.value = "";
  els.msgInput.disabled = true;
  els.sendBtn.disabled = true;
  appendMessage("user", msg, "user");

  try {
    const out = await generateReply(msg);
    appendMessage("assistant", out.text, out.meta);
  } catch (err) {
    console.error("Generation error:", err);
    appendMessage("assistant", `Error: ${err.message}`, "runtime-error");
  } finally {
    state.busy = false;
    els.msgInput.disabled = false;
    els.sendBtn.disabled = false;
    els.msgInput.focus();
  }
});

init();
