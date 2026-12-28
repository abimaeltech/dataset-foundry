"""Lightweight deterministic language identification and code detection."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

from dataset_foundry.models import Document, DropEvent
from dataset_foundry.textutil import char_ngrams, tokenize_words

SUPPORTED_LANGUAGES = ("en", "pt", "es", "fr", "de", "code")

_STOPWORDS: dict[str, frozenset[str]] = {
    "en": frozenset(
        {
            "the",
            "and",
            "of",
            "to",
            "a",
            "in",
            "is",
            "that",
            "for",
            "on",
            "with",
            "as",
            "was",
            "are",
            "this",
            "be",
            "by",
            "from",
            "or",
            "an",
            "it",
            "at",
            "which",
            "not",
            "have",
            "has",
            "had",
            "were",
            "their",
            "they",
            "you",
            "we",
            "but",
            "can",
            "will",
            "would",
            "there",
            "about",
            "into",
            "than",
            "then",
            "them",
            "these",
            "those",
            "its",
            "also",
            "more",
            "other",
        }
    ),
    "pt": frozenset(
        {
            "de",
            "a",
            "o",
            "que",
            "e",
            "do",
            "da",
            "em",
            "um",
            "para",
            "é",
            "com",
            "não",
            "uma",
            "os",
            "no",
            "se",
            "na",
            "por",
            "mais",
            "as",
            "dos",
            "como",
            "mas",
            "foi",
            "ao",
            "das",
            "tem",
            "à",
            "seu",
            "sua",
            "ou",
            "ser",
            "quando",
            "muito",
            "há",
            "nos",
            "já",
            "está",
            "eu",
            "também",
            "só",
            "pelo",
            "pela",
            "até",
            "isso",
            "ela",
            "entre",
            "depois",
            "sem",
            "mesmo",
            "aos",
            "ter",
            "seus",
            "quem",
            "nas",
            "me",
            "esse",
            "eles",
            "estão",
            "você",
            "tinha",
            "foram",
            "essa",
            "num",
            "nem",
            "suas",
            "meu",
            "às",
            "minha",
            "têm",
            "numa",
            "pelos",
            "elas",
            "havia",
            "seja",
            "qual",
            "será",
            "nós",
            "tenho",
            "lhe",
            "deles",
            "essas",
            "esses",
            "pelas",
            "este",
            "fosse",
            "dele",
            "tu",
            "te",
            "vocês",
            "vos",
            "lhes",
            "meus",
            "minhas",
            "teu",
            "tua",
            "teus",
            "tuas",
            "nosso",
            "nossa",
            "nossos",
            "nossas",
            "dela",
            "delas",
            "esta",
            "estes",
            "estas",
            "aquele",
            "aquela",
            "aqueles",
            "aquelas",
            "isto",
            "aquilo",
            "estou",
            "estamos",
            "estive",
            "esteve",
            "estivemos",
            "estiveram",
            "estava",
            "estávamos",
            "estavam",
            "estivera",
            "estivéramos",
            "esteja",
            "estejamos",
            "estejam",
            "estivesse",
            "estivéssemos",
            "estivessem",
            "hei",
            "havemos",
            "hão",
            "houve",
            "houvemos",
            "houveram",
            "houvera",
            "houvéramos",
            "haja",
            "hajamos",
            "hajam",
            "houvesse",
            "houvéssemos",
            "houvessem",
            "houver",
            "houvermos",
            "houverem",
            "houverei",
            "houverá",
            "houveremos",
            "houverão",
            "houveria",
            "houveríamos",
            "houveriam",
            "sou",
            "somos",
            "são",
            "era",
            "éramos",
            "eram",
            "fui",
            "fomos",
            "fora",
            "fôramos",
            "sejamos",
            "sejam",
            "fôssemos",
            "fossem",
            "for",
            "formos",
            "forem",
            "serei",
            "seremos",
            "serão",
            "seria",
            "seríamos",
            "seriam",
            "temos",
            "tém",
            "tínhamos",
            "tinham",
            "tive",
            "teve",
            "tivemos",
            "tiveram",
            "tivera",
            "tivéramos",
            "tenha",
            "tenhamos",
            "tenham",
            "tivesse",
            "tivéssemos",
            "tivessem",
            "tiver",
            "tivermos",
            "tiverem",
            "terei",
            "terá",
            "teremos",
            "terão",
            "teria",
            "teríamos",
            "teriam",
        }
    ),
    "es": frozenset(
        {
            "de",
            "la",
            "que",
            "el",
            "en",
            "y",
            "a",
            "los",
            "del",
            "se",
            "las",
            "por",
            "un",
            "para",
            "con",
            "no",
            "una",
            "su",
            "al",
            "lo",
            "como",
            "más",
            "pero",
            "sus",
            "le",
            "ya",
            "o",
            "este",
            "sí",
            "porque",
            "esta",
            "entre",
            "cuando",
            "muy",
            "sin",
            "sobre",
            "también",
            "me",
            "hasta",
            "hay",
            "donde",
            "quien",
            "desde",
            "todo",
            "nos",
            "durante",
            "todos",
            "uno",
            "les",
            "ni",
            "contra",
            "otros",
            "ese",
            "eso",
            "ante",
            "ellos",
            "e",
            "esto",
            "mí",
            "antes",
            "algunos",
            "qué",
            "unos",
            "yo",
            "otro",
            "otras",
            "otra",
            "él",
            "tanto",
            "esa",
            "estos",
            "mucho",
            "quienes",
            "nada",
            "muchos",
            "cual",
            "poco",
            "ella",
            "estar",
            "estas",
            "algo",
            "nosotros",
            "mi",
            "mis",
            "tú",
            "te",
            "ti",
            "tu",
            "tus",
            "ellas",
            "nosotras",
            "vosotros",
            "vosotras",
            "os",
            "mío",
            "mía",
            "míos",
            "mías",
            "tuyo",
            "tuya",
            "tuyos",
            "tuyas",
            "suyo",
            "suya",
            "suyos",
            "suyas",
            "nuestro",
            "nuestra",
            "nuestros",
            "nuestras",
            "vuestro",
            "vuestra",
            "vuestros",
            "vuestras",
            "esos",
            "esas",
            "estoy",
            "estás",
            "está",
            "estamos",
            "estáis",
            "están",
            "esté",
            "estés",
            "estemos",
            "estéis",
            "estén",
            "estaré",
            "estarás",
            "estará",
            "estaremos",
            "estaréis",
            "estarán",
        }
    ),
    "fr": frozenset(
        {
            "de",
            "la",
            "le",
            "et",
            "les",
            "des",
            "en",
            "un",
            "une",
            "du",
            "que",
            "est",
            "dans",
            "pour",
            "qui",
            "pas",
            "sur",
            "ce",
            "il",
            "au",
            "plus",
            "par",
            "avec",
            "se",
            "son",
            "sont",
            "ou",
            "mais",
            "comme",
            "on",
            "tout",
            "nous",
            "sa",
            "fait",
            "été",
            "aussi",
            "leur",
            "bien",
            "peut",
            "ces",
            "aux",
            "cette",
            "ses",
            "entre",
            "sans",
            "même",
            "y",
            "dont",
            "où",
            "elle",
            "donc",
            "lui",
            "si",
            "notre",
            "vous",
            "je",
            "tu",
            "ils",
            "elles",
            "mon",
            "ton",
            "ma",
            "ta",
            "mes",
            "tes",
            "nos",
            "vos",
            "leurs",
            "quel",
            "quelle",
            "quels",
            "quelles",
            "ceci",
            "cela",
            "ça",
            "être",
            "avoir",
            "faire",
            "dire",
            "aller",
            "voir",
            "savoir",
            "pouvoir",
            "falloir",
            "vouloir",
            "venir",
            "devoir",
            "prendre",
            "trouver",
            "donner",
            "parler",
            "aimer",
            "passer",
            "mettre",
        }
    ),
    "de": frozenset(
        {
            "der",
            "die",
            "und",
            "in",
            "den",
            "von",
            "zu",
            "das",
            "mit",
            "sich",
            "des",
            "auf",
            "für",
            "ist",
            "im",
            "dem",
            "nicht",
            "ein",
            "eine",
            "als",
            "auch",
            "es",
            "an",
            "werden",
            "aus",
            "er",
            "hat",
            "dass",
            "sie",
            "nach",
            "wird",
            "bei",
            "einer",
            "um",
            "am",
            "sind",
            "noch",
            "wie",
            "einem",
            "über",
            "einen",
            "so",
            "zum",
            "war",
            "haben",
            "nur",
            "oder",
            "aber",
            "vor",
            "zur",
            "bis",
            "mehr",
            "durch",
            "man",
            "sein",
            "wurde",
            "sei",
            "prozent",
            "hatte",
            "kann",
            "gegen",
            "vom",
            "können",
            "schon",
            "wenn",
            "habe",
            "seine",
            "ihre",
            "dann",
            "unter",
            "wir",
            "soll",
            "ich",
            "eines",
            "jahr",
            "zwei",
            "diese",
            "dieser",
            "dieses",
            "wieder",
            "keine",
            "uhr",
            "seiner",
            "worden",
            "will",
            "zwischen",
            "immer",
            "millionen",
            "was",
            "sagte",
        }
    ),
}

_TRAINING_TEXTS: dict[str, str] = {
    "en": (
        "The committee published a detailed report about the new training corpus. "
        "Researchers compared several filtering strategies and found that careful "
        "deduplication improved downstream evaluation. This article explains how "
        "quality heuristics, language identification, and benchmark decontamination "
        "work together in a practical data pipeline. The results were consistent "
        "across multiple random seeds and held-out validation sets."
    ),
    "pt": (
        "O comitê publicou um relatório detalhado sobre o novo corpus de treinamento. "
        "Os pesquisadores compararam várias estratégias de filtragem e descobriram que "
        "a deduplicação cuidadosa melhorou a avaliação posterior. Este artigo explica "
        "como heurísticas de qualidade, identificação de idioma e descontaminação de "
        "benchmarks funcionam juntas em um pipeline prático de dados. Os resultados "
        "foram consistentes em várias sementes aleatórias e conjuntos de validação."
    ),
    "es": (
        "El comité publicó un informe detallado sobre el nuevo corpus de entrenamiento. "
        "Los investigadores compararon varias estrategias de filtrado y descubrieron que "
        "la deduplicación cuidadosa mejoró la evaluación posterior. Este artículo explica "
        "cómo las heurísticas de calidad, la identificación de idioma y la descontaminación "
        "de benchmarks funcionan juntas en un pipeline práctico de datos. Los resultados "
        "fueron consistentes en varias semillas aleatorias y conjuntos de validación."
    ),
    "fr": (
        "Le comité a publié un rapport détaillé sur le nouveau corpus d'entraînement. "
        "Les chercheurs ont comparé plusieurs stratégies de filtrage et ont constaté que "
        "une déduplication soigneuse améliorait l'évaluation en aval. Cet article explique "
        "comment les heuristiques de qualité, l'identification de langue et la "
        "décontamination des benchmarks fonctionnent ensemble dans un pipeline de données. "
        "Les résultats étaient cohérents sur plusieurs graines aléatoires."
    ),
    "de": (
        "Der Ausschuss veröffentlichte einen ausführlichen Bericht über den neuen "
        "Trainingskorpus. Die Forscher verglichen mehrere Filterstrategien und stellten "
        "fest, dass sorgfältige Deduplizierung die nachgelagerte Bewertung verbesserte. "
        "Dieser Artikel erklärt, wie Qualitätsheuristiken, Spracherkennung und die "
        "Dekontamination von Benchmarks in einer praktischen Datenpipeline zusammenwirken. "
        "Die Ergebnisse waren über mehrere Zufallsstartwerte hinweg konsistent."
    ),
}

_CODE_KEYWORDS = frozenset(
    {
        "def",
        "class",
        "import",
        "from",
        "return",
        "function",
        "const",
        "let",
        "var",
        "public",
        "static",
        "void",
        "include",
        "lambda",
        "async",
        "await",
        "yield",
        "package",
        "struct",
        "impl",
        "fn",
        "println",
        "printf",
        "endif",
        "elif",
        "except",
        "finally",
        "namespace",
        "typedef",
        "nullptr",
        "console",
        "require",
        "module",
        "exports",
        "interface",
        "implements",
        "extends",
        "override",
        "template",
        "typename",
    }
)

_CODE_SYMBOLS = frozenset("{}[]();=<>|&!")


@dataclass(slots=True)
class LanguageGuess:
    language: str
    confidence: float
    scores: dict[str, float]


@dataclass(slots=True)
class LanguageFilterConfig:
    allowed_languages: tuple[str, ...] = ("en",)
    min_confidence: float = 0.18
    detect_code: bool = True
    allow_unknown: bool = False


@dataclass(slots=True)
class LanguageFilterResult:
    kept: list[Document]
    dropped: list[DropEvent]


def _trigram_profile(text: str) -> Counter[str]:
    return Counter(char_ngrams(text, 3, pad=True))


def _cosine(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    keys = set(a) | set(b)
    dot = sum(a[k] * b[k] for k in keys)
    na = sum(v * v for v in a.values()) ** 0.5
    nb = sum(v * v for v in b.values()) ** 0.5
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


@lru_cache(maxsize=1)
def _language_profiles() -> dict[str, Counter[str]]:
    return {lang: _trigram_profile(text) for lang, text in _TRAINING_TEXTS.items()}


def code_score(text: str) -> float:
    """Return a deterministic score in [0, 1] estimating whether text is source code."""
    if not text.strip():
        return 0.0
    tokens = tokenize_words(text, lowercase=True)
    keyword_hits = sum(1 for token in tokens if token in _CODE_KEYWORDS)
    symbol_hits = sum(1 for ch in text if ch in _CODE_SYMBOLS)
    lines = [line for line in text.splitlines() if line.strip()]
    indented = sum(1 for line in lines if line.startswith((" ", "\t")))
    keyword_ratio = keyword_hits / max(len(tokens), 1)
    symbol_ratio = symbol_hits / max(len(text), 1)
    indent_ratio = indented / max(len(lines), 1)
    score = 0.50 * min(1.0, keyword_ratio * 6.0)
    score += 0.35 * min(1.0, symbol_ratio * 8.0)
    score += 0.15 * indent_ratio
    return min(1.0, score)


def identify_language(text: str, *, detect_code: bool = True) -> LanguageGuess:
    """Identify language using stopword overlap and character-trigram profiles."""
    if detect_code:
        cscore = code_score(text)
        if cscore >= 0.55:
            scores = {lang: 0.0 for lang in SUPPORTED_LANGUAGES}
            scores["code"] = cscore
            return LanguageGuess(language="code", confidence=cscore, scores=scores)

    tokens = tokenize_words(text, lowercase=True)
    token_count = max(len(tokens), 1)
    trigrams = _trigram_profile(text)
    profiles = _language_profiles()

    scores: dict[str, float] = {}
    for lang in ("en", "pt", "es", "fr", "de"):
        stop = _STOPWORDS[lang]
        stop_hits = sum(1 for token in tokens if token in stop)
        stop_score = stop_hits / token_count
        trigram_score = _cosine(trigrams, profiles[lang])
        scores[lang] = 0.55 * stop_score + 0.45 * trigram_score

    if detect_code:
        scores["code"] = code_score(text)
    else:
        scores["code"] = 0.0

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    best_lang, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    # Confidence combines absolute score and margin over the runner-up.
    margin = max(0.0, best_score - second_score)
    confidence = min(1.0, 0.65 * best_score + 0.35 * (margin / max(best_score, 1e-9)))
    if best_score < 0.08:
        return LanguageGuess(language="unknown", confidence=best_score, scores=scores)
    return LanguageGuess(language=best_lang, confidence=confidence, scores=scores)


def apply_language_filter(
    documents: Sequence[Document],
    config: LanguageFilterConfig | None = None,
) -> LanguageFilterResult:
    cfg = config or LanguageFilterConfig()
    allowed = {lang.casefold() for lang in cfg.allowed_languages}
    kept: list[Document] = []
    dropped: list[DropEvent] = []
    for doc in documents:
        guess = identify_language(doc.text, detect_code=cfg.detect_code)
        annotated = Document(
            id=doc.id,
            text=doc.text,
            metadata={
                **doc.metadata,
                "language": guess.language,
                "language_confidence": round(guess.confidence, 4),
            },
        )
        if guess.language == "unknown":
            if cfg.allow_unknown:
                kept.append(annotated)
            else:
                dropped.append(
                    DropEvent(
                        doc_id=doc.id,
                        reason="language_unknown",
                        detail=f"confidence={guess.confidence:.4f}",
                    )
                )
            continue
        if guess.confidence < cfg.min_confidence:
            dropped.append(
                DropEvent(
                    doc_id=doc.id,
                    reason="language_low_confidence",
                    detail=f"language={guess.language};confidence={guess.confidence:.4f}",
                )
            )
            continue
        if guess.language not in allowed:
            dropped.append(
                DropEvent(
                    doc_id=doc.id,
                    reason="language_not_allowed",
                    detail=f"language={guess.language}",
                )
            )
            continue
        kept.append(annotated)
    return LanguageFilterResult(kept=kept, dropped=dropped)
