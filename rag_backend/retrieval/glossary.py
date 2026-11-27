
import json
import re

from pathlib import Path
from functools import lru_cache

import snowballstemmer


GLOSSARY_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "glossary.json"
)

STEMMER = snowballstemmer.stemmer("russian")

ENDINGS = (
    "а", "я", "у", "ю", "ом",
    "ем", "е", "ы", "и", "ов", "ам", "ами", "ах"
)


@lru_cache(maxsize=1)
def load_glossary():
    with open(GLOSSARY_PATH, encoding="utf-8") as file:
        return json.load(file)


def normalize(text):
    return text.lower().replace("ё", "е")


def tokenize(text):
    return re.findall(
        r"[а-яa-z0-9]+",
        normalize(text)
    )


def get_stems(text):
    return STEMMER.stemWords(tokenize(text))


def contains_phrase(tokens, phrase):
    size = len(phrase)

    if size == 0:
        return False

    return any(
        tokens[i:i + size] == phrase
        for i in range(len(tokens) - size + 1)
    )


@lru_cache(maxsize=1)
def prepare_glossary():
    prepared = []

    for abbreviation, meaning in load_glossary().items():
        suffix = ""

        if re.fullmatch(r"[А-ЯЁ]{2,}", abbreviation):
            endings = "|".join(ENDINGS)
            suffix = rf"(?:-?(?:{endings}))?"

        pattern = re.compile(
            rf"(?<!\w){re.escape(abbreviation)}{suffix}(?!\w)",
            re.IGNORECASE
        )

        prepared.append({
            "abbreviation": abbreviation,
            "meaning": meaning,
            "pattern": pattern,
            "stems": get_stems(meaning)
        })

    return prepared


def expand_text(text):
    if not text:
        return text

    stems = get_stems(text)
    additions = []

    for item in prepare_glossary():
        has_abbreviation = bool(
            item["pattern"].search(text)
        )

        has_meaning = contains_phrase(
            stems,
            item["stems"]
        )

        if has_abbreviation and not has_meaning:
            additions.append(item["meaning"])

        elif has_meaning and not has_abbreviation:
            additions.append(item["abbreviation"])

    additions = list(dict.fromkeys(additions))

    if additions:
        return text + "\n" + "; ".join(additions)

    return text
