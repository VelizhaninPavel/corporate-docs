import re
from functools import cache
from pathlib import Path


PROJECT_MANAGER = re.compile(
    r"\b(?:проджект[\s-]*менеджер\w*|project[\s-]*manager\w*|менеджер\w*\s+проект\w*)\b",
    re.IGNORECASE,
)


def expand_role_query(text: str) -> str:
    if PROJECT_MANAGER.search(text):
        text += "\nРП руководитель проекта"
        if re.search(r"\bподключ\w*", text, re.IGNORECASE):
            text += " назначение руководителя проекта"
    return text


@cache
def load_glossary() -> tuple[dict[str, tuple[str, str]], re.Pattern[str]]:
    aliases = {}
    for line in Path(__file__).with_suffix(".tsv").read_text(encoding="utf-8").splitlines():
        names, meaning = line.split("\t", 1)
        for name in names.split(", "):
            aliases[name.casefold()] = (names, meaning)

    alternatives = "|".join(re.escape(name) for name in sorted(aliases, key=len, reverse=True))
    pattern = re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)", re.IGNORECASE)
    return aliases, pattern


def expand_for_bm25(text: str) -> str:
    aliases, pattern = load_glossary()
    expansions = {}
    for match in pattern.finditer(text):
        token = match.group()
        # Lowercase «по» is an ordinary Russian preposition.
        if token.casefold() == "по" and token != "ПО":
            continue
        names, meaning = aliases[token.casefold()]
        expansions[names] = meaning
    return "\n".join([text, *(f"{names} {meaning}" for names, meaning in expansions.items())])
