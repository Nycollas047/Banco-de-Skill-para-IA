#!/usr/bin/env python3
"""Count words and tokens deterministically, to check a decomposition. Never runs the input."""

from __future__ import annotations

import argparse
import io
import json
import keyword
import re
import sys
import tokenize
import unicodedata
from collections import Counter

LEXICAL = re.compile(
    r"https?://\S*[\w/=]|www\.\S*[\w/=]|[\w.+-]+@[\w-]+(?:\.[\w-]+)+"  # addresses
    r"|\d{1,2}/\d{1,2}(?:/\d{2,4})?|\d{1,2}:\d{2}(?::\d{2})?"  # dates and times
    r"|\d{1,2}h(?:\d{2}(?:min)?)?(?!\w)"  # Portuguese times: 12h, 12h30
    r"|(?:[^\W\d_]\.){1,}[^\W\d_](?=\.)"  # acronyms such as E.U.A. (the last dot stays punctuation)
    r"|\d+(?:\.?[\u00ba\u00aa])"  # ordinals: 1\u00ba, 2\u00aa, 3.\u00ba
    r"|R\$|\d+(?:[.,]\d+)*%?"
    r"|\w+(?:[-'\u2019]\w+)*|[^\w\s]+"
)
# Characters that only modify the symbol before them (emoji joiner, variation, skin tone).
JOINERS = {"\u200d", "\ufe0f", "\ufe0e", "\u20e3"} | {chr(c) for c in range(0x1F3FB, 0x1F400)}
# Scripts written without spaces between words cannot be segmented here.
NO_SPACES = re.compile(r"[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u9fff]")
FLAG = range(0x1F1E6, 0x1F200)  # regional indicators: two of them make one flag
DELIMITERS = {"(", ")", "[", "]", "{", "}", ",", ":", ";"}


def word_shadow(text: str) -> str:
    """Same length as text, with marks that belong inside a word replaced by a letter.

    Python's \\w does not match combining marks (Hindi and Arabic vowels) or the
    zero-width joiners used inside words, so matching happens on this copy.
    """
    shadow = list(text)
    for i in range(1, len(shadow)):
        ch = text[i]
        inside = shadow[i - 1].isalpha()
        if inside and ch not in JOINERS and unicodedata.category(ch) in ("Mn", "Mc"):
            shadow[i] = "a"
        elif inside and ch in "\u200c\u200d" and i + 1 < len(text) and text[i + 1].isalpha():
            shadow[i] = "a"
    return "".join(shadow)


def split_marks(chunk: str) -> tuple[list[str], list[str]]:
    """Separate punctuation runs from symbols, keeping each emoji sequence whole."""
    punctuation: list[str] = []
    symbols: list[str] = []
    previous = None
    for ch in chunk:
        flag_pair = (previous == "symbol" and ord(ch) in FLAG and len(symbols[-1]) == 1 and ord(symbols[-1]) in FLAG)
        if flag_pair or (symbols and previous == "symbol" and (ch in JOINERS or symbols[-1].endswith("\u200d"))):
            symbols[-1] += ch
        elif unicodedata.category(ch).startswith("S"):
            symbols.append(ch)
            previous = "symbol"
        elif previous == "punctuation":
            punctuation[-1] += ch
        else:
            punctuation.append(ch)
            previous = "punctuation"
    return punctuation, symbols


def text_inventory(text: str) -> dict:
    words, punctuation, symbols = [], [], []
    normalized = unicodedata.normalize("NFC", text)
    for match in LEXICAL.finditer(word_shadow(normalized)):
        item = normalized[match.start():match.end()]
        if item == "R$" or any(ch.isalnum() for ch in item):
            words.append(item)
        else:
            marks, found = split_marks(item)
            punctuation.extend(marks)
            symbols.extend(found)
    warning = None
    if NO_SPACES.search(text):
        warning = "text has a script without spaces; segment it by hand"
    return {
        "mode": "text",
        "words": words,
        "word_count": len(words),
        "distinct_forms": len({word.casefold() for word in words}),
        "punctuation_groups": punctuation,
        "punctuation_group_count": len(punctuation),
        "symbols": symbols,
        "symbol_count": len(symbols),
        "warning": warning,
    }


def python_inventory(source: str) -> dict:
    lines = source.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    f_start = getattr(tokenize, "FSTRING_START", None)
    f_end = getattr(tokenize, "FSTRING_END", None)
    tokens, depth, begin, error = [], 0, None, None
    line_start = True  # true until the first token of a logical line
    soft: set[str] = set()
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == f_start and f_start is not None:
                if depth == 0:
                    begin = tok.start
                depth += 1
                continue
            if depth:
                if tok.type == f_end:
                    depth -= 1
                    if depth == 0:
                        a = offsets[begin[0] - 1] + begin[1]
                        b = offsets[tok.end[0] - 1] + tok.end[1]
                        tokens.append((source[a:b], "literal_string", begin[0]))
                continue
            if tok.type in (tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT):
                line_start = True
                continue
            first, line_start = line_start, line_start and tok.type in (tokenize.NL, tokenize.COMMENT)
            if tok.string in {"$", "!", "?", "`"}:
                kind = "uncertain"
            elif tok.string == "..." or (tok.string == "@" and first):
                kind = "language_specific"
            elif tok.type == tokenize.NAME:
                kind = "keyword" if keyword.iskeyword(tok.string) else "identifier"
                if tok.string in ("match", "case", "type"):
                    soft.add(tok.string)
            elif tok.type == tokenize.OP:
                kind = "delimiter" if tok.string in DELIMITERS else "operator"
            elif tok.type == tokenize.NUMBER:
                kind = "literal_numeric"
            elif tok.type == tokenize.STRING:
                kind = "literal_string"
            elif tok.type == tokenize.COMMENT:
                kind = "comment"
            elif tok.type == tokenize.ERRORTOKEN and tok.string.strip():
                kind = "uncertain"
            else:
                continue
            tokens.append((tok.string, kind, tok.start[0]))
    except (tokenize.TokenError, SyntaxError) as exc:
        error = str(exc)
    return {
        "mode": "python",
        "tokens": [{"position": i, "token": t, "type": k, "line": n} for i, (t, k, n) in enumerate(tokens, 1)],
        "token_count": len(tokens),
        "distinct_spellings": len({t for t, _, _ in tokens}),
        "count_by_type": dict(Counter(k for _, k, _ in tokens)),
        "warning": f"incomplete or invalid source, inventory may be partial: {error}" if error else (
            f"soft keywords counted as identifiers, check their use: {', '.join(sorted(soft))}" if soft else None),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("text", "python"))
    parser.add_argument("file", nargs="?", default="-", help="input file, or - for standard input")
    parser.add_argument("--consent", action="store_true", help="the user explicitly agreed to code analysis")
    args = parser.parse_args(argv)
    if args.mode == "python" and not args.consent:
        print("code analysis needs the user's explicit consent first (--consent)", file=sys.stderr)
        return 2
    if args.file == "-":
        source = sys.stdin.read()
    else:
        with open(args.file, encoding="utf-8-sig") as stream:
            source = stream.read()
    report = text_inventory(source) if args.mode == "text" else python_inventory(source)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
