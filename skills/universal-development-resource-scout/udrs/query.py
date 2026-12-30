"""Turn a sentence, in English or Portuguese, into the few keywords a search API can match."""

from __future__ import annotations

import re
import unicodedata

# Words that describe the request itself, not the thing being searched for.
NOISE = {
    "a", "an", "and", "the", "to", "for", "of", "with", "in", "on", "my", "i", "need", "want", "find",
    "library", "libraries", "package", "sdk", "crate", "dependency", "framework", "resource", "tool",
    "lightweight", "light", "small", "fast", "good", "best", "free", "commercial", "use", "read", "that",
    "um", "uma", "uns", "o", "os", "as", "de", "da", "do", "das", "dos", "para", "pra", "com", "em", "no",
    "na", "que", "por", "eu", "preciso", "quero", "ache", "procure", "biblioteca", "bibliotecas",
    "pacote", "ferramenta", "leve", "rapida", "rapido", "boa", "bom", "gratis", "comercial", "uso", "ler",
    "python", "rust", "node", "nodejs", "node.js", "golang", "javascript", "typescript", "java", "linux", "windows", "macos", "android", "ios",
}
TRANSLATE = {
    "imagem": "image", "imagens": "image", "icone": "icon", "icones": "icon", "textura": "texture",
    "texturas": "texture", "foto": "photo", "fotos": "photo", "ilustracao": "illustration",
    "processar": "processing", "processamento": "processing", "audio": "audio", "som": "sound",
    "video": "video", "jogo": "game", "jogos": "game", "arquivo": "file", "arquivos": "file",
    "grafico": "chart", "graficos": "chart", "banco": "database", "dados": "data", "rede": "network",
    "compressao": "compression", "criptografia": "cryptography", "fonte": "font", "fontes": "font",
}
GITHUB_LANGUAGES = {"Python": "python", "Rust": "rust", "JavaScript": "javascript",
                    "TypeScript": "typescript", "Java": "java", "Go": "go", "C++": "cpp", "C#": "csharp"}


def plain(text: str) -> str:
    """Lowercase without accents."""
    return "".join(c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c))


def keywords(query: str, limit: int = 4) -> str:
    words = query.split()
    if len(words) <= 1:  # probably an exact package name
        return query.strip()
    found: list[str] = []
    for word in re.findall(r"[a-z0-9+#][a-z0-9+#._-]*", plain(query)):
        word = word.rstrip("._-")
        if word in NOISE:
            continue
        word = TRANSLATE.get(word, word)
        if word and word not in found:
            found.append(word)
    return " ".join(found[:limit]) or query.strip()


def provider_query(query: str, languages: list[str], provider: str) -> str:
    if provider == "pypi":  # exact-name lookup: never guess a name from a sentence
        return query
    terms = keywords(query)
    if provider == "github" and len(languages) == 1 and languages[0] in GITHUB_LANGUAGES:
        terms += f" language:{GITHUB_LANGUAGES[languages[0]]}"
    return terms
