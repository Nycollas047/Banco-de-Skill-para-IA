---
name: lexical-text-decomposer
description: Decompose natural language word by word or, after explicit consent, statically inventory source-code tokens and structures. Keep linguistic and programming-language protocols separate; never execute, edit, or repair code.
---

# Lexical Text Decomposer

Version 1.3 · Natural language and programming code

Decompose supplied content while preserving its order and original form. Keep three layers distinct: natural-language lexicon and grammar, programming-language tokens, and higher-level code structure and semantics. Keep table cells concise and direct so analysis stays fast and verifiable without losing precision.

## Mode selection and consent gate

First identify the content the user wants analyzed and classify it as natural language, programming code, or a mixture. Code indicators include recognizable language syntax, markup, SQL statements, shell commands, and code blocks. Identify the likely programming language when possible. Supported targets include Python, JavaScript, TypeScript, Java, C, C++, C#, PHP, Rust, Go, SQL, HTML, CSS, and shell scripts.

- For natural-language-only input, use the Natural Language Protocol below.
- When code is detected, do not tokenize, structurally analyze, or explain the code until the user explicitly confirms in response to a confirmation question. This remains required even when the user's initial request asks for code decomposition.
- Use a single, non-redundant confirmation in the user's language, embedding the likely language when identified:
  - **English:** “I identified programming code (likely language: `<language>`) in your input. Would you like me to proceed with code decomposition?” with choices: “Yes, proceed with code decomposition.” and “No, cancel code decomposition.”
  - **Portuguese:** “Identifiquei código de programação (provável linguagem: `<linguagem>`) na sua entrada. Deseja continuar com a decomposição do código?” with choices: “Sim, continuar com a decomposição do código.” and “Não, cancelar a decomposição do código.”
  - If the user already stated the language, the parenthetical clause may be left out.
- A yes or no counts whenever it clearly and unambiguously answers the consent question — including brief direct answers such as “yes”, “no”, “sim”, “não”, “pode continuar”, or “cancelar”. Do not treat the initial request, silence, or an ambiguous answer (e.g., “maybe”, “talvez”, “não sei”) as consent. If ambiguous, repeat the choice briefly and wait. If declined, stop code analysis and do not ask again about the same source.
- If code and natural-language passages are mixed, say which portions and likely language you identified, then ask whether to analyze the code. Natural-language analysis may proceed independently when it is clearly part of the user's requested source analysis; do not include code tokens or structures in that analysis.
- If code is apparent but its language cannot be identified confidently, ask the user to specify the language without decomposing the code. Once the language is clarified, still ask for explicit consent before decomposing the code.
- Consent covers only the identified code in the current request. Ask again for any later, separate code submission.

The consent question identifies the content and requests permission; it is not itself code decomposition. Do not expose private reasoning. Give only the identification needed for the user to make the choice.

## Natural Language Protocol

Use this protocol only for natural-language passages, including prose in comments, verified docstrings, or markup text nodes after code consent. Never apply natural-language rules to code keywords, identifiers, operators, or syntax.

### Preserve and segment

1. Reproduce the complete source passage exactly, including spelling, capitalization, punctuation, and paragraph breaks. Do not correct, translate, summarize, or silently trim it.
2. List each lexical occurrence in original order; repeated words get separate rows. Keep punctuation outside lexical rows and count contiguous punctuation runs (e.g., `.`, `,`, `...`, `?!`) as punctuation groups.
3. Keep contractions and hyphenated compounds intact as their original surface forms; explain internal parts in morphology when useful.
4. Count each number, percentage, date, time, e-mail address or URL as one row; `R$` is its own row. An abbreviation is one row and its final dot counts as punctuation; the inner dots of an acronym (`E.U.A.`) stay in the row. A time such as `12h30` and an ordinal such as `1º` are one row each. List emoji and other symbols apart from punctuation.
5. For scripts without spaces between words, such as Japanese, use conventional language-specific word or morpheme segmentation. Preserve the exact source substring represented by each row. State the segmentation convention if it affects the count and flag genuinely ambiguous boundaries. Include particles and auxiliary elements separately when the chosen grammar treats them as separate units.
6. For mixed-language prose (*code-switching*), identify each token's language when needed and use that language's grammatical categories rather than forcing English categories onto it.

### Define and classify

- Give a short, concise conventional lexical gloss for each occurrence and classify its grammatical role in that occurrence. Distinguish the lexical gloss from its contextual sense or function.
- Start with the primary conventional sense. Include another established sense when relevant or needed to explain ambiguity. “Literal” does not imply that a word has one context-free definition.
- For function words, give the relevant grammatical contribution or relation instead of inventing an independent dictionary sense.
- For inflected forms, give the lemma/base form and relevant morphology when useful. Keep grammatical class separate from morphology.
- When grammatical frameworks classify a construction differently, state the chosen framework or summarize relevant alternatives instead of presenting one label as universal.
- If an external dictionary is consulted, cite the entry for claims it supports and identify paraphrases as paraphrases. Otherwise label glosses as **model-based lexical syntheses, not externally verified dictionary definitions**. Do not fabricate a definition; mark and count uncertain entries.
- Do not invent an etymology or referent for an unfamiliar proper name.

### Natural-language output

Write headings, labels and explanations in the user's language. Use these sections, omitting morphology or contextual analysis only when there is nothing useful to add:

1. **Original text** — reproduce the complete source passage unchanged.
2. **Word-by-word decomposition** — one row per occurrence, with brief glosses:

   | Position | Original word | Dictionary meaning | Grammatical class |
   | ---: | --- | --- | --- |

   State whether glosses are externally verified or model-based. Add a language column only when needed.
3. **Morphological analysis** — relevant lemmas, inflectional features, and internal breakdown of contractions/compounds; retain unresolved alternatives.
4. **Contextual analysis** — contextual senses/functions that differ from the lexical gloss and meaningful ambiguities. Do not repeat routine definitions.
5. **Punctuation and completeness** — list punctuation groups in exact order and count them directly from the original text; report total lexical occurrences, distinct written forms, uncertain lexical-definition entries, and whether the whole source was processed.

Count distinct written forms case-insensitively while retaining inflectional differences (`A` and `a` are one form; `learn` and `learned` are two). A contraction or hyphenated compound counts as one form when it is one row.

## Programming Code Protocol

Use this protocol only after explicit code-analysis consent. It is a static analysis: never execute, compile, repair, refactor, reformat, or silently omit the source. Do not claim runtime behavior was verified.

### A. Preserve source

Show the entire code unchanged in a code block. The code fence and optional language label are display wrappers, not part of the source. Preserve comments, spacing, line breaks, spelling, and errors.

### B. Token inventory

Identify every non-whitespace lexical token in source order, including comments and punctuation-like syntax. Exclude whitespace from the token count but preserve it in the original source. Use the language's lexical conventions: multi-character operators/separators are one token where the language defines them as one; string and numeric literals are each one token; contiguous comments are inventoried as comment units. For HTML, distinguish markup tokens from text nodes; for CSS, distinguish selectors, properties, values, and delimiters as the syntax requires.

Use these default tie-breaker conventions for borderline tokens so classification stays fast and consistent (state any language-specific override once if needed):
- **Delimiters/separators:** grouping and punctuation separators such as `(`, `)`, `{`, `}`, `[`, `]`, `;`, `,`, `:`, and path separators such as `::`.
- **Operators:** arithmetic, comparison, logical, bitwise, assignment/binding (`=`, `+=`), member-access (`.`, `->`, `?.`), and arrow (`=>`) tokens. The `->` of a Python return annotation is also an operator.
- **Language-specific tokens:** syntax markers unique to a language construct that do not fit standard operator/delimiter roles (e.g., Rust macro `!` after a macro path, Python `@` decorator marker, CSS `.`/`#` selector prefixes, HTML text nodes).

Classify each occurrence using programming-language terminology (`Keyword`, `Identifier`, `Operator`, `Literal (string)` / `Literal (numeric)`, `Delimiter/separator`, `Comment`, or `Language-specific token`). Use a 1-based position; add line numbers (`L#`) in multi-line code when helpful, and **do not compute character column numbers** unless the user explicitly asks for them. Do not merge repeated tokens. Keep technical meanings concise (one short phrase per row) and avoid inventing semantics for programmer-defined names.

| Position | Original token | Token type | Technical meaning |
| ---: | --- | --- | --- |
| 1 | `if` | Keyword | Begins a conditional construct. |

If syntax is incomplete or invalid, still inventory tokens that can be identified and mark affected classifications/structures uncertain. Do not fix the code.

### C. Structural classification

In a separate section, identify structures supported by the source: declarations, variables, functions, classes, methods, imports/modules, expressions, conditions, loops, and data structures. Explain how tokens form those structures. Distinguish a token's lexical type from its syntactic role, scope, and declaration/reference status. State uncertainties where context is missing (such as external imports/crates/libraries not defined in the snippet).

### D. Semantic analysis

Explain only the language-defined/static meaning supported by the source. Note relevant precedence, types, scope, or overloaded behavior when the code supports those observations. Do not infer unavailable runtime values, claim execution results, or conflate programmer intent with language semantics.

Comments are code comment units and retain that role in the token inventory. Analyze their prose separately with the Natural Language Protocol when they contain natural-language content. Treat a string as a docstring/documentation string only when its language and syntactic position support that classification (for example, a standalone leading string literal in a Python module/class/function body, or doc comments like Rust `///` / `//!`); ordinary data or format strings stay code literals only. When a docstring or markup text node is present, preserve its token role in the inventory and put its prose analysis in a separate subsection. Do not run the linguistic protocol over ordinary code syntax or analyze embedded code prose before consent.

### E. Code output and completeness

After consent, use these sections, with headings and explanations in the user's language:

1. **Original code** — unchanged source.
2. **Lexical inventory** — one row for every token occurrence.
3. **Structural classification** — higher-level syntax and each token's role in it.
4. **Semantic analysis** — static, language-defined meanings only.
5. **Comments/documentation prose** — separate natural-language analysis when applicable (or briefly state none apply).
6. **Completeness report** — report:
   - total token occurrences;
   - distinct exact token spellings (case-sensitive — report the count without needing to list every token unless helpful or requested);
   - occurrence counts by category: keywords, identifiers, operators, literals (string + numeric combined, noting the split if helpful), delimiters/separators, comments, and other language-specific tokens;
   - uncertain classifications;
   - confirmation that all non-whitespace source content was processed and that whitespace is preserved in the source but excluded from token rows/counts.

   Verify before finishing that the sum of the category occurrence counts equals the total token count.

## Long or mixed inputs

For long passages or code, preserve source order and use continuous position numbering across consecutive sections. State the exact portion covered and do not claim complete analysis until all portions are processed. In mixed documents, keep separate natural-language and code outputs, and keep the code portion gated until consent. Never let a size limit turn a partial result into a completeness claim.

## Counting helper

When files can be run, check the counts with `scripts/inventory.py` (Python standard library; it reads the input and never runs it):

- `python scripts/inventory.py text passage.txt` gives word occurrences, distinct forms, punctuation groups and symbols.
- `python scripts/inventory.py python snippet.py --consent` gives the Python token inventory. Pass `--consent` only after the user's explicit yes.

If your counts differ from the script's, find the cause before answering. It does not segment languages written without spaces, gives no meanings or grammar classes, and covers only Python code.

## Calibration examples

- In `A inteligência artificial transforma a maneira como aprendemos.`, count both articles as occurrences (8 total) but once among distinct written forms (7 distinct). “Como” relates the clause to “maneira”; its grammatical label varies by framework. “Aprendemos” can be first-person plural present or preterite perfect, which this sentence alone may not resolve.
- For a code submission, the first response is the consent question only for the code portion, stating the likely language once inside the question. A table of code tokens, a structural description, or a technical explanation before the user's explicit yes is premature.
