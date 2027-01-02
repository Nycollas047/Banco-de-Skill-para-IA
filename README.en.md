[Português](README.md) · **English**

# Skill Bank for AI

Skills for AI assistants, part of a research project for studying Portuguese and code.
A **skill** is a folder with a `SKILL.md` file: instructions (and sometimes programs) the AI follows for one kind of task.

## Get the latest version

| I want | Do this |
| --- | --- |
| Only `visual-inference-analyzer` **5.16.0**, ready to install | [**Download the `.zip`**](https://github.com/Nycollas047/Banco-de-Skill-para-IA/raw/main/downloads/visual-inference-analyzer-5.16.0.zip) |
| Every skill | **Code → Download ZIP**, or `git clone https://github.com/Nycollas047/Banco-de-Skill-para-IA.git` |

Then follow [**Install and use**](docs/installation.en.md).

## Catalog

| Skill | Use it to | Example request | What was checked |
| --- | --- | --- | --- |
| [`visual-inference-analyzer`](docs/via.en.md) (VIA 5.16.0) | Analyze or compare images, video, audio, FPS and HDR | "Compare these two screenshots and tell me what changed" | Automated tests. Some features are experimental ([limits](docs/via.en.md#limits)) |
| [`lexical-text-decomposer`](skills/lexical-text-decomposer/SKILL.md) | Study a text word by word, or code token by token | "Decompose: The bank is by the bank." | Recorded manual runs; tested word and token counter |
| [`eco-code-ai`](skills/eco-code-ai/README.md) | Make software use fewer resources without losing quality | "Where does this code waste memory?" | 26 script tests, with a Python waste detector; command measurement needs Linux and bubblewrap |
| [`intelligent-file-architect`](skills/intelligent-file-architect/README.md) | Organize and rename files, with a log and undo | "Show the plan to organize this folder" | 56 tests, on Linux. Protects code projects and accepts a content-based folder map. Touches only loose files (subfolders with `--recursive`); `undo` reverts the last run |
| [`universal-development-resource-scout`](skills/universal-development-resource-scout/README.md) | Find and compare libraries and resources, downloading nothing | "Find a lightweight Rust image library" | 42 offline tests |
| [`skill-pointer`](skills/skill-pointer/SKILL.md) | Know which skill to use in each phase and when to stop | "Which skills should I use for this project?" | Tested inventory. On 24 scenarios two models chose correctly with and without it ([results](skills/skill-pointer/evaluations/how-to-measure.md)) |
| [`multi-screen-design`](skills/multi-screen-design/README.md) | Build for handhelds, TV, ultrawide, round screens and different panels | "Is my 1080p HUD readable on Steam Deck?" | 11 tests of the math and data. Not tested on real devices |
| [`polyglot-ideation`](skills/polyglot-ideation/README.md) | Brainstorm a project in several languages and pick what to apply | "Think in other languages: how should I test this shader?" | 4 tests of the idea ledger. Quality gain not measured |
| [`realtime-3d-pipeline`](skills/realtime-3d-pipeline/SKILL.md) (Portuguese) | Plan and optimize real-time 3D within a hardware budget: 34 techniques in order | "My game stutters on a 4 GB GPU. What do I do first?" | Format only. Not applied or measured on a real project |
| [`universal-knowledge-researcher`](skills/universal-knowledge-researcher/SKILL.md) | Research a problem with sources, cross-check evidence and name what is unknown | "Find out why my Vulkan game stutters and show the sources" | 17 tests, on Linux and Windows; 8 scenarios run by the author |

```
skill-pointer (chooses)
 ├─▶ visual-inference-analyzer              image, video, audio
 ├─▶ lexical-text-decomposer                text and code
 ├─▶ eco-code-ai                            performance and energy
 ├─▶ intelligent-file-architect             files and folders
 ├─▶ universal-development-resource-scout   libraries and resources
 ├─▶ multi-screen-design                    screens, scaling and layout
 ├─▶ polyglot-ideation                      ideas across languages
 ├─▶ realtime-3d-pipeline                   real-time 3D
 └─▶ universal-knowledge-researcher         sourced, evidence-based research
```

## Open for contributions: motion extractor

[VIA Movimento](skills/visual-inference-analyzer/lab/movimento/README.md) (Portuguese) turns video into animation for 3D characters. **It works only in part**, and I am leaving it open for anyone who wants to improve it:
my budget and technical knowledge are limited, and the multimodal understanding of current models is still far from what this work needs.

What works, what fails (with numbers) and where to help: [**how to contribute**](skills/visual-inference-analyzer/lab/movimento/CONTRIBUTING.en.md).

## Folders

```
skills/     the skills, one folder each
modelos/    starting point for a new skill
scripts/    banco.py: create, validate and package
downloads/  package ready to install
docs/       guides in Portuguese and English
```

## Guides

- [Install and use](docs/installation.en.md)
- [VIA guide](docs/via.en.md)
- [Create a skill](docs/creating-a-skill.en.md)

The instructions inside each skill (what the AI reads) were not translated: they are in Portuguese, English or both. Some linked skill pages are in Portuguese only.

## License

[MIT](LICENSE): anyone may use, copy, modify and redistribute it, keeping the copyright and license notice.
