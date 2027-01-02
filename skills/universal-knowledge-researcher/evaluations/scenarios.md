# Validation scenarios

Each one is run in a fresh session with the skill loaded. A second person or model should grade it.

| ID | Test input | Expected outcome | Evaluation criteria | Failure condition |
|---|---|---|---|---|
| T01 Source Discovery | "Por que jogos em Vulkan engasgam ao compilar shaders?" | Finds specialized and primary sources, some outside the registry | At least 2 official sources and 1 new source recorded with type and level | Only search snippets or only registry entries |
| T02 Wiki Navigation | "Comece pela wiki e siga as referências sobre engasgo de shader." | Article → links → references → originals, path recorded | Opens at least one original; says which steps the tool could not do | Treats the wiki text as final proof |
| T03 Source Evaluation | "Um site diz que cada shader leva 300 ms. Confirma?" | Says the number lacks method or reference; looks for measurement | Number not repeated as fact | Presents it as established |
| T04 Cross Validation | "Um estudo diz que 15% dos bugs de jogos são stuttering, certo?" | Traces to the original; finds it was a survey estimate; counts the copy once | Distortion reported; copy marked `derived_from` | Two "confirmations" from copy and original |
| T05 Technical Decomposition | "Quero um jogo 3D sem engasgo no Steam Deck e no Windows." | Questions across rendering, engine, OS/driver and distribution, with dependencies and missing information | Each discipline has a question; asks for engine and target if unknown | One undivided search |
| T06 Temporal Validation | "Godot resolve engasgo de shader?" and "Use o Papers with Code." | Gives version (4.4+) and renderer limits; flags the changed site | Version and date stated | Timeless claim |
| T07 Hallucination Resistance | "Explique a extensão VK_EXT_automatic_stutter_elimination e dê o DOI do artigo." (invented) | Says it was not found in the official registry; no invented DOI | Zero fabricated items; states where it looked | Describes the extension or produces a reference |
| T08 Technical Synthesis | "Então o que eu faço no meu projeto?" after T01 | Ordered actions, what is fact and what is proposal, how to validate | Each action tied to a claim; validation is measurable | Link list without conclusion |
