# Relatório de pesquisa

Por que jogos em Vulkan engasgam ao compilar shaders, e o que um desenvolvedor pode fazer?

## 1. Resumo executivo

O engasgo vem de criar o pipeline no driver na hora de desenhar. As saídas documentadas são guardar o cache de pipelines, compilar antes (no carregamento) e, em engines, usar a precompilação delas. Nenhuma das fontes lidas mede quanto o engasgo cai num jogo.

## 2. Definição do problema

- q1: Qual é o mecanismo do engasgo? (programação gráfica)
- q2: O que a API e as engines oferecem ao desenvolvedor? (motores de jogo)
- q3: O que a Steam faz do lado dela? (plataforma de distribuição)
- q4: Qual o tamanho do problema? (engenharia de software empírica)
- Pesquisa em fontes públicas, sem medição própria

## 3. Método de pesquisa

Busca na web, leitura das páginas e dos repositórios originais, navegação pelas referências de um artigo da Wikipédia e conferência de um número repassado contra o artigo científico. Também segui uma página da PCGamingWiki até o README do projeto DXVK.

- `Khronos Vulkan shader compilation stutter pipeline cache`
- `Godot pipeline compilations ubershaders`
- `Steamworks Steam Shader Pre-Caching Fossilize`
- `arXiv empirical study stuttering video game bug reports`
- `PCGamingWiki Vulkan shader compilation stutter glossary`

## 4. Fontes consultadas

| id | Fonte | Publicação | Nível | Leitura | Nota (cobertura) |
|---|---|---|---|---|---|
| [s1](https://docs.godotengine.org/en/stable/tutorials/performance/pipeline_compilations.html) | Reducing stutter from shader (pipeline) compilations — Godot Engine | não informado | A | partial | 81 (100%) |
| [s2](https://docs.vulkan.org/samples/latest/samples/performance/pipeline_cache/README.html) | Pipeline Management (Vulkan Samples) — Khronos | não informado | A | partial | 75 (85%) |
| [s3](https://docs.vulkan.org/samples/latest/samples/extensions/graphics_pipeline_library/README.html) | Graphics pipeline libraries (Vulkan Samples) — Khronos | não informado | A | partial | 69 (85%) |
| [s4](https://www.unrealengine.com/en-US/tech-blog/game-engines-and-shader-stuttering-unreal-engines-solution-to-the-problem) | Game engines and shader stuttering: Unreal Engine's solution to the problem — Epic Games | 2025 | A | partial | 63 (100%) |
| [s5](https://en.wikipedia.org/wiki/Micro_stuttering) | Micro stuttering — Wikipedia | não informado | C | partial | 45 (100%) |
| [s6](https://github.com/ValveSoftware/Fossilize) | Fossilize README — Valve | não informado | A | partial | 74 (100%) |
| [s7](https://www.phoronix.com/news/Steam-Shader-Pre-Caching) | Steam Shader Pre-Caching (notícia) — Phoronix | 2017-12-14 | C | partial | 43 (100%) |
| [s8](https://www.techpowerup.com/239687/latest-steam-client-beta-introduces-shader-pre-caching-for-games) | Latest Steam Client Beta Introduces Shader Pre-Caching for Games — TechPowerUp | 2017-12-14 | C | partial | 36 (100%) |
| [s9](https://grokipedia.com/page/Steam_shader_cache) | Steam shader cache — Grokipedia | não informado | C | partial | 22 (85%) |
| [s10](https://doi.org/10.1145/3695992) | Automatic Identification of Game Stuttering via Gameplay Videos Analysis — ACM TOSEM | 2025 | A | partial | 75 (100%) |
| [s11](https://www.neoteo.com/en/how-to-fix-stuttering-in-games) | How to Fix Stuttering in Games: A Step-by-Step Diagnosis — NeoTeo | não informado | C | partial | não informado |
| [s12](https://www.pcgamingwiki.com/wiki/DXVK) | DXVK (página da wiki) — PCGamingWiki | não informado | C | partial | 51 (100%) |
| [s13](https://github.com/doitsujin/dxvk) | DXVK README — DXVK (doitsujin) | não informado | A | partial | 74 (100%) |

As notas só ordenam a prioridade de leitura.

## 5. Achados técnicos

### Qual é o mecanismo do engasgo?

- **c1** (confirmado por fontes independentes): A etapa cara é o driver montar o pipeline; quando isso acontece na hora de desenhar, o quadro atrasa e vira engasgo. [s1](https://docs.godotengine.org/en/stable/tutorials/performance/pipeline_compilations.html) [s4](https://www.unrealengine.com/en-US/tech-blog/game-engines-and-shader-stuttering-unreal-engines-solution-to-the-problem) [s5](https://en.wikipedia.org/wiki/Micro_stuttering)
- **c2** (confirmado por fontes independentes): O resultado depende da GPU e do driver, e atualizar o driver costuma esvaziar o cache. [s1](https://docs.godotengine.org/en/stable/tutorials/performance/pipeline_compilations.html) [s4](https://www.unrealengine.com/en-US/tech-blog/game-engines-and-shader-stuttering-unreal-engines-solution-to-the-problem)

### O que a API e as engines oferecem ao desenvolvedor?

- **c3** (uma fonte): O VkPipelineCache permite reaproveitar pipelines; para valer entre execuções o programa precisa salvar e recarregar os dados. [s2](https://docs.vulkan.org/samples/latest/samples/performance/pipeline_cache/README.html)
- **c4** (uma fonte): No exemplo da Khronos, recriar os pipelines levou 24,4 ms com cache e 50,4 ms sem, num celular com GPU Mali G76. [s2](https://docs.vulkan.org/samples/latest/samples/performance/pipeline_cache/README.html)
- **c5** (uma fonte): VK_EXT_graphics_pipeline_library compila partes do pipeline separadamente; a página fala em reduzir engasgos, sem quantificar. [s3](https://docs.vulkan.org/samples/latest/samples/extensions/graphics_pipeline_library/README.html)
- **c6** (uma fonte): No Godot, a partir da 4.4 há ubershaders e precompilação, nos renderizadores Forward+ e Mobile, não no Compatibility. [s1](https://docs.godotengine.org/en/stable/tutorials/performance/pipeline_compilations.html)
- **c7** (uma fonte): O PSO precaching do Unreal não cobre todos os casos; ainda pode haver engasgo. [s4](https://www.unrealengine.com/en-US/tech-blog/game-engines-and-shader-stuttering-unreal-engines-solution-to-the-problem)
- **h1** (hipótese): Manter todos os pipelines pré-carregados pode pesar em máquinas com pouca memória (a Epic cita mais de 1 GB no caso dela). [s4](https://www.unrealengine.com/en-US/tech-blog/game-engines-and-shader-stuttering-unreal-engines-solution-to-the-problem)
- **c13** (uma fonte): O DXVK, camada usada pelo Proton, usa a VK_EXT_graphics_pipeline_library para compilar no carregamento em vez de no desenho; o projeto diz que isso reduz ou elimina o engasgo em muitos jogos, não em todos. [s13](https://github.com/doitsujin/dxvk)
- **c14** (uma fonte): O fork dxvk-async deixou de ser mantido por ter sido substituído pelo suporte a graphics pipeline libraries. [s12](https://www.pcgamingwiki.com/wiki/DXVK)

### O que a Steam faz do lado dela?

- **c8** (uma fonte): O Fossilize, da Valve, grava o estado de pipelines Vulkan para reproduzi-lo depois e montar o cache sem rodar o programa. [s6](https://github.com/ValveSoftware/Fossilize)
- **c9** (há divergência): O pré-cache de shaders chegou ao cliente estável da Steam em dezembro de 2017. [s7](https://www.phoronix.com/news/Steam-Shader-Pre-Caching) [s8](https://www.techpowerup.com/239687/latest-steam-client-beta-introduces-shader-pre-caching-for-games) ✗
- **c10** (não verificado): O pré-cache de shaders da Steam foi introduzido em 29 de agosto de 2017. [s9](https://grokipedia.com/page/Steam_shader_cache)

### Qual o tamanho do problema?

- **c11** (uma fonte): Numa pesquisa com 26 profissionais, a estimativa média de quantos relatos de bug são sobre stuttering foi de cerca de 15% (mediana 10%). É percepção, não contagem. [s10](https://doi.org/10.1145/3695992) [s11](https://www.neoteo.com/en/how-to-fix-stuttering-in-games)
- **c12** (contrariado): Um estudo contou que 15% dos relatórios de bug de jogos são sobre stuttering. [s11](https://www.neoteo.com/en/how-to-fix-stuttering-in-games) [s10](https://doi.org/10.1145/3695992) ✗

## 6. Avaliação das evidências

- confirmado por fontes independentes: 2
- uma fonte: 9
- há divergência: 1
- não verificado: 1
- contrariado: 1
- hipótese: 1
- Contadas como uma só publicação: s4, s5
- Contadas como uma só publicação: s10, s11

## 7. Análise entre áreas

A mesma causa aparece em três camadas: a API dá o cache, a engine decide quando compilar e a plataforma distribui o estado já gravado. Resolver numa camada não dispensa as outras.

## 8. Contradições e limitações

- c9: O pré-cache de shaders chegou ao cliente estável da Steam em dezembro de 2017.
- c12: Um estudo contou que 15% dos relatórios de bug de jogos são sobre stuttering.
- Uma só pessoa (o próprio modelo) pesquisou e avaliou as notas.
- Fontes de fabricantes descrevem os próprios produtos.

## 9. Lacunas de conhecimento

- c9: contradição não resolvida
- Nenhuma medição própria de frame time.
- O histórico de revisões e a discussão do artigo da Wikipédia não foram lidos.
- O registro de mudanças da Valve não foi lido; a data exata e o canal (estável ou beta) seguem em aberto.
- Não há, nas fontes lidas, número de quanto a graphics pipeline library reduz o engasgo num jogo.
- A ligação entre o Fossilize e o pré-cache da Steam só apareceu em comentários de terceiros; nenhuma fonte da Valve lida aqui a confirma.

## 10. Recomendações técnicas

São propostas, não fatos estabelecidos:

- Salvar o VkPipelineCache em disco e recarregar na próxima execução (c3).
- Criar os pipelines no carregamento, não no primeiro desenho (c1, c5, c13).
- Em Godot, usar 4.4 ou mais novo com Forward+ ou Mobile e acompanhar os monitores de compilação (c6).

## 11. Como validar

Comparar o p99 de frame time da primeira execução, com o cache do driver limpo, com o da segunda, no mesmo percurso.

## 12. Referências

- **s1** Godot Engine. *Reducing stutter from shader (pipeline) compilations*. Godot Engine, não informado. <https://docs.godotengine.org/en/stable/tutorials/performance/pipeline_compilations.html> (acesso em 2027-01-02). Passagens lidas no repositório godot-docs, commit 4b5219c.
- **s2** Khronos. *Pipeline Management (Vulkan Samples)*. Khronos, não informado. <https://docs.vulkan.org/samples/latest/samples/performance/pipeline_cache/README.html> (acesso em 2027-01-02).
- **s3** Khronos. *Graphics pipeline libraries (Vulkan Samples)*. Khronos, não informado. <https://docs.vulkan.org/samples/latest/samples/extensions/graphics_pipeline_library/README.html> (acesso em 2027-01-02).
- **s4** Kenzo ter Elst, Daniele Vettorel, Allan Bentham, Mihnea Balta. *Game engines and shader stuttering: Unreal Engine's solution to the problem*. Epic Games, 2025. <https://www.unrealengine.com/en-US/tech-blog/game-engines-and-shader-stuttering-unreal-engines-solution-to-the-problem> (acesso em 2027-01-02). O ano vem da referência na Wikipédia; a página não mostra.
- **s5** Wikipedia. *Micro stuttering*. Wikipedia, não informado. <https://en.wikipedia.org/wiki/Micro_stuttering> (acesso em 2027-01-02). O trecho sobre shaders cita a Epic, entre outros. Histórico de revisões não acessível.
- **s6** Valve. *Fossilize README*. Valve, não informado. <https://github.com/ValveSoftware/Fossilize> (acesso em 2027-01-02). Commit 556da9f.
- **s7** Phoronix. *Steam Shader Pre-Caching (notícia)*. Phoronix, 2017-12-14. <https://www.phoronix.com/news/Steam-Shader-Pre-Caching> (acesso em 2027-01-02).
- **s8** TechPowerUp. *Latest Steam Client Beta Introduces Shader Pre-Caching for Games*. TechPowerUp, 2017-12-14. <https://www.techpowerup.com/239687/latest-steam-client-beta-introduces-shader-pre-caching-for-games> (acesso em 2027-01-02).
- **s9** Grokipedia. *Steam shader cache*. Grokipedia, não informado. <https://grokipedia.com/page/Steam_shader_cache> (acesso em 2027-01-02). A própria página dá duas datas (agosto e dezembro de 2017).
- **s10** Emanuela Guglielmi, Gabriele Bavota, Rocco Oliveto, Simone Scalabrino. *Automatic Identification of Game Stuttering via Gameplay Videos Analysis*. ACM TOSEM, 2025. DOI 10.1145/3695992. <https://doi.org/10.1145/3695992> (acesso em 2027-01-02). Passagens do artigo (método da pesquisa e resultado) obtidas pela busca; o site recusou a leitura direta.
- **s11** NeoTeo. *How to Fix Stuttering in Games: A Step-by-Step Diagnosis*. NeoTeo, não informado. <https://www.neoteo.com/en/how-to-fix-stuttering-in-games> (acesso em 2027-01-02). Apresenta a estimativa de uma pesquisa de opinião como medição de relatos.
- **s12** PCGamingWiki. *DXVK (página da wiki)*. PCGamingWiki, não informado. <https://www.pcgamingwiki.com/wiki/DXVK> (acesso em 2027-01-02). Referência citada só pelo título (dxvk-async, issue 55).
- **s13** DXVK (doitsujin). *DXVK README*. DXVK (doitsujin), não informado. <https://github.com/doitsujin/dxvk> (acesso em 2027-01-02). Cópia armazenada pela ferramenta em 2026-12-04.
