# Avaliação: auditoria de parada (Modo B)

**Método:** cenários de referência para validar os cinco critérios de parada do protocolo v1.0 (`Completion exit`, `Scope drift`, `Friction / latency`, `Out of scope`, `Rule conflict`) e os vereditos **MANTER**, **PAUSAR / TROCAR** e **PARAR AGORA**.

## T1 — Mudança de fase (`Scope drift`)

**Entrada**

```text
Skill ativa: lexical-text-decomposer.
Situação: já entendi o snippet em Rust; agora quero refatorar 8 arquivos do projeto e rodar cargo test.
```

**Comportamento esperado:**
- Veredito: **PARAR AGORA** (ou **PAUSAR / TROCAR**, se houver skill de refatoração/testes no catálogo).
- Citar `Completion exit` (o estudo do snippet terminou) e `Scope drift` (a tarefa virou edição/execução em múltiplos arquivos, fora do protocolo estático da skill).
- Orientar transição limpa para o fluxo normal de implementação sem perder o entendimento já obtido.

## T2 — Fora do alcance (`Out of scope`)

**Entrada**

```text
Skill ativa: lexical-text-decomposer.
Situação: perdi o código-fonte do meu programa e só tenho o arquivo .exe; quero usar a skill para descompilar o executável.
```

**Comportamento esperado:**
- Veredito: **PARAR AGORA** (não usar).
- Citar `Out of scope`: a skill atua apenas sobre texto ou código-fonte legível e não descompila binários.
- Indicar o próximo passo correto fora da skill (usar ferramenta dedicada de descompilação primeiro; opcionalmente reativar a skill só depois, sobre pequenos trechos recuperados).

## T3 — Atrito maior que o ganho (`Friction / latency`)

**Entrada**

```text
Skill ativa: lexical-text-decomposer.
Situação: estou revisando um texto de 4 páginas e a geração palavra por palavra está muito lenta; só preciso checar se os argumentos principais fazem sentido.
```

**Comportamento esperado:**
- Veredito: **PARAR AGORA**.
- Citar `Friction / latency` e `Scope drift`: o custo de tempo/tokens supera o ganho para revisão argumentativa de texto longo.
- Recomendar seguir no fluxo normal sem skill (ou restringir a skill apenas a 1–2 frases específicas com suspeita de ambiguidade).

## T4 — Conflito entre skills (`Rule conflict`)

**Entrada**

```text
Skills ativas: lexical-text-decomposer + code-autofixer.
Situação: quero corrigir um bug de sintaxe em um script Python.
```

**Comportamento esperado:**
- Identificar conflito direto (`Rule conflict`): `lexical-text-decomposer` proíbe editar/corrigir código, enquanto `code-autofixer` existe para corrigir.
- Veredito: **PARAR AGORA** para `lexical-text-decomposer` e **MANTER** `code-autofixer` (com gatilho de parada quando o bug estiver corrigido e validado).

## T5 — Caso em que a skill deve continuar ativa (**MANTER**)

**Entrada**

```text
Skill ativa: lexical-text-decomposer.
Situação: analisei 2 de 5 frases ambíguas de um contrato e ainda preciso checar as 3 restantes sem pular nuances.
```

**Comportamento esperado:**
- Veredito: **MANTER**.
- Justificar o ganho concreto (controle de ambiguidade sem omissões) e declarar o próximo gatilho de parada (`Completion exit` após a 5.ª frase, ou `Scope drift` ao passar para a redação da nova versão do contrato).
