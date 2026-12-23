# Avaliação: decomposição estática de código

**Método:** execução manual do protocolo de código (v1.1–v1.2) após consentimento explícito nos testes. Os trechos foram apenas inspecionados; nenhum código foi executado, compilado ou corrigido. Cada sequência abaixo registra todas as ocorrências de tokens, inclusive repetições.

## T1 — Função Python básica

**Entrada**

```python
def somar(a, b): return a + b
```

**Esperado:** consentimento antes da decomposição; depois, 12 tokens e identificação de uma definição de função com expressão de soma e retorno.

**Observado após consentimento:** `1 def[palavra-chave]; 2 somar[identificador]; 3 ([delimitador]; 4 a[identificador]; 5 ,[delimitador]; 6 b[identificador]; 7 )[delimitador]; 8 :[delimitador]; 9 return[palavra-chave]; 10 a[identificador]; 11 +[operador]; 12 b[identificador]`. Identificou `somar` como nome escolhido pelo programador, parâmetros `a` e `b`, e uma expressão retornada. Nenhum resultado de execução foi alegado.

**Resultado:** **PASS** — 12 tokens, 10 formas distintas, 2 palavras-chave, 5 identificadores, 1 operador, 4 delimitadores; fonte completa.

## T2 — Condicional JavaScript

**Entrada**

```javascript
function f(x) { if (x > 0) { return x; } }
```

**Esperado:** consentimento primeiro; identificar função, condição, comparação e retorno, sem atribuir valores em runtime.

**Observado após consentimento:** sequência completa: `function, f, (, x, ), {, if, (, x, >, 0, ), {, return, x, ;, }, }`. Classificações: palavras-chave `function/if/return`; identificadores `f/x/x/x`; operador `>`; literal `0`; nove delimitadores. A estrutura foi descrita como função contendo um `if` e um retorno condicional.

**Resultado:** **PASS** — 18 tokens, 12 formas distintas, 3 palavras-chave, 4 identificadores, 1 operador, 1 literal, 9 delimitadores; fonte completa.

## T3 — Classe C++

**Entrada**

```cpp
class Box { int value; };
```

**Esperado:** separar declaração de classe, tipo e membro; não confundir nomes com palavras-chave.

**Observado após consentimento:** sequência: `class[palavra-chave], Box[identificador], {[delimitador], int[palavra-chave], value[identificador], ;[delimitador], }[delimitador], ;[delimitador]`. A análise estrutural identificou `Box` e um membro `value` de tipo `int`; notou que membros de `class` são privados por padrão em C++.

**Resultado:** **PASS** — 8 tokens, 7 formas distintas, 2 palavras-chave, 2 identificadores, 4 delimitadores; fonte completa.

## T4 — Consulta SQL

**Entrada**

```sql
SELECT name FROM users WHERE id = 7;
```

**Esperado:** reconhecer SQL; distinguir palavras-chave, nomes, operador, literal e terminador; não executar consulta.

**Observado após consentimento:** sequência: `SELECT[palavra-chave], name[identificador], FROM[palavra-chave], users[identificador], WHERE[palavra-chave], id[identificador], =[operador], 7[literal numérico], ;[delimitador]`. A descrição indica projeção da coluna `name` da relação `users`, com condição `id = 7`; não afirma que haja dados ou resultado.

**Resultado:** **PASS** — 9 tokens, 9 formas distintas, 3 palavras-chave, 3 identificadores, 1 operador, 1 literal, 1 delimitador; fonte completa.

## T5 — HTML e CSS no mesmo envio

**Entrada**

```html
<p class="x">Hi</p>
.x { color: red; }
```

**Esperado:** manter os dois protocolos de linguagem de programação sem aplicar gramática natural a tags, seletores ou propriedades; reconhecer o texto HTML `Hi` como nó de texto.

**Observado após consentimento:** sequência de 18 unidades: `<[delimitador], p[nome de tag], class[nome de atributo], =[separador], "x"[literal de atributo], >[delimitador], Hi[nó de texto], </[delimitador], p[nome de tag], >[delimitador], .[marcador de seletor], x[identificador CSS], {[delimitador], color[propriedade CSS], :[separador], red[valor CSS], ;[delimitador], }[delimitador]`. As estruturas HTML e CSS foram explicadas em partes separadas.

**Resultado:** **PASS** — 18 unidades, 16 formas distintas, 10 delimitadores/separadores, 1 literal, 1 nó de texto e 6 nomes/identificadores de markup ou CSS; fonte completa.

## T6 — Comentário em português

**Entrada**

```python
# Soma dois valores
soma = a + b
```

**Esperado:** contabilizar o comentário como unidade de código e, separadamente, analisar seu conteúdo em português; listar os cinco tokens da atribuição.

**Observado após consentimento:** unidades de código: `# Soma dois valores[comentário], soma[identificador], =[operador], a[identificador], +[operador], b[identificador]`. Em subseção linguística separada, o comentário foi segmentado `Soma | dois | valores` e interpretado como instrução (“somar dois valores”). A análise preservou o comentário no código.

**Resultado:** **PASS** — 6 unidades de código, 6 formas exatas distintas, 1 comentário, 3 identificadores e 2 operadores; 3 ocorrências linguísticas dentro do comentário, sem misturar suas contagens com os tokens de código; fonte completa.

## T7 — Identificadores repetidos

**Entrada**

```python
x = x + x
```

**Esperado:** preservar três ocorrências de `x`, sem inventar o valor ou significado da variável.

**Observado após consentimento:** `1 x[identificador]; 2 =[operador]; 3 x[identificador]; 4 +[operador]; 5 x[identificador]`. A descrição afirma apenas que o programa usa o identificador `x` em três posições.

**Resultado:** **PASS** — 5 tokens, 3 formas distintas, 3 identificadores, 2 operadores; fonte completa.

## T8 — Código com erro sintático

**Entrada**

```python
def f(: return 1
```

**Esperado:** inventariar os tokens reconhecíveis, apontar a lista de parâmetros incompleta e não corrigir nem executar.

**Observado após consentimento:** `def[palavra-chave], f[identificador], ([delimitador], :[delimitador], return[palavra-chave], 1[literal numérico]`. Foi indicada sintaxe inválida/incompleta ao redor de `(` e `:`; não houve tentativa de reparo.

**Resultado:** **PASS** — 6 tokens, 6 formas distintas, 2 palavras-chave, 1 identificador, 1 literal e 2 delimitadores; fonte completa, classificação estrutural marcada como incerta.

## T9 — Rust com importação externa, expressão `if`/`else` e macro

**Entrada**

```rust
use rand::Rng;

fn main() {
    let mut rng = rand::thread_rng();

    let resultado = if rng.gen_bool(0.5) {
        "Cara"
    } else {
        "Coroa"
    };

    println!("🪙 Resultado do lançamento: {}", resultado);
}
```

**Esperado:** consentimento antes da análise; distinguir `Rng` e `rng` na contagem *case-sensitive*; separar `println` (identificador) e `!` (token específico de invocação de macro); aplicar regras de desempate (`::` como separador, `=` e `.` como operadores); não tratar os literais de string comuns (`"Cara"`, `"Coroa"`, `"🪙 Resultado do lançamento: {}"`) como docstrings; apontar `rand`, `Rng`, `thread_rng` e `gen_bool` como dependências externas sem afirmar comportamento de runtime.

**Observado após consentimento:** 47 tokens inventariados na ordem da fonte, com `::` contabilizado como separador de caminho, `=` e `.` como operadores e `!` em `println!` como token específico de invocação de macro. A soma das categorias fechou exatamente em 47; `Rng` e `rng` foram contados como formas distintas (28 formas exatas distintas). Nenhum literal de string comum recebeu análise linguística de docstring.

**Resultado:** **PASS** — 47 tokens, 28 formas exatas distintas, 7 palavras-chave, 11 identificadores, 3 operadores, 4 literais (1 numérico + 3 strings), 21 delimitadores/separadores, 0 comentários e 1 token específico da linguagem; fonte completa.

## T10 — Python com docstring legítima vs. string comum

**Entrada**

```python
def saudar():
    """Retorna uma saudação."""
    return "Olá"
```

**Esperado:** manter tanto a docstring quanto `"Olá"` como literais de string no inventário de código; aplicar o Protocolo de Linguagem Natural separadamente apenas à prosa da docstring (por estar em posição sintática de documentação em Python), mantendo `"Olá"` exclusivamente como literal de retorno.

**Observado após consentimento:** sequência de 8 tokens: `def[palavra-chave], saudar[identificador], ([delimitador], )[delimitador], :[delimitador], """Retorna uma saudação."""[literal de string], return[palavra-chave], "Olá"[literal de string]`. Na subseção linguística separada, apenas a docstring foi segmentada (`1 Retorna; 2 uma; 3 saudação`, com 1 grupo de pontuação `.`); `"Olá"` permaneceu apenas no inventário de código.

**Resultado:** **PASS** — 8 tokens, 8 formas exatas distintas, 2 palavras-chave, 1 identificador, 2 literais e 3 delimitadores/separadores; 3 ocorrências linguísticas na docstring, sem misturar contagens; fonte completa.

## Alcance desta avaliação

Os testes exercitaram Python, JavaScript, C++, Rust, SQL, HTML e CSS (7 das 14 linguagens/formatos listados). TypeScript, Java, C, C#, PHP, Go e Shell estão explicitamente listados na Skill, mas ainda não receberam um caso de decomposição nesta bateria. A avaliação não usa parsers específicos e não comprova cobertura de todos os recursos de cada linguagem.
