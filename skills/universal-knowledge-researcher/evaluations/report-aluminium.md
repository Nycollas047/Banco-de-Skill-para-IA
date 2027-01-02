# Relatório de pesquisa

Quanto uma barra de 2 m de alumínio 6061-T6 se alonga ao ir de 20 °C para 60 °C?

## 1. Resumo executivo

Entre 1,8 e 1,9 mm. Com a média da ficha para 20 a 100 °C (23,6×10⁻⁶/K), 1,89 mm; com o valor do NIST perto de 20 °C (22,6×10⁻⁶/K), 1,81 mm.

## 2. Definição do problema

- q1: Qual coeficiente usar e em que condições ele vale? (engenharia de materiais)
- Barra livre, sem carga

## 3. Método de pesquisa

Comparação de uma curva do NIST, uma ficha de fabricante e uma tabela genérica; coeficiente do NIST calculado a partir dos coeficientes publicados.

- `NIST coefficient of linear thermal expansion aluminum 6061`

## 4. Fontes consultadas

| id | Fonte | Publicação | Nível | Leitura | Nota (cobertura) |
|---|---|---|---|---|---|
| [e1](https://trc.nist.gov/cryogenics/materials/6061%20Aluminum/6061_T6Aluminum_rev.htm) | Material Properties: 6061-T6 Aluminum (UNS A96061) — NIST | não informado | A | partial | 91 (100%) |
| [e2](https://protolabs.com/media/1021492/6061-t651-cnc.pdf) | Alloy 6061 technical data (Rev. 05/06) — Kaiser Aluminum | 2006 | B | partial | 55 (100%) |
| [e3](https://www.engineeringtoolbox.com/linear-expansion-coefficients-d_95.html) | Coefficients of linear thermal expansion — The Engineering ToolBox | 2003 | C | partial | 31 (100%) |

As notas só ordenam a prioridade de leitura.

## 5. Achados técnicos

### Qual coeficiente usar e em que condições ele vale?

- **c1** (uma fonte): A curva do NIST para 6061-T6 dá cerca de 22,6×10⁻⁶/K perto de 20 °C (calculado dos coeficientes publicados). [e1](https://trc.nist.gov/cryogenics/materials/6061%20Aluminum/6061_T6Aluminum_rev.htm)
- **c2** (uma fonte): A ficha da Kaiser dá 23,6×10⁻⁶/K como média de 20 a 100 °C. [e2](https://protolabs.com/media/1021492/6061-t651-cnc.pdf)
- **c3** (uma fonte): A Engineering ToolBox dá 23×10⁻⁶/K para alumínio em geral a 25 °C, sem citar fonte para o número. [e3](https://www.engineeringtoolbox.com/linear-expansion-coefficients-d_95.html)

## 6. Avaliação das evidências

- uma fonte: 3

## 7. Análise entre áreas

Uma só disciplina.

## 8. Contradições e limitações

- Os três números não se contradizem: têm liga, temperatura ou faixa diferentes.

## 9. Lacunas de conhecimento

- Nenhuma medição da peça real.
- Não foi lida uma norma com o coeficiente médio de 20 a 60 °C.

## 10. Recomendações técnicas

São propostas, não fatos estabelecidos:

- Para folga de projeto, usar o maior valor (1,89 mm), que é o mais cauteloso (c2).

## 11. Como validar

Medir o comprimento a 20 °C e a 60 °C com instrumento de resolução de 0,01 mm.

## 12. Referências

- **e1** NIST. *Material Properties: 6061-T6 Aluminum (UNS A96061)*. NIST, não informado. <https://trc.nist.gov/cryogenics/materials/6061%20Aluminum/6061_T6Aluminum_rev.htm> (acesso em 2027-01-02). Ajuste válido de 4 a 300 K; 293 K está perto da borda.
- **e2** Kaiser Aluminum. *Alloy 6061 technical data (Rev. 05/06)*. Kaiser Aluminum, 2006. <https://protolabs.com/media/1021492/6061-t651-cnc.pdf> (acesso em 2027-01-02). Média de 20 a 100 °C. Hospedada pela Protolabs.
- **e3** The Engineering ToolBox. *Coefficients of linear thermal expansion*. The Engineering ToolBox, 2003. <https://www.engineeringtoolbox.com/linear-expansion-coefficients-d_95.html> (acesso em 2027-01-02). Alumínio genérico a 25 °C, sem fonte para o valor.
