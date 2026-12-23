# Medição de energia

## Evidência e escopo

Use telemetria de energia disponível no hardware antes de estimadores. No Linux, o helper procura contadores `energy_uj` no powercap (incluindo Intel RAPL e interfaces compatíveis). Ele mede o delta entre início e fim de cada execução e converte microjoules em joules. Se o contador reiniciar dentro da execução e oferecer `max_energy_range_uj`, trata uma volta do contador.

Os contadores são cumulativos e pertencem ao domínio exposto pelo kernel. Um contador de pacote pode incluir outros processos e subdomínios; não é energia atribuída ao PID. Execuções curtas podem ter resolução baixa. O helper não soma subdomínios em um total para evitar dupla contagem. Só fornece energia total quando há domínios chamados `package-*`; os deltas individuais permanecem disponíveis. A potência média do pacote é calculada como joules do domínio divididos pela duração observada, então é uma média derivada com o mesmo escopo, não uma leitura instantânea. Energia por operação/frame pode ser derivada somente se a contagem por execução for informada ao comando.

Sem contador legível, declare energia indisponível. Não transforme potência instantânea, CPU%, duração ou TDP em joules medidos. Uma integração de amostras de potência é uma estimativa e deve ser rotulada como tal.

## Repetibilidade

Use várias execuções, mesma entrada, build, flags, cena, temperatura/estado de energia quando controlável e configuração de hardware. Execute candidatos em ordem alternada quando aquecimento ou cache puder enviesar a comparação. Registre ruído de processos externos e não compare sessões incompatíveis.

Potência (W) é energia por tempo; reduzir duração pode diminuir energia mesmo com maior potência média, e o contrário também é possível. Trate energia e latência como medidas distintas.
