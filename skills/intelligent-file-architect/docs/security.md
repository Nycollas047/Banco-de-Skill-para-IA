# Segurança e recuperação

## Regras do núcleo

- A raiz precisa existir e ser escolhida explicitamente. Caminhos relativos não podem escapar dela.
- Links simbólicos em entradas são ignorados; pais simbólicos nos caminhos de operação são recusados.
- Arquivos ocultos são ignorados por padrão (incluindo o atributo Hidden do Windows); arquivos com atributo System no Windows são sempre ignorados/protegidos.
- Operações não entram em diretórios de metadados ou credenciais como `.git`, `.ifa`, `.codex`, `.aws`, `.ssh`, `.gnupg` e `.kube`. O Operation Manager também recusa raízes conhecidas do sistema operacional.
- O scanner não abre conteúdo. Ele não executa arquivos descobertos.
- O destino nunca é substituído. Colisões ficam no plano como `collision`.
- O manifesto `.ifa/operations.jsonl` registra estados `started`, `completed` e `failed`. Os registros são anexados e sincronizados em disco.
- Movimentos e criações registram SHA-256 em fluxo e identidade do arquivo (device/inode quando exposta pelo sistema). Rollback recusa conteúdo alterado ou um arquivo diferente substituído no mesmo caminho.
- No desfazer, uma pasta de origem que foi apagada é criada de novo. Uma última linha incompleta do manifesto é removida antes da próxima gravação.
- Projetos de código, reconhecidos por marcadores como `.git` ou `package.json`, não são movidos nem renomeados sem `--allow-project`.
- O mapa de pastas (`--map`) só aceita caminhos relativos dentro da raiz e fora das pastas protegidas.
- O `undo` remove as pastas que a própria execução criou, se continuarem vazias.
- Discos removíveis em `/run/media/` são tratados como pastas do usuário.
- Não há operação de exclusão geral nem alteração de permissões. Rollback de criação remove somente o arquivo criado por aquela operação, após validar seu hash.

## Movimento seguro

O MVP cria o nome de destino com `os.link`, que falha se o nome já existir, valida o hash no destino e então remove o nome de origem. Se houver falha, a origem é preservada sempre que possível e o evento registra o erro. Essa abordagem não cruza volumes e pode não funcionar em filesystems que desabilitam hard links.

## Manifesto e dados

O manifesto contém caminhos relativos, status, horário UTC e hashes, mas nenhum conteúdo dos arquivos. Ele fica dentro da raiz escolhida em `.ifa`. Faça backup desse manifesto junto com os dados caso o histórico de rollback seja importante. Uma linha JSONL inválida interrompe a leitura para evitar decisões silenciosas com histórico incompleto.

## Uso em compartilhamentos

Não aplique em diretórios compartilhados concorridos sem entender o comportamento do filesystem. O manifesto não implementa bloqueio distribuído. Conflitos detectados durante a operação são registrados sem sobrescrita.
