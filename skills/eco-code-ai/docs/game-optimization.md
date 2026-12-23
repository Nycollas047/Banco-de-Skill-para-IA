# Otimização de jogos

Trate gameplay, frame pacing e apresentação como parte do contrato. Não remova iluminação, sombra, reflexo, material, textura, partícula, vegetação, animação ou pós-processamento como economia padrão.

## CPU e GPU

- CPU: meça game thread, render thread, física, animação, IA, entidades, draw-call submission, sincronização e espera de GPU.
- GPU: meça vertex/fragment/compute, overdraw, fill rate, largura de banda, render passes, shader variants e transferências CPU/GPU.
- Memória: acompanhe texturas, meshes, buffers, render targets, mipmaps, streaming, pools, ciclo de vida e duplicação de assets.

Primeiro verifique trabalho repetido, invalidação de cache, localidade, batching compatível, atualização fora de frequência, carregamento e lifetime. Mudar frequência, resolução, densidade ou fidelidade é tradeoff de qualidade e requer autorização/limite explícito.

## Comparação visual

Capture cenas e sequências determinísticas quando possível. Compare frame time, imagens de referência, métricas perceptuais (por exemplo SSIM/PSNR como sinais auxiliares) e diferenças temporais. Pixel-perfect sozinho é insuficiente diante de antialiasing, jitter, nondeterminismo e ruído de renderização. Inspecione áreas e efeitos relevantes; uma métrica global pode esconder uma regressão localizada.

O EcoCode AI não tem integração pronta com Unity, Unreal, Godot ou renderizadores customizados. Use profiler, captura e ferramentas já suportadas pelo projeto e descreva exatamente a configuração da engine.
