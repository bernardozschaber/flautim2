# Resultados: RetinaNet federado (FedAvg, FedProx, FedNova, FedBN)

> **Atenção:** este relatório descreve os pilotos de 2026-12-07 (semente única).
> Os tempos e a energia deles estão inflados pela configuração errada de threads.
> Os números válidos são as médias das sementes 42-46 em
> `retinanet/ferramentas/artigo/` (`teste_ic.csv`, `teste_por_semente.csv`,
> `custos.csv`), geradas por `retinanet/ferramentas/resultados_artigo.py`.

Jobs `tb-fedavg`, `tb-retinanet-fedprox`, `tb-retinanet-fednova` e `tb-retinanet-fedbn`, rodados em 07/12/2026 numa NVIDIA H200 inteira.

**Configuração:**
- 5 clientes, um por grupo de lâminas (não-IID).
- 30 rodadas × 1 época local.
- Hiperparâmetros do trial 9 do centralizado.
- μ = 0,01 no FedProx.

| Cliente | Lâminas | Treino | Val | Teste |
|---|---|---|---|---|
| 0 | S4 | 21 | 1 | 2 |
| 1 | S5 | 19 | 2 | 4 |
| 2 | S3, S7 | 35 | 8 | 7 |
| 3 | S1, S6 | 33 | 5 | 12 |
| 4 | S2, S8 | 31 | 4 | 15 |

## 1. Desempenho no teste

O teste usa as mesmas 40 imagens (614 bacilos) para todos. O limiar é 0,5 e o IoU é 0,1 (protocolo da tese).

| Experimento | Precisão | Recall | F1 | AP_TESE | AP_VOC | AP50 | Melhor rodada/época |
|---|---|---|---|---|---|---|---|
| Centralizado (optunaFocalF1) | **0,8546** | 0,8713 | 0,8629 | 0,8427 | **0,9369** | **0,7439** | 30 épocas |
| FedAvg | 0,8321 | **0,9202** | **0,8739** | **0,8757** | 0,9277 | 0,7020 | 26 |
| FedProx | 0,8379 | 0,9007 | 0,8681 | 0,8617 | 0,9242 | 0,6851 | 28 |
| FedNova | 0,8382 | 0,8941 | 0,8652 | 0,8552 | 0,9258 | 0,6788 | 30 |
| FedBN | 0,8194 | 0,9088 | 0,8618 | 0,8624 | 0,9242 | 0,7040 | 21 |

**O federado empatou com o centralizado.**
- As quatro estratégias ficaram a ±0,013 do centralizado no F1 e a até 0,013 abaixo no AP_VOC.
- O FedAvg teve o maior F1 (0,874) e o maior AP_TESE (0,876).
- O centralizado teve o maior AP_VOC (0,937) e o maior AP50 (0,744).
- Com só 40 imagens de teste, diferenças dessa ordem (~1 ponto) estão dentro do ruído. Para afirmar que uma estratégia é melhor seria preciso repetir com outras sementes ou fazer bootstrap no teste.

**O perfil de erro mudou.**
- Os modelos federados preveem mais caixas: 655–681, contra 626 no centralizado.
- Com isso têm recall maior (0,89–0,92 contra 0,87) e precisão menor (0,82–0,84 contra 0,85).
- O AP50 menor (0,68–0,70 contra 0,74) indica caixas um pouco menos ajustadas. Ele não muda a contagem de bacilos, que usa IoU 0,1.

**FedProx e FedNova não trouxeram ganho sobre o FedAvg.**
- Com 1 época local por rodada, os clientes se afastam pouco do modelo global.
- Esse afastamento é o problema que as duas estratégias corrigem.
- Para elas fazerem diferença, seriam necessárias mais épocas locais por rodada (por exemplo 3–5).

**O FedBN foi o melhor na validação, mas não no teste.**

| AP_VOC de validação | R1 | R3 | R5 | R10 | R15 | R20 | R25 | R30 | Máx. |
|---|---|---|---|---|---|---|---|---|---|
| FedAvg | 0,260 | 0,677 | 0,833 | 0,869 | 0,887 | 0,883 | 0,892 | 0,889 | 0,893 (R26) |
| FedProx | 0,253 | 0,682 | 0,823 | 0,873 | 0,889 | 0,893 | 0,897 | 0,894 | 0,898 (R28) |
| FedNova | 0,254 | 0,688 | 0,821 | 0,874 | 0,893 | 0,885 | 0,896 | 0,899 | 0,899 (R30) |
| FedBN | 0,228 | 0,642 | 0,778 | 0,869 | 0,896 | 0,907 | 0,918 | 0,919 | **0,920** (R21) |

- O FedBN começa mais devagar, passa os outros a partir da rodada 15 e chega a 0,920 na validação.
- No teste ele empata com os demais (0,924).
- A validação tem só 20 imagens: os clientes 0 e 1 validam com 1–2 imagens, sempre com o BN do próprio cliente. Isso deixa a medida instável.
- As quatro curvas estabilizam por volta da rodada 15; as últimas 10–15 rodadas acrescentam pouco.

## 2. Custo (tracker)

| | FedAvg | FedProx | FedNova | FedBN |
|---|---|---|---|---|
| Duração total do job | 3,10 h | 3,33 h | 4,11 h ⚠ | 3,17 h |
| Treino dos clientes (soma) | 2,75 h | 2,89 h | 2,81 h | 2,80 h |
| Tempo médio de 1 época local por cliente | 66 s | 69 s | 67 s | 67 s |
| Pico de VRAM por cliente | 2,65 GB | 2,83 GB | 2,65 GB | 2,65 GB |
| Pico de RAM por cliente | 4,6 GB | 4,6 GB | 4,8 GB | 4,6 GB |
| Energia de GPU dos clientes (NVML) | 419 Wh | 442 Wh | 429 Wh | 426 Wh |
| Energia total (CodeCarbon: CPU+GPU+RAM) | 1,25 kWh | 1,34 kWh | 1,66 kWh | 1,27 kWh |
| Emissões (rede elétrica do Brasil) | 0,137 kg CO₂e | 0,147 kg CO₂e | 0,183 kg CO₂e | 0,140 kg CO₂e |
| Envio por cliente | 145,6 MB | 145,6 MB | 145,6 MB | 145,2 MB |
| **Comunicação total** | **43,69 GB** | **43,69 GB** | **43,69 GB** | **43,56 GB** |

**Tempo por cliente**
- O tempo é proporcional ao número de imagens.
- Os clientes 0 e 1 (19–21 imagens) levam ~45–50 s por época; os clientes 2–4 (31–35 imagens) levam ~75–85 s.
- Num cenário real em paralelo, cada rodada espera o cliente mais lento, de ~85 s.

**Hardware modesto**
- Cada cliente usou ~2,7 GB de VRAM e ~4,6 GB de RAM.
- Isso cabe numa GPU de 4–6 GB, o que importa para a viabilidade em laboratórios públicos.
- O FedProx usa +180 MB porque guarda uma cópia do modelo global para o termo proximal.

**Comunicação**
- É igual nas quatro estratégias: 5 clientes × 30 rodadas × 2 × 145,6 MB.
- O FedBN economiza só 0,3%, porque o BatchNorm é pequeno: os 265 tensores de BN ocupam 0,4 MB.
- Para comparar: as imagens de todo o dataset somam **0,40 GB**. Treinar federado gasta **~110×** a banda de simplesmente enviar os dados uma vez.
- Para este modelo e este dataset, o federado não economiza rede. A justificativa é a privacidade e o fato de os dados ficarem no laboratório.

### ⚠ O tempo de agregação medido não é confiável em valor absoluto

| Agregação (média de 3) | FedAvg | FedProx | FedNova | FedBN |
|---|---|---|---|---|
| N = 5 | 14,3 s | 25,8 s | 109,5 s | 9,4 s |
| N = 10 | 31,7 s | 49,7 s | 208,2 s | 18,8 s |

Fazer a média de 36 M de parâmetros deveria levar uma fração de segundo. Rodei a mesma função `agregar` no Mac, com o modelo real e 5 clientes:
- FedAvg: **0,05 s**.
- FedNova: **0,07 s**.

**Causa.** O log de diagnóstico do job mostra `cgroup cpu.max=600000 100000` (cota de 6 CPUs) e `torch threads=112`. O PyTorch abre 112 threads para uma cota de 6 núcleos. O kernel então pausa o processo na maior parte de cada janela de 100 ms. Testei localmente: com 112 threads o tempo já sobe 3–6×, e no cluster a cota agrava muito mais. A amostragem de RAM a cada 5 ms não é a causa; o tempo é o mesmo com e sem ela.

**O que ainda vale:**
- A escala com N é **linear**: N = 10 leva ≈ 2× o tempo de N = 5 em todas as estratégias.
- A ordem relativa é FedBN < FedAvg < FedProx ≪ FedNova. O FedNova faz ~3 operações por tensor, contra 1 no FedAvg.
- A memória da agregação (modelos recebidos + global + novo) é 1,0 GB com N = 5 e 1,7 GB com N = 10.

**Efeito colateral.**
- Essa contenção provavelmente atrasa também o treino, no carregamento dos dados e no pós-processamento.
- O FedNova durou 1 h a mais que os outros só por causa da agregação: 49 min somados nas 30 rodadas.

**Corrigido depois destes jobs.** O `federado.py` agora lê a cota do cgroup e limita as threads do torch a ela (6 na plataforma). Em teste local, a agregação ficou em 0,03 s com N = 5 e 0,05 s com N = 10. Os números acima valem só para estes 4 jobs. O centralizado (`optunaFocalF1`) não foi alterado, para continuar idêntico ao run validado.

## 3. Pareto

Os arquivos estão em `retinanet/ferramentas/pareto_AP_VOC.{csv,md,png,pdf}` e `pareto_F1.*`.

Com um modelo só, todos os pontos federados caem em ~43,6 GB. A "fronteira" FedBN → FedAvg vem só da diferença de 0,3% na comunicação, então ainda não é um resultado. A figura passa a dizer algo quando entrarem modelos de tamanhos diferentes, como YOLOv5s (~7 M de parâmetros, ~28 MB por envio, ~8 GB por experimento) ou Faster R-CNN R50. Aí o eixo x se espalha e a pergunta "o modelo maior compensa?" aparece no gráfico.

## 4. Conclusões

1. **O RetinaNet federado por lâmina chega ao desempenho do centralizado.** O F1 de teste ficou entre 0,862 e 0,874, contra 0,863, com os dados de cada lâmina sem sair do "laboratório".
2. **O FedAvg simples basta neste cenário.** FedProx, FedNova e FedBN não trouxeram ganho no teste. O FedBN foi melhor na validação, mas ela é pequena demais para concluir.
3. **Custo por cliente compatível com hardware modesto:** ~2,7 GB de VRAM, ~70 s por rodada numa H200 e ~0,4 kWh no total.
4. **A rede é o custo dominante.** São 43,7 GB por experimento, ~1,5 GB por rodada, ~290 MB por cliente por rodada. Esse é o eixo em que um modelo menor deve ganhar.

## 5. Próximos passos sugeridos

- Refazer a medida de agregação com a correção de threads. Pode ser um job curto, só com `escalabilidade`.
- Repetir pelo menos o FedAvg e o centralizado com outras 2 sementes, ou fazer bootstrap no teste, para ter barras de erro.
- Testar FedProx e FedNova com 3–5 épocas locais e ~10 rodadas, onde devem fazer diferença e a comunicação cai 3×.
- Adicionar um modelo menor (YOLOv5s) com o mesmo tracker para popular o Pareto.
- Corrigir o vazamento de BN na validação do centralizado.
