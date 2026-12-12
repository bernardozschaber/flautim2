# Resultados: RetinaNet federado com privacidade diferencial (runs de 10/12/2026)

Quatro jobs, um por estratégia (`fedavg_dp`, `fedprox_dp`, `fednova_dp`,
`fedbn_dp`). Configuração comum:

- 5 clientes, um por lâmina, e 30 rodadas de 8 épocas locais;
- DP-SGD com Opacus, ε = 8 e δ = 10⁻³ por cliente, corte C = 1;
- lote de 4 imagens, treinando só as cabeças (4,85 M parâmetros).

Logs em `*_dp/logs/v1-2026-12-10/` e saídas em `*_dp/outputs/v1-2026-12-10/`.
Esta é a **configuração v1**; a v2 está descrita no README.

## Resumo

Os quatro jobs rodaram até o fim (52 min cada) e a contabilidade de
privacidade fechou: ε gasto de 7,99 a 8,00 em todos os clientes. **Mas o
modelo não aprendeu.** O melhor checkpoint de todos os runs é o da rodada 1,
antes de o ruído agir de fato. O que vai para o teste é praticamente a
cabeça recém-inicializada.

## Teste (40 imagens, 614 caixas)

| Run | F1 (limiar 0,5) | AP_TESE | AP_VOC | F1 no limiar da validação |
|---|---|---|---|---|
| Centralizado (referência) | 0,8629 | 0,8427 | 0,9369 | — |
| FedAvg sem DP | 0,8739 | 0,8757 | 0,9277 | — |
| FedAvg + DP | 0,0200 | 0,0004 | 0,0409 | 0,0824 (0,25) |
| FedProx + DP | 0,0201 | 0,0004 | 0,0409 | 0,0824 (0,25) |
| FedNova + DP | 0,0646 | 0,0039 | 0,0541 | 0,0954 (0,40) |
| FedBN + DP | 0,0265 | 0,0007 | 0,0406 | 0,0850 (0,25) |

As diferenças entre as estratégias com DP são ruído: nenhuma passou da
rodada 1.

## O que aconteceu no treino

| Run | Perda de treino na rodada 1 | Pico da perda | Rodada 30 | AP_VOC (val) na rodada 1 → 30 |
|---|---|---|---|---|
| FedAvg + DP | 3,11 | 28,2 (rodada 3) | 6,45 | 0,038 → 0,001 |
| FedProx + DP | 3,11 | 27,9 | 6,42 | 0,039 → 0,001 |
| FedNova + DP | 3,11 | 24,6 | 6,25 | 0,053 → 0,001 |
| FedBN + DP | 3,11 | 29,8 | 9,75 | 0,038 → 0,001 |
| FedAvg sem DP | 2,84 | — | — | 0,26 → 0,52 → 0,68 (rodadas 1–3) |

Na rodada 1 o lr ainda está no aquecimento (6,5·10⁻⁴). Quando ele chega ao
valor cheio (1,9·10⁻³, rodada 3), a perda explode de 3 para 28. Depois cai
devagar conforme o cosseno reduz o lr, mas nunca volta ao ponto de partida.
O modelo vira ruído.

**Causa: o ruído é ~2000× maior que o sinal em cada passo.**

- Depois do corte, a média dos gradientes do lote tem norma de no máximo
  C = 1.
- O ruído somado tem desvio σ·C/B por coordenada: 3,84 / 4 ≈ 0,96 no
  cliente 0. Sobre 4,85 M parâmetros, isso dá uma norma de
  ≈ 0,96 × √4,85·10⁶ ≈ **2100**.
- O momentum de 0,95 (vindo do Optuna, sem DP) acumula esse ruído por ~20
  passos. O lr não foi ajustado para DP.
- A média de 5 clientes só reduz o ruído em √5 ≈ 2,2×.

## Custo

| Run | Duração | Comunicação | Energia GPU (clientes) | Agregação média | VRAM pico |
|---|---|---|---|---|---|
| FedAvg sem DP | 186 min | 43,7 GB | 419 Wh | 18 s* | 2648 MiB |
| FedAvg + DP | 52 min | 5,82 GB | 133 Wh | 8 ms | 1086 MiB |
| FedProx + DP | 51 min | 5,82 GB | 160 Wh | 8 ms | 1295 MiB |
| FedNova + DP | 51 min | 5,82 GB | 128 Wh | 19 ms | 1086 MiB |
| FedBN + DP | 52 min | 5,81 GB | 163 Wh | 8 ms | 1086 MiB |

\* run anterior, ainda com 112 threads numa cota de 6 CPUs. Com a correção
das threads, a agregação caiu para milissegundos.

- A comunicação é 7,5× menor porque só as cabeças trafegam (19,4 MB por
  envio, contra 145,6 MB).
- O run é mais rápido porque o backbone fica congelado e só as cabeças têm
  gradiente.
- **O CodeCarbon falhou ao fechar nos quatro runs** (veja abaixo). Não há
  energia total de CPU + GPU + RAM, só a energia da GPU medida pela NVML.

## Correções feitas depois destes runs

- **CodeCarbon** (`tracker.py`, todas as pastas e o centralizado):
  - Na versão 3.3.3, o `stop()` engole qualquer exceção, só registra um
    aviso e não preenche `final_emissions_data`. Com `log_level="error"`,
    esse aviso não aparecia.
  - Agora o aviso aparece no log, com o motivo.
  - Se o `stop()` falhar, os totais vêm do que a CodeCarbon acumulou nas
    medições periódicas, marcados com `codecarbon_parcial: true`.

## Próximo passo (implementado em 12/12 como configuração v2)

O controle sem ruído virou a pasta `fedavg_dp_controle/`. Os itens 2 e 3
viraram o padrão das pastas `*_dp`: lote = cliente inteiro, 4 épocas locais,
sem momentum, lr 0,05 e escopo `ultimas`. Os detalhes estão no README, seção
"Configuração v1 e v2". A lista original:

Ordem do mais barato para o mais caro:

1. **Controle sem ruído** (`RETINA_DP_RUIDO=0` numa pasta `*_dp`). Mantém o
   corte por amostra, o BatchNorm congelado e só as cabeças treinando. Se
   esse run também falhar, o problema não é o ruído, e sim o congelamento,
   o corte ou o lr. Custa ~50 min.
2. **Hiperparâmetros próprios para DP:**
   - sem momentum (ou 0,5) e lr menor;
   - lote muito maior: o cliente inteiro por passo, com taxa de amostragem
     1. Com B ≈ 30 em vez de 4, o ruído por coordenada cai ~8× para o
     mesmo σ;
   - menos passos no total, porque cada passo gasta privacidade.
3. **Menos parâmetros treináveis**, por exemplo só a última camada da
   cabeça de classificação. A norma do ruído cresce com √d.
4. **ε maior (32 ou 64)** como teto de referência, para saber até onde a DP
   chega neste conjunto de dados pequeno (19–35 imagens por cliente).
