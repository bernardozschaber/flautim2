"""Tabela e grafico de Pareto: desempenho x custo total de comunicacao.

Junta os resumos do tracker (tracker/resumo.json) de varios experimentos
e responde: o custo adicional de um modelo maior (ou de uma estrategia)
se justifica pelo desempenho?

Uso (rodar local, depois de baixar os outputs da plataforma):

    python retinanet/ferramentas/pareto.py \\
        retinanet/federado/*/outputs retinanet/centralizado/optunaFocalF1/outputs \\
        --saida retinanet/ferramentas/pareto

Cada argumento e uma pasta; o script procura nela (recursivamente)
tracker/resumo.json. Experimentos centralizados sem tracker entram pelo
optuna/test_metrics.json, com custo de comunicacao zero: aparecem como
linha de referencia, nao como ponto (o eixo x e logaritmico).

Gera <saida>.csv, <saida>.md (tabela) e <saida>.png/.pdf (grafico).
Pontos na fronteira de Pareto (nenhum outro tem metrica maior com
comunicacao menor ou igual) ficam marcados na tabela e ligados no grafico.

Cores: uma por modelo (identidade), na ordem fixa da paleta; a estrategia
vai no formato do marcador e no rotulo de cada ponto.
"""
import argparse
import csv
import json
import math
from pathlib import Path

# Paleta categorica validada (validate_palette.js, modo claro): ordem fixa.
CORES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARCADORES = {
    "fedavg": "o", "fedprox": "s", "fednova": "D", "fedbn": "^",
    "fedavg+dp": "P", "fedprox+dp": "X", "fednova+dp": "*", "fedbn+dp": "v", "fedavg+dp-sem-ruido": "p",
}
TEXTO = "#1f1f1f"
TEXTO_SECUNDARIO = "#6b6b6b"
GRADE = "#e6e6e6"

METRICAS = {
    "AP_VOC": "AP (IoU 0,1, todos os pontos)",
    "AP50": "AP50 (IoU 0,5)",
    "AP_TESE": "AP da tese (IoU 0,1)",
    "F1": "F1 (limiar 0,5)",
}


def ler_experimentos(pastas):
    linhas = []
    for pasta in pastas:
        pasta = Path(pasta)
        resumos = sorted(pasta.rglob("tracker/resumo.json"))
        for caminho in resumos:
            if "testes" in caminho.parts:
                continue
            r = json.loads(caminho.read_text())
            m = r.get("metricas_teste") or {}
            linhas.append({
                "experimento": r.get("experimento", caminho.parent.parent.name),
                "modelo": r.get("modelo", "?"),
                "estrategia": r.get("estrategia", "?"),
                "clientes": r.get("n_clientes"),
                "rodadas": r.get("rodadas"),
                "parametros_m": r.get("parametros_modelo", float("nan")) / 1e6,
                "mb_por_envio": r.get("mb_por_envio", float("nan")),
                "comunicacao_gb": r.get("comunicacao_total_gb", float("nan")),
                "treino_clientes_h": r.get("tempo_treino_clientes_total_s", float("nan")) / 3600,
                "epoca_local_s": r.get("tempo_por_epoca_medio_s", float("nan")),
                "pico_vram_mib": r.get("pico_vram_cliente_mib", float("nan")),
                "energia_gpu_wh": r.get("energia_gpu_clientes_total_wh", float("nan")),
                "agregacao_s": r.get("tempo_agregacao_medio_s", float("nan")),
                "agregacao_n5_s": (r.get("escalabilidade") or {}).get("5", float("nan")),
                "agregacao_n10_s": (r.get("escalabilidade") or {}).get("10", float("nan")),
                "co2_kg": r.get("codecarbon_emissoes_kgco2eq", float("nan")),
                **{k: m.get(k, float("nan")) for k in ("PRECISION", "RECALL", "F1", "AP_TESE", "AP_VOC", "AP50")},
                "origem": str(caminho),
            })
        if not resumos:
            for caminho in sorted(pasta.rglob("optuna/test_metrics.json")):
                if "testes" in caminho.parts:
                    continue
                m = json.loads(caminho.read_text()).get("metricas", {})
                linhas.append({
                    "experimento": caminho.parent.parent.parent.name,
                    "modelo": "RetinaNet R50-FPN v2",
                    "estrategia": "centralizado",
                    "clientes": 1,
                    "comunicacao_gb": 0.0,
                    **{k: m.get(k, float("nan")) for k in ("PRECISION", "RECALL", "F1", "AP_TESE", "AP_VOC", "AP50")},
                    "origem": str(caminho),
                })
    return linhas


def marcar_pareto(linhas, metrica):
    federados = [l for l in linhas if l["estrategia"] != "centralizado"]
    for l in linhas:
        l["pareto"] = False
    for l in federados:
        dominado = any(
            o is not l
            and o["comunicacao_gb"] <= l["comunicacao_gb"]
            and o[metrica] >= l[metrica]
            and (o["comunicacao_gb"] < l["comunicacao_gb"] or o[metrica] > l[metrica])
            for o in federados
        )
        l["pareto"] = not dominado


def fmt(valor, casas=2):
    if valor is None:
        return "-"
    if isinstance(valor, float):
        return "-" if math.isnan(valor) else f"{valor:.{casas}f}"
    return str(valor)


def gravar_tabela(linhas, metrica, saida):
    colunas = [
        "experimento", "modelo", "estrategia", "clientes", "rodadas", "parametros_m",
        "mb_por_envio", "comunicacao_gb", "treino_clientes_h", "epoca_local_s", "pico_vram_mib",
        "energia_gpu_wh", "agregacao_s", "agregacao_n5_s", "agregacao_n10_s", "co2_kg",
        "PRECISION", "RECALL", "F1", "AP_TESE", "AP_VOC", "AP50", "pareto", "origem",
    ]
    with open(saida.with_suffix(".csv"), "w", newline="") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=colunas, extrasaction="ignore")
        escritor.writeheader()
        for l in linhas:
            escritor.writerow({c: l.get(c, "") for c in colunas})

    cabecalho = [
        ("Experimento", "experimento", None), ("Modelo", "modelo", None),
        ("Estrategia", "estrategia", None), ("Param. (M)", "parametros_m", 1),
        ("MB/envio", "mb_por_envio", 1), ("Comunic. (GB)", "comunicacao_gb", 2),
        ("Treino (h)", "treino_clientes_h", 2), ("Epoca local (s)", "epoca_local_s", 0),
        ("VRAM pico (MiB)", "pico_vram_mib", 0), ("Energia GPU (Wh)", "energia_gpu_wh", 1),
        ("Agreg. N=5 (s)", "agregacao_n5_s", 3), ("Agreg. N=10 (s)", "agregacao_n10_s", 3),
        ("F1", "F1", 4), ("AP_TESE", "AP_TESE", 4), ("AP_VOC", "AP_VOC", 4), ("AP50", "AP50", 4),
        ("Pareto", "pareto", None),
    ]
    texto = ["| " + " | ".join(c[0] for c in cabecalho) + " |",
             "|" + "|".join("---" for _ in cabecalho) + "|"]
    for l in sorted(linhas, key=lambda l: (l["comunicacao_gb"], -l.get(metrica, 0))):
        celulas = []
        for _, chave, casas in cabecalho:
            valor = l.get(chave)
            if chave == "pareto":
                celulas.append("sim" if valor else "")
            else:
                celulas.append(fmt(valor, casas) if casas is not None else fmt(valor))
        texto.append("| " + " | ".join(celulas) + " |")
    texto.append("")
    texto.append(f"Fronteira de Pareto: {metrica} no teste x comunicacao total (download + upload, fp32).")
    saida.with_suffix(".md").write_text("\n".join(texto) + "\n")


def desenhar(linhas, metrica, saida):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    federados = [l for l in linhas if l["estrategia"] != "centralizado" and l["comunicacao_gb"] > 0]
    centralizados = [l for l in linhas if l["estrategia"] == "centralizado"]
    modelos = []
    for l in linhas:
        if l["modelo"] not in modelos:
            modelos.append(l["modelo"])
    cor = {m: CORES[i % len(CORES)] for i, m in enumerate(modelos)}

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXTO_SECUNDARIO, "axes.labelcolor": TEXTO,
                         "xtick.color": TEXTO_SECUNDARIO, "ytick.color": TEXTO_SECUNDARIO})
    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=200)
    ax.grid(True, which="major", color=GRADE, linewidth=0.6)
    ax.set_axisbelow(True)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)

    fronteira = sorted((l for l in federados if l["pareto"]), key=lambda l: l["comunicacao_gb"])
    if len(fronteira) > 1:
        ax.plot([l["comunicacao_gb"] for l in fronteira], [l[metrica] for l in fronteira],
                color=TEXTO_SECUNDARIO, linewidth=1, linestyle="--", zorder=1, label="fronteira de Pareto")

    # Pontos quase no mesmo lugar (mesmo modelo, custo quase igual) ganham
    # rotulos empilhados, para nenhum texto cobrir outro.
    ja_rotulados = []
    for l in sorted(federados, key=lambda l: (l["comunicacao_gb"], l[metrica])):
        ax.scatter(l["comunicacao_gb"], l[metrica], s=60, marker=MARCADORES.get(l["estrategia"], "o"),
                   color=cor[l["modelo"]], edgecolors="white", linewidths=2, zorder=3)
        vizinhos = sum(
            1 for x, y in ja_rotulados
            if abs(math.log10(l["comunicacao_gb"]) - math.log10(x)) < 0.02 and abs(l[metrica] - y) < 0.03
        )
        ax.annotate(l["estrategia"], (l["comunicacao_gb"], l[metrica]), xytext=(7, 3 + 10 * vizinhos),
                    textcoords="offset points", fontsize=8, color=TEXTO)
        ja_rotulados.append((l["comunicacao_gb"], l[metrica]))

    for l in centralizados:
        ax.axhline(l[metrica], color=cor[l["modelo"]], linewidth=1, linestyle=":", zorder=2)
        ax.annotate(f"centralizado ({l['experimento']})", xy=(0.01, l[metrica]), xycoords=("axes fraction", "data"),
                    xytext=(0, 3), textcoords="offset points", fontsize=8, color=TEXTO_SECUNDARIO)

    ax.set_xscale("log")
    from matplotlib.ticker import FuncFormatter

    rotulo_gb = FuncFormatter(lambda v, _: f"{v:g}")
    ax.xaxis.set_major_formatter(rotulo_gb)
    ax.xaxis.set_minor_formatter(rotulo_gb)
    ax.set_xlabel("Comunicacao total no treino (GB, escala log)")
    ax.set_ylabel(f"{METRICAS.get(metrica, metrica)} no teste")
    ax.set_title(f"{metrica} x custo de comunicacao", loc="left", fontsize=10, color=TEXTO)

    # legenda: modelos (cor) e estrategias (marcador); sempre presente
    from matplotlib.lines import Line2D

    itens = [Line2D([], [], marker="o", linestyle="", color=cor[m], markersize=7, label=m) for m in modelos]
    estrategias = [e for e in MARCADORES if any(l["estrategia"] == e for l in federados)]
    itens += [Line2D([], [], marker=MARCADORES[e], linestyle="", color=TEXTO_SECUNDARIO, markersize=6, label=e)
              for e in estrategias]
    if len(fronteira) > 1:
        itens.append(Line2D([], [], color=TEXTO_SECUNDARIO, linestyle="--", label="fronteira de Pareto"))
    ax.legend(handles=itens, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(saida.with_suffix(".png"))
    fig.savefig(saida.with_suffix(".pdf"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pastas", nargs="+")
    parser.add_argument("--metrica", default="AP_VOC", choices=sorted(METRICAS))
    parser.add_argument("--saida", default="pareto")
    args = parser.parse_args()
    linhas = ler_experimentos(args.pastas)
    if not linhas:
        raise SystemExit("nenhum tracker/resumo.json ou optuna/test_metrics.json encontrado")
    marcar_pareto(linhas, args.metrica)
    saida = Path(args.saida)
    saida.parent.mkdir(parents=True, exist_ok=True)
    gravar_tabela(linhas, args.metrica, saida)
    desenhar(linhas, args.metrica, saida)
    print(saida.with_suffix(".md").read_text())
    print(f"gravados: {saida.with_suffix('.csv')}, .md, .png, .pdf")


if __name__ == "__main__":
    main()
