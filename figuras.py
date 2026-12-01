"""Gera as figuras do README a partir de resultados.json (sem treinar nada).

    python figuras.py

O mapa de atenção (figuras/mapa_atencao.png) é a imagem salva na saída do
notebook; este script gera os outros três gráficos.
"""
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAIZ = pathlib.Path(__file__).resolve().parent
SAIDA = RAIZ / "figuras"
R = json.loads((RAIZ / "resultados.json").read_text(encoding="utf-8"))

# Paleta categórica (ordem fixa) e tintas de texto/referência
COR = {"transformer": "#257de0", "lstm": "#f47230", "rnn": "#00b894"}
TEXTO, TEXTO_2, GRADE, REF = "#191919", "#666666", "#e6e6e6", "#8c8c8c"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRADE, "axes.labelcolor": TEXTO_2,
    "xtick.color": TEXTO_2, "ytick.color": TEXTO_2, "text.color": TEXTO,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 150,
})


def eixo_limpo(ax):
    for lado in ("top", "right", "left"):
        ax.spines[lado].set_visible(False)
    ax.tick_params(length=0)
    ax.yaxis.grid(True, color=GRADE, lw=0.8)
    ax.set_axisbelow(True)


def referencia(ax, y, texto, x_texto, ha="right", abaixo=False):
    ax.axhline(y, color=REF, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.text(x_texto, y - 0.015 if abaixo else y + 0.015, texto, color=TEXTO_2, fontsize=8.5,
            ha=ha, va="top" if abaixo else "bottom")


def fmt(v):
    return f"{v:.3f}".replace(".", ",")


# 1. Acurácia por distância, sequências de 40 símbolos ------------------------
longo = R["longo"]
faixas = list(longo["transformer"]["por_distancia"])
nomes = {"transformer": "Transformer", "lstm": "LSTM", "rnn": "RNN simples"}
fig, ax = plt.subplots(figsize=(7.5, 4.2))
eixo_limpo(ax)
x = range(len(faixas))
# deslocamento vertical do rótulo final, para Transformer e LSTM não se sobreporem
desloca = {"transformer": 0.035, "lstm": -0.035, "rnn": -0.045}
for chave in ("transformer", "lstm", "rnn"):
    ys = [longo[chave]["por_distancia"][f] for f in faixas]
    ax.plot(x, ys, color=COR[chave], lw=2, marker="o", ms=7,
            markeredgecolor="white", markeredgewidth=2, label=nomes[chave], zorder=3)
    ax.text(len(faixas) - 1 + 0.12, ys[-1] + desloca[chave],
            f"{nomes[chave]}  {fmt(longo[chave]['acc'])} (total)",
            color=TEXTO, fontsize=9, va="center")
referencia(ax, 1 / R["variante"]["k"], "acaso (1/3)", 0.5, ha="center", abaixo=True)
referencia(ax, longo["regra_maioria_acc"], f"regra da maioria ({fmt(longo['regra_maioria_acc'])})",
           0.5, ha="center")
ax.set_xticks(list(x), faixas)
ax.set_xlim(-0.2, len(faixas) - 1 + 1.15)
ax.set_ylim(0, 1.08)
ax.set_xlabel("distância do alvo até o fim da sequência (passos)")
ax.set_ylabel("acurácia")
ax.set_title("Sequências de 40 símbolos: acurácia por distância")
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.52), frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(SAIDA / "acuracia_por_distancia_40.png")
plt.close(fig)

# 2. Escala da codificação de posição -----------------------------------------
escala = R["escala"]
rotulos = [e.replace(".", ",") for e in escala]
valores = list(escala.values())
fig, ax = plt.subplots(figsize=(7.5, 3.8))
eixo_limpo(ax)
barras = ax.bar(range(len(valores)), valores, width=0.55, color=COR["transformer"], zorder=3)
for b, v in zip(barras, valores):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.02, fmt(v), ha="center", va="bottom",
            fontsize=9, color=TEXTO)
maioria = R["dados"]["regra_maioria_acc"]
referencia(ax, maioria, f"regra da\nmaioria\n({fmt(maioria)})", len(valores) - 0.6, ha="left")
ax.set_xticks(range(len(valores)), rotulos)
ax.set_xlim(-0.5, len(valores) + 0.1)
ax.set_ylim(0, 1.12)
ax.set_xlabel("escala da codificação de posição (0 = sem posição)")
ax.set_ylabel("acurácia")
ax.set_title("Transformer, 16 símbolos: acurácia pela escala da posição")
fig.tight_layout()
fig.savefig(SAIDA / "escala_posicao.png")
plt.close(fig)

# 3. Teste de troca ------------------------------------------------------------
troca = R["troca"]
metricas = [("segue_troca", "troca no alvo:\nresposta segue a troca"),
            ("muda_controle", "troca no vizinho:\nresposta muda")]
modelos = [("completo", "Transformer completo", COR["transformer"]),
           ("sem_posicao", "Transformer sem posição", COR["lstm"])]
fig, ax = plt.subplots(figsize=(7.5, 3.8))
eixo_limpo(ax)
largura = 0.32
for j, (chave, nome, cor) in enumerate(modelos):
    xs = [i + (j - 0.5) * (largura + 0.03) for i in range(len(metricas))]
    vs = [troca[chave][m] for m, _ in metricas]
    ax.bar(xs, vs, width=largura, color=cor, label=nome, zorder=3)
    for xi, v in zip(xs, vs):
        ax.text(xi, v + 0.02, fmt(v), ha="center", va="bottom", fontsize=9, color=TEXTO)
ax.set_xticks(range(len(metricas)), [r for _, r in metricas])
ax.set_ylim(0, 1.15)
ax.set_ylabel("fração das sequências de teste")
ax.set_title("Teste de troca: o que muda a resposta do modelo")
ax.legend(loc="upper right", frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(SAIDA / "teste_de_troca.png")
plt.close(fig)

print("figuras geradas em", SAIDA)
