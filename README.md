# Estudo Comparativo: Feature Extraction vs Fine-tuning (Few-Shot)

Experimento de classificação no **Fashion-MNIST** comparando duas estratégias de transfer learning com **ResNet18** pré-treinada no ImageNet, em regime **few-shot** (K=10 amostras/classe) e **30 simulações pareadas**.

## Requisitos

- Python 3.10+
- Conexão com internet na primeira execução (download do dataset e pesos ImageNet)

## Instalação

```bash
cd "av2 paiva"
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/macOS
source venv/bin/activate

pip install -r requirements.txt
```

## Execução

```bash
python main.py
```

O script:

1. Baixa o Fashion-MNIST e carrega ResNet18 com pesos ImageNet
2. Executa **60 runs** (30 seeds × 2 cenários), salvando `results/runs.csv` após cada run
3. Roda testes estatísticos e gera figuras em `results/figures/`

**Tempo estimado:** 1–3 h (GPU) | 6–10 h (CPU)

### Retomar execução interrompida

Se o processo parar, execute `python main.py` novamente. Runs já presentes em `results/runs.csv` (mesmo `seed` + `scenario`) são ignoradas.

## Estrutura

```
├── src/
│   ├── config.py       # Hiperparâmetros centralizados
│   ├── data.py         # Dataset e few-shot sampling
│   ├── model.py        # ResNet18 H₀ / H₁
│   ├── train.py        # Treino + early stopping
│   ├── experiment.py   # Loop das 60 runs
│   └── analysis.py     # Estatística + gráficos
├── results/
│   ├── runs.csv
│   ├── stats.json
│   ├── config.json
│   └── figures/
├── main.py
└── requirements.txt
```

## Cenários

| Cenário | Estratégia | Camadas treináveis |
|---------|------------|-------------------|
| **H₀** | Feature extraction | Apenas `fc` |
| **H₁** | Fine-tuning | `layer4` + `fc` (LR diferenciado) |

## Saídas

- `results/runs.csv` — métricas brutas de cada run
- `results/stats.json` — Shapiro-Wilk, teste pareado, Cohen's d, conclusão
- `results/figures/` — boxplot, histograma, curvas de aprendizado (H₀/H₁), scatter pareado, gap treino-teste

## Configuração

Todos os hiperparâmetros estão em `src/config.py` (`CONFIG`). A cópia usada na execução fica em `results/config.json`.

## Solução de problemas

| Problema | Ação |
|----------|------|
| Sem GPU | Normal; o código usa CPU automaticamente |
| Erro de download | Verifique internet ou baixe Fashion-MNIST manualmente em `data/` |
| Memória insuficiente | Reduza `batch_size` em `src/config.py` |

## Referência rápida — métricas por run

- Acurácia e F1 macro no test set (10.000 imagens)
- Acurácia no train set (subset few-shot)
- Tempo de treino (s)
- Histórico de loss/acc por época (JSON no CSV)
