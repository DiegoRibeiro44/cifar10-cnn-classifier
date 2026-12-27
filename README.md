# CIFAR-10 CNN Classifier

Experimento de deep learning para classificação de imagens do conjunto **CIFAR-10** com uma rede neural convolucional.

## Problema resolvido

Treinar uma CNN capaz de reconhecer dez classes de imagens coloridas.

## Abordagem

- carregamento do dataset CIFAR-10 via TensorFlow/Keras;
- normalização dos pixels;
- arquitetura convolucional com batch normalization e dropout;
- treinamento, validação e avaliação final.

## Stack

- Python 3.10+
- TensorFlow / Keras
- matplotlib

## Estrutura

```text
cifar10-cnn-classifier/
├── README.md
├── requirements.txt
├── .gitignore
├── outputs/
└── src/
    └── cifar10_cnn_classifier.py
```

## Dados

O CIFAR-10 é **baixado automaticamente** pelo TensorFlow/Keras (`datasets.cifar10.load_data()`)
na primeira execução, ficando em cache do Keras (`~/.keras/datasets`). É preciso conexão com a
internet na primeira vez.

## Como executar

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS
pip install -r requirements.txt
python src/cifar10_cnn_classifier.py
```

> Treino de CNN é intensivo; recomenda-se GPU, mas roda em CPU (mais lento).

## Resultado esperado

O script imprime o `summary()` da rede, mostra as curvas de acurácia por época e reporta a acurácia final no conjunto de teste.

## Resultado obtido

Uma execução completa de 50 épocas em CPU, com TensorFlow 2.22.1:

| Conjunto | Acurácia |
|---|---|
| Teste (10.000 imagens) | **85,6%** |
| Treino, na última época | 94,8% |

A diferença entre treino e teste indica algum sobreajuste. O script não fixa a semente aleatória, então o valor varia um pouco a cada execução.

## Licença

Código sob a [licença MIT](LICENSE). Dados, enunciados e outros materiais de terceiros seguem os termos de origem.
