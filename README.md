# Classificação de Espécies Iris com Redes Neurais

Este projeto apresenta o desenvolvimento de uma **Rede Neural Artificial (ANN)** para identificar espécies de flores Iris. O objetivo foi aplicar conceitos fundamentais de Engenharia de Software no desenvolvimento de modelos de Inteligência Artificial, focando em organização de código e tratamento de dados.

## Lógica de Desenvolvimento e Arquitetura

Neste projeto, tomei decisões técnicas para garantir que o modelo fosse eficiente e preciso:

* **Padronização de Dados:** Utilizei o `StandardScaler` para colocar todas as medidas na mesma escala. Isso é essencial em Redes Neurais para evitar que o modelo dê importância errada a uma característica apenas pelo tamanho do número.
* **Estrutura da Rede:** Desenvolvi uma rede sequencial com camadas densas de 64 e 32 neurônios. Usei a função de ativação **ReLU** nas camadas internas para facilitar o aprendizado de padrões complexos.
* **Configuração de Saída:** Defini **3 neurônios de saída** com a função **Softmax**. Escolhi o número 3 porque o conjunto de dados possui exatamente 3 classes de flores. A função Softmax transforma o resultado em probabilidades, indicando qual espécie é a mais provável.
* **Validação do Modelo:** Separei 30% dos dados exclusivamente para teste. Isso garante que o modelo realmente aprendeu a classificar e não apenas "decorou" os exemplos de treino.

## Ferramentas Utilizadas
* **Linguagem:** Python
* **Inteligência Artificial:** TensorFlow e Keras
* **Manipulação de Dados:** Pandas
* **Pré-processamento:** Scikit-Learn

## Como o Código Funciona
1.  **Leitura:** Os dados das flores são carregados e organizados em tabelas (DataFrames).
2.  **Preparação:** As características são normalizadas para melhorar o desempenho da rede.
3.  **Treinamento:** O modelo passa pelos dados 25 vezes (`epochs=25`) para ajustar seus pesos internos.
4.  **Previsão:** O sistema recebe novos dados e imprime uma tabela comparativa com a espécie prevista pela IA.
