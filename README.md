# Ponderada: um Transformer para o abM

**Nome:** Marcela Costa
**Matrícula:** A2025.1A.0149

## Como rodar os testes

```sh
python -m pip install -r requirements.txt
python -m pytest testes -q
```

Os 20 testes passam. Para reproduzir os experimentos, basta rodar `ponderada.ipynb` do início ao fim (*Run All*). O notebook grava `resultados.json`, de onde saem todos os números deste documento. Neste computador a execução levou 9,5 minutos em CPU, com Python 3.12.3 e torch 2.15.0.

## O que mudamos no notebook para preencher o caderno

O caderno pede números que o notebook original não calculava: médias de três seeds, a acurácia da RNN separada em metades de distância, a troca de uma letra qualquer (não só a vizinha do alvo) e um Transformer com a entrada como número. Para poder responder o caderno por completo, acrescentei uma **seção 9, "Números extras para o caderno"**, no fim do `ponderada.ipynb`, antes da gravação dos resultados. Ela grava tudo numa chave nova, `caderno`, do `resultados.json`.

A alteração foi feita para não mexer no que já existia. Nenhum hiperparâmetro mudou. A seed 0 de cada experimento é o próprio modelo treinado nas seções 1 a 8, e as seeds 1 e 2 repetem o mesmo treino com outra semente (o *offset* da seção mais 100 e mais 200). Nas células antigas, só duas linhas mudaram: a seção 8 passou a guardar as previsões dos modelos de 40 símbolos, e a célula final passou a imprimir a seção nova. Depois de rodar o notebook inteiro de novo, comparei o `resultados.json` com a versão anterior: todos os números das seções 1 a 8 ficaram idênticos. O Transformer com entrada como número é definido dentro do próprio notebook; `modelo.py` não foi alterado.

## Estrutura do repositório

| Arquivo | Conteúdo |
|---|---|
| `modelo.py` | codificação de posição senoidal, atenção com várias cabeças e bloco do encoder com pré-normalização, escritos do zero (sem `nn.MultiheadAttention`, `nn.TransformerEncoder` nem `scaled_dot_product_attention`) |
| `analise.py` | regra da maioria e teste de troca |
| `abm.py` | dados, variante, RNN de comparação e treino (veio pronto, sem alteração) |
| `ponderada.ipynb` | notebook executado, com as saídas (a seção 9 calcula os números extras do caderno) |
| `resultados.json` | números da execução que está no notebook |
| `figuras.py` | gera os gráficos de `figuras/` a partir de `resultados.json`, sem treinar nada (`python figuras.py`) |
| `figuras/` | imagens usadas neste README; o mapa de atenção é a saída do próprio notebook |
| `caderno.pdf` | caderno preenchido |
| `testes/` | testes automáticos |

## Por que este experimento

O abM é o problema que usamos na aula de RNN para mostrar a principal dificuldade de uma rede recorrente. A sequência é formada por letras sorteadas e tem um M em alguma posição. A resposta certa é a letra que está um número fixo de posições (o *gap*) antes do M. Para uma RNN, isso é difícil porque ela lê a sequência da esquerda para a direita e só responde no último passo. Ela precisa guardar a letra do alvo no estado oculto e carregá-la até o fim, sem saber ainda onde o M vai aparecer. Quanto mais longa a sequência, mais longo é esse caminho e mais o treino sofre com gradientes que somem ou explodem.

O Transformer ataca o problema de outro jeito. Ele não carrega nada passo a passo: na posição do M, a atenção pode consultar diretamente qualquer outra posição da sequência. Em princípio, basta uma cabeça de atenção aprender a olhar "*gap* posições antes de mim". Esta ponderada testa se isso acontece de fato e se o modelo resolve o problema pelo mecanismo esperado, e não por algum atalho estatístico. Também testa o que isso custa: sem informação de posição, a atenção não tem como saber o que é "antes".

A minha matrícula gera a variante com **gap 6** e **3 símbolos** (`a`, `b`, `c`), com semente 509543. Assim, o acaso é 1/3 ≈ 0,333. Todas as acurácias abaixo são medidas em 2.000 sequências de teste, e nenhuma delas aparece idêntica no treino, então os acertos não vêm de memorização.

## O que os números revelam

### O Transformer resolve o problema, e pelo motivo certo

Com sequências de 16 símbolos, o Transformer completo (2 blocos, 2 cabeças, `d_modelo` 32, cerca de 17 mil parâmetros) acertou **100%** do teste, com perda final zero. Uma acurácia perfeita sozinha não prova que o modelo encontrou a regra. Por isso, o notebook faz duas verificações do mecanismo.

A primeira são os mapas de atenção. Se a consulta do M espalhasse o peso por igual entre as 16 posições, cada uma receberia 0,0625. Na camada 0, as duas cabeças ficam próximas disso no alvo (0,084 e 0,063). Na camada 1, a cabeça 0 põe **0,920** do peso exatamente na posição do alvo, quase 15 vezes o uniforme, e a cabeça 1 põe 0,585. A divisão de trabalho faz sentido: a primeira camada prepara as representações e a segunda faz a busca.

![Mapas de atenção da consulta do M em três sequências de teste](figuras/mapa_atencao.png)

*Peso que a consulta do M dá a cada posição, em três sequências de teste. Cada linha é uma cabeça (`c1 h0` é a camada 1, cabeça 0) e a linha vermelha marca o alvo, 6 posições antes do M. Nos três exemplos, a cabeça `c1 h0` fica escura exatamente no alvo, seja qual for a posição do M.*

Um mapa de atenção mostra para onde o modelo olha, mas não prova que aquilo decide a resposta. Essa é a função do teste de troca. Ao trocar só a letra do alvo, a resposta do modelo passou a ser a nova letra em **100%** dos casos. Ao trocar só a letra vizinha do alvo, a resposta **nunca** mudou, e o mesmo vale ao trocar uma letra qualquer, sorteada entre as posições que não são o alvo nem o M (0% de respostas alteradas). Ou seja, o modelo depende da letra certa e ignora todas as outras. Esse é o resultado que um modelo que realmente implementa a regra do abM deveria dar.

![Teste de troca: modelo completo contra modelo sem posição](figuras/teste_de_troca.png)

*Com posição, a resposta acompanha a letra do alvo em todos os casos e ignora a vizinha. Sem posição, as duas trocas mexem na resposta de forma parcial, porque o modelo só reage à contagem de letras.*

### Sem posição, o Transformer vira a regra da maioria

| Escala da codificação de posição | 0,0 | 0,1 | 0,3 | 1,0 | 3,0 |
|---|---|---|---|---|---|
| Acurácia | 0,451 | 0,467 | 1,000 | 1,000 | 1,000 |

Sem codificação de posição, a atenção vê um conjunto de letras, não uma sequência: embaralhar a entrada não muda nada. Nesse caso, a melhor estratégia possível é apostar na letra mais frequente, porque o alvo é uma das letras contadas. O modelo sem posição chegou a 0,451, praticamente igual à regra da maioria (0,452), e concordou com ela em 91% das respostas. Isso não é sorte de uma semente: nas três seeds ele fez 0,451, 0,4515 e 0,4485, com média 0,450. O teste de troca confirma: sem posição, trocar o alvo só "funciona" em 46% dos casos, e trocar o vizinho muda a resposta em 25%. O modelo reage a qualquer letra que mude a contagem, não ao alvo.

A tabela de escalas mostra que o sinal de posição precisa de uma intensidade mínima. Com escala 0,1, a posição fica pequena demais perto do embedding das letras, e o modelo não sai da regra da maioria: nas três seeds, 0,467, 0,451 e 0,446. O 0,467 da seed 0, um pouco acima da maioria, não se repete nas outras. A partir de 0,3, ele resolve o problema completamente, e aumentar até 3,0 não atrapalha.

![Acurácia do Transformer pela escala da codificação de posição](figuras/escala_posicao.png)

*As escalas 0 e 0,1 ficam coladas na regra da maioria; a partir de 0,3 o modelo acerta tudo.*

### O Transformer não generaliza para posições que não viu

Quando o treino só tem o M antes da posição 11, o modelo acerta 100% das sequências de teste com o M nessas mesmas posições, mas só **0,404** quando o M aparece entre as posições 11 e 15. Isso fica perto do acaso e abaixo da própria regra da maioria. Com a codificação de posição absoluta, o modelo não aprendeu a regra relativa "olhe 6 posições antes do M". Ele aprendeu algo ligado às posições específicas que viu. É a principal fraqueza que medi no Transformer, e ela vem da forma como a posição entra no modelo, não da atenção em si.

### A entrada como número também funciona

O caderno discute o que acontece quando cada letra entra como um número (a = 1, b = 2, c = 3, M = 4) e o vetor de entrada é x × w + c, em vez de um vetor livre por símbolo. Pela conta, isso impõe uma ordem entre as letras: na atenção, a nota de b fica sempre entre as notas de a e de c. Mesmo assim, o Transformer com essa entrada acertou **100%** nas três seeds. No meu modelo, a entrada passa por uma LayerNorm antes da atenção e recebe a codificação de posição somada, e as duas coisas quebram a linearidade em x. A restrição existe na conta, mas não impediu o aprendizado neste modelo.

## Transformer contra RNN

Os três modelos foram treinados com os mesmos dados, as mesmas 30 épocas, a mesma taxa de aprendizado e número parecido de parâmetros. A RNN simples e a LSTM são as da aula de RNN: leem a sequência inteira e respondem no último passo.

| Modelo | Parâmetros | 16 símbolos (seeds 0 · 1 · 2) | 40 símbolos (seeds 0 · 1 · 2) |
|---|---|---|---|
| Transformer | 17.379 | 1,000 · 1,000 · 1,000 | **1,000 · 1,000 · 1,000** |
| RNN simples | 12.899 | 0,994 · 1,000 · **0,673** | **0,348 · 0,337 · 0,338** |
| LSTM | 16.019 | 1,000 (só seed 0) | 0,975 (só seed 0) |
| Regra da maioria | — | 0,452 | 0,417 |

A LSTM ficou com uma seed só, porque o caderno pede três seeds apenas para a RNN e o Transformer.

| Distância do alvo ao fim (40 símbolos) | 0–9 | 10–19 | 20–29 | 30+ |
|---|---|---|---|---|
| Transformer | 1,000 | 1,000 | 1,000 | 1,000 |
| LSTM | 0,983 | 0,960 | 0,979 | 0,982 |
| RNN simples | 0,328 | 0,366 | 0,341 | 0,347 |

Com 16 símbolos, as três seeds mudaram a leitura que eu fazia com uma só. Na seed 0, a RNN simples errou só 12 de 2.000 sequências, e parecia não haver diferença entre os modelos. Com mais seeds, ela fez 1,000 na seed 1, mas parou em **0,673** na seed 2. O Transformer acertou 100% nas três. Ou seja, nesse comprimento a RNN simples consegue resolver o problema, mas nem sempre o treino chega lá, enquanto o Transformer chegou todas as vezes.

Com 40 símbolos, a situação muda. O Transformer continua perfeito em todas as distâncias e nas três seeds, a LSTM cai um pouco para 0,975 e a RNN simples desaba para 0,348, com 0,337 e 0,338 nas outras duas seeds. Isso é praticamente o acaso, e está abaixo até da regra da maioria. A tabela por distância traz o detalhe mais interessante: a RNN simples não piora conforme o alvo se afasta do fim. Ela fica no acaso em **todas** as faixas, inclusive a de 0–9. Como o gap é 6, essa faixa corresponde a distâncias de 6 a 9, exatamente as que ela acertava com 99% nas sequências de 16 símbolos. Se o problema fosse esquecer o alvo ao longo do caminho, a acurácia cairia com a distância. Dividindo o teste da seed 0 ao meio pela distância (corte em 23 passos), a RNN fez 0,349 na metade mais perto do fim e 0,347 na mais longe: nenhuma diferença. O que se vê é um modelo que não aprendeu nada. O mais provável é que o treino com 40 passos não tenha convergido nessa configuração. A LSTM, cujos portões existem justamente para facilitar esse caminho do gradiente, também não mostra tendência com a distância.

![Acurácia por distância com sequências de 40 símbolos](figuras/acuracia_por_distancia_40.png)

*Com 40 símbolos, o Transformer fica em 1,0 em todas as distâncias e a LSTM logo abaixo. A RNN simples fica rente ao acaso do começo ao fim, sem cair com a distância: ela não aprendeu, em vez de esquecer.*

## Um Transformer resolve o abM melhor que uma RNN?

No meu experimento, a resposta depende do comprimento e de qual RNN entra na comparação. Com 16 símbolos, a vantagem do Transformer sobre a RNN simples é de estabilidade, não de capacidade: as duas chegam a 100%, mas a RNN ficou em 67,3% numa das três seeds, e o Transformer acertou tudo nas três. Com 40 símbolos, o Transformer é claramente melhor que a RNN simples: 100% nas três seeds, contra cerca de 34% nas três, que é o acaso. Essa diferença é grande demais para ser variação do conjunto de teste ou da semente, e se repete em todas as faixas de distância. Contra a LSTM, porém, a vantagem é de apenas 2,5 pontos percentuais, numa seed só.

Os números sustentam três afirmações com segurança. A primeira é que o Transformer resolveu o abM nas duas versões do problema e pelo mecanismo correto: o teste de troca mostra que a resposta depende da letra do alvo e não da vizinha, e uma cabeça da segunda camada concentra 92% da atenção no alvo. A segunda é que a codificação de posição é indispensável, porque sem ela o modelo não passa da regra da maioria. A terceira é que, nesta configuração, a RNN simples não conseguiu treinar com sequências de 40 símbolos em nenhuma das três seeds, enquanto o Transformer não teve dificuldade em nenhuma.

Os números não sustentam várias outras conclusões. Não dá para dizer que o Transformer é melhor que uma RNN em geral: contra a LSTM, a diferença de 2,5 pontos vem de uma única semente, uma única variante (gap 6, k 3) e hiperparâmetros fixos. A RNN simples mostrou que uma semente pode ir de 100% a 67%, então não sei quanto a LSTM varia. Três seeds também é pouco para estimar essa variação com precisão. Também não dá para afirmar que a RNN simples é incapaz de aprender com 40 símbolos. Os hiperparâmetros foram os mesmos para todos os modelos e não foram ajustados para ela; outra taxa de aprendizado, mais épocas ou um treino que começasse com sequências curtas poderiam mudar o resultado. Os dados também desmentem a explicação mais comum, de que a RNN falha por esquecer o alvo distante, já que ela falhou igualmente em todas as distâncias. A comparação também não é perfeitamente justa em tamanho (17,4 mil, 16,0 mil e 12,9 mil parâmetros), e não medi custo: a atenção cresce com o quadrado do comprimento, e a RNN cresce linearmente. Por fim, o Transformer tem uma limitação medida: com o M em posições que não viu no treino, ele cai para 40%. A RNN não passou por esse experimento, então não sei se ela generalizaria melhor nesse ponto.

## Conclusão

O Transformer pequeno, escrito do zero, resolve o abM de forma completa e interpretável: ele usa a atenção para buscar diretamente a letra que está 6 posições antes do M, e os mapas de atenção e o teste de troca mostram que é isso que decide a resposta. Essa capacidade de acesso direto é exatamente o que falta à RNN simples, e a diferença aparece quando as sequências ficam longas o bastante para o treino recorrente falhar. Ao mesmo tempo, a vantagem não é absoluta. Uma LSTM chega muito perto, e o próprio Transformer tropeça quando o M aparece em posições que ele nunca viu, porque depende da posição absoluta. A conclusão que meus números permitem é que o Transformer é mais estável e mais robusto que a RNN simples ao aumento do comprimento nesta tarefa: acertou tudo nas seis execuções, enquanto a RNN simples falhou numa de três com 16 símbolos e nas três com 40. Afirmar que ele é melhor que qualquer RNN exigiria mais seeds, inclusive para a LSTM, ajuste de hiperparâmetros para cada arquitetura e o teste de posições não vistas também nas redes recorrentes.
