# Ponderada: um Transformer para o abM

**Nome:** Marcela Costa
**Matrícula:** A2025.1A.0149

## Como rodar os testes

```sh
python -m pip install -r requirements.txt
python -m pytest testes -q
```

Os 20 testes passam. Para reproduzir os experimentos, basta rodar `ponderada.ipynb` do início ao fim (*Run All*). O notebook grava `resultados.json`, de onde saem todos os números deste documento. Neste computador a execução levou 4,2 minutos em CPU, com Python 3.12.3 e torch 2.15.0.

## Estrutura do repositório

| Arquivo | Conteúdo |
|---|---|
| `modelo.py` | codificação de posição senoidal, atenção com várias cabeças e bloco do encoder com pré-normalização, escritos do zero (sem `nn.MultiheadAttention`, `nn.TransformerEncoder` nem `scaled_dot_product_attention`) |
| `analise.py` | regra da maioria e teste de troca |
| `abm.py` | dados, variante, RNN de comparação e treino (veio pronto, sem alteração) |
| `ponderada.ipynb` | notebook executado, com as saídas |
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

Um mapa de atenção mostra para onde o modelo olha, mas não prova que aquilo decide a resposta. Essa é a função do teste de troca. Ao trocar só a letra do alvo, a resposta do modelo passou a ser a nova letra em **100%** dos casos. Ao trocar só a letra vizinha do alvo, a resposta **nunca** mudou. Ou seja, o modelo depende da letra certa e ignora a letra ao lado. Esse é o resultado que um modelo que realmente implementa a regra do abM deveria dar.

![Teste de troca: modelo completo contra modelo sem posição](figuras/teste_de_troca.png)

*Com posição, a resposta acompanha a letra do alvo em todos os casos e ignora a vizinha. Sem posição, as duas trocas mexem na resposta de forma parcial, porque o modelo só reage à contagem de letras.*

### Sem posição, o Transformer vira a regra da maioria

| Escala da codificação de posição | 0,0 | 0,1 | 0,3 | 1,0 | 3,0 |
|---|---|---|---|---|---|
| Acurácia | 0,451 | 0,467 | 1,000 | 1,000 | 1,000 |

Sem codificação de posição, a atenção vê um conjunto de letras, não uma sequência: embaralhar a entrada não muda nada. Nesse caso, a melhor estratégia possível é apostar na letra mais frequente, porque o alvo é uma das letras contadas. O modelo sem posição chegou a 0,451, praticamente igual à regra da maioria (0,452), e concordou com ela em 91% das respostas. O teste de troca confirma: sem posição, trocar o alvo só "funciona" em 46% dos casos, e trocar o vizinho muda a resposta em 25%. O modelo reage a qualquer letra que mude a contagem, não ao alvo.

A tabela de escalas mostra que o sinal de posição precisa de uma intensidade mínima. Com escala 0,1, a posição fica pequena demais perto do embedding das letras, e o modelo quase não sai da regra da maioria. A partir de 0,3, ele resolve o problema completamente, e aumentar até 3,0 não atrapalha.

![Acurácia do Transformer pela escala da codificação de posição](figuras/escala_posicao.png)

*As escalas 0 e 0,1 ficam coladas na regra da maioria; a partir de 0,3 o modelo acerta tudo.*

### O Transformer não generaliza para posições que não viu

Quando o treino só tem o M antes da posição 11, o modelo acerta 100% das sequências de teste com o M nessas mesmas posições, mas só **0,404** quando o M aparece entre as posições 11 e 15. Isso fica perto do acaso e abaixo da própria regra da maioria. Com a codificação de posição absoluta, o modelo não aprendeu a regra relativa "olhe 6 posições antes do M". Ele aprendeu algo ligado às posições específicas que viu. É a principal fraqueza que medi no Transformer, e ela vem da forma como a posição entra no modelo, não da atenção em si.

## Transformer contra RNN

Os três modelos foram treinados com os mesmos dados, as mesmas 30 épocas, a mesma taxa de aprendizado e número parecido de parâmetros. A RNN simples e a LSTM são as da aula de RNN: leem a sequência inteira e respondem no último passo.

| Modelo | Parâmetros | 16 símbolos | 40 símbolos |
|---|---|---|---|
| Transformer | 17.379 | 1,000 | **1,000** |
| LSTM | 16.019 | 1,000 | 0,975 |
| RNN simples | 12.899 | 0,994 | **0,348** |
| Regra da maioria | — | 0,452 | 0,417 |

| Distância do alvo ao fim (40 símbolos) | 0–9 | 10–19 | 20–29 | 30+ |
|---|---|---|---|---|
| Transformer | 1,000 | 1,000 | 1,000 | 1,000 |
| LSTM | 0,983 | 0,960 | 0,979 | 0,982 |
| RNN simples | 0,328 | 0,366 | 0,341 | 0,347 |

Com 16 símbolos, os três modelos resolvem o problema. A RNN simples errou 12 de 2.000 sequências, e nenhuma faixa de distância ficou abaixo de 99%. Nesse comprimento não há diferença que valha a pena interpretar.

Com 40 símbolos, a situação muda. O Transformer continua perfeito em todas as distâncias, a LSTM cai um pouco para 0,975 e a RNN simples desaba para 0,348. Isso é praticamente o acaso, e está abaixo até da regra da maioria. A tabela por distância traz o detalhe mais interessante: a RNN simples não piora conforme o alvo se afasta do fim. Ela fica no acaso em **todas** as faixas, inclusive a de 0–9. Como o gap é 6, essa faixa corresponde a distâncias de 6 a 9, exatamente as que ela acertava com 99% nas sequências de 16 símbolos. Se o problema fosse esquecer o alvo ao longo do caminho, a acurácia cairia com a distância. O que se vê é um modelo que não aprendeu nada. O mais provável é que o treino com 40 passos não tenha convergido nessa configuração. A LSTM, cujos portões existem justamente para facilitar esse caminho do gradiente, também não mostra tendência com a distância.

![Acurácia por distância com sequências de 40 símbolos](figuras/acuracia_por_distancia_40.png)

*Com 40 símbolos, o Transformer fica em 1,0 em todas as distâncias e a LSTM logo abaixo. A RNN simples fica rente ao acaso do começo ao fim, sem cair com a distância: ela não aprendeu, em vez de esquecer.*

## Um Transformer resolve o abM melhor que uma RNN?

No meu experimento, a resposta depende do comprimento e de qual RNN entra na comparação. Com 16 símbolos, os números não mostram nenhuma vantagem: Transformer, LSTM e RNN simples ficaram todos entre 99,4% e 100%. Com 40 símbolos, o Transformer é claramente melhor que a RNN simples (100% contra 34,8%). Essa diferença é grande demais para ser variação do conjunto de teste e se repete em todas as faixas de distância. Contra a LSTM, porém, a vantagem é de apenas 2,5 pontos percentuais.

Os números sustentam três afirmações com segurança. A primeira é que o Transformer resolveu o abM nas duas versões do problema e pelo mecanismo correto: o teste de troca mostra que a resposta depende da letra do alvo e não da vizinha, e uma cabeça da segunda camada concentra 92% da atenção no alvo. A segunda é que a codificação de posição é indispensável, porque sem ela o modelo não passa da regra da maioria. A terceira é que, nesta configuração, a RNN simples não consegue treinar com sequências de 40 símbolos, enquanto o Transformer não tem dificuldade nenhuma.

Os números não sustentam várias outras conclusões. Não dá para dizer que o Transformer é melhor que uma RNN em geral: contra a LSTM, a diferença de 2,5 pontos vem de uma única semente, uma única variante (gap 6, k 3) e hiperparâmetros fixos, e eu não sei quanto a LSTM varia de uma semente para outra. Também não dá para afirmar que a RNN simples é incapaz de aprender com 40 símbolos. Os hiperparâmetros foram os mesmos para todos os modelos e não foram ajustados para ela; outra taxa de aprendizado, mais épocas ou um treino que começasse com sequências curtas poderiam mudar o resultado. Os dados também desmentem a explicação mais comum, de que a RNN falha por esquecer o alvo distante, já que ela falhou igualmente em todas as distâncias. A comparação também não é perfeitamente justa em tamanho (17,4 mil, 16,0 mil e 12,9 mil parâmetros), e não medi custo: a atenção cresce com o quadrado do comprimento, e a RNN cresce linearmente. Por fim, o Transformer tem uma limitação medida: com o M em posições que não viu no treino, ele cai para 40%. A RNN não passou por esse experimento, então não sei se ela generalizaria melhor nesse ponto.

## Conclusão

O Transformer pequeno, escrito do zero, resolve o abM de forma completa e interpretável: ele usa a atenção para buscar diretamente a letra que está 6 posições antes do M, e os mapas de atenção e o teste de troca mostram que é isso que decide a resposta. Essa capacidade de acesso direto é exatamente o que falta à RNN simples, e a diferença aparece quando as sequências ficam longas o bastante para o treino recorrente falhar. Ao mesmo tempo, a vantagem não é absoluta. Uma LSTM chega muito perto, e o próprio Transformer tropeça quando o M aparece em posições que ele nunca viu, porque depende da posição absoluta. A conclusão que meus números permitem é que o Transformer é mais robusto que a RNN simples ao aumento do comprimento nesta tarefa. Afirmar que ele é melhor que qualquer RNN exigiria mais sementes, ajuste de hiperparâmetros para cada arquitetura e o teste de posições não vistas também nas redes recorrentes.
