# Controle de temperatura com PPO e PID em hardware real

[![testes](https://github.com/evandroflausinoo/controle-termico-ppo-pid/actions/workflows/testes.yml/badge.svg)](https://github.com/evandroflausinoo/controle-termico-ppo-pid/actions/workflows/testes.yml)

Coloquei um agente de aprendizado por reforço (PPO) e um PID para controlar a mesma bancada de termociclador PCR, com atraso e perda de pacotes emulados entre o controlador e o atuador. Quero saber quando o PPO compensa, e onde ele falha.

**Em resumo**

- O agente propõe a ação; um código determinístico e testado decide o que chega ao hardware.
- Concluí 125 ensaios físicos nos blocos 1 a 15, incluindo os que travaram. O bloco 16, com 52 ensaios, está em andamento.
- Investiguei uma falha que vi na bancada e a reproduzi em simulação. O agente retreinado concluiu as 80 plantas simuladas desse cenário e não travou a 55 °C em nenhuma; o estudo que testa isso na bancada começou em 26/12/2026.
- Qualquer pessoa refaz a comparação principal com um comando, sem hardware.

Projeto de iniciação tecnológica na Universidade Federal de Uberlândia (UFU), com apoio do CNPq (PIBITI), orientado pelo Prof. Rafael Pasquini. Os resultados são preliminares.

![Ilustração do protótipo](docs/figuras/prototipo.png)

## O problema

Um termociclador PCR aquece e resfria amostras em patamares exatos para copiar DNA. Se a temperatura passa do ponto ou demora a chegar, a reação perde qualidade.

Controlar isso à distância é mais difícil: o comando chega atrasado ou se perde, e o bloco continua esquentando por inércia. Aqui comparo duas formas de lidar com isso:

- **PID:** o controle clássico, com três ganhos ajustados. Corrige a partir do erro atual, do acumulado e da tendência.
- **PPO:** uma rede neural que aprende por tentativa e erro em simulação e depois comanda a bancada real.

## Como funciona

```
PPO ou PID -> camada de segurança -> rede emulada (atraso/perda) -> serial -> ESP32 -> Peltier
     ^                                                                                  |
     +------------------------------ temperatura (DS18B20) -----------------------------+
```

O PC decide a potência uma vez por segundo.

### Camada de segurança

Nenhum controlador fala direto com o hardware. Todo comando, do PPO ou do PID, passa por regras fixas:

1. valor inválido (`NaN`, infinito ou vazio) vira zero;
2. a potência fica entre -100 % (resfriar) e +100 % (aquecer);
3. a potência muda no máximo 25 pontos percentuais por passo de 1 s;
4. a 98 °C ou mais, o comando é ignorado e o sistema resfria.

Cada intervenção é gravada com o motivo. O ESP32 repete o corte térmico por conta própria e desliga a Peltier após 5 s sem comando. O corte de 98 °C está no código, mas nunca disparou na bancada: a maior temperatura registrada nos ensaios foi 95,5 °C.

### Ciclo de um ensaio

O ciclo leva um bloco de alumínio a 95, 55 e 72 °C e segura cada patamar por 30 s.

## O que quebrou e como investiguei

1. **Falha:** na rede mais severa (atraso de 2 a 7 s, 60 % de perda), o PPO original travou ou ficou muito lento em 4 de 12 ensaios de bancada. O PID completou os 12.
2. **Causa descartada:** recalculei as decisões gravadas a partir dos logs, e elas bateram com as executadas. Não era erro de implementação.
3. **Simulação:** recalibrei a planta com dados da bancada e criei um nível "pessimista", que reproduz o travamento.
4. **Mudança:** dei ao agente uma memória da fase atual (25 entradas em vez de 24) e o retreinei.
5. **Resultado em simulação**, em 80 plantas que não usei no treino nem na escolha do modelo:

| Controlador | Concluiu | Travou* | Mediana dos concluídos |
|---|---|---|---|
| PPO original | 68/80 | 27/80 | 1074 s |
| PPO com memória de fase | 80/80 | 0/80 | 982 s |
| PID | 80/80 | 0/80 | 1056 s |

\* Não concluiu, ou passou mais de 600 s no patamar de 55 °C. No PPO original, o programa imprime 26, que são os que passaram de 600 s. O 27º falhou de outro jeito: esgotou o tempo no patamar de 95 °C.

Esse é o nível "pessimista", em que a falha aparecia. Nos outros dois níveis de planta, o modelo novo também falhou: 4 de 80 e 13 de 80, contra 3 e 9 do original e 1 e 1 do PID.

A tabela só conta trava a 55 °C ou ciclo incompleto. O estudo de bancada em andamento é mais rígido: também conta mais de 600 s a 72 °C e mais de 1000 s a 95 °C. Com essa regra, as falhas do modelo novo nos três níveis passam de 0, 4 e 13 para 1, 6 e 15; as do original e as do PID não mudam. Fiz essa conta à parte: o programa ainda não imprime essa regra.

Na bancada, o modelo novo completou 2 testes funcionais. O estudo de 52 ensaios, com regra de decisão e previsões que registrei antes, está em andamento desde 26/12/2026. Este README não traz placar parcial; o resultado, com todas as falhas, entra aqui quando os 52 terminarem.

## Decisões de projeto

| Decisão | Motivo |
|---|---|
| Comparar com um PID bem ajustado | Sem uma referência forte, não dá para dizer se o PPO compensa |
| Treinar em simulação | Um ensaio de bancada leva cerca de 17 minutos; o treino usa centenas de milhares de passos |
| Emular a rede por software | Consigo repetir as mesmas condições de atraso e perda para cada controlador |
| Corte térmico no PC e no ESP32 | Se um lado falhar, o outro ainda desliga o aquecimento |
| Registrar previsões antes dos ensaios | Assim não mudo o critério depois de ver o resultado |
| Contar falhas como resultado | Descartar ensaios ruins esconderia o travamento |

## Rodar

```
pip install -r requirements.txt
python -m pytest tests -q
python scripts/simulacao/avaliar_controladores.py saida.json pessimista E 9100 80 ppo:original=modelos/ppo_original.zip ppo:memoria=modelos/ppo_memoria_de_fase.zip pid:PID=0.4,0.006,20
```

O último comando refaz a tabela acima, sem hardware, em menos de um minuto. A política PPO roda só com NumPy; PyTorch é necessário apenas para treinar (`requirements-treino.txt`).

## Por onde ler o código

| Arquivo | Conteúdo |
|---|---|
| `src/pcr_control/safety_shield.py` | limites, rampa e corte térmico a 98 °C, aplicados a qualquer controlador |
| `src/pcr_control/planta_bancada.py` | modelo térmico e rede emulada |
| `src/pcr_control/cenarios.py` | variação das plantas e das redes, no treino e no teste |
| `src/pcr_control/pid.py` | PID com anti-windup |
| `src/pcr_control/recompensa.py` | recompensa usada no treino do PPO |
| `scripts/treinar_ppo.py` | treino do PPO com Stable-Baselines3 |
| `firmware/` | ESP32: PWM, sensor e corte térmico independente do PC |

## Limites

- Tenho uma bancada, um sensor (mede o bloco, não a amostra) e rede emulada por software. O UDP existe no código, mas não testei na bancada.
- Só 1 dos 3 treinos com memória de fase passou no critério, e escolhi o modelo entre 15 candidatos.
- Simulação não prova desempenho na bancada. Não tenho evidência de que o PPO seja mais robusto que um PID bem ajustado.
- Os PPOs foram treinados só para os patamares de 95, 55 e 72 °C. Em simulações com outras temperaturas, falharam mais que o PID; não tenho evidência de que generalizem para outros ciclos.
- Os logs brutos não estão aqui: ainda vou definir a publicação dos dados com a universidade.

**Segurança:** o código aciona um elemento que passa de 90 °C. Não rode na bancada sem operador e sem proteção térmica independente.

## Uso de IA

Montei a bancada e fiz os ensaios físicos. No código, nos testes e na análise, usei o assistente Claude.

## Licença

MIT (ver `LICENSE`).
