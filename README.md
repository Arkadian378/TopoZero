# TopoZero: prototipo passi 1, 2, 3 e 3b

Questo è il prototipo dei primi tre passi del piano: la baseline Gumbel MuZero su LightZero, lo slow loop topologico offline sul grafo di reachability (con il confronto fra gate trovati e porte vere) e la loss contrastiva di reachability sul world model. Riferimento: `Topological_MuZero_compilato.pdf`, cap. 6.1, 7, 8.2, 8.3 e 11.

## Nota importante sull'esplorazione (patch LightZero)

Nella Gumbel MuZero di LightZero (commit 003772d) l'azione di collect e' `argmax(improved_policy)`: e' deterministica, e l'epsilon del collector viene ignorato. Su four-rooms con reward sparso l'agente collassa contro i muri. Un run da 100k step ha dato 0-12,5% di successo, contro il 19,4% di una policy casuale. `patches/patch_lightzero.py` campiona l'azione dalla improved policy e aggiunge eps-greedy (eps da 1.0 a 0.05 in 50k step). Il config la attiva di default (`--explore 1`) e `--explore 0` riproduce l'originale. Nei primi 2400 passi le transizioni contro i muri scendono dal 64% al 19% e le celle visitate salgono da 55 a 95 su 104.

## Struttura

```
topozero/
  envs/gridworld.py            four_rooms (b0=1,b1=1, 4 porte) · two_rooms (b1=0, 1 porta) · ring (b1=1, 0 porte)
  topology/replay_graph.py     grafo tabulare (oracolo) e grafo a landmark FPS nel latente + archi di transizione
  topology/persistence.py      F1: edge filtration per diffusion distance -> H0 -> regioni/gate
                               F2: Rips sulla metrica geodetica (hop) -> H1 -> classi di percorso
                               controllo: Rips sul latente euclideo grezzo
  topology/metrics.py          gate precision/recall/F1 (tolleranza 1 cella), purezza delle regioni
  agent/                       Gumbel MuZero minimale in PyTorch (search leggibile, hook root_logit_bias per il passo 4)
lightzero/
  gridworld_lightzero_env.py   env DI-engine; gli env di collect salvano ogni transizione (= replay buffer)
  gridworld_gumbel_muzero_config.py   Gumbel MuZero + SSL consistency (nucleo di EZ-V2), checkpoint ogni 1000 iter
scripts/
  sanity_random_walk.py        slow loop su replay casuale, tutti i layout, 5 seed
  analyze_lightzero.py         slow loop su ogni checkpoint di un run LightZero (target encoder)
  compare_runs.py              confronto fra condizioni (passo 3): tabella media ± std sui seed + 4 curve
  eval_final.py                valutazione accurata del checkpoint finale: un episodio da ogni cella, budget B a scelta
  diagnose_search.py           perche' piu' search fa peggio: modello a k passi, decisione alla radice, tipi di fallimento
  summarize.py, train_minimal.py
results/                       json + figure (gates_final.png) dei run sotto
```

## Scelte di metodo (dal report)

- **Topologia sul grafo di reachability e non sul vettore latente.** Il latente serve solo a decidere quali stati coincidono (landmark). La metrica viene dagli archi di transizione.
- **Niente PH sull'albero MCTS**, perché un albero ha H1 = 0.
- **Gate da H0 con diffusion distance.** Dentro una stanza celle vicine hanno profili di diffusione quasi uguali, mentre attraverso una porta cambiano di colpo. La scala τ\* è il gap relativo più largo fra le death H0, che deve superare 2× l'arco mediano: senza gap c'è una sola regione, come nel ring. Le regioni piccole (meno del 5% dei nodi) sono le celle-porta. Il quarto gate del four-rooms non uccide una barra H0, perché chiude il ciclo. Per questo i gate si leggono dal taglio fra regioni e non solo dalle death edge.
- **H1 dal Rips geodetico** con persistenza > 2.5 hop. I quadrati della griglia hanno persistenza 1 e un arco mancante ne dà 2, mentre un anello vero ne ha 6–9.
- **H0 essenziale.** Le componenti mai collegate nel replay vengono trattate come lacune di copertura e non come stanze: l'analisi gira sulla componente connessa più grande (LCC).
- **Grafo "replay + rollout immaginati".** Per ogni stato visitato e ogni azione si calcola s' = g(h(o), a). Lo stato successivo è il visitato con proiezione SSL più vicina, nello stesso spazio della consistency loss di EfficientZero. Da qui viene anche una misura diretta di fedeltà del world model: l'accuratezza del next-state.
- **Target encoder** (`target_model` del checkpoint) per i landmark, come nel cap. 6.1.

## Risultati

### 1. Sanity check: replay da random walk, 5 seed (`python scripts/sanity_random_walk.py`)

| layout     | episodi       | copertura | b0 (stanze)                      | b1       | gate F1 | purezza |
| ---------- | ------------- | --------- | -------------------------------- | -------- | ------- | ------- |
| four_rooms | 50 / 200      | 1.00      | 4 in 5/5                         | 1 in 5/5 | 1.00    | 1.00    |
| two_rooms  | 10 / 50 / 200 | 1.00      | 2 in 5/5                         | 0 in 5/5 | 1.00    | 1.00    |
| ring       | 50 / 200      | 1.00      | 1 in 5/5 (nessun gate, corretto) | 1 in 5/5 | 1.00    | 1.00    |
| four_rooms | 10            | 0.90      | 4,4,1,4,1                        | 0        | 0.51    | 0.75    |

Con copertura completa la pipeline ritrova esattamente porte, numero di stanze e anello in tutti i layout, ring compreso come controllo negativo (nessun falso gate). Con copertura parziale l'anello non è ancora chiuso nei dati e infatti H1 = 0. È il problema "buco ambientale contro buco di campionamento" del cap. 6.1. Il tempo della PH è fra 2 e 10 ms per grafo, fino a circa 0.3 s con 104 nodi e t = 52 a CPU condivisa.

### 2. Baseline LightZero Gumbel MuZero + SSL, 8 simulazioni, seed 0

I run si sono fermati a circa 11k step su 30k pianificati, perché il learner di LightZero su CPU a 1 thread scende a circa 3 s/iter quando il buffer cresce.

- **two_rooms:** successo in eval 0 → 0.25 → 0.62 (8 episodi).
- **four_rooms** (anche con 4 simulazioni): successo 0 fino a 11k step. Il 57% delle transizioni sono urti contro i muri.

### 3. Slow loop sui checkpoint (iter 2000, circa 8k transizioni)

|                                                            | two_rooms (agente al 62%)                                                     | four_rooms (agente allo 0%)                    |
| ---------------------------------------------------------- | ----------------------------------------------------------------------------- | ---------------------------------------------- |
| tabular (oracolo)                                          | b0=2, b1=0, **gate F1 1.00**                                                  | LCC = 40% dei nodi (7 componenti), nessun gate |
| landmark (latente target + replay, **senza ground truth**) | b0=2, b1=0, **gate F1 1.00**                                                  | nessun gate, purezza 0.30                      |
| replay + imagined                                          | b0=2, b1=0, F1 1.00, ma gate localizzati male (transizioni immaginate spurie) | nessun gate                                    |
| imagined (solo world model)                                | sovrasegmentato, b0=4, F1 0.67; accuratezza next-state **0.31**               | accuratezza next-state 0.17                    |
| latent (Rips euclideo, controllo)                          | **non trova la porta**, F1 0                                                  | b1 = 3 spurio                                  |
| Spearman (dist. latente, dist. geodetica)                  | 0.52                                                                          | 0.04                                           |

Figure: `results/lz_*/gates_final.png`. JSON completi: `results/lz_*/topology_over_training.json`.

## Cosa dicono i risultati

1. Quando l'agente impara e il replay copre l'ambiente, la costruzione senza ground truth (landmark nel latente target + archi di replay) trova la porta vera. La PH sul latente grezzo invece non ci riesce. Questo conferma, su un caso piccolo, la scelta centrale del report.
2. Il world model a 1 passo è ancora poco fedele (31% di accuratezza nel next-state). È proprio quello che dovrebbe migliorare la loss di consistenza topologica del passo 3 (RQ1), e ora c'è una metrica pronta per misurarlo.
3. Il collo di bottiglia attuale non è la PH, che costa millisecondi, ma la copertura del replay on-policy. Senza esplorazione il grafo resta frammentato e i buchi di campionamento si confondono con quelli veri.
4. Four-rooms non è ancora una baseline valida, perché la baseline non risolve il task. Prima di misurare R(B) nel passo 4 bisogna arrivarci.

### 4. Run locale (GPU, WSL) con esplorazione: four_rooms, 8 simulazioni, seed 0, 100k step

- **Successo in valutazione** (ultime 5 valutazioni, 8 episodi ciascuna): 0.75, 0.75, 1.00, 0.75, 1.00. Senza la patch di esplorazione era fra 0 e 0.125, sotto la policy casuale (0.194).
- **landmark** (latente target + replay, senza ground truth): b0=4, b1=1, gate F1 1.00, purezza 1.00 in 25 checkpoint su 25, dall'iterazione 1000 in poi. PH circa 2 ms.
- **latent** (Rips euclideo, controllo): gate F1 0 in tutti i checkpoint, b1 spurio fra 0 e 8. Spearman fra latente e distanza geodetica fra 0.24 e 0.51.
- **imagined** (world model a 1 passo): accuratezza next-state fino a 0.93 fra le iterazioni 8k e 10k, poi scende a 0.67-0.72. Gate F1 1.00 al picco, poi quasi sempre 0. Il calo inizia intorno a 50k step, quando eps raggiunge il minimo: l'ipotesi, ancora da verificare, è che sia dovuto a meno esplorazione. Motiva il passo 3.

### 5. Baseline con esplorazione su 3 seed (four_rooms, 8 sim, 100k step, media ± std, seconda metà del training)

| successo    | acc. next-state | acc. next-state max | gate F1 immaginato | gate F1 landmark |
| ----------- | --------------- | ------------------- | ------------------ | ---------------- |
| 0.79 ± 0.03 | 0.79 ± 0.09     | 0.94 ± 0.02         | 0.42 ± 0.28        | 0.97 ± 0.04      |

Il gate detection dal grafo landmark è robusto sui seed. Il world model invece perde in media 0.15 di accuratezza rispetto al picco, e il grafo immaginato ritrova le porte in modo instabile (F1 0.42 ± 0.28). Il degrado è sistematico e non dipende dal seed 0.

## Passo 3 (RQ1): loss contrastiva di reachability

**Problema.** Nel run del punto 4 l'accuratezza next-state del world model sale a 0.93 e poi scende a circa 0.7. La SSL di EfficientZero allinea solo le coppie positive (g(h(o),a) con h(o')) e non chiede che stati diversi restino distinguibili.

**Loss** (`patches/patch_lightzero.py`, parte 3; flag `--reach <peso>`). Per ogni passo di unroll k si calcola un InfoNCE fra q = project(g^k(h(o*t), a), grad) e tutte le chiavi k_j = project(h(o*{t+k}), no-grad) del batch, con temperatura `--reach_tau` (default 0.1). Le osservazioni identiche contano come positivi multipli, per evitare falsi negativi. Il training logga `reach_loss` e `reach_acc` (top-1 nel batch). È lo stesso criterio di `next_state_acc` di `analyze_lightzero.py`, cioè la loss ottimizza direttamente la fedeltà del grafo immaginato.

**Esperimento** (`run_step3.sh`): four_rooms, 8 simulazioni, 3 condizioni × 3 seed.

| condizione | flag                        | ruolo                                     |
| ---------- | --------------------------- | ----------------------------------------- |
| base       | `--explore 1`               | baseline del punto 4                      |
| eps0.2     | `--explore 1 --eps_end 0.2` | controllo: più esplorazione, nessuna loss |
| reach      | `--explore 1 --reach 1.0`   | la loss del passo 3                       |

```bash
CUDA=1 SEEDS="0 1 2" bash run_step3.sh      # salta i run già completi (es. base seed 0)
```

Produce `results/step3/step3_summary.md` e `results/step3/step3_curves.png`. Le curve sono 4: successo, accuratezza next-state, gate F1 immaginato e gate F1 landmark.

**Ipotesi H1 (preregistrata).** Con `reach` l'accuratezza next-state e il gate F1 immaginato nella seconda metà del training sono più alti che con `base`, senza perdita di successo. Se anche `eps0.2` recupera, il degrado dipendeva dai dati e non dalla loss. In quel caso il contributo di `reach` va misurato rispetto a `eps0.2`.

**Smoke test** (CPU, 2k step, 1 seed, non è un risultato): next_state_acc 0.80 con `reach` contro 0.26 senza.

**Risultato** (four_rooms, 8 sim, 100k step, 3 seed, media ± std sulla seconda metà del training):

| condizione | successo    | acc. next-state | acc. next-state max | gate F1 immaginato | gate F1 landmark |
| ---------- | ----------- | --------------- | ------------------- | ------------------ | ---------------- |
| base       | 0.79 ± 0.03 | 0.79 ± 0.09     | 0.94 ± 0.02         | 0.42 ± 0.28        | 0.97 ± 0.04      |
| eps0.2     | 0.73 ± 0.06 | 0.90 ± 0.03     | 0.97 ± 0.02         | 0.67 ± 0.13        | 0.93 ± 0.04      |
| reach      | 0.70 ± 0.12 | **0.97 ± 0.02** | 0.99 ± 0.00         | **0.80 ± 0.09**    | 0.99 ± 0.01      |

**Lettura.**

- H1 è supportata nella direzione prevista: con `reach` il world model non degrada (0.97 contro 0.79) e il grafo immaginato ritrova le porte più spesso (0.80 contro 0.42).
- Più esplorazione recupera una parte del degrado (0.90). Il degrado quindi dipende in parte dai dati, ma la loss va oltre.
- Con 3 seed le differenze sono indicative, non significative (Welch t ≈ 3.4 sull'accuratezza, df ≈ 2).
- Possibile costo sul successo (0.70 ± 0.12 contro 0.79 ± 0.03), da verificare con più episodi di eval e uno sweep del peso (`--reach 0.25 / 0.5`).
- Il gate F1 immaginato salta fra checkpoint vicini (la scelta di scala è a soglia: una porta in più o in meno cambia molto l'F1). `compare_runs.py` riporta anche la **frazione di checkpoint con F1 immaginato ≥ 0.8**, che è più stabile della media.

### Valutazione accurata dei checkpoint finali (`scripts/eval_final.py`)

Il successo sopra viene dall'evaluator di LightZero: 8 episodi da partenze casuali ogni 500 iterazioni. Ogni punto ha quindi un errore standard di circa 0.15, e le curve oscillano fra 0 e 1. Non basta per dire se `reach` costa successo. `eval_final.py` prende l'ultimo checkpoint di ogni run e gioca **un episodio da ogni cella libera** (103 partenze su four_rooms, policy deterministica come nell'evaluator), anche a più budget di simulazioni.

```bash
python -W ignore scripts/eval_final.py --runs lightzero/data_lz/four_rooms_gmz_ns8_ssl2.0_explore*_seed? \
    --sims 2 4 8 16 --out results/final_eval --cuda
```

Produce `results/final_eval/final_eval.md` e `final_eval.json`. Per ogni condizione e budget B riporta il successo (media ± std sui seed), l'IC 95% di Wilson sugli episodi aggregati e il path ratio (passi / cammino minimo, solo episodi riusciti). Con `--sims 2 4 8 16` è già la curva R(B) che servirà come baseline al passo 4.

**Risultato** (ultimo checkpoint, 103 partenze × 3 seed, policy addestrata con B = 8):

| condizione | B=2         | B=4         | B=8         | B=16        | IC95 B=16    | path ratio B=16 |
| ---------- | ----------- | ----------- | ----------- | ----------- | ------------ | --------------- |
| base       | 0.11 ± 0.09 | 0.97 ± 0.02 | 0.91 ± 0.13 | 0.50 ± 0.31 | [0.44, 0.55] | 1.00            |
| eps0.2     | 0.06 ± 0.02 | 0.96 ± 0.01 | 0.80 ± 0.15 | 0.35 ± 0.07 | [0.30, 0.40] | 1.00            |
| reach      | 0.04 ± 0.02 | 0.96 ± 0.05 | 0.82 ± 0.13 | 0.46 ± 0.31 | [0.40, 0.52] | 1.03            |

**Lettura.**

- `reach` non costa successo in modo misurabile: a B = 4 è uguale a `base` (0.96 contro 0.97), e a B = 8 la differenza (0.82 contro 0.91) sta dentro la varianza fra seed (Welch t ≈ 0.85). Il 0.70 contro 0.79 di prima era rumore dell'eval a 8 episodi. Quindi H1 è supportata per intero, e lo sweep del peso non serve più per il successo.
- La curva R(B) non è monotona: picco a B = 4, calo a B = 8 e crollo a B = 16, per tutte e tre le condizioni. Con 4 azioni e B = 4, ogni azione riceve una visita, e la search è un lookahead a un passo (reward + valore dopo un passo di modello). Con B = 16 la search usa unroll più profondi. Ipotesi da verificare: l'errore del modello si accumula oltre l'orizzonte di training (unroll 5), e `next_state_acc` misura solo il passo 1, perciò `reach` non lo copre.
- B = 2 è basso per costruzione: la Gumbel considera solo 2 azioni su 4.
- Per il passo 4 questo conta. Su four_rooms 13×13 a B = 4 non c'è margine (0.97), e il margine c'è solo dove la search si rompe. Per misurare un prior topologico serve una mappa più grande o un orizzonte più lungo.

Per i run futuri il config ha `--n_eval` (default 8) per alzare gli episodi della valutazione periodica, per esempio `--n_eval 32`. Costa tempo di eval, non di training.

### Diagnosi del calo con più simulazioni (`scripts/diagnose_search.py`)

```bash
python -W ignore scripts/diagnose_search.py --runs lightzero/data_lz/four_rooms_gmz_ns8_ssl2.0_explore*_seed? \
    --sims 4 8 16 32 --out results/diagnose --cuda
```

Produce `results/diagnose/diagnose.md`, `diagnose.json` e `diagnose.png`, in tre parti:

- **A. World model a k passi (k = 1..10; il training usa unroll 5).** Da ogni cella, 16 sequenze di azioni casuali. Per ogni k misura l'accuratezza dello stato immaginato, la deriva del valore |v(g^k) − v(h(o vero))|, l'errore rispetto al valore ottimo V* = γ^(d−1), la correlazione di Spearman fra v e V*, e il reward predetto entrando e non entrando nel goal.
- **B. Decisione alla radice, da ogni cella.** Frazione di azioni ottime (che accorciano il cammino minimo) per il prior (argmax della policy), per la Q a un passo del modello e per la search a ogni B. Misura anche quanto spesso la search a B alto cambia l'azione del prior, e quanto spesso rompe un prior che era ottimo.
- **C. Episodi da ogni cella.** Successo e tipo di fallimento negli ultimi 20 passi: muro (1 cella), oscillazione (2 celle), ciclo (3 o più celle).

**Come leggerla.**

- Se in A l'accuratezza o la deriva del valore peggiorano molto dopo k = 5, il calo viene dall'errore composto del modello. Le correzioni sono un unroll più lungo in training, oppure la loss di reachability anche oltre k = 5.
- Se in B la search a B = 16 sta sotto il prior e rompe spesso prior ottimi, la search si fida di Q profonde sbagliate.
- Se in C dominano le oscillazioni, il problema è il loop deterministico dell'argmax in eval più che il modello.

**Risultato** (9 run del passo 3, ultimo checkpoint, media ± std su 3 seed; tabelle complete in `results/diagnose/diagnose.md`):

|                                                   | base                      | eps0.2                    | reach                     |
| ------------------------------------------------- | ------------------------- | ------------------------- | ------------------------- |
| A. acc. stato k=1 / 5 / 10                        | 0.76 / 0.64 / 0.39        | 0.88 / 0.79 / 0.58        | **1.00 / 0.96 / 0.64**    |
| A. deriva valore k=1 / 5 / 10                     | 0.04 / 0.10 / 0.15        | 0.03 / 0.09 / 0.17        | 0.04 / 0.08 / 0.12        |
| B. azioni ottime: prior / Q 1 passo               | 0.83 / 0.96               | 0.91 / 0.97               | 0.86 / 0.97               |
| B. azioni ottime: search B=4 / 8 / 16 / 32        | 0.96 / 0.97 / 0.93 / 0.89 | 0.96 / 0.97 / 0.89 / 0.83 | 0.97 / 0.94 / 0.94 / 0.90 |
| C. successo B=4 / 8 / 16 / 32                     | 0.97 / 0.91 / 0.50 / 0.29 | 0.96 / 0.80 / 0.35 / 0.23 | 0.96 / 0.82 / 0.46 / 0.10 |
| C. fallimenti a B=32: muro / oscillazione / ciclo | 0.40 / 0.60 / 0           | 0.31 / 0.69 / 0           | 0.32 / 0.68 / 0           |

**Lettura.**

1. **Non è la fedeltà degli stati.** Con `reach` lo stato immaginato è giusto al 96% anche a k = 5, eppure il calo con B è uguale alle altre condizioni.
2. **È la precisione del valore rispetto al gap fra azioni.** Con γ = 0.97, il valore ottimo di un'azione buona supera quello di una cattiva di circa (1 − γ)·V* ≈ 0.02 (sbattere contro il muro) o 2(1 − γ)·V* ≈ 0.045 (allontanarsi), con V\* ≈ 0.75 in media. La deriva del valore dovuta al modello è già 0.04 a k = 1 e 0.07–0.10 a k = 3–5, cioè grande quanto il gap o più. A B = 4 la search è un lookahead a un passo, e il ranking regge (0.96–0.97 di azioni ottime). Con B più alto entrano valori più profondi e più rumorosi, e la Gumbel amplifica le differenze di Q in proporzione alle visite: le azioni ottime scendono a 0.83–0.90. La loss di `reach` allinea la proiezione SSL, non le feature che servono al valore, e infatti la deriva del valore resta.
3. **La valutazione deterministica moltiplica l'errore.** Un'azione sbagliata in uno stato sul cammino è una trappola permanente: contro un muro lo stato non cambia e l'azione si ripete, fra due celle si oscilla. Infatti i fallimenti sono solo muro e oscillazione, mai cicli lunghi, e un 3–10% di decisioni sbagliate diventa il 50–90% di episodi falliti.

**Correzioni possibili.** Una loss di consistenza del valore lungo l'unroll, v(g^k(h(o*t), a)) → v_target(h(o*{t+k})), estende il passo 3 dagli stati al valore. Un unroll di training più lungo (oggi 5). Un γ più basso, che allarga il gap ma cambia il problema.

Controllo di coerenza: a B = 4, con 4 azioni, ogni azione riceve una visita, e la search deve coincidere con la "Q a un passo" (nel test sui run brevi coincide).

## Passo 3b: consistenza del valore lungo l'unroll

**Perché.** La diagnosi sopra dice che la search a B alto sbaglia perché il valore nel latente immaginato deriva (0.04–0.10) quanto il gap fra azioni. Non sbaglia perché lo stato è sbagliato. `reach` corregge gli stati, non il valore.

**Loss** (`patches/patch_lightzero.py`, parte 4; flag `--vcons <peso>`). Per ogni passo di unroll k, la distribuzione categorica del valore sul latente immaginato g^k(h(o*t), a) viene distillata verso quella del valore sul latente vero h(o*{t+k}) (target senza gradiente): CE(softmax(v_h).detach(), v_g). Il training logga `vcons_loss` e `vcons_mae` = |v(g^k) − v(h(o))| in scala reale, la stessa quantità della colonna A della diagnosi. Il flag `--unroll` (default 5) permette di allungare l'unroll di training.

**Esperimento** (`run_step3b.sh`): four_rooms, 8 sim, 100k step, 3 seed, in aggiunta ai 9 run del passo 3.

| condizione          | flag                                  | ruolo                                 |
| ------------------- | ------------------------------------- | ------------------------------------- |
| vcons               | `--vcons 1.0`                         | solo consistenza del valore           |
| reachv              | `--reach 1.0 --vcons 1.0`             | stati + valore                        |
| reachvu (opzionale) | `--reach 1.0 --vcons 1.0 --unroll 10` | in più, unroll lungo (circa 2× tempo) |

```bash
python patches/patch_lightzero.py ~/LightZero     # aggiunge la parte 4; le parti 1-3 restano
CUDA=1 bash run_step3b.sh                          # vcons e reachv, seed 0 1 2 (6 run, ~7-8 ore su GPU)
```

Alla fine lo script lancia `compare_runs.py`, `eval_final.py` (B = 2..32) e `diagnose_search.py` su tutti i run, vecchi e nuovi, in `results/step3b/`.

**Ipotesi H2 (preregistrata).** Con `vcons` (o `reachv`), rispetto a `reach`:

- (a) la deriva del valore a k = 3–5 (diagnosi A) scende almeno della metà;
- (b) le azioni ottime alla radice a B = 16/32 (diagnosi B) restano al livello di B = 4 (≥ 0.95);
- (c) il successo a B = 16 (eval_final) sale da circa 0.5 a ≥ 0.9, e la curva R(B) smette di scendere.

Se vale (a) ma non (b) e (c), la deriva non era la causa principale. Il sospettato successivo è l'amplificazione delle Q nella Gumbel: σ(q) = (c_visit + max N)·c_scale·q cresce con le visite.

**Smoke test** (CPU, 1200 step, non è un risultato): il training gira e logga `vcons_loss` e `vcons_mae`; funzionano anche `--unroll 10` e la diagnosi sui checkpoint nuovi.

## Prossimi passi concreti

1. **Fatto:** `eval_final.py` e `diagnose_search.py` sui 9 run del passo 3. `reach` non costa successo, ma tutte le condizioni crollano con B alto.
2. **Ora:** passo 3b (`run_step3b.sh`), consistenza del valore. Se H2 regge, la curva R(B) diventa monotona e il passo 4 si misura su una baseline sana.
3. **Passo 4 (RQ2):** prior topologico alla radice della search Gumbel (bonus sui logit delle azioni che vanno verso un gate utile), con curve R(B) a B = 2/4/8/16 contro la baseline di `eval_final.py`.
4. RQ5: sweep su `t_diff`, numero di landmark e periodo di update dello slow loop.

## Uso in locale (rapido)

```bash
unzip topozero.zip && cd topozero
bash setup_lightzero.sh ~/LightZero      # dipendenze + LightZero + patch
bash run_all.sh                           # tutto su CPU
CUDA=1 STEPS=100000 SEEDS="0 1 2" SIMS="2 4 8 16" LAYOUTS="four_rooms" bash run_all.sh   # GPU
```

Lo script senza LightZero (`scripts/sanity_random_walk.py`, `scripts/train_minimal.py`) richiede solo `requirements.txt`.
Testato con Python 3.13, torch 2.15, numpy 2.5, LightZero @003772d. Con Python 3.10/3.11 la patch yapf non serve ma e' innocua.

## Windows

**Consigliato: WSL2 con Ubuntu.** LightZero e DI-engine sono sviluppati e testati su Linux, e WSL supporta anche le GPU NVIDIA.

```powershell
wsl --install -d Ubuntu        # da PowerShell come amministratore, poi riavvia
```

Poi, nel terminale Ubuntu:

```bash
sudo apt update && sudo apt install -y python3-pip python3-venv git build-essential
cd /mnt/c/Users/<utente>/Desktop/TopoZero/topozero
python3 -m venv .venv && source .venv/bin/activate
bash setup_lightzero.sh ~/LightZero && bash run_all.sh
```

**Alternativa nativa (PowerShell, best effort):** serve Microsoft C++ Build Tools per compilare i ctree.

```powershell
powershell -ExecutionPolicy Bypass -File setup_lightzero.ps1
powershell -ExecutionPolicy Bypass -File run_all.ps1 -Cuda -Steps 100000 -Layouts four_rooms
```

Il sanity check (`python scripts/sanity_random_walk.py`) gira ovunque e non richiede LightZero.

## Riproduzione (dettaglio)

```bash
pip install torch ripser gudhi networkx scipy matplotlib gymnasium minigrid
# LightZero da sorgente (il sdist PyPI è rotto: manca requirements.txt)
git clone https://github.com/opendilab/LightZero && cd LightZero && git checkout 003772d && pip install -e .
pip install -U yapf          # Python >= 3.12: yapf 0.29 usa lib2to3, rimosso
# Patch (numpy 2.x + esplorazione in collect della Gumbel MuZero):
python ../topozero/patches/patch_lightzero.py .

cd topozero/lightzero
python gridworld_gumbel_muzero_config.py --layout four_rooms --sims 8 --seed 0 --max_env_step 30000 [--cuda]
cd .. && python scripts/analyze_lightzero.py lightzero/data_lz/four_rooms_gmz_ns8_ssl2.0_seed0 \
          --layout four_rooms --out results/lz_four_rooms_ns8
python scripts/summarize.py results/lz_*
```

Nota: EfficientZero V2 non è incluso in LightZero. Qui se ne usa il nucleo rilevante (Gumbel search a basso budget + SSL consistency) tramite la policy `gumbel_muzero`. I checkpoint (circa 200 MB per run) non sono copiati nella cartella del progetto. Le transizioni e i risultati invece sì.
