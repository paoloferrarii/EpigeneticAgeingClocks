## Baseline con 25K / 50K / 100K CpG in input (validation)

 rifatte le analisi anche con 25K e 100K CpG in input, per le 4 liste (cluster_hybrid_complete, mi_mrmr_diff_lam2.0, svd_qr, variance_na20), e i modelli d32(`*_k25_d32`, `*_d32`, `*_k100_d32`, checkpoint `best.pt`) sullo stesso compito.

**Come leggere i numeri**
- Ogni numero è l'errore (beta RMSE) sul validation, 1.249 campioni: di quanto, in media, la metilazione predetta (tra 0 e 1) si allontana da quella misurata. 0.028 ≈ 2,8 punti percentuali. **Più basso è meglio.**
- Le CpG della lista sono sempre visibili; il metodo predice le altre. Contano solo i valori misurati; le predizioni sono tagliate a [0, 1].
- Gli iperparametri (k del KNN, λ della ridge, componenti della PCR) sono scelti sul validation, con 5.000 CpG diverse da quelle valutate.
- Controllo: per tutti i 12 modelli `eval_runs.py` ridà esattamente il val beta RMSE di `log.tsv` allo step del `best.pt`.

### 1. Confronto principale: stesse CpG da predire per tutti

Le CpG da predire sono le 252.615 che non sono in input in nessuna delle 13 configurazioni (top50k + 4 liste × 25K/50K/100K). Ne valuto 50.000 a caso, più le 298 dei clock (Horvath, Hannum, PhenoAge).

Serve per confrontare liste e dimensioni in modo onesto: con le CpG "proprie" di ogni lista, una lista che si tiene in input le CpG difficili lascia da predire quelle facili e sembra migliore anche quando non lo è.

| lista | ridge 25K | ridge 50K | ridge 100K | KNN 25K | KNN 50K | KNN 100K | modello 25K | modello 50K | modello 100K |
|---|---|---|---|---|---|---|---|---|---|
| cluster_hybrid_complete | 0.0281 | 0.0281 | 0.0275 | 0.0316 | 0.0320 | 0.0314 | 0.0339 | 0.0345 | 0.0335 |
| mi_mrmr_diff_lam2.0 | 0.0287 | 0.0285 | 0.0279 | 0.0311 | 0.0311 | 0.0311 | 0.0339 | 0.0333 | 0.0333 |
| svd_qr | 0.0286 | 0.0282 | 0.0280 | 0.0324 | 0.0320 | 0.0312 | 0.0348 | 0.0344 | 0.0333 |
| variance_na20 | 0.0287 | 0.0283 | 0.0275 | 0.0315 | 0.0313 | 0.0312 | 0.0344 | 0.0338 | 0.0334 |
| top50k | – | 0.0282 | – | – | 0.0313 | – | – | – | – |
| **media 4 liste** | **0.0285** | **0.0283** | **0.0278** | **0.0316** | **0.0316** | **0.0312** | **0.0343** | **0.0340** | **0.0334** |

Senza nessuna CpG in input: solo metadati 0.0348, media del train 0.0389.

Sulle CpG dei clock: ridge 0.0164–0.0174, modello 0.0212–0.0229, solo metadati 0.0227.

### 2. Elastic net contro ridge (5.000 CpG)

L'elastic net è una mappa lineare con penalità L1 (`nn_baselines.py --hidden 0 --l1 0.3 --lr 1e-4`, early stopping sul validation). Gira su 5.000 CpG da predire, perché su tutte è troppo lento; la ridge è valutata sulle stesse 5.000 CpG e sugli stessi campioni.

Ogni cella è *elastic net / ridge*; in grassetto il migliore. **Si confrontano solo i due numeri della stessa cella**: tra celle diverse cambiano le CpG da predire.

| lista | 25K | 50K | 100K |
|---|---|---|---|
| cluster_hybrid_complete | **0.0294** / 0.0304 | **0.0312** / 0.0320 | **0.0276** / 0.0280 |
| mi_mrmr_diff_lam2.0 | 0.0334 / 0.0335 | 0.0339 / 0.0340 | 0.0343 / **0.0332** |
| svd_qr | **0.0333** / 0.0338 | **0.0313** / 0.0320 | 0.0323 / 0.0321 |
| variance_na20 | **0.0309** / 0.0316 | **0.0291** / 0.0299 | **0.0237** / 0.0244 |



Qui ogni configurazione predice tutte le CpG che non ha in input, quindi i numeri **non** si confrontano tra righe diverse: servono solo a confrontare i metodi nella stessa riga.

| lista | K | ridge | KNN | solo metadati | modello |
|---|---|---|---|---|---|
| cluster_hybrid_complete | 25K | 0.0309 | 0.0391 | 0.0444 | 0.0415 |
| cluster_hybrid_complete | 50K | 0.0315 | 0.0406 | 0.0453 | 0.0446 |
| cluster_hybrid_complete | 100K | 0.0279 | 0.0324 | 0.0393 | 0.0367 |
| mi_mrmr_diff_lam2.0 | 25K | 0.0333 | 0.0375 | 0.0454 | 0.0428 |
| mi_mrmr_diff_lam2.0 | 50K | 0.0338 | 0.0380 | 0.0456 | 0.0414 |
| mi_mrmr_diff_lam2.0 | 100K | 0.0335 | 0.0385 | 0.0455 | 0.0420 |
| svd_qr | 25K | 0.0333 | 0.0422 | 0.0458 | 0.0461 |
| svd_qr | 50K | 0.0322 | 0.0409 | 0.0457 | 0.0443 |
| svd_qr | 100K | 0.0311 | 0.0351 | 0.0409 | 0.0387 |
| variance_na20 | 25K | 0.0313 | 0.0349 | 0.0408 | 0.0399 |
| variance_na20 | 50K | 0.0296 | 0.0330 | 0.0383 | 0.0369 |
| variance_na20 | 100K | 0.0261 | 0.0293 | 0.0339 | 0.0324 |

</details>

### Cosa ne esce
1. **Il modello è circa il 20% peggio della ridge** a ogni dimensione (media delle 4 liste: 0.0343 contro 0.0285 a 25K, 0.0340 contro 0.0283 a 50K, 0.0334 contro 0.0278 a 100K). È peggio anche del KNN e batte i soli metadati di appena il 2–4%. Sulle CpG dei clock è circa come i soli metadati.
2. **Più CpG in input aiutano poco**: da 25K a 100K la ridge migliora del 2–4%, il modello del 2–3%.
3. **La lista conta poco**: sulle stesse CpG da predire le liste differiscono al massimo di 0.0012, e top50k va come le altre. La differenza tra metodi pesa molto di più.
4. **Elastic net ≈ ridge**: un po' meglio (1–3%) quasi ovunque, peggio con mi_mrmr a 100K (si ferma all'epoca 38). I suoi iperparametri non sono tarati.
5. **Il `best.pt` arriva presto**: per lo più tra lo step 9.000 e il 22.000 su 30.000 (svd_qr tra 18.000 e 30.000).

### Dove trovare i risultati

Il file è in questa PR: `05_imputation/risultati_25k_50k_100k.csv` (scheda *Files changed*; GitHub lo mostra come tabella).

Una riga per ogni combinazione di confronto, lista, K, metodo e gruppo di CpG (validation, 1.249 campioni). Contiene anche i metodi che non sono nelle tabelle (media, mediana, solo metadati, PCR) e il MAE. Le colonne:
- `confronto`: `comuni` (tabella 1, stesse CpG per tutti), `proprie` (tabella 3, CpG proprie della lista), `en_5000` (tabella 2, elastic net contro ridge sulle stesse 5.000 CpG).
- `lista`, `K`: quale lista sceglie le CpG in input, e quante.
- `metodo`, `parametro`: per esempio `ridge` con λ, `knn` con k. Per il modello di Paolo c'è il run con lo step del `best.pt` (es. `svd_qr_k25_d32@18000`), per l'elastic net l'epoca migliore.
- `cpg`: `random` (CpG scelte a caso) o `clock` (CpG di Horvath, Hannum e PhenoAge). `n_cpg` e `n_valori`: quante CpG e quanti valori misurati sono stati contati.
- `rmse`, `mae`: errore in beta, più basso è meglio.

Si confrontano solo righe con lo stesso `confronto`, `cpg` e `n_valori`: vuol dire stesse CpG e stessi campioni.
