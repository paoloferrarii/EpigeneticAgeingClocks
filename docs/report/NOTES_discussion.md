# Appunti per limiti, conclusioni e next step

Raccolta progressiva delle decisioni prese e dei punti da scrivere.
Da svuotare dentro la sezione Discussion di `report_merged.tex` alla fine.

---

## Decisioni prese

**d = 16 resta il modello principale (2026-12-15).**
Il goal della ricerca è ricostruire il vettore 450K, non ottimizzare le età dei
clock. L'analisi sui clock entra come *indicatore* di quanto la ricostruzione
sia utile a valle, non come obiettivo. d32 resta in appendice come ablation.
Da dire esplicitamente: a d16 il beta-RMSE è quasi identico a d32, ma sulle età
dei clock d16 costa circa il 20% in più (11.6/11.1/14.9 contro 9.52/8.88/11.75
anni su Horvath/Hannum/PhenoAge, K=50k, test). Cioè la larghezza conta più a
valle che sulla metrica di ricostruzione.

**Valutazione a target "propri" invece che comuni.**
Ogni modello ricostruisce il complemento del proprio pannello, sugli stessi
campioni di test. È voluto: è la domanda dell'esperimento ("da questo
sottoinsieme, quanto recuperi del resto"). Il protocollo a target comuni di
Francesco resta per il confronto tra metodi.

**Il 450->450 lo facciamo solo col transformer (2026-12-15).**
Motivo dichiarato nel paper: un MLP che accetta un insieme di CpG mancanti
diverso per campione ha bisogno di valore + indicatore per tutte le 485.505
CpG, quindi a pari larghezza passa da 7.8M a ~23M parametri. Tenere il
modello piccolo era l'obiettivo di progetto, quindi quella variante non la
costruiamo. Attenzione: ridge *puo'* farlo rifittando per ogni pattern, quindi
la frase va scritta sul costo dell'MLP, non sull'impossibilita' dei lineari.

**Elastic net tolto, al suo posto un MLP a 1 strato da 16 (2026-12-15).**
Su tutte le CpG l'elastic net non si può calcolare (~50k x 435k = ~22 miliardi
di pesi) e sarebbe stato l'unico numero su un sottoinsieme diverso. L'MLP
(1 hidden layer, 16 unità) ha lo stesso budget del transformer (~7.8M).

**Tutti i numeri del report su test e su tutte le CpG fuori dal pannello
(2026-12-15).** Comandi per Francesco: `--splits val test --max-cpgs 0`.
Unica esclusione: le 5k CpG di tuning, mai valutate (va scritto). Tolta la
frase sui target comuni (era validation + d32).

**Cornice del confronto (2026-12-15).** Ridge e' la baseline: lineare ma
enorme (~21,8 miliardi di pesi a K=50k, 50k coefficienti per ognuna delle 435k
CpG). Cerchiamo di batterla, o avvicinarla, con modelli molto piu' leggeri:
transformer d16 (7,8M) e MLP 1x16 (~7,8M, stesso budget). Nessun esperimento
nuovo, nessuna motivazione a posteriori (niente "spinti da PCR").
Nel report: tabella dei metodi con il numero di pesi di ciascuno.
PCR: c = 1000/3000/5000 componenti a K = 25k/50k/100k (fissati da Francesco)
-> ~0,49 / 1,46 / 2,43 miliardi di pesi. 15-24x meno di ridge ma 60-300x il
nostro modello: PCR NON e' un modello leggero.

---

## Limiti

1. **Bias di selezione nel nostro stesso protocollo.** I pannelli sono stati
 scelti con un proxy ridge, quindi il confronto favorisce i ricostruttori
 lineari per costruzione. La lista scelta così
 (`cluster_hybrid_complete`) è la peggiore sulle età dei clock a 25k e 50k.
 Da dire chiaramente: il transformer era l'oggetto di studio, non il
 beneficiario del disegno sperimentale.
2. **Split per campione, non per studio.** Gli stessi GSE stanno sia in train
 sia in test, quindi tutti i metodi sono ottimisti. Vale però per tutti allo
 stesso modo.
3. **Un solo seed per configurazione**, e il `best.pt` è scelto su 64 campioni
 di validazione: differenze di 0.001-0.002 in beta-RMSE sono rumore.
4. **Circa il 7% delle etichette di sesso è probabilmente sbagliato**
 (visibile sulla PC1 della PCA). Non corretto.
5. **Nessun endpoint di mortalità**; GSE40279 non è un test set indipendente
 per Hannum.
6. **Niente confronto non lineare completo**: l'MLP a capacità pari è
 pianificato ma non ancora lanciato (vedi sotto).

---

## Next step (decisi 2026-12-15: due filoni)

A. **Studio piu' approfondito su iperparametri e architettura** dei modelli
   leggeri (transformer e MLP). Motivazione: le ablation su un solo pannello
   danno +5% (ottimizzazione) e +3% (larghezza), nessuna chiude il gap.
B. **Studio clock-wise** della ricostruzione. Idee di Paolo: da raccogliere.

Interpretazione da tenere aperta: quando arriva l'MLP, se batte il
transformer a pari parametri -> limite dell'architettura; se e' pari o peggio
-> limite dei dati / capacita'. Il paragrafo nel report ha un TODO apposta.

## Vecchie idee (non entrano nel report, solo memoria)

1. **Ricostruzione clock-specific.** Qui la ricostruzione è clock-agnostica
 per scelta. Idee da esplorare: pesare la loss sulle CpG dei clock; un
 secondo stadio che predice direttamente l'età dalle CpG ricostruite;
 pannelli scelti massimizzando la copertura dei clock invece della varianza.
 L'analisi in ciclo chiuso di questo report serve da indicatore di partenza.
2. **Superare il collo di bottiglia dell'architettura.** Un percorso lineare
 diretto dalle CpG visibili all'uscita, oppure far predire al transformer il
 residuo rispetto alla ridge. Le ablation A/B/C dicono che il limite non è
 la durata del training.
3. **Scalare i dati.** MethylGPT e CpGPT usano 150k+ campioni contro i nostri
 12.5k: non sappiamo se il divario con i lineari si chiuda con più dati.
4. **Correggere le etichette di sesso** dal segnale X/Y e rimisurare.

---

## Due assi da non confondere

- **split** = quali campioni. Test = gli stessi 1249 per tutti.
- **target** = quali CpG si misurano. `own` = tutto fuori dal proprio
 pannello, diverso per ogni modello; `comuni` = 50k CpG fuori da tutti i
 pannelli, uguali per tutti.

Le valutazioni fatte: mie `evaluate.py` su test + target propri + d16;
Francesco `eval_runs.py`/`classical_baselines.py` su validation + target
comuni + d32; Tommaso closed-loop clock su test + target propri + d32.

## Dati mancanti o incoerenti (da chiudere prima della consegna)

| # | cosa manca | perché serve | come si ottiene |
|---|---|---|---|
| 1 | Target comuni su **test** e a **d16** | la Tabella "matched targets" è l'unico blocco fuori allineamento su due assi: usa `modello_paolo_d32` ed è sul validation, mentre tutto il resto del paper è test + d16 | `eval_runs.py --runs <panel>_{k25,,k100}_d16 --splits test` |
| 2 | `all_d16` **mai valutato** | esiste ed è allenato sullo split pulito (val beta 0.0462), ma la sezione 450→450 usa `all_d32_kuma`, quindi è l'unico punto del report a d32 | `evaluate.py --method all_d16 --scenarios random20 ... epic 27k` |
| 3 | **Baseline sotto mascheratura casuale** | la sezione 450→450 non ha nessun confronto: il transformer è solo | `classical_baselines.py --input-set all --scenarios random20 random40 random60 random80 random90 epic 27k --splits test` |
| 4 | **MLP h=16** | è il gradino "non lineare ma non strutturato" fra elastic net e transformer | `nn_baselines.py --hidden 16` sui 4 pannelli × 3 K |

Nota a margine: `all_d32` allenato su Izar peggiora durante il training
(val z-MSE finale 0.677) mentre `all_d32_kuma`, stessa configurazione,
arriva a 0.442. Partono dallo stesso punto (0.558 a step 1000), quindi è lo
stesso split: la differenza è la macchina. Non serve al report, ma se
qualcuno guarda le run deve sapere che quella di Izar è da scartare.
