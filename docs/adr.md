# Decisioni architetturali di DOMINO AI

## Elaborazione regionale prima delle interrogazioni

Python, GeoPandas e PyOsmium preparano un GeoPackage dai confini ISTAT 2024, gli indicatori comunali IdroGEO, uno snapshot OpenStreetMap e i prodotti EMSR659 ed EMSR664. Un indice spaziale calcola le intersezioni fuori dal ciclo della dashboard. Le geometrie usate nei calcoli mantengono il dettaglio delle fonti. La mappa usa copie semplificate. Il report registra le impronte dei file, i prodotti e i conteggi prima che gli output alimentino il grafo.

IdroGEO descrive il contesto alla scala comunale. Nel replay il risultato diretto è un’intersezione con l’area allagata mappata, assenza di intersezione nell’area valutabile oppure copertura insufficiente. La copertura è calcolata per immagine post-evento, sottraendo le zone segnalate come non analizzate. Comparare la geometria intera di una struttura anche con la copertura evita di trattare una struttura parzialmente osservata come un caso negativo.

## Grafo e simulazione

NetworkX rappresenta il collegamento candidato tra una cabina e una struttura sensibile. Prima del grafo, `dedup` fonde gli elementi OSM duplicati (stesso oggetto mappato come nodo, way o relazione entro 25–50 m) e conserva gli ID fusi come alias: sui dati 2023 i record passano da 4.573 a 4.536, con 797 possibili duplicati e 58 conflitti di categoria lasciati da verificare.

Il grafo ha due regole, scelte nella dashboard. `gse_rule_v1` (predefinita) usa come candidate tutte le cabine primarie dell’area convenzionale GSE della struttura (208 aree in regione); se l’area non ne ha, quelle senza tipo; se non ha nemmeno queste, la struttura resta senza candidate. Solo fuori dalle aree GSE vale la prossimità, con un’anomalia registrata. `proximity_v1` usa le tre cabine più vicine entro 5 km. Solo le cabine primarie e quelle senza tipo possono essere candidate. Con `gse_rule_v1` 18 strutture su 2.329 restano senza candidate; con `proximity_v1` 190. Le distanze sono in EPSG:32632 e i pesi relativi valgono 1/n.

Il livello 2 collega le cabine lungo le linee OSM ≥ 132 kV: 1.604 linee producono 456 collegamenti e il 93,1% delle primarie ha almeno un collegamento AT. Una visita in ampiezza verso le 67 sorgenti di trasmissione classifica ogni primaria come raggiungibile, isolata o sconosciuta, in versione ottimistica e pessimistica. Una candidata disponibile ma isolata a monte vale 0,5.

La priorità vale `100 × criticità × max(E_dir, E_ind)`, con logica a tre valori: sconosciuto non è zero. `E_dir` vale 1 per un elemento in area allagata osservata (o in traccia di piena, solo se l’interruttore è attivo) e 0 se non rilevato nell’area valutabile. `E_ind` è la somma pesata dei contributi delle candidate (1 indisponibile, 0,5 isolata a monte, 0 disponibile). Se uno stato manca, la struttura riceve un intervallo `[priority_lower, priority_upper]` e finisce fra quelle **Da verificare**, mai nel top-K. I pesi di criticità dimostrativi valgono `1,0` per gli ospedali, `0,9` per le RSA e `0,6` per le scuole. Regole e soglie sono in `config/scoring.toml`.

Il replay cumulativo assume indisponibili le cabine in area allagata in un qualsiasi prodotto dell’attivazione acquisito entro il giorno scelto, con la precedenza area allagata > traccia > non rilevato > sconosciuto. Il replay su singolo prodotto resta disponibile. Il What-if alluvionale interseca invece un perimetro esplorativo, costruito con centro e raggio in EPSG:32632, con le geometrie OSM reali. La data OSM indica quali infrastrutture rappresenta il modello quando viene riprodotto un evento storico.

SciPy risolve un problema binario che massimizza la riduzione totale dell’indice entro il budget e privilegia la spesa minore a parità di riduzione. Il costo e l’efficacia possono essere aggiornati per cabina con un riferimento esplicito. Il risultato aggrega una volta ogni struttura e conserva i risultati prima e dopo per record. Un vincolo opzionale limita il numero di interventi (`max_interventions`); il top-K delle cabine per interventi usa lo stesso problema, quello per impatto misura l’aumento dell’indice se la cabina diventasse indisponibile, livello 2 compreso. I gruppi di ex aequo sono dichiarati quando K li taglia.

Le CER del GSE sono collegate all’area convenzionale e mostrate come risorse da verificare: non cambiano la priorità.

## Modello di suscettibilità all’allagamento

Il classificatore (HistGradientBoosting) usa otto variabili: quota, pendenza e altezza relativa dal DEM Copernicus GLO-30, distanza dai corsi d’acqua OSM, i tre indicatori IdroGEO di pericolosità idraulica e il consumo di suolo ISPRA 2022. Le etichette vengono dalle aree allagate EMSR659 ed EMSR664; i punti solo in traccia di piena sono esclusi. Modello e quattro baseline (B0a distanza dal corso d’acqua, B0b altezza relativa, B1 logistica su quota e distanza, B2 logistica su IdroGEO) sono valutati sugli stessi cinque fold spaziali, blocchi di 10 km e margine di 1 km.

Esiti misurati. M0, 10.000 punti: modello 0,820 contro 0,801 di B1, margine +0,019 in 2 fold su 5. M4, 40.000 punti (2.831 positivi, 36.146 negativi, 1.023 esclusi): ROC-AUC media 0,815 (minimo per fold 0,753), PR-AUC 0,254, contro B1 0,818, B2 0,761, B0b 0,709, B0a 0,494. I controlli contro la fuga di dati danno 0 blocchi condivisi, distanza minima train–test ≥ 1.005 m e AUC con etichette permutate fra 0,46 e 0,58. La verifica fra eventi EMSR659 → EMSR664 dà 0,691 al modello e 0,777 a B1; il verso opposto non è valutabile perché il test contiene una sola classe.

Il modello non supera il gate della guida (margine −0,003, 1 fold su 5) e il punteggio ammesso è B1. B1 alimenta solo lo scenario predittivo, sempre etichettato come simulato: cabine candidate nell’area di addestramento sopra il quantile (1 − prevalenza), 8 cabine e 73 strutture. 3.419 elementi su 4.536 sono fuori dall’area di addestramento e il loro punteggio è dichiarato come estrapolazione. Il report satellitare resta un esperimento separato.

## Interrogazioni tracciabili

Streamlit e Folium usano lo stesso motore per replay e What-if. Dashboard, pannello Strumenti e Qwen chiamano gli stessi nove tool da un registro unico, con la stessa validazione degli argomenti e una riga di audit per chiamata (canale, argomenti, ID restituiti, latenza). Il recupero strutturato legge record di GeoPackage, grafo, catalogo EMS e parametri a partire dagli ID dello scenario. Qwen2.5 1.5B Instruct gira in BF16 su CPU tramite Transformers e compone la risposta da fatti verificati. Il backend valida ogni riferimento e inserisce i valori canonici. La UI e il registro JSONL condividono il pacchetto di fonti, con riferimenti agli archivi, versioni e metriche.

## Prestazioni e costo a 10.000 interrogazioni al giorno

`benchmark` misura una richiesta a freddo e sei richieste con modello in memoria su casi storici e ipotetici. Il report contiene latenza media e p95, token effettivi e tempi di generazione. La misura include l’ottimizzazione, il recupero delle fonti e la generazione. Il rendering è fuori dal perimetro della misura.

La proiezione divide il carico giornaliero per la capacità di una replica equivalente alla macchina di test, con un utilizzo obiettivo del 70%. Il costo usa la tariffa ipotizzata di `0,10 €/ora` per replica attiva 24 ore al giorno. Il benchmark accetta un costo orario diverso. [Modello e pesi Qwen](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) · [Slide tecnica](adr-finale.pdf)
