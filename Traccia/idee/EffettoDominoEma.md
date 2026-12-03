# Effetto Domino — Climate & Energy Resilience

**Nome del progetto:** DOMINO AI  
**Documento:** EffettoDominoEma  
**Contesto:** Finale Campionato Universitario AI — Resilienza territoriale, energia e clima  
**Perimetro geografico:** Emilia-Romagna, con MVP focalizzato su Faenza e comuni limitrofi  
**Caso studio:** alluvioni di maggio 2023  
**Destinatari:** Regione, Comuni, Protezione Civile, gestori delle infrastrutture energetiche e servizi essenziali.

> **Non mappiamo soltanto il rischio. Mappiamo il suo effetto domino.**
 
---

## 1. Executive summary

Effetto Domino è un sistema di supporto alle decisioni basato su intelligenza artificiale e analisi geospaziale che integra dati territoriali, climatici ed energetici per individuare le possibili conseguenze indirette di alluvioni e frane sui servizi essenziali.

Un ospedale, una RSA o una scuola possono trovarsi fuori da una zona allagata ed essere comunque vulnerabili se un'infrastruttura elettrica da cui dipendono diventa indisponibile. Le mappe di pericolosità, considerate isolatamente, non consentono di ricostruire questa dipendenza.

Il progetto combina l'intuizione di **Effetto Domino**, centrata sul rischio a cascata, con quella di **ClimateGrid AI**, centrata sull'integrazione dei dati climatici Copernicus. Copernicus non viene utilizzato come semplice sfondo cartografico: contribuisce alla definizione degli scenari, alla ricostruzione di eventi storici e alla valutazione dell'esposizione delle infrastrutture.

Il risultato è un grafo geospaziale interrogabile tramite un agente AI, accompagnato da una dashboard interattiva che mostra le catene di esposizione, le dipendenze elettriche ipotizzate e le priorità di controllo e intervento.

Il prototipo è uno strumento di **screening e simulazione**, non un sistema certificato di previsione dei blackout, di allertamento o di dispacciamento dei soccorsi. La distinzione fra dati osservati, collegamenti inferiti e scenari simulati è parte integrante del prodotto.

## 2. Problema, utenti e valore aggiunto

### Il problema

Le valutazioni territoriali convenzionali individuano principalmente gli elementi esposti direttamente a una minaccia. Le infrastrutture sono però interdipendenti: la perdita di una cabina elettrica può avere conseguenze su più strutture sensibili, anche lontane dall'area colpita.

Esempio narrativo: una persona anziana in RSA necessita di apparecchiature elettriche, ascensori e servizi assistenziali. La struttura non è allagata, ma un'eventuale interruzione dell'alimentazione esterna potrebbe comprometterne la continuità operativa, a seconda dei sistemi di backup disponibili.

### Domande a cui rispondere

- Quali strutture sono direttamente esposte a un'alluvione documentata?
- Quali strutture, pur non direttamente esposte, potrebbero dipendere da infrastrutture elettriche esposte?
- Quali cabine meritano una verifica prioritaria perché associate a numerose strutture sensibili?
- Quali risorse energetiche alternative sono presenti nelle vicinanze e quali informazioni mancano per verificarne l'utilizzabilità?
- Con un budget ipotetico, quali interventi potrebbero ridurre maggiormente l'esposizione simulata?
- Quanto sono affidabili le conclusioni e da quali dati derivano?

### Elemento distintivo

La novità proposta non consiste nell'affermare che le interdipendenze infrastrutturali siano un problema mai studiato, ma nel rendere la loro analisi accessibile, spiegabile e verificabile attraverso dati aperti, una ricostruzione climatica e un agente AI connesso a un grafo territoriale.

## 3. Perché l'Emilia-Romagna

Le alluvioni del maggio 2023 costituiscono un caso studio concreto per dimostrare l'utilità di un sistema di analisi del rischio a cascata. Copernicus Emergency Management Service ha prodotto mappe relative agli eventi, tra cui le attivazioni **EMSR659** ed **EMSR664**.

Faenza e i comuni limitrofi sono il perimetro iniziale proposto. L'obiettivo è circoscrivere le elaborazioni, migliorare la qualità del prototipo e mostrare un caso comprensibile alla giuria. La pipeline deve comunque essere progettata per essere estendibile all'intera regione.

Il caso storico permette di distinguere:

1. La pericolosità territoriale cartografata da ISPRA.
2. Le condizioni meteorologiche ricostruite con ERA5-Land.
3. L'estensione dell'alluvione mappata da Copernicus EMS in determinate aree e date.
4. Le infrastrutture esposte e le conseguenze elettriche ipotizzate dal modello.

**Limite:** le perimetrazioni EMS non sono una mappa completa e continua di ogni allagamento; dipendono dalle aree di interesse, dalle acquisizioni e dalla data del prodotto. Inoltre, se si usano infrastrutture OSM attuali con un evento del 2023, si sta simulando l'impatto di un evento storico sulla rete oggi rappresentata, non necessariamente ricostruendo la rete esistente nel 2023. Questo disallineamento temporale va dichiarato o risolto utilizzando dati storici compatibili.

## 4. Dataset e fonti

La traccia richiede l'incrocio di almeno due dataset e permette esplicitamente l'integrazione di sorgenti ulteriori, purché coerenti ed elencate durante la presentazione.

| Fonte | Dati | Formato indicativo | Ruolo | Priorità |
|---|---|---|---|---|
| Dataset A — ISPRA / IdroGEO | Pericolosità frane e alluvioni, consumo di suolo, edifici e popolazione esposti | CSV, GeoJSON, altri formati GIS | Pericolosità strutturale e contesto territoriale | MVP |
| Dataset C — OpenStreetMap | Cabine e sottostazioni, ospedali, RSA, scuole, strade, eventuali linee elettriche | PBF, GeoJSON, tabelle | Nodi del grafo e geometrie | MVP |
| Dataset C — ISTAT | Confini amministrativi e codici comunali | Shapefile/GeoJSON, CSV | Join e aggregazioni territoriali | MVP |
| Copernicus EMS — EMSR664 (ed eventualmente EMSR659) | Perimetrazioni allagamenti, prodotti di delimitazione e valutazione dei danni | Prodotti vettoriali GIS, mappe | Evento storico e intersezioni spaziali | MVP |
| Copernicus Climate Change Service — ERA5-Land | Precipitazioni, umidità del suolo e altre variabili meteorologiche | NetCDF, GRIB o formato disponibile | Contesto climatico e anomalie temporali | Alta, dopo il core |
| Dataset B — GSE | Impianti rinnovabili e comunità energetiche, ove disponibili | CSV, tabelle, dati georeferenziati | Risorse energetiche potenziali e contesto comunale | Estensione |
| Dataset B — ARERA | Dati energetici pertinenti al caso d'uso, ove disponibili | CSV, documenti | Contesto energetico; non indispensabile al MVP | Facoltativo |
| ISPRA — RENDIS | Interventi contro il dissesto e relativi costi, ove utilizzabili | Tabelle, dati di repertorio | Riferimenti per scenari di investimento | Estensione |
| Copernicus EFAS | Informazioni e previsioni idrologiche a scala di bacino | Prodotti idrologici | Evoluzione verso scenari previsionali | Futuro |

### 4.1 ISPRA — IdroGEO

- Portale: https://idrogeo.isprambiente.it/
- Utilizzare, se disponibili, le geometrie delle aree a pericolosità e non soltanto indicatori aggregati per comune.
- Conservare identificativo del poligono, classe, tipologia di fenomeno, fonte e versione.
- Tenere separate le classi di pericolosità da frana (P1–P4, con eventuali ulteriori categorie nella fonte) da quelle da alluvione (P1–P3 nella mosaicatura nazionale). Non rappresentano la stessa scala fisica e non descrivono l'intensità di un singolo evento.
- Se sono disponibili solo indicatori comunali, non dedurre l'esposizione puntuale di una cabina: mostrare un indicatore aggregato e dichiarare la minore risoluzione.

### 4.2 OpenStreetMap e ISTAT

- OSM: https://www.openstreetmap.org/
- Estratti Geofabrik: https://download.geofabrik.de/europe/italy.html
- ISTAT: https://www.istat.it/
- Possibile estrazione OSM via Overpass, per un'area limitata, o da estratto PBF locale.

Tag OSM indicativi da verificare sui dati effettivi:

| Elemento | Tag candidati |
|---|---|
| Cabine/sottostazioni | `power=substation`, eventuali `power=transformer` e metadati associati |
| Linee elettriche | `power=line`, `power=minor_line`, `power=cable` |
| Ospedali | `amenity=hospital`, eventuali `healthcare=hospital` |
| Cliniche | `amenity=clinic`, da distinguere dagli ospedali |
| RSA e assistenza residenziale | `amenity=nursing_home`, `amenity=social_facility`, `social_facility=nursing_home` e tag pertinenti |
| Scuole | `amenity=school`, `amenity=kindergarten` |
| Stazioni di soccorso | `amenity=fire_station`, `emergency=ambulance_station`, eventuali altre categorie |
| Strade | `highway=*` |

Conservare ID e tipo dell'oggetto OSM (node/way/relation), geometria, attributi originali e data dell'estrazione. Per elementi poligonali, utilizzare una geometria rappresentativa solo quando il calcolo richiede un punto; ove possibile valutare l'intersezione dell'intero perimetro.

I confini ISTAT consentono di associare il codice comunale a punti e geometrie, evitando join fragili basati solo sul nome del comune.

### 4.3 Copernicus EMS — prodotto prioritario

- EMSR664: https://mapping.emergency.copernicus.eu/activations/EMSR664/
- EMSR659: https://mapping.emergency.copernicus.eu/activations/EMSR659/
- Portale: https://mapping.emergency.copernicus.eu/

Scaricare i prodotti vettoriali disponibili per le aree di interesse coerenti con il perimetro del MVP. Privilegiare mappe di delimitazione dell'alluvione rispetto alla lavorazione di immagini satellitari grezze.

Campi da preservare: codice attivazione, area di interesse (AOI), tipo e ID del prodotto, data e ora dell'acquisizione o osservazione, versione, geometria e classificazione del fenomeno.

Operazioni:

1. Intersecare le perimetrazioni allagate con cabine, strutture sensibili ed eventualmente strade.
2. Distinguere esposizione diretta da quella indiretta derivante dagli archi del grafo.
3. Confrontare le aree allagate mappate con le aree di pericolosità ISPRA, tenendo conto delle differenze di copertura e significato.
4. Alimentare la modalità Historical Replay con i prodotti effettivamente disponibili.

L'intersezione di una cabina con un'area allagata **non dimostra che la cabina sia andata fuori servizio**. L'indisponibilità rimane una condizione ipotetica del modello.

### 4.4 Copernicus ERA5-Land — intelligenza climatica

- Dataset: https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land
- Portale Climate Data Store: https://cds.climate.copernicus.eu/
- API: https://cds.climate.copernicus.eu/how-to-api

ERA5-Land è un dataset di rianalisi, con risoluzione spaziale nativa di circa 9 km e dati orari. Non è un servizio di previsione meteorologica in tempo reale e non consente una stima puntuale delle condizioni di una singola cabina.

Variabili candidate:

| Variabile | Utilizzo |
|---|---|
| `total_precipitation` | Pioggia cumulata su 24, 48 e 72 ore |
| `volumetric_soil_water_layer_1` | Indicatore delle condizioni antecedenti di umidità superficiale |
| `volumetric_soil_water_layer_2` | Contesto di umidità del suolo a maggiore profondità, se utile |

Piano di acquisizione:

- Limitare il riquadro geografico al territorio di interesse e richiedere poche variabili.
- Per il replay, acquisire almeno il periodo necessario a ricostruire gli eventi di maggio 2023 e le condizioni antecedenti.
- Per le anomalie, utilizzare un riferimento storico precedente al 2023 (ad esempio 1991–2020, se compatibile con risorse e disponibilità; per il MVP si può usare una finestra più breve dichiarandone i limiti).
- Leggere i dati tramite `xarray`; verificare unità, coordinate, orari UTC e convenzione di accumulo della precipitazione. Per ERA5-Land orario non sommare ingenuamente valori cumulativi: ricavare gli incrementi secondo la documentazione della specifica distribuzione e poi aggregarli.
- Convertire le precipitazioni in millimetri quando necessario e aggregare per cella, comune o area di interesse senza attribuire una precisione spaziale inesistente.
- Conservare cella, variabile, intervallo temporale, unità, metodo di aggregazione e riferimento storico.

Se l'acquisizione richiede troppo tempo, il MVP può funzionare con i prodotti EMS già elaborati. In tal caso la componente climatica resta ancorata alla ricostruzione dell'evento alluvionale, ma non si deve dichiarare di aver implementato un modello di anomalie meteorologiche.

### 4.5 GSE — risorse energetiche potenziali

- Portale: https://www.gse.it/
- Utilizzare i dati effettivamente disponibili su impianti rinnovabili e comunità energetiche, verificandone granularità, georeferenziazione e aggiornamento.
- Se sono disponibili solo dati comunali, rappresentare la disponibilità a scala comunale senza inventare coordinate di impianti.
- Un impianto vicino a una struttura non costituisce automaticamente un'alimentazione di emergenza: servono informazioni su connessione, capacità, accumulo, funzionamento in isola, protezioni e autorizzazioni.
- Mostrare tali risorse come **candidate da verificare**, senza ridurre automaticamente il punteggio di rischio e senza promettere la continuità elettrica.

### 4.6 Fonti aggiuntive e sviluppi futuri

- RENDIS: https://www.rendis.isprambiente.it/ — eventuali riferimenti per costi di intervento; in assenza di preventivi specifici usare costi parametrici dichiarati.
- EFAS: https://www.efas.eu/ — eventuali previsioni idrologiche future, da interpretare alla scala e con i limiti del prodotto.
- Sentinel-1/Sentinel-2: https://dataspace.copernicus.eu/ — analisi satellitare diretta come evoluzione, non necessaria al MVP.
- CORINE Land Cover: https://land.copernicus.eu/ — contesto d'uso del suolo, da integrare solo se aggiunge informazione non ridondante rispetto a ISPRA.

I link sopra sono riferimenti ai portali e ai prodotti già discussi; la disponibilità dei singoli file, gli schemi, le licenze e le date di aggiornamento devono essere controllati prima dell'implementazione. Non sono stati scaricati o testati dati per questo documento.

## 5. Architettura concettuale

```mermaid
flowchart TD
    A[ISPRA: pericolosità territoriale] --> F[Ingestione e fusione geospaziale]
    B[OSM e ISTAT: infrastrutture e confini] --> F
    C[Copernicus EMS: evento storico] --> F
    D[ERA5-Land: anomalie climatiche] --> F
    E[GSE: risorse energetiche potenziali] --> F
    F --> G[Grafo geospaziale delle dipendenze]
    G --> H[Motore di scenari e propagazione]
    H --> I[Ranking e analisi di sensibilità]
    I --> J[Agente AI con tool calling]
    I --> K[Dashboard interattiva]
    J <--> K
    F --> L[Report ingestione e provenienza]
    H --> M[Log di calcoli e scenari]
    J --> M
```

La logica è deterministica e riproducibile per la fusione, le intersezioni e la propagazione degli scenari. L'AI interpreta le richieste, richiama strumenti strutturati e spiega i risultati; un eventuale modello di anomaly detection elabora le variabili climatiche senza sostituire i dati osservati.

## 6. Pipeline di ingestione e data fusion

1. **Acquisizione:** scaricare e versionare gli input, registrando provenienza, formato, data, area e licenza.
2. **Validazione:** controllare schema, valori ammessi, coordinate, geometrie, chiavi e intervalli temporali.
3. **Normalizzazione:** uniformare i codici ISTAT come stringhe con zeri iniziali; utilizzare EPSG:4326 per visualizzazione/scambio e un CRS metrico adatto all'area (es. EPSG:32632 per Faenza) per distanze e buffer.
4. **Deduplicazione:** confrontare ID, tipo, nome e geometria; usare la prossimità (es. 50 m come soglia candidata) solo insieme ad altri attributi. Non fondere automaticamente due cabine distinte solo perché vicine.
5. **Join spaziale:** attribuire pericolosità ISPRA e intersezioni Copernicus EMS alle infrastrutture e strutture sensibili, con `geopandas.sjoin` o equivalenti.
6. **Join climatico:** associare le celle ERA5-Land e i rispettivi indicatori a geometrie o comuni, mantenendo scala e timestamp originali.
7. **Inferenza dei collegamenti:** costruire più archi candidati tra struttura e cabina usando distanza, eventuali tensioni compatibili, linee OSM disponibili e vincoli geografici. Il confine comunale non è un confine della rete elettrica: non escludere automaticamente cabine in comuni limitrofi.
8. **Risorse energetiche:** collegare informazioni GSE al territorio, senza dedurre capacità di alimentazione non documentate.
9. **Persistenza:** salvare nodi, archi, scenari, identificativi delle fonti e report di qualità. Precalcolare le operazioni costose.
10. **Gestione errori:** isolare record non utilizzabili, registrare motivi, conservare informazioni parziali quando possibile e distinguere `unknown` da zero o assenza di rischio.

### Report di qualità

Il report deve includere conteggi di righe lette, valide, duplicate, fuse, scartate, mancanti di geometria o attributi, errori CRS/unità e quota di strutture con collegamenti candidati. Mostrare almeno un esempio reale di dato sporco durante la demo.

## 7. Modello a grafo: digital twin territoriale semplificato

Il grafo è un modello concettuale delle dipendenze territoriali, non un digital twin fisico calibrato della rete elettrica.

### Nodi

| Tipo | Attributi principali |
|---|---|
| Zona di pericolosità | ID ISPRA, geometria, tipo di fenomeno, classe |
| Area allagata | ID prodotto Copernicus, AOI, data, geometria |
| Cella climatica | Coordinate, variabili, intervallo, indicatori |
| Cabina/sottostazione | ID OSM, posizione, tensione se nota, esposizione |
| Struttura sensibile | ID OSM, tipologia, posizione, criticità, backup se noto |
| Risorsa energetica | ID fonte, posizione o comune, capacità se nota |
| Strada/stazione di soccorso | ID OSM, geometria, attributi disponibili (estensione) |

### Archi

| Relazione | Natura |
|---|---|
| `INTERSECTS_HAZARD` | Derivata da intersezione spaziale |
| `INTERSECTS_FLOOD` | Derivata da prodotto EMS e relativa data |
| `ASSOCIATED_CLIMATE_CELL` | Associazione geografica/temporale |
| `CANDIDATE_SUPPLY` | Dipendenza elettrica ipotizzata, con metodo e incertezza |
| `NEAR_ENERGY_RESOURCE` | Prossimità geografica, non connessione elettrica |
| `LOCATED_IN` | Associazione amministrativa |

Esempio logico:

```text
Evento Copernicus EMS
        │ intersezione geometrica
        ▼
Cabina A esposta (guasto NON osservato)
        ├── dipendenza candidata ── Ospedale A
        ├── dipendenza candidata ── RSA B
        └── dipendenza candidata ── Scuola C
```

Per ogni struttura si possono conservare, ad esempio, da una a tre cabine candidate, anziché dichiarare quella più vicina come alimentazione certa. La distanza è un indizio, non una probabilità calibrata. Dove non ci sono dati sufficienti, il collegamento è sconosciuto.

Con dati verificati del distributore, relativi alla topologia e alla configurazione effettiva della rete, il modello potrebbe essere raffinato. Anche in quel caso servirebbero dati su ridondanza, manovre e sistemi di backup per simulare correttamente la continuità del servizio.

## 8. Motore di rischio e priorità

### 8.1 Esposizione diretta

Per ogni infrastruttura o struttura calcolare separatamente:

- intersezione con area allagata documentata da EMS;
- pericolosità da alluvione secondo ISPRA;
- pericolosità da frana secondo ISPRA, se inclusa nello scenario;
- indicatori climatici areali, se disponibili.

Mantenere distinti esposizione osservata, predisposizione territoriale e anomalia meteorologica. Non equiparare le classi P1–P4 ai livelli di un cursore di pioggia.

### 8.2 Scenari di indisponibilità e contagio

Uno scenario definisce un insieme `F` di cabine ipoteticamente indisponibili. Questo insieme può essere scelto fra cabine esposte a un prodotto EMS oppure selezionato manualmente dall'utente per un'analisi what-if.

Per una struttura `s`, siano `C(s)` le cabine candidate e `w(s,c)` i pesi relativi delle ipotesi di collegamento (normalizzati e dichiarati come euristici). Un indicatore di associazione allo scenario è:

```text
E_ind(s) = somma dei w(s,c) per le cabine c appartenenti sia a C(s) sia a F
```

L'indicatore varia tra 0 e 1 quando esistono candidati e pesi normalizzati. Non rappresenta una probabilità di blackout. Se non ci sono candidati, il valore è sconosciuto. Inoltre, più candidati non indicano necessariamente alimentazioni ridondanti effettive.

Calcolare anche due scenari di sensibilità: almeno una candidata coinvolta (possibile esposizione) e tutte le candidate coinvolte (esposizione robusta rispetto alla scelta della candidata). Sono estremi del modello ipotizzato, non garanzie fisiche.

### 8.3 Criticità delle strutture

| Struttura | Peso dimostrativo | Motivazione |
|---|---:|---|
| Ospedale | 1,0 | Continuità dei servizi sanitari |
| RSA | 0,9 | Persone fragili e necessità assistenziali |
| Scuola | 0,6 | Presenza di minori e possibili funzioni di accoglienza |

I pesi non sono stime scientifiche e devono essere configurabili e motivati. Non assumere che tutte le strutture della stessa categoria abbiano la stessa autonomia energetica o lo stesso numero di utenti. Integrare posti letto, occupazione, capacità dei generatori e altri fattori solo se documentati.

### 8.4 Punteggio dimostrativo

Una possibile formula trasparente per la priorità indiretta è:

```text
Priorità_indiretta(s) = 100 × criticità(s) × E_ind(s)
```

Per ordinare insieme esposizione diretta e indiretta si può definire una metrica separata, per esempio `100 × criticità(s) × max(E_dir(s), E_ind(s))`, se `E_dir` è normalizzata con una regola esplicita e compatibile con lo scenario. Mostrare sempre le due componenti anche separatamente.

Per uno scenario storico, `E_dir` può essere un semplice indicatore di intersezione con una perimetrazione EMS (1 se interseca, 0 se non interseca nell'area valutabile, sconosciuto fuori dalla copertura utile).

Gli indicatori climatici possono essere utilizzati per selezionare periodi e aree da approfondire o per scenari what-if con regole dichiarate, non per trasformare direttamente millimetri di pioggia in probabilità di guasto.

Per ogni punteggio conservare formula, versione, input, pesi, scenario e fonti. Mostrare un livello di affidabilità dei dati separato dal punteggio di priorità. Non abbassare il punteggio soltanto perché mancano dati.

### 8.5 Priorità delle cabine

Valutare una cabina in base al numero e alla criticità delle strutture associate negli scenari considerati. La graduatoria serve a individuare i nodi da verificare, non a certificare la vulnerabilità fisica degli impianti.

In presenza di più candidati o interventi sovrapposti, evitare di contare più volte la stessa struttura. Mostrare come cambia la graduatoria modificando le ipotesi di dipendenza e i pesi di criticità.

## 9. Componenti di intelligenza artificiale

| Componente | Tecnologia | Responsabilità |
|---|---|---|
| Climate Intelligence | Percentili storici; opzionalmente Isolation Forest | Rilevamento di condizioni climatiche anomale |
| Domino Engine | NetworkX, analisi dei grafi e regole deterministiche | Propagazione simulata ed esposizione indiretta |
| Decision Engine | Ranking, greedy o ottimizzazione vincolata | Scelta di priorità di controllo/intervento |
| Decision Agent | LLM con tool calling e output strutturati | Comprensione delle domande e spiegazione dei risultati |

### Climate Intelligence

Baseline consigliata: percentili delle precipitazioni cumulate e dell'umidità del suolo rispetto allo storico, considerando la stagionalità. Un modello Isolation Forest è un'estensione utile se si dispone di uno storico sufficiente e si vuole valutare la combinazione di più variabili.

Possibili feature: pioggia cumulata a 24/48/72 ore, umidità antecedente, indicatori stagionali. Addestrare o calcolare la baseline utilizzando solo periodi precedenti al 2023 e testare sull'evento storico, evitando leakage temporale.

Il rilevamento di anomalie è un compito distinto dalla previsione dei guasti. Senza uno storico dei blackout non è possibile addestrare o validare seriamente un predittore di interruzioni elettriche.

Il grafo e i calcoli deterministici non sono, da soli, machine learning. Il requisito AI viene soddisfatto tramite l'agente e, se implementata, la componente di analisi climatica basata su ML. Il valore aggiunto rispetto a un semplice wrapper deriva dagli strumenti effettivi di fusione, scenario, calcolo e tracciabilità.

## 10. Prodotto: dashboard e agente AI

Interfaccia proposta: mappa a sinistra (circa 70%), chat a destra (circa 30%), pannello fonti e dettagli sempre accessibile. L'utente deve poter interrogare i dati dalla chat e selezionare le geometrie direttamente dalla mappa.

### Livelli della mappa

- Pericolosità ISPRA, con legenda distinta per frane e alluvioni.
- Perimetrazioni dell'alluvione Copernicus EMS con data, copertura e prodotto.
- Celle o aggregazioni climatiche ERA5-Land, se disponibili.
- Cabine esposte nello scenario.
- Ospedali, RSA e scuole, distinguendo esposizione diretta, indiretta, non rilevata e sconosciuta.
- Linee tratteggiate per le dipendenze elettriche candidate; non rappresentarle come cavi reali.
- Risorse GSE potenziali, senza implicare capacità di alimentazione alternativa.

### Modalità operative

**1. Historical Replay.** Selezione dell'evento di maggio 2023 e dei prodotti EMS disponibili. Visualizzazione delle aree allagate e delle possibili conseguenze a cascata. Se si dispone di più date, il cursore temporale può mostrare i singoli snapshot documentati; non interpolare l'evoluzione dell'allagamento come se fosse osservata.

**2. What-if Analysis.** Simulazione dell'indisponibilità di una o più cabine, eventualmente accompagnata da condizioni climatiche selezionabili. Un cursore di precipitazione (ad esempio 0–250 mm in 48 ore) è ammesso come input ipotetico, ma deve usare una regola di scenario esplicita, non una conversione automatica in classi ISPRA o in perimetrazioni fisicamente previste. Se non esiste una regola giustificabile, utilizzare il cursore temporale EMS e la selezione manuale delle cabine.

**3. Decision Support.** Graduatoria delle verifiche prioritarie, spiegazioni per singola struttura e, se implementata, simulazione degli interventi con budget limitato.

### Tool dell'agente

| Tool | Input indicativo | Output |
|---|---|---|
| `structures_at_risk(comune, scenario_id)` | Comune e scenario | Strutture, esposizioni, priorità, ID fonti |
| `explain_chain(structure_id, scenario_id)` | Struttura e scenario | Percorsi del grafo, collegamenti candidati, motivazioni e incertezza |
| `get_climate_context(area_id, period)` | Area e periodo | Celle, pioggia, umidità, anomalie, riferimenti temporali (se implementato) |
| `simulate_outage(cabins, scenario_id)` | Cabine selezionate | Risultati what-if e strutture potenzialmente coinvolte |
| `nearest_energy_resources(structure_id)` | Struttura | Risorse GSE e informazioni mancanti (estensione) |
| `prioritize_interventions(budget, scenario_id)` | Budget e scenario | Interventi candidati e beneficio simulato (estensione) |
| `preposition_units(scenario_id, k)` | Scenario e numero ipotetico di squadre | Ottimizzazione dimostrativa del posizionamento (futuro) |

L'LLM deve utilizzare esclusivamente i risultati strutturati dei tool per formulare affermazioni sul territorio. L'applicazione deve verificare che gli identificativi citati appartengano ai risultati effettivi, non affidarsi solo a un prompt. Se i dati non bastano, l'agente deve dichiararlo. Le decisioni quantitative sono calcolate dal backend, non inventate dal modello linguistico.

### Esempio di domanda

> Durante lo scenario dell'alluvione di maggio 2023, quali strutture sanitarie di Faenza meritano una verifica prioritaria per il possibile rischio energetico indiretto?

Risposta attesa, in forma dimostrativa: elenco delle strutture effettivamente presenti nel dataset, esposizione diretta, cabine candidate, intersezioni con i prodotti EMS, punteggi e incertezze. Non usare nomi o identificativi fittizi senza etichettarli chiaramente.

### Esempio di risposta simulata

> La RSA A, non direttamente esposta nel prodotto considerato, è associata alla Cabina A come candidata di alimentazione. La cabina interseca il poligono allagato dello scenario. La struttura merita una verifica della connessione effettiva e dell'autonomia di backup. Non è possibile stabilire dai dati disponibili se abbia subito un blackout.

## 11. Esempio di demo e simulazione interattiva

I valori seguenti sono **inventati esclusivamente per illustrare l'interfaccia**; non descrivono infrastrutture reali di Faenza e non costituiscono soglie meteorologiche validate.

| Cabina | Soglia illustrativa su 48h | Strutture associate | Costo ipotetico di intervento |
|---|---:|---|---:|
| A | 100 mm | Ospedale A, RSA A | 2 milioni € |
| B | 150 mm | RSA B, Scuola A | 3 milioni € |
| C | 70 mm | Scuola B | 1 milione € |

Con un input dimostrativo di 120 mm, le regole fittizie selezionano A e C: due cabine e tre strutture associate. Con un budget simulato di 5 milioni €, gli interventi su A e C costerebbero complessivamente 3 milioni €, coinvolgendo tre strutture. Non si può dedurre che siano realmente protette o che il guasto sia prevenuto.

Questi numeri non devono entrare nella demo con dati reali senza una chiara separazione della modalità sintetica. La versione reale deve basarsi sulle intersezioni EMS e sulle ipotesi di indisponibilità dichiarate.

## 12. Estensione: priorità di intervento con budget

**Idea:** non limitarsi a ordinare le strutture vulnerabili, ma individuare i nodi del grafo sui quali concentrare verifiche e investimenti, perché un intervento su una cabina potrebbe interessare più servizi essenziali.

> Il primo euro va dove può interrompere più catene di rischio.

- Definire interventi candidati con costi e ipotesi di efficacia esplicite.
- Calcolare il beneficio marginale come riduzione dell'indicatore di esposizione simulato, evitando doppi conteggi.
- Selezionare interventi entro il budget con algoritmo greedy beneficio marginale/costo, oppure con ottimizzazione intera (es. PuLP) per problemi piccoli.
- Distinguere controlli tecnici prioritari da lavori effettivi.
- In assenza di costi verificati, usare valori parametrici modificabili e dichiarati; eventuali riferimenti RENDIS vanno controllati rispetto al tipo di opera.
- Mostrare strutture potenzialmente beneficiarie, non persone sicuramente protette. Quest'ultima metrica richiede dati di capacità, occupazione ed efficacia.

L'interfaccia può includere un cursore di budget, per esempio 5–50 milioni di euro come scenario illustrativo, non come preventivo regionale.

## 13. Estensione futura: Minuto Zero e accessibilità dei soccorsi

L'idea originale prevede il pre-posizionamento delle squadre di soccorso, con l'obiettivo di ridurre i tempi di raggiungimento delle strutture potenzialmente coinvolte.

Usare la rete stradale OSM, punti di partenza e possibili aree di sosta, insieme a una funzione di domanda pesata per criticità. Risolvere un problema di massima copertura o p-mediana, con numero di squadre configurabile.

Le intersezioni stradali con un prodotto EMS possono motivare uno scenario di viabilità degradata, ma non dimostrano che le strade siano chiuse. Per valutazioni operative servono chiusure confermate, condizioni del traffico, percorribilità dei mezzi, risorse effettivamente disponibili e aree di sosta verificate come sicure.

Un'eventuale approssimazione tramite distanza in linea d'aria deve essere etichettata come metrica sintetica, non come tempo reale di risposta. Non proporre istruzioni di dispacciamento sulla base del solo prototipo.

Questa estensione è da rimandare per la finale: amplia notevolmente il problema e rischia di compromettere la qualità del core.

## 14. Rispetto dei quattro vincoli obbligatori della finale

| Vincolo | Implementazione | Evidenza da presentare |
|---|---|---|
| 1. Data fusion multi-sorgente | ISPRA e OSM incrociati spazialmente; ISTAT per la chiave comunale; EMS per l'evento; ERA5-Land e GSE quando disponibili | Mappa, grafo, esempio di record unificato e query che utilizza più fonti |
| 2. Tracciabilità e grounding, zero black-box | Risposte basate su output dei tool, identificativi esatti, fonti, formule, versioni, ipotesi e log | Pannello fonti, percorso del grafo e log della query |
| 3. Resilienza ai dati sporchi | Normalizzazione di formati misti, deduplicazione, geometrie e coordinate validate, gestione valori mancanti senza bloccare la pipeline | Report di ingestione e test con input incompleti o duplicati |
| 4. Architecture Decision Record e sostenibilità | Slide tecnica con motivazioni delle scelte, stime di consumo token e costo operativo per 10.000 interrogazioni/giorno, latenza media e colli di bottiglia | ADR, misure del prototipo, ipotesi di carico e formula dei costi |

Il rispetto dei vincoli non è automatico: dipende dal funzionamento reale della pipeline e dalla documentazione presentata. Il dataset B non è indispensabile per il requisito minimo di fusione; la dimensione energetica è già presente attraverso le infrastrutture elettriche OSM. Integrare GSE aggiunge valore se i dati sono utilizzabili, ma non deve mettere a rischio la consegna.

## 15. Architettura tecnica (ADR)

| Decisione | Scelta per il prototipo | Motivazione / alternativa |
|---|---|---|
| Ingestione e GIS | Python, pandas, GeoPandas, Shapely, PyProj | Ecosistema maturo per formati eterogenei e join spaziali; pre-elaborazione offline |
| Dati climatici | xarray e libreria NetCDF/GRIB compatibile | Gestione delle dimensioni temporali e spaziali |
| Grafo | NetworkX, nodi e archi salvati in formato strutturato | Rapido da sviluppare; in produzione valutare Neo4j o PostGIS secondo i carichi |
| Persistenza | GeoParquet/Parquet, JSON, GeoJSON e SQLite se utile | Semplicità, versionamento e riproducibilità; PostgreSQL/PostGIS come evoluzione |
| AI | LLM leggero con tool calling e risposte strutturate | Il backend calcola i risultati; modello locale open-weights come alternativa da benchmarkare |
| Anomaly detection | Percentili come baseline, Isolation Forest opzionale | Trasparenza, costo contenuto, assenza di etichette di blackout |
| Frontend | Streamlit + Folium/streamlit-folium | Sviluppo rapido della mappa e della chat; Leaflet/frontend dedicato in futuro |
| Ottimizzazione | Greedy o PuLP | Algoritmi economici e verificabili per scenari di budget |
| Audit | JSON Lines o database con log strutturato | Ricostruzione delle query, dei risultati e delle fonti |
| Aggiornamento | Dati pre-elaborati, cache e scenari versionati | Evitare chiamate CDS, download satellitari e join massivi a ogni richiesta |

### 15.1 Flusso di una richiesta

```text
Utente → API/UI → agente (intento + parametri)
                      ↓
              tool deterministici
                      ↓
           grafo e dati pre-elaborati
                      ↓
             risultato JSON con ID
                      ↓
       validazione, spiegazione, audit
                      ↓
            chat + evidenza sulla mappa
```

Per le richieste puramente cartografiche, utilizzare direttamente il backend senza invocare un LLM quando possibile.

### 15.2 Stima per 10.000 interrogazioni al giorno

Ipotesi illustrativa: 1.750 token di input complessivi e 250 token di output complessivi per richiesta, incluse le eventuali chiamate al modello necessarie per il tool calling. Il conteggio va misurato sommando i token di tutti i passaggi, non soltanto della risposta finale.

| Metrica | Stima |
|---|---:|
| Interrogazioni al giorno | 10.000 |
| Interrogazioni in 30 giorni | 300.000 |
| Token input al giorno | 17.500.000 |
| Token output al giorno | 2.500.000 |
| Token totali al giorno | 20.000.000 |
| Token totali in 30 giorni | 600.000.000 |
| Carico medio teorico | circa 0,116 richieste/s |

Se `p_in` e `p_out` sono i prezzi del modello per milione di token, espressi nella stessa valuta:

```text
Costo LLM giornaliero = 17,5 × p_in + 2,5 × p_out
Costo LLM mensile (30 giorni) = 525 × p_in + 75 × p_out
Costo totale = costo LLM + hosting + storage + aggiornamenti + monitoraggio
```

Esempio puramente parametrico, non listino di un fornitore: con 0,20 €/milione di token input e 0,80 €/milione di token output, il costo LLM sarebbe 5,50 €/giorno, pari a 165 €/30 giorni, esclusi tutti gli altri costi. Per la slide finale sostituire i prezzi con il listino effettivo del modello scelto e le quantità con le misure del prototipo.

### 15.3 Latenza e colli di bottiglia

- Latenza media, mediana e p95 da misurare end-to-end con richieste rappresentative.
- Separare tempo di accesso al grafo, esecuzione dei tool e generazione LLM.
- Misurare richieste a cache fredda e a cache calda, e simulare picchi di concorrenza oltre la media giornaliera.
- Colli di bottiglia previsti: inferenza LLM, rendering di geometrie grandi, download/elaborazione dei dati e join spaziali durante gli aggiornamenti.
- Riduzioni: cache con chiave comprendente versione dati e scenario, semplificazione delle geometrie di sola visualizzazione, query limitate ai record pertinenti, modello piccolo e risposte senza LLM quando possibile.

Non sono stati effettuati benchmark: nessun valore di latenza effettivo è dichiarato in questo documento. La slide finale deve includere almeno una misura media e una stima operativa motivata.

## 16. Grounding, audit e formato di scambio

Per ogni fonte registrare nome del dataset, versione/data, URL o percorso di origine, identificativi nativi, copertura e trasformazioni effettuate. Se una fonte non ha ID stabili, assegnare un identificativo interno riproducibile e conservare il riferimento al record originale.

Esempio di JSON dimostrativo (ID e valori fittizi, non dati reali):

```json
{
  "scenario_id": "demo_2023",
  "structure_id": "example_structure_A",
  "direct_exposure": "not_detected_within_coverage",
  "candidate_supply": [
    {
      "cabin_id": "example_cabin_A",
      "method": "proximity_heuristic",
      "verified": false,
      "relative_weight": 1.0
    }
  ],
  "assumed_cabin_unavailability": true,
  "indirect_exposure_index": 1.0,
  "criticality_weight": 0.9,
  "priority_index": 90,
  "score_version": "v1",
  "sources": [
    {"dataset": "OSM", "record_id": "example_osm_id"},
    {"dataset": "ISPRA", "record_id": "example_polygon_id"},
    {"dataset": "Copernicus EMS", "activation": "EMSR664", "product_id": "example_product_id"}
  ],
  "limitations": ["Electrical dependency not verified", "Outage not observed"]
}
```

Il log deve includere timestamp, identificativo query, domanda, tool invocati, parametri, versione del grafo, ID dei record restituiti, scenario, risultato, formula, risposta e metriche di latenza/token. Applicare una politica di minimizzazione e conservazione dei dati; non acquisire dati personali di pazienti o residenti.

## 17. Validazione e test

La validazione va separata per componente. Un buon risultato sulla mappa di esposizione non dimostra l'affidabilità della simulazione elettrica.

| Componente | Test proposto | Limite |
|---|---|---|
| Data fusion | Verifica manuale di un campione di join e coordinate; confronto conteggi e copertura | Dipende dalla qualità delle sorgenti |
| Esposizione diretta | Intersezioni con prodotti EMS e controllo visivo di un campione | EMS descrive l'allagamento mappato, non il danno elettrico |
| Climate Intelligence | Baseline pre-2023 e verifica di anomalie nel periodo dell'evento | Non misura la probabilità di blackout |
| Modello climatico di esposizione, se sviluppato | Confronto con prodotti EMS tenuti fuori dalla costruzione delle regole, su copertura e date coerenti | Se EMS è già l'input dello scenario, il confronto con lo stesso prodotto non è validazione indipendente |
| Grafo elettrico | Sensibilità a numero di candidate, distanze e metodi di assegnazione; eventuale confronto con dati verificati | Senza topologia reale, non è validabile come rete effettiva |
| Ranking | Sensibilità dei risultati a pesi e ipotesi; assenza di doppi conteggi | Priorità euristica, non stima certificata |
| Grounding | Test di risposte con fonti mancanti, ID errati e richieste fuori perimetro | Il prompt da solo non garantisce assenza di allucinazioni |
| Robustezza | Test con CSV malformati, null, duplicati, geometrie invalide, coordinate e unità errate | Documentare scarti e perdita di copertura |
| Prestazioni | Misure di latenza, token, throughput e concorrenza | Necessarie prima della stima definitiva dei costi |

Metriche candidate: percentuale di record validi, quota di strutture con collegamenti candidati, quota di risposte con riferimenti verificabili, concordanza di ranking tra scenari, latenza media/p95. Se viene costruito un modello separato di esposizione alluvionale, si possono valutare precisione/recall o IoU su dati EMS indipendenti e confrontabili. Nessuna metrica di accuratezza dei blackout va dichiarata senza uno storico verificato dei guasti.

## 18. Criticità dell'idea e correzioni rispetto alla versione originale

| Criticità | Conseguenza | Soluzione proposta |
|---|---|---|
| Cabina più vicina non equivale a cabina di alimentazione | Rischio di rappresentare come reale una dipendenza inventata | Più candidate, archi tratteggiati, metodo e analisi di sensibilità |
| Fotovoltaico o CER vicini non garantiscono funzionamento in isola | Falsa rassicurazione | Risorse potenziali da verificare, senza sconto automatico nel punteggio |
| Classi ISPRA non sono intensità di evento | Cursore P2–P4 fisicamente fuorviante | Snapshot EMS e what-if espliciti, classi distinte per fenomeno |
| ERA5-Land è a risoluzione areale | Falsa precisione alla scala della cabina | Usare dati climatici come contesto e indicatori aggregati |
| EMS documenta l'estensione mappata, non i guasti | Non consente di confermare blackout | Esposizione osservata distinta dall'indisponibilità simulata |
| Assenza di ground truth elettrica | Impossibile validare la previsione dei guasti | Screening, scenari e analisi di sensibilità; non predizione certificata |
| Generator set e ridondanza non noti | Non si conosce la continuità effettiva del servizio | Indicare autonomia e backup come dati da verificare |
| Strada in area pericolosa non equivale a strada chiusa | Stime di percorso non affidabili | Chiusure confermate o scenari dichiarati; rinviare routing operativo |
| Dati su persone presenti e costi non disponibili | Contatori e budget potenzialmente fuorvianti | Strutture potenzialmente beneficiarie e costi parametrici |
| OSM e prodotti storici possono essere disallineati nel tempo | Ricostruzione storica non fedele | Versionare le fonti e dichiarare se si applica un evento storico alla rete attuale |
| Troppe funzionalità in poche ore | Rischio di una demo incompleta | Perimetro ristretto, core funzionante e taglio delle estensioni |

**La criticità principale rimane la topologia elettrica non verificata. Copernicus migliora l'evidenza relativa all'evento climatico, ma non risolve tale lacuna.**

## 19. MVP e roadmap della giornata

### Priorità 1 — Core obbligatorio

- Ingestione e fusione di ISPRA, OSM e ISTAT nell'area di Faenza.
- Integrazione Copernicus EMSR664 con almeno un prodotto coerente con l'area scelta.
- Grafo delle dipendenze elettriche candidate e analisi dell'esposizione diretta/indiretta.
- Ranking trasparente delle priorità di controllo.
- Dashboard con mappa, scenario storico e simulazione what-if.
- Agente AI con almeno i tool `structures_at_risk`, `explain_chain` e `simulate_outage`, o equivalenti.
- Pannello fonti, report di qualità, log e slide ADR con stime e misure.

### Priorità 2 — Valore aggiunto

- ERA5-Land e baseline climatica; eventuale Isolation Forest se implementabile e verificabile.
- Risorse GSE a scala coerente con i dati disponibili.
- Interventi con budget e costi parametrici.

### Priorità 3 — Evoluzioni da rimandare

- Pre-posizionamento delle squadre e routing stradale avanzato.
- Previsioni operative in tempo reale con EFAS o altre fonti.
- Proiezioni climatiche di lungo termine.
- Elaborazione di immagini Sentinel grezze.
- Simulazione fisica e topologica della rete elettrica con dati del distributore.

### Divisione del lavoro (ipotesi: tre persone)

| Ruolo | Compiti | Output |
|---|---|---|
| Dati e grafo | Estrazione, normalizzazione, join, integrazione EMS, ranking | `nodes.parquet`, `edges.parquet`, `structures.geojson`, `ingestion_report.json` |
| App | Mappa, livelli, selettori, filtri, visualizzazione fonti e scenari | Dashboard funzionante |
| Agente, test e pitch | Tool calling, audit, costi, test delle risposte e slide | Agente funzionante, log, ADR, pitch |

Se è disponibile una quarta persona, assegnare l'acquisizione ERA5-Land e la baseline climatica. Altrimenti trattarla come estensione dopo aver messo in sicurezza il core.

### Checkpoint indicativi (orari ripresi dall'idea originale)

| Ora | Traguardo |
|---|---|
| 09:50 | Avvio e definizione del perimetro, accesso alle fonti |
| 10:15 | Schema di scambio concordato; UI con dati sintetici dichiarati |
| 11:30 | Decisione su ERA5-Land in base alla disponibilità e qualità dei dati |
| 12:00 | Join geospaziali, grafo e primo scenario sulla mappa |
| 13:30 | Chat collegata, fonti visibili, verifica end-to-end; tagliare le estensioni instabili |
| 15:00 | Feature freeze: test, correzioni, benchmark e slide |
| 15:45 | Prove complete del pitch |
| 16:30 | Consegna |

### Fallback

Se ERA5-Land non è disponibile o non è interpretabile nei tempi, mantenere il replay EMS senza dichiarare il modulo climatico ML implementato. Se manca un prodotto EMS utilizzabile, il prototipo può ripiegare su ISPRA/OSM e scenari manuali, ma non potrà presentare il replay Copernicus come realizzato. Se manca la topologia elettrica, mantenere esplicite le dipendenze candidate. Se GSE è troppo aggregato, mostrarlo come contesto comunale o eliminarlo dall'MVP.

## 20. Struttura suggerita del repository

```text
EffettoDominoEma/
├── README.md
├── requirements.txt
├── app.py
├── config/
│   ├── datasets.yaml
│   ├── scenarios.yaml
│   └── scoring.yaml
├── data/
│   ├── raw/
│   └── processed/
├── src/
│   ├── ingest.py
│   ├── spatial.py
│   ├── climate.py
│   ├── graph.py
│   ├── scenario.py
│   ├── ranking.py
│   ├── agent.py
│   └── audit.py
├── tests/
├── reports/
│   ├── ingestion_report.json
│   ├── benchmark.json
│   └── adr.md
└── demo/
    └── synthetic_data.json
```

Struttura indicativa, non codice già sviluppato. Conservare segreti e chiavi API fuori dal repository, ad esempio in variabili d'ambiente. Documentare versioni delle dipendenze, licenze e passaggi per riprodurre la demo.

## 21. Demo e pitch (3 minuti)

| Durata | Sequenza |
|---|---|
| 30 s | Racconto della RSA non allagata e della vulnerabilità elettrica indiretta |
| 30 s | Mostrare lo scenario EMS del maggio 2023 con le aree allagate realmente mappate |
| 40 s | Interrogare l'agente e mostrare le catene cabina–struttura, le priorità e le fonti |
| 20 s | Clic su una struttura, distinguere esposizione osservata e dipendenza stimata |
| 40 s | Mostrare fusione dati, qualità, architettura, costi, latenza e rispetto dei vincoli |
| 20 s | Dichiarare limiti, utilità per gli enti e possibilità di evoluzione con dati verificati |

### Testo di presentazione

> Nel maggio 2023 l'Emilia-Romagna è stata colpita da alluvioni devastanti. Ma le conseguenze di un'alluvione non si fermano ai confini dell'area allagata.
>
> Un ospedale o una RSA possono non essere direttamente coinvolti e subire comunque conseguenze da un'interruzione energetica.
>
> DOMINO AI integra dati europei Copernicus, dati territoriali ISPRA e informazioni sulle infrastrutture per ricostruire scenari di esposizione, simulare possibili effetti a cascata e supportare la pianificazione delle verifiche e degli interventi.
>
> Non promettiamo di prevedere blackout senza dati sui guasti: rendiamo visibile una vulnerabilità potenziale, spieghiamo da quali informazioni deriva e individuiamo dove approfondire prima.
>
> **Non mappiamo il rischio. Mappiamo il suo effetto domino.**

### Slide suggerite

1. Problema e impatto umano.
2. Emilia-Romagna, caso studio del 2023 e dataset effettivamente utilizzati.
3. Data fusion, grafo e distinzione fra osservazioni e ipotesi.
4. Demo del prodotto e grounding.
5. Qualità dei dati, validazione parziale e limiti.
6. ADR, costi, latenza, scalabilità e conclusione.

## 22. Domande probabili della giuria

**Come sapete che l'ospedale dipende da quella cabina?**  
Non lo sappiamo con certezza. Usiamo collegamenti candidati con regole trasparenti e mostriamo come cambiano i risultati al variare delle ipotesi. La validazione richiederebbe dati del distributore.

**Qual è il contributo reale di Copernicus?**  
Le mappe EMS permettono di utilizzare un evento storico documentato per individuare l'esposizione, non soltanto la pericolosità statica. ERA5-Land, se integrato, fornisce contesto meteorologico e anomalie temporali.

**Il vostro sistema prevede i blackout?**  
No. Simula le possibili conseguenze dell'indisponibilità di cabine esposte e aiuta a identificare le verifiche prioritarie.

**Gli ospedali non hanno già generatori?**  
Possono disporre di alimentazioni di emergenza e ridondanza. Per valutare la continuità reale servono informazioni su autonomia, carichi, connessioni e manutenzione che non sono garantite dai dataset aperti.

**Perché usate AI anziché una semplice mappa GIS?**  
L'agente rende interrogabile una fusione di dati e un modello di dipendenze non banale, richiama calcoli strutturati e produce spiegazioni con fonti verificabili. Se implementato, il modulo climatico aggiunge rilevamento di anomalie sullo storico.

**Come gestite i dati mancanti?**  
Li identifichiamo come sconosciuti, manteniamo i record utilizzabili, isoliamo gli errori e registriamo nel report ciò che è stato escluso. Non li interpretiamo automaticamente come assenza di rischio.

**Quanto costa a regime?**  
Il carico pesante è precalcolato. Il costo LLM dipende dai token effettivamente misurati e dal listino scelto; la slide ADR riporta la proiezione a 10.000 richieste al giorno con costi infrastrutturali e latenza.

**Come validate il risultato?**  
Verifichiamo join, intersezioni e grounding, valutiamo le anomalie climatiche rispetto allo storico e analizziamo la sensibilità del grafo. Non confondiamo questa validazione parziale con una validazione dei blackout.

**Un impianto GSE vicino può alimentare una RSA?**  
Non necessariamente. La vicinanza identifica una risorsa da approfondire; servono connessione, capacità, funzionamento in isola e autorizzazioni adeguate.

## 23. Valutazione critica finale

L'unione è più convincente perché combina una domanda concreta sulle dipendenze energetiche con un caso climatico documentato. Non è automaticamente più facile da realizzare.

Valutazione qualitativa della proposta emersa nella discussione, non punteggio della giuria né risultato sperimentale:

| Criterio | ClimateGrid AI | Effetto Domino originale | DOMINO AI integrato |
|---|---:|---:|---:|
| Originalità | 7/10 | 9/10 | 10/10 |
| Coerenza con la traccia | 9/10 | 9/10 | 10/10 |
| Validabilità scientifica parziale | 6/10 | 5/10 | 8/10 |
| Impatto del pitch | 7/10 | 9/10 | 10/10 |
| Fattibilità in poche ore | 8/10 | 7/10 | 7/10 |
| Potenziale di evoluzione | 8/10 | 9/10 | 10/10 |

La valutazione di validabilità riguarda soprattutto le componenti territoriali e climatiche; la dipendenza elettrica resta non verificata. I punteggi sono soggettivi e servono soltanto a discutere le priorità progettuali.

**Scelta consigliata:** realizzare prima un sistema ristretto a Faenza che integra ISPRA, OSM/ISTAT e Copernicus EMS, mostra il grafo delle dipendenze ipotizzate e permette interrogazioni verificabili. Aggiungere ERA5-Land, GSE e il modulo budget solo se il core è stabile. Il progetto deve essere forte per qualità del dato e chiarezza della dimostrazione, non per numero di layer.

## 24. Fonti e stato del documento

Materiali di partenza:

- `Traccia finale Campionato Universitario AI - DEF.pdf` — vincoli, dataset e obiettivo ufficiale della sfida.
- `Effetto Domino – Idea per la finale AI2B.md` — idea originale, grafo, funzionalità, piano della giornata.
- Discussione progettuale su ClimateGrid AI e DOMINO AI — integrazione Copernicus, correzioni metodologiche e perimetro MVP.

I riferimenti esterni ai portali e prodotti sono elencati nella sezione 4. Durante il pitch elencare esplicitamente **solo i dataset effettivamente utilizzati**, distinguendoli da quelli proposti per sviluppi futuri, e indicare versioni, prodotti, date, licenze e trasformazioni.

Il documento è una specifica progettuale consolidata, non un report di un prototipo già implementato. Dataset, disponibilità dei prodotti per le singole AOI, schema dei file, tempi di esecuzione, costi e accuratezza devono essere verificati durante l'implementazione. Le formule, i pesi, l'architettura e le priorità sono proposte tecniche, non requisiti aggiuntivi imposti dalla traccia. Gli esempi sintetici sono dichiarati come tali.
