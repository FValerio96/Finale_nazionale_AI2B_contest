# Effetto Domino – Idea per la finale AI2B

Dec 3, 2026 · @Flavio

## L'idea in breve

Effetto Domino mostra quali ospedali, scuole e RSA dell'Emilia-Romagna rischiano di restare senza corrente per una frana o un'alluvione che li colpisce solo indirettamente, cioè attraverso la cabina elettrica da cui dipendono.

**Il problema.** Le mappe di rischio guardano cosa sta *dentro* una zona di pericolo. Ma un ospedale in zona sicura può spegnersi se la sua cabina elettrica sta in zona P3/P4. Questi effetti a catena oggi non li vede nessuno.

**La persona.** Una signora di 88 anni in RSA, con l'ossigeno, non sa cos'è una frana. Ma se la frana colpisce la cabina sbagliata, resta al buio e non può scendere le scale.

**La frase da ripetere alla giuria:** "Non mappiamo il rischio, mappiamo il contagio del rischio."

**Cosa produce:** una mappa dell'Emilia-Romagna con le catene zona di rischio → cabina → struttura, una classifica delle strutture vulnerabili per contagio, e un chatbot che risponde citando sempre le fonti (es. "Se piove forte a Faenza, quali ospedali rischiano il blackout e dove mando prima i generatori?").

**Perché è diversa dagli altri team:** la traccia suggerisce di dare priorità a scuole e ospedali *in* zona di rischio, e molti faranno quello. Noi aggiungiamo la dipendenza energetica, che collega naturalmente tutti e tre i dataset.

## Come funziona: dati e pipeline

Usiamo tutti e tre i dataset della traccia, limitati all'Emilia-Romagna, e li fondiamo in un unico grafo delle dipendenze.

**Perché l'Emilia-Romagna.** Per ISPRA è tra le regioni con più popolazione a rischio frane e alluvioni, e tutti i suoi comuni hanno aree a pericolosità P3-P4. Ha abbastanza ospedali e cabine perché il domino sia visibile, e l'alluvione di maggio 2023 dà al pitch un riferimento che tutti ricordano.

| Dataset | Cosa ci prendiamo | Ruolo nel grafo |
| --- | --- | --- |
| A – ISPRA IdroGEO | Zone di pericolosità frana/alluvione P1–P4, popolazione ed edifici esposti per comune | Nodi "zona di rischio", con livello e codice ISTAT |
| C – OSM / ISTAT | Cabine elettriche, ospedali, scuole, RSA, nodi logistici, confini comunali | Nodi "cabina" e "struttura sensibile" con coordinate |
| B – GSE (+ ARERA facoltativo) | Impianti rinnovabili e comunità energetiche per comune | Nodi "isola energetica" di soccorso |

**Pipeline, in ordine:**

1. **Ingestione robusta.** Lettura di CSV e GeoJSON, normalizzazione dei codici ISTAT (zeri iniziali, stringhe), coordinate convertite in un unico sistema (EPSG:4326), record senza geometria scartati e loggati.
2. **De-duplicazione.** Punti OSM dello stesso tipo a meno di \~50 m uniti in uno solo, tenendo traccia degli ID originali.
3. **Join spaziale.** Ogni cabina e ogni struttura riceve il livello di pericolosità della zona ISPRA in cui cade (`geopandas.sjoin`).
4. **Dipendenza stimata.** Ogni struttura viene collegata alla cabina più vicina nello stesso comune (`sjoin_nearest`). Arco: *struttura dipende da cabina*, con la distanza.
5. **Isole energetiche.** Ogni struttura viene collegata all'impianto GSE o alla comunità energetica più vicina, tramite codice ISTAT e distanza.
6. **Grafo.** Tutto in `networkx`: nodi = zone, cabine, strutture, impianti; archi = "sta in", "dipende da", "può essere alimentata da".
7. **Punteggio di contagio.** Per ogni struttura: livello di rischio della sua cabina × criticità della struttura (ospedale > RSA > scuola), al netto della vicinanza di un'isola energetica.

**Limite da dichiarare noi alla giuria:** OSM non contiene i collegamenti reali della rete elettrica, quindi la dipendenza cabina → struttura è una stima di prossimità. Con i dati del distributore (e-distribuzione) il grafo diventerebbe esatto.

## Strutture sensibili: perché contano e come pesano

Ospedali, scuole e RSA sono i punti dove il blackout fa danni alle persone, ma non nello stesso modo.

| Struttura | Tag OSM | Cosa succede senza corrente | Peso di criticità (proposta) |
| --- | --- | --- | --- |
| Ospedale | `amenity=hospital`, `amenity=clinic` | Ha di norma gruppi elettrogeni, ma durano ore e vanno riforniti. Se anche le strade sono allagate, il carburante non arriva: doppio domino | 1,0 |
| RSA | `amenity=nursing_home`, `social_facility=nursing_home` | Anziani non autosufficienti, ossigeno, ascensori e riscaldamento elettrici; spesso meno autonomia energetica; evacuazione lenta | 0,9 |
| Scuola | `amenity=school`, `amenity=kindergarten` | Centinaia di bambini da gestire in allerta; molte scuole sono aree di accoglienza nei piani di Protezione Civile | 0,6 |

**Punteggio di contagio** per ogni struttura: pericolosità della cabina (P1–P4) × criticità × persone presenti, ridotto se c'è un'isola energetica GSE vicina, aumentato se le strade d'accesso cadono in zona allagabile.

**I pesi sono una scelta di progetto**, modificabile dall'ente: "i pesi li decide la Regione, il sistema li rende trasparenti".

**Dati sporchi:** in OSM le RSA sono etichettate in modo poco uniforme. È un buon esempio da mostrare per il vincolo 3.

**Obiezione probabile della giuria:** "gli ospedali hanno i generatori". Risposta: sì, per qualche ora; il nostro sistema guarda proprio quando la durata del blackout e le strade chiuse superano quell'autonomia.

## Il prodotto: mappa e chatbot collegati

Una sola schermata: mappa dell'Emilia-Romagna a sinistra (70%), chat a destra (30%) con sotto un riquadro "Fonti" sempre visibile. Chat e mappa si comandano a vicenda.

**Livelli della mappa**

- Zone ISPRA P3/P4: poligoni semitrasparenti arancioni e rossi.
- Cabine elettriche: icona a fulmine, rossa se in zona di rischio.
- Ospedali, scuole, RSA: colore in base al punteggio di contagio.
- Linee tratteggiate cabina → struttura: l'effetto domino reso visibile.
- Impianti GSE e comunità energetiche: in verde, come isole energetiche.

**Il cursore "intensità dell'evento" (P2 → P3 → P4).** Muovendolo, le zone si accendono, le cabine colpite diventano rosse e le strutture collegate si spengono una dopo l'altra. È il momento chiave della demo.

Le classi P1–P4 sono dati ISPRA reali e statici; la regola "evento di intensità X → si attivano le zone da P-qualcosa in su" è invece un'ipotesi di scenario. La presentiamo come "scenario simulato", oppure la ancoriamo alla pioggia reale con il layer clima.

**Dalla chat alla mappa.** "Quali ospedali di Faenza rischiano il blackout?" → la risposta evidenzia ospedali e catene sulla mappa e il riquadro Fonti mostra gli ID ISPRA e OSM usati.

**Dalla mappa alla chat.** Clic su un ospedale → la chat spiega la sua catena: "Dipende dalla cabina X, che è in zona P3 (poligono ISPRA Y). L'impianto fotovoltaico più vicino è a 2,1 km."

**Agente.** Un LLM con 3 tool, ognuno restituisce JSON con gli ID:

- `structures_at_risk(comune, livello)` – classifica delle strutture vulnerabili.
- `explain_chain(id_struttura)` – percorso completo zona → cabina → struttura.
- `nearest_energy_island(id_struttura)` – impianto o comunità energetica più vicina.

Il frontend usa gli ID per evidenziare la mappa; l'LLM li usa per scrivere la risposta e citarli.

## Secondo layer: soccorsi pre-posizionati ("Minuto zero")

Quando scatta l'allerta, il sistema indica dove spostare in anticipo pattuglie, Vigili del Fuoco e ambulanze, invece di lasciarli in caserma, e mostra quanti minuti si guadagnano per raggiungere le strutture a rischio.

**Dati.** Restiamo nel Dataset C: da OSM prendiamo caserme e stazioni (`amenity=police`, `amenity=fire_station`, `emergency=ambulance_station`) e la rete stradale.

**Come funziona:**

1. **Domanda.** Lo scenario del cursore (P2 → P4) produce l'elenco di strutture colpite direttamente o per contagio, pesate con il punteggio di contagio e la popolazione esposta.
2. **Offerta.** Le unità disponibili sono le caserme e le stazioni della provincia, con un numero k di squadre impostabile.
3. **Ottimizzazione.** Un problema di localizzazione (massima copertura o p-median, con PuLP o un algoritmo greedy) sceglie k punti di sosta che minimizzano il tempo medio pesato verso le strutture a rischio.
4. **Tempi di percorrenza.** Sulla rete stradale OSM (`osmnx`), escludendo le strade che cadono in zona P3/P4 perché potrebbero essere allagate: è un secondo effetto domino. Se manca tempo: distanza in linea d'aria × 1,4 a velocità media fissa, dichiarata come approssimazione.
5. **Metrica.** Tempo medio di arrivo dalla caserma contro tempo dal punto di sosta: la differenza è il contatore "minuti risparmiati".

**Sulla mappa:** icone delle caserme, frecce verso i punti di sosta, il contatore dei minuti. **In chat:** un quarto tool, `preposition_units(scenario, k)`, che restituisce caserme, punti di sosta, ID delle strutture coperte e minuti risparmiati.

**In demo:** dopo il clic sull'ospedale, si attiva il layer e le unità escono dalle caserme verso i punti di sosta mentre sale il contatore.

**Come presentarlo:** prevediamo dove servirà soccorso in base al rischio fisico del territorio, senza dati sulla criminalità né sulle persone. In un'alluvione i protagonisti sono Vigili del Fuoco, Protezione Civile e 118; le forze dell'ordine servono per evacuazioni e viabilità.

**Chi lo fa:** il ruolo Dati calcola l'ottimizzazione, l'App disegna frecce e contatore, l'Agente aggiunge il tool. Se alle 13:30 non è pronto, si tiene la versione greedy in linea d'aria.

## Terzo layer: priorità di intervento con budget limitato

La Regione ha un budget limitato: il sistema indica quali controlli e quali lavori fare per primi per proteggere più persone in strutture sensibili. È la parte di prevenzione, mentre il pre-posizionamento è la risposta all'emergenza.

**Cosa ci distingue:** non mettiamo in fila le strutture una per una, ottimizziamo i nodi del grafo. A volte mettere in sicurezza una cabina protegge un ospedale, due RSA e tre scuole insieme. Frase per il pitch: "Il primo euro va dove spegne più domino."

**Come funziona:**

1. **Punteggio di urgenza** per ogni nodo (struttura, cabina, strada d'accesso): quanto rischio di contagio si elimina mettendolo in sicurezza, cioè la somma dei punteggi delle strutture che ne dipendono.
2. **Controlli** (costo basso): lista ordinata di tutti i nodi sopra una soglia di urgenza.
3. **Lavori** (costo alto): scelta dei nodi che massimizzano il rischio eliminato entro il budget, con un greedy rischio/costo (problema dello zaino).
4. **Costi:** stime medie per tipo di intervento dal Repertorio RENDIS di ISPRA; in alternativa classi di costo parametriche dichiarate come ipotesi.

**In demo:** un cursore "budget regionale" da 5 a 50 milioni di euro; la mappa evidenzia gli interventi scelti e un contatore mostra le persone protette. In chat: "Con 10 milioni, cosa faccio prima e perché?", con le fonti per ogni voce. Nuovo tool: `prioritize_interventions(budget)`.

**Limite da dichiarare:** ISPRA descrive la pericolosità della zona, non lo stato dell'edificio. Per questo il primo livello si chiama "priorità di controllo", non "edifici pericolosi".

## Layer clima: dati Copernicus (facoltativo)

I dati climatici trasformano il cursore da scenario simulato a evento misurato, e coprono la parola "Clima" nel titolo della traccia.

1. **Rivedere l'alluvione di maggio 2023 (priorità):** precipitazioni ERA5-Land dal Climate Data Store sull'Emilia-Romagna. La pioggia si accumula ora per ora; dove supera una soglia, le zone P3/P4 sottostanti si attivano e il domino parte. Non diciamo che il modello "avrebbe previsto" blackout reali: non abbiamo dati sui guasti.
2. **Proiezioni (se avanza tempo):** un indicatore di aumento delle piogge estreme come moltiplicatore del punteggio di urgenza nel terzo layer: "investiamo dove il rischio crescerà".
3. **Scartato:** umidità del suolo ESA CCI, risoluzione di circa 25 km troppo grossolana per ragionare cabina per cabina.

**Pratica:** account CDS e chiave API; richiesta limitata a un riquadro sull'Emilia-Romagna, poche variabili, NetCDF, da lanciare subito perché le richieste vanno in coda. Lettura con `xarray`, aggregazione per comune. Una persona dedicata, non il ruolo Dati.

**Tracciabilità:** ogni risposta cita cella, variabile e data (es. "ERA5-Land, cella X, pioggia del 16/05/2023").

**Fallback:** se alle 11:30 i dati non sono arrivati o non sono puliti, si abbandona il layer e resta il cursore simulato.

## Come rispettiamo i 4 vincoli

| Vincolo della traccia | Come lo soddisfiamo | Cosa mostriamo in demo |
| --- | --- | --- |
| 1. Data fusion multi-sorgente | Tre dataset uniti per join spaziale (poligoni ISPRA × punti OSM), prossimità (struttura → cabina) e codice ISTAT (GSE) | La slide con il grafo e la mappa con tutti i livelli insieme |
| 2. Tracciabilità, zero black-box | L'LLM non inventa: scrive solo a partire dal JSON dei tool. Ogni risposta cita gli ID (poligono ISPRA, nodo OSM, impianto GSE) e ogni query viene salvata in un log | Il riquadro "Fonti" sotto la chat e il file di log |
| 3. Resilienza ai dati sporchi | Codici ISTAT normalizzati, coordinate validate, duplicati OSM uniti per distanza, valori mancanti marcati "non noto" senza fermare la pipeline | Un report di ingestione: righe lette, scartate, unite, con il motivo |
| 4. ADR e sostenibilità | Grafo calcolato una volta, query deterministiche economiche, LLM solo per la spiegazione finale | La slide ADR con stima costi per 10.000 query/giorno (sezione successiva) |

## Architettura (ADR) e costi

La scelta di fondo: il lavoro pesante lo fa il grafo, che è deterministico ed economico; l'LLM interviene solo alla fine per spiegare. Così i costi e la latenza restano bassi e le risposte restano tracciabili.

| Decisione | Scelta | Perché |
| --- | --- | --- |
| Dati geografici | `geopandas`, join spaziali calcolati una volta all'avvio | Il join è l'operazione più lenta: non va ripetuta a ogni domanda |
| Grafo | `networkx` in memoria (in produzione: Neo4j o PostGIS) | Per una regione sta in memoria; i percorsi sono la base della tracciabilità |
| LLM | Modello via API con tool calling (alternativa: open-weights locale) | Tool calling affidabile in poche ore; il locale è l'opzione per privacy e costi fissi |
| Frontend | Streamlit con `folium` (o Leaflet se c'è tempo) | Mappa e chat in due colonne in meno di un'ora |
| Log | Ogni query salvata con domanda, tool chiamati, ID restituiti, risposta | Vincolo 2 e audit |

**Stima per 10.000 query al giorno** (da rifinire con le misure reali del prototipo):

- Token per query: circa 800 di prompt e schemi dei tool + 600 di risultati dei tool + 250 di risposta ≈ 2.000.
- Totale: 10.000 × 2.000 ≈ 20 milioni di token al giorno. Costo giornaliero = token in input × prezzo input + token in output × prezzo output del modello scelto: calcoliamolo con il listino del modello che usiamo.
- Latenza: la query sul grafo è trascurabile; il tempo è quasi tutto nella generazione dell'LLM. Va misurata sul prototipo e riportata come media.
- Colli di bottiglia: generazione LLM e, al primo avvio, il join spaziale.
- Riduzioni: cache delle domande frequenti (es. "ospedali a rischio a Bari"), modello piccolo per le risposte standard, risposte senza LLM per le richieste solo-mappa.

## Demo e pitch (3 minuti)

1. **Il racconto (30 s).** La signora in RSA e la frana che non la tocca, ma tocca la sua cabina. "Non mappiamo il rischio, mappiamo il contagio del rischio."
2. **Il cursore (30 s).** Da P2 a P4: le zone si accendono, le cabine diventano rosse, le strutture si spengono come tessere di domino.
3. **La chat (40 s).** "Se domani piove forte a Faenza, quali ospedali rischiano il blackout e dove mando prima i generatori?" La mappa si evidenzia e compaiono le fonti.
4. **Il clic (20 s).** Clic su un ospedale: la chat spiega la catena con gli ID e indica l'isola energetica più vicina.
5. **Il dietro le quinte (40 s).** Slide del grafo e dei 3 dataset, report sui dati sporchi, slide ADR con i costi.
6. **Chiusura (20 s).** Il limite dichiarato (dipendenza stimata da OSM) e cosa diventa con i dati del distributore: uno strumento per Protezione Civile e Regione.

**Elenco dei dataset da mostrare** (obbligatorio): ISPRA IdroGEO, OSM/Geofabrik (strutture, cabine, caserme, strade), confini ISTAT, GSE, Repertorio RENDIS ISPRA, Copernicus ERA5-Land (se usato).

**Domande probabili della giuria:** come validate la dipendenza cabina → struttura? Quanto costa a regime? Cosa succede con un dato mancante? Prepariamo una risposta di una frase per ciascuna.

## Divisione del lavoro e piano della giornata

Tre ruoli che lavorano in parallelo dal primo minuto; il punto d'incontro è il file del grafo (es. `graph.pkl` + `structures.geojson`) con un formato concordato subito.

| Ruolo | Responsabilità | Consegna |
| --- | --- | --- |
| Dati | Ingestione, pulizia, join spaziali, grafo, punteggio di contagio, report di ingestione | `graph.pkl`, `structures.geojson`, `ingestion_report.json` |
| App | Streamlit con mappa a livelli, cursore P2→P4, evidenziazione per ID, clic sulle strutture | App che gira con dati finti, poi con quelli veri |
| Agente e pitch | I 3 tool, prompt con citazione obbligatoria delle fonti, log, slide (racconto, grafo, ADR e costi) | Chat funzionante + 6 slide |

**Checkpoint** (assumendo gli orari delle tappe: inizio 9:50, consegna 16:30):

- [ ] 10:15 – Formato dei dati concordato; l'App parte con dati finti nello stesso formato.
- [ ] 12:00 – Grafo dell'Emilia-Romagna pronto; mappa con tutti i livelli.
- [ ] 13:30 – Chat collegata alla mappa con fonti visibili.
- [ ] 15:00 – Stop alle funzionalità: solo correzioni e prove della demo.
- [ ] 15:45 – Due prove complete del pitch a cronometro.
- [ ] 16:30 – Consegna.

**Regola d'oro:** se alle 13:30 qualcosa non funziona, si taglia (es. le isole energetiche GSE diventano solo un livello sulla mappa) invece di rischiare la demo.

**Ordine di costruzione** (si passa al successivo solo quando il precedente funziona):

1. Grafo e punteggio di contagio, con mappa e chat: obbligatori.
2. Priorità di intervento con budget: costa poco, riusa il punteggio.
3. Pre-posizionamento dei soccorsi, in versione semplice (linea d'aria).
4. Layer clima con ERA5-Land, se i dati arrivano entro le 11:30.
5. Routing stradale vero e proiezioni climatiche, solo se avanza tempo.
