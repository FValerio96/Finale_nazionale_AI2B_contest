# Decisioni architetturali di DOMINO AI

## Elaborazione regionale prima delle interrogazioni

Python, GeoPandas e PyOsmium preparano un GeoPackage dai confini ISTAT 2024, gli indicatori comunali IdroGEO, uno snapshot OpenStreetMap e i prodotti EMSR659 ed EMSR664. Un indice spaziale calcola le intersezioni fuori dal ciclo della dashboard. Le geometrie usate nei calcoli mantengono il dettaglio delle fonti. La mappa usa copie semplificate. Il report registra le impronte dei file, i prodotti e i conteggi prima che gli output alimentino il grafo.

IdroGEO descrive il contesto alla scala comunale. Nel replay il risultato diretto è un’intersezione con l’area allagata mappata, assenza di intersezione nell’area valutabile oppure copertura insufficiente. La copertura è calcolata per immagine post-evento, sottraendo le zone segnalate come non analizzate. Comparare la geometria intera di una struttura anche con la copertura evita di trattare una struttura parzialmente osservata come un caso negativo.

## Grafo e simulazione

NetworkX rappresenta il collegamento candidato tra una cabina e una struttura sensibile. Ogni struttura riceve al massimo tre candidate entro 5 km, con distanze in EPSG:32632 e pesi uguali. Lo snapshot OSM è regionale e la ricerca attraversa i confini comunali e provinciali. Al confine regionale, la disponibilità delle candidate dipende dal ritaglio dello snapshot.

La priorità indiretta vale `100 × criticità × somma dei pesi delle candidate ipotizzate indisponibili`. I pesi di criticità dimostrativi valgono `1,0` per gli ospedali, `0,9` per le RSA e `0,6` per le scuole. Il motore conserva un esito sconosciuto per le strutture senza candidate e restituisce anche i risultati per una candidata qualsiasi e per tutte le candidate coinvolte.

Il replay assume l’indisponibilità delle cabine che intersecano il layer di allagamento del prodotto selezionato. Il What-if alluvionale interseca invece un perimetro esplorativo, costruito con centro e raggio in EPSG:32632, con le geometrie OSM reali. Il perimetro What-if e le relative intersezioni sono ipotesi dello scenario. La data OSM indica quali infrastrutture rappresenta il modello quando viene riprodotto un evento storico.

SciPy risolve un problema binario che massimizza la riduzione totale dell’indice entro il budget e privilegia la spesa minore a parità di riduzione. Il costo e l’efficacia possono essere aggiornati per cabina con un riferimento esplicito. Il risultato aggrega una volta ogni struttura e conserva i risultati prima e dopo per record.

## Interrogazioni tracciabili

Streamlit e Folium usano lo stesso motore per replay e What-if. Il recupero strutturato legge record di GeoPackage, grafo, catalogo EMS e parametri a partire dagli ID dello scenario. Qwen2.5 1.5B Instruct gira in BF16 su CPU tramite Transformers e compone la risposta da fatti verificati. Il backend valida ogni riferimento e inserisce i valori canonici. La UI e il registro JSONL condividono il pacchetto di fonti, con riferimenti agli archivi, versioni e metriche.

## Prestazioni e costo a 10.000 interrogazioni al giorno

`benchmark` misura una richiesta a freddo e sei richieste con modello in memoria su casi storici e ipotetici. Il report contiene latenza media e p95, token effettivi e tempi di generazione. La misura include l’ottimizzazione, il recupero delle fonti e la generazione. Il rendering è fuori dal perimetro della misura.

La proiezione divide il carico giornaliero per la capacità di una replica equivalente alla macchina di test, con un utilizzo obiettivo del 70%. Il costo usa la tariffa ipotizzata di `0,10 €/ora` per replica attiva 24 ore al giorno. Il benchmark accetta un costo orario diverso. [Modello e pesi Qwen](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) · [Slide tecnica](adr-finale.pdf)
