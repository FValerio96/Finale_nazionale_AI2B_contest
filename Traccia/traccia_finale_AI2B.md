# FINALE CAMPIONATO UNIVERSITARIO AI

## *Resilienza Territoriale, Energia e Clima*

## 1. Contesto e obiettivo della sfida

La transizione energetica e l'adattamento ai cambiamenti climatici pongono sfide critiche per imprese, amministrazioni locali e cittadini: dai costi variabili dell'energia alla vulnerabilità delle infrastrutture critiche al dissesto idrogeologico, fino alla pianificazione di interventi di efficientamento e messa in sicurezza del territorio.

**La vostra missione:** progettare e realizzare <u>un prototipo funzionante</u> basato su tecniche di Intelligenza Artificiale che integri dati ambientali, energetici e territoriali per generare strumenti di supporto alle decisioni, analisi del rischio o servizi predittivi/informativi.

Avete **piena libertà nella scelta del caso d'uso specifico** (ad esempio: sistemi di *risk assessment* per impianti o reti aziendali esposti a rischio idrogeologico, assistenti per la scelta e l'ottimizzazione delle offerte energetiche per PMI/famiglie, incrociando consumi e territorio, pianificazione prioritaria degli interventi di messa in sicurezza di scuole/ospedali, oppure agenti di monitoraggio territoriale per enti locali).

**Perimetro geografico:** potete scegliere liberamente se lavorare su scala nazionale o **soffermarvi su una singola regione** (ad esempio la Puglia o un'altra regione italiana a scelta). La focalizzazione regionale è fortemente incoraggiata per accelerare le fasi di ingestione e concentrare il tempo a disposizione sulla qualità dell'architettura, sull'incrocio dei dati e sulla robustezza del prototipo.

## 2. I dataset a disposizione

Avete accesso a tre sorgenti dati reali ed eterogenee estratti dai portali Open Data nazionali:

1. **Dataset A – Dissesto idrogeologico e consumo di suolo (Fonte: Open Data ISPRA / IdroGEO):**
   - *Formato:* file CSV/GeoJSON con indicatori comunali e areali relativi alla pericolosità da frana e da alluvione (P1–P4), alla popolazione e agli edifici esposti al rischio, alle superfici impermeabilizzate e al consumo di suolo.
   - *Link di riferimento:* <u>Portale IdroGEO ISPRA</u> / <u>Dati Ambientali ISPRA</u>

2. **Dataset B – Mercato energetico, offerte e infrastrutture (Fonte: Open Data ARERA / GSE):**
   - *Formato:* tabelle CSV e documenti testuali (condizioni economiche) relativi alle offerte del mercato libero/tutelato di energia elettrica e gas (Portale Offerte ARERA), prezzi zonali, oppure la distribuzione degli impianti da fonti rinnovabili e delle comunità energetiche (GSE).
   - *Link di riferimento:* <u>Open Data Portale Offerte ARERA</u> / <u>Open Data GSE</u>

3. **Dataset C – Infrastrutture critiche e punti di interesse (Fonte: OpenStreetMap / ISTAT):**
   - *Formato:* Estratto tabellare/GeoJSON con coordinate geografiche, tipologia e metadati delle strutture sensibili (ospedali, scuole, cabine elettriche, nodi logistici, aree industriali) e dei confini amministrativi comunali (codice ISTAT).
   - *Link di riferimento:* <u>Geofabrik / OpenStreetMap</u> / <u>Confini Amministrativi ISTAT</u>

*(Nota: I dataset presentano formati diversi, codici ISTAT comunali, coordinate lat/lon, serie numeriche e descrizioni testuali delle condizioni contrattuali o delle classi di rischio, e contengono valori mancanti o disallineamenti fisiologici).*

I partecipanti **possono integrare altri dataset** purché siano coerenti con la traccia. Ogni dataset utilizzato deve essere elencato esplicitamente durante la presentazione del progetto.

## 3. Vincoli obbligatori di progetto

Per garantire che il sistema non sia un semplice wrapper attorno a un modello AI, pena la penalizzazione in fase di valutazione, ogni soluzione deve rispettare **quattro vincoli inderogabili**:

1. **Data fusion multi-sorgente:** la soluzione deve integrare e incrociare **almeno due dataset** (es. collegando le metriche di rischio territoriale ISPRA o le coordinate delle infrastrutture con i dati energetici ARERA/GSE tramite chiave geografica Codice_ISTAT / comune / prossimità spaziale). Non sono ammesse soluzioni basate su un singolo file isolato.

2. **Tracciabilità e grounding (zero black-box):** ogni raccomandazione, stima di rischio, comparazione tariffaria o risposta generata dall'AI deve essere esplicitamente ancorata ai dati sorgente. Il sistema deve restituire e loggare i riferimenti esatti su cui si basa l'output.

3. **Resilienza ai dati sporchi:** la pipeline di ingestione e pre-processing deve gestire esplicitamente formati misti (numeri, coordinate, testi), valori mancanti e record duplicati senza interrompere l'esecuzione.

4. **Architecture decision record e sostenibilità:** avete libertà nella scelta dei modelli (locali open-weights o API), ma dovete presentare una slide tecnica sintetica che giustifichi l'architettura scelta e stimi i costi operativi (consumo token, latenza media e colli di bottiglia) ipotizzando una messa in produzione per **10.000 interrogazioni al giorno** (indipendentemente dal fatto che il prototipo sia stato testato su una singola regione).
