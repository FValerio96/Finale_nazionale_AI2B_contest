# DOMINO AI

## Avvio in locale

Eseguire questi comandi dalla radice del progetto con Python 3.12 e `uv`.

```bash
uv run --locked finale-nazionale-ai2b-contest prepare --download
uv run --locked finale-nazionale-ai2b-contest exposure
uv run --locked finale-nazionale-ai2b-contest graph
uv run --locked finale-nazionale-ai2b-contest prepare-model
uv run --locked streamlit run app.py
```

`prepare --download` acquisisce gli input mancanti in `data/raw/emilia-romagna/`. Per rigenerare gli output con gli stessi file in locale, omettere `--download` e aggiungere `--offline` a `uv run`. Dopo una nuova preparazione, rieseguire `exposure` e `graph` per mantenere coerenti le versioni.

## Dati e verifiche

Gli output sono in `data/processed/emilia-romagna/`.

- `emilia_romagna.gpkg` contiene i comuni con indicatori IdroGEO, gli elementi OSM, i poligoni EMS e la copertura valutabile per immagine.
- `ingestion_report.json` contiene i conteggi per provincia e categoria, i controlli sul join, le anomalie, il catalogo dei prodotti EMS e le impronte SHA-256 di input e output.
- `exposure.json` collega gli ID OSM alle geometrie EMS per prodotto. `graph.json` contiene le ipotesi di dipendenza elettrica con distanze e pesi.

La copertura EMS è l’intersezione tra l’area del prodotto, il confine regionale e l’impronta delle immagini post-evento, sottraendo le zone indicate come non analizzate. Allagamento e tracce di piena hanno classi distinte. I prodotti possono usare più immagini, ciascuna con la propria data di acquisizione. L’inventario OSM riflette la data dello snapshot indicata nel report.

Fonti e attribuzioni. [Dataset locali](data/README.md) · [© OpenStreetMap contributors, ODbL 1.0](https://www.openstreetmap.org/copyright) · [Copernicus Emergency Management Service (© 2023 European Union), EMSR659](https://mapping.emergency.copernicus.eu/activations/EMSR659/) · [EMSR664](https://mapping.emergency.copernicus.eu/activations/EMSR664/)

## Scenari e budget

- **Storico.** Lugo si apre con tre cabine e sei strutture coinvolte indirettamente. Scegliere un prodotto Copernicus e premere **Esegui simulazione**. Con le ipotesi iniziali, 1,5 M€ finanziano un intervento da 1 M€ e riducono l’indice indiretto aggregato da 400 a 333,33 punti.
- **What-if.** Scegliere il raggio dell’area alluvionale e fare clic sulla mappa in Emilia-Romagna. Il segnaposto arancione, il perimetro e le conseguenze si aggiornano subito. Le cabine intersecate sono ipotizzate indisponibili e il grafo mostra le conseguenze indirette. Il registro conserva centro, raggio e geometria per riprodurre lo scenario.

Il replay usa perimetri osservati Copernicus. Il What-if usa un perimetro geometrico esplorativo su infrastrutture reali. Per le frane, i dati locali dell’Emilia-Romagna contengono indicatori comunali IdroGEO. I poligoni di frana nel repository riguardano Puglia e Ofanto.

**Modifica costi ed efficacia** permette di aggiornare le ipotesi per ogni cabina e indicare la fonte di una stima. Il budget mostra spesa, residuo, interventi scelti e confronto dell’indice prima e dopo. L’indice misura un effetto simulato sulle dipendenze candidate.

La mappa disegna gli archi candidati dalle cabine indisponibili agli edifici collegati. Gli archi riprendono il colore della cabina di origine. Nel pannello **Edifici collegati per cabina** si possono leggere anche i collegamenti che si sovrappongono sulla mappa.

## AI locale e tracciabilità

La **Spiegazione di Qwen** compare sotto la mappa. Si aggiorna in background con lo scenario e il budget attivi. **Rigenera con Qwen** permette di richiederla di nuovo. Il modello è Qwen2.5 1.5B Instruct in BF16 su CPU tramite Hugging Face Transformers. `prepare-model` scarica circa 3,09 GB una sola volta. Per il modello già salvato, Streamlit può essere avviato con `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked --offline streamlit run app.py`. Con `DOMINO_MODEL_PATH` è possibile puntare a una copia locale dei pesi.

Il recupero strutturato usa gli ID dello scenario per leggere fonti, ipotesi e risultati dal motore. Il modello compone la spiegazione, poi l’app valida i riferimenti e inserisce i valori esatti. Il pannello **Fonti e prova del calcolo** apre i record citati. `audit.jsonl` registra scenario, budget e risposte con le evidenze usate, la revisione del modello, i token e la latenza.

```bash
uv run --locked python -m unittest discover -s tests -v
uv run --locked finale-nazionale-ai2b-contest benchmark
```

Il benchmark usa il modello reale e produce `benchmark.json` con latenza, token e stima parametrica dei costi a 10.000 richieste al giorno. `--eur-per-hour` imposta il costo orario ipotizzato per replica CPU. [Decisioni architetturali](docs/adr.md) · [Slide tecnica della finale](docs/adr-finale.pdf)
