# DOMINO AI

## Avvio in locale

Eseguire questi comandi dalla radice del progetto con Python 3.12 e `uv`, in quest’ordine.

```bash
uv run --locked finale-nazionale-ai2b-contest prepare --download
uv run --locked finale-nazionale-ai2b-contest exposure
uv run --locked finale-nazionale-ai2b-contest graph
uv run --locked finale-nazionale-ai2b-contest flood-model --download
uv run --locked finale-nazionale-ai2b-contest prepare-model
uv run --locked streamlit run app.py
```

`prepare --download` acquisisce gli input mancanti in `data/raw/emilia-romagna/`: snapshot OSM, prodotti EMS e aree convenzionali GSE (circa 140 MB dal servizio ArcGIS del GSE; senza rete usa `data/romagna/gse/`). `flood-model --download` scarica le tessere DEM Copernicus GLO-30 (circa 420 MB) in `data/raw/emilia-romagna/dem/`. Per rigenerare gli output con gli stessi file in locale, omettere `--download` e aggiungere `--offline` a `uv run`. Dopo una nuova preparazione, rieseguire `exposure`, `graph` e `flood-model`: il GeoPackage cambia impronta e il modello deve leggere gli stessi elementi.

Su macOS, se la cartella del progetto è sincronizzata con iCloud, i file `.pth` dell’ambiente in `.venv` possono diventare nascosti e Python 3.12 li ignora (`ModuleNotFoundError: finale_nazionale_ai2b_contest`). In quel caso usare un ambiente fuori dalla cartella sincronizzata, prima di ogni comando:

```bash
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/finale-ai2b"
```

Su macOS `torch` viene installato da PyPI; su Linux e Windows dall’indice CUDA (marcatori di piattaforma in `pyproject.toml`).

## Dati e verifiche

Gli output sono in `data/processed/emilia-romagna/`.

- `emilia_romagna.gpkg` contiene i comuni con indicatori IdroGEO, gli elementi OSM, i poligoni EMS e la copertura valutabile per immagine.
- `ingestion_report.json` contiene i conteggi per provincia e categoria, i controlli sul join, le anomalie, il catalogo dei prodotti EMS e le impronte SHA-256 di input e output.
- `exposure.json` collega gli ID OSM alle geometrie EMS per prodotto, con quattro stati per elemento: area allagata, traccia di piena, non rilevato nell’area valutabile, sconosciuto. Ogni immagine ha la sua data di acquisizione, così il replay cumulativo ricostruisce lo stato giorno per giorno.
- `graph.json` contiene le ipotesi di dipendenza elettrica per le due regole (`gse_rule_v1`, predefinita, e `proximity_v1`), i collegamenti fra cabine sulle linee AT ≥ 132 kV (livello 2) e il report sulle linee.
- `model_spike.json` (M0) e `model_report.json` (M4) contengono campioni, prevalenza, metriche e controlli contro la fuga di dati per ciascuno dei cinque fold spaziali, il confronto con le quattro baseline e l’esito del gate. `model/asset_scores.json` contiene i punteggi per elemento.

Il report satellitare (`reports/satellite_spike.json`) è un esperimento separato e non alimenta né il modello né la priorità.

La copertura EMS è l’intersezione tra l’area del prodotto, il confine regionale e l’impronta delle immagini post-evento, sottraendo le zone indicate come non analizzate. Allagamento e tracce di piena hanno classi distinte. I prodotti possono usare più immagini, ciascuna con la propria data di acquisizione. L’inventario OSM riflette la data dello snapshot indicata nel report.

Fonti e attribuzioni. [Dataset locali](data/README.md) · [© OpenStreetMap contributors, ODbL 1.0](https://www.openstreetmap.org/copyright) · [Copernicus Emergency Management Service (© 2023 European Union), EMSR659](https://mapping.emergency.copernicus.eu/activations/EMSR659/) · [EMSR664](https://mapping.emergency.copernicus.eu/activations/EMSR664/)

## Scenari e budget

La priorità di una struttura vale `100 × criticità × max(E_dir, E_ind)`. Una candidata conta 1 se indisponibile, 0,5 se è isolata a monte sulla rete AT, 0 se disponibile; uno stato sconosciuto resta sconosciuto e la struttura va nel gruppo **Da verificare** con l’intervallo di priorità. Le regole e le soglie sono in `config/scoring.toml`.

- **Storico.** Il **Replay cumulativo** (predefinito) usa tutti i prodotti di un’attivazione acquisiti fino al giorno scelto; **Singolo prodotto** usa un solo prodotto Copernicus. Le tracce di piena sono escluse finché non si attiva l’interruttore dedicato.
- **What-if.** Scegliere il raggio dell’area alluvionale e fare clic sulla mappa in Emilia-Romagna. Il segnaposto arancione, il perimetro e le conseguenze si aggiornano subito. Le cabine intersecate sono ipotizzate indisponibili e il grafo mostra le conseguenze indirette. Il registro conserva centro, raggio e geometria per riprodurre lo scenario.

Il replay usa perimetri osservati Copernicus. Il What-if usa un perimetro geometrico esplorativo su infrastrutture reali. Per le frane, i dati locali dell’Emilia-Romagna contengono indicatori comunali IdroGEO. I poligoni di frana nel repository riguardano Puglia e Ofanto.

**Modifica costi ed efficacia** permette di aggiornare le ipotesi per ogni cabina e indicare la fonte di una stima. Il budget mostra spesa, residuo, interventi scelti e confronto dell’indice prima e dopo. L’indice misura un effetto simulato sulle dipendenze candidate.

La mappa disegna gli archi candidati dalle cabine indisponibili agli edifici collegati. Gli archi riprendono il colore della cabina di origine. Nel pannello **Edifici collegati per cabina** si possono leggere anche i collegamenti che si sovrappongono sulla mappa.

Il pannello **Strumenti** espone gli stessi tool usati da Qwen (strutture coinvolte, catena di una struttura, simulazione fuori servizio, top-K di strutture e cabine, budget con «al massimo K interventi», CER dell’area GSE, suscettibilità, sintesi del modello), con moduli generati dallo schema di ciascun tool. Ogni chiamata è registrata in `audit.jsonl`.

## Modello di suscettibilità

`flood-model` addestra un classificatore (HistGradientBoosting, 8 variabili da DEM Copernicus GLO-30, corsi d’acqua OSM, consumo di suolo ISPRA 2022 e indicatori IdroGEO) su punti etichettati con le aree allagate EMSR659 ed EMSR664. La valutazione usa cinque fold spaziali con blocchi di 10 km e un margine di 1 km, con le stesse partizioni per il modello e per le quattro baseline. Il gate della guida ammette il modello solo con ROC-AUC media ≥ 0,75, minimo per fold ≥ 0,65 e +0,03 sulla baseline migliore in media e in almeno 4 fold su 5; altrimenti ammette la baseline migliore, se supera i criteri assoluti. Il punteggio ammesso alimenta soltanto lo **scenario predittivo**, sempre etichettato come simulato; non entra nella priorità.

```bash
uv run --locked python scripts/model_spike.py            # M0: 10.000 punti, model_spike.json
uv run --locked finale-nazionale-ai2b-contest flood-model  # M4: 40.000 punti, model_report.json
```

## AI locale e tracciabilità

La **Spiegazione di Qwen** compare sotto la mappa. Si aggiorna in background con lo scenario e il budget attivi. **Rigenera con Qwen** permette di richiederla di nuovo. Il modello è Qwen2.5 1.5B Instruct in BF16 su CPU tramite Hugging Face Transformers. `prepare-model` scarica circa 3,09 GB una sola volta. Per il modello già salvato, Streamlit può essere avviato con `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked --offline streamlit run app.py`. Con `DOMINO_MODEL_PATH` è possibile puntare a una copia locale dei pesi.

Il recupero strutturato usa gli ID dello scenario per leggere fonti, ipotesi e risultati dal motore. Il modello compone la spiegazione, poi l’app valida i riferimenti e inserisce i valori esatti. Il pannello **Fonti e prova del calcolo** apre i record citati. `audit.jsonl` registra scenario, budget e risposte con le evidenze usate, la revisione del modello, i token e la latenza.

```bash
uv run --locked python -m unittest discover -s tests -v
uv run --locked finale-nazionale-ai2b-contest benchmark
```

Il benchmark usa il modello reale e produce `benchmark.json` con latenza, token e stima parametrica dei costi a 10.000 richieste al giorno. La sezione `engine_only` misura a parte il motore senza generazione (replay, scenario, top-K, budget). `--eur-per-hour` imposta il costo orario ipotizzato per replica CPU. [Decisioni architetturali](docs/adr.md) · [Slide tecnica della finale](docs/adr-finale.pdf)
