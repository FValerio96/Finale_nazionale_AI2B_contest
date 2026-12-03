# Dati Romagna – alluvione maggio 2023

Scaricati il 3 dicembre 2026 per il perimetro dell'idea unificata (`Traccia/idee/3. Effetto Domino – Idea unificata.md`). Riquadro: 44,0–44,7 N; 11,4–12,45 E.

## ems_emsr664/ · Copernicus EMS, attivazione EMSR664

- Per ogni prodotto: `observedEventA` (poligoni "Flooded area" e "Flood trace") e `areaOfInterestA` (copertura del prodotto). GeoJSON in WGS 84.
- 8 AOI: 01 Forlì, 02 Lugo, 03 Castel Bolognese, 04 Faenza, 05 Cesena, 06 Budrio, 07 Ravenna, 08 Montalbano.
- Forlì (AOI01) ha più date: DEL_PRODUCT 17/05, MONIT01 18/05, MONIT02 20/05, MONIT03 21/05, GRA 22/05. Per gli altri prodotti la data dell'immagine è in `EMSR664_activation_metadata.json` (`aois[].products[].images[].acquisitionTime`).
- Fonte: [API attivazione](https://rapidmapping.emergency.copernicus.eu/backend/dashboard-api/public-activations/?code=EMSR664); gli zip completi sono nel campo `downloadPath` di ogni prodotto. Attribuzione: © European Union, Copernicus Emergency Management Service.

## gse/ · Aree convenzionali delle cabine primarie

- `gse_aree_convenzionali_romagna.geojson`: 58 aree che intersecano il riquadro, campi `COD_AC` e `RAG_SOC`.
- Fonte: servizio ArcGIS `GSE_DISTRIBUTORI_STANDARD/FeatureServer/1`. `COD_AC` corrisponde alla colonna `Area_Convenzionale` di `data/B_energia/gse_cer_italia_20251231.xlsx`. Citare "Fonte: GSE".

## osm/ · OpenStreetMap via Overpass

- `osm_romagna_overpass.json`: `power=substation|transformer` e `amenity=hospital|clinic|school|kindergarten|nursing_home|social_facility`, con tag e punto centrale (`out center tags`). Le aree sono ridotte a un punto.
- © OpenStreetMap contributors, ODbL 1.0.

## Controllo rapido

`uv run --no-project --with shapely python scripts/check_domino_2023.py data/romagna/ems_emsr664 data/romagna/osm/osm_romagna_overpass.json data/romagna/gse/gse_aree_convenzionali_romagna.geojson data/romagna/ems_emsr664/EMSR664_activation_metadata.json`

Conteggi preliminari, senza deduplicazione: servono a verificare che il domino sia visibile, non sono l'output della pipeline. I codici `COD_AC` delle aree "alta" e "media" sono scritti nello script.
