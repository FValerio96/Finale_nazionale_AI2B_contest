# EffettoDomino · copione per 7 minuti

Circa 40 secondi a slide. I tempi indicati sono il tetto massimo.
I numeri segnati [vedi slide] vanno letti dalla slide.

---

## 1 · Titolo · 15 s
"Buongiorno, siamo PizzaMensaBoys e ThreeMoons SpinOff: Mattia Colucci, Emanuele Fontana e Flavio Valerio. Vi presentiamo EffettoDomino, che parla di alluvioni e di continuità dei servizi essenziali."

## 2 · Overview · 45 s
"Partiamo da un'idea semplice: un'alluvione può fermare un servizio anche lontano dall'acqua.
Se si allaga una cabina elettrica, un ospedale o una RSA a chilometri di distanza può restare senza corrente.
EffettoDomino incrocia le mappe delle alluvioni con i dati della rete elettrica. L'obiettivo è aiutare enti locali e gestori a decidere quali strutture verificare per prime.
La catena è quella che vedete: alluvione, rete elettrica, servizi essenziali."

## 3 · Dataset · 50 s
"Usiamo solo dati pubblici e verificabili:
- **Copernicus EMS**, i perimetri realmente allagati nel 2023;
- **OpenStreetMap**, con cabine, linee, ospedali, RSA, scuole e corsi d'acqua;
- **GSE**, le aree servite dalle cabine primarie e le comunità energetiche;
- **ISTAT**, i confini di tutti i comuni dell'Emilia-Romagna;
- **ISPRA**, pericolosità idraulica e suolo consumato;
- **Copernicus DEM**, quota e pendenza del terreno.
Il replay mette a confronto l'alluvione del 2023 con la rete OSM di oggi."

## 4 · Descrizione progetto · 60 s
"I blocchi sono quattro.
1. **Organizzazione dei dati**: tutto finisce in un unico GeoPackage, senza duplicati, collegato per posizione e codice ISTAT.
2. **Simulazione e priorità**: con le aree GSE e le linee ad alta tensione costruiamo un grafo elettrico che stima da quale cabina dipende ogni struttura. Se la cabina va sott'acqua, sappiamo chi resta esposto.
3. **Suscettibilità sperimentale**: un modello di machine learning stima la probabilità di allagamento a partire da quota e distanza dai corsi d'acqua. È tenuto separato dalle priorità: entra solo se batte la baseline.
4. **Chat con fonti**: Qwen 2.5 da 1,5 miliardi di parametri, in locale, spiega priorità e interventi usando soltanto i risultati verificati del motore."

## 5 · Tre KPI · 50 s
"Misuriamo il progetto su tre obiettivi.
- **Risposte verificabili**: ogni risposta della chat e del sito rimanda ai dati reali da cui nasce.
- **Ridurre l'esposizione**: stimiamo la criticità di un evento naturale prima che accada, e questo permette di fare prevenzione.
- **Rapido e a basso costo**: tutto gira in locale, quindi niente abbonamenti e niente latenze di servizi esterni."

## 6 · Replay storico, maggio 2023 · 50 s
"Primo esempio: rigiochiamo l'alluvione di maggio 2023 con i dati Copernicus fino al 21 maggio.
Ci sono [vedi slide] strutture nell'area allagata osservata e [vedi slide] cabine ipotizzate fuori servizio. Per effetto domino, altre [vedi slide] strutture possono essere esposte anche se l'acqua non le ha toccate.
Quello che conta è proprio quest'ultimo gruppo, che una mappa delle alluvioni da sola non mostra."

## 7 · Simulazione Bologna · 45 s
"Secondo esempio: uno scenario what-if. Simuliamo un'alluvione a Bologna con un raggio di 2,5 chilometri.
Nel perimetro ricadono 101 strutture. Il sistema calcola subito quali cabine sono ipotizzate fuori servizio e quali strutture rischiano un'esposizione indiretta.
In un'allerta, questo è lo strumento per decidere prima dove mandare le squadre."

## 8 · Risultati spiegati da Qwen · 45 s
"Il decisore non deve leggere un grafo, gli basta chiedere: 'Perché queste strutture sono prioritarie?'.
- Villa Maria Cecilia Hospital ha 100 punti perché nel replay storico ricade nell'area allagata osservata.
- Il Policlinico Sant'Orsola-Malpighi ha 100 punti perché nello scenario di Bologna l'esposizione diretta e quella indiretta sono al massimo.
Ogni risposta rimanda alle fonti dentro l'app: il modello non inventa, spiega i numeri del motore."

## 9 · Costi operativi · 45 s
"Infine i costi. Qwen gira in locale, su CPU.
Un prompt medio richiede circa [vedi slide] secondi e consuma meno di 1 Wh, cioè circa **0,0002 euro** di elettricità. Il calcolo assume 100 W e 0,25 euro al kWh.
Con **10.000 richieste al giorno** si spendono circa **2 euro**.
Un ente locale può quindi usarlo senza abbonamenti e senza mandare dati sensibili all'esterno."

## 10 · Grazie · 10 s
"Grazie per l'attenzione. Siamo pronti per le domande, e se volete vi mostriamo la demo dal vivo."

---

**Totale ≈ 6 min 15 s**: restano circa 45 s di margine.

**Possibili domande:**
- *Perché un modello piccolo?* Gira in locale, costa pochissimo e risponde solo con dati verificati: non deve inventare, deve spiegare.
- *Il ML è affidabile?* È sperimentale e lo dichiariamo: entra nella priorità solo se supera la baseline.
- *I collegamenti cabina-struttura sono reali?* Sono stime basate su aree GSE e rete AT da OSM. Per questo li chiamiamo "esposizione possibile" e indichiamo cosa va verificato.
