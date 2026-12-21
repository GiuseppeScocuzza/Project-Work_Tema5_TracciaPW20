# Smart Review Router — Grand Hotel Belvedere

Prototipo end-to-end in Python per la generazione sintetica di recensioni alberghiere, l'analisi del sentiment (binaria con stima di confidenza) e lo smistamento multi-label verso i reparti operativi (**Housekeeping**, **Reception**, **F&B**), esposto tramite dashboard **Gradio** (`gr.Blocks`).

## Architettura del progetto

Il sistema è organizzato in tre moduli principali con separazione delle responsabilità:

- **`generator.py` (Data Generation Layer):** implementa la classe `ReviewGenerator` per generare batch bilanciati di recensioni in italiano tramite Hugging Face `InferenceClient` (`Qwen/Qwen2.5-72B-Instruct`) con fallback locale deterministico/stocastico basato su `Faker("it_IT")` e template multi-label (`multilabel_prob=0.30`).
- **`train_pipeline.py` (Training & Evaluation Layer):** esegue il preprocessing linguistico con `spaCy` (`it_core_news_sm`, con `parser` e `ner` disabilitati), la vettorizzazione `TfidfVectorizer(ngram_range=(1, 2))`, l'addestramento di `OneVsRestClassifier` (reparti) e `LogisticRegression` (sentiment), il calcolo delle metriche, il salvataggio delle confusion matrix (`cm_sentiment.png`, `cm_departments.png`) e la serializzazione sincronizzata dei quattro artefatti `.pkl`.
- **`app.py` (Presentation & Inference Layer):** interfaccia web Gradio a tre schede (*Generazione & Training*, *Analisi Istantanea*, *Batch CSV*), gestione dello stato in memoria (`dataset_store`), export CSV con timestamp (`YYYYMMDD_HHMMSS`), caricamento dei `.pkl` e inferenza singola o batch.

## Artefatti generati a runtime

- **Dataset:** `dataset_recensioni_hotel.csv` (copia di servizio) ed esportazioni con timestamp `dataset_recensioni_hotel_YYYYMMDD_HHMMSS.csv`.
- **Modelli e trasformatori:** `model_dept.pkl`, `model_sent.pkl`, `tfidf.pkl`, `mlb.pkl`.
- **Grafici di valutazione:** `cm_sentiment.png` e `cm_departments.png`.
- **Output batch:** `batch_predictions_output_YYYYMMDD_HHMMSS.csv`.

## Installazione

```bash
pip install gradio pandas scikit-learn spacy faker huggingface_hub matplotlib numpy
python -m spacy download it_core_news_sm 
```

## Variabili d'ambiente (opzionale)
Per abilitare il tentativo primario via LLM su Hugging Face Inference API:

```bash
# Linux / macOS
export HF_TOKEN="il_tuo_token_hf"

# Windows (PowerShell)
\$env:HF_TOKEN="il_tuo_token_hf"
```

Se HF_TOKEN non è impostato, o in caso di errore/timeout/rate-limit/credito esaurito (es. HTTP 402), il sistema passa automaticamente al fallback locale Faker.

## Avvio (Dashboard Gradio)

```bash
python app.py
```

Flusso operativo consigliato:

Tab 1 — Generazione & Training: imposta il numero di recensioni (es. 50 o 500), genera il dataset, opzionalmente esporta il CSV e avvia il training per ottenere tabelle di valutazione, file .pkl e confusion matrix.

Tab 2 — Analisi Istantanea: inserisci title e body per ottenere reparti previsti (con fallback "Generale" se nessuno supera la soglia), sentiment e confidenza.

Tab 3 — Batch CSV: carica un CSV con colonne title e body, visualizza l'anteprima con predicted_department e predicted_sentiment e scarica il file risultante.


###Training da CLI (offline)

```bash
python train_pipeline.py
```


## Nota: 
Il progetto ha finalità dimostrativa e didattica; i risultati su dati sintetici non sostituiscono una validazione su recensioni reali.

## Autore e contesto
Autore: Giuseppe Scocuzza (Matricola: 0312401982)

Corso: Informatica per le Aziende Digitali (L-31) — Università Telematica Pegaso

Project Work: Tema 5 — Traccia PW 20 (Smistamento recensioni hotel e analisi sentimento con Machine Learning, caso studio Grand Hotel Belvedere)
