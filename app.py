"""Interfaccia Gradio per Smart Review Router: generazione, training, inferenza e export CSV."""

from datetime import datetime
import os
import pickle
import numpy as np
import pandas as pd
import gradio as gr

from train_pipeline import preprocess_text, train_and_evaluate
from generator import ReviewGenerator

# Seed per riproducibilità delle operazioni numeriche/UI
np.random.seed(42)

DATASET_BASE_NAME = "dataset_recensioni_hotel"
DATASET_PATH = f"{DATASET_BASE_NAME}.csv"

generator = ReviewGenerator(seed=42)
dataset_store: list[dict] = []


def _timestamp_str() -> str:
    """Restituisce un timestamp compatto per i nomi file esportati."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def generate_batch(num_samples: int):
    """Genera un batch di recensioni tramite ReviewGenerator e aggiorna lo stato in memoria."""
    global dataset_store
    new_entries = generator.generate_records(
        num_samples=num_samples,
        start_index=len(dataset_store) + 1,
    )
    dataset_store.extend(new_entries)
    df = pd.DataFrame(dataset_store)
    return df, f"Generati {len(new_entries)} campioni. Totale in memoria: {len(dataset_store)}."


def export_csv():
    """Esporta il dataset in memoria su CSV aggiungendo il timestamp al nome file."""
    if not dataset_store:
        return None, "⚠️ Nessun dato da esportare!"

    ts = _timestamp_str()
    export_path = f"{DATASET_BASE_NAME}_{ts}.csv"
    df = pd.DataFrame(dataset_store, columns=["id", "title", "body", "department", "sentiment"])
    df.to_csv(export_path, index=False, encoding="utf-8-sig")

    # Mantiene una copia di servizio per eventuali esecuzioni CLI/training successive
    df.to_csv(DATASET_PATH, index=False, encoding="utf-8-sig")
    return export_path, f"✅ Dataset esportato in {export_path}."


def clear_dataset():
    """Svuota il dataset in memoria e resetta la tabella anteprima."""
    global dataset_store
    dataset_store = []
    empty_df = pd.DataFrame(columns=["id", "title", "body", "department", "sentiment"])
    return empty_df, "Dataset azzerato."


def run_training_from_ui():
    """Allinea il CSV su disco (se presente in memoria) e avvia la pipeline di training."""
    empty_df = pd.DataFrame(columns=["Classe / Metrica", "precision", "recall", "f1-score", "support"])
    if dataset_store:
        df = pd.DataFrame(dataset_store, columns=["id", "title", "body", "department", "sentiment"])
        df.to_csv(DATASET_PATH, index=False, encoding="utf-8-sig")
    elif not os.path.exists(DATASET_PATH):
        return (
            "⚠️ Genera prima un dataset o salva 'dataset_recensioni_hotel.csv'.",
            empty_df,
            empty_df,
        )
    summary, df_dept, df_sent = train_and_evaluate(DATASET_PATH)
    return summary, df_dept, df_sent


def load_ml_assets():
    """Carica i quattro artefatti serializzati (.pkl) necessari per l'inferenza coerente."""
    files = ["model_dept.pkl", "model_sent.pkl", "tfidf.pkl", "mlb.pkl"]
    if not all(os.path.exists(f) for f in files):
        return None
    try:
        with open("model_dept.pkl", "rb") as f:
            m_dept = pickle.load(f)
        with open("model_sent.pkl", "rb") as f:
            m_sent = pickle.load(f)
        with open("tfidf.pkl", "rb") as f:
            tfidf = pickle.load(f)
        with open("mlb.pkl", "rb") as f:
            mlb = pickle.load(f)
        return tfidf, m_dept, m_sent, mlb
    except Exception:
        return None


def analyze_single_review(title: str, body: str):
    """Esegue la predizione su una singola recensione applicando lo stesso preprocessing del training."""
    full_text = f"{title or ''} {body or ''}".strip()
    if not full_text:
        return "Inserisci titolo o testo", "-", "0.0%"

    assets = load_ml_assets()
    if assets is None:
        return "Modelli non trovati: avvia prima il training", "-", "0.0%"

    tfidf, m_dept, m_sent, mlb = assets
    try:
        cleaned = preprocess_text(full_text)
        vec = tfidf.transform([cleaned])

        dept_bin = m_dept.predict(vec)
        active_depts = mlb.inverse_transform(dept_bin)[0]
        dept_str = ", ".join(active_depts) if active_depts else "Generale"

        sent_pred = str(m_sent.predict(vec)[0])
        confidence = float(max(m_sent.predict_proba(vec)[0]))
        sent_label = "🟢 POSITIVO" if sent_pred.lower() == "positivo" else "🔴 NEGATIVO"
        return dept_str, sent_label, f"{confidence * 100:.1f}%"
    except Exception as exc:
        return f"Errore predizione: {exc}", "-", "0.0%"


def process_batch_csv(file_obj):
    """Esegue predizioni in batch su CSV caricato ed esporta il file con timestamp al momento dell'export."""
    empty_preview = pd.DataFrame()
    if file_obj is None:
        return None, "⚠️ Carica un file CSV.", empty_preview

    assets = load_ml_assets()
    if assets is None:
        return None, "⚠️ Modelli non trovati: esegui prima il training.", empty_preview

    tfidf, m_dept, m_sent, mlb = assets
    try:
        batch_df = pd.read_csv(file_obj.name)
        if not {"title", "body"}.issubset(batch_df.columns):
            return None, "⚠️ Il CSV deve contenere le colonne 'title' e 'body'.", empty_preview

        cleaned = (batch_df["title"].fillna("") + " " + batch_df["body"].fillna("")).apply(preprocess_text)
        vecs = tfidf.transform(cleaned)

        dept_bin = m_dept.predict(vecs)
        batch_df["predicted_department"] = [
            ", ".join(row) if row else "Generale" for row in mlb.inverse_transform(dept_bin)
        ]
        batch_df["predicted_sentiment"] = m_sent.predict(vecs)

        out_path = f"batch_predictions_output_{_timestamp_str()}.csv"
        batch_df.to_csv(out_path, index=False, encoding="utf-8-sig")
        return out_path, f"✅ Predizioni batch completate ({out_path}).", batch_df
    except Exception as exc:
        return None, f"❌ Errore batch: {exc}", empty_preview


with gr.Blocks(title="Hotel Feedback Router") as demo:
    gr.Markdown("# 🏨 Smart Review Router & ML Pipeline Integration")

    with gr.Tabs():
        with gr.TabItem("📊 1. Generazione & Training"):
            with gr.Row():
                with gr.Column(scale=1):
                    num_samples = gr.Slider(50, 500, value=50, step=2, label="Recensioni da generare")
                    btn_generate = gr.Button("Genera Dataset Sintetico", variant="primary")
                    btn_train = gr.Button("🚀 Avvia Train Pipeline & Valutazione", variant="secondary")
                    btn_export = gr.Button("Esporta CSV")
                    btn_clear = gr.Button("Azzera Dataset", variant="stop")
                    file_out = gr.File(label="Scarica CSV")
                    status_box = gr.Textbox(label="Stato Operazione", interactive=False)

                with gr.Column(scale=2):
                    gr.Markdown("### Anteprima Dataset")
                    table_view = gr.Dataframe(headers=["id", "title", "body", "department", "sentiment"])
                    gr.Markdown("### Valutazione Reparto (Multi-Label)")
                    dept_report_table = gr.Dataframe(
                        headers=["Classe / Metrica", "precision", "recall", "f1-score", "support"],
                        interactive=False,
                    )
                    gr.Markdown("### Valutazione Sentiment")
                    sent_report_table = gr.Dataframe(
                        headers=["Classe / Metrica", "precision", "recall", "f1-score", "support"],
                        interactive=False,
                    )

            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### Note:")
                    gr.Markdown(
                        "- La generazione di recensioni è basata su un modello LLM (Qwen2.5-72B-Instruct) con fallback locale.\n"
                        "- Il training dei modelli ML utilizza Logistic Regression con TF-IDF.\n"
                        "- I reparti possono essere multi-label (es. 'Housekeeping, Reception').\n"
                        "- Assicurati di avere almeno 50-100 recensioni per un training significativo."
                    )
                with gr.Column(scale=1):
                    gr.Markdown("### Disclaimer:")
                    gr.Markdown(
                        "- Questo strumento è a scopo dimostrativo e non garantisce accuratezza in contesti reali.\n"
                        "- I dati generati sono sintetici e non rappresentano recensioni reali.\n"
                        "- L'uso dei modelli LLM può comportare costi se si utilizzano API esterne."
                    )
                with gr.Column(scale=1):
                    gr.Markdown("### Suggerimenti per l'Uso:")
                    gr.Markdown(
                        "- Per generare un dataset bilanciato, seleziona un numero pari di recensioni.\n"
                        "- Dopo la generazione, esegui il training per ottenere i modelli ML.\n"
                        "- Puoi analizzare singole recensioni o caricare batch CSV per predizioni multiple."
                    )

        with gr.TabItem("✍️ 2. Analisi Istantanea"):
            with gr.Row():
                with gr.Column():
                    in_title = gr.Textbox(label="Titolo", placeholder="Es. Pulizia e check-in")
                    in_body = gr.Textbox(
                        label="Testo",
                        lines=4,
                        placeholder="Es. Camera pulitissima ma attesa lunga alla reception.",
                    )
                    btn_analyze = gr.Button("Analizza", variant="primary")
                with gr.Column():
                    out_dept = gr.Textbox(label="Reparto", interactive=False)
                    out_sent = gr.Textbox(label="Sentiment", interactive=False)
                    out_conf = gr.Textbox(label="Confidenza", interactive=False)

        with gr.TabItem("📁 3. Batch CSV"):
            with gr.Row():
                with gr.Column(scale=1):
                    file_in = gr.File(label="Carica CSV (colonne: title, body)", file_types=[".csv"])
                    btn_batch = gr.Button("Esegui Predizioni", variant="primary")
                    batch_status = gr.Textbox(label="Stato Batch", interactive=False)
                    file_dl = gr.File(label="Scarica Risultati")

                with gr.Column(scale=2):
                    gr.Markdown("### Anteprima Predizioni Batch")
                    batch_preview = gr.Dataframe(interactive=False)

    btn_generate.click(fn=generate_batch, inputs=[num_samples], outputs=[table_view, status_box])
    btn_export.click(fn=export_csv, inputs=[], outputs=[file_out, status_box])
    btn_clear.click(fn=clear_dataset, inputs=[], outputs=[table_view, status_box])
    btn_train.click(fn=run_training_from_ui, inputs=[], outputs=[status_box, dept_report_table, sent_report_table])
    btn_analyze.click(fn=analyze_single_review, inputs=[in_title, in_body], outputs=[out_dept, out_sent, out_conf])
    btn_batch.click(fn=process_batch_csv, inputs=[file_in], outputs=[file_dl, batch_status, batch_preview])

if __name__ == "__main__":
    demo.launch()