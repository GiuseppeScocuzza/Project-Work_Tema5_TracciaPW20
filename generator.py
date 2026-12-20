"""Modulo di generazione sintetica di recensioni alberghiere (LLM + fallback locale)."""

import os
import random
import re
from faker import Faker
from huggingface_hub import InferenceClient

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-72B-Instruct"
VALID_DEPARTMENTS = {"Housekeeping", "Reception", "F&B"}


class ReviewGenerator:
    """Genera recensioni sintetiche bilanciate usando Qwen via HF Inference API o Faker locale."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        hf_token: str | None = None,
        seed: int = 42,
        multilabel_prob: float = 0.30,
    ) -> None:
        # Leggiamo il token solo qui per disaccoppiare il modulo da variabili globali implicite
        token = hf_token if hf_token is not None else os.getenv("HF_TOKEN", "")
        self.model_id = model_id
        self.multilabel_prob = multilabel_prob
        self.client = InferenceClient(model=model_id, token=token) if token else None

        random.seed(seed)
        self.fake = Faker("it_IT")
        self.fake.seed_instance(seed)

    def generate_local_fallback(self, sentiment: str) -> tuple[str, str]:
        """Genera una recensione sintetica locale (singolo o doppio reparto) tramite template + Faker."""
        piatti_c = [
            "croissant freschi", "caffè espresso", "buffet salato",
            "uova strapazzate", "cappuccino", "frutta di stagione", "pancake",
        ]
        piatti_p = [
            "pasta al forno", "risotto", "grigliata di carne",
            "pesce", "insalata mista", "dessert del giorno", "pizza",
        ]
        orari_m = ["8:00", "9:30", "10:00", "7:30"]
        orari_p = ["19:00", "20:30", "21:00", "18:30"]
        stanze = [str(random.randint(1, 120)) for _ in range(10)]

        if sentiment == "positivo":
            titles = [
                f"Soggiorno perfetto in stanza {random.choice(stanze)}",
                "Ottima esperienza e servizio impeccabile",
                "Ritorneremo sicuramente!",
                "Hotel consigliatissimo per famiglie e coppie",
                "Pienamente soddisfatto del soggiorno",
                f"Un'esperienza indimenticabile grazie a {self.fake.first_name()}",
                f"Servizio eccellente in camera {random.choice(stanze)}",
                "Accoglienza calorosa e personale sempre disponibile",
                f"Soggiorno rilassante e confortevole in camera {random.choice(stanze)}",
                "Pulizia e ordine impeccabili in tutta la struttura",
            ]
            pools = {
                "Housekeeping": [
                    f"La camera {random.choice(stanze)} era impeccabile, profumata e riordinata ogni mattina con cura da {self.fake.first_name()}.",
                    f"Pulizia dei sanitari impeccabile e cambio asciugamani puntuale alle {random.choice(orari_m)}.",
                    f"Servizio in camera eccellente: {self.fake.first_name()} ha lasciato tutto in ordine e pulito.",
                    f"La camera {random.choice(stanze)} era sempre perfettamente pulita, con lenzuola fresche e asciugamani morbidi.",
                    f"Nonostante un guasto ai sanitari, l'assistenza di {self.fake.first_name()} è stata rapida e professionale.",
                    f"Abbiamo apprezzato il frigo bar in camera {random.choice(stanze)} sempre rifornito e pulito.",
                    f"Il letto di camera {random.choice(stanze)} era comodissimo, con lenzuola profumate e cuscini morbidi.",
                ],
                "Reception": [
                    f"Check-in rapido gestito con grande professionalità da {self.fake.first_name()} alla reception.",
                    "L'accoglienza al front desk è stata impeccabile e ci hanno fornito ottimi consigli sulla città.",
                    f"Il personale della reception, guidato da {self.fake.first_name()}, è stato estremamente disponibile e cortese.",
                    f"Check-out veloce e senza intoppi, con {self.fake.first_name()} che ci ha assistito con grande efficienza.",
                    "I servizi offerti dalla reception sono stati eccellenti, con personale sempre pronto a risolvere ogni esigenza.",
                    f"Abbiamo ricevuto suggerimenti preziosi su ristoranti locali da {self.fake.first_name()} alla reception.",
                    "Il personale della reception ha dimostrato grande attenzione ai dettagli durante tutto il soggiorno.",
                    f"Nonostante il check-in tardivo alle {random.choice(orari_p)}, {self.fake.first_name()} ci ha accolto con un sorriso.",
                ],
                "F&B": [
                    f"Colazione a buffet ricca e varia, fantastici i {random.choice(piatti_c)} e il {random.choice(piatti_c)}.",
                    f"Abbiamo apprezzato la qualità dei piatti serviti a pranzo, con {random.choice(piatti_p)} freschi.",
                    f"Il servizio al ristorante è stato impeccabile, con {self.fake.first_name()} che ci ha consigliato ottimi vini.",
                    f"Il ristorante dell'hotel offre piatti squisiti e {self.fake.first_name()} ci ha serviti con grande garbo.",
                    f"Gli orari della colazione erano flessibili e {self.fake.first_name()} è stato sempre attento e disponibile.",
                    f"Abbiamo apprezzato che {self.fake.first_name()} a colazione abbia preparato opzioni personalizzate per le intolleranze.",
                    f"Il servizio al bar è stato eccellente, con {self.fake.first_name()} che ha preparato cocktail deliziosi.",
                    f"Ottima varietà di bevande al bar, con {self.fake.first_name()} che ci ha consigliato ottimi vini locali.",
                ],
            }
        else:
            titles = [
                "Esperienza deludente sotto diversi aspetti",
                "Pessimo servizio e scarsa attenzione al cliente",
                "Purtroppo non ci siamo proprio",
                "Sconsigliato: rapporto qualità/prezzo pessimo",
                "Molti problemi durante il soggiorno, non torneremo",
                "Servizio inaccettabile e personale poco professionale",
                "Delusione totale",
                f"Esperienza negativa in camera {random.choice(stanze)}",
                "Molti disservizi e poca cura per gli ospiti",
                "Non consiglierei questo hotel a nessuno",
            ]
            pools = {
                "Housekeeping": [
                    f"La camera {random.choice(stanze)} era poco pulita, con polvere evidente sui mobili e bagno trascurato.",
                    "Pulizia davvero approssimativa: abbiamo trovato capelli altrui nel piatto doccia.",
                    f"Il cambio asciugamani è stato saltato per due giorni nella camera {random.choice(stanze)}.",
                    "Abbiamo segnalato un problema con il bagno, ma nessuno è venuto a risolverlo.",
                    f"La camera {random.choice(stanze)} aveva un odore sgradevole e il materasso usurato.",
                    f"La pulizia della camera {random.choice(stanze)} è rimasta insoddisfacente, con lenzuola macchiate.",
                    f"Abbiamo trovato ragnatele e polvere sugli scaffali della camera {random.choice(stanze)}.",
                    f"Il bagno della camera {random.choice(stanze)} era sporco, con sanitari macchiati e calcare nella doccia.",
                    f"La camera {random.choice(stanze)} non era pulita correttamente, con asciugamani sporchi e pavimento appiccicoso.",
                ],
                "Reception": [
                    "Attesa infinita al check-in: oltre 40 minuti di coda con un solo addetto alla reception.",
                    "Al momento del check-out ci hanno addebitato costi extra non dovuti ed errati.",
                    "Il personale della reception è stato scortese e poco disponibile alle nostre richieste.",
                    "Abbiamo segnalato un problema con la prenotazione, ma la reception non ha fornito alcuna soluzione.",
                    "Durante il check-in il personale della reception ci ha trattato con indifferenza.",
                    "Abbiamo riscontrato errori nella prenotazione e la reception non ha mostrato volontà di correggerli.",
                    "Il personale della reception non ha fornito informazioni chiare sui servizi dell'hotel.",
                    "Ho segnalato un problema con la prenotazione e la reception non ha mostrato volontà di risolverlo.",
                    f"Il receptionist {self.fake.first_name()} è stato scortese e poco professionale durante il check-in.",
                    "Abbiamo avuto problemi con la prenotazione online e la reception non ha fornito assistenza adeguata.",
                ],
                "F&B": [
                    f"Colazione di scarsa qualità: i {random.choice(piatti_c)} erano freddi e il buffet spoglio alle {random.choice(orari_m)}.",
                    "Caffè imbevibile dalle macchinette e servizio ai tavoli estremamente lento.",
                    "Il ristorante dell'hotel ha servito piatti mal presentati e poco appetitosi.",
                    f"Abbiamo ordinato {random.choice(piatti_p)} ed è stato servito freddo e poco cotto.",
                    f"Il servizio al ristorante è stato lento e disorganizzato, con {self.fake.first_name()} che ha dimenticato l'ordine.",
                    f"Abbiamo trovato il cibo servito al ristorante poco fresco, con {random.choice(piatti_p)} sotto le attese.",
                    f"Il personale del ristorante era scortese e {self.fake.first_name()} ha dimenticato le bevande ordinate.",
                    f"Problemi con l'ordinazione al ristorante: {self.fake.first_name()} ha confuso i piatti tra due camere.",
                    f"Il servizio al bar è stato lento e {self.fake.first_name()} ha dimenticato di portare le bevande.",
                    "Abbiamo trovato il cibo servito al bar poco fresco e di qualità inferiore.",
                ],
            }

        is_multilabel = random.random() < self.multilabel_prob
        dept_names = sorted(pools.keys())

        if is_multilabel:
            # Ordinamento alfabetico per mantenere coerente il CSV con MultiLabelBinarizer.classes_
            selected_depts = sorted(random.sample(dept_names, 2))
            part1 = random.choice(pools[selected_depts[0]])
            part2 = random.choice(pools[selected_depts[1]])
            body = f"{part1} Inoltre, {part2[0].lower() + part2[1:]}"
            dept_label = ", ".join(selected_depts)
        else:
            selected_dept = random.choice(dept_names)
            body = random.choice(pools[selected_dept])
            dept_label = selected_dept

        title = random.choice(titles)
        return f"TITOLO: {title}\nTESTO: {body}", dept_label

    def generate_with_llm(self, sentiment_target: str) -> tuple[str | None, str | None]:
        """Tenta la generazione tramite LLM; restituisce (None, None) se non disponibile o non parsabile."""
        if self.client is None:
            return None, None

        prompt = (
            f"Scrivi una breve recensione d'hotel in italiano con sentiment {sentiment_target.upper()}.\n"
            "Puoi citare uno o due reparti tra Housekeeping, Reception e F&B.\n"
            "Rispondi ESCLUSIVAMENTE in questo formato:\n"
            "TITOLO: <titolo breve>\n"
            "REPARTI: <uno o due nomi separati da virgola tra Housekeeping, Reception, F&B>\n"
            "TESTO: <testo della recensione>"
        )
        try:
            response = self.client.chat.completions.create(
                messages=[
                    {"role": "system", "content": "Sei un generatore di recensioni sintetiche per dataset NLP."},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=160,
                temperature=0.9,
            )
            raw = response.choices[0].message.content or ""
            t_match = re.search(r"TITOLO:\s*(.*)", raw, re.IGNORECASE)
            d_match = re.search(r"REPARTI:\s*(.*)", raw, re.IGNORECASE)
            b_match = re.search(r"TESTO:\s*(.*)", raw, re.IGNORECASE | re.DOTALL)
            if not (t_match and b_match):
                return None, None

            parsed_depts = sorted({
                d.strip()
                for d in (d_match.group(1) if d_match else "").split(",")
                if d.strip() in VALID_DEPARTMENTS
            })
            dept_str = ", ".join(parsed_depts) if parsed_depts else "Reception"
            return f"TITOLO: {t_match.group(1).strip()}\nTESTO: {b_match.group(1).strip()}", dept_str
        except Exception:
            # In caso di timeout, rate limit o errore API delega al fallback locale
            return None, None

    def generate_records(self, num_samples: int, start_index: int = 1) -> list[dict]:
        """Genera un batch bilanciato di record pronti per DataFrame/CSV."""
        sentiments = ["positivo", "negativo"] * (num_samples // 2)
        if num_samples % 2 != 0:
            sentiments.append(random.choice(["positivo", "negativo"]))
        random.shuffle(sentiments)

        records: list[dict] = []
        for offset, sentiment in enumerate(sentiments):
            raw_output, dept_label = self.generate_with_llm(sentiment)
            if raw_output is None or dept_label is None:
                raw_output, dept_label = self.generate_local_fallback(sentiment)

            t_match = re.search(r"TITOLO:\s*(.*)", raw_output, re.IGNORECASE)
            b_match = re.search(r"TESTO:\s*(.*)", raw_output, re.IGNORECASE | re.DOTALL)
            title = t_match.group(1).strip() if t_match else "Soggiorno in Hotel"
            body = b_match.group(1).strip() if b_match else raw_output.strip()

            records.append({
                "id": f"REV_{start_index + offset:04d}",
                "title": title,
                "body": body,
                "department": dept_label,
                "sentiment": sentiment,
            })

        return records