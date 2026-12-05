# VoxOrder AI — Automated Conversational Order & Customer Support Agent

An end-to-end NLP-powered conversational assistant built for the **Samsung Innovation Campus (SIC) AI Capstone Project**. VoxOrder AI automates order taking, menu inquiries, and customer support FAQs for small businesses and cloud kitchens (**Bean & Byte Cafe**), converting natural-language customer messages into validated JSON orders in real time.

---

## Key Features

* **Multi-Intent Classification:** Classifies incoming user queries into `place_order`, `ask_faq`, or `check_menu` using TF-IDF vectorization paired with Multinomial Naive Bayes and Linear SVM models.
* **Grounded FAQ Retrieval:** Matches customer support questions (store timings, delivery radius, payment options, refund rules) against a local JSON knowledge base using TF-IDF and cosine similarity with a fallback threshold to prevent hallucinated responses.
* **Structured JSON Order Extraction:** Parses item names and quantities from conversational text, validates availability against the store menu, computes subtotals/totals in INR, and outputs structured JSON payloads ready for database or POS integration.
* **Interactive Streamlit UI & Pipeline Inspector:** Provides a real-time chat interface alongside a live telemetry sidebar displaying the predicted intent, generated JSON order payload, and confirmed order history.

---

## Tech Stack & SIC Curriculum Alignment

| Component | Technology / Algorithm | SIC Course Mapping |
| :--- | :--- | :--- |
| **Intent Classification** | TF-IDF (`ngram_range=(1,2)`), Multinomial Naive Bayes, Linear SVM | **Chapters 5 & 7** (Supervised ML & Text Mining) |
| **FAQ Retrieval Engine** | TF-IDF Vectorizer + Cosine Similarity | **Chapter 7** (Vector Space Models & NLP) |
| **Order Slot Extraction** | Rule-based Entity & Quantity Parsing (`re`) + JSON Serialization | **Chapters 7 & 10** (Structured Output Generation) |
| **Frontend & Telemetry** | Streamlit (`st.chat_message`, `st.json`) | **Chapter 11** (CRISP-DM Deployment) |

---

## Project Structure

```text
voxorder_agent/
├── business_data.json      # Store menu items, prices, and FAQ knowledge base
├── intent_dataset.csv      # Labeled utterances for intent classification training
├── train_model.py          # Trains, benchmarks, and exports intent_model.joblib
├── agent_engine.py         # Core NLP routing, FAQ retrieval, and JSON order parser
├── app.py                  # Interactive Streamlit web chat application
└── README.md               # Project documentation
```

---

## How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/KapilSR-cmd/voxorder-agent.git](https://github.com/KapilSR-cmd/voxorder-agent.git)
   cd voxorder-agent
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # Windows PowerShell:
   .\venv\Scripts\Activate.ps1
   # macOS / Linux:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install streamlit scikit-learn pandas joblib
   ```

4. **Train the intent classification model:**
   ```bash
   python train_model.py
   ```
   *Generates `intent_model.joblib` and prints Naive Bayes vs. Linear SVM evaluation metrics.*

5. **Launch the Streamlit application:**
   ```bash
   streamlit run app.py
   ```

---

## Sample Test Prompts

* **Check Menu:** `"Show me the menu"`
* **Customer Support FAQ:** `"What are your delivery charges and timings?"`
* **Place Multi-Item Order:** `"Order 2 margherita pizza and 3 cold coffee"`
* **Out-of-Menu Handling:** `"Order 1 burger"`

### Sample Generated Order JSON
```json
{
  "order_id": "ORD-142510",
  "timestamp": "2026-12-05 14:25:10",
  "status": "CONFIRMED",
  "items": [
    { "item": "Margherita Pizza", "qty": 2, "unit_price": 249, "subtotal": 498 },
    { "item": "Cold Coffee", "qty": 3, "unit_price": 129, "subtotal": 387 }
  ],
  "total_inr": 885
}
```

---

## Future Scope

* **Voice Telephony Integration:** Plugging OpenAI Whisper (Speech-to-Text) and a low-latency Text-to-Speech (TTS) engine onto `agent_engine.py` for live phone call ordering.
* **LLM Fine-Tuning:** Adding a LoRA fine-tuned transformer model (Chapter 10) for complex multi-turn order modifications and custom add-ons.