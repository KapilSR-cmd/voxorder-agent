import io
import re
import json
import hashlib
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from agent_engine import OrderFAQAgent, create_initial_state

try:
    import speech_recognition as sr
    HAS_SR = True
except ImportError:
    HAS_SR = False

st.set_page_config(
    page_title="VoxOrder AI | Voice & Chat Call Agent",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    .hero-banner {
        background: linear-gradient(135deg, #1428A0 0%, #2743D2 100%);
        padding: 1.15rem 1.5rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 0.9rem;
    }
    .hero-banner h2 {
        margin: 0;
        font-size: 1.5rem;
        font-weight: 700;
        color: white;
    }
    .hero-banner p {
        margin: 0.25rem 0 0 0;
        font-size: 0.9rem;
        opacity: 0.92;
    }
    .intent-pill {
        display: inline-block;
        padding: 0.2rem 0.62rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        background-color: #EEF2FF;
        color: #1428A0;
        border: 1px solid #C7D2FE;
        margin-bottom: 0.35rem;
    }
    .stButton > button {
        border-radius: 8px;
        font-size: 0.82rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_agent():
    return OrderFAQAgent()


def transcribe_audio(audio_bytes: bytes) -> tuple[str | None, str | None]:
    if not HAS_SR:
        return None, "Install SpeechRecognition (`pip install SpeechRecognition`) to enable voice transcription."
    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
            audio_data = recognizer.record(source)
        text = recognizer.recognize_google(audio_data)
        return text, None
    except sr.UnknownValueError:
        return None, "Could not understand the audio clearly—please speak closer to the mic and try again."
    except Exception as exc:
        return None, f"Speech recognition error: {exc}"


def speak_text_browser(text: str):
    """Uses browser Web Speech API (zero extra dependencies) so the Call Agent speaks back."""
    clean = re.sub(r"[*_`#>\-•📋🥫📍✅🗑️🛒🎙️]", "", text)
    clean = re.sub(r"\s+", " ", clean).strip()
    safe_json_str = json.dumps(clean)
    components.html(
        f"""
        <script>
            if ('speechSynthesis' in window) {{
                window.speechSynthesis.cancel();
                const utter = new SpeechSynthesisUtterance({safe_json_str});
                utter.rate = 1.05;
                window.speechSynthesis.speak(utter);
            }}
        </script>
        """,
        height=0,
    )


agent = load_agent()
metrics = agent.metrics
best_bench = next(
    (b for b in metrics.get("benchmarks", []) if b["model"] == metrics.get("selected_model")),
    {"test_f1": 0.96, "test_accuracy": 0.96, "latency_ms": 1.2}
)

# Initialize session state
if "agent_state" not in st.session_state:
    st.session_state.agent_state = create_initial_state()
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": agent.handle_greeting(),
            "meta": {"intent": "greeting", "confidence": 1.0, "latency_ms": 0.4}
        }
    ]
if "orders" not in st.session_state:
    st.session_state.orders = []
if "last_debug" not in st.session_state:
    st.session_state.last_debug = {
        "intent": "greeting",
        "confidence": 1.0,
        "latency_ms": 0.4,
        "entities": [],
        "order_json": None
    }
if "queued_prompt" not in st.session_state:
    st.session_state.queued_prompt = None
if "last_audio_hash" not in st.session_state:
    st.session_state.last_audio_hash = None
if "pending_tts" not in st.session_state:
    st.session_state.pending_tts = None

# Hero Banner
st.markdown(f"""
<div class="hero-banner">
    <h2>🎙️ VoxOrder AI — Conversational Voice & Chat Call Agent</h2>
    <p>{agent.data['store_name']} • Stateful Multi-Turn Cart • Sauce & Address Slot-Filling • Live Mic STT + Spoken Call Replies</p>
</div>
""", unsafe_allow_html=True)

# Top KPI Strip
total_revenue = sum(o["billing"]["grand_total_inr"] for o in st.session_state.orders)
active_cart_count = sum(i["qty"] for i in st.session_state.agent_state["cart"])
k1, k2, k3, k4 = st.columns(4)
k1.metric("Production Classifier", metrics.get("selected_model", "Calibrated Linear SVM"))
k2.metric("Holdout Macro-F1", f"{best_bench['test_f1'] * 100:.1f}%", f"{metrics.get('dataset_size', 150)} utterances")
k3.metric("Active Cart Items", f"{active_cart_count} items", f"Slot: {st.session_state.agent_state['pending_slot'] or 'Ready'}")
k4.metric("Confirmed Orders", f"{len(st.session_state.orders)} orders", f"₹{total_revenue} GMV")

st.divider()

chat_col, inspector_col = st.columns([1.42, 1.0], gap="large")

with chat_col:
    hdr_c1, hdr_c2 = st.columns([1.6, 1.0])
    hdr_c1.subheader("📞 Call Agent Console (Voice + Text)")
    tts_enabled = hdr_c2.toggle("🔊 Spoken Voice Replies", value=True)

    # Voice Call Microphone Input
    if hasattr(st, "audio_input"):
        mic_col, hint_col = st.columns([1.4, 1.2])
        with mic_col:
            audio_val = st.audio_input("Speak an FAQ, menu question, or order")
        with hint_col:
            st.info(
                "**Try speaking:**\n"
                "- *\"What are your delivery charges?\"*\n"
                "- *\"Order 1 cold coffee\"*\n"
                "- *\"Also add 1 paneer tikka wrap\"*"
            )

        if audio_val is not None:
            raw_bytes = audio_val.getvalue()
            audio_hash = hashlib.md5(raw_bytes).hexdigest()
            if audio_hash != st.session_state.last_audio_hash:
                st.session_state.last_audio_hash = audio_hash
                with st.spinner("Transcribing voice input..."):
                    spoken_text, err = transcribe_audio(raw_bytes)
                if err:
                    st.warning(err)
                elif spoken_text:
                    st.session_state.queued_prompt = spoken_text

    # Quick Multi-Turn Demo Buttons
    st.caption("Quick Multi-Turn Call Flow Simulation:")
    b1, b2, b3, b4 = st.columns(4)
    if b1.button("1️⃣ Order Coffee", use_container_width=True):
        st.session_state.queued_prompt = "Order 1 cold coffee"
    if b2.button("2️⃣ Add Wrap", use_container_width=True):
        st.session_state.queued_prompt = "Also add 1 paneer tikka wrap"
    if b3.button("3️⃣ Pick Sauce", use_container_width=True):
        st.session_state.queued_prompt = "Mint chutney"
    if b4.button("4️⃣ Confirm Order", use_container_width=True):
        st.session_state.queued_prompt = "Confirm"

    chat_box = st.container(height=370)
    with chat_box:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                if msg["role"] == "assistant" and "meta" in msg:
                    m = msg["meta"]
                    st.markdown(
                        f"<span class='intent-pill'>State/Intent: {m['intent']} • Confidence: {m['confidence']*100:.1f}% • {m['latency_ms']} ms</span>",
                        unsafe_allow_html=True
                    )
                st.markdown(msg["content"])

    typed_prompt = st.chat_input("Type or use the mic above (e.g., 'Order 1 cold coffee', 'What are your timings?')...")
    active_prompt = st.session_state.queued_prompt or typed_prompt

    if active_prompt:
        st.session_state.queued_prompt = None
        st.session_state.messages.append({"role": "user", "content": active_prompt})

        result = agent.process_message(active_prompt, st.session_state.agent_state)
        st.session_state.last_debug = {
            "intent": result["intent"],
            "confidence": result["confidence"],
            "latency_ms": result["latency_ms"],
            "entities": result["entities"],
            "order_json": result["order_json"]
        }
        if result["order_json"]:
            st.session_state.orders.append(result["order_json"])

        st.session_state.messages.append({
            "role": "assistant",
            "content": result["reply"],
            "meta": {
                "intent": result["intent"],
                "confidence": result["confidence"],
                "latency_ms": result["latency_ms"]
            }
        })
        if tts_enabled:
            st.session_state.pending_tts = result["reply"]
        st.rerun()

if st.session_state.pending_tts:
    speak_text_browser(st.session_state.pending_tts)
    st.session_state.pending_tts = None

with inspector_col:
    st.subheader("🛒 Live Cart & AI State Inspector")

    state = st.session_state.agent_state
    dbg = st.session_state.last_debug

    c_a, c_b = st.columns(2)
    c_a.info(f"**Action:** `{dbg['intent']}`")
    c_b.warning(f"**Next Slot:** `{state['pending_slot'] or 'none'}`")

    # Active Pre-Confirmation Cart Box
    st.markdown("### 🛍️ Active Unconfirmed Cart")
    if state["cart"]:
        cart_rows = [
            {
                "Qty": i["qty"],
                "Dish": i["item"],
                "Sauce": (i.get("sauce") or "⏳ Pending...") if i.get("requires_sauce") else "N/A",
                "Subtotal": f"₹{i['qty'] * i['unit_price_inr']}"
            }
            for i in state["cart"]
        ]
        st.dataframe(pd.DataFrame(cart_rows), use_container_width=True, hide_index=True)
        st.caption(f"📍 **Address:** {state['delivery_address'] or '⏳ Not provided yet'}")

        if st.button("🗑️ Clear Active Cart", use_container_width=True):
            st.session_state.agent_state = create_initial_state()
            st.rerun()
    else:
        st.caption("No items in the active cart. Order an item to start building a cart before confirmation.")

    st.divider()

    tab_json, tab_orders, tab_bench = st.tabs(["📦 Confirmed Order JSON", "🧾 Order Ledger", "📊 Model Benchmarks"])

    with tab_json:
        if dbg["order_json"]:
            st.json(dbg["order_json"])
            st.download_button(
                label="⬇️ Download Final Order JSON",
                data=json.dumps(dbg["order_json"], indent=2),
                file_name=f"{dbg['order_json']['order_id']}.json",
                mime="application/json",
                use_container_width=True
            )
        else:
            st.caption("Complete the cart follow-up questions (sauce + address) and say **'Confirm'** to generate the single final Order JSON.")

    with tab_orders:
        if st.session_state.orders:
            ledger_rows = [
                {
                    "Order ID": o["order_id"],
                    "Items": sum(i["qty"] for i in o["items"]),
                    "Address": o["delivery_address"],
                    "Total": f"₹{o['billing']['grand_total_inr']}"
                }
                for o in st.session_state.orders
            ]
            st.dataframe(pd.DataFrame(ledger_rows), use_container_width=True, hide_index=True)
        else:
            st.caption("No confirmed orders yet in this session.")

    with tab_bench:
        if metrics.get("benchmarks"):
            bench_df = pd.DataFrame(metrics["benchmarks"]).rename(columns={
                "model": "Classifier",
                "cv_f1_mean": "5-Fold CV F1",
                "test_accuracy": "Test Acc",
                "test_f1": "Test Macro-F1",
                "latency_ms": "Latency (ms)"
            })
            st.dataframe(bench_df, use_container_width=True, hide_index=True)