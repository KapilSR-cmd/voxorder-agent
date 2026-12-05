import streamlit as st
from agent_engine import OrderFAQAgent

st.set_page_config(page_title="VoxOrder AI | Order & FAQ Agent", layout="wide")

@st.cache_resource
def load_agent():
    return OrderFAQAgent()

agent = load_agent()

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Welcome to **Bean & Byte Cafe**! Ask me about our menu, delivery policies, or place an order directly."}
    ]
if "orders" not in st.session_state:
    st.session_state.orders = []
if "last_debug" not in st.session_state:
    st.session_state.last_debug = {"intent": "None", "order_json": None}

# Sidebar: Live System Telemetry & Confirmed Orders
with st.sidebar:
    st.header("AI Pipeline Inspector")
    st.metric("Last Detected Intent", st.session_state.last_debug["intent"])

    st.subheader("Structured Order JSON")
    if st.session_state.last_debug["order_json"]:
        st.json(st.session_state.last_debug["order_json"])
    else:
        st.caption("Place an order in chat to inspect the generated JSON payload.")

    st.divider()
    st.subheader(f"Confirmed Orders ({len(st.session_state.orders)})")
    for order in st.session_state.orders:
        st.success(f"{order['order_id']} — ₹{order['total_inr']}")

# Main Chat Interface
st.title("Bean & Byte Cafe — Automated Order & Support Agent")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Type an order or support question (e.g., 'Order 2 cold coffee and 1 garlic bread')"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    result = agent.process_message(prompt)
    st.session_state.last_debug = {
        "intent": result["intent"],
        "order_json": result["order_json"]
    }
    if result["order_json"]:
        st.session_state.orders.append(result["order_json"])

    st.session_state.messages.append({"role": "assistant", "content": result["reply"]})
    with st.chat_message("assistant"):
        st.markdown(result["reply"])
    st.rerun()