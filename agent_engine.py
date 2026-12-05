import json
import re
from datetime import datetime
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class OrderFAQAgent:
    def __init__(self):
        self.model = joblib.load("intent_model.joblib")
        with open("business_data.json", "r", encoding="utf-8") as f:
            self.data = json.load(f)

        # Prepare TF-IDF vectorizer for FAQ retrieval
        self.faq_questions = [item["question"] for item in self.data["faqs"]]
        self.faq_vectorizer = TfidfVectorizer(stop_words="english")
        self.faq_matrix = self.faq_vectorizer.fit_transform(self.faq_questions)

    def retrieve_faq(self, query: str) -> str:
        query_vec = self.faq_vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.faq_matrix).flatten()
        best_idx = similarities.argmax()
        if similarities[best_idx] < 0.15:
            return "I'm not sure about that policy. Please contact our support desk at +91-9876543210."
        return self.data["faqs"][best_idx]["answer"]

    def extract_order(self, query: str) -> dict:
        text = query.lower()
        ordered_items = []
        total_amount = 0

        for item_name, price in self.data["menu"].items():
            if item_name in text:
                # Look for a number immediately preceding the item name; default to 1
                match = re.search(rf"(\d+)\s+{re.escape(item_name)}", text)
                qty = int(match.group(1)) if match else 1
                subtotal = qty * price
                total_amount += subtotal
                ordered_items.append({
                    "item": item_name.title(),
                    "qty": qty,
                    "unit_price": price,
                    "subtotal": subtotal
                })

        if not ordered_items:
            return {"status": "empty", "items": [], "total": 0}

        order_record = {
            "order_id": f"ORD-{datetime.now().strftime('%H%M%S')}",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "status": "CONFIRMED",
            "items": ordered_items,
            "total_inr": total_amount
        }
        return order_record

    def process_message(self, user_text: str) -> dict:
        intent = self.model.predict([user_text])[0]

        if intent == "check_menu":
            menu_lines = [f"- **{k.title()}**: ₹{v}" for k, v in self.data["menu"].items()]
            reply = "Here is our current menu:\n" + "\n".join(menu_lines)
            return {"intent": intent, "reply": reply, "order_json": None}

        if intent == "ask_faq":
            reply = self.retrieve_faq(user_text)
            return {"intent": intent, "reply": reply, "order_json": None}

        # Default: place_order
        order_json = self.extract_order(user_text)
        if order_json["status"] == "empty":
            reply = "I couldn't find those items on our menu. Type **'show menu'** to see what's available!"
            return {"intent": intent, "reply": reply, "order_json": None}

        items_summary = ", ".join([f"{i['qty']}x {i['item']}" for i in order_json["items"]])
        reply = (
            f"Order **{order_json['order_id']}** confirmed! "
            f"Items: {items_summary}. **Total: ₹{order_json['total_inr']}**."
        )
        return {"intent": intent, "reply": reply, "order_json": order_json}