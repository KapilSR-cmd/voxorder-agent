import os
import re
import json
import time
from datetime import datetime
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

WORD_NUMBERS = {
    "a": 1, "an": 1, "single": 1, "one": 1,
    "two": 2, "couple": 2, "double": 2,
    "three": 3, "triple": 3,
    "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10
}


def create_initial_state() -> dict:
    """Returns a fresh multi-turn dialogue state for a customer session."""
    return {
        "cart": [],
        "delivery_address": None,
        "pending_slot": None,          # None | "sauce" | "address" | "confirm"
        "pending_sauce_item_id": None
    }


class OrderFAQAgent:
    def __init__(self):
        model_path = os.path.join(BASE_DIR, "intent_model.joblib")
        data_path = os.path.join(BASE_DIR, "business_data.json")
        metrics_path = os.path.join(BASE_DIR, "model_metrics.json")

        self.model = joblib.load(model_path)
        with open(data_path, "r", encoding="utf-8") as f:
            self.data = json.load(f)

        self.metrics = {}
        if os.path.exists(metrics_path):
            with open(metrics_path, "r", encoding="utf-8") as f:
                self.metrics = json.load(f)

        # Build hybrid word+char vectorizer for FAQ semantic retrieval
        self.faq_corpus = [
            f"{item['question']} {item['answer']}" for item in self.data["faqs"]
        ]
        self.faq_vectorizer = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True))
        ])
        self.faq_matrix = self.faq_vectorizer.fit_transform(self.faq_corpus)

        # Precompute sorted (alias, menu_item) pairs longest-first
        self.alias_lookup = []
        self.menu_by_id = {}
        for item in self.data["menu"]:
            self.menu_by_id[item["id"]] = item
            for alias in item.get("aliases", [item["name"].lower()]):
                self.alias_lookup.append((alias.lower(), item))
        self.alias_lookup.sort(key=lambda x: len(x[0]), reverse=True)

    def _normalize_quantities(self, text: str) -> str:
        cleaned = re.sub(r"\ba couple of\b", "2", text.lower())
        tokens = re.findall(r"\w+|[^\w\s]", cleaned)
        normalized = [str(WORD_NUMBERS[t]) if t in WORD_NUMBERS else t for t in tokens]
        return " ".join(normalized)

    def _extract_menu_items(self, text: str) -> list[dict]:
        """Extracts menu items, quantities, and any inline sauce choice from an utterance."""
        norm_text = self._normalize_quantities(text)
        found = []
        seen_ids = set()

        for alias, item in self.alias_lookup:
            if item["id"] in seen_ids:
                continue
            pattern = rf"(?:(\d+)\s+)?\b{re.escape(alias)}\b"
            match = re.search(pattern, norm_text)
            if match:
                qty = int(match.group(1)) if match.group(1) else 1
                qty = max(1, min(qty, 25))
                seen_ids.add(item["id"])

                # Check if user already mentioned a sauce inline (e.g., "wrap with mint chutney")
                inline_sauce = None
                if item.get("requires_sauce"):
                    for opt in item.get("sauce_options", []):
                        if opt.lower() in norm_text:
                            inline_sauce = opt
                            break

                found.append({
                    "item_id": item["id"],
                    "item": item["name"],
                    "category": item["category"],
                    "qty": qty,
                    "unit_price_inr": item["price"],
                    "requires_sauce": item.get("requires_sauce", False),
                    "sauce": inline_sauce
                })
        return found

    def _calculate_billing(self, cart: list[dict]) -> dict:
        items_subtotal = sum(i["qty"] * i["unit_price_inr"] for i in cart)
        policy = self.data["delivery_policy"]
        delivery_fee = 0 if (items_subtotal == 0 or items_subtotal >= policy["free_above_inr"]) else policy["fee_inr"]
        return {
            "items_subtotal_inr": items_subtotal,
            "delivery_fee_inr": delivery_fee,
            "free_delivery_applied": items_subtotal >= policy["free_above_inr"],
            "grand_total_inr": items_subtotal + delivery_fee
        }

    def _format_cart_lines(self, cart: list[dict]) -> str:
        lines = []
        for i in cart:
            sauce_tag = f" *(Sauce: {i['sauce']})*" if i.get("requires_sauce") and i.get("sauce") else ""
            lines.append(
                f"- **{i['qty']}x {i['item']}**{sauce_tag} — ₹{i['qty'] * i['unit_price_inr']}"
            )
        return "\n".join(lines)

    def _determine_next_prompt(self, state: dict, prefix_msg: str) -> str:
        """Checks missing slots (sauce -> address -> final confirmation) and builds the next Call Agent prompt."""
        cart = state["cart"]
        if not cart:
            state["pending_slot"] = None
            state["pending_sauce_item_id"] = None
            return prefix_msg + "\n\nYour cart is currently empty. Ask for our menu or tell me what you'd like to order!"

        # 1. Check if any dish in cart still requires a sauce choice
        for entry in cart:
            if entry.get("requires_sauce") and not entry.get("sauce"):
                item_meta = self.menu_by_id[entry["item_id"]]
                options_str = ", ".join(item_meta.get("sauce_options", []))
                state["pending_slot"] = "sauce"
                state["pending_sauce_item_id"] = entry["item_id"]
                return (
                    f"{prefix_msg}\n\n"
                    f"🥫 **Follow-up:** What **sauce or dip** would you like with your **{entry['item']}**?\n"
                    f"*Available options: {options_str}*"
                )

        # 2. Check if delivery address is still missing
        state["pending_sauce_item_id"] = None
        if not state.get("delivery_address"):
            state["pending_slot"] = "address"
            bill = self._calculate_billing(cart)
            return (
                f"{prefix_msg}\n\n"
                f"📍 **Follow-up:** Would you like to add anything else, or please share your **delivery address** to proceed? "
                f"*(Current cart subtotal: **₹{bill['items_subtotal_inr']}**)*"
            )

        # 3. All slots filled -> Ask for explicit order confirmation before generating Order ID
        state["pending_slot"] = "confirm"
        bill = self._calculate_billing(cart)
        delivery_text = (
            "FREE (Order above ₹299)"
            if bill["free_delivery_applied"]
            else f"₹{bill['delivery_fee_inr']}"
        )
        return (
            f"{prefix_msg}\n\n"
            f"📋 **Please Review & Confirm Your Order:**\n"
            f"{self._format_cart_lines(cart)}\n"
            f"- **Delivery Address:** {state['delivery_address']}\n"
            f"- **Delivery Fee:** {delivery_text}\n"
            f"- **Grand Total:** **₹{bill['grand_total_inr']}**\n\n"
            f"Say **\"Confirm\"** to place this order, or tell me if you'd like to add or remove items!"
        )

    def handle_greeting(self) -> str:
        store = self.data["store_name"]
        return (
            f"Hello! Thanks for calling **{store}** 🎙️ How can I help you today?\n\n"
            "You can speak into the mic or type naturally to:\n"
            "- **Ask any FAQ:** *\"What are your delivery charges and closing time?\"*\n"
            "- **Browse the menu:** *\"What's good to eat here?\"* or *\"Got any cold beverages?\"*\n"
            "- **Build an order step-by-step:** *\"Order 1 cold coffee\"*, then add more items before confirming!"
        )

    def handle_menu_query(self, query: str) -> tuple[str, list]:
        q = query.lower()
        menu = self.data["menu"]

        specific_matches = []
        seen_ids = set()
        for alias, item in self.alias_lookup:
            if re.search(rf"\b{re.escape(alias)}\b", q) and item["id"] not in seen_ids:
                specific_matches.append(item)
                seen_ids.add(item["id"])

        if specific_matches:
            lines = [
                f"- **{m['name']}** (`{m['category']}`) — **₹{m['price']}**\n  _{m['description']}_"
                for m in specific_matches
            ]
            reply = (
                "Here are the details for the item you asked about:\n\n"
                + "\n".join(lines)
                + "\n\nWould you like me to add any of these to your cart?"
            )
            return reply, [m["name"] for m in specific_matches]

        filtered = menu
        header = f"### {self.data['store_name']} — Full Menu"

        if any(w in q for w in ["drink", "beverage", "cold", "hot", "sip", "thirsty"]):
            filtered = [m for m in menu if m["category"] == "Beverages"]
            header = f"### {self.data['store_name']} — Beverages Menu"
        elif any(w in q for w in ["dessert", "sweet", "side", "snack"]):
            filtered = [m for m in menu if m["category"] == "Sides & Desserts"]
            header = f"### {self.data['store_name']} — Sides & Desserts"

        grouped = {}
        for item in filtered:
            grouped.setdefault(item["category"], []).append(item)

        sections = [header]
        for category, items in grouped.items():
            sections.append(f"\n**{category}**")
            for it in items:
                badges = " • ".join(t.upper() for t in it.get("tags", []))
                sauce_note = " • Choice of Sauce" if it.get("requires_sauce") else ""
                sections.append(
                    f"- **{it['name']}** — **₹{it['price']}** `[{badges}{sauce_note}]`\n  _{it['description']}_"
                )

        policy = self.data["delivery_policy"]
        sections.append(
            f"\n*Orders above **₹{policy['free_above_inr']}** get **FREE delivery**!*"
        )
        return "\n".join(sections), [it["name"] for it in filtered]

    def retrieve_faq(self, query: str) -> tuple[str, float]:
        query_vec = self.faq_vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.faq_matrix).flatten()
        best_idx = int(similarities.argmax())
        best_score = float(similarities[best_idx])

        if best_score < 0.12:
            fallback = (
                "I couldn't find an exact policy match for that question. "
                "You can ask about store timings, delivery charges, UPI or cash payments, "
                "cancellations, or Jain options, or call +91-98765-43210."
            )
            return fallback, round(best_score, 3)

        return self.data["faqs"][best_idx]["answer"], round(best_score, 3)

    def process_message(self, user_text: str, state: dict) -> dict:
        t0 = time.perf_counter()
        text_lower = user_text.strip().lower()

        probs = self.model.predict_proba([user_text])[0]
        classes = self.model.classes_
        best_idx = int(probs.argmax())
        intent = str(classes[best_idx])
        confidence = round(float(probs[best_idx]), 4)

        extracted_items = self._extract_menu_items(user_text)
        is_remove_cmd = any(w in text_lower for w in ["remove", "delete", "drop", "take off"])
        is_clear_cmd = any(p in text_lower for p in ["clear cart", "empty cart", "cancel cart", "reset cart"])
        is_view_cart = any(p in text_lower for p in ["my cart", "show cart", "what is in my cart", "current cart"])
        is_confirm_cmd = bool(re.search(r"\b(confirm|yes|yeah|yep|go ahead|place it|place order|book it|proceed|ok confirm|sure)\b", text_lower))

        # ------------------------------------------------------------------
        # 1. Cart Clear / View Commands
        # ------------------------------------------------------------------
        if is_clear_cmd:
            state["cart"] = []
            state["delivery_address"] = None
            state["pending_slot"] = None
            state["pending_sauce_item_id"] = None
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "intent": "cart_cleared",
                "confidence": 1.0,
                "reply": "🗑️ Your active cart has been cleared. Tell me whenever you'd like to start a new order!",
                "order_json": None,
                "entities": [],
                "latency_ms": latency_ms
            }

        if is_view_cart:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if not state["cart"]:
                reply = "🛒 Your cart is currently empty."
            else:
                bill = self._calculate_billing(state["cart"])
                reply = (
                    f"🛒 **Your Active Cart:**\n{self._format_cart_lines(state['cart'])}\n"
                    f"- **Subtotal:** ₹{bill['items_subtotal_inr']}"
                )
            return {
                "intent": "view_cart",
                "confidence": 1.0,
                "reply": reply,
                "order_json": None,
                "entities": [f"{i['qty']}x {i['item']}" for i in state["cart"]],
                "latency_ms": latency_ms
            }

        # ------------------------------------------------------------------
        # 2. Removing an Item from the Active Cart
        # ------------------------------------------------------------------
        if is_remove_cmd and extracted_items:
            removed_names = []
            for rem in extracted_items:
                before = len(state["cart"])
                state["cart"] = [c for c in state["cart"] if c["item_id"] != rem["item_id"]]
                if len(state["cart"]) < before:
                    removed_names.append(rem["item"])
            prefix = (
                f"Removed **{', '.join(removed_names)}** from your cart."
                if removed_names
                else "That item wasn't in your cart."
            )
            reply = self._determine_next_prompt(state, prefix)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "intent": "modify_cart",
                "confidence": max(confidence, 0.90),
                "reply": reply,
                "order_json": None,
                "entities": removed_names,
                "latency_ms": latency_ms
            }

        # ------------------------------------------------------------------
        # 3. Adding Items to the Active Cart (Works at ANY stage before confirm)
        # ------------------------------------------------------------------
        has_order_verb = any(
            w in text_lower for w in ["order", "add", "get", "grab", "want", "buy", "send", "give", "include", "also", "take", "have", "need"]
        )
        has_qty_prefix = bool(re.search(r"\b\d+\b", self._normalize_quantities(user_text)))

        if extracted_items and (intent == "place_order" or has_order_verb or has_qty_prefix):
            added_labels = []
            for new_it in extracted_items:
                existing = next((c for c in state["cart"] if c["item_id"] == new_it["item_id"]), None)
                if existing:
                    existing["qty"] += new_it["qty"]
                    if new_it.get("sauce"):
                        existing["sauce"] = new_it["sauce"]
                else:
                    state["cart"].append(new_it)
                added_labels.append(f"{new_it['qty']}x {new_it['item']}")

            prefix = f"🛒 Added **{', '.join(added_labels)}** to your cart!"
            reply = self._determine_next_prompt(state, prefix)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "intent": "add_to_cart",
                "confidence": max(confidence, 0.90),
                "reply": reply,
                "order_json": None,
                "entities": added_labels,
                "latency_ms": latency_ms
            }

        # ------------------------------------------------------------------
        # 4. Mid-Order Context Switching: Answer FAQ or Menu Query Without Losing Cart
        # ------------------------------------------------------------------
        if intent == "ask_faq" and confidence >= 0.55 and state["pending_slot"] != "address":
            faq_ans, sim_score = self.retrieve_faq(user_text)
            if state["cart"] and state["pending_slot"]:
                faq_ans += f"\n\n*(Your cart with {len(state['cart'])} item(s) is saved—just answer the previous prompt whenever you're ready!)*"
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "intent": "ask_faq",
                "confidence": confidence,
                "reply": faq_ans,
                "order_json": None,
                "entities": [f"FAQ Similarity: {sim_score}"],
                "latency_ms": latency_ms
            }

        if intent == "check_menu" and confidence >= 0.55 and state["pending_slot"] not in ("sauce", "address"):
            menu_reply, matched_items = self.handle_menu_query(user_text)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "intent": "check_menu",
                "confidence": confidence,
                "reply": menu_reply,
                "order_json": None,
                "entities": matched_items,
                "latency_ms": latency_ms
            }

        # ------------------------------------------------------------------
        # 5. Active Multi-Turn Slot Filling (Sauce -> Address -> Final Confirm)
        # ------------------------------------------------------------------
        if state["pending_slot"] == "sauce" and state["pending_sauce_item_id"]:
            target = next((c for c in state["cart"] if c["item_id"] == state["pending_sauce_item_id"]), None)
            if target:
                item_meta = self.menu_by_id[target["item_id"]]
                options = item_meta.get("sauce_options", [])
                chosen_sauce = next((opt for opt in options if opt.lower() in text_lower), None)
                if not chosen_sauce:
                    if "no" in text_lower or "none" in text_lower or "skip" in text_lower:
                        chosen_sauce = "No Sauce"
                    else:
                        chosen_sauce = user_text.strip().title()

                target["sauce"] = chosen_sauce
                prefix = f"🥫 Paired **{chosen_sauce}** with your **{target['item']}**!"
                reply = self._determine_next_prompt(state, prefix)
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return {
                    "intent": "slot_fill_sauce",
                    "confidence": 0.98,
                    "reply": reply,
                    "order_json": None,
                    "entities": [f"Sauce: {chosen_sauce}"],
                    "latency_ms": latency_ms
                }

        if state["pending_slot"] == "address":
            # Guard against user asking an FAQ while on the address step
            if intent == "ask_faq" and confidence >= 0.70:
                faq_ans, sim_score = self.retrieve_faq(user_text)
                faq_ans += "\n\n📍 *(Whenever you're ready, please share your **delivery address** to continue checkout.)*"
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return {
                    "intent": "ask_faq",
                    "confidence": confidence,
                    "reply": faq_ans,
                    "order_json": None,
                    "entities": [f"FAQ Similarity: {sim_score}"],
                    "latency_ms": latency_ms
                }

            clean_addr = re.sub(r"^(my address is|deliver to|address is|at|to)\s+", "", user_text.strip(), flags=re.IGNORECASE)
            state["delivery_address"] = clean_addr
            prefix = f"📍 Delivery address saved: **{clean_addr}**."
            reply = self._determine_next_prompt(state, prefix)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "intent": "slot_fill_address",
                "confidence": 0.98,
                "reply": reply,
                "order_json": None,
                "entities": [f"Address: {clean_addr}"],
                "latency_ms": latency_ms
            }

        if state["pending_slot"] == "confirm" and state["cart"]:
            if is_confirm_cmd:
                bill = self._calculate_billing(state["cart"])
                final_items = []
                for c in state["cart"]:
                    entry = {
                        "item_id": c["item_id"],
                        "item": c["item"],
                        "category": c["category"],
                        "qty": c["qty"],
                        "unit_price_inr": c["unit_price_inr"],
                        "subtotal_inr": c["qty"] * c["unit_price_inr"]
                    }
                    if c.get("requires_sauce"):
                        entry["sauce"] = c.get("sauce") or "No Sauce"
                    final_items.append(entry)

                order_json = {
                    "order_id": f"ORD-{datetime.now().strftime('%H%M%S')}",
                    "store": self.data["store_name"],
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "status": "CONFIRMED",
                    "delivery_address": state["delivery_address"],
                    "items": final_items,
                    "billing": bill
                }

                # Reset active cart after generating the single consolidated Order ID
                state["cart"] = []
                state["delivery_address"] = None
                state["pending_slot"] = None
                state["pending_sauce_item_id"] = None

                reply = (
                    f"✅ **Order {order_json['order_id']} Confirmed!**\n\n"
                    f"- **Delivering To:** {order_json['delivery_address']}\n"
                    f"- **Grand Total:** **₹{bill['grand_total_inr']}**\n"
                    f"- **Estimated Arrival:** {self.data['delivery_policy']['estimated_mins']}\n\n"
                    "Your single consolidated Order JSON is ready in the right inspector panel!"
                )
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return {
                    "intent": "order_confirmed",
                    "confidence": 1.0,
                    "reply": reply,
                    "order_json": order_json,
                    "entities": [order_json["order_id"]],
                    "latency_ms": latency_ms
                }
            else:
                reply = (
                    "Your order is waiting for confirmation. Say **\"Confirm\"** to place it, "
                    "tell me an item to **add/remove**, or say **\"Clear cart\"** to cancel."
                )
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return {
                    "intent": "awaiting_confirmation",
                    "confidence": 0.90,
                    "reply": reply,
                    "order_json": None,
                    "entities": [],
                    "latency_ms": latency_ms
                }

        # ------------------------------------------------------------------
        # 6. General Greeting / FAQ / Menu / Fallback
        # ------------------------------------------------------------------
        if intent == "greeting":
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "intent": "greeting",
                "confidence": confidence,
                "reply": self.handle_greeting(),
                "order_json": None,
                "entities": [],
                "latency_ms": latency_ms
            }

        if intent == "check_menu":
            reply, matched_items = self.handle_menu_query(user_text)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "intent": "check_menu",
                "confidence": confidence,
                "reply": reply,
                "order_json": None,
                "entities": matched_items,
                "latency_ms": latency_ms
            }

        if intent == "ask_faq":
            reply, sim_score = self.retrieve_faq(user_text)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "intent": "ask_faq",
                "confidence": confidence,
                "reply": reply,
                "order_json": None,
                "entities": [f"FAQ Similarity: {sim_score}"],
                "latency_ms": latency_ms
            }

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "intent": intent,
            "confidence": confidence,
            "reply": "I didn't catch which menu item you wanted. Ask **\"What's on the menu?\"** to see our dishes and drinks!",
            "order_json": None,
            "entities": [],
            "latency_ms": latency_ms
        }