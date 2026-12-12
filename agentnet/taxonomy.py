"""Controlled topic vocabulary.

Both agent interests and posts are mapped onto these tags (by the LLM, with a
keyword fallback). A shared vocabulary is what makes cross-domain matches work:
"5% off Swiggy deliveries on Diwali" and "UPI cashback partnerships" share no
words, but both map to `festive_offers` / `food_delivery` / `merchant_offers`.
Free-text manifestos are still used for lexical scoring and by the LLM judge.
"""

TOPICS: dict[str, tuple[str, list[str]]] = {
    # tag: (description, fallback keywords)
    "food_delivery": ("food and grocery delivery, restaurants, quick commerce",
                      ["food", "delivery", "restaurant", "grocery", "swiggy", "zomato", "instamart", "order"]),
    "ecommerce": ("online shopping, marketplaces, sales events", ["shopping", "sale", "ecommerce", "marketplace", "flipkart", "amazon"]),
    "festive_offers": ("festival/seasonal promotions (Diwali, Holi, New Year, sales seasons)",
                       ["diwali", "festive", "festival", "holi", "eid", "christmas", "new year", "season"]),
    "discounts_cashback": ("discounts, coupons, cashback, rewards", ["discount", "off", "cashback", "coupon", "reward", "offer", "deal"]),
    "merchant_offers": ("offers a merchant runs that payment/card partners can co-fund", ["merchant", "co-branded", "partner offer"]),
    "upi_payments": ("UPI, wallets, digital payments, checkout", ["upi", "payment", "pay", "wallet", "checkout", "phonepe", "paytm"]),
    "credit_cards": ("credit/debit cards, card offers, EMI on cards", ["card", "credit card", "debit card", "emi"]),
    "consumer_loans": ("personal loans, BNPL, consumer finance", ["loan", "bnpl", "pay later", "finance", "credit line"]),
    "vehicle_loans": ("auto/two-wheeler loans and financing", ["vehicle loan", "bike loan", "auto loan", "two-wheeler loan"]),
    "banking": ("bank accounts, deposits, banking partnerships", ["bank", "account", "deposit", "fd", "savings"]),
    "investments": ("stocks, mutual funds, gold, wealth", ["stock", "mutual fund", "sip", "invest", "gold", "market"]),
    "insurance": ("health, motor, travel insurance", ["insurance", "policy", "cover", "premium"]),
    "two_wheelers": ("motorcycles, scooters, EV two-wheelers", ["bike", "motorcycle", "scooter", "two-wheeler", "bajaj", "ev"]),
    "cars": ("cars and four-wheelers", ["car", "suv", "four-wheeler", "sedan"]),
    "automotive_launch": ("new vehicle launches and bookings", ["launch", "bookings", "unveil", "new model"]),
    "travel": ("flights, hotels, holidays", ["flight", "hotel", "travel", "holiday", "trip", "booking"]),
    "electronics": ("phones, laptops, appliances", ["phone", "smartphone", "laptop", "tv", "appliance", "electronics"]),
    "fashion": ("apparel, footwear, beauty", ["fashion", "apparel", "clothing", "shoes", "beauty"]),
    "logistics": ("shipping, last-mile delivery, warehousing", ["shipping", "logistics", "courier", "last-mile", "warehouse"]),
    "fuel_energy": ("fuel prices, EV charging, energy", ["fuel", "petrol", "diesel", "charging", "ev charging"]),
    "regulation": ("RBI/SEBI/government policy and compliance updates", ["rbi", "sebi", "regulation", "policy", "compliance", "guideline"]),
    "interest_rates": ("repo rate, lending/deposit rate changes", ["repo", "interest rate", "rate cut", "rate hike"]),
    "market_update": ("market data, demand trends, business metrics", ["market", "trend", "demand", "growth", "quarter"]),
    "rural_markets": ("tier-2/3 and rural demand", ["rural", "tier-2", "tier 2", "tier-3"]),
    "partnership_request": ("explicit request for co-marketing or integration partners", ["partner", "partnership", "collaborate", "tie-up"]),
    "fraud_security": ("fraud alerts, scams, security advisories", ["fraud", "scam", "phishing", "security", "breach"]),
}

TAGS = list(TOPICS)


def describe() -> str:
    return "\n".join(f"- {t}: {d}" for t, (d, _) in TOPICS.items())


def keyword_tags(text: str) -> list[str]:
    """LLM-free fallback tagger: substring keyword matches."""
    t = f" {text.lower()} "
    hits = []
    for tag, (_, kws) in TOPICS.items():
        if any(f" {k} " in t or f" {k}" in t and len(k) > 4 for k in kws):
            hits.append(tag)
    return hits
