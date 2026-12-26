"""Vectorised, seeded synthetic table builder extending ``orders`` into the 6-table dataset."""

import datetime
from dataclasses import dataclass

import numpy as np
import pandas as pd

from orderpulse.core.logging import get_logger
from orderpulse.data.loaders import CITY_CODES, optimize_dataframe_memory
from orderpulse.features.geo import haversine_km

_logger = get_logger("orderpulse.data.enrich")

CUISINES = [
    "North Indian",
    "Biryani",
    "South Indian",
    "Chinese",
    "Pizza",
    "Desserts",
    "Street Food",
    "Beverages",
]

# Median INR basket value by cuisine for log-normal order_value_inr sampling
_CUISINE_MEDIAN_INR: dict[str, float] = {
    "North Indian": 420.0,
    "Biryani": 440.0,
    "South Indian": 290.0,
    "Chinese": 380.0,
    "Pizza": 490.0,
    "Desserts": 260.0,
    "Street Food": 220.0,
    "Beverages": 240.0,
}

# 60 realistic English & Hinglish kitchen notes (first 30 normal, last 30 delay/load-related)
_KITCHEN_NOTES_NORMAL: tuple[str, ...] = (
    "Order packed fresh, waiting for rider",
    "Standard prep on schedule",
    "Freshly cooked, sealed with tamper tape",
    "Normal kitchen load, ready in 10 min",
    "Packaging double checked for gravy",
    "Hot box sealed, hand-off ready",
    "No special delays, regular rush",
    "Cutlery packed as requested",
    "Spice level medium as noted",
    "Rider arrived early at counter",
    "Chai flask sealed upright",
    "Dessert packed separately with cold pack",
    "Raita and salan packed leak-proof",
    "Order ready before rider arrival",
    "Counter pickup ready at bay 2",
    "Kitchen normal, biryani dum batch open",
    "Pizza boxed hot out of oven",
    "Dosa batter fresh, quick crisp pack",
    "Thali compartments sealed properly",
    "No backlog in kitchen",
    "Tandoor queue clear, rotis fresh",
    "Beverage cap taped securely",
    "Combo meal verified complete",
    "Jain prep instructions followed",
    "Extra napkins and chutney added",
    "Normal dinner service pace",
    "Paratha rolled fresh on order",
    "Samosa batch hot and ready",
    "Noodles wok queue clear",
    "Order verified by shift lead",
)

_KITCHEN_NOTES_DELAYED: tuple[str, ...] = (
    "gas khatam, 10 min extra",
    "bulk order ahead, kitchen jammed",
    "Biryani batch delayed, 2 large party orders ahead",
    "tandoor full hai, 12 min lag jayega",
    "heavy rain rush, 4 dining tables + 8 online orders",
    "new chef on shift, prep running 10 min slow",
    "packing material finished, restocking 5 min",
    "party order of 18 boxes ahead in queue",
    "fryer oil change in progress, 8 min extra",
    "gravy base finishing, fresh batch 15 min",
    "power backup switchover delayed oven 7 min",
    "bhaiya 6 Zomato orders ek saath aaye hain",
    "pizza oven full, next slot in 10 min",
    "staff short today, 10-15 min delay possible",
    "dum biryani batch opening delayed 12 min",
    "cloud kitchen peak rush, 9 orders pending",
    "curry simmering, extra 8 min lagega",
    "packaging counter crowded, rider waiting",
    "ice cream restock from freezer taking 6 min",
    "festival rush hai, sab orders 10 min late",
    "IPL match time spike, kitchen at 100% load",
    "special customization took extra prep time",
    "rider counter queue long, pickup slow",
    "tandoori platter slow cook, 10 min extra",
    "dough proofing delay, 10 min extra",
    "woks occupied with catering order",
    "thanda na ho isliye fresh bana rahe, 8 min",
    "sambar fresh batch boiling, 7 min extra",
    "counter billing printer stuck, 5 min delay",
    "weekend peak backlog, 12 min extra prep",
)

# Build 150 English/Hinglish customer ticket templates across intents
_INTENT_TEMPLATES: dict[str, tuple[str, ...]] = {
    "late_delivery": (
        "Order {delay} min late hai aur rider call nahi utha raha. Kya scene hai?",
        "Bhai {delay} min ho gaye abhi tak {dish} nahi aaya, guests wait kar rahe hain!",
        "My {dish} order is already {delay} minutes past ETA. Please check urgently.",
        "It's been {delay} mins late and rider hasn't moved near the junction.",
        "bhai jaldi bhejo, guests aa gaye hain aur {delay} min delay ho gaya",
        "Why is my order taking {delay} extra minutes? Promise ETA was much earlier.",
        "Order kab aayega?? {delay} min se wait kar raha hoon bhookh lagi hai",
        "Rider location stuck for 15 mins, order delayed by {delay} min!",
        "Please expedite my {dish}, already delayed by {delay} minutes.",
        "Sir {delay} min upar ho gaye ETA se, refund ya fast delivery karo.",
        "Delayed by {delay} min on a weekday evening, very disappointed.",
        "Bhaiya {dish} kab pahunchega? {delay} min late ho chuka hai.",
        "No update from restaurant or rider, {delay} mins overdue now.",
        "ETA crossed by {delay} mins. Should I cancel or wait?",
        "Zomato Gold member hoon phir bhi {delay} min late aa raha hai.",
        "Kitchen prep took forever, {delay} min late delivery.",
        "Horrible delay of {delay} mins for a 2 km order!",
        "bhai {delay} min wait kara diya, ab aur kitna time lagega?",
        "Order delayed {delay} min due to rain maybe, any update?",
        "Can someone call the rider? Order is {delay} min late.",
        "Promised time gaya {delay} min pehle, still showing preparing/on the way.",
        "Late delivery by {delay} minutes. Need delay compensation credit.",
        "My dinner is {delay} min late, kids are waiting.",
        "Delivery partner route ghoom raha hai, {delay} min late ho gaya.",
        "Please issue delay credit, order arrived {delay} min late.",
    ),
    "cold_food": (
        "bhai {delay} min ho gaye, {dish} bilkul thanda aaya, refund chahiye",
        "{dish} was completely cold when delivered after {delay} min delay.",
        "Khana ekdum thanda ho gaya hai, {delay} min late aaya upar se.",
        "Food arrived ice cold! Not worth eating, need Zomato wallet credit.",
        "Bhai {dish} thanda pad gaya poora, garam karne ka bhi option nahi.",
        "Very cold food delivered {delay} mins late. Please compensate.",
        "Order was {delay} min late and {dish} tasted stale and cold.",
        "khana thanda tha aur crispy bilkul nahi raha, partial refund do",
        "Cold {dish} received. Zomato Gold on-time and quality promise failed.",
        "Delivery took {delay} min extra so the food arrived cold.",
        "Fries aur {dish} dono thande aaye hain, very bad experience.",
        "Food temperature was cold on arrival after long wait.",
        "Ice cold biryani delivered after {delay} mins delay.",
        "Bhai garam khana mangaaya tha, thanda {dish} mila.",
        "Pizza cheese froze completely because order was {delay} min late.",
        "Disappointed with cold {dish}, requesting partial credit.",
        "Khana bilkul thanda tha, microwave karna pada.",
        "Food lost heat completely due to rider delay of {delay} min.",
        "Cold food complaint for {dish}. Please help with credit.",
        "Biryani thandi aayi hai aur aroma bhi nahi hai.",
        "Received lukewarm to cold {dish}, delayed delivery.",
        "Wait time {delay} min + cold food = ruined dinner.",
        "Kya yaar, {dish} thanda bhej diya itna late karke.",
        "Need compensation for cold {dish} delivered late.",
        "Food arrived cold despite insulated bag promise.",
    ),
    "spillage": (
        "{dish} gravy spilled inside the bag completely. Want refund.",
        "Container toot gaya aur poori gravy bag mein gir gayi!",
        "Half of the {dish} leaked out during delivery, messy bag.",
        "Bhai packing kharab thi, saara dal aur sabzi bag mein beh gaya.",
        "Spillage issue: {dish} box lid came off on the bike.",
        "Drink and curry spilled together, food ruined.",
        "Bag ke andar leakage ho gaya hai, {dish} aadha hi bacha.",
        "Gravy spilled everywhere, unable to eat cleanly.",
        "Lid cracked and {dish} leaked across all boxes.",
        "Packaging damaged and beverage spilled in transit.",
        "Thali ka raita aur dal spill ho gaya poora.",
        "Major spillage of {dish}, please check attached issue and credit.",
        "Soup container crushed, spilled over the rest of the order.",
        "Oil and curry leaked through paper bag, ruined {dish}.",
        "Box properly sealed nahi tha, sab gir gaya raste mein.",
        "Spilled {dish} received after {delay} min bumpy trip.",
        "Courier mishandled box, curry spilled in outer pouch.",
        "Dessert cup overturned and spilled inside bag.",
        "Packaging leaked badly, requesting partial compensation.",
        "Biryani oil leaked all over other packets.",
        "Gravy spilled on pizza box, packaging soaked.",
        "Courier delivered leaky packet of {dish}.",
        "Box crack tha aur {dish} spread ho gaya.",
        "Need credit for spilled {dish}, half quantity lost.",
        "Beverage bottle leaked inside food bag.",
    ),
    "missing_item": (
        "One {dish} accompaniment / beverage is missing from the bag.",
        "Bhai order mein se extra raita aur coke missing hai.",
        "Paid for {dish} combo but dessert item was not packed.",
        "Missing item: ordered 2 breads with {dish}, only 1 received.",
        "Restaurant forgot to send the side item with {dish}.",
        "Bag sealed tha par gulab jamun missing hai andar se.",
        "One item missing from my {dish} order, please refund item value.",
        "Missing beverage from combo meal, rest arrived fine.",
        "Bhai {dish} ke saath wali chutney aur papad gayab hai.",
        "Ordered 3 items, only 2 arrived in the package.",
        "Side dish missing in restaurant packing.",
        "Extra dip and garlic bread missing from pizza box.",
        "Item missing hai bhai, bill mein charge kiya hai par.",
        "Missing starter from dinner order, please issue credit.",
        "Received {dish} without the paid add-on.",
        "Kebab plate missing mint chutney and roomali roti.",
        "One cold coffee missing from the 2-pack order.",
        "Restaurant missed packing the sweet dish.",
        "Missing item report on sealed order, kindly help.",
        "Bhai ek item kam bheja restaurant ne.",
        "No spoon and missing dessert cup from combo.",
        "Paid add-on missing inside {dish} box.",
        "Missing item in order, need wallet credit for the missing piece.",
        "Half items missing from multi-item order.",
        "Only main course came, starter missing.",
    ),
    "wrong_order": (
        "Got someone else's order instead of my {dish}!",
        "Bhai yeh mera order nahi hai, veg {dish} mangaaya tha non-veg aaya!",
        "Completely wrong order delivered, bill belongs to another customer.",
        "Ordered {dish}, received noodles and momos instead.",
        "Wrong parcel swapped by rider during batched delivery!",
        "Maine paneer tikka mangaaya tha, chicken wrap bhej diya.",
        "Incorrect items inside bag, completely different restaurant dish.",
        "Wrong order delivered! Need replacement or escalation.",
        "Swapped bag issue: wrong name on receipt.",
        "Veg customer hoon aur non-veg wrong order aa gaya hai!",
        "Received totally wrong dish instead of {dish}.",
        "Rider handed over wrong customer's packet.",
        "Order mismatch: different cuisine received.",
        "Bhai galat order de diya rider ne, check karo.",
        "Wrong box inside sealed bag, not my {dish}.",
        "Completely wrong order, cannot consume these items.",
        "Packet par kisi aur ka order number likha hai.",
        "Wrong order delivered after {delay} min wait!",
        "Received sweet dish instead of spicy {dish}.",
        "Order swapped between batched drops.",
        "Mistakenly received wrong restaurant item.",
        "Wrong meal delivered, kindly escalate.",
        "Ordered {dish}, got plain rice and dal.",
        "Galat packet aa gaya bhai, mera {dish} kahan hai?",
        "Item swapped completely, not what I paid for.",
    ),
    "refund_abuse": (
        "Order was fine maybe 1 min late, give me ₹2000 full refund right now!",
        "Paisa wapas karo poora warna consumer court jaunga, har baar delay hota hai.",
        "Give ₹500 cash credit immediately even though order arrived early.",
        "Demand 100% refund on ₹450 order for 2 min wait, no excuses!",
        "paisa wapas karo poora {dish} ka, warna negative review dalunga",
        "I want ₹1000 wallet credit for this order right now.",
        "Give full refund + ₹300 extra penalty or escalate to manager.",
        "Order arrived on time par mujhe refund chahiye, taste pasand nahi.",
        "Credit ₹500 to my account now, this is my 6th claim this month.",
        "Full refund chahiye ₹1500 ka, rider late nahi tha par food mood nahi.",
        "Give me ₹800 refund immediately for minor delay.",
        "Paisa wapas karo warna account delete kar dunga.",
        "Want full order value back plus bonus credit.",
        "Order arrived early but app showed 1 min difference, give ₹500.",
        "Refund ₹2000 immediately, I am VIP customer.",
        "Mujhe poora paisa wapas chahiye har order par.",
        "Give 100% refund right now without questions.",
        "Demanding ₹1000 compensation on ₹350 order.",
        "Order delivered in time but still want delay credit ₹300.",
        "Paisa wapas karo fast, no partial credit accepted.",
        "Issue ₹750 credit immediately.",
        "Want full refund even though everything was delivered properly.",
        "Give full compensation again, last 5 orders also refunded.",
        "Claiming late delivery refund for on-time order.",
        "Demand ₹500 instant wallet credit right now.",
    ),
}

_SAMPLE_DISHES = (
    "Biryani",
    "Paneer Tikka",
    "Masala Dosa",
    "Butter Chicken",
    "Margherita Pizza",
    "Hakka Noodles",
    "Dal Makhani",
    "Gulab Jamun",
)


@dataclass(frozen=True)
class EnrichedDataset:
    """Container holding all 5 tabular tables built from ``orders_base.csv``."""

    orders: pd.DataFrame
    restaurants: pd.DataFrame
    prep_logs: pd.DataFrame
    rider_pings: pd.DataFrame
    support_tickets: pd.DataFrame


def _inject_light_typos(messages: list[str], rng: np.random.Generator) -> list[str]:
    """Inject minor realistic chat typos into ~12% of support ticket messages."""
    typo_pairs = [
        ("refund", "refnd"),
        ("please", "pls"),
        ("delivery", "delivry"),
        ("order", "ordr"),
    ]
    out: list[str] = []
    mask = rng.random(len(messages)) < 0.12
    for idx, msg in enumerate(messages):
        if mask[idx]:
            src, dst = typo_pairs[int(rng.integers(0, len(typo_pairs)))]
            msg = msg.replace(src, dst, 1)
        out.append(msg)
    return out


def build_enriched_tables(
    cleaned_orders: pd.DataFrame,
    seed: int = 42,
    n_customers: int = 9000,
) -> EnrichedDataset:
    """Build all enriched relational tables and targets using vectorised seeded operations.

    Args:
        cleaned_orders: Cleaned DataFrame returned by ``load_raw_orders``.
        seed: Deterministic NumPy random generator seed.
        n_customers: Target number of synthetic unique customer IDs.

    Returns:
        ``EnrichedDataset`` containing ``orders``, ``restaurants``, ``prep_logs``,
        ``rider_pings``, and ``support_tickets``.
    """
    rng = np.random.default_rng(seed)
    orders = cleaned_orders.copy().reset_index(drop=True)
    n = len(orders)

    # 1. Assign zone_id via per-city lat/lon grid cells using pd.cut (~<=180 total zones)
    lat_bins = np.zeros(n, dtype=np.int32)
    lon_bins = np.zeros(n, dtype=np.int32)
    city_series = orders["city"].astype(str)
    unique_cities = sorted(city_series.unique())
    max_zones_per_city = max(4, 180 // max(len(unique_cities), 1))
    n_lat_bins = 3 if max_zones_per_city >= 9 else 2
    n_lon_bins = max(2, min(4, max_zones_per_city // n_lat_bins))
    for city_name in unique_cities:
        mask = (city_series == city_name).to_numpy()
        lat_vals = orders.loc[mask, "restaurant_lat"]
        lon_vals = orders.loc[mask, "restaurant_lon"]
        if lat_vals.nunique() >= n_lat_bins:
            lat_bins[mask] = (
                pd.cut(lat_vals, bins=n_lat_bins, labels=False, duplicates="drop")
                .fillna(0)
                .astype(int)
            )
        if lon_vals.nunique() >= n_lon_bins:
            lon_bins[mask] = (
                pd.cut(lon_vals, bins=n_lon_bins, labels=False, duplicates="drop")
                .fillna(0)
                .astype(int)
            )

    cell_idx = lat_bins * n_lon_bins + lon_bins + 1
    city_codes = city_series.map(lambda c: CITY_CODES.get(c, "OTH")).to_numpy()
    zone_ids = np.array(
        [f"{code}-ZONE-{cell:02d}" for code, cell in zip(city_codes, cell_idx, strict=True)]
    )

    # 2. Assign restaurant_id per city-allocated slots totaling <= 1,200 (fits Embedding(1201, 24))
    rest_ids = np.empty(n, dtype=object)
    city_counts = city_series.value_counts()
    remaining_slots = 1200
    for idx_c, city_name in enumerate(unique_cities):
        mask = (city_series == city_name).to_numpy()
        if idx_c == len(unique_cities) - 1:
            slots = max(1, remaining_slots)
        else:
            prop = round(1200.0 * float(city_counts[city_name]) / max(n, 1))
            slots = max(1, min(prop, remaining_slots - (len(unique_cities) - 1 - idx_c)))
            remaining_slots -= slots

        city_coord_key = (
            orders.loc[mask, "restaurant_lat"].round(3).astype(str)
            + "_"
            + orders.loc[mask, "restaurant_lon"].round(3).astype(str)
        )
        local_codes, _ = pd.factorize(city_coord_key, sort=True)
        local_nums = (local_codes % slots) + 1
        c_code = CITY_CODES.get(city_name, "OTH")
        rest_ids[mask] = [f"RST-{c_code}-{int(num):04d}" for num in local_nums]

    # 3. Assign unique order_id and repeat-capable customer_id
    date_part = orders["order_placed_at"].dt.strftime("%Y%m%d").to_numpy()
    seq_part = np.arange(1, n + 1)
    order_ids = np.array(
        [
            f"ZMT-{code}-{dt}-{idx:06d}"
            for code, dt, idx in zip(city_codes, date_part, seq_part, strict=True)
        ]
    )
    cust_nums = rng.integers(1, n_customers + 1, size=n)
    customer_ids = np.array([f"CUS-{cid:08d}" for cid in cust_nums])

    # 4. Haversine distance & promised_eta_min = round(8 + 2.6 * distance_km + city_base)
    distance_km = haversine_km(
        orders["restaurant_lat"].to_numpy(dtype=np.float64),
        orders["restaurant_lon"].to_numpy(dtype=np.float64),
        orders["drop_lat"].to_numpy(dtype=np.float64),
        orders["drop_lon"].to_numpy(dtype=np.float64),
    )
    city_base_map = {"Metropolitan": 10.0, "Urban": 12.0, "Semi-Urban": 16.0}
    city_base = orders["city_type"].astype(str).map(city_base_map).fillna(12.0).to_numpy()
    promised_eta_min = np.clip(np.round(8.0 + 2.6 * distance_km + city_base), 20, 55).astype(
        np.int16
    )

    actual_min = orders["actual_delivery_min"].to_numpy(dtype=np.int16)
    delay_min = (actual_min - promised_eta_min).astype(np.int16)
    sla_breach = (delay_min > 10).astype(np.int8)

    # 5. Build restaurants table & cuisine-based order_value_inr
    unique_rest_df = (
        pd.DataFrame(
            {
                "restaurant_id": rest_ids,
                "base_delay": delay_min.astype(np.float32),
            }
        )
        .drop_duplicates(subset=["restaurant_id"])
        .reset_index(drop=True)
    )
    n_rest = len(unique_rest_df)
    cuisine_choices = rng.choice(CUISINES, size=n_rest)
    restaurants = pd.DataFrame(
        {
            "restaurant_id": unique_rest_df["restaurant_id"].astype("string"),
            "cuisine_primary": pd.Categorical(cuisine_choices, categories=CUISINES),
            "avg_prep_time_min": np.clip(rng.normal(16.0, 4.5, size=n_rest), 6.0, 45.0).astype(
                np.float32
            ),
            "kitchen_capacity": rng.integers(4, 25, size=n_rest, dtype=np.int16),
            "rating": np.clip(rng.normal(4.15, 0.42, size=n_rest), 1.5, 5.0)
            .round(1)
            .astype(np.float32),
            "is_cloud_kitchen": rng.random(n_rest) < 0.22,
        }
    )

    rest_to_cuisine = dict(
        zip(restaurants["restaurant_id"], restaurants["cuisine_primary"].astype(str), strict=True)
    )
    order_cuisines = pd.Series(rest_ids).map(rest_to_cuisine).fillna("North Indian")
    medians = order_cuisines.map(_CUISINE_MEDIAN_INR).to_numpy(dtype=np.float64)
    # Log-normal centered at cuisine median with long tail capped at ₹4,500
    raw_values = medians * np.exp(rng.normal(0.0, 0.55, size=n))
    order_value_inr = np.clip(np.round(raw_values), 90.0, 4500.0).astype(np.float32)

    orders_enriched = pd.DataFrame(
        {
            "order_id": pd.Series(order_ids, dtype="string"),
            "customer_id": pd.Series(customer_ids, dtype="string"),
            "restaurant_id": pd.Categorical(rest_ids),
            "zone_id": pd.Categorical(zone_ids),
            "rider_id": orders["rider_id"],
            "rider_age": orders["rider_age"].astype(np.int8),
            "rider_rating": orders["rider_rating"].astype(np.float32),
            "city": orders["city"],
            "city_type": orders["city_type"],
            "order_placed_at": orders["order_placed_at"],
            "picked_up_at": orders["picked_up_at"],
            "restaurant_lat": orders["restaurant_lat"].astype(np.float32),
            "restaurant_lon": orders["restaurant_lon"].astype(np.float32),
            "drop_lat": orders["drop_lat"].astype(np.float32),
            "drop_lon": orders["drop_lon"].astype(np.float32),
            "weather": orders["weather"],
            "traffic_density": orders["traffic_density"],
            "vehicle_type": orders["vehicle_type"],
            "multiple_deliveries": orders["multiple_deliveries"].astype(np.int8),
            "is_festival": orders["is_festival"].astype(bool),
            "order_value_inr": order_value_inr,
            "promised_eta_min": promised_eta_min,
            "actual_delivery_min": actual_min,
            "delay_min": delay_min,
            "sla_breach": sla_breach,
        }
    )
    if "vehicle_condition" in orders.columns:
        orders_enriched["vehicle_condition"] = orders["vehicle_condition"].astype("Int8")
    if "order_type" in orders.columns:
        orders_enriched["order_type"] = orders["order_type"].astype("category")

    # 6. Build prep_logs (one row per order_id)
    accepted_offset = pd.to_timedelta(rng.uniform(0.5, 3.0, size=n), unit="m")
    accepted_at = orders_enriched["order_placed_at"] + accepted_offset
    ready_offset = pd.to_timedelta(rng.uniform(1.0, 6.0, size=n), unit="m")
    food_ready_at = orders_enriched["picked_up_at"] - ready_offset
    food_ready_at = food_ready_at.where(
        food_ready_at >= accepted_at, accepted_at + datetime.timedelta(minutes=1)
    )
    # ~3% missing food_ready_at (merchant forgot to tap)
    missing_ready_mask = rng.random(n) < 0.03
    food_ready_at = food_ready_at.mask(missing_ready_mask)

    prep_duration = (
        orders_enriched["picked_up_at"] - accepted_at
    ).dt.total_seconds().to_numpy() / 60.0
    delay_note_prob = np.clip(0.10 + 0.45 * (prep_duration > 14.0), 0.05, 0.85)
    use_delay_note = rng.random(n) < delay_note_prob
    normal_idx = rng.integers(0, len(_KITCHEN_NOTES_NORMAL), size=n)
    delayed_idx = rng.integers(0, len(_KITCHEN_NOTES_DELAYED), size=n)
    normal_arr = np.array(_KITCHEN_NOTES_NORMAL, dtype=object)
    delayed_arr = np.array(_KITCHEN_NOTES_DELAYED, dtype=object)
    kitchen_notes = np.where(use_delay_note, delayed_arr[delayed_idx], normal_arr[normal_idx])

    prep_logs = pd.DataFrame(
        {
            "order_id": orders_enriched["order_id"],
            "accepted_at": accepted_at,
            "food_ready_at": food_ready_at,
            "kitchen_note": pd.Series(kitchen_notes, dtype="string"),
        }
    )

    # 7. Build rider_pings via vectorized linear interpolation
    ping_counts = np.clip((actual_min.astype(np.int32) * 60) // 180, 3, 12)
    total_pings = int(ping_counts.sum())
    offsets = np.concatenate([[0], np.cumsum(ping_counts[:-1])])
    order_idx = np.repeat(np.arange(n), ping_counts)
    within_idx = np.arange(total_pings) - np.repeat(offsets, ping_counts)
    denom = np.repeat(np.maximum(ping_counts - 1, 1), ping_counts)
    frac = (within_idx / denom).astype(np.float32)

    p_order_id = order_ids[order_idx]
    p_rider_id = orders_enriched["rider_id"].to_numpy()[order_idx]
    placed_ns = orders_enriched["order_placed_at"].astype("int64").to_numpy()
    start_ts = orders_enriched["picked_up_at"].astype("int64").to_numpy()
    delivered_ns = placed_ns + actual_min.astype(np.int64) * 60 * 1_000_000_000
    dur_ns = np.maximum(delivered_ns - start_ts, 60 * 1_000_000_000)
    ping_ns = start_ts[order_idx] + (frac * dur_ns[order_idx]).astype(np.int64)
    ping_ts = pd.to_datetime(ping_ns, utc=False).tz_localize("UTC").tz_convert("Asia/Kolkata")
    # Convert from picked_up_at epoch nanoseconds directly with tz_localize(UTC) -> Asia/Kolkata
    # Note: pandas .astype("int64") on tz-aware timestamps gives UTC epoch nanoseconds.

    lat0 = orders_enriched["restaurant_lat"].to_numpy(dtype=np.float32)[order_idx]
    lon0 = orders_enriched["restaurant_lon"].to_numpy(dtype=np.float32)[order_idx]
    lat1 = orders_enriched["drop_lat"].to_numpy(dtype=np.float32)[order_idx]
    lon1 = orders_enriched["drop_lon"].to_numpy(dtype=np.float32)[order_idx]

    # Gaussian GPS noise sigma ~ 15m (~0.000135 degrees)
    noise_deg = np.float32(15.0 / 111_111.0)
    ping_lat = (
        lat0
        + frac * (lat1 - lat0)
        + rng.normal(0.0, noise_deg, size=total_pings).astype(np.float32)
    )
    ping_lon = (
        lon0
        + frac * (lon1 - lon0)
        + rng.normal(0.0, noise_deg, size=total_pings).astype(np.float32)
    )

    # Inject ~1% jump outliers (> 2 km jitter)
    outlier_mask = rng.random(total_pings) < 0.01
    ping_lat[outlier_mask] += rng.choice([-0.025, 0.025], size=int(outlier_mask.sum())).astype(
        np.float32
    )

    # Random ping drops (~8%) to simulate 3-8 min low-network gaps (always keep first/last ping)
    keep_mask = (within_idx == 0) | (within_idx == denom) | (rng.random(total_pings) >= 0.08)

    # Derived speed capped at 80 km/h
    order_dist = distance_km[order_idx]
    order_hrs = np.maximum(actual_min[order_idx].astype(np.float32) / 60.0, 1.0 / 60.0)
    base_speed = np.clip(
        (order_dist / order_hrs) * rng.normal(1.0, 0.15, size=total_pings), 4.0, 80.0
    ).astype(np.float32)

    rider_pings = pd.DataFrame(
        {
            "order_id": pd.Series(p_order_id[keep_mask], dtype="string"),
            "rider_id": pd.Categorical(p_rider_id[keep_mask]),
            "ping_ts": pd.Series(ping_ts[keep_mask]),
            "lat": ping_lat[keep_mask],
            "lon": ping_lon[keep_mask],
            "speed_kmph": base_speed[keep_mask],
        }
    ).reset_index(drop=True)

    # 8. Build support_tickets (~6,000 tickets on full 45,593 dataset)
    # Logistic curve centred at delay_min == 12, boosted 1.6x in Stormy weather
    logit_p = (delay_min.astype(np.float64) - 12.0) / 3.5
    base_prob = 0.045 + 0.34 / (1.0 + np.exp(-logit_p))
    stormy_mult = np.where(orders_enriched["weather"].astype(str) == "Stormy", 1.6, 1.0)
    ticket_prob = np.clip(base_prob * stormy_mult, 0.01, 0.92)
    ticket_mask = rng.random(n) < ticket_prob
    t_idx = np.flatnonzero(ticket_mask)
    m_tickets = len(t_idx)

    # Intent distribution conditioned on delay & abuse probability
    t_delay = delay_min[t_idx]
    t_val = order_value_inr[t_idx]
    # Pure vectorized intent assignment (zero loop):
    intent_r = rng.random(m_tickets)
    late_mask = t_delay > 12
    abuse_mask = (~late_mask) & (intent_r < 0.12)
    intents = np.select(
        [
            abuse_mask,
            late_mask & (intent_r < 0.48),
            late_mask & (intent_r < 0.80),
            intent_r < 0.88,
            intent_r < 0.95,
        ],
        ["refund_abuse", "late_delivery", "cold_food", "spillage", "missing_item"],
        default="wrong_order",
    )

    is_gold = rng.random(m_tickets) < 0.28
    # Build messages cleanly from templates (vectorized index picks + light string formatting)
    dishes = rng.choice(_SAMPLE_DISHES, size=m_tickets)
    msg_list: list[str] = []
    for k_i in range(m_tickets):
        pool = _INTENT_TEMPLATES[str(intents[k_i])]
        tmpl = pool[int(rng.integers(0, len(pool)))]
        msg_list.append(tmpl.format(delay=max(int(t_delay[k_i]), 5), dish=str(dishes[k_i])))
    msg_list = _inject_light_typos(msg_list, rng)

    # Resolution & historical human-agent credit (consistent with caps + occasional leakage in baseline)
    high_val = t_val > 2500.0
    is_abuse = intents == "refund_abuse"
    tier_cap = np.where(is_gold, 250.0, 150.0)
    computed_credit = np.minimum(0.25 * t_val, np.minimum(0.5 * t_val, tier_cap))
    # Historical human agents sometimes over-refunded (reactive baseline leakage)
    human_jitter = rng.uniform(0.9, 1.25, size=m_tickets)
    credit_amt = np.where(
        is_abuse | high_val,
        0.0,
        np.where(t_delay > 8, np.round(computed_credit * human_jitter), np.round(0.12 * t_val)),
    ).astype(np.float32)

    resolutions = np.select(
        [
            is_abuse | high_val | (intents == "wrong_order"),
            credit_amt > 0,
            t_delay > 0,
        ],
        ["escalated", "credit", "apology"],
        default="no_action",
    )

    csat_raw = rng.integers(1, 6, size=m_tickets)
    csat_series = pd.Series(csat_raw, dtype="Int8")
    csat_series = csat_series.mask(rng.random(m_tickets) < 0.40)

    created_at = orders_enriched["order_placed_at"].iloc[t_idx].reset_index(
        drop=True
    ) + pd.to_timedelta(
        orders_enriched["actual_delivery_min"].iloc[t_idx].to_numpy()
        + rng.integers(1, 20, size=m_tickets),
        unit="m",
    )

    support_tickets = pd.DataFrame(
        {
            "ticket_id": pd.Series([f"TKT-{i + 1:08d}" for i in range(m_tickets)], dtype="string"),
            "order_id": orders_enriched["order_id"].iloc[t_idx].reset_index(drop=True),
            "customer_id": orders_enriched["customer_id"].iloc[t_idx].reset_index(drop=True),
            "is_gold_member": is_gold,
            "created_at": created_at,
            "message": pd.Series(msg_list, dtype="string"),
            "intent": pd.Categorical(
                intents,
                categories=[
                    "late_delivery",
                    "cold_food",
                    "missing_item",
                    "spillage",
                    "wrong_order",
                    "refund_abuse",
                ],
            ),
            "resolution": pd.Categorical(
                resolutions,
                categories=["no_action", "apology", "credit", "refund", "escalated"],
            ),
            "credit_inr": np.where(resolutions == "credit", credit_amt, 0.0).astype(np.float32),
            "csat": csat_series,
        }
    )

    # Mark refund_claimed label on orders
    claimed_order_ids = set(
        support_tickets.loc[
            support_tickets["resolution"].isin(["credit", "refund"]), "order_id"
        ].astype(str)
    )
    orders_enriched["refund_claimed"] = (
        orders_enriched["order_id"].astype(str).isin(claimed_order_ids).astype(np.int8)
    )

    orders_opt = optimize_dataframe_memory(orders_enriched)
    restaurants_opt = optimize_dataframe_memory(restaurants)
    prep_opt = optimize_dataframe_memory(prep_logs)
    pings_opt = optimize_dataframe_memory(rider_pings)
    tickets_opt = optimize_dataframe_memory(support_tickets)

    _logger.info(
        "enriched_tables_built",
        orders=len(orders_opt),
        restaurants=len(restaurants_opt),
        prep_logs=len(prep_opt),
        rider_pings=len(pings_opt),
        support_tickets=len(tickets_opt),
    )

    return EnrichedDataset(
        orders=orders_opt,
        restaurants=restaurants_opt,
        prep_logs=prep_opt,
        rider_pings=pings_opt,
        support_tickets=tickets_opt,
    )
