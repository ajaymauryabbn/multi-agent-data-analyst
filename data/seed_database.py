"""
seed_database.py — Populates the SQLite e-commerce database for MADA.

Run:  python data/seed_database.py
Dependencies: stdlib only (sqlite3, random, datetime, etc.)
"""

import sqlite3
import random
import os
from datetime import date, timedelta
from pathlib import Path

# ── Reproducibility ──────────────────────────────────────────────────────────
random.seed(42)

# ── Output path ──────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DB_PATH = BASE_DIR / "ecommerce.db"

# ── Reference data ────────────────────────────────────────────────────────────
CITIES = [
    "Mumbai", "Delhi", "Bangalore", "Hyderabad", "Chennai",
    "Pune", "Kolkata", "Jaipur", "Lucknow", "Ahmedabad",
    "Kochi", "Chandigarh", "Indore", "Nagpur", "Bhopal",
]

FIRST_NAMES = [
    "Aarav", "Aditya", "Ajay", "Akash", "Amit",
    "Ananya", "Anita", "Anjali", "Arjun", "Aryan",
    "Deepak", "Deepika", "Divya", "Gaurav", "Ishaan",
    "Kavya", "Kiran", "Komal", "Kunal", "Lakshmi",
    "Manish", "Meera", "Mohit", "Monika", "Neeraj",
    "Neha", "Nikhil", "Nikita", "Palak", "Pooja",
    "Priya", "Rahul", "Raj", "Rajan", "Ravi",
    "Rohit", "Sakshi", "Sanjay", "Sarika", "Shruti",
    "Sneha", "Suresh", "Tanvi", "Tushar", "Uday",
    "Varun", "Vijay", "Vikram", "Vishal", "Yogesh",
]

LAST_NAMES = [
    "Agarwal", "Bhat", "Chauhan", "Chopra", "Desai",
    "Dubey", "Gupta", "Iyer", "Jain", "Joshi",
    "Kapoor", "Kaur", "Khan", "Kumar", "Malhotra",
    "Mehta", "Mishra", "Nair", "Patel", "Pillai",
    "Rao", "Reddy", "Saxena", "Shah", "Sharma",
    "Singh", "Sinha", "Tiwari", "Trivedi", "Verma",
]

# Products: (name, category, min_price, max_price)
PRODUCT_TEMPLATES = [
    # Electronics
    ("Wireless Headphones Pro", "Electronics", 1500, 8000),
    ("Noise Cancelling Headphones", "Electronics", 3000, 12000),
    ("Budget Earphones", "Electronics", 500, 1500),
    ("Smartwatch Series X", "Electronics", 5000, 25000),
    ("Fitness Band", "Electronics", 1500, 5000),
    ("Gaming Laptop 15\"", "Electronics", 45000, 80000),
    ("Ultrabook Slim", "Electronics", 40000, 75000),
    ("Budget Laptop", "Electronics", 25000, 40000),
    ("Android Tablet 10\"", "Electronics", 8000, 20000),
    ("iPad Alternative", "Electronics", 15000, 35000),
    ("Bluetooth Speaker Compact", "Electronics", 800, 4000),
    ("Party Speaker 20W", "Electronics", 2000, 8000),
    ("65W Fast Charger", "Electronics", 500, 2000),
    ("Wireless Charger Pad", "Electronics", 700, 3000),
    ("USB-C Hub 7-in-1", "Electronics", 1000, 4000),
    ("Mechanical Keyboard", "Electronics", 2000, 10000),
    ("Gaming Mouse", "Electronics", 800, 5000),
    ("4K Webcam", "Electronics", 3000, 12000),
    ("Portable SSD 1TB", "Electronics", 4000, 10000),
    ("Smart Home Speaker", "Electronics", 3000, 15000),
    # Clothing
    ("Classic Cotton T-Shirt", "Clothing", 300, 800),
    ("Premium Polo T-Shirt", "Clothing", 600, 1500),
    ("Slim Fit Jeans", "Clothing", 800, 3000),
    ("Casual Chinos", "Clothing", 700, 2500),
    ("Ethnic Kurta", "Clothing", 500, 3000),
    ("Festive Kurta Set", "Clothing", 1200, 5000),
    ("Winter Jacket", "Clothing", 1500, 5000),
    ("Denim Jacket", "Clothing", 1200, 4000),
    ("Running Sneakers", "Clothing", 800, 4000),
    ("Formal Oxford Shoes", "Clothing", 1500, 5000),
    ("Casual Sandals", "Clothing", 400, 1500),
    ("Cotton Kurti", "Clothing", 400, 2000),
    ("Saree (Cotton)", "Clothing", 800, 4000),
    ("Lehenga Choli", "Clothing", 2000, 5000),
    ("Track Pants", "Clothing", 400, 1500),
    ("Hoodie Sweatshirt", "Clothing", 700, 2500),
    ("Woollen Sweater", "Clothing", 600, 2500),
    ("Kids T-Shirt Pack (3)", "Clothing", 300, 900),
    ("Formal Shirt", "Clothing", 600, 2000),
    ("Linen Shirt", "Clothing", 700, 2500),
    # Home
    ("King Size Bedsheet Set", "Home", 600, 3000),
    ("Microfibre Pillow (2 pack)", "Home", 400, 1500),
    ("LED Table Lamp", "Home", 500, 3000),
    ("Floor Lamp", "Home", 800, 5000),
    ("Non-Stick Cookware Set (5pc)", "Home", 1200, 8000),
    ("Pressure Cooker 5L", "Home", 800, 4000),
    ("Stainless Steel Tiffin", "Home", 200, 800),
    ("Wooden Photo Frame Set", "Home", 300, 1500),
    ("Bathroom Organiser", "Home", 300, 1200),
    ("Wall Clock Minimalist", "Home", 400, 2000),
    ("Electric Kettle 1.5L", "Home", 600, 2500),
    ("Air Fryer 3.5L", "Home", 2500, 8000),
    ("Mixer Grinder 500W", "Home", 1200, 5000),
    ("Vacuum Cleaner Wet & Dry", "Home", 2000, 10000),
    ("Curtain Set (2 panels)", "Home", 400, 2000),
    ("Door Mat Set", "Home", 200, 800),
    ("Laundry Basket", "Home", 300, 1200),
    ("Storage Ottoman", "Home", 800, 4000),
    ("Scented Candle Set", "Home", 300, 1500),
    ("Plant Pot Ceramic (Set 3)", "Home", 400, 2000),
    # Sports
    ("Yoga Mat 6mm", "Sports", 400, 2000),
    ("Resistance Band Set", "Sports", 300, 1200),
    ("Cricket Bat (English Willow)", "Sports", 1500, 8000),
    ("Cricket Bat (Kashmir Willow)", "Sports", 600, 2500),
    ("Running Shoes Men", "Sports", 800, 5000),
    ("Running Shoes Women", "Sports", 700, 4500),
    ("Gym Bag 30L", "Sports", 600, 3000),
    ("Dumbbell Set 10kg", "Sports", 800, 4000),
    ("Skipping Rope", "Sports", 150, 800),
    ("Football Size 5", "Sports", 400, 2500),
    ("Badminton Racket Set", "Sports", 500, 3000),
    ("Swimming Goggles", "Sports", 300, 1500),
    ("Cycling Helmet", "Sports", 600, 3000),
    ("Trekking Backpack 50L", "Sports", 1500, 6000),
    ("Protein Shaker Bottle", "Sports", 200, 800),
    ("Knee Support Brace", "Sports", 300, 1200),
    ("Sports Water Bottle", "Sports", 200, 1000),
    ("Gym Gloves", "Sports", 250, 1000),
    ("Table Tennis Set", "Sports", 400, 2000),
    ("Foam Roller", "Sports", 400, 2000),
    # Books
    ("The Alchemist (Fiction)", "Books", 150, 400),
    ("Atomic Habits (Self-help)", "Books", 200, 500),
    ("Clean Code (Technical)", "Books", 400, 1200),
    ("Sapiens (Non-fiction)", "Books", 250, 600),
    ("Rich Dad Poor Dad (Self-help)", "Books", 150, 400),
    ("Design Patterns (Technical)", "Books", 500, 1500),
    ("The Psychology of Money", "Books", 200, 500),
    ("Ikigai (Self-help)", "Books", 150, 450),
    ("Deep Work (Self-help)", "Books", 200, 500),
    ("Wings of Fire (Biography)", "Books", 100, 300),
    ("The Immortals of Meluha (Fiction)", "Books", 150, 400),
    ("Python Crash Course (Technical)", "Books", 400, 1200),
    ("NCERT Class 12 Physics", "Books", 200, 500),
    ("Competitive Exam Guide (IAS)", "Books", 400, 1500),
    ("Children's Illustrated Bible", "Books", 250, 800),
    ("Cooking for Beginners", "Books", 200, 600),
    ("The Midnight Library (Fiction)", "Books", 250, 600),
    ("Man's Search for Meaning", "Books", 150, 400),
    ("Zero to One (Business)", "Books", 300, 700),
    ("Start with Why (Business)", "Books", 250, 600),
]

PAYMENT_METHODS = ["UPI", "credit_card", "COD", "wallet"]
PAYMENT_WEIGHTS = [0.40, 0.25, 0.20, 0.15]

STATUSES = ["completed", "returned", "cancelled", "processing"]
STATUS_WEIGHTS = [0.70, 0.10, 0.10, 0.10]

POSITIVE_REVIEWS = [
    "Absolutely loved it! Exceeded my expectations.",
    "Great quality for the price. Highly recommend.",
    "Fast delivery and product is exactly as described.",
    "Very happy with the purchase. Will buy again.",
    "Excellent build quality. Worth every rupee.",
    "Packaging was great and product is perfect.",
    "Impressed with the quality. Great value for money.",
    "Superb product. My family loves it.",
    "Delivered on time, product is top notch.",
    "Perfect! Just what I needed.",
]

NEUTRAL_REVIEWS = [
    "Average product. Meets basic expectations.",
    "Okay for the price but could be better.",
    "Delivery was a bit slow but product is decent.",
    "Looks good but not sure about durability.",
    "Neither great nor bad. Just okay.",
    "Product is as described but nothing exceptional.",
    "Fair quality. Expected a bit more at this price.",
    "Decent product. Serves the purpose.",
]

NEGATIVE_REVIEWS = [
    "Disappointed with the quality. Not worth the money.",
    "Product looks different from the photos.",
    "Delivery took too long and packaging was damaged.",
    "Stopped working after one week. Very poor quality.",
    "Customer support was unhelpful. Bad experience.",
    "Product is fake, not original. Totally cheated.",
    "Wrong item delivered. Waste of time and money.",
    "Very poor build quality. Returned immediately.",
]


def random_date_2024(month_weights=None):
    """Return a random date in 2024, optionally biased toward certain months."""
    if month_weights is None:
        # Default: equal weight, then festive bump for Oct-Dec
        month_weights = [1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2.5, 2.5]
    month = random.choices(range(1, 13), weights=month_weights, k=1)[0]
    if month in (1, 3, 5, 7, 8, 10, 12):
        day = random.randint(1, 31)
    elif month in (4, 6, 9, 11):
        day = random.randint(1, 30)
    else:
        day = random.randint(1, 28)
    return date(2024, month, day).isoformat()


# ── DDL ───────────────────────────────────────────────────────────────────────
DDL = """
CREATE TABLE IF NOT EXISTS customers (
    customer_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    name         TEXT    NOT NULL,
    email        TEXT    UNIQUE NOT NULL,
    phone        TEXT,
    city         TEXT    NOT NULL,
    pincode      TEXT,
    created_at   TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS products (
    product_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    name         TEXT    NOT NULL,
    category     TEXT    NOT NULL,
    price        REAL    NOT NULL,
    stock        INTEGER NOT NULL DEFAULT 100,
    rating       REAL    DEFAULT 4.0,
    created_at   TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS orders (
    order_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id   INTEGER NOT NULL REFERENCES customers(customer_id),
    order_date    TEXT    NOT NULL,
    status        TEXT    NOT NULL,
    payment_method TEXT   NOT NULL,
    total_amount  REAL    NOT NULL,
    shipping_city TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS order_items (
    item_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id       INTEGER NOT NULL REFERENCES orders(order_id),
    product_id     INTEGER NOT NULL REFERENCES products(product_id),
    quantity       INTEGER NOT NULL,
    unit_price     REAL    NOT NULL,
    discount_percent REAL  NOT NULL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS reviews (
    review_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id  INTEGER NOT NULL REFERENCES customers(customer_id),
    product_id   INTEGER NOT NULL REFERENCES products(product_id),
    rating       INTEGER NOT NULL CHECK(rating BETWEEN 1 AND 5),
    review_text  TEXT,
    review_date  TEXT    NOT NULL
);
"""


def generate_customers(n: int = 500) -> list[dict]:
    customers = []
    used_emails = set()
    for i in range(1, n + 1):
        first = random.choice(FIRST_NAMES)
        last = random.choice(LAST_NAMES)
        name = f"{first} {last}"
        base_email = f"{first.lower()}.{last.lower()}{i}@example.com"
        email = base_email
        while email in used_emails:
            email = f"{first.lower()}.{last.lower()}{i}_{random.randint(1,99)}@example.com"
        used_emails.add(email)
        city = random.choice(CITIES)
        customers.append({
            "name": name,
            "email": email,
            "phone": f"+91{random.randint(7000000000, 9999999999)}",
            "city": city,
            "pincode": str(random.randint(100000, 999999)),
            "created_at": f"2024-{random.randint(1,12):02d}-{random.randint(1,28):02d}",
        })
    return customers


def generate_products() -> list[dict]:
    products = []
    for name, category, min_p, max_p in PRODUCT_TEMPLATES:
        price = round(random.uniform(min_p, max_p), 2)
        rating = round(random.uniform(3.2, 5.0), 1)
        stock = random.randint(10, 500)
        products.append({
            "name": name,
            "category": category,
            "price": price,
            "stock": stock,
            "rating": rating,
            "created_at": f"2023-{random.randint(1,12):02d}-{random.randint(1,28):02d}",
        })
    return products


MONTH_WEIGHTS = [1, 1, 1.2, 1, 1, 1, 1, 1.2, 1, 2, 2.5, 2.5]


def generate_orders(n_orders: int, n_customers: int, n_products: int, products: list[dict]):
    orders = []
    order_items = []
    for _ in range(n_orders):
        customer_id = random.randint(1, n_customers)
        order_date = random_date_2024(MONTH_WEIGHTS)
        status = random.choices(STATUSES, weights=STATUS_WEIGHTS, k=1)[0]
        payment_method = random.choices(PAYMENT_METHODS, weights=PAYMENT_WEIGHTS, k=1)[0]
        city = random.choice(CITIES)

        # 1–5 items per order
        n_items = random.randint(1, 5)
        chosen_product_ids = random.sample(range(1, n_products + 1), min(n_items, n_products))

        total = 0.0
        items_for_order = []
        for pid in chosen_product_ids:
            product = products[pid - 1]
            qty = random.randint(1, 3)
            unit_price = product["price"]
            discount = random.choices([0, 5, 10, 15, 20], weights=[30, 30, 20, 15, 5], k=1)[0]
            line_total = qty * unit_price * (1 - discount / 100)
            total += line_total
            items_for_order.append({
                "product_id": pid,
                "quantity": qty,
                "unit_price": unit_price,
                "discount_percent": float(discount),
            })

        orders.append({
            "customer_id": customer_id,
            "order_date": order_date,
            "status": status,
            "payment_method": payment_method,
            "total_amount": round(total, 2),
            "shipping_city": city,
            "_items": items_for_order,
        })

    # Flatten items with order_id index (will be set after insert)
    return orders


def generate_reviews(n_reviews: int, n_customers: int, n_products: int) -> list[dict]:
    reviews = []
    for _ in range(n_reviews):
        rating = random.choices([1, 2, 3, 4, 5], weights=[5, 8, 15, 35, 37], k=1)[0]
        if rating >= 4:
            text = random.choice(POSITIVE_REVIEWS)
        elif rating == 3:
            text = random.choice(NEUTRAL_REVIEWS)
        else:
            text = random.choice(NEGATIVE_REVIEWS)
        reviews.append({
            "customer_id": random.randint(1, n_customers),
            "product_id": random.randint(1, n_products),
            "rating": rating,
            "review_text": text,
            "review_date": random_date_2024(),
        })
    return reviews


def seed(db_path: str = str(DB_PATH)):
    # Ensure parent directory exists
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    # Remove old DB
    if Path(db_path).exists():
        Path(db_path).unlink()
        print(f"Removed existing database at {db_path}")

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.executescript(DDL)
    conn.commit()

    # --- Customers ---
    customers = generate_customers(500)
    cur.executemany(
        "INSERT INTO customers (name, email, phone, city, pincode, created_at) "
        "VALUES (:name, :email, :phone, :city, :pincode, :created_at)",
        customers,
    )
    conn.commit()
    print(f"Inserted {len(customers)} customers.")

    # --- Products ---
    products = generate_products()
    cur.executemany(
        "INSERT INTO products (name, category, price, stock, rating, created_at) "
        "VALUES (:name, :category, :price, :stock, :rating, :created_at)",
        products,
    )
    conn.commit()
    n_products = len(products)
    print(f"Inserted {n_products} products.")

    # --- Orders + Order Items ---
    orders = generate_orders(5000, 500, n_products, products)
    for order in orders:
        items = order.pop("_items")
        cur.execute(
            "INSERT INTO orders (customer_id, order_date, status, payment_method, total_amount, shipping_city) "
            "VALUES (:customer_id, :order_date, :status, :payment_method, :total_amount, :shipping_city)",
            order,
        )
        order_id = cur.lastrowid
        for item in items:
            item["order_id"] = order_id
            cur.execute(
                "INSERT INTO order_items (order_id, product_id, quantity, unit_price, discount_percent) "
                "VALUES (:order_id, :product_id, :quantity, :unit_price, :discount_percent)",
                item,
            )
    conn.commit()
    print(f"Inserted 5000 orders with their items.")

    # --- Reviews ---
    reviews = generate_reviews(2000, 500, n_products)
    cur.executemany(
        "INSERT INTO reviews (customer_id, product_id, rating, review_text, review_date) "
        "VALUES (:customer_id, :product_id, :rating, :review_text, :review_date)",
        reviews,
    )
    conn.commit()
    print(f"Inserted {len(reviews)} reviews.")

    # --- Quick sanity check ---
    for table in ("customers", "products", "orders", "order_items", "reviews"):
        cur.execute(f"SELECT COUNT(*) FROM {table}")
        count = cur.fetchone()[0]
        print(f"  {table}: {count} rows")

    conn.close()
    print(f"\nDatabase seeded successfully at: {db_path}")


if __name__ == "__main__":
    seed()
