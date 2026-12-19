"""Nearest-hospital lookup (SQLite + Haversine).  Seed DB:  python hospital.py"""
import math
import sqlite3
from config import HOSPITAL_DB

# Demo data - replace phone numbers/coordinates with real, authorised hospital details.
DEMO_HOSPITALS = [
    ("Bengaluru Hospital (Susruta Medical Aid)", "+910000000001", 12.9763, 77.5919),
    ("Manipal Northside Hospital", "+910000000002", 12.9985, 77.5793),
    ("Government Primary Health Centre", "+910000000003", 12.9500, 77.6000),
    ("Ramakrishna Nursing Home and Hospital", "+910000000004", 12.9705, 77.5800),
]


def _conn():
    conn = sqlite3.connect(HOSPITAL_DB)
    conn.row_factory = sqlite3.Row
    conn.execute("""CREATE TABLE IF NOT EXISTS hospitals (
        id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, phone TEXT NOT NULL,
        latitude REAL NOT NULL, longitude REAL NOT NULL)""")
    return conn


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def seed(reset=True):
    with _conn() as c:
        if reset:
            c.execute("DELETE FROM hospitals")
        c.executemany("INSERT INTO hospitals(name,phone,latitude,longitude) VALUES (?,?,?,?)",
                      DEMO_HOSPITALS)


def find_nearest_hospital(lat, lon):
    with _conn() as c:
        rows = c.execute("SELECT * FROM hospitals").fetchall()
    if not rows:
        raise RuntimeError("Hospital table is empty. Run: python hospital.py")
    best = min(rows, key=lambda r: haversine_km(lat, lon, r["latitude"], r["longitude"]))
    h = dict(best)
    h["distance_km"] = haversine_km(lat, lon, h["latitude"], h["longitude"])
    return h


if __name__ == "__main__":
    seed()
    print("Hospital DB ready:", HOSPITAL_DB)
