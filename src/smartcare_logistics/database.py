"""
SmartCare Logistics - Tahap 2 (Bagian A): Modul Database Operasional SQLite.

CATATAN PENTING DATA:
Seluruh data awal yang dimasukkan oleh `seed_simulation_data()` adalah
DATA SIMULASI untuk keperluan pengembangan dan pengujian tugas T04,
BUKAN data operasional fasilitas kesehatan yang sebenarnya.

Menggunakan modul bawaan Python `sqlite3` dengan:
- Foreign key enforcement aktif (`PRAGMA foreign_keys = ON`)
- Parameterized queries (mencegah SQL injection)
- Transaksi ACID eksplisit (`with db.transaction()`) dengan rollback otomatis saat gagal
- Validasi domain dan constraint integritas (PK, FK, UNIQUE, CHECK)
- Seeding idempoten (aman dijalankan berulang tanpa duplikasi)
"""

import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_DB_PATH = BASE_DIR / "data" / "smartcare_logistics.db"

SIMULATION_DATA_NOTICE = (
    "DATA SIMULASI — Seluruh data fasilitas, stok, armada, dan transaksi awal "
    "merupakan data simulasi terstruktur untuk pengujian SmartCare Logistics (T04), "
    "bukan data operasional fasilitas kesehatan yang sebenarnya."
)

ENTITY_ORIGIN_REAL_REFERENCE = "M1_M2_REAL_REFERENCE"
ENTITY_ORIGIN_MODEL_HUB = "M1_M2_MODEL_HUB"
VALID_ENTITY_ORIGINS = (ENTITY_ORIGIN_REAL_REFERENCE, ENTITY_ORIGIN_MODEL_HUB)
DEFAULT_FACILITY_SOURCE_REFERENCE = "Data Simulasi Operasional T04"

# Master seed fasilitas Kabupaten Toba (8 baris: 1 Depot Pasar Balige + 7 Faskes Tujuan T02/T05)
_FACILITIES_SEED: Tuple[
    Tuple[str, str, str, str, Optional[str], str, str, int, str, str], ...
] = (
    (
        "FAC_S0_BALIGE",
        "S0_Balige_Hub",
        "Pasar Balige Medical Logistics Depot (S0)",
        "DEPOT",
        "S0",
        "Kabupaten Toba",
        "Pasar Balige, Kab. Toba (Titik Acuan Simulasi)",
        1,
        ENTITY_ORIGIN_MODEL_HUB,
        "Titik acuan depot simulasi Pasar Balige (S0) pada graf Kabupaten Toba T02/T05",
    ),
    (
        "FAC_S1_PORSEA",
        "RSUD_Porsea",
        "RSUD Porsea (S1)",
        "HOSPITAL",
        "S1",
        "Kabupaten Toba",
        "Porsea, Kab. Toba (Simulasi)",
        1,
        ENTITY_ORIGIN_REAL_REFERENCE,
        "Revisi T02/T05 Kab. Toba (rujukan BPS Kab. Toba Dalam Angka 2025 & Google Maps 17 Des 2026)",
    ),
    (
        "FAC_HKBP_BALIGE",
        "RSU_HKBP_Balige",
        "RSU HKBP Balige (S2)",
        "HOSPITAL",
        "S2",
        "Kabupaten Toba",
        "Balige, Kab. Toba (Simulasi)",
        1,
        ENTITY_ORIGIN_REAL_REFERENCE,
        "Revisi T02/T05 Kab. Toba (rujukan BPS Kab. Toba Dalam Angka 2025 & Google Maps 17 Des 2026)",
    ),
    (
        "FAC_PKM_TANDANGBUHIT",
        "Puskesmas_Tandang_Buhit",
        "Puskesmas Tandang Buhit (S3)",
        "PUSKESMAS",
        "S3",
        "Kabupaten Toba",
        "Balige, Kab. Toba (Simulasi)",
        1,
        ENTITY_ORIGIN_REAL_REFERENCE,
        "Revisi T02/T05 Kab. Toba (rujukan BPS Kab. Toba Dalam Angka 2025 & Google Maps 17 Des 2026)",
    ),
    (
        "FAC_PKM_SOPOSURUNG",
        "Puskesmas_Soposurung",
        "Puskesmas Soposurung (S4)",
        "PUSKESMAS",
        "S4",
        "Kabupaten Toba",
        "Balige, Kab. Toba (Simulasi)",
        1,
        ENTITY_ORIGIN_REAL_REFERENCE,
        "Revisi T02/T05 Kab. Toba (rujukan BPS Kab. Toba Dalam Angka 2025 & Google Maps 17 Des 2026)",
    ),
    (
        "FAC_PKM_LAGUBOTI",
        "Puskesmas_Laguboti",
        "Puskesmas Laguboti (S5)",
        "PUSKESMAS",
        "S5",
        "Kabupaten Toba",
        "Laguboti, Kab. Toba (Simulasi)",
        1,
        ENTITY_ORIGIN_REAL_REFERENCE,
        "Revisi T02/T05 Kab. Toba (rujukan BPS Kab. Toba Dalam Angka 2025 & Google Maps 17 Des 2026)",
    ),
    (
        "FAC_PKM_PORSEA",
        "Puskesmas_Porsea",
        "Puskesmas Porsea (S6)",
        "PUSKESMAS",
        "S6",
        "Kabupaten Toba",
        "Porsea, Kab. Toba (Simulasi)",
        1,
        ENTITY_ORIGIN_REAL_REFERENCE,
        "Revisi T02/T05 Kab. Toba (rujukan BPS Kab. Toba Dalam Angka 2025 & Google Maps 17 Des 2026)",
    ),
    (
        "FAC_S7_PARSOBURAN",
        "Puskesmas_Parsoburan",
        "Puskesmas Parsoburan (S7)",
        "PUSKESMAS",
        "S7",
        "Kabupaten Toba",
        "Parsoburan, Habinsaran, Kab. Toba (Simulasi)",
        1,
        ENTITY_ORIGIN_REAL_REFERENCE,
        "Revisi T02/T05 Kab. Toba (rujukan BPS Kab. Toba Dalam Angka 2025 & Google Maps 17 Des 2026)",
    ),
)


class DatabaseError(Exception):
    """Base exception untuk operasi database SmartCare Logistics."""


class RecordNotFoundError(DatabaseError):
    """Dilempar ketika entitas yang diminta tidak ditemukan di database."""


class ValidationError(DatabaseError):
    """Dilempar ketika input atau aturan bisnis operasional tidak valid."""


class OperationalDatabase:
    """
    Pengelola database operasional SQLite untuk SmartCare Logistics.
    """

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def get_connection(self) -> sqlite3.Connection:
        """Membuka koneksi SQLite baru dengan foreign keys aktif dan Row factory."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """
        Context manager transaksi ACID.
        Melakukan COMMIT jika blok sukses, dan ROLLBACK otomatis jika terjadi exception.
        """
        conn = self.get_connection()
        try:
            conn.execute("BEGIN;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        """Membuat skema 6 tabel operasional secara idempoten."""
        schema_sql = """
        CREATE TABLE IF NOT EXISTS facilities (
            facility_id      TEXT PRIMARY KEY,
            facility_code    TEXT NOT NULL UNIQUE,
            name             TEXT NOT NULL,
            facility_type    TEXT NOT NULL CHECK (facility_type IN ('DEPOT', 'HOSPITAL', 'PUSKESMAS', 'TRANSIT_HUB')),
            graph_node       TEXT CHECK (graph_node IN ('S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7') OR graph_node IS NULL),
            regency          TEXT NOT NULL,
            address          TEXT NOT NULL,
            has_cold_storage INTEGER NOT NULL DEFAULT 1 CHECK (has_cold_storage IN (0, 1)),
            entity_origin    TEXT NOT NULL DEFAULT 'M1_M2_MODEL_HUB' CHECK (entity_origin IN ('M1_M2_REAL_REFERENCE', 'M1_M2_MODEL_HUB')),
            source_reference TEXT NOT NULL DEFAULT 'Data Simulasi Operasional T04' CHECK (length(trim(source_reference)) > 0 AND length(trim(source_reference, ' ' || char(9) || char(10) || char(13))) > 0),
            is_simulation    INTEGER NOT NULL DEFAULT 1 CHECK (is_simulation = 1),
            created_at       TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS vehicles (
            vehicle_id          TEXT PRIMARY KEY,
            vehicle_name        TEXT NOT NULL UNIQUE,
            vehicle_type        TEXT NOT NULL CHECK (vehicle_type IN ('COLD_CHAIN_AMBULANCE', 'GENERAL_AMBULANCE', 'DEEP_FREEZER_VAN', 'STANDARD_COLD_VAN')),
            supports_cold_chain INTEGER NOT NULL CHECK (supports_cold_chain IN (0, 1)),
            min_temp_c          REAL NOT NULL,
            max_temp_c          REAL NOT NULL,
            max_payload_kg      REAL NOT NULL CHECK (max_payload_kg > 0),
            home_facility_id    TEXT NOT NULL REFERENCES facilities(facility_id) ON UPDATE CASCADE ON DELETE RESTRICT,
            status              TEXT NOT NULL DEFAULT 'AVAILABLE' CHECK (status IN ('AVAILABLE', 'ASSIGNED', 'IN_TRANSIT', 'MAINTENANCE')),
            is_simulation       INTEGER NOT NULL DEFAULT 1 CHECK (is_simulation = 1),
            CHECK (min_temp_c <= max_temp_c)
        );

        CREATE TABLE IF NOT EXISTS medical_inventory (
            item_id             TEXT PRIMARY KEY,
            sku                 TEXT NOT NULL,
            batch_number        TEXT NOT NULL,
            item_name           TEXT NOT NULL,
            category            TEXT NOT NULL CHECK (category IN ('VACCINE', 'BLOOD_BAG', 'ESSENTIAL_MEDICINE', 'BMHP')),
            facility_id         TEXT NOT NULL REFERENCES facilities(facility_id) ON UPDATE CASCADE ON DELETE RESTRICT,
            quantity_available  INTEGER NOT NULL CHECK (quantity_available >= 0),
            quantity_reserved   INTEGER NOT NULL DEFAULT 0 CHECK (quantity_reserved >= 0),
            unit                TEXT NOT NULL,
            unit_price_idr      REAL NOT NULL CHECK (unit_price_idr >= 0),
            requires_cold_chain INTEGER NOT NULL CHECK (requires_cold_chain IN (0, 1)),
            required_min_temp_c REAL NOT NULL,
            required_max_temp_c REAL NOT NULL,
            expiry_date         TEXT NOT NULL,
            updated_at          TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            is_simulation       INTEGER NOT NULL DEFAULT 1 CHECK (is_simulation = 1),
            UNIQUE (sku, batch_number, facility_id),
            CHECK (required_min_temp_c <= required_max_temp_c)
        );

        CREATE TABLE IF NOT EXISTS shipments (
            shipment_id             TEXT PRIMARY KEY,
            origin_facility_id      TEXT NOT NULL REFERENCES facilities(facility_id) ON UPDATE CASCADE ON DELETE RESTRICT,
            destination_facility_id TEXT NOT NULL REFERENCES facilities(facility_id) ON UPDATE CASCADE ON DELETE RESTRICT,
            vehicle_id              TEXT REFERENCES vehicles(vehicle_id) ON UPDATE CASCADE ON DELETE RESTRICT,
            planned_route           TEXT,
            total_distance_km       REAL NOT NULL DEFAULT 0.0 CHECK (total_distance_km >= 0),
            priority_level          TEXT NOT NULL DEFAULT 'NORMAL' CHECK (priority_level IN ('EMERGENCY', 'URGENT', 'NORMAL')),
            status                  TEXT NOT NULL DEFAULT 'PENDING' CHECK (status IN ('PENDING', 'ASSIGNED', 'IN_TRANSIT', 'DELIVERED', 'CANCELLED')),
            total_cost_idr          REAL NOT NULL DEFAULT 0.0 CHECK (total_cost_idr >= 0),
            notes                   TEXT,
            created_at              TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at              TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            is_simulation           INTEGER NOT NULL DEFAULT 1 CHECK (is_simulation = 1),
            CHECK (origin_facility_id != destination_facility_id)
        );

        CREATE TABLE IF NOT EXISTS shipment_items (
            shipment_item_id INTEGER PRIMARY KEY AUTOINCREMENT,
            shipment_id      TEXT NOT NULL REFERENCES shipments(shipment_id) ON UPDATE CASCADE ON DELETE CASCADE,
            item_id          TEXT NOT NULL REFERENCES medical_inventory(item_id) ON UPDATE CASCADE ON DELETE RESTRICT,
            quantity         INTEGER NOT NULL CHECK (quantity > 0),
            unit_price_idr   REAL NOT NULL CHECK (unit_price_idr >= 0),
            subtotal_idr     REAL NOT NULL CHECK (subtotal_idr >= 0),
            UNIQUE (shipment_id, item_id)
        );

        CREATE TABLE IF NOT EXISTS cold_chain_logs (
            log_id          INTEGER PRIMARY KEY AUTOINCREMENT,
            shipment_id     TEXT NOT NULL REFERENCES shipments(shipment_id) ON UPDATE CASCADE ON DELETE CASCADE,
            vehicle_id      TEXT NOT NULL REFERENCES vehicles(vehicle_id) ON UPDATE CASCADE ON DELETE RESTRICT,
            recorded_temp_c REAL NOT NULL CHECK (recorded_temp_c BETWEEN -80.0 AND 60.0),
            sensor_location TEXT NOT NULL,
            is_excursion    INTEGER NOT NULL DEFAULT 0 CHECK (is_excursion IN (0, 1)),
            recorded_at     TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            notes           TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_inventory_sku ON medical_inventory(sku);
        CREATE INDEX IF NOT EXISTS idx_inventory_facility ON medical_inventory(facility_id);
        CREATE INDEX IF NOT EXISTS idx_shipments_status ON shipments(status);
        CREATE INDEX IF NOT EXISTS idx_shipment_items_shipment ON shipment_items(shipment_id);
        CREATE INDEX IF NOT EXISTS idx_cold_logs_shipment ON cold_chain_logs(shipment_id);
        """
        # executescript() melakukan implicit COMMIT di sqlite3; pisahkan dari transaksi eksplisit migrasi
        conn = self.get_connection()
        try:
            conn.executescript("PRAGMA foreign_keys = ON;\n" + schema_sql)
        finally:
            conn.close()

        with self.transaction() as mig_conn:
            self._migrate_facilities_provenance(mig_conn)

    def _migrate_facilities_provenance(self, conn: sqlite3.Connection) -> None:
        """
        Migrasi idempoten untuk menambahkan kolom provenance (`entity_origin`, `source_reference`)
        pada database SQLite lama yang belum memilikinya, sekaligus mem-backfill hanya kolom
        yang baru ditambahkan untuk fasilitas seed dalam satu transaksi atomik.
        """
        existing_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(facilities);").fetchall()
        }
        added_entity_origin = False
        added_source_reference = False

        if "entity_origin" not in existing_cols:
            conn.execute(
                f"""
                ALTER TABLE facilities
                ADD COLUMN entity_origin TEXT NOT NULL DEFAULT '{ENTITY_ORIGIN_MODEL_HUB}'
                CHECK (entity_origin IN ('{ENTITY_ORIGIN_REAL_REFERENCE}', '{ENTITY_ORIGIN_MODEL_HUB}'))
                """
            )
            added_entity_origin = True
        if "source_reference" not in existing_cols:
            conn.execute(
                f"""
                ALTER TABLE facilities
                ADD COLUMN source_reference TEXT NOT NULL DEFAULT '{DEFAULT_FACILITY_SOURCE_REFERENCE}'
                CHECK (length(trim(source_reference)) > 0 AND length(trim(source_reference, ' ' || char(9) || char(10) || char(13))) > 0)
                """
            )
            added_source_reference = True

        # Backfill hanya untuk kolom yang benar-benar baru ditambahkan agar tidak menimpa kolom/nilai lama
        if added_entity_origin:
            conn.executemany(
                """
                UPDATE facilities
                SET entity_origin = ?
                WHERE facility_id = ? AND entity_origin = ?
                """,
                [(fac[8], fac[0], ENTITY_ORIGIN_MODEL_HUB) for fac in _FACILITIES_SEED],
            )
        if added_source_reference:
            conn.executemany(
                """
                UPDATE facilities
                SET source_reference = ?
                WHERE facility_id = ? AND source_reference = ?
                """,
                [
                    (fac[9], fac[0], DEFAULT_FACILITY_SOURCE_REFERENCE)
                    for fac in _FACILITIES_SEED
                ],
            )

    def seed_simulation_data(self) -> Dict[str, int]:
        """
        Mengisi DATA SIMULASI awal secara idempoten (tanpa menggandakan data
        bila dijalankan berulang kali dan tanpa menimpa metadata fasilitas eksisting).
        """
        facilities_seed = list(_FACILITIES_SEED)

        vehicles_seed = [
            (
                "VEH_A1",
                "Ambulance_01 (ColdChain)",
                "COLD_CHAIN_AMBULANCE",
                1,
                2.0,
                8.0,
                450.0,
                "FAC_S0_BALIGE",
                "AVAILABLE",
            ),
            (
                "VEH_A2",
                "Ambulance_02 (General)",
                "GENERAL_AMBULANCE",
                0,
                15.0,
                25.0,
                500.0,
                "FAC_S0_BALIGE",
                "AVAILABLE",
            ),
            (
                "VEH_VA",
                "ColdChain_Van_A (DeepFreezer)",
                "DEEP_FREEZER_VAN",
                1,
                -25.0,
                -15.0,
                900.0,
                "FAC_S0_BALIGE",
                "AVAILABLE",
            ),
            (
                "VEH_VB",
                "ColdChain_Van_B (StandardCold)",
                "STANDARD_COLD_VAN",
                1,
                2.0,
                8.0,
                850.0,
                "FAC_S0_BALIGE",
                "AVAILABLE",
            ),
        ]

        inventory_seed = [
            (
                "INV_VAC_DPT_01",
                "VAC-DPT-HB",
                "BATCH-SIM-2601",
                "Vaksin DPT-HB-Hib (Pentabio) [Simulasi]",
                "VACCINE",
                "FAC_S0_BALIGE",
                320,
                0,
                "vial",
                85000.0,
                1,
                2.0,
                8.0,
                "2027-06-30",
            ),
            (
                "INV_VAC_CAMPAK_01",
                "VAC-MR-01",
                "BATCH-SIM-2602",
                "Vaksin Campak-Rubella (MR) [Simulasi]",
                "VACCINE",
                "FAC_S0_BALIGE",
                240,
                0,
                "vial",
                72000.0,
                1,
                2.0,
                8.0,
                "2027-05-15",
            ),
            (
                "INV_VAC_OPV_01",
                "VAC-OPV-01",
                "BATCH-SIM-2603",
                "Vaksin Polio Oral (OPV Deep Freeze) [Simulasi]",
                "VACCINE",
                "FAC_S0_BALIGE",
                180,
                0,
                "vial",
                45000.0,
                1,
                -25.0,
                -15.0,
                "2027-08-20",
            ),
            (
                "INV_MED_RL_01",
                "MED-RL-500",
                "BATCH-SIM-MED01",
                "Cairan Infus Ringer Laktat 500ml [Simulasi]",
                "ESSENTIAL_MEDICINE",
                "FAC_S0_BALIGE",
                600,
                0,
                "botol",
                18500.0,
                0,
                15.0,
                30.0,
                "2028-03-01",
            ),
            (
                "INV_MED_EPI_01",
                "MED-EPI-01",
                "BATCH-SIM-MED02",
                "Epinefrin Injeksi 1 mg/ml (Kit Anafilaksis) [Simulasi]",
                "ESSENTIAL_MEDICINE",
                "FAC_S0_BALIGE",
                150,
                0,
                "ampul",
                24000.0,
                0,
                15.0,
                25.0,
                "2027-11-30",
            ),
            (
                "INV_BMHP_ADS_01",
                "BMHP-ADS-05",
                "BATCH-SIM-BMHP1",
                "Auto-Disable Syringe 0.5 ml [Simulasi]",
                "BMHP",
                "FAC_S0_BALIGE",
                1200,
                0,
                "pcs",
                2500.0,
                0,
                10.0,
                35.0,
                "2029-01-31",
            ),
            (
                "INV_VAC_DPT_PORSEA",
                "VAC-DPT-HB",
                "BATCH-SIM-2601P",
                "Vaksin DPT-HB-Hib (Pentabio) [Simulasi]",
                "VACCINE",
                "FAC_S1_PORSEA",
                60,
                0,
                "vial",
                85000.0,
                1,
                2.0,
                8.0,
                "2027-06-30",
            ),
        ]

        shipments_seed = [
            (
                "SHP-SIM-0001",
                "FAC_S0_BALIGE",
                "FAC_S1_PORSEA",
                "VEH_VB",
                "S0 -> S1",
                19.00,
                "NORMAL",
                "DELIVERED",
                4250000.0,
                "[DATA SIMULASI] Pengiriman rutin vaksin 2-8°C ke RSUD Porsea",
            ),
            (
                "SHP-SIM-0002",
                "FAC_S0_BALIGE",
                "FAC_HKBP_BALIGE",
                "VEH_A1",
                "S0 -> S2",
                2.70,
                "EMERGENCY",
                "DELIVERED",
                4378500.0,
                "[DATA SIMULASI] Pengiriman vaksin & infus ke RSU HKBP Balige",
            ),
            (
                "SHP-SIM-0003",
                "FAC_S0_BALIGE",
                "FAC_PKM_LAGUBOTI",
                None,
                "S0 -> S5",
                7.70,
                "URGENT",
                "PENDING",
                1850000.0,
                "[DATA SIMULASI] Menunggu alokasi armada suhu ruang ke Puskesmas Laguboti",
            ),
        ]

        shipment_items_seed = [
            ("SHP-SIM-0001", "INV_VAC_DPT_01", 50, 85000.0, 4250000.0),
            ("SHP-SIM-0002", "INV_VAC_CAMPAK_01", 40, 72000.0, 2880000.0),
            ("SHP-SIM-0002", "INV_MED_RL_01", 81, 18500.0, 1498500.0),
            ("SHP-SIM-0003", "INV_MED_RL_01", 100, 18500.0, 1850000.0),
        ]

        cold_logs_seed = [
            (
                "SHP-SIM-0001",
                "VEH_VB",
                4.6,
                "COLD_BOX_01",
                0,
                "2026-12-08T08:30:00Z",
                "[DATA SIMULASI] Suhu stabil 2°C - 8°C tiba di RSUD Porsea",
            ),
            (
                "SHP-SIM-0002",
                "VEH_A1",
                4.8,
                "COLD_BOX_MAIN",
                0,
                "2026-12-10T07:15:00Z",
                "[DATA SIMULASI] Kompartemen vaksin 2°C - 8°C normal",
            ),
            (
                "SHP-SIM-0002",
                "VEH_A1",
                9.4,
                "PORTABLE_VACCINE_COOLER",
                1,
                "2026-12-10T08:05:00Z",
                "[DATA SIMULASI] Ekskursi suhu > 8°C terdeteksi di Balige; perlu inspeksi cool pack",
            ),
        ]

        with self.transaction() as conn:
            conn.executemany(
                """
                INSERT OR IGNORE INTO facilities (
                    facility_id, facility_code, name, facility_type, graph_node,
                    regency, address, has_cold_storage, entity_origin, source_reference,
                    is_simulation
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                """,
                facilities_seed,
            )
            conn.executemany(
                """
                INSERT OR IGNORE INTO vehicles (
                    vehicle_id, vehicle_name, vehicle_type, supports_cold_chain,
                    min_temp_c, max_temp_c, max_payload_kg, home_facility_id, status, is_simulation
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                """,
                vehicles_seed,
            )
            conn.executemany(
                """
                INSERT OR IGNORE INTO medical_inventory (
                    item_id, sku, batch_number, item_name, category, facility_id,
                    quantity_available, quantity_reserved, unit, unit_price_idr,
                    requires_cold_chain, required_min_temp_c, required_max_temp_c,
                    expiry_date, is_simulation
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                """,
                inventory_seed,
            )
            conn.executemany(
                """
                INSERT OR IGNORE INTO shipments (
                    shipment_id, origin_facility_id, destination_facility_id, vehicle_id,
                    planned_route, total_distance_km, priority_level, status,
                    total_cost_idr, notes, is_simulation
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                """,
                shipments_seed,
            )
            conn.executemany(
                """
                INSERT OR IGNORE INTO shipment_items (
                    shipment_id, item_id, quantity, unit_price_idr, subtotal_idr
                ) VALUES (?, ?, ?, ?, ?)
                """,
                shipment_items_seed,
            )
            # Hanya isi cold_chain_logs jika belum ada log untuk shipment seed agar tidak dobel
            existing_logs = conn.execute(
                "SELECT COUNT(*) AS cnt FROM cold_chain_logs WHERE shipment_id IN ('SHP-SIM-0001', 'SHP-SIM-0002')"
            ).fetchone()["cnt"]
            if existing_logs == 0:
                conn.executemany(
                    """
                    INSERT INTO cold_chain_logs (
                        shipment_id, vehicle_id, recorded_temp_c, sensor_location,
                        is_excursion, recorded_at, notes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    cold_logs_seed,
                )

        return self.get_table_counts()

    def initialize_and_seed(self) -> Dict[str, int]:
        """Inisialisasi skema sekaligus mengisi data simulasi secara idempoten."""
        self.init_schema()
        return self.seed_simulation_data()

    def get_table_counts(self) -> Dict[str, int]:
        """Mengembalikan jumlah baris setiap tabel operasional."""
        tables = (
            "facilities",
            "vehicles",
            "medical_inventory",
            "shipments",
            "shipment_items",
            "cold_chain_logs",
        )
        conn = self.get_connection()
        try:
            return {
                t: int(
                    conn.execute(f"SELECT COUNT(*) AS cnt FROM {t}").fetchone()["cnt"]
                )
                for t in tables
            }
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # READ / QUERY OPERATIONS (Parameterized)
    # ------------------------------------------------------------------

    def get_facility(self, facility_id_or_code: str) -> Dict[str, Any]:
        """
        Mengambil satu fasilitas berdasarkan facility_id, facility_code, atau graph_node.
        Pencocokan unik (facility_id / facility_code) diprioritaskan sebelum graph_node
        dengan urutan deterministik agar tidak bergantung pada urutan sisip baris.
        """
        key = (facility_id_or_code or "").strip()
        if not key:
            raise ValidationError("Parameter facility_id_or_code tidak boleh kosong.")
        conn = self.get_connection()
        try:
            row = conn.execute(
                """
                SELECT * FROM facilities
                WHERE facility_id = ? OR facility_code = ?
                LIMIT 1
                """,
                (key, key),
            ).fetchone()
            if row is None:
                row = conn.execute(
                    """
                    SELECT * FROM facilities
                    WHERE graph_node = ?
                    ORDER BY
                        CASE WHEN facility_id LIKE 'FAC_' || graph_node || '_%' THEN 0 ELSE 1 END,
                        CASE facility_type
                            WHEN 'DEPOT' THEN 0
                            WHEN 'HOSPITAL' THEN 1
                            WHEN 'TRANSIT_HUB' THEN 2
                            ELSE 3
                        END,
                        facility_id ASC
                    LIMIT 1
                    """,
                    (key,),
                ).fetchone()
            if row is None:
                raise RecordNotFoundError(
                    f"Fasilitas '{facility_id_or_code}' tidak ditemukan."
                )
            return dict(row)
        finally:
            conn.close()

    def list_facilities(
        self,
        facility_type: Optional[str] = None,
        entity_origin: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Mengembalikan daftar fasilitas, opsional difilter berdasarkan facility_type dan entity_origin."""
        clauses: List[str] = []
        params: List[Any] = []
        if facility_type is not None:
            clauses.append("facility_type = ?")
            params.append(facility_type.strip().upper())
        if entity_origin is not None:
            origin_clean = entity_origin.strip().upper()
            if origin_clean not in VALID_ENTITY_ORIGINS:
                raise ValidationError(
                    f"entity_origin tidak valid: '{entity_origin}'. Pilihan: {VALID_ENTITY_ORIGINS}."
                )
            clauses.append("entity_origin = ?")
            params.append(origin_clean)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        conn = self.get_connection()
        try:
            rows = conn.execute(
                f"SELECT * FROM facilities {where_sql} ORDER BY facility_id",
                tuple(params),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_vehicle(self, vehicle_id_or_name: str) -> Dict[str, Any]:
        """Mengambil satu armada kendaraan berdasarkan vehicle_id atau vehicle_name."""
        key = (vehicle_id_or_name or "").strip()
        if not key:
            raise ValidationError("Parameter vehicle_id_or_name tidak boleh kosong.")
        conn = self.get_connection()
        try:
            row = conn.execute(
                "SELECT * FROM vehicles WHERE vehicle_id = ? OR vehicle_name = ? LIMIT 1",
                (key, key),
            ).fetchone()
            if row is None:
                raise RecordNotFoundError(
                    f"Kendaraan '{vehicle_id_or_name}' tidak ditemukan."
                )
            return dict(row)
        finally:
            conn.close()

    def list_vehicles(
        self,
        status: Optional[str] = None,
        cold_chain_only: bool = False,
    ) -> List[Dict[str, Any]]:
        """Mengembalikan daftar kendaraan dengan filter status dan kapabilitas cold-chain."""
        clauses: List[str] = []
        params: List[Any] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status.strip().upper())
        if cold_chain_only:
            clauses.append("supports_cold_chain = 1")
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        conn = self.get_connection()
        try:
            rows = conn.execute(
                f"SELECT * FROM vehicles {where_sql} ORDER BY vehicle_id",
                tuple(params),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def check_inventory_stock(
        self,
        item_query: Optional[str] = None,
        facility_id_or_code: Optional[str] = None,
        category: Optional[str] = None,
        cold_chain_only: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Memeriksa stok inventaris medis secara terstruktur dengan join ke nama fasilitas.
        """
        clauses: List[str] = []
        params: List[Any] = []

        if item_query and item_query.strip():
            q = item_query.strip()
            escaped_q = q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            like_q = f"%{escaped_q}%"
            clauses.append(
                "(LOWER(m.item_id) = LOWER(?) "
                "OR LOWER(m.sku) LIKE LOWER(?) ESCAPE '\\' "
                "OR LOWER(m.item_name) LIKE LOWER(?) ESCAPE '\\')"
            )
            params.extend([q, like_q, like_q])

        if facility_id_or_code and facility_id_or_code.strip():
            f_key = facility_id_or_code.strip()
            clauses.append(
                "(f.facility_id = ? OR f.facility_code = ? OR f.graph_node = ?)"
            )
            params.extend([f_key, f_key, f_key])

        if category and category.strip():
            clauses.append("m.category = ?")
            params.append(category.strip().upper())

        if cold_chain_only:
            clauses.append("m.requires_cold_chain = 1")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query_sql = f"""
            SELECT
                m.*,
                f.facility_code,
                f.name AS facility_name,
                f.graph_node
            FROM medical_inventory m
            JOIN facilities f ON f.facility_id = m.facility_id
            {where_sql}
            ORDER BY m.item_id
        """
        conn = self.get_connection()
        try:
            rows = conn.execute(query_sql, tuple(params)).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_inventory_item(self, item_id: str) -> Dict[str, Any]:
        """Mengambil detail satu item inventaris berdasarkan item_id."""
        key = (item_id or "").strip()
        if not key:
            raise ValidationError("Parameter item_id tidak boleh kosong.")
        conn = self.get_connection()
        try:
            row = conn.execute(
                """
                SELECT m.*, f.facility_code, f.name AS facility_name
                FROM medical_inventory m
                JOIN facilities f ON f.facility_id = m.facility_id
                WHERE m.item_id = ?
                """,
                (key,),
            ).fetchone()
            if row is None:
                raise RecordNotFoundError(
                    f"Item inventaris '{item_id}' tidak ditemukan."
                )
            return dict(row)
        finally:
            conn.close()

    def get_shipment_status(self, shipment_id: str) -> Dict[str, Any]:
        """Mengambil status lengkap pengiriman beserta item dan log suhu cold-chain."""
        key = (shipment_id or "").strip()
        if not key:
            raise ValidationError("Parameter shipment_id tidak boleh kosong.")
        conn = self.get_connection()
        try:
            shipment_row = conn.execute(
                """
                SELECT
                    s.*,
                    fo.facility_code AS origin_code,
                    fo.name AS origin_name,
                    fd.facility_code AS destination_code,
                    fd.name AS destination_name,
                    v.vehicle_name,
                    v.vehicle_type,
                    v.supports_cold_chain
                FROM shipments s
                JOIN facilities fo ON fo.facility_id = s.origin_facility_id
                JOIN facilities fd ON fd.facility_id = s.destination_facility_id
                LEFT JOIN vehicles v ON v.vehicle_id = s.vehicle_id
                WHERE s.shipment_id = ?
                """,
                (key,),
            ).fetchone()
            if shipment_row is None:
                raise RecordNotFoundError(
                    f"Pengiriman '{shipment_id}' tidak ditemukan."
                )

            items_rows = conn.execute(
                """
                SELECT
                    si.*,
                    m.sku,
                    m.batch_number,
                    m.item_name,
                    m.category,
                    m.unit,
                    m.requires_cold_chain,
                    m.required_min_temp_c,
                    m.required_max_temp_c
                FROM shipment_items si
                JOIN medical_inventory m ON m.item_id = si.item_id
                WHERE si.shipment_id = ?
                ORDER BY si.shipment_item_id
                """,
                (key,),
            ).fetchall()

            logs_rows = conn.execute(
                """
                SELECT * FROM cold_chain_logs
                WHERE shipment_id = ?
                ORDER BY recorded_at DESC, log_id DESC
                """,
                (key,),
            ).fetchall()

            result = dict(shipment_row)
            result["items"] = [dict(r) for r in items_rows]
            result["cold_chain_logs"] = [dict(r) for r in logs_rows]
            result["has_temp_excursion"] = any(
                int(r["is_excursion"]) == 1 for r in logs_rows
            )
            return result
        finally:
            conn.close()

    def list_shipments(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        """Mengembalikan daftar pengiriman, opsional difilter berdasarkan status."""
        conn = self.get_connection()
        try:
            if status is not None:
                rows = conn.execute(
                    "SELECT * FROM shipments WHERE status = ? ORDER BY created_at DESC, shipment_id",
                    (status.strip().upper(),),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM shipments ORDER BY created_at DESC, shipment_id"
                ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # CREATE / UPDATE / DELETE OPERATIONS (Transactional & Validated)
    # ------------------------------------------------------------------

    def create_facility(
        self,
        facility_id: str,
        facility_code: str,
        name: str,
        facility_type: str,
        regency: str,
        address: str,
        graph_node: Optional[str] = None,
        has_cold_storage: int = 1,
        entity_origin: str = ENTITY_ORIGIN_MODEL_HUB,
        source_reference: str = DEFAULT_FACILITY_SOURCE_REFERENCE,
    ) -> Dict[str, Any]:
        """Menambahkan fasilitas kesehatan baru secara tervalidasi."""
        if not facility_id.strip() or not facility_code.strip() or not name.strip():
            raise ValidationError("facility_id, facility_code, dan name wajib diisi.")
        origin_clean = (entity_origin or "").strip().upper()
        if origin_clean not in VALID_ENTITY_ORIGINS:
            raise ValidationError(
                f"entity_origin tidak valid: '{entity_origin}'. Pilihan: {VALID_ENTITY_ORIGINS}."
            )
        source_ref_clean = (source_reference or "").strip()
        if not source_ref_clean:
            raise ValidationError("source_reference tidak boleh kosong.")
        with self.transaction() as conn:
            try:
                conn.execute(
                    """
                    INSERT INTO facilities (
                        facility_id, facility_code, name, facility_type, graph_node,
                        regency, address, has_cold_storage, entity_origin, source_reference,
                        is_simulation
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                    """,
                    (
                        facility_id.strip(),
                        facility_code.strip(),
                        name.strip(),
                        facility_type.strip().upper(),
                        graph_node.strip() if graph_node else None,
                        regency.strip(),
                        address.strip(),
                        int(has_cold_storage),
                        origin_clean,
                        source_ref_clean,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise ValidationError(f"Gagal menambahkan fasilitas: {exc}") from exc
        return self.get_facility(facility_id)

    def update_inventory_stock(
        self, item_id: str, delta_quantity: int
    ) -> Dict[str, Any]:
        """
        Memperbarui stok inventaris secara atomik (positif untuk penambahan, negatif untuk pengurangan).
        Menolak jika item tidak ada atau stok menjadi negatif.
        """
        if not isinstance(delta_quantity, int) or isinstance(delta_quantity, bool):
            raise ValidationError("delta_quantity harus berupa bilangan bulat.")
        key = (item_id or "").strip()
        if not key:
            raise ValidationError("item_id tidak boleh kosong.")

        now_iso = datetime.now(timezone.utc).isoformat()
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT quantity_available FROM medical_inventory WHERE item_id = ?",
                (key,),
            ).fetchone()
            if row is None:
                raise RecordNotFoundError(
                    f"Item inventaris '{item_id}' tidak ditemukan."
                )

            new_qty = int(row["quantity_available"]) + delta_quantity
            if new_qty < 0:
                raise ValidationError(
                    f"Stok tidak mencukupi untuk '{item_id}': tersedia {row['quantity_available']}, perubahan {delta_quantity}."
                )

            conn.execute(
                """
                UPDATE medical_inventory
                SET quantity_available = ?, updated_at = ?
                WHERE item_id = ?
                """,
                (new_qty, now_iso, key),
            )
        return self.get_inventory_item(key)

    def create_shipment(
        self,
        origin_facility_id: str,
        destination_facility_id: str,
        items: List[Dict[str, Any]],
        vehicle_id: Optional[str] = None,
        planned_route: Optional[str] = None,
        total_distance_km: float = 0.0,
        priority_level: str = "NORMAL",
        notes: Optional[str] = None,
        shipment_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Membuat order distribusi baru dalam SATU transaksi atomik:
        1. Validasi fasilitas asal/tujuan (harus ada dan berbeda).
        2. Validasi seluruh item (item ada, milik fasilitas asal, stok cukup, qty > 0).
        3. Jika vehicle_id diberikan, validasi kendaraan AVAILABLE dan patuh aturan cold-chain.
        4. Kurangi langsung `quantity_available` (kolom `quantity_reserved` dipertahankan untuk
           ekstensi reservasi bertahap), simpan header shipment & shipment_items, update status armada.
        Jika salah satu langkah gagal, seluruh perubahan dibatalkan (ROLLBACK).
        """
        origin_key = (origin_facility_id or "").strip()
        dest_key = (destination_facility_id or "").strip()
        if not origin_key or not dest_key:
            raise ValidationError(
                "origin_facility_id dan destination_facility_id wajib diisi."
            )
        if not items or not isinstance(items, list):
            raise ValidationError("Daftar items pengiriman tidak boleh kosong.")
        if total_distance_km < 0:
            raise ValidationError("total_distance_km tidak boleh bernilai negatif.")

        prio = (priority_level or "NORMAL").strip().upper()
        if prio not in ("EMERGENCY", "URGENT", "NORMAL"):
            raise ValidationError(f"priority_level '{priority_level}' tidak valid.")

        if shipment_id is not None:
            if not isinstance(shipment_id, str) or not shipment_id.strip():
                raise ValidationError(
                    "shipment_id tidak boleh berupa string kosong atau hanya spasi."
                )
            new_shipment_id = shipment_id.strip()
        else:
            new_shipment_id = f"SHP-{uuid.uuid4().hex[:8].upper()}"
        now_iso = datetime.now(timezone.utc).isoformat()

        with self.transaction() as conn:
            # 1. Validasi fasilitas asal & tujuan
            origin_row = conn.execute(
                "SELECT facility_id FROM facilities WHERE facility_id = ? OR facility_code = ?",
                (origin_key, origin_key),
            ).fetchone()
            if origin_row is None:
                raise RecordNotFoundError(
                    f"Fasilitas asal '{origin_facility_id}' tidak ditemukan."
                )

            dest_row = conn.execute(
                "SELECT facility_id FROM facilities WHERE facility_id = ? OR facility_code = ?",
                (dest_key, dest_key),
            ).fetchone()
            if dest_row is None:
                raise RecordNotFoundError(
                    f"Fasilitas tujuan '{destination_facility_id}' tidak ditemukan."
                )

            resolved_origin = origin_row["facility_id"]
            resolved_dest = dest_row["facility_id"]
            if resolved_origin == resolved_dest:
                raise ValidationError("Fasilitas asal dan tujuan tidak boleh sama.")

            # 2. Validasi setiap item, cek ketersediaan stok, dan kumpulkan kebutuhan cold-chain
            prepared_items: List[Tuple[str, int, float, float]] = []
            seen_item_ids = set()
            requires_cold_chain = False
            total_cost_idr = 0.0

            for entry in items:
                if (
                    not isinstance(entry, dict)
                    or "item_id" not in entry
                    or "quantity" not in entry
                ):
                    raise ValidationError(
                        "Setiap entry item wajib memiliki 'item_id' dan 'quantity'."
                    )

                item_id = str(entry["item_id"]).strip()
                qty = entry["quantity"]
                if not isinstance(qty, int) or isinstance(qty, bool) or qty <= 0:
                    raise ValidationError(
                        f"Quantity untuk '{item_id}' harus bilangan bulat > 0."
                    )
                if item_id in seen_item_ids:
                    raise ValidationError(
                        f"Duplikasi item_id '{item_id}' dalam satu order pengiriman."
                    )
                seen_item_ids.add(item_id)

                inv_row = conn.execute(
                    "SELECT * FROM medical_inventory WHERE item_id = ?",
                    (item_id,),
                ).fetchone()
                if inv_row is None:
                    raise RecordNotFoundError(
                        f"Item inventaris '{item_id}' tidak ditemukan."
                    )
                if inv_row["facility_id"] != resolved_origin:
                    raise ValidationError(
                        f"Item '{item_id}' berada di '{inv_row['facility_id']}', bukan di fasilitas asal '{resolved_origin}'."
                    )
                available = int(inv_row["quantity_available"])
                if available < qty:
                    raise ValidationError(
                        f"Stok tidak mencukupi untuk '{item_id}': tersedia {available}, diminta {qty}."
                    )

                if int(inv_row["requires_cold_chain"]) == 1:
                    requires_cold_chain = True

                unit_price = float(inv_row["unit_price_idr"])
                subtotal = unit_price * qty
                total_cost_idr += subtotal
                prepared_items.append((item_id, qty, unit_price, subtotal))

            # 3. Validasi armada kendaraan (bila ditugaskan)
            resolved_vehicle_id: Optional[str] = None
            initial_status = "PENDING"
            if vehicle_id is not None and str(vehicle_id).strip():
                veh_key = str(vehicle_id).strip()
                veh_row = conn.execute(
                    "SELECT * FROM vehicles WHERE vehicle_id = ? OR vehicle_name = ?",
                    (veh_key, veh_key),
                ).fetchone()
                if veh_row is None:
                    raise RecordNotFoundError(
                        f"Kendaraan '{vehicle_id}' tidak ditemukan."
                    )
                if veh_row["status"] != "AVAILABLE":
                    raise ValidationError(
                        f"Kendaraan '{veh_row['vehicle_id']}' tidak tersedia (status saat ini: {veh_row['status']})."
                    )
                if requires_cold_chain and int(veh_row["supports_cold_chain"]) != 1:
                    raise ValidationError(
                        f"Kendaraan '{veh_row['vehicle_name']}' bukan armada cold-chain, tidak dapat mengangkut item sensitif suhu."
                    )
                resolved_vehicle_id = veh_row["vehicle_id"]
                initial_status = "ASSIGNED"

            # 4. Mutasi atomik: simpan header shipment, kurangi stok, simpan shipment_items, update kendaraan
            try:
                conn.execute(
                    """
                    INSERT INTO shipments (
                        shipment_id, origin_facility_id, destination_facility_id, vehicle_id,
                        planned_route, total_distance_km, priority_level, status,
                        total_cost_idr, notes, created_at, updated_at, is_simulation
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                    """,
                    (
                        new_shipment_id,
                        resolved_origin,
                        resolved_dest,
                        resolved_vehicle_id,
                        planned_route,
                        float(total_distance_km),
                        prio,
                        initial_status,
                        total_cost_idr,
                        notes,
                        now_iso,
                        now_iso,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise ValidationError(
                    f"Gagal membuat shipment '{new_shipment_id}': {exc}"
                ) from exc

            for item_id, qty, unit_price, subtotal in prepared_items:
                conn.execute(
                    """
                    UPDATE medical_inventory
                    SET quantity_available = quantity_available - ?, updated_at = ?
                    WHERE item_id = ?
                    """,
                    (qty, now_iso, item_id),
                )
                conn.execute(
                    """
                    INSERT INTO shipment_items (
                        shipment_id, item_id, quantity, unit_price_idr, subtotal_idr
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (new_shipment_id, item_id, qty, unit_price, subtotal),
                )

            if resolved_vehicle_id is not None:
                conn.execute(
                    "UPDATE vehicles SET status = 'ASSIGNED' WHERE vehicle_id = ?",
                    (resolved_vehicle_id,),
                )

        return self.get_shipment_status(new_shipment_id)

    def update_shipment_status(
        self, shipment_id: str, new_status: str
    ) -> Dict[str, Any]:
        """
        Memperbarui status pengiriman dengan validasi transisi state serta
        sinkronisasi status kendaraan dan pengembalian stok bila dibatalkan.
        """
        key = (shipment_id or "").strip()
        if not key:
            raise ValidationError("Parameter shipment_id tidak boleh kosong.")
        target = (new_status or "").strip().upper()
        valid_transitions = {
            "PENDING": {"ASSIGNED", "IN_TRANSIT", "CANCELLED"},
            "ASSIGNED": {"IN_TRANSIT", "DELIVERED", "CANCELLED"},
            "IN_TRANSIT": {"DELIVERED", "CANCELLED"},
            "DELIVERED": set(),
            "CANCELLED": set(),
        }
        if target not in valid_transitions:
            raise ValidationError(f"Status pengiriman '{new_status}' tidak valid.")

        now_iso = datetime.now(timezone.utc).isoformat()
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT shipment_id, status, vehicle_id FROM shipments WHERE shipment_id = ?",
                (key,),
            ).fetchone()
            if row is None:
                raise RecordNotFoundError(
                    f"Pengiriman '{shipment_id}' tidak ditemukan."
                )

            current_status = row["status"]
            if target not in valid_transitions[current_status]:
                raise ValidationError(
                    f"Transisi status tidak diizinkan: {current_status} -> {target}."
                )

            conn.execute(
                "UPDATE shipments SET status = ?, updated_at = ? WHERE shipment_id = ?",
                (target, now_iso, key),
            )

            veh_id = row["vehicle_id"]
            if veh_id is not None:
                if target == "IN_TRANSIT":
                    conn.execute(
                        "UPDATE vehicles SET status = 'IN_TRANSIT' WHERE vehicle_id = ?",
                        (veh_id,),
                    )
                elif target in ("DELIVERED", "CANCELLED"):
                    conn.execute(
                        "UPDATE vehicles SET status = 'AVAILABLE' WHERE vehicle_id = ?",
                        (veh_id,),
                    )

            # Jika dibatalkan sebelum terkirim, kembalikan stok item ke inventaris asal
            if target == "CANCELLED":
                items = conn.execute(
                    "SELECT item_id, quantity FROM shipment_items WHERE shipment_id = ?",
                    (key,),
                ).fetchall()
                for it in items:
                    conn.execute(
                        """
                        UPDATE medical_inventory
                        SET quantity_available = quantity_available + ?, updated_at = ?
                        WHERE item_id = ?
                        """,
                        (int(it["quantity"]), now_iso, it["item_id"]),
                    )

        return self.get_shipment_status(key)

    def record_cold_chain_log(
        self,
        shipment_id: str,
        vehicle_id: str,
        recorded_temp_c: float,
        sensor_location: str,
        notes: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Mencatat pembacaan suhu rantai dingin dan mendeteksi ekskursi suhu otomatis
        terhadap batas aman item pada pengiriman terkait.
        """
        if not (-80.0 <= float(recorded_temp_c) <= 60.0):
            raise ValidationError(
                "recorded_temp_c di luar rentang sensor valid (-80.0 s/d 60.0 °C)."
            )
        if not (sensor_location or "").strip():
            raise ValidationError("sensor_location tidak boleh kosong.")

        now_iso = datetime.now(timezone.utc).isoformat()
        with self.transaction() as conn:
            shp = conn.execute(
                "SELECT shipment_id FROM shipments WHERE shipment_id = ?",
                (shipment_id.strip(),),
            ).fetchone()
            if shp is None:
                raise RecordNotFoundError(
                    f"Pengiriman '{shipment_id}' tidak ditemukan."
                )

            veh = conn.execute(
                "SELECT vehicle_id FROM vehicles WHERE vehicle_id = ?",
                (vehicle_id.strip(),),
            ).fetchone()
            if veh is None:
                raise RecordNotFoundError(f"Kendaraan '{vehicle_id}' tidak ditemukan.")

            # Hitung rentang suhu terketat dari item cold-chain dalam shipment ini
            bounds = conn.execute(
                """
                SELECT
                    MAX(m.required_min_temp_c) AS strict_min,
                    MIN(m.required_max_temp_c) AS strict_max
                FROM shipment_items si
                JOIN medical_inventory m ON m.item_id = si.item_id
                WHERE si.shipment_id = ? AND m.requires_cold_chain = 1
                """,
                (shipment_id.strip(),),
            ).fetchone()

            is_excursion = 0
            if (
                bounds
                and bounds["strict_min"] is not None
                and bounds["strict_max"] is not None
            ):
                if recorded_temp_c < float(
                    bounds["strict_min"]
                ) or recorded_temp_c > float(bounds["strict_max"]):
                    is_excursion = 1

            cur = conn.execute(
                """
                INSERT INTO cold_chain_logs (
                    shipment_id, vehicle_id, recorded_temp_c, sensor_location,
                    is_excursion, recorded_at, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    shipment_id.strip(),
                    vehicle_id.strip(),
                    float(recorded_temp_c),
                    sensor_location.strip(),
                    is_excursion,
                    now_iso,
                    notes,
                ),
            )
            log_row = conn.execute(
                "SELECT * FROM cold_chain_logs WHERE log_id = ?",
                (cur.lastrowid,),
            ).fetchone()
            return dict(log_row)

    def delete_shipment(self, shipment_id: str) -> bool:
        """
        Menghapus shipment (menguji ON DELETE CASCADE ke shipment_items & cold_chain_logs).
        Hanya mengizinkan hapus untuk shipment berstatus PENDING atau CANCELLED;
        jika masih PENDING, stok yang sudah dipotong dikembalikan terlebih dahulu.
        """
        key = (shipment_id or "").strip()
        if not key:
            raise ValidationError("Parameter shipment_id tidak boleh kosong.")
        now_iso = datetime.now(timezone.utc).isoformat()
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT status FROM shipments WHERE shipment_id = ?",
                (key,),
            ).fetchone()
            if row is None:
                raise RecordNotFoundError(
                    f"Pengiriman '{shipment_id}' tidak ditemukan."
                )
            if row["status"] in ("ASSIGNED", "IN_TRANSIT", "DELIVERED"):
                raise ValidationError(
                    f"Pengiriman '{shipment_id}' berstatus '{row['status']}' tidak boleh dihapus langsung; batalkan terlebih dahulu bila masih berjalan."
                )
            if row["status"] == "PENDING":
                items = conn.execute(
                    "SELECT item_id, quantity FROM shipment_items WHERE shipment_id = ?",
                    (key,),
                ).fetchall()
                for it in items:
                    conn.execute(
                        """
                        UPDATE medical_inventory
                        SET quantity_available = quantity_available + ?, updated_at = ?
                        WHERE item_id = ?
                        """,
                        (int(it["quantity"]), now_iso, it["item_id"]),
                    )
            conn.execute("DELETE FROM shipments WHERE shipment_id = ?", (key,))
        return True

    def delete_facility(self, facility_id: str) -> bool:
        """
        Menghapus fasilitas jika tidak lagi dirujuk oleh tabel lain (ON DELETE RESTRICT).
        """
        key = (facility_id or "").strip()
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT facility_id FROM facilities WHERE facility_id = ?",
                (key,),
            ).fetchone()
            if row is None:
                raise RecordNotFoundError(f"Fasilitas '{facility_id}' tidak ditemukan.")
            try:
                conn.execute("DELETE FROM facilities WHERE facility_id = ?", (key,))
            except sqlite3.IntegrityError as exc:
                raise ValidationError(
                    f"Fasilitas '{facility_id}' tidak dapat dihapus karena masih direferensikan oleh tabel lain: {exc}"
                ) from exc
        return True
