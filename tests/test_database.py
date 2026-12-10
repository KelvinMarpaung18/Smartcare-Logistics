"""
Pengujian Database Operasional SQLite (Tahap 2 - Bagian B).
Memverifikasi:
1. Inisialisasi skema 6 tabel & PRAGMA foreign_keys = ON
2. Relasi, Foreign Key, ON DELETE RESTRICT, dan ON DELETE CASCADE
3. Operasi CRUD (Create, Read, Update, Delete)
4. Penolakan data tidak valid & proteksi SQL injection
5. Rollback transaksi atomik ketika terjadi kegagalan di tengah proses
6. Idempotensi seeding berulang
7. Persistensi data setelah koneksi ditutup dan dibuka ulang
"""

import sqlite3
import pytest

from smartcare_logistics.database import (
    OperationalDatabase,
    RecordNotFoundError,
    ValidationError,
)


@pytest.fixture
def seeded_db(tmp_path):
    """Membuat instance database SQLite terisolasi dan terisi data simulasi."""
    db_file = tmp_path / "smartcare_test.db"
    db = OperationalDatabase(db_path=db_file)
    db.initialize_and_seed()
    return db


def test_schema_initialization_and_foreign_keys_enabled(tmp_path):
    """1. Memastikan 6 tabel terbentuk dan PRAGMA foreign_keys aktif."""
    db = OperationalDatabase(db_path=tmp_path / "init_only.db")
    db.init_schema()

    conn = db.get_connection()
    try:
        fk_status = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert fk_status == 1

        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        expected = {
            "facilities",
            "vehicles",
            "medical_inventory",
            "shipments",
            "shipment_items",
            "cold_chain_logs",
        }
        assert expected.issubset(tables)
    finally:
        conn.close()


def test_idempotent_repeated_seeding(tmp_path):
    """6. Memastikan seeding berulang tidak menggandakan data di seluruh tabel."""
    db = OperationalDatabase(db_path=tmp_path / "seed_repeat.db")
    counts_1 = db.initialize_and_seed()
    counts_2 = db.initialize_and_seed()
    counts_3 = db.seed_simulation_data()

    assert counts_1 == counts_2 == counts_3
    assert counts_1["facilities"] == 13
    assert counts_1["vehicles"] == 5
    assert counts_1["medical_inventory"] == 9
    assert counts_1["shipments"] == 3
    assert counts_1["shipment_items"] == 5
    assert counts_1["cold_chain_logs"] == 3

    # Pastikan seluruh baris ditandai sebagai data simulasi
    facilities = db.list_facilities()
    assert all(f["is_simulation"] == 1 for f in facilities)


def test_foreign_key_constraints_and_referential_integrity(seeded_db):
    """2. Menguji penegakan Foreign Key, ON DELETE RESTRICT, dan ON DELETE CASCADE."""
    # Tidak boleh memasukkan inventaris ke facility_id yang tidak ada
    with pytest.raises(sqlite3.IntegrityError):
        with seeded_db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO medical_inventory (
                    item_id, sku, batch_number, item_name, category, facility_id,
                    quantity_available, unit, unit_price_idr, requires_cold_chain,
                    required_min_temp_c, required_max_temp_c, expiry_date
                ) VALUES ('BAD_INV', 'SKU-X', 'B1', 'Obat X', 'ESSENTIAL_MEDICINE',
                          'FAC_TIDAK_ADA', 10, 'box', 1000.0, 0, 15.0, 25.0, '2027-01-01')
                """
            )

    # Tidak boleh menghapus fasilitas yang masih dirujuk oleh vehicles/inventory/shipments
    with pytest.raises(ValidationError):
        seeded_db.delete_facility("FAC_S0_BALIGE")

    # Fasilitas baru yang belum dirujuk boleh dibuat lalu dihapus
    created = seeded_db.create_facility(
        facility_id="FAC_TEMP_TEST",
        facility_code="PKM_Temp",
        name="Puskesmas Uji Sementara",
        facility_type="PUSKESMAS",
        regency="Kabupaten Toba",
        address="Balige (Simulasi)",
    )
    assert created["facility_id"] == "FAC_TEMP_TEST"
    assert seeded_db.delete_facility("FAC_TEMP_TEST") is True
    with pytest.raises(RecordNotFoundError):
        seeded_db.get_facility("FAC_TEMP_TEST")


def test_crud_inventory_shipment_and_cold_chain_logs(seeded_db):
    """3. Menguji operasi Insert, Read, Update, dan Delete lengkap antar tabel."""
    # Read stok awal
    stock_before = seeded_db.get_inventory_item("INV_VAC_DPT_01")["quantity_available"]
    assert stock_before == 320

    # Update stok (+30, lalu -10)
    updated_plus = seeded_db.update_inventory_stock("INV_VAC_DPT_01", 30)
    assert updated_plus["quantity_available"] == 350
    updated_minus = seeded_db.update_inventory_stock("INV_VAC_DPT_01", -10)
    assert updated_minus["quantity_available"] == 340

    # Create shipment dengan armada cold-chain + 2 item
    shipment = seeded_db.create_shipment(
        shipment_id="SHP-TEST-100",
        origin_facility_id="FAC_S0_BALIGE",
        destination_facility_id="FAC_S6_PANGURURAN",
        vehicle_id="VEH_A1",
        planned_route="S0 -> S7 -> S6",
        total_distance_km=105.0,
        priority_level="EMERGENCY",
        items=[
            {"item_id": "INV_VAC_DPT_01", "quantity": 40},
            {"item_id": "INV_BLD_O_01", "quantity": 5},
        ],
        notes="Uji CRUD pengiriman darurat",
    )
    assert shipment["status"] == "ASSIGNED"
    assert shipment["vehicle_id"] == "VEH_A1"
    assert len(shipment["items"]) == 2
    assert shipment["total_cost_idr"] == pytest.approx(40 * 85000.0 + 5 * 360000.0)

    # Stok berkurang & kendaraan menjadi ASSIGNED
    assert seeded_db.get_inventory_item("INV_VAC_DPT_01")["quantity_available"] == 300
    assert seeded_db.get_inventory_item("INV_BLD_O_01")["quantity_available"] == 40
    assert seeded_db.get_vehicle("VEH_A1")["status"] == "ASSIGNED"

    # Update status -> IN_TRANSIT
    in_transit = seeded_db.update_shipment_status("SHP-TEST-100", "IN_TRANSIT")
    assert in_transit["status"] == "IN_TRANSIT"
    assert seeded_db.get_vehicle("VEH_A1")["status"] == "IN_TRANSIT"

    # Catat log suhu normal (4.5°C dalam rentang ketat 2.0-6.0°C) & ekskursi (10.2°C)
    log_ok = seeded_db.record_cold_chain_log(
        "SHP-TEST-100", "VEH_A1", 4.5, "COLD_BOX_MAIN", "Normal"
    )
    assert log_ok["is_excursion"] == 0

    log_exc = seeded_db.record_cold_chain_log(
        "SHP-TEST-100", "VEH_A1", 10.2, "COLD_BOX_MAIN", "Suhu naik"
    )
    assert log_exc["is_excursion"] == 1

    status_check = seeded_db.get_shipment_status("SHP-TEST-100")
    assert status_check["has_temp_excursion"] is True
    assert len(status_check["cold_chain_logs"]) == 2

    # Batalkan pengiriman -> status CANCELLED, kendaraan kembali AVAILABLE, stok pulih
    cancelled = seeded_db.update_shipment_status("SHP-TEST-100", "CANCELLED")
    assert cancelled["status"] == "CANCELLED"
    assert seeded_db.get_vehicle("VEH_A1")["status"] == "AVAILABLE"
    assert seeded_db.get_inventory_item("INV_VAC_DPT_01")["quantity_available"] == 340
    assert seeded_db.get_inventory_item("INV_BLD_O_01")["quantity_available"] == 45

    # Delete shipment -> ON DELETE CASCADE menghapus shipment_items & cold_chain_logs
    assert seeded_db.delete_shipment("SHP-TEST-100") is True
    with pytest.raises(RecordNotFoundError):
        seeded_db.get_shipment_status("SHP-TEST-100")

    conn = seeded_db.get_connection()
    try:
        orphan_items = conn.execute(
            "SELECT COUNT(*) FROM shipment_items WHERE shipment_id = ?", ("SHP-TEST-100",)
        ).fetchone()[0]
        orphan_logs = conn.execute(
            "SELECT COUNT(*) FROM cold_chain_logs WHERE shipment_id = ?", ("SHP-TEST-100",)
        ).fetchone()[0]
        assert orphan_items == 0
        assert orphan_logs == 0
    finally:
        conn.close()


def test_invalid_inputs_and_business_rule_rejections(seeded_db):
    """4. Menguji penolakan data tidak valid dan proteksi SQL injection."""
    # Stok tidak boleh menjadi negatif
    with pytest.raises(ValidationError):
        seeded_db.update_inventory_stock("INV_BLD_O_01", -999)

    # Item non-existent
    with pytest.raises(RecordNotFoundError):
        seeded_db.update_inventory_stock("ITEM_PALSU", 5)

    # Pengiriman asal == tujuan ditolak
    with pytest.raises(ValidationError):
        seeded_db.create_shipment(
            origin_facility_id="FAC_S0_BALIGE",
            destination_facility_id="FAC_S0_BALIGE",
            items=[{"item_id": "INV_VAC_DPT_01", "quantity": 1}],
        )

    # Item cold-chain dilarang memakai Ambulance_02 (General)
    with pytest.raises(ValidationError):
        seeded_db.create_shipment(
            origin_facility_id="FAC_S0_BALIGE",
            destination_facility_id="FAC_S1_PORSEA",
            vehicle_id="VEH_A2",
            items=[{"item_id": "INV_VAC_DPT_01", "quantity": 5}],
        )

    # Armada sedang IN_TRANSIT tidak boleh ditugaskan
    with pytest.raises(ValidationError):
        seeded_db.create_shipment(
            origin_facility_id="FAC_S0_BALIGE",
            destination_facility_id="FAC_S1_PORSEA",
            vehicle_id="VEH_VA",
            items=[{"item_id": "INV_MED_RL_01", "quantity": 5}],
        )

    # Kuantitas <= 0 atau duplikat item dalam satu order ditolak
    with pytest.raises(ValidationError):
        seeded_db.create_shipment(
            origin_facility_id="FAC_S0_BALIGE",
            destination_facility_id="FAC_S1_PORSEA",
            items=[{"item_id": "INV_MED_RL_01", "quantity": 0}],
        )
    with pytest.raises(ValidationError):
        seeded_db.create_shipment(
            origin_facility_id="FAC_S0_BALIGE",
            destination_facility_id="FAC_S1_PORSEA",
            items=[
                {"item_id": "INV_MED_RL_01", "quantity": 1},
                {"item_id": "INV_MED_RL_01", "quantity": 2},
            ],
        )

    # Item dari fasilitas lain (Porsea) tidak bisa dikirim dari origin Balige
    with pytest.raises(ValidationError):
        seeded_db.create_shipment(
            origin_facility_id="FAC_S0_BALIGE",
            destination_facility_id="FAC_S3_TARUTUNG",
            items=[{"item_id": "INV_VAC_DPT_PORSEA", "quantity": 1}],
        )

    # Transisi status ilegal: DELIVERED -> PENDING
    with pytest.raises(ValidationError):
        seeded_db.update_shipment_status("SHP-SIM-0001", "PENDING")

    # Parameterized query aman dari payload SQL injection
    inj = seeded_db.check_inventory_stock(item_query="' OR '1'='1")
    assert inj == []


def test_transaction_rollback_on_mid_operation_failure(seeded_db):
    """5. Memastikan ROLLBACK penuh bila transaksi gagal di tengah operasi multi-langkah."""
    dpt_before = seeded_db.get_inventory_item("INV_VAC_DPT_01")["quantity_available"]
    bld_before = seeded_db.get_inventory_item("INV_BLD_O_01")["quantity_available"]
    shipments_before = seeded_db.get_table_counts()["shipments"]

    # Item 1 valid (10 vial), tetapi Item 2 melebihi stok (9999 kantong) -> harus gagal & rollback
    with pytest.raises(ValidationError):
        seeded_db.create_shipment(
            shipment_id="SHP-ROLLBACK-01",
            origin_facility_id="FAC_S0_BALIGE",
            destination_facility_id="FAC_S1_PORSEA",
            vehicle_id="VEH_A1",
            items=[
                {"item_id": "INV_VAC_DPT_01", "quantity": 10},
                {"item_id": "INV_BLD_O_01", "quantity": 9999},
            ],
        )

    # Stok item 1, item 2, jumlah shipment, dan status kendaraan harus tetap utuh
    assert seeded_db.get_inventory_item("INV_VAC_DPT_01")["quantity_available"] == dpt_before
    assert seeded_db.get_inventory_item("INV_BLD_O_01")["quantity_available"] == bld_before
    assert seeded_db.get_table_counts()["shipments"] == shipments_before
    assert seeded_db.get_vehicle("VEH_A1")["status"] == "AVAILABLE"

    # Uji rollback eksplisit saat exception terjadi di dalam blok `with db.transaction()`
    with pytest.raises(RuntimeError):
        with seeded_db.transaction() as conn:
            conn.execute(
                "UPDATE medical_inventory SET quantity_available = 1 WHERE item_id = ?",
                ("INV_VAC_DPT_01",),
            )
            raise RuntimeError("Simulasi kegagalan di tengah transaksi")

    assert seeded_db.get_inventory_item("INV_VAC_DPT_01")["quantity_available"] == dpt_before


def test_persistence_across_close_and_reopen(tmp_path):
    """7. Memastikan perubahan tetap tersimpan setelah koneksi ditutup dan instance baru dibuka."""
    db_file = tmp_path / "persist_check.db"

    db_session_1 = OperationalDatabase(db_path=db_file)
    db_session_1.initialize_and_seed()
    created = db_session_1.create_shipment(
        shipment_id="SHP-PERSIST-01",
        origin_facility_id="FAC_S0_BALIGE",
        destination_facility_id="FAC_PKM_LAGUBOTI",
        vehicle_id="VEH_A3",
        planned_route="S0 -> Laguboti",
        total_distance_km=9.5,
        items=[{"item_id": "INV_VAC_CAMPAK_01", "quantity": 25}],
    )
    assert created["shipment_id"] == "SHP-PERSIST-01"
    del db_session_1

    # Buka instance baru dari path file SQLite yang sama
    db_session_2 = OperationalDatabase(db_path=db_file)
    reloaded = db_session_2.get_shipment_status("SHP-PERSIST-01")
    assert reloaded["status"] == "ASSIGNED"
    assert reloaded["destination_code"] == "Puskesmas_Laguboti"
    assert reloaded["items"][0]["quantity"] == 25
    assert db_session_2.get_inventory_item("INV_VAC_CAMPAK_01")["quantity_available"] == 215
    assert db_session_2.get_vehicle("VEH_A3")["status"] == "ASSIGNED"


def test_seed_shipment_cost_consistency_and_deterministic_facility_lookup(seeded_db):
    """8. Memastikan total_cost_idr seed konsisten dengan subtotal item & get_facility deterministik."""
    for shp in seeded_db.list_shipments():
        detail = seeded_db.get_shipment_status(shp["shipment_id"])
        expected_total = sum(float(it["subtotal_idr"]) for it in detail["items"])
        assert detail["total_cost_idr"] == pytest.approx(expected_total)

    # Node S0 dan S1 dipakai beberapa fasilitas; get_facility harus selalu memilih hub/RSUD utama
    assert seeded_db.get_facility("S0")["facility_id"] == "FAC_S0_BALIGE"
    assert seeded_db.get_facility("S1")["facility_id"] == "FAC_S1_PORSEA"
    assert seeded_db.get_facility("FAC_PKM_LAGUBOTI")["facility_id"] == "FAC_PKM_LAGUBOTI"
    assert seeded_db.get_facility("Puskesmas_Laguboti")["facility_id"] == "FAC_PKM_LAGUBOTI"

    # Tambah fasilitas baru di S0; resolusi node S0 tetap konsisten ke FAC_S0_BALIGE
    seeded_db.create_facility(
        facility_id="FAC_AAA_EARLY_S0",
        facility_code="PKM_AAA_S0",
        name="Puskesmas AAA Simulasi",
        facility_type="PUSKESMAS",
        regency="Kabupaten Toba",
        address="Balige",
        graph_node="S0",
    )
    assert seeded_db.get_facility("S0")["facility_id"] == "FAC_S0_BALIGE"


def test_whitespace_shipment_id_rejected(seeded_db):
    """9. Memastikan shipment_id kosong atau hanya spasi ditolak di seluruh jalur mutasi shipment."""
    for bad_id in ("", "   ", "\t\n"):
        with pytest.raises(ValidationError):
            seeded_db.create_shipment(
                shipment_id=bad_id,
                origin_facility_id="FAC_S0_BALIGE",
                destination_facility_id="FAC_S1_PORSEA",
                items=[{"item_id": "INV_MED_RL_01", "quantity": 1}],
            )
        with pytest.raises(ValidationError):
            seeded_db.update_shipment_status(bad_id, "CANCELLED")
        with pytest.raises(ValidationError):
            seeded_db.delete_shipment(bad_id)
