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
    DEFAULT_FACILITY_SOURCE_REFERENCE,
    ENTITY_ORIGIN_MODEL_HUB,
    ENTITY_ORIGIN_REAL_REFERENCE,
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
    assert counts_1["facilities"] == 8
    assert counts_1["vehicles"] == 4
    assert counts_1["medical_inventory"] == 7
    assert counts_1["shipments"] == 3
    assert counts_1["shipment_items"] == 4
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
        destination_facility_id="FAC_S1_PORSEA",
        vehicle_id="VEH_A1",
        planned_route="S0 -> S1",
        total_distance_km=19.0,
        priority_level="EMERGENCY",
        items=[
            {"item_id": "INV_VAC_DPT_01", "quantity": 40},
            {"item_id": "INV_VAC_CAMPAK_01", "quantity": 5},
        ],
        notes="Uji CRUD pengiriman darurat",
    )
    assert shipment["status"] == "ASSIGNED"
    assert shipment["vehicle_id"] == "VEH_A1"
    assert len(shipment["items"]) == 2
    assert shipment["total_cost_idr"] == pytest.approx(40 * 85000.0 + 5 * 72000.0)

    # Stok berkurang & kendaraan menjadi ASSIGNED
    assert seeded_db.get_inventory_item("INV_VAC_DPT_01")["quantity_available"] == 300
    assert (
        seeded_db.get_inventory_item("INV_VAC_CAMPAK_01")["quantity_available"] == 235
    )
    assert seeded_db.get_vehicle("VEH_A1")["status"] == "ASSIGNED"

    # Update status -> IN_TRANSIT
    in_transit = seeded_db.update_shipment_status("SHP-TEST-100", "IN_TRANSIT")
    assert in_transit["status"] == "IN_TRANSIT"
    assert seeded_db.get_vehicle("VEH_A1")["status"] == "IN_TRANSIT"

    # Catat log suhu normal (4.5°C dalam rentang 2.0-8.0°C) & ekskursi (10.2°C)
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
    assert (
        seeded_db.get_inventory_item("INV_VAC_CAMPAK_01")["quantity_available"] == 240
    )

    # Delete shipment -> ON DELETE CASCADE menghapus shipment_items & cold_chain_logs
    assert seeded_db.delete_shipment("SHP-TEST-100") is True
    with pytest.raises(RecordNotFoundError):
        seeded_db.get_shipment_status("SHP-TEST-100")

    conn = seeded_db.get_connection()
    try:
        orphan_items = conn.execute(
            "SELECT COUNT(*) FROM shipment_items WHERE shipment_id = ?",
            ("SHP-TEST-100",),
        ).fetchone()[0]
        orphan_logs = conn.execute(
            "SELECT COUNT(*) FROM cold_chain_logs WHERE shipment_id = ?",
            ("SHP-TEST-100",),
        ).fetchone()[0]
        assert orphan_items == 0
        assert orphan_logs == 0
    finally:
        conn.close()


def test_invalid_inputs_and_business_rule_rejections(seeded_db):
    """4. Menguji penolakan data tidak valid dan proteksi SQL injection."""
    # Stok tidak boleh menjadi negatif
    with pytest.raises(ValidationError):
        seeded_db.update_inventory_stock("INV_VAC_DPT_01", -999)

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
    with seeded_db.transaction() as conn:
        conn.execute(
            "UPDATE vehicles SET status = 'IN_TRANSIT' WHERE vehicle_id = 'VEH_VA'"
        )
    with pytest.raises(ValidationError):
        seeded_db.create_shipment(
            origin_facility_id="FAC_S0_BALIGE",
            destination_facility_id="FAC_S1_PORSEA",
            vehicle_id="VEH_VA",
            items=[{"item_id": "INV_MED_RL_01", "quantity": 5}],
        )
    with seeded_db.transaction() as conn:
        conn.execute(
            "UPDATE vehicles SET status = 'AVAILABLE' WHERE vehicle_id = 'VEH_VA'"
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
            destination_facility_id="FAC_PKM_LAGUBOTI",
            items=[{"item_id": "INV_VAC_DPT_PORSEA", "quantity": 1}],
        )

    # Transisi status ilegal: DELIVERED -> PENDING
    with pytest.raises(ValidationError):
        seeded_db.update_shipment_status("SHP-SIM-0001", "PENDING")

    # Parameterized query aman dari payload SQL injection
    inj = seeded_db.check_inventory_stock(item_query="' OR '1'='1")
    assert inj == []

    # Pencarian parsial SKU 'VAC-DPT' (case-insensitive) wajib menemukan SKU VAC-DPT-HB
    dpt_partial = seeded_db.check_inventory_stock(
        item_query="VAC-DPT",
        facility_id_or_code="FAC_S0_BALIGE",
    )
    assert len(dpt_partial) == 1
    assert dpt_partial[0]["item_id"] == "INV_VAC_DPT_01"
    assert dpt_partial[0]["sku"] == "VAC-DPT-HB"

    dpt_lower = seeded_db.check_inventory_stock(
        item_query="vac-dpt",
        facility_id_or_code="FAC_S0_BALIGE",
    )
    assert [r["sku"] for r in dpt_lower] == ["VAC-DPT-HB"]

    # Karakter wildcard SQL LIKE harus di-escape agar tidak mengembalikan seluruh inventaris
    assert seeded_db.check_inventory_stock(item_query="%") == []


def test_transaction_rollback_on_mid_operation_failure(seeded_db):
    """5. Memastikan ROLLBACK penuh bila transaksi gagal di tengah operasi multi-langkah."""
    dpt_before = seeded_db.get_inventory_item("INV_VAC_DPT_01")["quantity_available"]
    campak_before = seeded_db.get_inventory_item("INV_VAC_CAMPAK_01")[
        "quantity_available"
    ]
    shipments_before = seeded_db.get_table_counts()["shipments"]

    # Item 1 valid (10 vial), tetapi Item 2 melebihi stok (9999 vial) -> harus gagal & rollback
    with pytest.raises(ValidationError):
        seeded_db.create_shipment(
            shipment_id="SHP-ROLLBACK-01",
            origin_facility_id="FAC_S0_BALIGE",
            destination_facility_id="FAC_S1_PORSEA",
            vehicle_id="VEH_A1",
            items=[
                {"item_id": "INV_VAC_DPT_01", "quantity": 10},
                {"item_id": "INV_VAC_CAMPAK_01", "quantity": 9999},
            ],
        )

    # Stok item 1, item 2, jumlah shipment, dan status kendaraan harus tetap utuh
    assert (
        seeded_db.get_inventory_item("INV_VAC_DPT_01")["quantity_available"]
        == dpt_before
    )
    assert (
        seeded_db.get_inventory_item("INV_VAC_CAMPAK_01")["quantity_available"]
        == campak_before
    )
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

    assert (
        seeded_db.get_inventory_item("INV_VAC_DPT_01")["quantity_available"]
        == dpt_before
    )


def test_persistence_across_close_and_reopen(tmp_path):
    """7. Memastikan perubahan tetap tersimpan setelah koneksi ditutup dan instance baru dibuka."""
    db_file = tmp_path / "persist_check.db"

    db_session_1 = OperationalDatabase(db_path=db_file)
    db_session_1.initialize_and_seed()
    created = db_session_1.create_shipment(
        shipment_id="SHP-PERSIST-01",
        origin_facility_id="FAC_S0_BALIGE",
        destination_facility_id="FAC_PKM_LAGUBOTI",
        vehicle_id="VEH_A1",
        planned_route="S0 -> S5",
        total_distance_km=7.7,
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
    assert (
        db_session_2.get_inventory_item("INV_VAC_CAMPAK_01")["quantity_available"]
        == 215
    )
    assert db_session_2.get_vehicle("VEH_A1")["status"] == "ASSIGNED"


def test_seed_shipment_cost_consistency_and_deterministic_facility_lookup(seeded_db):
    """8. Memastikan total_cost_idr seed konsisten dengan subtotal item & get_facility deterministik."""
    for shp in seeded_db.list_shipments():
        detail = seeded_db.get_shipment_status(shp["shipment_id"])
        expected_total = sum(float(it["subtotal_idr"]) for it in detail["items"])
        assert detail["total_cost_idr"] == pytest.approx(expected_total)

    # Node S0 dan S1 dipakai beberapa fasilitas; get_facility harus selalu memilih hub/RSUD utama
    assert seeded_db.get_facility("S0")["facility_id"] == "FAC_S0_BALIGE"
    assert seeded_db.get_facility("S1")["facility_id"] == "FAC_S1_PORSEA"
    assert (
        seeded_db.get_facility("FAC_PKM_LAGUBOTI")["facility_id"] == "FAC_PKM_LAGUBOTI"
    )
    assert (
        seeded_db.get_facility("Puskesmas_Laguboti")["facility_id"]
        == "FAC_PKM_LAGUBOTI"
    )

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


def test_facilities_provenance_classification_and_sources(seeded_db):
    """10. Memastikan seluruh 8 fasilitas Kab. Toba memiliki metadata provenance akurat tanpa mengarang sumber."""
    counts = seeded_db.get_table_counts()
    assert counts["facilities"] == 8
    assert counts["vehicles"] == 4

    facilities = seeded_db.list_facilities()
    assert len(facilities) == 8

    by_id = {f["facility_id"]: f for f in facilities}
    expected_model_hubs = {"FAC_S0_BALIGE"}
    expected_real_refs = {
        "FAC_S1_PORSEA",
        "FAC_HKBP_BALIGE",
        "FAC_PKM_TANDANGBUHIT",
        "FAC_PKM_SOPOSURUNG",
        "FAC_PKM_LAGUBOTI",
        "FAC_PKM_PORSEA",
        "FAC_S7_PARSOBURAN",
    }
    expected_bps_toba_refs = expected_real_refs

    assert set(by_id.keys()) == (expected_model_hubs | expected_real_refs)
    assert all(f["regency"] == "Kabupaten Toba" for f in facilities)

    for fac in facilities:
        assert fac["is_simulation"] == 1
        assert fac["entity_origin"] in {
            ENTITY_ORIGIN_REAL_REFERENCE,
            ENTITY_ORIGIN_MODEL_HUB,
        }
        assert (
            isinstance(fac["source_reference"], str) and fac["source_reference"].strip()
        )

    real_rows = seeded_db.list_facilities(entity_origin=ENTITY_ORIGIN_REAL_REFERENCE)
    hub_rows = seeded_db.list_facilities(entity_origin=ENTITY_ORIGIN_MODEL_HUB)
    assert {r["facility_id"] for r in real_rows} == expected_real_refs
    assert {r["facility_id"] for r in hub_rows} == expected_model_hubs

    # Rujukan BPS Kab. Toba 2025 hanya melekat pada 7 faskes Kabupaten Toba dari M2 revisi
    for fid in expected_bps_toba_refs:
        assert "BPS Kab. Toba" in by_id[fid]["source_reference"]

    # Faskes regional di luar Kab. Toba & hub abstrak tidak diatribusikan ke BPS Kab. Toba 2025
    for fid in (expected_real_refs - expected_bps_toba_refs) | expected_model_hubs:
        assert "BPS" not in by_id[fid]["source_reference"]

    # Validasi penolakan entity_origin invalid & source_reference kosong
    with pytest.raises(ValidationError):
        seeded_db.list_facilities(entity_origin="EXTERNAL_API")
    with pytest.raises(ValidationError):
        seeded_db.create_facility(
            facility_id="FAC_BAD_ORIGIN",
            facility_code="BAD_ORG",
            name="Bad Origin",
            facility_type="PUSKESMAS",
            regency="Kabupaten Toba",
            address="Simulasi",
            entity_origin="REAL_LIVE",
        )
    with pytest.raises(ValidationError):
        seeded_db.create_facility(
            facility_id="FAC_EMPTY_SRC",
            facility_code="EMPTY_SRC",
            name="Empty Source",
            facility_type="PUSKESMAS",
            regency="Kabupaten Toba",
            address="Simulasi",
            source_reference="   ",
        )


def test_legacy_database_migration_and_idempotency(tmp_path):
    """11. Memastikan database skema lama bermigrasi aman, menyimpan baris kustom, & backfill sekali saat migrasi."""
    legacy_db_path = tmp_path / "legacy_smartcare.db"
    conn = sqlite3.connect(str(legacy_db_path))
    try:
        conn.executescript(
            """
            PRAGMA foreign_keys = ON;
            CREATE TABLE facilities (
                facility_id      TEXT PRIMARY KEY,
                facility_code    TEXT NOT NULL UNIQUE,
                name             TEXT NOT NULL,
                facility_type    TEXT NOT NULL CHECK (facility_type IN ('DEPOT', 'HOSPITAL', 'PUSKESMAS', 'TRANSIT_HUB')),
                graph_node       TEXT CHECK (graph_node IN ('S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7') OR graph_node IS NULL),
                regency          TEXT NOT NULL,
                address          TEXT NOT NULL,
                has_cold_storage INTEGER NOT NULL DEFAULT 1 CHECK (has_cold_storage IN (0, 1)),
                is_simulation    INTEGER NOT NULL DEFAULT 1 CHECK (is_simulation = 1),
                created_at       TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            INSERT INTO facilities (
                facility_id, facility_code, name, facility_type, graph_node,
                regency, address, has_cold_storage, is_simulation
            ) VALUES
                ('FAC_S0_BALIGE', 'S0_Balige_Hub', 'Balige Medical Logistics Hub (S0)', 'DEPOT', 'S0', 'Kabupaten Toba', 'Balige, Kab. Toba (Simulasi)', 1, 1),
                ('FAC_S1_PORSEA', 'RSUD_Porsea', 'RSUD Porsea (S1)', 'HOSPITAL', 'S1', 'Kabupaten Toba', 'Porsea, Kab. Toba (Simulasi)', 1, 1),
                ('FAC_LEGACY_CUSTOM', 'PKM_Legacy_Custom', 'Puskesmas Kustom Lama', 'PUSKESMAS', NULL, 'Kabupaten Toba', 'Alamat Lama (Simulasi)', 1, 1);
            """
        )
        conn.commit()
    finally:
        conn.close()

    db = OperationalDatabase(db_path=legacy_db_path)
    # Jalankan init_schema() dua kali: kolom provenance & backfill seed lama terjadi secara idempoten saat migrasi
    db.init_schema()
    db.init_schema()
    custom_after_schema = db.get_facility("FAC_LEGACY_CUSTOM")
    assert custom_after_schema["entity_origin"] == ENTITY_ORIGIN_MODEL_HUB
    assert custom_after_schema["source_reference"] == DEFAULT_FACILITY_SOURCE_REFERENCE
    assert (
        db.get_facility("FAC_S1_PORSEA")["entity_origin"]
        == ENTITY_ORIGIN_REAL_REFERENCE
    )

    # Seed melengkapi sisa fasilitas/tabel lain tanpa menghapus atau mengubah baris kustom non-seed
    counts_first = db.initialize_and_seed()
    counts_second = db.initialize_and_seed()

    assert counts_first == counts_second
    assert counts_first["facilities"] == 9
    assert counts_first["vehicles"] == 4

    balige = db.get_facility("FAC_S0_BALIGE")
    porsea = db.get_facility("FAC_S1_PORSEA")
    custom = db.get_facility("FAC_LEGACY_CUSTOM")
    assert balige["entity_origin"] == ENTITY_ORIGIN_MODEL_HUB
    assert porsea["entity_origin"] == ENTITY_ORIGIN_REAL_REFERENCE
    assert "BPS Kab. Toba" in porsea["source_reference"]
    assert "BPS" not in balige["source_reference"]
    assert custom["name"] == "Puskesmas Kustom Lama"
    assert custom["entity_origin"] == ENTITY_ORIGIN_MODEL_HUB
    assert custom["source_reference"] == DEFAULT_FACILITY_SOURCE_REFERENCE
    assert all(f["is_simulation"] == 1 for f in db.list_facilities())


def test_seed_preserves_user_modified_facility_provenance(tmp_path):
    """12. Memastikan seed_simulation_data() tidak menimpa perubahan pengguna pada entity_origin/source_reference dalam kombinasi apa pun."""
    db = OperationalDatabase(db_path=tmp_path / "user_edited_provenance.db")
    db.initialize_and_seed()

    initial_laguboti = db.get_facility("FAC_PKM_LAGUBOTI")
    assert (
        db.get_facility("FAC_S1_PORSEA")["entity_origin"]
        == ENTITY_ORIGIN_REAL_REFERENCE
    )
    assert "BPS Kab. Toba" in db.get_facility("FAC_S1_PORSEA")["source_reference"]

    custom_ref = "Catatan Audit Internal Dinkes Toba 2026"
    with db.transaction() as conn:
        # Kombinasi 1: ubah keduanya pada FAC_S1_PORSEA
        conn.execute(
            """
            UPDATE facilities
            SET entity_origin = ?, source_reference = ?
            WHERE facility_id = 'FAC_S1_PORSEA'
            """,
            (ENTITY_ORIGIN_MODEL_HUB, custom_ref),
        )
        # Kombinasi 2: ubah entity_origin sementara source_reference memakai placeholder bawaan
        conn.execute(
            """
            UPDATE facilities
            SET entity_origin = ?, source_reference = ?
            WHERE facility_id = 'FAC_S0_BALIGE'
            """,
            (ENTITY_ORIGIN_REAL_REFERENCE, DEFAULT_FACILITY_SOURCE_REFERENCE),
        )
        # Kombinasi 3: kembalikan source_reference ke placeholder dan ubah entity_origin pada faskes REAL_REFERENCE
        conn.execute(
            """
            UPDATE facilities
            SET entity_origin = ?, source_reference = ?
            WHERE facility_id = 'FAC_HKBP_BALIGE'
            """,
            (ENTITY_ORIGIN_MODEL_HUB, DEFAULT_FACILITY_SOURCE_REFERENCE),
        )
        # Kombinasi 4: ubah hanya source_reference pada FAC_PKM_PORSEA
        conn.execute(
            """
            UPDATE facilities
            SET source_reference = ?
            WHERE facility_id = 'FAC_PKM_PORSEA'
            """,
            ("Verifikasi Lapangan Puskesmas Porsea",),
        )

    # Jalankan ulang seed_simulation_data() & initialize_and_seed()
    counts = db.seed_simulation_data()
    counts_reinit = db.initialize_and_seed()
    assert counts == counts_reinit
    assert counts["facilities"] == 8
    assert counts["vehicles"] == 4

    # Keempat kombinasi perubahan pengguna wajib tetap utuh
    porsea_after = db.get_facility("FAC_S1_PORSEA")
    balige_after = db.get_facility("FAC_S0_BALIGE")
    hkbp_after = db.get_facility("FAC_HKBP_BALIGE")
    pkm_porsea_after = db.get_facility("FAC_PKM_PORSEA")

    assert porsea_after["entity_origin"] == ENTITY_ORIGIN_MODEL_HUB
    assert porsea_after["source_reference"] == custom_ref
    assert balige_after["entity_origin"] == ENTITY_ORIGIN_REAL_REFERENCE
    assert balige_after["source_reference"] == DEFAULT_FACILITY_SOURCE_REFERENCE
    assert hkbp_after["entity_origin"] == ENTITY_ORIGIN_MODEL_HUB
    assert hkbp_after["source_reference"] == DEFAULT_FACILITY_SOURCE_REFERENCE
    assert pkm_porsea_after["entity_origin"] == ENTITY_ORIGIN_REAL_REFERENCE
    assert (
        pkm_porsea_after["source_reference"] == "Verifikasi Lapangan Puskesmas Porsea"
    )

    # Fasilitas seed yang tidak diubah tetap mempertahankan provenance bawaan yang akurat
    laguboti_after = db.get_facility("FAC_PKM_LAGUBOTI")
    assert laguboti_after["entity_origin"] == initial_laguboti["entity_origin"]
    assert laguboti_after["source_reference"] == initial_laguboti["source_reference"]
    assert all(f["is_simulation"] == 1 for f in db.list_facilities())


def test_partial_single_column_migrations_and_constraint_preservation(tmp_path):
    """15. Menguji migrasi DB lama ketika hanya entity_origin atau hanya source_reference yang sudah ada."""
    # Skenario A: DB lama sudah punya entity_origin (beserta kustomisasi), belum punya source_reference
    only_origin_path = tmp_path / "legacy_only_entity_origin.db"
    conn_a = sqlite3.connect(str(only_origin_path))
    try:
        conn_a.executescript(
            """
            CREATE TABLE facilities (
                facility_id      TEXT PRIMARY KEY,
                facility_code    TEXT NOT NULL UNIQUE,
                name             TEXT NOT NULL,
                facility_type    TEXT NOT NULL CHECK (facility_type IN ('DEPOT', 'HOSPITAL', 'PUSKESMAS', 'TRANSIT_HUB')),
                graph_node       TEXT CHECK (graph_node IN ('S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7') OR graph_node IS NULL),
                regency          TEXT NOT NULL,
                address          TEXT NOT NULL,
                has_cold_storage INTEGER NOT NULL DEFAULT 1 CHECK (has_cold_storage IN (0, 1)),
                entity_origin    TEXT NOT NULL DEFAULT 'M1_M2_MODEL_HUB' CHECK (entity_origin IN ('M1_M2_REAL_REFERENCE', 'M1_M2_MODEL_HUB')),
                is_simulation    INTEGER NOT NULL DEFAULT 1 CHECK (is_simulation = 1),
                created_at       TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            INSERT INTO facilities (
                facility_id, facility_code, name, facility_type, graph_node,
                regency, address, has_cold_storage, entity_origin, is_simulation
            ) VALUES
                ('FAC_S0_BALIGE', 'S0_Balige_Hub', 'Balige Medical Logistics Hub (S0)', 'DEPOT', 'S0', 'Kabupaten Toba', 'Balige, Kab. Toba (Simulasi)', 1, 'M1_M2_REAL_REFERENCE', 1),
                ('FAC_S1_PORSEA', 'RSUD_Porsea', 'RSUD Porsea (S1)', 'HOSPITAL', 'S1', 'Kabupaten Toba', 'Porsea, Kab. Toba (Simulasi)', 1, 'M1_M2_MODEL_HUB', 1),
                ('FAC_CUSTOM_ORIG', 'PKM_Custom_Orig', 'Puskesmas Kustom Origin', 'PUSKESMAS', NULL, 'Kabupaten Toba', 'Balige', 1, 'M1_M2_REAL_REFERENCE', 1);
            """
        )
        conn_a.commit()
    finally:
        conn_a.close()

    db_a = OperationalDatabase(db_path=only_origin_path)
    counts_a1 = db_a.initialize_and_seed()
    counts_a2 = db_a.initialize_and_seed()
    assert counts_a1 == counts_a2
    assert counts_a1["facilities"] == 9

    # Kolom entity_origin yang sudah ada TIDAK boleh ditimpa saat source_reference bermigrasi
    assert (
        db_a.get_facility("FAC_S0_BALIGE")["entity_origin"]
        == ENTITY_ORIGIN_REAL_REFERENCE
    )
    assert (
        db_a.get_facility("FAC_S1_PORSEA")["entity_origin"] == ENTITY_ORIGIN_MODEL_HUB
    )
    assert "BPS Kab. Toba" in db_a.get_facility("FAC_S1_PORSEA")["source_reference"]
    custom_a = db_a.get_facility("FAC_CUSTOM_ORIG")
    assert custom_a["entity_origin"] == ENTITY_ORIGIN_REAL_REFERENCE
    assert custom_a["source_reference"] == DEFAULT_FACILITY_SOURCE_REFERENCE

    # Skenario B: DB lama sudah punya source_reference dengan CHECK eksisting (min length 5), belum punya entity_origin
    only_source_path = tmp_path / "legacy_only_source_ref.db"
    conn_b = sqlite3.connect(str(only_source_path))
    try:
        conn_b.executescript(
            """
            CREATE TABLE facilities (
                facility_id      TEXT PRIMARY KEY,
                facility_code    TEXT NOT NULL UNIQUE,
                name             TEXT NOT NULL,
                facility_type    TEXT NOT NULL CHECK (facility_type IN ('DEPOT', 'HOSPITAL', 'PUSKESMAS', 'TRANSIT_HUB')),
                graph_node       TEXT CHECK (graph_node IN ('S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7') OR graph_node IS NULL),
                regency          TEXT NOT NULL,
                address          TEXT NOT NULL,
                has_cold_storage INTEGER NOT NULL DEFAULT 1 CHECK (has_cold_storage IN (0, 1)),
                source_reference TEXT NOT NULL CHECK (length(source_reference) >= 5),
                is_simulation    INTEGER NOT NULL DEFAULT 1 CHECK (is_simulation = 1),
                created_at       TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            INSERT INTO facilities (
                facility_id, facility_code, name, facility_type, graph_node,
                regency, address, has_cold_storage, source_reference, is_simulation
            ) VALUES
                ('FAC_S1_PORSEA', 'RSUD_Porsea', 'RSUD Porsea (S1)', 'HOSPITAL', 'S1', 'Kabupaten Toba', 'Porsea, Kab. Toba (Simulasi)', 1, 'Arsip Khusus Lama RSUD', 1),
                ('FAC_CUSTOM_SRC', 'PKM_Custom_Src', 'Puskesmas Kustom Source', 'PUSKESMAS', NULL, 'Kabupaten Toba', 'Laguboti', 1, 'Sumber Kustom Lama', 1);
            """
        )
        conn_b.commit()
    finally:
        conn_b.close()

    db_b = OperationalDatabase(db_path=only_source_path)
    db_b.init_schema()
    counts_b1 = db_b.initialize_and_seed()
    counts_b2 = db_b.initialize_and_seed()
    assert counts_b1 == counts_b2
    assert counts_b1["facilities"] == 9

    # entity_origin ter-backfill akurat sementara source_reference lama tetap terjaga
    porsea_b = db_b.get_facility("FAC_S1_PORSEA")
    assert porsea_b["entity_origin"] == ENTITY_ORIGIN_REAL_REFERENCE
    assert porsea_b["source_reference"] == "Arsip Khusus Lama RSUD"
    custom_b = db_b.get_facility("FAC_CUSTOM_SRC")
    assert custom_b["entity_origin"] == ENTITY_ORIGIN_MODEL_HUB
    assert custom_b["source_reference"] == "Sumber Kustom Lama"

    # Constraint lama CHECK (length(source_reference) >= 5) tidak terhapus atau melemah dan kolom tidak duplikat
    check_b = sqlite3.connect(str(only_source_path))
    try:
        col_names = [
            row[1]
            for row in check_b.execute("PRAGMA table_info(facilities);").fetchall()
        ]
        assert col_names.count("entity_origin") == 1
        assert col_names.count("source_reference") == 1
    finally:
        check_b.close()

    with pytest.raises(sqlite3.IntegrityError):
        with db_b.transaction() as conn_check:
            conn_check.execute(
                """
                INSERT INTO facilities (
                    facility_id, facility_code, name, facility_type, graph_node,
                    regency, address, has_cold_storage, entity_origin, source_reference,
                    is_simulation
                ) VALUES ('FAC_SHORT_REF', 'PKM_SHORT', 'Short Ref', 'PUSKESMAS', NULL, 'Kabupaten Toba', 'Balige', 1, 'M1_M2_MODEL_HUB', 'ABCD', 1)
                """
            )


def test_migration_rollback_leaves_no_partial_columns(tmp_path):
    """13. Memastikan kegagalan di tengah migrasi melakukan ROLLBACK penuh tanpa meninggalkan skema setengah berubah."""
    legacy_db_path = tmp_path / "legacy_rollback.db"
    conn = sqlite3.connect(str(legacy_db_path))
    try:
        conn.executescript(
            """
            CREATE TABLE facilities (
                facility_id      TEXT PRIMARY KEY,
                facility_code    TEXT NOT NULL UNIQUE,
                name             TEXT NOT NULL,
                facility_type    TEXT NOT NULL CHECK (facility_type IN ('DEPOT', 'HOSPITAL', 'PUSKESMAS', 'TRANSIT_HUB')),
                graph_node       TEXT CHECK (graph_node IN ('S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7') OR graph_node IS NULL),
                regency          TEXT NOT NULL,
                address          TEXT NOT NULL,
                has_cold_storage INTEGER NOT NULL DEFAULT 1 CHECK (has_cold_storage IN (0, 1)),
                is_simulation    INTEGER NOT NULL DEFAULT 1 CHECK (is_simulation = 1),
                created_at       TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            INSERT INTO facilities (
                facility_id, facility_code, name, facility_type, graph_node,
                regency, address, has_cold_storage, is_simulation
            ) VALUES (
                'FAC_S1_PORSEA', 'RSUD_Porsea', 'RSUD Porsea (S1)', 'HOSPITAL', 'S1',
                'Kabupaten Toba', 'Porsea, Kab. Toba (Simulasi)', 1, 1
            );
            """
        )
        conn.commit()
    finally:
        conn.close()

    class _FailingSecondMigrationConn:
        def __init__(self, real_conn: sqlite3.Connection) -> None:
            self._real = real_conn

        def execute(self, sql: str, *args, **kwargs):
            if "ADD COLUMN source_reference" in sql:
                raise sqlite3.OperationalError(
                    "Simulasi kegagalan migrasi kolom source_reference"
                )
            return self._real.execute(sql, *args, **kwargs)

        def __getattr__(self, name: str):
            return getattr(self._real, name)

    class _FailMidMigrationDB(OperationalDatabase):
        def get_connection(self) -> sqlite3.Connection:
            real_conn = super().get_connection()
            # Biarkan executescript() berjalan normal; gagalkan hanya di blok transaksi migrasi DDL
            return _FailingSecondMigrationConn(real_conn)  # type: ignore[return-value]

    failing_db = _FailMidMigrationDB(db_path=legacy_db_path)
    with pytest.raises(sqlite3.OperationalError, match="Simulasi kegagalan migrasi"):
        failing_db.init_schema()

    # Setelah rollback, kedua kolom provenance tidak boleh tertinggal setengah jadi & data/kolom lama tetap utuh
    check_conn = sqlite3.connect(str(legacy_db_path))
    try:
        cols = {
            row[1]
            for row in check_conn.execute("PRAGMA table_info(facilities);").fetchall()
        }
        assert "entity_origin" not in cols
        assert "source_reference" not in cols
        assert {
            "facility_id",
            "facility_code",
            "name",
            "facility_type",
            "graph_node",
            "regency",
            "address",
            "has_cold_storage",
            "is_simulation",
        }.issubset(cols)
        old_rows = check_conn.execute(
            "SELECT facility_id, name FROM facilities"
        ).fetchall()
        assert old_rows == [("FAC_S1_PORSEA", "RSUD Porsea (S1)")]
    finally:
        check_conn.close()

    # Migrasi normal berikutnya harus berhasil bersih tanpa sisa kerusakan skema
    clean_db = OperationalDatabase(db_path=legacy_db_path)
    counts = clean_db.initialize_and_seed()
    assert counts["facilities"] == 8
    assert counts["vehicles"] == 4
    assert (
        clean_db.get_facility("FAC_S1_PORSEA")["entity_origin"]
        == ENTITY_ORIGIN_REAL_REFERENCE
    )


def test_sql_level_source_reference_check_on_fresh_and_migrated_db(tmp_path):
    """14. Memastikan CHECK (length(trim(source_reference)) > 0) berlaku di tingkat SQL pada DB baru maupun DB migrasi."""
    # A. Database baru
    fresh_db = OperationalDatabase(db_path=tmp_path / "fresh_check.db")
    fresh_db.initialize_and_seed()

    # B. Database skema lama yang dimigrasi
    migrated_path = tmp_path / "migrated_check.db"
    legacy_conn = sqlite3.connect(str(migrated_path))
    try:
        legacy_conn.executescript(
            """
            CREATE TABLE facilities (
                facility_id      TEXT PRIMARY KEY,
                facility_code    TEXT NOT NULL UNIQUE,
                name             TEXT NOT NULL,
                facility_type    TEXT NOT NULL CHECK (facility_type IN ('DEPOT', 'HOSPITAL', 'PUSKESMAS', 'TRANSIT_HUB')),
                graph_node       TEXT CHECK (graph_node IN ('S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7') OR graph_node IS NULL),
                regency          TEXT NOT NULL,
                address          TEXT NOT NULL,
                has_cold_storage INTEGER NOT NULL DEFAULT 1 CHECK (has_cold_storage IN (0, 1)),
                is_simulation    INTEGER NOT NULL DEFAULT 1 CHECK (is_simulation = 1),
                created_at       TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            INSERT INTO facilities (
                facility_id, facility_code, name, facility_type, graph_node,
                regency, address, has_cold_storage, is_simulation
            ) VALUES (
                'FAC_S1_PORSEA', 'RSUD_Porsea', 'RSUD Porsea (S1)', 'HOSPITAL', 'S1',
                'Kabupaten Toba', 'Porsea, Kab. Toba (Simulasi)', 1, 1
            );
            """
        )
        legacy_conn.commit()
    finally:
        legacy_conn.close()

    migrated_db = OperationalDatabase(db_path=migrated_path)
    migrated_db.initialize_and_seed()

    for label, db in (("fresh", fresh_db), ("migrated", migrated_db)):
        for bad_val in ("", "   ", "\t\n "):
            with pytest.raises(sqlite3.IntegrityError):
                with db.transaction() as conn:
                    conn.execute(
                        """
                        INSERT INTO facilities (
                            facility_id, facility_code, name, facility_type, graph_node,
                            regency, address, has_cold_storage, entity_origin, source_reference,
                            is_simulation
                        ) VALUES (?, ?, ?, 'PUSKESMAS', NULL, 'Kabupaten Toba', 'Simulasi', 1, 'M1_M2_MODEL_HUB', ?, 1)
                        """,
                        (
                            f"FAC_SQL_BAD_{label}",
                            f"CODE_BAD_{label}",
                            "Bad SQL Ref",
                            bad_val,
                        ),
                    )
            with pytest.raises(sqlite3.IntegrityError):
                with db.transaction() as conn:
                    conn.execute(
                        "UPDATE facilities SET source_reference = ? WHERE facility_id = 'FAC_S1_PORSEA'",
                        (bad_val,),
                    )
