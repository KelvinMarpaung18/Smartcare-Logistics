"""
SmartCare Logistics - Tahap 2 (Bagian C): FastMCP Server.

Menyediakan 6 MCP Tools terstandar melalui protokol Model Context Protocol (FastMCP):
1. check_inventory_stock       - Cek stok obat/vaksin/BMHP di SQLite operasional
2. get_shipment_status         - Cek status pengiriman, rute, armada, item, dan log suhu
3. create_distribution_order   - Buat pesanan distribusi atomik dengan validasi stok, suhu & muatan
4. optimize_delivery_route     - Optimasi rute UCS / A* (menggunakan ulang Milestone 1)
5. allocate_coldchain_fleet    - Alokasi armada berbasis CSP AC-3 + MRV/LCV/FC (Milestone 2)
6. search_policy_knowledge_base - Pencarian hybrid + hard OOD rejection (Milestone 3)

Catatan:
Seluruh data operasional awal pada SQLite merupakan DATA SIMULASI untuk keperluan
pengembangan dan pengujian T04, bukan data operasional fasilitas kesehatan yang sebenarnya.
"""

import io
import logging
import os
from contextlib import redirect_stdout
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Dict, List, Literal, Optional

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field

from smartcare_logistics.database import (
    DEFAULT_DB_PATH,
    SIMULATION_DATA_NOTICE,
    OperationalDatabase,
    RecordNotFoundError,
)
from smartcare_logistics.database import ValidationError as DBValidationError
from smartcare_logistics.search import (
    C_MIN,
    GRAPH,
    LOCATIONS,
    a_star_search,
    compute_admissible_heuristic,
    get_full_path_names,
    uniform_cost_search,
)
from smartcare_logistics.solver import (
    backtracking_search,
    create_medical_fleet_csp,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from smartcare_logistics.knowledge_base.retriever import KnowledgeBaseRetriever

# Perkiraan berat per unit (kg) berdasarkan kategori/satuan untuk validasi kapasitas muatan
UNIT_WEIGHT_KG_BY_CATEGORY: Dict[str, float] = {
    "VACCINE": 0.08,
    "BLOOD_BAG": 0.50,
    "ESSENTIAL_MEDICINE": 0.30,
    "BMHP": 0.03,
}
UNIT_WEIGHT_KG_BY_UNIT: Dict[str, float] = {
    "botol": 0.55,
    "ampul": 0.05,
    "kantong": 0.50,
    "vial": 0.08,
    "pcs": 0.03,
}


class OrderItemInput(BaseModel):
    """Schema ketat untuk satu item dalam permintaan order distribusi."""

    model_config = ConfigDict(extra="forbid")

    item_id: str = Field(
        ...,
        min_length=1,
        description="ID unik item inventaris (misal 'INV_VAC_DPT_01').",
    )
    quantity: int = Field(
        ..., gt=0, description="Jumlah unit yang dikirim (bilangan bulat > 0)."
    )
    estimated_unit_weight_kg: Optional[float] = Field(
        default=None,
        gt=0.0,
        description="Opsional: estimasi berat per unit dalam kg untuk validasi kapasitas kendaraan.",
    )


class MCPToolErrorPayload(BaseModel):
    """Schema keluaran terstruktur Pydantic untuk seluruh respons galat/penolakan MCP tools."""

    model_config = ConfigDict(extra="allow")

    ok: Literal[False] = False
    status: str = Field(..., min_length=1)
    error_code: str = Field(..., min_length=1)
    message: str = Field(..., min_length=1)
    is_simulation_data: bool = True


def _error_payload(
    error_code: str,
    message: str,
    *,
    status: str = "ERROR",
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "ok": False,
        "status": status,
        "error_code": error_code,
        "message": message,
        "is_simulation_data": True,
    }
    if extra:
        payload.update(extra)
    return MCPToolErrorPayload.model_validate(payload).model_dump()


def _estimate_item_unit_weight(
    inv_item: Dict[str, Any], override_kg: Optional[float]
) -> float:
    if override_kg is not None:
        return float(override_kg)
    unit_key = str(inv_item.get("unit", "")).strip().lower()
    if unit_key in UNIT_WEIGHT_KG_BY_UNIT:
        return UNIT_WEIGHT_KG_BY_UNIT[unit_key]
    cat_key = str(inv_item.get("category", "")).strip().upper()
    return UNIT_WEIGHT_KG_BY_CATEGORY.get(cat_key, 0.25)


def create_mcp_server(
    db_path: Optional[Path] = None,
    retriever: Optional["KnowledgeBaseRetriever"] = None,
    *,
    auto_seed: bool = True,
    preload_kb: bool = False,
) -> FastMCP:
    """
    Factory untuk membangun instance FastMCP Server terintegrasi dengan SQLite, M1, M2, dan M3.
    Mendukung dependency injection `db_path` dan `retriever` untuk pengujian terisolasi,
    serta `preload_kb=True` untuk memeriksa/memuat model embedding saat aplikasi dimulai.
    """
    db = OperationalDatabase(db_path=db_path or DEFAULT_DB_PATH)
    if auto_seed:
        db.initialize_and_seed()
    else:
        db.init_schema()

    retriever_holder: Dict[str, Optional["KnowledgeBaseRetriever"]] = {
        "instance": retriever
    }

    def _get_retriever() -> "KnowledgeBaseRetriever":
        if retriever_holder["instance"] is None:
            # Pastikan cache HF lokal dipakai bila tersedia dan stdout tidak tercemar log HF saat mode stdio
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            with redirect_stdout(io.StringIO()):
                from smartcare_logistics.knowledge_base import embedding as kb_embedding
                from smartcare_logistics.knowledge_base import (
                    retriever as kb_retriever_mod,
                )

                retriever_cls = kb_retriever_mod.KnowledgeBaseRetriever
                is_default_retriever = getattr(
                    retriever_cls, "__module__", ""
                ).startswith("smartcare_logistics.knowledge_base")
                if (
                    is_default_retriever
                    and os.environ.get("SMARTCARE_ALLOW_HF_DOWNLOAD", "").strip() != "1"
                ):
                    avail = kb_embedding.check_embedding_model_availability()
                    if not avail["available"]:
                        raise kb_embedding.EmbeddingModelNotReadyError(avail["message"])

                retriever_holder["instance"] = retriever_cls()
        return retriever_holder["instance"]

    if preload_kb and retriever_holder["instance"] is None:
        _get_retriever()

    mcp = FastMCP(
        name="SmartCare Logistics Enterprise MCP Server",
        instructions=(
            "Server alat operasional dan pengetahuan untuk SmartCare Logistics (Kabupaten Toba). "
            "Seluruh data inventaris, fasilitas, kendaraan, dan pengiriman awal bersifat SIMULASI."
        ),
        version="0.1.0",
        mask_error_details=True,
        strict_input_validation=True,
    )

    # ------------------------------------------------------------------
    # TOOL 1: check_inventory_stock
    # ------------------------------------------------------------------
    @mcp.tool(
        name="check_inventory_stock",
        description=(
            "Memeriksa ketersediaan stok obat, vaksin, atau BMHP pada database "
            "operasional (data simulasi). Mendukung filter fasilitas, kueri item/SKU, kategori, "
            "dan kebutuhan rantai dingin."
        ),
    )
    def check_inventory_stock(
        facility: Annotated[
            Optional[str],
            Field(
                default=None,
                description="Opsional: facility_id, facility_code, atau kode node graf (misal 'FAC_S0_BALIGE', 'S0', 'RSUD_Porsea').",
            ),
        ] = None,
        item_query: Annotated[
            Optional[str],
            Field(
                default=None,
                description="Opsional: item_id, SKU, atau kata kunci nama item (misal 'VAC-DPT-HB', 'Vaksin', 'Parasetamol').",
            ),
        ] = None,
        category: Annotated[
            Optional[Literal["VACCINE", "BLOOD_BAG", "ESSENTIAL_MEDICINE", "BMHP"]],
            Field(default=None, description="Opsional: filter kategori item medis."),
        ] = None,
        cold_chain_only: Annotated[
            bool,
            Field(
                default=False,
                description="Jika True, hanya mengembalikan item yang membutuhkan rantai dingin.",
            ),
        ] = False,
    ) -> Dict[str, Any]:
        try:
            resolved_facility: Optional[Dict[str, Any]] = None
            if facility is not None:
                if not facility.strip():
                    return _error_payload(
                        "INVALID_FACILITY",
                        "Parameter 'facility' tidak boleh string kosong.",
                    )
                resolved_facility = db.get_facility(facility)

            if item_query is not None and not item_query.strip():
                return _error_payload(
                    "INVALID_ITEM_QUERY",
                    "Parameter 'item_query' tidak boleh string kosong.",
                )

            rows = db.check_inventory_stock(
                item_query=item_query,
                facility_id_or_code=resolved_facility["facility_id"]
                if resolved_facility
                else None,
                category=category,
                cold_chain_only=cold_chain_only,
            )

            if not rows:
                if resolved_facility and item_query:
                    msg = (
                        f"Item '{item_query}' tidak ditemukan pada fasilitas "
                        f"'{resolved_facility['name']}' ({resolved_facility['facility_id']})."
                    )
                elif resolved_facility:
                    msg = (
                        f"Tidak ada stok inventaris yang cocok pada fasilitas "
                        f"'{resolved_facility['name']}' ({resolved_facility['facility_id']})."
                    )
                elif item_query:
                    msg = f"Item '{item_query}' tidak ditemukan dalam inventaris medis."
                else:
                    msg = "Tidak ada data inventaris yang cocok dengan kriteria pencarian."
                return _error_payload("ITEM_NOT_FOUND", msg, status="NOT_FOUND")

            formatted_items = [
                {
                    "item_id": r["item_id"],
                    "sku": r["sku"],
                    "batch_number": r["batch_number"],
                    "item_name": r["item_name"],
                    "category": r["category"],
                    "facility_id": r["facility_id"],
                    "facility_code": r["facility_code"],
                    "facility_name": r["facility_name"],
                    "quantity_available": int(r["quantity_available"]),
                    "quantity_reserved": int(r["quantity_reserved"]),
                    "unit": r["unit"],
                    "unit_price_idr": float(r["unit_price_idr"]),
                    "expiry_date": r["expiry_date"],
                    "requires_cold_chain": bool(r["requires_cold_chain"]),
                    "required_min_temp_c": float(r["required_min_temp_c"]),
                    "required_max_temp_c": float(r["required_max_temp_c"]),
                }
                for r in rows
            ]
            return {
                "ok": True,
                "status": "OK",
                "is_simulation_data": True,
                "simulation_notice": SIMULATION_DATA_NOTICE,
                "facility_filter": resolved_facility["facility_id"]
                if resolved_facility
                else None,
                "total_items": len(formatted_items),
                "items": formatted_items,
            }
        except RecordNotFoundError as exc:
            return _error_payload("FACILITY_NOT_FOUND", str(exc), status="NOT_FOUND")
        except DBValidationError as exc:
            return _error_payload("VALIDATION_ERROR", str(exc))
        except Exception as exc:
            logger.exception("Kesalahan internal pada check_inventory_stock")
            raise ToolError(
                "Terjadi kesalahan internal saat memeriksa stok inventaris."
            ) from exc

    # ------------------------------------------------------------------
    # TOOL 2: get_shipment_status
    # ------------------------------------------------------------------
    @mcp.tool(
        name="get_shipment_status",
        description=(
            "Mengambil detail status pengiriman berdasarkan shipment_id, mencakup fasilitas asal/tujuan, "
            "kendaraan yang ditugaskan, rute, jarak, prioritas, biaya, daftar item, dan log suhu cold-chain."
        ),
    )
    def get_shipment_status(
        shipment_id: Annotated[
            str,
            Field(
                ...,
                min_length=1,
                description="ID pengiriman (misal 'SHP-SIM-0001' atau 'SHP-SIM-0002').",
            ),
        ],
    ) -> Dict[str, Any]:
        if not shipment_id.strip():
            return _error_payload(
                "INVALID_SHIPMENT_ID", "shipment_id tidak boleh kosong."
            )
        try:
            shp = db.get_shipment_status(shipment_id)
            return {
                "ok": True,
                "status": "OK",
                "is_simulation_data": True,
                "simulation_notice": SIMULATION_DATA_NOTICE,
                "shipment": {
                    "shipment_id": shp["shipment_id"],
                    "shipment_status": shp["status"],
                    "priority_level": shp["priority_level"],
                    "origin": {
                        "facility_id": shp["origin_facility_id"],
                        "facility_code": shp["origin_code"],
                        "name": shp["origin_name"],
                    },
                    "destination": {
                        "facility_id": shp["destination_facility_id"],
                        "facility_code": shp["destination_code"],
                        "name": shp["destination_name"],
                    },
                    "vehicle": (
                        {
                            "vehicle_id": shp["vehicle_id"],
                            "vehicle_name": shp["vehicle_name"],
                            "vehicle_type": shp["vehicle_type"],
                            "supports_cold_chain": bool(shp["supports_cold_chain"]),
                        }
                        if shp["vehicle_id"]
                        else None
                    ),
                    "planned_route": shp["planned_route"],
                    "total_distance_km": float(shp["total_distance_km"]),
                    "total_cost_idr": float(shp["total_cost_idr"]),
                    "has_temp_excursion": bool(shp["has_temp_excursion"]),
                    "items": shp["items"],
                    "cold_chain_logs": shp["cold_chain_logs"],
                    "notes": shp["notes"],
                    "created_at": shp["created_at"],
                    "updated_at": shp["updated_at"],
                },
            }
        except RecordNotFoundError as exc:
            return _error_payload("SHIPMENT_NOT_FOUND", str(exc), status="NOT_FOUND")
        except DBValidationError as exc:
            return _error_payload("INVALID_SHIPMENT_ID", str(exc))
        except Exception as exc:
            logger.exception("Kesalahan internal pada get_shipment_status")
            raise ToolError(
                "Terjadi kesalahan internal saat mengambil status pengiriman."
            ) from exc

    # ------------------------------------------------------------------
    # TOOL 3: create_distribution_order
    # ------------------------------------------------------------------
    @mcp.tool(
        name="create_distribution_order",
        description=(
            "Membuat pesanan distribusi medis baru secara transaksional di database SQLite. "
            "Memvalidasi fasilitas asal != tujuan, ketersediaan stok seluruh item di fasilitas asal, "
            "kesesuaian suhu cold-chain dan kapasitas muatan kendaraan (kg), serta memperbarui stok dan status armada."
        ),
    )
    def create_distribution_order(
        origin_facility: Annotated[
            str,
            Field(
                ...,
                min_length=1,
                description="facility_id, facility_code, atau node graf fasilitas asal (misal 'FAC_S0_BALIGE').",
            ),
        ],
        destination_facility: Annotated[
            str,
            Field(
                ...,
                min_length=1,
                description="facility_id, facility_code, atau node graf fasilitas tujuan (misal 'FAC_S1_PORSEA').",
            ),
        ],
        items: Annotated[
            List[OrderItemInput],
            Field(
                ...,
                min_length=1,
                description="Daftar item & jumlah yang dikirim (minimal 1 item).",
            ),
        ],
        vehicle_id: Annotated[
            Optional[str],
            Field(
                default=None,
                description="Opsional: vehicle_id atau vehicle_name armada yang ditugaskan.",
            ),
        ] = None,
        priority_level: Annotated[
            Literal["EMERGENCY", "URGENT", "NORMAL"],
            Field(default="NORMAL", description="Tingkat prioritas pengiriman."),
        ] = "NORMAL",
        notes: Annotated[
            Optional[str],
            Field(default=None, description="Catatan operasional pengiriman."),
        ] = None,
        shipment_id: Annotated[
            Optional[str],
            Field(default=None, description="Opsional: ID pengiriman kustom."),
        ] = None,
        dry_run: Annotated[
            bool,
            Field(
                default=False,
                description="Jika True, hanya memvalidasi stok, rantai dingin, kapasitas, dan rute tanpa menulis order ke SQLite.",
            ),
        ] = False,
    ) -> Dict[str, Any]:
        try:
            if shipment_id is not None and not shipment_id.strip():
                return _error_payload(
                    "INVALID_SHIPMENT_ID",
                    "shipment_id tidak boleh berupa string kosong atau hanya spasi.",
                )
            origin_fac = db.get_facility(origin_facility)
            dest_fac = db.get_facility(destination_facility)
            if origin_fac["facility_id"] == dest_fac["facility_id"]:
                return _error_payload(
                    "SAME_ORIGIN_DESTINATION",
                    "Fasilitas asal dan fasilitas tujuan tidak boleh sama.",
                )

            # Validasi awal seluruh item: keberadaan, kecocokan fasilitas asal, stok, bobot, & suhu cold-chain
            seen_ids = set()
            total_weight_kg = 0.0
            cold_chain_items: List[Dict[str, Any]] = []

            for entry in items:
                if entry.item_id in seen_ids:
                    return _error_payload(
                        "DUPLICATE_ITEM",
                        f"Duplikasi item_id '{entry.item_id}' dalam satu order pengiriman.",
                    )
                seen_ids.add(entry.item_id)

                inv = db.get_inventory_item(entry.item_id)
                if inv["facility_id"] != origin_fac["facility_id"]:
                    return _error_payload(
                        "ITEM_FACILITY_MISMATCH",
                        (
                            f"Item '{entry.item_id}' tersimpan di fasilitas '{inv['facility_id']}', "
                            f"bukan di fasilitas asal '{origin_fac['facility_id']}'."
                        ),
                    )
                if int(inv["quantity_available"]) < entry.quantity:
                    return _error_payload(
                        "INSUFFICIENT_STOCK",
                        (
                            f"Stok tidak mencukupi untuk '{entry.item_id}': "
                            f"tersedia {inv['quantity_available']}, diminta {entry.quantity}."
                        ),
                    )

                unit_w = _estimate_item_unit_weight(inv, entry.estimated_unit_weight_kg)
                total_weight_kg += unit_w * entry.quantity
                if int(inv["requires_cold_chain"]) == 1:
                    cold_chain_items.append(inv)

            total_weight_kg = round(total_weight_kg, 3)

            # Validasi kendaraan: item cold-chain/vaksin wajib memakai armada berpendingin yang kompatibel
            resolved_vehicle: Optional[Dict[str, Any]] = None
            if cold_chain_items and (vehicle_id is None or not vehicle_id.strip()):
                return _error_payload(
                    "COLD_CHAIN_VEHICLE_REQUIRED",
                    (
                        "Pesanan vaksin/item cold-chain wajib menetapkan armada berpendingin yang "
                        "sesuai suhu dan kapasitas (tidak boleh kosong; tentukan `vehicle_id` yang kompatibel "
                        "seperti 'VEH_A1' atau 'VEH_VB', atau pilih lewat `allocate_coldchain_fleet`)."
                    ),
                )

            if vehicle_id is not None and vehicle_id.strip():
                resolved_vehicle = db.get_vehicle(vehicle_id)
                if resolved_vehicle["status"] != "AVAILABLE":
                    return _error_payload(
                        "VEHICLE_UNAVAILABLE",
                        (
                            f"Kendaraan '{resolved_vehicle['vehicle_name']}' tidak tersedia "
                            f"(status saat ini: {resolved_vehicle['status']})."
                        ),
                    )
                max_payload = float(resolved_vehicle["max_payload_kg"])
                if total_weight_kg > max_payload:
                    return _error_payload(
                        "PAYLOAD_CAPACITY_EXCEEDED",
                        (
                            f"Estimasi total muatan ({total_weight_kg:.2f} kg) melebihi kapasitas maksimum "
                            f"kendaraan '{resolved_vehicle['vehicle_name']}' ({max_payload:.2f} kg)."
                        ),
                    )
                if cold_chain_items:
                    if int(resolved_vehicle["supports_cold_chain"]) != 1:
                        return _error_payload(
                            "COLD_CHAIN_VIOLATION",
                            (
                                f"Kendaraan '{resolved_vehicle['vehicle_name']}' bukan armada cold-chain "
                                "dan tidak diperbolehkan mengangkut item sensitif suhu."
                            ),
                        )
                    v_min = float(resolved_vehicle["min_temp_c"])
                    v_max = float(resolved_vehicle["max_temp_c"])
                    for cc_item in cold_chain_items:
                        i_min = float(cc_item["required_min_temp_c"])
                        i_max = float(cc_item["required_max_temp_c"])
                        # Rentang operasional kendaraan harus dapat mencakup target suhu item
                        if v_min > i_max or v_max < i_min:
                            return _error_payload(
                                "TEMPERATURE_RANGE_INCOMPATIBLE",
                                (
                                    f"Kendaraan '{resolved_vehicle['vehicle_name']}' ({v_min}°C s/d {v_max}°C) "
                                    f"tidak memenuhi syarat suhu item '{cc_item['item_id']}' ({i_min}°C s/d {i_max}°C)."
                                ),
                            )

            # Hitung rute & jarak menggunakan algoritma A* M1 jika kedua fasilitas terpetakan di graf
            planned_route: Optional[str] = None
            total_distance_km = 0.0
            o_node = origin_fac.get("graph_node")
            d_node = dest_fac.get("graph_node")
            if o_node in GRAPH and d_node in GRAPH:
                if o_node == d_node:
                    planned_route = o_node
                    total_distance_km = 0.0
                else:
                    heuristic = compute_admissible_heuristic(GRAPH, d_node)
                    path, cost, _ = a_star_search(GRAPH, o_node, d_node, heuristic)
                    if path:
                        planned_route = " -> ".join(path)
                        total_distance_km = round(float(cost), 2)

            if dry_run:
                return {
                    "ok": True,
                    "status": "PENDING_CONFIRMATION",
                    "dry_run": True,
                    "is_simulation_data": True,
                    "simulation_notice": SIMULATION_DATA_NOTICE,
                    "total_estimated_weight_kg": total_weight_kg,
                    "vehicle_max_payload_kg": (
                        float(resolved_vehicle["max_payload_kg"])
                        if resolved_vehicle
                        else None
                    ),
                    "proposed_order": {
                        "origin_facility": origin_fac["facility_id"],
                        "origin_name": origin_fac["name"],
                        "destination_facility": dest_fac["facility_id"],
                        "destination_name": dest_fac["name"],
                        "vehicle_id": resolved_vehicle["vehicle_id"]
                        if resolved_vehicle
                        else None,
                        "vehicle_name": resolved_vehicle["vehicle_name"]
                        if resolved_vehicle
                        else None,
                        "planned_route": planned_route,
                        "total_distance_km": total_distance_km,
                        "priority_level": priority_level,
                        "notes": notes,
                        "shipment_id": shipment_id,
                        "items": [
                            {"item_id": it.item_id, "quantity": it.quantity}
                            for it in items
                        ],
                    },
                }

            created = db.create_shipment(
                origin_facility_id=origin_fac["facility_id"],
                destination_facility_id=dest_fac["facility_id"],
                items=[
                    {"item_id": it.item_id, "quantity": it.quantity} for it in items
                ],
                vehicle_id=resolved_vehicle["vehicle_id"] if resolved_vehicle else None,
                planned_route=planned_route,
                total_distance_km=total_distance_km,
                priority_level=priority_level,
                notes=notes,
                shipment_id=shipment_id,
            )
            return {
                "ok": True,
                "status": "OK",
                "is_simulation_data": True,
                "simulation_notice": SIMULATION_DATA_NOTICE,
                "total_estimated_weight_kg": total_weight_kg,
                "vehicle_max_payload_kg": (
                    float(resolved_vehicle["max_payload_kg"])
                    if resolved_vehicle
                    else None
                ),
                "shipment": created,
            }
        except RecordNotFoundError as exc:
            return _error_payload("RECORD_NOT_FOUND", str(exc), status="NOT_FOUND")
        except DBValidationError as exc:
            return _error_payload("VALIDATION_ERROR", str(exc))
        except Exception as exc:
            logger.exception("Kesalahan internal pada create_distribution_order")
            raise ToolError(
                "Terjadi kesalahan internal saat membuat pesanan distribusi."
            ) from exc

    # ------------------------------------------------------------------
    # TOOL 4: optimize_delivery_route (Milestone 1)
    # ------------------------------------------------------------------
    def _resolve_graph_node(node_or_facility: str) -> Optional[str]:
        raw = (node_or_facility or "").strip()
        if not raw:
            return None
        upper = raw.upper()
        if upper in GRAPH:
            return upper
        try:
            fac = db.get_facility(raw)
            gnode = fac.get("graph_node")
            if gnode in GRAPH:
                return gnode
        except (RecordNotFoundError, DBValidationError):
            pass
        return None

    @mcp.tool(
        name="optimize_delivery_route",
        description=(
            "Menghitung rute distribusi obat dan vaksin terpendek di Kabupaten Toba menggunakan algoritma "
            "UCS dan/atau A* Search dari Milestone 1 pada graf berbobot resmi S0–S7."
        ),
    )
    def optimize_delivery_route(
        origin_node: Annotated[
            str,
            Field(
                ...,
                min_length=1,
                description="Node graf asal (S0–S7) atau facility_code terpetakan (misal 'S0').",
            ),
        ],
        destination_node: Annotated[
            str,
            Field(
                ...,
                min_length=1,
                description="Node graf tujuan (S0–S7) atau facility_code terpetakan (misal 'S1').",
            ),
        ],
        algorithm: Annotated[
            Literal["astar", "ucs", "both"],
            Field(
                default="astar",
                description="Algoritma pencarian M1: 'astar', 'ucs', atau 'both'.",
            ),
        ] = "astar",
    ) -> Dict[str, Any]:
        orig = _resolve_graph_node(origin_node)
        dest = _resolve_graph_node(destination_node)
        if orig is None:
            return _error_payload(
                "INVALID_NODE",
                f"Node asal '{origin_node}' tidak valid. Node graf M1 tersedia: {sorted(GRAPH.keys())}.",
            )
        if dest is None:
            return _error_payload(
                "INVALID_NODE",
                f"Node tujuan '{destination_node}' tidak valid. Node graf M1 tersedia: {sorted(GRAPH.keys())}.",
            )

        try:
            results: Dict[str, Any] = {}
            if algorithm in ("ucs", "both"):
                ucs_path, ucs_cost, ucs_exp = uniform_cost_search(GRAPH, orig, dest)
                if ucs_path is None:
                    return _error_payload(
                        "NO_ROUTE_FOUND",
                        f"Tidak ditemukan rute dari {orig} ke {dest} pada graf M1.",
                        status="NOT_FOUND",
                    )
                results["ucs"] = {
                    "algorithm": "UCS",
                    "path": ucs_path,
                    "path_names": get_full_path_names(ucs_path),
                    "total_distance_km": round(float(ucs_cost), 2),
                    "nodes_explored": int(ucs_exp),
                }

            if algorithm in ("astar", "both"):
                heuristic = compute_admissible_heuristic(GRAPH, dest)
                astar_path, astar_cost, astar_exp = a_star_search(
                    GRAPH, orig, dest, heuristic
                )
                if astar_path is None:
                    return _error_payload(
                        "NO_ROUTE_FOUND",
                        f"Tidak ditemukan rute dari {orig} ke {dest} pada graf M1.",
                        status="NOT_FOUND",
                    )
                results["astar"] = {
                    "algorithm": "A*",
                    "path": astar_path,
                    "path_names": get_full_path_names(astar_path),
                    "total_distance_km": round(float(astar_cost), 2),
                    "nodes_explored": int(astar_exp),
                    "heuristic_used": f"h(n) = min_hops(n, goal) * {C_MIN:.2f} km (admissible)",
                }

            primary = results["astar"] if "astar" in results else results["ucs"]
            response: Dict[str, Any] = {
                "ok": True,
                "status": "OK",
                "source_module": "smartcare_logistics.search (Milestone 1)",
                "origin": {"node": orig, "location": LOCATIONS.get(orig, orig)},
                "destination": {"node": dest, "location": LOCATIONS.get(dest, dest)},
                "algorithm_requested": algorithm,
                "recommended_route": primary,
                "details": results,
            }
            if "ucs" in results and "astar" in results:
                response["comparison"] = {
                    "cost_identical": results["ucs"]["total_distance_km"]
                    == results["astar"]["total_distance_km"],
                    "nodes_saved_by_astar": results["ucs"]["nodes_explored"]
                    - results["astar"]["nodes_explored"],
                }
            return response
        except Exception as exc:
            logger.exception("Kesalahan internal pada optimize_delivery_route")
            raise ToolError(
                "Terjadi kesalahan internal saat mengoptimasi rute pengiriman."
            ) from exc

    # ------------------------------------------------------------------
    # TOOL 5: allocate_coldchain_fleet (Milestone 2)
    # ------------------------------------------------------------------
    @mcp.tool(
        name="allocate_coldchain_fleet",
        description=(
            "Mengalokasikan armada medis ke daftar fasilitas tujuan menggunakan Constraint Satisfaction "
            "Problem (CSP) Solver Milestone 2 (AC-3 + Backtracking MRV/LCV/Forward Checking) "
            "dengan mempertimbangkan ketersediaan armada SQLite, syarat cold-chain, deep-freeze, "
            "kapasitas muatan, dan aturan larangan unik."
        ),
    )
    def allocate_coldchain_fleet(
        destination_facilities: Annotated[
            List[str],
            Field(
                ...,
                min_length=1,
                description="Daftar fasilitas kesehatan tujuan (tanpa duplikasi).",
            ),
        ],
        cold_chain_required_facilities: Annotated[
            Optional[List[str]],
            Field(
                default=None,
                description="Daftar fasilitas tujuan yang wajib dilayani armada cold-chain.",
            ),
        ] = None,
        deep_freeze_required_facilities: Annotated[
            Optional[List[str]],
            Field(
                default=None,
                description="Daftar fasilitas tujuan yang wajib dilayani armada deep-freezer (<= -15°C).",
            ),
        ] = None,
        required_payload_kg: Annotated[
            Optional[Dict[str, float]],
            Field(
                default=None,
                description="Pemetaan fasilitas -> estimasi bobot muatan (kg) yang harus ditampung armada.",
            ),
        ] = None,
        forbidden_assignments: Annotated[
            Optional[Dict[str, List[str]]],
            Field(
                default=None,
                description="Batasan unary tambahan: pemetaan fasilitas -> daftar kendaraan terlarang.",
            ),
        ] = None,
        only_available_vehicles: Annotated[
            bool,
            Field(
                default=True,
                description="Jika True, hanya mempertimbangkan armada berstatus AVAILABLE di SQLite.",
            ),
        ] = True,
        candidate_vehicles: Annotated[
            Optional[List[str]],
            Field(
                default=None,
                description="Opsional: daftar nama/ID armada kandidat spesifik untuk skenario uji.",
            ),
        ] = None,
    ) -> Dict[str, Any]:
        try:
            # 1. Normalisasi dan validasi destination_facilities terhadap tabel facilities SQLite
            cleaned_hospitals: List[str] = []
            canonical_to_label: Dict[str, str] = {}
            label_to_facility: Dict[str, Dict[str, Any]] = {}
            for raw_hosp in destination_facilities:
                label = (raw_hosp or "").strip()
                if not label:
                    return _error_payload(
                        "INVALID_FACILITIES",
                        "destination_facilities tidak boleh berisi string kosong.",
                    )
                try:
                    fac = db.get_facility(label)
                except (RecordNotFoundError, DBValidationError):
                    return _error_payload(
                        "FACILITY_NOT_FOUND",
                        f"Fasilitas tujuan '{label}' tidak terdaftar di database.",
                        status="NOT_FOUND",
                    )
                fac_id = fac["facility_id"]
                if fac_id in canonical_to_label:
                    return _error_payload(
                        "DUPLICATE_FACILITIES",
                        (
                            f"Duplikasi fasilitas tujuan terdeteksi: '{label}' dan "
                            f"'{canonical_to_label[fac_id]}' merujuk ke fasilitas yang sama ({fac_id})."
                        ),
                    )
                canonical_to_label[fac_id] = label
                label_to_facility[label] = fac
                cleaned_hospitals.append(label)

            # Helper untuk menormalkan referensi fasilitas pada parameter constraint -> label CSP
            def _normalize_constraint_facility(raw_ref: str, param_name: str) -> str:
                ref_clean = (raw_ref or "").strip()
                if not ref_clean:
                    raise DBValidationError(
                        f"Parameter '{param_name}' tidak boleh berisi nama fasilitas kosong."
                    )
                try:
                    fac = db.get_facility(ref_clean)
                except RecordNotFoundError as exc:
                    raise RecordNotFoundError(
                        f"Fasilitas '{ref_clean}' pada parameter '{param_name}' tidak terdaftar di database."
                    ) from exc
                fac_id = fac["facility_id"]
                if fac_id not in canonical_to_label:
                    raise DBValidationError(
                        f"Fasilitas '{ref_clean}' ({fac_id}) pada parameter '{param_name}' "
                        "tidak termasuk dalam destination_facilities."
                    )
                return canonical_to_label[fac_id]

            # 2. Ambil & validasi armada aktual dari database operasional SQLite
            all_db_vehicles = db.list_vehicles()
            db_vehicle_by_name = {v["vehicle_name"]: v for v in all_db_vehicles}
            db_vehicle_by_id = {v["vehicle_id"]: v for v in all_db_vehicles}

            excluded_unavailable: List[str] = []
            excluded_maintenance: List[str] = []

            if candidate_vehicles is not None:
                if not candidate_vehicles:
                    return _error_payload(
                        "NO_CANDIDATE_VEHICLES",
                        "candidate_vehicles kosong sehingga tidak ada armada untuk dialokasikan.",
                        status="UNSATISFIABLE",
                    )
                matched_records: List[Dict[str, Any]] = []
                seen_veh_ids = set()
                for cv in candidate_vehicles:
                    cv_clean = (cv or "").strip()
                    if not cv_clean:
                        return _error_payload(
                            "INVALID_VEHICLE",
                            "candidate_vehicles tidak boleh berisi string kosong.",
                        )
                    veh = db_vehicle_by_name.get(cv_clean) or db_vehicle_by_id.get(
                        cv_clean
                    )
                    if veh is None:
                        return _error_payload(
                            "UNKNOWN_VEHICLE",
                            f"Kendaraan kandidat '{cv_clean}' tidak terdaftar di database.",
                            status="NOT_FOUND",
                        )
                    if veh["vehicle_id"] not in seen_veh_ids:
                        seen_veh_ids.add(veh["vehicle_id"])
                        matched_records.append(veh)
            else:
                matched_records = list(all_db_vehicles)

            vehicle_records: List[Dict[str, Any]] = []
            non_available_included: List[Dict[str, str]] = []
            for v in matched_records:
                if v["status"] == "MAINTENANCE":
                    excluded_maintenance.append(v["vehicle_name"])
                    continue
                if only_available_vehicles and v["status"] != "AVAILABLE":
                    excluded_unavailable.append(f"{v['vehicle_name']} ({v['status']})")
                    continue
                if v["status"] != "AVAILABLE":
                    non_available_included.append(
                        {
                            "vehicle_id": v["vehicle_id"],
                            "vehicle_name": v["vehicle_name"],
                            "status": v["status"],
                        }
                    )
                vehicle_records.append(v)

            if not vehicle_records:
                return _error_payload(
                    "NO_AVAILABLE_VEHICLES",
                    "Tidak ada armada yang memenuhi syarat ketersediaan dan kelayakan operasi untuk dialokasikan.",
                    status="UNSATISFIABLE",
                    extra={
                        "only_available_vehicles": only_available_vehicles,
                        "excluded_unavailable_vehicles": excluded_unavailable,
                        "excluded_maintenance_vehicles": excluded_maintenance,
                    },
                )

            vehicle_names = [v["vehicle_name"] for v in vehicle_records]

            # 3. Normalisasi seluruh constraint berbasis fasilitas dan kendaraan SQLite
            cold_req_set = {
                _normalize_constraint_facility(f, "cold_chain_required_facilities")
                for f in (cold_chain_required_facilities or [])
            }
            deep_req_set = {
                _normalize_constraint_facility(f, "deep_freeze_required_facilities")
                for f in (deep_freeze_required_facilities or [])
            }

            payload_req_map: Dict[str, float] = {}
            for raw_fac, req_kg in (required_payload_kg or {}).items():
                if req_kg <= 0:
                    return _error_payload(
                        "INVALID_PAYLOAD_REQUIREMENT",
                        f"required_payload_kg untuk '{raw_fac}' harus > 0.",
                    )
                norm_label = _normalize_constraint_facility(
                    raw_fac, "required_payload_kg"
                )
                if norm_label in payload_req_map:
                    return _error_payload(
                        "DUPLICATE_CONSTRAINT_FACILITY",
                        f"Duplikasi referensi fasilitas '{raw_fac}' pada required_payload_kg.",
                    )
                payload_req_map[norm_label] = float(req_kg)

            explicit_forbidden: Dict[str, List[str]] = {}
            for raw_fac, bad_vehicles in (forbidden_assignments or {}).items():
                norm_label = _normalize_constraint_facility(
                    raw_fac, "forbidden_assignments"
                )
                norm_bad_vehicles: List[str] = explicit_forbidden.setdefault(
                    norm_label, []
                )
                for bv in bad_vehicles:
                    bv_clean = (bv or "").strip()
                    if not bv_clean:
                        return _error_payload(
                            "INVALID_VEHICLE",
                            f"forbidden_assignments untuk '{raw_fac}' tidak boleh berisi nama kendaraan kosong.",
                        )
                    veh = db_vehicle_by_name.get(bv_clean) or db_vehicle_by_id.get(
                        bv_clean
                    )
                    if veh is None:
                        return _error_payload(
                            "UNKNOWN_VEHICLE",
                            f"Kendaraan '{bv_clean}' pada forbidden_assignments tidak terdaftar di database.",
                            status="NOT_FOUND",
                        )
                    norm_bad_vehicles.append(veh["vehicle_name"])

            unary_restrictions: Dict[str, List[str]] = {}
            for hosp in cleaned_hospitals:
                restricted: List[str] = list(explicit_forbidden.get(hosp, []))

                # Aturan domain T02/T05:
                # Tidak ada larangan per nama fasilitas; penyaringan berbasis kompatibilitas suhu,
                # kapasitas muatan, dan ketersediaan armada.
                # - Ambulance_02 (General) tidak boleh membawa muatan cold-chain (2-8°C maupun beku).
                # - ColdChain_Van_A (DeepFreezer, -25 s.d. -15°C) hanya untuk muatan beku, bukan 2-8°C.
                if hosp in deep_req_set:
                    for v in vehicle_records:
                        v_min = float(v["min_temp_c"])
                        v_max = float(v["max_temp_c"])
                        if (
                            int(v["supports_cold_chain"]) != 1
                            or v_min > -15.0
                            or v_max < -25.0
                        ):
                            restricted.append(v["vehicle_name"])
                else:
                    # ColdChain_Van_A (-25 s.d. -15°C) khusus hanya untuk muatan beku
                    for v in vehicle_records:
                        if float(v["max_temp_c"]) < 2.0:
                            restricted.append(v["vehicle_name"])

                if hosp in cold_req_set:
                    for v in vehicle_records:
                        v_min = float(v["min_temp_c"])
                        v_max = float(v["max_temp_c"])
                        if (
                            int(v["supports_cold_chain"]) != 1
                            or v_min > 8.0
                            or v_max < 2.0
                        ):
                            restricted.append(v["vehicle_name"])

                if hosp in payload_req_map:
                    req_kg = float(payload_req_map[hosp])
                    for v in vehicle_records:
                        if float(v["max_payload_kg"]) < req_kg:
                            restricted.append(v["vehicle_name"])

                if restricted:
                    # Deduplikasi dengan mempertahankan urutan
                    unary_restrictions[hosp] = list(dict.fromkeys(restricted))

            # Gunakan solver CSP M2 secara langsung
            csp = create_medical_fleet_csp(
                hospitals=cleaned_hospitals,
                vehicles=vehicle_names,
                unary_restrictions=unary_restrictions or None,
            )
            solution, stats = backtracking_search(
                csp,
                use_mrv=True,
                use_lcv=True,
                use_fc=True,
            )

            normalized_facilities_map = {
                hosp: label_to_facility[hosp]["facility_id"]
                for hosp in cleaned_hospitals
            }

            if solution is None:
                return {
                    "ok": False,
                    "status": "UNSATISFIABLE",
                    "allocated": False,
                    "error_code": "NO_LEGAL_ALLOCATION",
                    "message": (
                        "CSP Solver tidak menemukan alokasi armada yang memenuhi seluruh batasan "
                        "(All-Different, ketersediaan armada, cold-chain, suhu, dan kapasitas muatan)."
                    ),
                    "source_module": "smartcare_logistics.solver (Milestone 2)",
                    "only_available_vehicles": only_available_vehicles,
                    "candidate_vehicles": vehicle_names,
                    "excluded_unavailable_vehicles": excluded_unavailable,
                    "excluded_maintenance_vehicles": excluded_maintenance,
                    "normalized_facilities": normalized_facilities_map,
                    "unary_restrictions_applied": unary_restrictions,
                    "solver_stats": stats,
                }

            assignments_detail = []
            for hosp, v_name in solution.items():
                v_meta = next(
                    (v for v in vehicle_records if v["vehicle_name"] == v_name), {}
                )
                fac_meta = label_to_facility[hosp]
                assignments_detail.append(
                    {
                        "facility": hosp,
                        "facility_id": fac_meta["facility_id"],
                        "facility_code": fac_meta["facility_code"],
                        "vehicle_id": v_meta.get("vehicle_id", v_name),
                        "vehicle_name": v_name,
                        "vehicle_type": v_meta.get("vehicle_type"),
                        "vehicle_status": v_meta.get("status"),
                        "supports_cold_chain": bool(
                            v_meta.get("supports_cold_chain", 0)
                        ),
                        "temp_range_c": [
                            v_meta.get("min_temp_c"),
                            v_meta.get("max_temp_c"),
                        ],
                        "max_payload_kg": v_meta.get("max_payload_kg"),
                    }
                )

            response_payload: Dict[str, Any] = {
                "ok": True,
                "status": "OK",
                "allocated": True,
                "is_simulation_data": True,
                "source_module": "smartcare_logistics.solver (Milestone 2)",
                "only_available_vehicles": only_available_vehicles,
                "excluded_unavailable_vehicles": excluded_unavailable,
                "excluded_maintenance_vehicles": excluded_maintenance,
                "normalized_facilities": normalized_facilities_map,
                "assignments_map": solution,
                "assignments": assignments_detail,
                "unary_restrictions_applied": unary_restrictions,
                "solver_stats": stats,
            }
            if non_available_included:
                response_payload["non_available_vehicles_included"] = (
                    non_available_included
                )
                response_payload["availability_warning"] = (
                    "Mode simulasi (only_available_vehicles=False): sebagian armada berstatus non-AVAILABLE "
                    "ikut dipertimbangkan sambil tetap menegakkan seluruh batasan keselamatan cold-chain dan CSP."
                )
            return response_payload
        except RecordNotFoundError as exc:
            return _error_payload(
                "INVALID_FACILITY_REFERENCE", str(exc), status="NOT_FOUND"
            )
        except DBValidationError as exc:
            return _error_payload("INVALID_CONSTRAINT_INPUT", str(exc))
        except Exception as exc:
            logger.exception("Kesalahan internal pada allocate_coldchain_fleet")
            raise ToolError(
                "Terjadi kesalahan internal saat menjalankan alokasi armada CSP."
            ) from exc

    # ------------------------------------------------------------------
    # TOOL 6: search_policy_knowledge_base (Milestone 3)
    # ------------------------------------------------------------------
    @mcp.tool(
        name="search_policy_knowledge_base",
        description=(
            "Mencari regulasi kefarmasian, pedoman cold-chain vaksin, dan standar WHO dari "
            "Knowledge Base Milestone 3 (Hybrid RRF: Dense E5 + BM25). Menerapkan penolakan "
            "deterministik untuk kueri OUT_OF_DOMAIN dan NO_EVIDENCE (results=[])."
        ),
    )
    def search_policy_knowledge_base(
        query: Annotated[
            str,
            Field(
                ...,
                min_length=1,
                description="Pertanyaan kebijakan, regulasi, atau SOP cold-chain.",
            ),
        ],
        mode: Annotated[
            Literal["hybrid", "dense", "bm25"],
            Field(
                default="hybrid",
                description="Mode retrieval M3: 'hybrid', 'dense', atau 'bm25'.",
            ),
        ] = "hybrid",
        top_k: Annotated[
            int,
            Field(
                default=5,
                ge=1,
                le=10,
                description="Jumlah maksimal potongan dokumen (1–10).",
            ),
        ] = 5,
        document_id: Annotated[
            Optional[str],
            Field(
                default=None,
                description="Opsional: filter ke dokumen tertentu (misal 'DOC01'..'DOC10').",
            ),
        ] = None,
    ) -> Dict[str, Any]:
        if not query.strip():
            return _error_payload(
                "EMPTY_QUERY",
                "Query tidak boleh kosong.",
                status="OUT_OF_DOMAIN",
                extra={
                    "rejected": True,
                    "has_sufficient_evidence": False,
                    "citations": [],
                },
            )

        where_filter: Optional[Dict[str, Any]] = None
        if document_id is not None and document_id.strip():
            where_filter = {"document_id": document_id.strip().upper()}

        try:
            kb_retriever = _get_retriever()
            res = kb_retriever.search(
                query=query,
                mode=mode,
                top_k=top_k,
                where_filter=where_filter,
            )

            status = res.get(
                "status", "OUT_OF_DOMAIN" if res.get("is_out_of_domain") else "OK"
            )
            rejected = bool(res.get("rejected", status != "OK"))

            if rejected or not res.get("results"):
                return {
                    "ok": False,
                    "status": status,
                    "rejected": True,
                    "is_out_of_domain": bool(
                        res.get("is_out_of_domain", status == "OUT_OF_DOMAIN")
                    ),
                    "has_sufficient_evidence": False,
                    "error_code": status,
                    "message": res.get("rejection_reason")
                    or res.get("warning")
                    or "Bukti tidak ditemukan.",
                    "top_similarity": float(res.get("top_similarity", 0.0)),
                    "latency_ms": float(res.get("latency_ms", 0.0)),
                    "source_module": "smartcare_logistics.knowledge_base.retriever (Milestone 3)",
                    "total_results": 0,
                    "citations": [],
                }

            citations = []
            for idx, item in enumerate(res["results"], start=1):
                meta = item.get("metadata", {})
                score = item.get("rrf_score")
                if score is None:
                    score = item.get("similarity")
                if score is None:
                    score = item.get("bm25_score")
                citations.append(
                    {
                        "rank": idx,
                        "document_id": meta.get("document_id", "UNKNOWN"),
                        "document_name": meta.get(
                            "file_name", meta.get("source", "UNKNOWN")
                        ),
                        "document_title": meta.get("title", ""),
                        "page_number": meta.get("page_start", meta.get("page_number")),
                        "chunk_id": item.get("chunk_id"),
                        "retrieval_score": round(float(score), 4)
                        if score is not None
                        else None,
                        "dense_similarity": round(
                            float(
                                item.get(
                                    "dense_similarity", item.get("similarity", 0.0)
                                )
                            ),
                            4,
                        ),
                        "bm25_score": round(float(item.get("bm25_score", 0.0)), 4),
                        "excerpt": item.get("text", ""),
                    }
                )

            return {
                "ok": True,
                "status": "OK",
                "rejected": False,
                "is_out_of_domain": False,
                "has_sufficient_evidence": True,
                "top_similarity": float(res.get("top_similarity", 0.0)),
                "latency_ms": float(res.get("latency_ms", 0.0)),
                "source_module": "smartcare_logistics.knowledge_base.retriever (Milestone 3)",
                "total_results": len(citations),
                "citations": citations,
            }
        except RuntimeError as exc:
            if type(exc).__name__ == "EmbeddingModelNotReadyError":
                return _error_payload(
                    "EMBEDDING_MODEL_NOT_READY",
                    str(exc),
                    status="SERVICE_UNAVAILABLE",
                    extra={
                        "rejected": True,
                        "is_out_of_domain": False,
                        "has_sufficient_evidence": False,
                        "citations": [],
                    },
                )
            logger.exception("Kesalahan internal pada search_policy_knowledge_base")
            raise ToolError(
                "Terjadi kesalahan internal saat mencari Knowledge Base."
            ) from exc
        except Exception as exc:
            logger.exception("Kesalahan internal pada search_policy_knowledge_base")
            raise ToolError(
                "Terjadi kesalahan internal saat mencari Knowledge Base."
            ) from exc

    return mcp


# Instance default FastMCP server untuk dijalankan via `python -m smartcare_logistics.mcp_server`
mcp = create_mcp_server()


def main() -> None:
    """Entrypoint untuk menjalankan FastMCP Server menggunakan transport stdio."""
    mcp.run(transport="stdio", show_banner=False)


if __name__ == "__main__":
    main()
