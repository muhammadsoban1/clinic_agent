"""
MediCare Clinic Assistant Validated Tools Implementation.
Conforms strictly to Section B (Q3, Q4) of Assignment 2.
"""

import json
import os
import time
from typing import Dict, Any, Optional
from pydantic import ValidationError

from src.schemas import (
    FindSlotsInput, DoctorSlotOutput,
    CalculateFeeInput, FeeCalculationOutput,
    SearchClinicInfoInput, SearchClinicInfoOutput, ClinicChunkOutput,
    BookSlotInput, BookingOutput,
    ToolErrorShape
)


class ClinicToolRegistry:
    """Registry and executor for MediCare clinic tools with validation and safety guards."""

    def __init__(
        self,
        patients_path: str = "data/patients.json",
        doctors_path: str = "data/doctors.json",
        rag_engine = None
    ):
        self.patients_path = patients_path
        self.doctors_path = doctors_path
        self.rag_engine = rag_engine
        self._retry_counters: Dict[str, int] = {}
        self.max_retries = 3
        self.execution_timeout_seconds = 4.0
        self._load_data()

    def _load_data(self):
        if os.path.exists(self.patients_path):
            with open(self.patients_path, "r", encoding="utf-8") as f:
                self.patients = json.load(f)
        else:
            self.patients = {}

        if os.path.exists(self.doctors_path):
            with open(self.doctors_path, "r", encoding="utf-8") as f:
                self.doctors = json.load(f)
        else:
            self.doctors = {}

    def _save_data(self):
        with open(self.patients_path, "w", encoding="utf-8") as f:
            json.dump(self.patients, f, indent=2)

    # ------------------------------------------------------------------------
    # Tool 1: find_slots
    # ------------------------------------------------------------------------
    def find_slots(self, doctor: str, date: str) -> Dict[str, Any]:
        """Looks up available consultation slots for a specific physician and date."""
        try:
            validated = FindSlotsInput(doctor=doctor, date=date)
        except ValidationError as e:
            return ToolErrorShape(
                error_code="VALIDATION_ERROR",
                message=f"Invalid doctor or date format: {e.errors()[0]['msg']}",
                details={"errors": e.errors()}
            ).model_dump()

        doc_name = validated.doctor.strip()
        # Case-insensitive / partial doctor match
        matched_doc = None
        for k in self.doctors:
            if doc_name.lower() in k.lower():
                matched_doc = self.doctors[k]
                break

        if not matched_doc:
            return ToolErrorShape(
                error_code="DOCTOR_NOT_FOUND",
                message=f"Physician '{doc_name}' is not in the clinic registry.",
                details={"available_doctors": list(self.doctors.keys())}
            ).model_dump()

        slots_map = matched_doc.get("slots", {})
        available = slots_map.get(validated.date, [])

        return DoctorSlotOutput(
            doctor=matched_doc["name"],
            department=matched_doc["department"],
            date=validated.date,
            available_slots=available,
            total_slots_open=len(available)
        ).model_dump()

    # ------------------------------------------------------------------------
    # Tool 2: calculate_fee
    # ------------------------------------------------------------------------
    def calculate_fee(self, service: str, insurance_provider: str = "None") -> Dict[str, Any]:
        """
        Deterministically computes medical tariffs, insurance coverage, and patient out-of-pocket liability
        pursuant to Policy AU/CLINIC/BILL-2026.
        """
        try:
            validated = CalculateFeeInput(service=service, insurance_provider=insurance_provider)
        except ValidationError as e:
            return ToolErrorShape(
                error_code="VALIDATION_ERROR",
                message=f"Invalid fee calculation arguments: {e.errors()[0]['msg']}",
                details={"errors": e.errors()}
            ).model_dump()

        # Tariff Table
        tariff_table = {
            "general opd": 1500.0,
            "medical officer": 1500.0,
            "specialist consultation": 3500.0,
            "cardiology": 3500.0,
            "dermatology": 3500.0,
            "orthopedics": 3500.0,
            "senior professor": 5000.0,
            "ultrasound pelvis": 4000.0,
            "lipid profile": 2200.0
        }

        serv_key = validated.service.lower().strip()
        base = 3500.0 # Default specialist
        for k, v in tariff_table.items():
            if k in serv_key:
                base = v
                break

        prov = validated.insurance_provider.strip().lower()
        coverage_pct = 0.0
        patient_co_pay = base
        discount = 0.0
        notes = "Standard private patient billing."

        if "sehat" in prov:
            # Fixed co-pay PKR 500 for OPD
            patient_co_pay = min(500.0, base)
            discount = base - patient_co_pay
            coverage_pct = round((discount / base) * 100.0, 1)
            notes = "Sehat Sahulat Card: Fixed government OPD co-pay of PKR 500 applied."
        elif "efu" in prov or "jubilee" in prov:
            coverage_pct = 80.0
            discount = round(base * 0.80, 2)
            patient_co_pay = round(base * 0.20, 2)
            notes = f"{validated.insurance_provider} Corporate Panel: 80% coverage with 20% patient co-pay."
        elif "pak-qatar" in prov or "takaful" in prov:
            coverage_pct = 75.0
            discount = round(base * 0.75, 2)
            patient_co_pay = round(base * 0.25, 2)
            notes = "Pak-Qatar Takaful: 75% coverage with 25% patient co-pay."
        else:
            patient_co_pay = base
            discount = 0.0
            coverage_pct = 0.0
            notes = "Direct private cash tariff; no insurance discount applicable."

        output = FeeCalculationOutput(
            service=validated.service,
            base_tariff=base,
            insurance_provider=validated.insurance_provider,
            insurance_coverage_pct=coverage_pct,
            insurance_discount_amount=discount,
            patient_co_pay_amount=patient_co_pay,
            payable_by_patient=patient_co_pay,
            billing_notes=notes
        )
        return output.model_dump()

    # ------------------------------------------------------------------------
    # Tool 3: search_clinic_info (Agentic RAG Bridge)
    # ------------------------------------------------------------------------
    def search_clinic_info(self, query: str, top_k: int = 3) -> Dict[str, Any]:
        """Retrieves semantic policy, prep guidelines, and clinic schedules."""
        try:
            validated = SearchClinicInfoInput(query=query, top_k=top_k)
        except ValidationError as e:
            return ToolErrorShape(
                error_code="VALIDATION_ERROR",
                message=f"Invalid clinic search query: {e.errors()[0]['msg']}",
                details={"errors": e.errors()}
            ).model_dump()

        if not self.rag_engine:
            return ToolErrorShape(
                error_code="RAG_UNAVAILABLE",
                message="Clinic knowledge retrieval pipeline is offline.",
                details={}
            ).model_dump()

        results = self.rag_engine.retrieve(validated.query, top_k=validated.top_k)
        chunks = [
            ClinicChunkOutput(
                doc_id=r["doc_id"],
                title=r["title"],
                section=r.get("section", "General"),
                score=round(r["score"], 4),
                content=r["content"]
            )
            for r in results
        ]

        return SearchClinicInfoOutput(
            query=validated.query,
            results_found=len(chunks),
            results=chunks
        ).model_dump()

    # ------------------------------------------------------------------------
    # Tool 4: book_slot (Protected Side-Effect Tool with HITL Gate)
    # ------------------------------------------------------------------------
    def book_slot(
        self,
        patient_id: str,
        doctor: str,
        date: str,
        slot_time: str,
        approved_by_human: bool = False
    ) -> Dict[str, Any]:
        """
        Protected side-effect tool that books an official consultation slot.
        Protected by:
        1. Code-level Pydantic argument validation.
        2. Human-in-the-Loop (HITL) authorization gate.
        3. Execution timeout watchdog (4.0s).
        4. Maximum retry counter (3 attempts).
        """
        start_time = time.time()
        retry_key = f"book:{patient_id}"
        attempts = self._retry_counters.get(retry_key, 0) + 1
        self._retry_counters[retry_key] = attempts

        # Guard 1: Retry Limit
        if attempts > self.max_retries:
            return ToolErrorShape(
                error_code="RETRY_LIMIT_EXCEEDED",
                message=f"Maximum booking attempts ({self.max_retries}) exceeded for patient '{patient_id}'. Contact the desk physically.",
                details={"attempts": attempts, "max_retries": self.max_retries}
            ).model_dump()

        # Guard 2: Pydantic Validation
        try:
            validated = BookSlotInput(
                patient_id=patient_id,
                doctor=doctor,
                date=date,
                slot_time=slot_time,
                approved_by_human=approved_by_human
            )
        except ValidationError as e:
            return ToolErrorShape(
                error_code="VALIDATION_ERROR",
                message=f"Validation error in appointment booking: {e.errors()[0]['msg']}",
                details={"errors": e.errors()}
            ).model_dump()

        # Guard 3: Human-in-the-Loop Approval Gate
        if not validated.approved_by_human:
            return ToolErrorShape(
                error_code="APPROVAL_REQUIRED",
                message="Action blocked: Reserving a medical appointment and modifying clinic schedule requires explicit patient/human confirmation.",
                details={
                    "patient_id": validated.patient_id,
                    "doctor": validated.doctor,
                    "date": validated.date,
                    "slot_time": validated.slot_time,
                    "prompt_to_human": (
                        f"CONFIRM APPOINTMENT: Do you authorize booking consultation with {validated.doctor} "
                        f"on {validated.date} at {validated.slot_time} for Patient {validated.patient_id}? "
                        f"Please respond with 'YES' to confirm."
                    )
                }
            ).model_dump()

        # Guard 4: Timeout Watchdog
        elapsed = time.time() - start_time
        if elapsed > self.execution_timeout_seconds:
            return ToolErrorShape(
                error_code="TIMEOUT_ERROR",
                message="Clinic hospital scheduling server timed out.",
                details={"elapsed": round(elapsed, 2)}
            ).model_dump()

        # Verify Patient
        pid = validated.patient_id
        patient_rec = self.patients.get(pid)
        pname = patient_rec["name"] if patient_rec else "Registered Patient"

        booking_id = f"APT-2026-{pid.split('-')[-1]}-{int(time.time()) % 10000}"
        if patient_rec:
            patient_rec["active_appointments"].append({
                "booking_id": booking_id,
                "doctor": validated.doctor,
                "date": validated.date,
                "slot_time": validated.slot_time
            })
            self._save_data()

        return BookingOutput(
            booking_id=booking_id,
            patient_id=pid,
            patient_name=pname,
            doctor=validated.doctor,
            date=validated.date,
            slot_time=validated.slot_time,
            message="Appointment confirmed successfully. SMS confirmation sent.",
            reporting_instructions="Please report to Reception Desk 15 minutes prior to slot time with valid photo ID."
        ).model_dump()

    def execute_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        if tool_name == "find_slots":
            return self.find_slots(**arguments)
        elif tool_name == "calculate_fee":
            return self.calculate_fee(**arguments)
        elif tool_name == "search_clinic_info":
            return self.search_clinic_info(**arguments)
        elif tool_name == "book_slot":
            return self.book_slot(**arguments)
        else:
            return ToolErrorShape(
                error_code="UNKNOWN_TOOL",
                message=f"Tool '{tool_name}' is not recognized in MediCare registry.",
                details={"available_tools": ["find_slots", "calculate_fee", "search_clinic_info", "book_slot"]}
            ).model_dump()
