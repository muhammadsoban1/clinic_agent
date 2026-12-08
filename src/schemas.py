"""
Pydantic Schemas for MediCare Clinic Assistant Agent.
Conforms strictly to Section B (Q3, Q4) of Assignment 2.
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


# ============================================================================
# Tool 1: find_slots
# ============================================================================
class FindSlotsInput(BaseModel):
    doctor: str = Field(
        ...,
        description="Name of the physician (e.g., 'Dr. Tariq Niazi', 'Dr. Sarah Qureshi')",
        min_length=3,
        max_length=60
    )
    date: str = Field(
        ...,
        description="Appointment date formatted as YYYY-MM-DD (e.g., 2026-12-01)",
        pattern=r"^\d{4}-\d{2}-\d{2}$"
    )

class DoctorSlotOutput(BaseModel):
    status: str = "success"
    doctor: str
    department: str
    date: str
    available_slots: List[str]
    total_slots_open: int


# ============================================================================
# Tool 2: calculate_fee
# ============================================================================
class CalculateFeeInput(BaseModel):
    service: str = Field(
        ...,
        description="Clinical service or consultation type (e.g. 'General OPD', 'Specialist Consultation', 'Senior Professor', 'Ultrasound Pelvis')",
        min_length=3,
        max_length=80
    )
    insurance_provider: str = Field(
        default="None",
        description="Insurance provider ('EFU', 'Jubilee', 'Sehat Card', 'Pak-Qatar', or 'None')"
    )

class FeeCalculationOutput(BaseModel):
    status: str = "success"
    service: str
    base_tariff: float
    insurance_provider: str
    insurance_coverage_pct: float
    insurance_discount_amount: float
    patient_co_pay_amount: float
    payable_by_patient: float
    billing_notes: str


# ============================================================================
# Tool 3: search_clinic_info (Agentic RAG Bridge)
# ============================================================================
class SearchClinicInfoInput(BaseModel):
    query: str = Field(
        ...,
        description="Search query string regarding clinic policies, prep, or hours",
        min_length=2,
        max_length=300
    )
    top_k: int = Field(
        default=3,
        description="Number of relevant guideline chunks to retrieve",
        ge=1,
        le=10
    )

class ClinicChunkOutput(BaseModel):
    doc_id: str
    title: str
    section: str
    score: float
    content: str

class SearchClinicInfoOutput(BaseModel):
    status: str = "success"
    query: str
    results_found: int
    results: List[ClinicChunkOutput]


# ============================================================================
# Tool 4: book_slot (Side-Effect Tool with Human Approval Protection)
# ============================================================================
class BookSlotInput(BaseModel):
    patient_id: str = Field(
        ...,
        description="Patient Medical Record Number (e.g., MED-2026-101)",
        pattern=r"^MED-(?:\d{4}-\d{3}|\d{3})$"
    )
    doctor: str = Field(
        ...,
        description="Consulting physician name",
        min_length=3,
        max_length=60
    )
    date: str = Field(
        ...,
        description="Appointment date (YYYY-MM-DD)",
        pattern=r"^\d{4}-\d{2}-\d{2}$"
    )
    slot_time: str = Field(
        ...,
        description="Designated consultation time slot (e.g., '10:00 AM')",
        min_length=5,
        max_length=15
    )
    approved_by_human: bool = Field(
        default=False,
        description="Explicit human/patient approval token for appointment booking."
    )

class BookingOutput(BaseModel):
    status: str = "success"
    booking_id: str
    patient_id: str
    patient_name: str
    doctor: str
    date: str
    slot_time: str
    message: str
    reporting_instructions: str


# ============================================================================
# Standardized Tool Error Shape
# ============================================================================
class ToolErrorShape(BaseModel):
    status: str = "error"
    error_code: str
    message: str
    details: Optional[Dict[str, Any]] = None
