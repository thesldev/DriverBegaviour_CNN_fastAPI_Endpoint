from typing import Dict


def normalize_output_label(label: str) -> str:
    mapping: Dict[str, str] = {
        "safe_driving": "safe_driving",
        "turning": "turning",
        "talking_phone": "talking_on_phone",
        "texting_phone": "texting_on_phone",
        "other_activities": "other_activities",
    }
    return mapping.get(label, label)