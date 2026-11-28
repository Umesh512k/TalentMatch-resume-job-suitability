"""Transparent matching score computation and grounded prediction explanations.

Separates missing information from confirmed mismatches and derives a 0-100
matching index directly from the trained ML model's predicted probabilities.
"""

from __future__ import annotations

from typing import Any, Dict, List


def compute_matching_score(class_probs: Dict[str, float], predicted_label: str) -> int:
    """Compute a 0-100 Matching Index from trained model class probabilities.

    Raw ML index = 100 * (0.0 * P(Unsuitable) + 0.52 * P(Partially Suitable) + 1.0 * P(Suitable)).
    Clamped strictly within the predicted label's consistency band so score and label
    never contradict each other on borderline 3-way probability splits:
      - Suitable: [70, 100]
      - Partially Suitable: [40, 69]
      - Unsuitable: [0, 39]
    """
    p_part = float(class_probs.get("Partially Suitable", 0.0))
    p_suit = float(class_probs.get("Suitable", 0.0))
    raw_index = 100.0 * (0.52 * p_part + 1.0 * p_suit)

    if predicted_label == "Suitable":
        return int(round(max(70.0, min(100.0, raw_index))))
    if predicted_label == "Partially Suitable":
        return int(round(max(40.0, min(69.0, raw_index))))
    return int(round(max(0.0, min(39.0, raw_index))))


def assess_experience(cand_exp: float | None, req_exp: float | None) -> str:
    """Distinguish missing experience info from confirmed experience mismatches."""
    if cand_exp is None and req_exp is None:
        return "Unverified: Neither resume nor job description specifies required years of experience."
    if cand_exp is None and req_exp is not None:
        return (
            f"Missing information: Resume does not state years of experience "
            f"(JD requires {req_exp:g}+ yrs). Treated as unverified rather than a confirmed mismatch."
        )
    if cand_exp is not None and req_exp is None:
        return f"Candidate states {cand_exp:g} yrs experience; job description does not specify a minimum."

    assert cand_exp is not None and req_exp is not None
    if cand_exp >= req_exp:
        return f"Meets requirement ({cand_exp:g} yrs stated vs {req_exp:g}+ yrs required)."
    if cand_exp >= req_exp - 0.5:
        return f"Near requirement ({cand_exp:g} yrs stated vs {req_exp:g}+ yrs required)."
    return f"Below required experience ({cand_exp:g} yrs stated vs {req_exp:g}+ yrs required — confirmed gap)."


def assess_qualification(
    cand_rank: int,
    cand_label: str,
    tech_relevant: bool | None,
    req_rank: int,
    req_label: str,
) -> str:
    """Distinguish unstated education from confirmed qualification mismatches."""
    if cand_rank == -1 and req_rank == -1:
        return "Unverified: Neither resume nor job description specifies formal qualification."
    if cand_rank == -1 and req_rank >= 0:
        return (
            f"Missing information: Qualification not stated in resume "
            f"(JD prefers {req_label}). Treated as unverified rather than a confirmed mismatch."
        )
    if cand_rank >= 0 and req_rank == -1:
        return f"Candidate holds {cand_label}; job description does not specify a formal degree requirement."

    if cand_rank >= req_rank:
        if tech_relevant is False:
            return (
                f"Degree level meets requirement ({cand_label} vs {req_label} required), "
                f"though academic field appears non-technical."
            )
        return f"Meets requirement ({cand_label} vs {req_label} required)."
    return f"Below preferred qualification ({cand_label} vs {req_label} required)."


def build_explanation(
    predicted_label: str,
    matching_score: int,
    class_probs: Dict[str, float],
    signals: Dict[str, Any],
    tfidf_word_cos: float,
    exp_assessment: str,
    qual_assessment: str,
    short_input_warning: str | None = None,
) -> str:
    """Generate a concise, factual explanation grounded only in extracted signals and model output."""
    matched = signals["matched_skills"]
    missing_mand = signals["missing_mandatory_skills"]
    missing_opt = signals["missing_optional_skills"]
    mand_cov = signals["features"]["mandatory_skill_coverage"]

    parts: List[str] = [
        f"Predicted '{predicted_label}' (Matching Index: {matching_score}/100; "
        f"model probabilities — Suitable: {class_probs.get('Suitable', 0.0):.2f}, "
        f"Partially Suitable: {class_probs.get('Partially Suitable', 0.0):.2f}, "
        f"Unsuitable: {class_probs.get('Unsuitable', 0.0):.2f})."
    ]

    if matched:
        parts.append(
            f"Matched {len(matched)} JD skill(s): {', '.join(matched)} "
            f"(mandatory coverage: {mand_cov * 100:.0f}%)."
        )
    else:
        parts.append("No overlapping technical skills were detected between the resume and job description.")

    if missing_mand:
        parts.append(f"Missing mandatory requirement(s): {', '.join(missing_mand)}.")
    if missing_opt:
        parts.append(f"Missing optional/preferred skill(s): {', '.join(missing_opt)}.")

    parts.append(f"Experience: {exp_assessment}")
    parts.append(f"Qualification: {qual_assessment}")
    parts.append(f"Contextual TF-IDF text similarity: {tfidf_word_cos:.2f}.")

    if short_input_warning:
        parts.append(f"Note: {short_input_warning}")

    return " ".join(parts)
