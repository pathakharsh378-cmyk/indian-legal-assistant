"""
statute_reference.py
======================
Static lookup table mapping a predicted legal category to relevant
BNS / BNSS / BSA sections and Constitution articles.

WHY THIS IS A LOOKUP TABLE, NOT A MODEL
-----------------------------------------
Statutory section numbers are FACTS, not predictions. A model should never
"guess" what Section 103 of the BNS says — that risks hallucination in a
legal-information context, which is exactly what we must avoid (see the
disclaimer in Config). Instead: the ML model only predicts the CATEGORY
(a task it's actually good at), and this static, human-curated table
supplies the factual statutory references for that category.

IMPORTANT: The section numbers below are illustrative placeholders for
project-structure purposes. Before presenting this publicly, verify every
section number against the official BNS/BNSS/BSA text published by the
Ministry of Law and Justice / India Code (https://www.indiacode.nic.in).
Getting a legal citation wrong is worse than showing nothing.
"""

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass(frozen=True)
class StatuteInfo:
    """Structured statutory references for a single legal category."""
    bns_sections: List[str] = field(default_factory=list)
    bnss_sections: List[str] = field(default_factory=list)
    bsa_sections: List[str] = field(default_factory=list)
    constitution_articles: List[str] = field(default_factory=list)
    plain_explanation: str = ""


# NOTE: Verify all section numbers against official India Code text before
# any public/production use. Placeholders marked for you to confirm.
STATUTE_REFERENCE: Dict[str, StatuteInfo] = {
    "Theft": StatuteInfo(
        bns_sections=["Section 303 (Theft)", "Section 305 (Theft in a dwelling house)"],
        bnss_sections=["Section 173 (Registration of FIR)"],
        bsa_sections=["Section 25 (Confessions), Section 27 (Facts discovered via disclosure)"],
        constitution_articles=["Article 21 (Right to life and personal liberty, incl. property enjoyment)"],
        plain_explanation=(
            "Theft means dishonestly taking someone else's movable property "
            "without their consent, without any intention to claim a right "
            "over it. You should file an FIR at the nearest police station."
        ),
    ),
    "Cheating and Fraud": StatuteInfo(
        bns_sections=["Section 316 (Criminal breach of trust)", "Section 318 (Cheating)"],
        bnss_sections=["Section 173 (Registration of FIR)"],
        bsa_sections=["Section 61 (Documentary evidence)"],
        constitution_articles=["Article 300A (Right to property)"],
        plain_explanation=(
            "Cheating involves deceiving someone to dishonestly gain "
            "property or an advantage. Keep all written communication, "
            "payment receipts, and agreements as evidence."
        ),
    ),
    "Cybercrime": StatuteInfo(
        bns_sections=["Section 336 (Forgery)", "Section 318 (Cheating, if financial fraud online)"],
        bnss_sections=["Section 173 (Registration of FIR)"],
        bsa_sections=["Section 63 (Admissibility of electronic records)"],
        constitution_articles=["Article 21 (Right to privacy, as read into Article 21)"],
        plain_explanation=(
            "Cybercrime covers offenses committed using computers or the "
            "internet — hacking, online fraud, harassment, etc. You can "
            "also file a complaint on cybercrime.gov.in in addition to an FIR."
        ),
    ),
    "Matrimonial Dispute": StatuteInfo(
        bns_sections=["Section 85 (Cruelty by husband or relatives)", "Section 80 (Bigamy)"],
        bnss_sections=["Section 175 (Police officer's power to investigate)"],
        bsa_sections=["Section 24 (Relevancy of facts forming part of same transaction)"],
        constitution_articles=["Article 15 (Prohibition of discrimination)", "Article 21"],
        plain_explanation=(
            "Matrimonial disputes cover cruelty, dowry harassment, divorce, "
            "and maintenance matters. These are often handled via both "
            "criminal complaints and family court proceedings."
        ),
    ),
    "Assault": StatuteInfo(
        bns_sections=["Section 115 (Voluntarily causing hurt)", "Section 131 (Assault)"],
        bnss_sections=["Section 173 (Registration of FIR)"],
        bsa_sections=["Section 39 (Medical evidence relevancy)"],
        constitution_articles=["Article 21"],
        plain_explanation=(
            "Assault covers causing hurt or using criminal force against a "
            "person. Get a medical examination promptly, as medical "
            "evidence strongly supports such complaints."
        ),
    ),
    "Property Dispute": StatuteInfo(
        bns_sections=["Section 329 (Criminal trespass)", "Section 324 (Mischief)"],
        bnss_sections=["Section 173 (Registration of FIR, for criminal trespass)"],
        bsa_sections=["Section 61 (Documentary evidence, e.g. title deeds)"],
        constitution_articles=["Article 300A (Right to property)"],
        plain_explanation=(
            "Property disputes may be civil (ownership, boundary, tenancy) "
            "or criminal (trespass, illegal occupation). Civil disputes "
            "generally go to civil court, not the police, unless there is "
            "trespass or violence involved."
        ),
    ),
    "Employment Dispute": StatuteInfo(
        bns_sections=[],
        bnss_sections=[],
        bsa_sections=[],
        constitution_articles=["Article 21", "Article 23 (Prohibition of forced labour)"],
        plain_explanation=(
            "Employment disputes (unpaid wages, wrongful termination, "
            "workplace harassment) are usually handled under labour law "
            "statutes and the POSH Act, not the BNS. Consider approaching "
            "the labour commissioner or an Internal Complaints Committee."
        ),
    ),
    "Motor Vehicle Accident": StatuteInfo(
        bns_sections=["Section 106 (Causing death by negligence)"],
        bnss_sections=["Section 173 (Registration of FIR)"],
        bsa_sections=["Section 39 (Medical/forensic evidence relevancy)"],
        constitution_articles=["Article 21"],
        plain_explanation=(
            "Motor vehicle accidents may involve both a criminal complaint "
            "(under BNS, for rash/negligent driving) and a separate "
            "compensation claim before the Motor Accident Claims Tribunal "
            "under the Motor Vehicles Act."
        ),
    ),
    "Public Order / Miscellaneous": StatuteInfo(
        bns_sections=[],
        bnss_sections=["Section 173 (Registration of FIR)"],
        bsa_sections=[],
        constitution_articles=["Article 21"],
        plain_explanation=(
            "This category did not map clearly to a specific offense type. "
            "Please describe your situation with more detail, or consult a "
            "lawyer directly for an accurate assessment."
        ),
    ),
}


def get_statute_info(category: str) -> StatuteInfo:
    """
    Look up statutory references for a predicted category.

    Falls back to the 'Public Order / Miscellaneous' entry if the category
    isn't in the table, so the API never crashes on an unseen label.
    """
    return STATUTE_REFERENCE.get(
        category, STATUTE_REFERENCE["Public Order / Miscellaneous"]
    )
