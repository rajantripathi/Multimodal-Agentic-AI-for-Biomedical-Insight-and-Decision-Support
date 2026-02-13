from __future__ import annotations

from pathlib import Path

from schemas.inputs import CaseInput


def load_case_from_directory(case_dir: str) -> CaseInput:
    base = Path(case_dir)
    case_id = base.name

    question = (base / "question.txt").read_text(encoding="utf-8").strip() if (base / "question.txt").exists() else ""
    clinical_text = (
        (base / "clinical_note.txt").read_text(encoding="utf-8").strip() if (base / "clinical_note.txt").exists() else None
    )

    image_path = str(base / "image.jpg") if (base / "image.jpg").exists() else None
    genomics_path = str(base / "genomics.csv") if (base / "genomics.csv").exists() else None

    return CaseInput(
        case_id=case_id,
        question=question,
        image_path=image_path,
        clinical_text=clinical_text,
        genomics_path=genomics_path,
        metadata={"case_dir": str(base)},
    )
