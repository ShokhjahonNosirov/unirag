"""Download the public documents used in the benchmark: python -m unirag.download"""
import requests

from . import config

UPLOADS = "https://vistula.edu.pl/wp-content/uploads"
SOURCES = {
    "study_regulations_2026_en.pdf":
        f"{UPLOADS}/2026/10/Regulamin-studiow-2026_tekst-jedn.-ENG.pdf",
    "diploma_process_2024_en.pdf":
        f"{UPLOADS}/2025/01/7.-31-Zalacznik-do-ZARZADZENIA-9-09-2024-Regulamin-procesu-dyplomowania-w-AFiB-Vistula-2024_ENG-1.pdf",
    "student_benefits_2024_2025_en.pdf":
        f"{UPLOADS}/2025/01/REGULATIONS-ON-STUDENT-BENEFITS-2024-2025.pdf",
    "foreign_languages_centre_en.pdf":
        f"{UPLOADS}/2022/02/studies-in-english-rules-and-regulations-of-the-foreign-languages-centre.pdf",
    "internship_regulations_2023_pl.pdf":
        f"{UPLOADS}/2024/06/AFiB-Regulamin-zawodowych-praktyk-studenckich-Zal.-do-Zarz.-6-08-2023.pdf",
    "financial_aid_2026_2027_en.html":
        "https://vistula.edu.pl/en/candidate/how-to-reduce-tuition-fees",
}


def main() -> None:
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        path = config.RAW_DIR / name
        if path.exists():
            print("already there:", name)
            continue
        response = requests.get(url, timeout=90, headers={"User-Agent": "Mozilla/5.0"})
        response.raise_for_status()
        path.write_bytes(response.content)
        print("downloaded:", name)


if __name__ == "__main__":
    main()
