# CareerMatch AI

CareerMatch AI is an explainable NLP application that compares a resume with a
job description. It produces an overall match score, measures language and skill
alignment, identifies missing skills, and suggests concrete improvements.

## Highlights

- Lightweight TF-IDF and cosine-similarity implementation
- Explainable skill extraction and gap analysis
- Weighted scoring for semantic similarity and required-skill coverage
- Interactive Streamlit interface
- Local processing with no paid API or uploaded resume data
- Unit tests for matching behavior

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Test

```bash
python3 -m unittest -v
```

## Tech stack

Python, natural language processing, TF-IDF, cosine similarity, Streamlit, and
unit testing.
