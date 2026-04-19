# TalentMatch AI

<p align="center">
  <img src="img/re1.jpg" alt="TalentMatch AI banner" width="100%">
</p>

<p align="center">
  <strong>An end-to-end Flask application for resume parsing, profile categorization, and job recommendation.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-1f6feb?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Flask-Web_App-111827?style=for-the-badge&logo=flask&logoColor=white" alt="Flask">
  <img src="https://img.shields.io/badge/scikit--learn-ML-f97316?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/spaCy-NLP-0f766e?style=for-the-badge&logo=spacy&logoColor=white" alt="spaCy">
</p>

## Overview

TalentMatch AI is a smart recruitment-assistant project built to automate the early stages of hiring. It reads resumes, extracts useful candidate information, predicts the most relevant resume category, and recommends a matching job role through machine learning models.

This project is a solid GitHub portfolio piece because it combines:

- machine learning for resume classification and recommendation
- NLP-based resume parsing
- a full Flask web interface
- batch resume processing from a folder upload
- structured output recruiters can actually use

## What It Does

- Parses PDF and TXT resumes
- Extracts name, email, phone number, skills, and education keywords
- Categorizes resumes using TF-IDF + Random Forest models
- Recommends likely job roles based on resume content
- Displays results in a searchable and filterable dashboard
- Handles invalid files and large uploads gracefully

## Workflow

1. Upload a folder of resumes from the web interface.
2. Extract raw text from PDF or TXT files.
3. Clean and normalize resume content.
4. Run the text through trained TF-IDF vectorizers and Random Forest classifiers.
5. Parse structured candidate details with regex rules and spaCy NER.
6. Show recruiter-friendly results in a table.

## Tech Stack

- Python
- Flask
- scikit-learn
- spaCy
- PyPDF2
- HTML, CSS, Bootstrap

## Project Structure

```text
working proj/
|-- app.py
|-- README.md
|-- requirements.txt
|-- models/
|   |-- rf_classifier_categorization.pkl
|   |-- rf_classifier_job_recommendation.pkl
|   |-- tfidf_vectorizer_categorization.pkl
|   `-- tfidf_vectorizer_job_recommendation.pkl
|-- templates/
|   |-- resume.html
|   |-- 404.html
|   `-- 500.html
|-- static/
|   `-- css/
|       `-- styles.css
|-- img/
|   `-- project visuals
`-- notebooks and sample assets
```

## Run Locally

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Start the app:

```bash
python app.py
```

Then open:

```text
http://127.0.0.1:5000
```

## GitHub Upload Notes

- `jobs_dataset_with_features.csv` is very large and should not be pushed to GitHub.
- sample resumes and local PDFs are ignored by default to avoid uploading personal or bulky files.
- trained model files are kept in the repo because the app depends on them at runtime.

## Why This Project Stands Out

- Solves a real hiring workflow problem instead of being a toy classifier
- Mixes ML inference, NLP extraction, and web development in one project
- Shows both data-science thinking and product implementation
- Easy to demo during placements, interviews, and portfolio reviews

## Future Improvements

- add DOCX resume support
- export processed results as downloadable CSV from the UI
- store recruiter sessions and upload history
- deploy on Render or Hugging Face Spaces
- improve parsing accuracy with skill taxonomies and custom NER

## Suggested GitHub Repo Title

`talentmatch-ai-resume-screening`

## Suggested One-Line Description

`Flask + NLP + Machine Learning project for resume parsing, categorization, and job recommendation.`
