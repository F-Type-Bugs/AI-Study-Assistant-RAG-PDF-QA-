# 📘 AI Study Assistant (RAG PDF QA)

An AI-powered web app that allows users to upload PDFs and ask questions based on the content.

Built using:
- Streamlit (UI)
- Sentence Transformers (semantic search)
- Hugging Face Transformers (question answering)

---

## 🚀 Features

- 📄 Upload any PDF
- 🔍 Semantic search to find relevant content
- 🤖 AI extracts precise answers from context
- ⚡ Fast and lightweight model
- 🎯 Confidence score for answers

---

## 🧠 How It Works

1. Extract text from PDF
2. Clean and split into chunks
3. Convert chunks into embeddings
4. Retrieve most relevant chunks
5. Pass context to QA model
6. Return answer + confidence score

---

## 🛠️ Tech Stack

- Python
- Streamlit
- Sentence Transformers (`all-MiniLM-L6-v2`)
- Hugging Face Transformers (`deepset/tinyroberta-squad2`)
- NumPy

---

## 📦 Installation

Download the repo:

Enjoy!

## Install dependencies:
pip install -r requirements.txt

## Run the app:

streamlit run app.py

📷 Screenshots

![App Screenshot](image.png)

# 🎯 Use Cases
- Students studying PDFs
- Research paper analysis
- Notes revision
- Quick document Q&A

## 🚧 Future Improvements
- Chat history (multi-turn Q&A)
- Highlight answers in PDF
- OCR for scanned PDFs
- Deploy on Streamlit Cloud

## 👨‍💻 Author

# Farhan Tanvir

GitHub: https://github.com/F-Type-Bugs

LinkedIn: https://www.linkedin.com/in/farhan-tanvir-rafi/

⭐ If you like this project,
Give it a star ⭐ on GitHub!---
