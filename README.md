---
title: DocuMind AI
emoji: 🧠
colorFrom: blue
colorTo: purple
sdk: streamlit
sdk_version: 1.45.0
app_file: streamlit_app.py
pinned: false
---

# DocuMind AI — Document Assistant

RAG-система для работы с документами. Загружай PDF и задавай вопросы на естественном языке.

## Возможности

- Загрузка и индексация PDF документов
- Семантический поиск по содержимому
- Генерация ответов с указанием источников (документ, страница)
- История диалога в рамках сессии

## Технологии

- **RAG Pipeline**: LangChain Text Splitters, Jina Embeddings v3, ChromaDB
- **LLM**: OpenRouter API
- **UI**: Streamlit
- **Vector Search**: Chroma (cosine similarity)

## Архитектура

```
PDF → DocumentLoader → TextSplitter → EmbeddingService → ChromaDB
Query → EmbeddingService → ChromaDB search → LLM → Answer
```

## Локальный запуск

```bash
git clone https://github.com/username/documind-ai
cd documind-ai
pip install -r requirements.txt
cp .env.example .env  # добавь API ключи
streamlit run streamlit_app.py
```

## Переменные окружения

```
OPENROUTER_API_KEY=your_key
JINA_API_KEY=your_key
```