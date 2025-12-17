import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
# from openai import OpenAI
from typing import List
import os
from ollama import chat
from ollama import ChatResponse


class SimpleRAG:
    def __init__(self, api_key: str = None):
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2')
        # self.client = OpenAI(
        #     api_key=api_key, base_url="https://api.deepseek.com")
        self.documents = []
        self.index = None

    def add_documents(self, documents: List[str]):
        """Добавляем документы в базу знаний"""
        self.documents.extend(documents)
        embeddings = self.encoder.encode(self.documents)
        # Создаём FAISS индекс для быстрого поиска (return number 384 - размер вектора)
        dimension = embeddings.shape[1]
        # Inner Product для косинусного сходства
        self.index = faiss.IndexFlatIP(dimension)
        # Нормализуем эмбеддинги для корректной работы с cosine similarity
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings.astype('float32'))

    def search(self, query: str, k: int = 3) -> List[str]:
        """Ищем наиболее релевантные документы"""
        # Векторизуем запрос
        query_embedding = self.encoder.encode([query])
        faiss.normalize_L2(query_embedding)
        # Выполняем поиск в FAISS
        scores, indices = self.index.search(
            query_embedding.astype('float32'), k)
        # Возвращаем найденные документы
        return [self.documents[idx] for idx in indices[0]]

    def generate_answer(self, query: str, context: List[str]) -> str:
        """Генерируем ответ на основе найденного контекста"""
        # Формируем промпт с контекстом
        context_text = "\n".join(
            [f"Документ {i+1}: {doc}" for i, doc in enumerate(context)]
        )
        prompt = f"""Контекст:
        {context_text}
        Вопрос: {query}
        Ответь на вопрос, используя только информацию из предоставленного контекста.
        Если ответа нет в контексте, так и напиши."""
        # Вызываем OpenAI API
        response: ChatResponse = chat(
            model="deepseek-r1:1.5b",
            messages=[{"role": "user", "content": prompt}],
            options={'raw': True}
        )
        return response.message.content.strip()

    def ask(self, query: str) -> dict:
        """Основная функция: поиск + генерация ответа"""
        # Находим релевантные документы
        relevant_docs = self.search(query)
        # Генерируем ответ
        answer = self.generate_answer(query, relevant_docs)
        return {
            "query": query,
            "answer": answer,
            "sources": relevant_docs
        }


rag = SimpleRAG()
# Добавляем документы в базу знаний
documents = [
    "Python – высокоуровневый язык программирования общего назначения. Создан в 1991 году Гвидован Россумом.",
    "RAG (Retrieval-Augmented Generation) – архитектурный подход, который объединяет поискинформации с генерацией текста.",
    "Векторные базы данных хранят данные в виде высокомерных векторов и позволяют выполнятьсемантический поиск.",
    "FAISS – библиотека для эффективного поиска схожих векторов.",
    "Эмбеддинги – это векторные представления текста, которые кодируют семантическое содержаниев числовой форме."
]
rag.add_documents(documents)
# Задаём вопросы системе
questions = [
    "Кто создал Python?",
    "Что такое RAG?",
    "Как работают векторные базы данных?"
]
for question in questions:
    result = rag.ask(question)
    print(f"Вопрос: {result['query']}")
    print(f"Ответ: {result['answer']}")
    print(f"Источники: {result['sources']}")
    print("-" * 50)
