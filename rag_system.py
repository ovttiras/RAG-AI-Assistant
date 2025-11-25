"""
RAG система для работы с документами с использованием LangChain
"""
from typing import List, Dict, Optional
from langchain_community.llms import Ollama
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
import httpx


class RAGSystem:
    """RAG система для генерации ответов на основе документов с использованием LangChain"""
    
    def __init__(self, vector_store, ollama_base_url: str = "http://localhost:11434",
                 model_name: str = "llama3.2:3b"):
        """
        Инициализация RAG системы
        
        Args:
            vector_store: Экземпляр VectorStore (ChromaDB)
            ollama_base_url: URL Ollama API
            model_name: Название модели Ollama
        """
        self.vector_store = vector_store
        self.ollama_base_url = ollama_base_url
        self.model_name = model_name
        
        # Проверяем подключение к Ollama
        if not self._check_ollama_connection():
            raise ConnectionError("Ollama сервер недоступен. Убедитесь, что Ollama запущен.")
        
        # Инициализируем LLM через LangChain
        self.llm = Ollama(
            base_url=ollama_base_url,
            model=model_name,
            temperature=0.1
        )
        
        # Создаем LangChain ChromaDB wrapper
        # Используем ту же модель embeddings, что и в vector_store
        self.embeddings = HuggingFaceEmbeddings(
            model_name=vector_store.embedding_model_name
        )
        
        # Создаем LangChain ChromaDB wrapper для поиска документов
        # Передаем существующий клиент ChromaDB
        self.vectorstore_langchain = Chroma(
            client=vector_store.client,
            collection_name="documents",
            embedding_function=self.embeddings
        )
        
        # Создаем промпт
        self.template = """Ты - полезный ассистент, который отвечает на вопросы на основе предоставленных документов.
Используй только информацию из предоставленного контекста. Если в контексте нет ответа на вопрос, 
честно скажи об этом. Отвечай на русском языке, если вопрос задан на русском.

Используй следующую информацию из документов для ответа на вопрос:
{context}

Вопрос: {question}

Ответ:"""
    
    def _check_ollama_connection(self) -> bool:
        """Проверка подключения к Ollama"""
        try:
            response = httpx.get("http://localhost:11434/api/tags", timeout=2.0)
            return response.status_code == 200
        except (httpx.ConnectError, httpx.TimeoutException):
            return False
    
    def query(self, question: str, top_k: int = 5) -> Dict:
        """
        Выполнение запроса к RAG системе
        
        Args:
            question: Вопрос пользователя
            top_k: Количество релевантных документов для поиска
            
        Returns:
            Словарь с ответом и метаданными
        """
        if self.vector_store.collection.count() == 0:
            return {
                'answer': "Извините, не удалось найти релевантную информацию в базе документов.",
                'sources': [],
                'context_used': False
            }
        
        try:
            # Получаем релевантные документы напрямую через vectorstore
            # Это более надежный способ, который работает во всех версиях LangChain
            docs = self.vectorstore_langchain.similarity_search(question, k=top_k)
            
            if not docs:
                return {
                    'answer': "Извините, не удалось найти релевантную информацию в базе документов.",
                    'sources': [],
                    'context_used': False
                }
            
            # Формируем контекст из документов
            context_parts = []
            for doc in docs:
                source = doc.metadata.get('source', 'Неизвестный источник')
                source_name = source.split('\\')[-1] if '\\' in source else source.split('/')[-1]
                context_parts.append(f"[Источник: {source_name}]\n{doc.page_content}")
            
            context = "\n\n---\n\n".join(context_parts)
            
            # Формируем финальный промпт
            prompt = self.template.format(context=context, question=question)
            
            # Генерируем ответ через LLM
            # Поддержка разных версий LangChain
            if hasattr(self.llm, 'invoke'):
                answer = self.llm.invoke(prompt)
            elif hasattr(self.llm, 'predict'):
                answer = self.llm.predict(prompt)
            elif callable(self.llm):
                # Старые версии LangChain - прямой вызов
                answer = self.llm(prompt)
            else:
                raise AttributeError("LLM объект не поддерживает вызов")
            
            # Извлекаем строку из результата, если это объект
            if hasattr(answer, 'content'):
                answer = answer.content
            elif not isinstance(answer, str):
                answer = str(answer)
            
            # Собираем источники из документов
            sources = []
            for doc in docs:
                if hasattr(doc, 'metadata') and 'source' in doc.metadata:
                    source = doc.metadata['source']
                    if source and source not in sources:
                        sources.append(source)
            
            return {
                'answer': answer,
                'sources': sources,
                'context_used': True,
                'num_sources': len(sources)
            }
            
        except Exception as e:
            return {
                'answer': f"Ошибка при генерации ответа: {e}",
                'sources': [],
                'context_used': False,
                'error': str(e)
            }
