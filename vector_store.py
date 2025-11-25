"""
Модуль для работы с векторным хранилищем на основе ChromaDB
"""
import os
from typing import List, Dict, Optional
import chromadb
from chromadb.config import Settings
from langchain_community.embeddings import HuggingFaceEmbeddings


class VectorStore:
    """Класс для работы с векторным хранилищем на основе ChromaDB"""
    
    def __init__(self, embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", 
                 store_path: str = "vector_store"):
        """
        Инициализация векторного хранилища
        
        Args:
            embedding_model: Название модели для embeddings
            store_path: Путь для сохранения векторного хранилища
        """
        self.embedding_model_name = embedding_model
        self.store_path = store_path
        
        # Используем LangChain embeddings вместо sentence-transformers напрямую
        # Это избегает проблем с Keras 3
        self.embedding_model = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={'device': 'cpu'}
        )
        
        # Создаем директорию для хранения
        os.makedirs(store_path, exist_ok=True)
        
        # Инициализируем ChromaDB клиент
        self.client = chromadb.PersistentClient(
            path=store_path,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Получаем или создаем коллекцию
        self.collection = self.client.get_or_create_collection(
            name="documents",
            metadata={"hnsw:space": "cosine"}
        )
    
    def _get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Получение embeddings для текстов
        
        Args:
            texts: Список текстов
            
        Returns:
            Список embeddings
        """
        # Используем LangChain embeddings
        embeddings = self.embedding_model.embed_documents(texts)
        return embeddings
    
    def get_embedding_dimension(self) -> int:
        """Получение размерности embeddings"""
        # Тестовый запрос для определения размерности
        test_embedding = self._get_embeddings(["test"])
        return len(test_embedding[0]) if test_embedding else 384
    
    def add_documents(self, documents: List[Dict[str, str]]):
        """
        Добавление документов в векторное хранилище
        
        Args:
            documents: Список документов с ключами 'text' и 'metadata'
        """
        if not documents:
            return
        
        texts = [doc['text'] for doc in documents]
        embeddings = self._get_embeddings(texts)
        
        # Подготавливаем данные для ChromaDB
        ids = [f"doc_{i}_{hash(text[:50])}" for i, text in enumerate(texts)]
        metadatas = []
        
        for doc in documents:
            metadata = doc.get('metadata', {}).copy()
            # ChromaDB требует, чтобы метаданные были простыми типами
            metadata['source'] = str(metadata.get('source_file', ''))
            metadata['chunk_index'] = metadata.get('chunk_index', 0)
            metadata['total_chunks'] = metadata.get('total_chunks', 0)
            metadatas.append(metadata)
        
        # Добавляем в коллекцию
        self.collection.add(
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
            ids=ids
        )
        
        print(f"Добавлено {len(documents)} документов. Всего в хранилище: {self.collection.count()}")
    
    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Поиск наиболее релевантных документов
        
        Args:
            query: Поисковый запрос
            top_k: Количество возвращаемых результатов
            
        Returns:
            Список словарей с найденными документами и метаданными
        """
        if self.collection.count() == 0:
            return []
        
        # Получаем embedding для запроса
        query_embedding = self._get_embeddings([query])[0]
        
        # Поиск в коллекции
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.collection.count())
        )
        
        # Формируем результат в нужном формате
        output = []
        if results['documents'] and len(results['documents'][0]) > 0:
            for i in range(len(results['documents'][0])):
                output.append({
                    'text': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i] if results['metadatas'] else {},
                    'distance': 1 - results['distances'][0][i] if results['distances'] else 0.0  # Конвертируем cosine distance
                })
        
        return output
    
    def save(self):
        """Сохранение векторного хранилища на диск (ChromaDB сохраняет автоматически)"""
        # ChromaDB автоматически сохраняет данные при использовании PersistentClient
        print(f"Векторное хранилище сохранено в {self.store_path}")
    
    def load(self):
        """Загрузка векторного хранилища с диска (ChromaDB загружает автоматически)"""
        # ChromaDB автоматически загружает данные при использовании PersistentClient
        count = self.collection.count()
        if count > 0:
            print(f"Векторное хранилище загружено. Документов: {count}")
        else:
            print("Векторное хранилище пустое или не найдено.")
    
    def get_stats(self) -> Dict:
        """Получение статистики о хранилище"""
        return {
            'total_documents': self.collection.count(),
            'embedding_model': self.embedding_model_name,
            'dimension': self.get_embedding_dimension()
        }
    
    def clear(self):
        """Очистка векторного хранилища"""
        # Удаляем коллекцию
        self.client.delete_collection(name="documents")
        
        # Создаем новую пустую коллекцию
        self.collection = self.client.get_or_create_collection(
            name="documents",
            metadata={"hnsw:space": "cosine"}
        )
