"""
Модуль для обработки PDF документов
"""
import os
from typing import List, Dict
import pdfplumber
from pathlib import Path


class PDFProcessor:
    """Класс для обработки PDF документов"""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Инициализация процессора PDF
        
        Args:
            chunk_size: Размер чанка текста в символах
            chunk_overlap: Перекрытие между чанками
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """
        Извлечение текста из PDF файла
        
        Args:
            pdf_path: Путь к PDF файлу
            
        Returns:
            Извлеченный текст
        """
        text = ""
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
        except Exception as e:
            print(f"Ошибка при чтении PDF {pdf_path}: {e}")
        return text
    
    def split_text_into_chunks(self, text: str) -> List[str]:
        """
        Разбиение текста на чанки
        
        Args:
            text: Исходный текст
            
        Returns:
            Список текстовых чанков
        """
        if not text:
            return []
        
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            end = start + self.chunk_size
            if end >= text_length:
                chunks.append(text[start:])
                break
            
            # Пытаемся разбить по предложениям
            chunk = text[start:end]
            last_period = chunk.rfind('.')
            last_newline = chunk.rfind('\n')
            split_point = max(last_period, last_newline)
            
            if split_point > start + self.chunk_size // 2:
                end = start + split_point + 1
                chunk = text[start:end]
            
            chunks.append(chunk.strip())
            start = end - self.chunk_overlap
        
        return chunks
    
    def process_pdf(self, pdf_path: str) -> List[Dict[str, str]]:
        """
        Полная обработка PDF: извлечение текста и разбиение на чанки
        
        Args:
            pdf_path: Путь к PDF файлу
            
        Returns:
            Список словарей с чанками и метаданными
        """
        text = self.extract_text_from_pdf(pdf_path)
        chunks = self.split_text_into_chunks(text)
        
        results = []
        filename = Path(pdf_path).name
        
        for i, chunk in enumerate(chunks):
            results.append({
                'text': chunk,
                'source': filename,
                'chunk_id': i,
                'metadata': {
                    'source_file': pdf_path,
                    'chunk_index': i,
                    'total_chunks': len(chunks)
                }
            })
        
        return results
    
    def process_directory(self, directory_path: str) -> List[Dict[str, str]]:
        """
        Обработка всех PDF файлов в директории
        
        Args:
            directory_path: Путь к директории с PDF файлами
            
        Returns:
            Список всех обработанных чанков из всех PDF
        """
        all_chunks = []
        pdf_files = list(Path(directory_path).glob("*.pdf"))
        
        if not pdf_files:
            print(f"PDF файлы не найдены в директории: {directory_path}")
            return all_chunks
        
        print(f"Найдено {len(pdf_files)} PDF файлов")
        
        for pdf_file in pdf_files:
            print(f"Обработка: {pdf_file.name}")
            chunks = self.process_pdf(str(pdf_file))
            all_chunks.extend(chunks)
            print(f"  Извлечено {len(chunks)} чанков")
        
        return all_chunks
    
    def process_uploaded_file(self, uploaded_file) -> List[Dict[str, str]]:
        """
        Обработка загруженного через Streamlit PDF файла
        
        Args:
            uploaded_file: Streamlit UploadedFile объект
            
        Returns:
            Список словарей с чанками и метаданными
        """
        import tempfile
        
        # Сохраняем временный файл
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name
        
        try:
            # Обрабатываем PDF
            results = self.process_pdf(tmp_path)
            
            # Обновляем метаданные с именем загруженного файла
            for result in results:
                result['source'] = uploaded_file.name
                result['metadata']['source_file'] = uploaded_file.name
            
            return results
        finally:
            # Удаляем временный файл
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)


