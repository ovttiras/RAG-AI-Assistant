"""
Streamlit приложение для RAG бота
"""
import streamlit as st
import os
from pathlib import Path
from pdf_processor import PDFProcessor
from vector_store import VectorStore
from rag_system import RAGSystem
import httpx


# Настройки страницы
st.set_page_config(
    page_title="RAG AI Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Константы
VECTOR_STORE_PATH = "vector_store"
PDF_DIRECTORY = "pdf_documents"
OLLAMA_MODEL = "llama3.2:3b"

# Создаем директории если их нет
os.makedirs(VECTOR_STORE_PATH, exist_ok=True)
os.makedirs(PDF_DIRECTORY, exist_ok=True)


@st.cache_resource
def initialize_components():
    """Инициализация компонентов RAG системы"""
    try:
        vector_store = VectorStore(store_path=VECTOR_STORE_PATH)
        rag_system = RAGSystem(vector_store, model_name=OLLAMA_MODEL)
        pdf_processor = PDFProcessor()
        return vector_store, rag_system, pdf_processor, None
    except ConnectionError as e:
        return None, None, PDFProcessor(), str(e)
    except Exception as e:
        return None, None, PDFProcessor(), f"Ошибка инициализации: {e}"


def check_ollama_connection():
    """Проверка подключения к Ollama"""
    try:
        response = httpx.get("http://localhost:11434/api/tags", timeout=2.0)
        return response.status_code == 200
    except:
        return False


def main():
    """Главная функция приложения"""
    
    # Инициализация компонентов
    vector_store, rag_system, pdf_processor, init_error = initialize_components()
    
    # Заголовок
    st.title("🤖 RAG AI Assistant")
    st.markdown("---")
    
    # Боковая панель
    with st.sidebar:
        st.header("⚙️ Настройки")
        
        # Проверка Ollama
        ollama_status = check_ollama_connection()
        if ollama_status:
            st.success("✅ Ollama подключен")
        else:
            st.error("❌ Ollama не подключен")
            st.info("Убедитесь, что Ollama запущен: `ollama serve`")
        
        st.markdown("---")
        
        # Статистика хранилища
        st.subheader("📊 Статистика")
        if vector_store:
            stats = vector_store.get_stats()
            st.metric("Документов в базе", stats['total_documents'])
            st.caption(f"Модель: {stats['embedding_model']}")
        else:
            st.info("Хранилище не инициализировано")
        
        st.markdown("---")
        
        # Управление хранилищем
        st.subheader("🔧 Управление")
        
        if st.button("🔄 Переиндексировать документы", use_container_width=True):
            if vector_store:
                with st.spinner("Индексация документов..."):
                    try:
                        # Очищаем старое хранилище
                        vector_store.clear()
                        st.cache_resource.clear()
                        
                        # Обрабатываем PDF из директории
                        pdf_files = list(Path(PDF_DIRECTORY).glob("*.pdf"))
                        if pdf_files:
                            all_chunks = []
                            for pdf_file in pdf_files:
                                chunks = pdf_processor.process_pdf(str(pdf_file))
                                all_chunks.extend(chunks)
                            
                            vector_store.add_documents(all_chunks)
                            vector_store.save()
                            st.success(f"Индексировано {len(all_chunks)} чанков из {len(pdf_files)} файлов")
                            st.rerun()
                        else:
                            st.warning("PDF файлы не найдены в директории")
                    except Exception as e:
                        st.error(f"Ошибка при индексации: {e}")
            else:
                st.error("Векторное хранилище не инициализировано")
        
        if st.button("🗑️ Очистить хранилище", use_container_width=True):
            if vector_store:
                vector_store.clear()
                st.cache_resource.clear()
                st.success("Хранилище очищено")
                st.rerun()
    
    # Основная область
    tab1, tab2 = st.tabs(["💬 Чат", "📄 Загрузка документов"])
    
    with tab1:
        # Проверка инициализации
        if init_error:
            st.error(f"Ошибка инициализации: {init_error}")
            st.info("Проверьте, что Ollama запущен и модель установлена")
        elif not rag_system:
            st.warning("RAG система не инициализирована")
        elif not vector_store or vector_store.get_stats()['total_documents'] == 0:
            st.warning("⚠️ Документы не проиндексированы")
            st.info("Загрузите PDF документы во вкладке 'Загрузка документов' и выполните индексацию")
        else:
            # История чата
            if "messages" not in st.session_state:
                st.session_state.messages = []
            
            # Отображение истории
            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
                    if "sources" in message and message["sources"]:
                        with st.expander("📚 Источники"):
                            for source in message["sources"]:
                                st.text(Path(source).name if isinstance(source, str) else source)
            
            # Поле ввода
            if prompt := st.chat_input("Задайте вопрос о документах..."):
                # Добавляем вопрос пользователя
                st.session_state.messages.append({"role": "user", "content": prompt})
                with st.chat_message("user"):
                    st.markdown(prompt)
                
                # Генерируем ответ
                with st.chat_message("assistant"):
                    with st.spinner("Поиск информации и генерация ответа..."):
                        try:
                            result = rag_system.query(prompt)
                            answer = result['answer']
                            sources = result.get('sources', [])
                            
                            st.markdown(answer)
                            
                            if sources:
                                with st.expander("📚 Источники"):
                                    for source in sources:
                                        source_name = Path(source).name if isinstance(source, str) else str(source)
                                        st.text(f"• {source_name}")
                            
                            # Сохраняем ответ в историю
                            st.session_state.messages.append({
                                "role": "assistant",
                                "content": answer,
                                "sources": sources
                            })
                        except Exception as e:
                            error_msg = f"Ошибка: {e}"
                            st.error(error_msg)
                            st.session_state.messages.append({
                                "role": "assistant",
                                "content": error_msg
                            })
    
    with tab2:
        st.header("📄 Загрузка PDF документов")
        
        # Загрузка файлов
        uploaded_files = st.file_uploader(
            "Выберите PDF файлы для загрузки",
            type=['pdf'],
            accept_multiple_files=True
        )
        
        if uploaded_files:
            st.info(f"Выбрано файлов: {len(uploaded_files)}")
            
            if st.button("📤 Загрузить и проиндексировать", type="primary"):
                if not vector_store:
                    st.error("Векторное хранилище не инициализировано")
                else:
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    all_chunks = []
                    total_files = len(uploaded_files)
                    
                    for idx, uploaded_file in enumerate(uploaded_files):
                        status_text.text(f"Обработка: {uploaded_file.name} ({idx + 1}/{total_files})")
                        
                        try:
                            # Сохраняем файл в директорию
                            file_path = os.path.join(PDF_DIRECTORY, uploaded_file.name)
                            with open(file_path, "wb") as f:
                                f.write(uploaded_file.getbuffer())
                            
                            # Обрабатываем PDF
                            chunks = pdf_processor.process_pdf(file_path)
                            all_chunks.extend(chunks)
                            
                            progress_bar.progress((idx + 1) / total_files)
                        except Exception as e:
                            st.error(f"Ошибка при обработке {uploaded_file.name}: {e}")
                    
                    if all_chunks:
                        status_text.text("Добавление в векторное хранилище...")
                        vector_store.add_documents(all_chunks)
                        vector_store.save()
                        st.cache_resource.clear()
                        
                        status_text.empty()
                        progress_bar.empty()
                        st.success(f"✅ Успешно загружено и проиндексировано {len(all_chunks)} чанков из {total_files} файлов")
                        st.rerun()
                    else:
                        st.warning("Не удалось извлечь текст из файлов")
        
        # Список загруженных файлов
        st.markdown("---")
        st.subheader("📋 Загруженные файлы")
        
        pdf_files = list(Path(PDF_DIRECTORY).glob("*.pdf"))
        if pdf_files:
            for pdf_file in pdf_files:
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.text(pdf_file.name)
                with col2:
                    if st.button("🗑️", key=f"delete_{pdf_file.name}", help="Удалить файл"):
                        try:
                            os.remove(pdf_file)
                            st.rerun()
                        except Exception as e:
                            st.error(f"Ошибка при удалении: {e}")
        else:
            st.info("Нет загруженных файлов")


if __name__ == "__main__":
    main()


