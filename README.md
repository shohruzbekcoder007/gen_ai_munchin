# RAG (Retrieval-Augmented Generation) Chat System

## Loyiha haqida

Bu loyiha RAG (Retrieval-Augmented Generation) arxitekturasini qo'llagan interaktiv chat tizimi. RAG - bu katta til modellarini (LLM) ma'lumotlar bazasi bilan birlashtirgan texnologiya bo'lib, aniqroq va kontekstga asoslangan javoblar berish imkonini beradi.

## Asosiy Xususiyatlar

- 💬 **Interactive Chat Interface** - Streamlit asosida chiroyli web UI
- 📄 **Multi-format Support** - PDF, TXT, HTML hujjatlarni yuklash
- 🔍 **Smart Search** - Vector-based similarity search
- 📚 **Source Attribution** - Javoblar bilan birga manbalar
- 🎯 **Context-Aware** - Kontekstga asoslangan aniq javoblar
- ⚡ **Real-time Processing** - Tezkor hujjat yuklash va qidiruv

## RAG Arxitekturasi

```
┌─────────────────────────────────────────┐
│          RAG CHAT PIPELINE              │
├─────────────────────────────────────────┤
│                                         │
│  1. 📤 UPLOAD                           │
│      └─ PDF/TXT/HTML hujjat            │
│                                         │
│  2. 📝 EXTRACT                          │
│      └─ Matn ekstract                  │
│                                         │
│  3. ✂️  CHUNK                            │
│      └─ 1000 tokens, 200 overlap       │
│                                         │
│  4. 🧮 EMBED                            │
│      └─ OpenAI Ada-002 (1536-dim)      │
│                                         │
│  5. 💾 STORE                            │
│      └─ ChromaDB Vector Store          │
│                                         │
│  6. 💬 USER QUERY                       │
│      └─ Chat savol                     │
│                                         │
│  7. 🔍 RETRIEVE                         │
│      └─ Top-K similarity search        │
│                                         │
│  8. 🤖 GENERATE                         │
│      └─ GPT + Context → Answer         │
│                                         │
│  9. ✅ RESPONSE                         │
│      └─ Javob + Manbalar              │
│                                         │
└─────────────────────────────────────────┘
```

## Loyiha Tuzilishi

```
gen_ai_munchin/
├── chat.py              # 💬 Streamlit Chat UI
├── main.py              # 🎯 RAG asosiy logika
├── server.py            # 🌐 FastAPI REST API
├── config.py            # ⚙️  Konfiguratsiya
├── utils.py             # 🛠️  Yordamchi funksiyalar
├── requirements.txt     # 📦 Python kutubxonalar
├── .env.example         # 📝 Environment namunasi
├── README.md            # 📖 Hujjatlar
│
├── chroma_db/          # 💾 Vector database
├── data/
│   ├── documents/      # 📄 Hujjatlar
│   └── uploads/        # 📤 Yuklangan fayllar
└── logs/               # 📋 Log fayllar
```

## O'rnatish

### 1. Virtual environment yaratish
```bash
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/Mac
```

### 2. Kutubxonalarni o'rnatish
```bash
pip install -r requirements.txt
```

### 3. Environment sozlash
`.env` fayl yarating:
```bash
# Windows
copy .env.example .env

# Linux/Mac
cp .env.example .env
```

`.env` faylni oching va API kalitingizni qo'shing:
```env
OPENAI_API_KEY=sk-your-actual-api-key-here
OPENAI_MODEL=gpt-3.5-turbo
EMBEDDING_MODEL=text-embedding-ada-002
```

## Ishlatish

### 1️⃣ Chat Interface (Tavsiya etiladi!)

```bash
streamlit run chat.py
```

Brauzerda avtomatik ochiladi: `http://localhost:8501`

**Xususiyatlar:**
- 💬 Interaktiv chat
- 📤 Drag-and-drop fayl yuklash
- 📊 Real-time statistika
- 📚 Manba hujjatlarni ko'rish
- 🎨 Chiroyli UI/UX

### 2️⃣ CLI Mode (Terminal)

```bash
python main.py
```

**Komandalar:**
```
load data/document.pdf    # Hujjat yuklash
query What is RAG?        # Savol berish
search machine learning   # Qidiruv
stats                     # Statistika
clear                     # Collection tozalash
exit                      # Chiqish
```

### 3️⃣ REST API Server

```bash
python server.py
```

API Docs: `http://localhost:8000/docs`

**Endpoints:**
- `POST /upload` - Hujjat yuklash
- `POST /query` - Savol berish
- `POST /search` - Qidiruv
- `GET /stats` - Statistika
- `DELETE /collection` - Tozalash

## Chat Interfeysi Qo'llanma

### Hujjat Yuklash:
1. Sidebar'da "Upload Document" bo'limini toping
2. PDF, TXT yoki HTML faylni tanlang
3. Fayl avtomatik yuklangan va qayta ishlanadi
4. Statistikada yangi hujjat ko'rinadi

### Savol Berish:
1. Pastdagi chat input'ga savolingizni yozing
2. Enter bosing
3. AI kontekst asosida javob beradi
4. Manba hujjatlar pastda ko'rsatiladi

### Sozlamalar:
- **Number of sources**: Nechta manba ko'rsatilsin (1-10)
- **Show sources**: Manbalarni ko'rsatish/yashirish
- **Clear Chat**: Chat tarixini tozalash
- **Clear All Documents**: Barcha hujjatlarni o'chirish

## API Qo'llanma

### Hujjat yuklash
```bash
curl -X POST "http://localhost:8000/upload" \
  -F "file=@document.pdf"
```

### Savol berish
```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is RAG?",
    "top_k": 3,
    "return_sources": true
  }'
```

### Python orqali
```python
import requests

# Hujjat yuklash
with open("document.pdf", "rb") as f:
    response = requests.post(
        "http://localhost:8000/upload",
        files={"file": f}
    )
print(response.json())

# Savol berish
response = requests.post(
    "http://localhost:8000/query",
    json={
        "question": "What is RAG?",
        "top_k": 3,
        "return_sources": True
    }
)
print(response.json()["answer"])
```

## Texnik Detallari

### Ishlatiladigan Texnologiyalar

| Component | Technology | Version |
|-----------|-----------|---------|
| Frontend | Streamlit | 1.51.0 |
| Backend API | FastAPI | Latest |
| LLM | OpenAI GPT-3.5/4 | Latest |
| Embeddings | text-embedding-ada-002 | Latest |
| Vector DB | ChromaDB | Latest |
| Framework | LangChain (LCEL) | 1.1.0 |
| PDF Parser | PyPDF | Latest |

### RAG Parameters

```python
CHUNK_SIZE = 1000         # Token per chunk
CHUNK_OVERLAP = 200       # Overlap between chunks
TOP_K = 3                 # Retrieved documents
TEMPERATURE = 0.7         # LLM creativity
EMBEDDING_DIM = 1536      # Vector dimensions
```

### Architecture Details

**1. Document Processing:**
- Multi-format support (PDF, TXT, HTML)
- Smart chunking with semantic boundaries
- Metadata preservation

**2. Embedding:**
- OpenAI Ada-002 model
- 1536-dimensional vectors
- Semantic similarity

**3. Vector Storage:**
- ChromaDB persistent storage
- Fast similarity search
- Scalable indexing

**4. Retrieval:**
- Cosine similarity search
- Top-K selection
- Score-based ranking

**5. Generation:**
- Context-aware prompts
- Source attribution
- Hallucination prevention

## Misollar

### Misol 1: Texnik hujjat bilan ishlash
```
1. Upload: technical_manual.pdf
2. Query: "How do I configure the system?"
3. AI: "Based on the manual, you need to..."
   Sources: Chapter 3, page 45
```

### Misol 2: Tadqiqot maqolalari
```
1. Upload: research_paper.pdf
2. Query: "What methodology was used?"
3. AI: "The researchers used a mixed-method approach..."
   Sources: Methods section, page 8
```

### Misol 3: Bir nechta hujjat
```
1. Upload: doc1.pdf, doc2.pdf, doc3.txt
2. Query: "Compare the approaches in these documents"
3. AI: "Document 1 suggests..., while Document 2..."
   Sources: Multiple documents referenced
```

## Muammolarni Hal Qilish

### OpenAI API xato
```
Error: Invalid API key
Solution:
1. .env faylni tekshiring
2. OPENAI_API_KEY to'g'riligini tasdiqlang
3. API key faol ekanligini tekshiring
```

### ChromaDB xato
```
Error: Collection not found
Solution:
1. chroma_db papkasini o'chiring
2. Qayta hujjat yuklang
```

### Import xatolari
```
Error: ModuleNotFoundError
Solution:
pip install -r requirements.txt
```

### Streamlit ishlamaydi
```
Error: Streamlit command not found
Solution:
pip install streamlit
streamlit run chat.py
```

## Performance Tips

1. **Chunk Size**: Katta hujjatlar uchun chunk size ni oshiring
2. **Top-K**: Aniqlik uchun 3-5, tezlik uchun 1-2
3. **Model**: Tezlik - gpt-3.5-turbo, Sifat - gpt-4
4. **Cache**: Streamlit @st.cache_resource ishlatadi

## Kelajakdagi Rivojlantirish

- [ ] Multi-language support
- [ ] Voice input/output
- [ ] Advanced analytics dashboard
- [ ] Custom model fine-tuning
- [ ] Team collaboration features
- [ ] Cloud deployment
- [ ] Mobile app

## Litsenziya

MIT License

## Muallif

Munich AI Project - RAG Chat System

## Qo'shimcha Resurslar

- [LangChain Documentation](https://python.langchain.com/)
- [OpenAI API Reference](https://platform.openai.com/docs/)
- [ChromaDB Guide](https://docs.trychroma.com/)
- [Streamlit Docs](https://docs.streamlit.io/)

---

**Made with ❤️ using RAG Technology**
