# Motor de Inferencia RAG con LangChain, Prefect y MLflow (Pre-entrega 5)

**Alumno:** Alberto Gatti  
**Materia:** AI Automation para Data Scientist  

## Descripción del Proyecto
Este proyecto implementa un **Motor de Inferencia Base** basado en arquitectura **RAG (Retrieval Augmented Generation)** que razona sobre los datos financieros de criptoactivos generados en etapas anteriores del pipeline.

El flujo completo está orquestado con **Prefect**, indexado localmente mediante **ChromaDB** y monitoreado de extremo a extremo con **MLflow**, garantizando salidas estructuradas en formato **JSON** validadas mediante **Pydantic**.

---

## Arquitectura y Componentes
* **Ingesta y Fragmentación (Chunking):** Carga el dataset `data/crypto_market_*.csv`, transforma cada registro en una ficha semántica y lo fragmenta con `RecursiveCharacterTextSplitter` (`chunk_size=300`, `chunk_overlap=30`).
* **Embeddings y Vector Store:** Utiliza `sentence-transformers/all-MiniLM-L6-v2` y almacena los vectores de forma persistente en `./chroma_db` para evitar reprocesamientos innecesarios.
* **Motor Generativo (LLM):** Ejecuta localmente `Qwen/Qwen2.5-0.5B-Instruct` mediante `HuggingFacePipeline` con generación determinista (`do_sample=False`) y reglas estrictas en el prompt para evitar alucinaciones.
* **Salida Estructurada:** Implementa `PydanticOutputParser` (`AnalisisCriptoResponse`) para asegurar respuestas en JSON válido.
* **Orquestación y Trazabilidad:** Envuelve todo el proceso en un `@flow` de **Prefect** y registra parámetros (`chunk_size`, `model_name`, `retrieval_k`), métricas y artefactos en **MLflow**.

---

## Estructura del Repositorio
```text
preentrega_5_langchain/
├── data/                                          # Datasets generados por el pipeline de ingesta
├── outputs/                                       # Salida JSON estructurada de inferencia
├── src/                                           # Módulos base de ingesta y procesamiento
├── motor_inferencia_rag.py                        # Pipeline principal RAG (LangChain + Prefect + MLflow)
├── generar_pdf_entregable.py                      # Script generador del reporte técnico PDF
├── checkpoint_langchain_motor_Alberto_Gatti.pdf   # Reporte técnico entregable
├── requirements.txt                               # Dependencias del proyecto
└── .env.example                                   # Plantilla de variables de entorno
```

---

## Instalación y Ejecución

### 1. Crear y activar el entorno virtual
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Iniciar la interfaz de MLflow (Terminal 1)
```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

### 3. Ejecutar el Motor de Inferencia RAG (Terminal 2)
```powershell
python motor_inferencia_rag.py
```
El resultado estructurado se guardará en `outputs/resultado_inferencia.json` y quedará registrado como artefacto en `http://localhost:5000`.
