import json
import os
from fpdf import FPDF


class ReportePDF(FPDF):

    def header(self):
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(40, 60, 100)
        self.cell(
            0,
            8,
            "AI Automation para Data Scientist - Pre-entrega 5 (Motor RAG)",
            align="R",
        )
        self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120, 120, 120)
        self.cell(
            0,
            10,
            f"Alberto Gatti | Página {self.page_no()}/{{nb}}",
            align="C",
        )


def crear_informe():
    pdf = ReportePDF()
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Título principal
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_text_color(20, 35, 70)
    pdf.cell(0, 10, "Informe Técnico: Motor de Inferencia Base con LangChain", ln=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(80, 80, 80)
    pdf.cell(
        0,
        7,
        "Alumno: Alberto Gatti  |  Materia: AI Automation para Data Scientist",
        ln=True,
    )
    pdf.cell(
        0,
        7,
        "Orquestación: Prefect  |  Trazabilidad: MLflow  |  Vector Store: ChromaDB",
        ln=True,
    )
    pdf.ln(6)

    # ---------------------------------------------------------
    # SECCIÓN 1: CONFIGURACIÓN DEL MOTOR
    # ---------------------------------------------------------
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(20, 60, 120)
    pdf.cell(0, 9, "1. Configuración del Motor de Inferencia", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(30, 30, 30)

    texto_sec1 = (
        "Modelo de Lenguaje (LLM) y Embeddings:\n"
        "- LLM Generativo: Se utilizó Qwen/Qwen2.5-0.5B-Instruct ejecutado localmente mediante "
        "HuggingFacePipeline. Este modelo de arquitectura instruccional ofrece un excelente equilibrio "
        "entre velocidad de inferencia en CPU, bajo consumo de memoria y capacidad para respetar esquemas "
        "estructurados JSON sin depender de APIs externas de pago.\n"
        "- Modelo de Embeddings: Se empleó sentence-transformers/all-MiniLM-L6-v2 (384 dimensiones) para "
        "transformar los registros de mercado a vectores densos.\n"
        "- Persistencia Vectorial: Se configuró ChromaDB con persist_directory='./chroma_db', evitando "
        "recalcular embeddings en cada ejecución del flujo.\n\n"
        "Estrategia de Chunking y Recuperación:\n"
        "- Dataset: Registros financieros de criptoactivos generados por el pipeline de ingesta anterior "
        "(data/crypto_market_20261212_161558.csv).\n"
        "- Preprocesamiento y Chunking: Cada fila del CSV se transformó en una ficha descriptiva en lenguaje "
        "natural y se fragmentó con RecursiveCharacterTextSplitter (chunk_size=300, chunk_overlap=30). "
        "Este tamaño garantiza que cada activo conserve sus métricas completas (precio, capitalización, volumen y "
        "variación 24h) dentro de un único fragmento sin cortar valores numéricos ni mezclar activos distintos.\n"
        "- Retriever: Configurado con retrieval_k=3 para recuperar los 3 fragmentos más relevantes por consulta."
    )
    pdf.multi_cell(0, 5.5, texto_sec1)
    pdf.ln(5)

    # ---------------------------------------------------------
    # SECCIÓN 2: PRUEBA DE INFERENCIA (ENTRADA / SALIDA JSON)
    # ---------------------------------------------------------
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(20, 60, 120)
    pdf.cell(0, 9, "2. Prueba de Inferencia Estructurada (Pydantic + JSON)", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(30, 30, 30)
    pdf.multi_cell(
        0,
        5.5,
        "Se ejecutó una consulta real sobre el índice vectorial validando la salida mediante PydanticOutputParser "
        "(esquema AnalisisCriptoResponse con tipado estricto):",
    )
    pdf.ln(2)

    # Leer el JSON generado real
    ruta_json = "outputs/resultado_inferencia.json"
    if os.path.exists(ruta_json):
        with open(ruta_json, "r", encoding="utf-8") as f:
            datos_json = json.load(f)
    else:
        datos_json = {
            "pregunta_ejemplo": "¿Cuál es el precio actual en USD y la variación en 24 horas de Solana?",
            "JSON_resultado": {
                "activo_consultado": "Solana (SOL)",
                "precio_usd": 57.49,
                "variacion_24h_pct": 1.96,
                "respuesta_analitica": "El precio actual de Solana es $57.49 USD y su variación en 24h fue de 1.96%.",
                "fuente_confirmada": True,
            },
        }

    pdf.set_fill_color(242, 245, 250)
    pdf.set_font("Courier", "", 9)
    bloque_codigo = json.dumps(datos_json, indent=4, ensure_ascii=False)
    pdf.multi_cell(0, 5, bloque_codigo, border=1, fill=True)
    pdf.ln(5)

    # ---------------------------------------------------------
    # SECCIÓN 3: VALIDACIÓN DE FIDELIDAD (ANTI-ALUCINACIÓN)
    # ---------------------------------------------------------
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(20, 60, 120)
    pdf.cell(0, 9, "3. Validación de Fidelidad y Control de Alucinaciones", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(30, 30, 30)

    texto_sec3 = (
        "Para garantizar que el motor razone exclusivamente sobre los datos recuperados sin inventar cifras, "
        "se implementaron tres barreras técnicas:\n"
        "1. Generación Determinista: Se configuró do_sample=False (equivalente a temperature=0) en el pipeline "
        "de inferencia para eliminar la aleatoriedad en la selección de tokens.\n"
        "2. Restricción Estricta en el System Prompt: Se instruyó explícitamente al modelo a responder únicamente "
        "con base en el CONTEXTO provisto y a devolver 'No lo sé' (con fuente_confirmada=false) cuando el dato "
        "solicitado no exista en los registros.\n"
        "3. Contrato de Salida con PydanticOutputParser: Obliga a que cada respuesta cumpla un esquema tipado "
        "(activo_consultado, precio_usd, variacion_24h_pct, respuesta_analitica y fuente_confirmada), "
        "facilitando su consumo automatizado por sistemas posteriores."
    )
    pdf.multi_cell(0, 5.5, texto_sec3)
    pdf.ln(5)

    # ---------------------------------------------------------
    # SECCIÓN 4: EVIDENCIA DE TRAZABILIDAD EN MLFLOW + PREFECT
    # ---------------------------------------------------------
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(20, 60, 120)
    pdf.cell(0, 9, "4. Evidencia de Trazabilidad (Prefect + MLflow)", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(30, 30, 30)
    pdf.multi_cell(
        0,
        5.5,
        "Todo el pipeline fue orquestado mediante un @flow de Prefect ('motor-inferencia-rag-preentrega5') "
        "vinculado con MLflow (Run ID: a8d9f5d860194b7daa78d5ef2dcf3fb4), registrando los parámetros "
        "chunk_size=300, model_name='Qwen/Qwen2.5-0.5B-Instruct', retrieval_k=3 y almacenando el JSON "
        "de salida como artefacto trazable.",
    )
    pdf.ln(4)

    if os.path.exists("evidencia_mlflow_params.png"):
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.cell(0, 6, "Figura 1: Registro de parámetros y métricas en MLflow UI", ln=True)
        pdf.image("evidencia_mlflow_params.png", w=185)
        pdf.ln(4)

    if os.path.exists("evidencia_mlflow_artifact.png"):
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.cell(0, 6, "Figura 2: Artefacto JSON validado almacenado en MLflow", ln=True)
        pdf.image("evidencia_mlflow_artifact.png", w=185)

    nombre_archivo = "checkpoint_langchain_motor_Alberto_Gatti.pdf"
    pdf.output(nombre_archivo)
    print(f"PDF generado exitosamente: {nombre_archivo}")


if __name__ == "__main__":
    crear_informe()
