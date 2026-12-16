import json
import os
from pathlib import Path
from typing import Optional
import mlflow
import pandas as pd
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import ChatHuggingFace, HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_text_splitters import RecursiveCharacterTextSplitter
from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE
from prefect.context import get_run_context
from pydantic import BaseModel, Field

# Cargar variables de entorno (.env)
load_dotenv()


# =====================================================================
# 1. ESQUEMA DE SALIDA ESTRUCTURADA (PYDANTIC)
# =====================================================================
class AnalisisCriptoResponse(BaseModel):
    activo_consultado: str = Field(
        description=(
            "Nombre o ID del criptoactivo analizado, o 'No especificado' si no"
            " aplica"
        )
    )
    precio_usd: Optional[float] = Field(
        default=None,
        description=(
            "Precio actual en USD extraído del contexto, o null si no figura"
        ),
    )
    variacion_24h_pct: Optional[float] = Field(
        default=None,
        description=(
            "Porcentaje de cambio en 24h extraído del contexto, o null si no"
            " figura"
        ),
    )
    respuesta_analitica: str = Field(
        description=(
            "Respuesta precisa basada ÚNICAMENTE en el contexto. Si el dato no"
            " existe en el contexto, debe responder exactamente: 'No lo sé, la"
            " información no se encuentra en los registros indexados.'"
        )
    )
    fuente_confirmada: bool = Field(
        description=(
            "True si la respuesta se respalda en los documentos recuperados,"
            " False si no se encontró información"
        )
    )


# =====================================================================
# 2. TAREAS DE PREFECT (CARGA, CHUNKING, VECTOR STORE E INFERENCIA)
# =====================================================================
@task(name="cargar_y_fragmentar_dataset")
def cargar_y_fragmentar_datos(
    ruta_csv: str, chunk_size: int, chunk_overlap: int
):
    logger = get_run_logger()
    logger.info(f"Cargando dataset desde: {ruta_csv}")

    df = pd.read_csv(ruta_csv)
    documentos = []

    for _, fila in df.iterrows():
        texto_registro = (
            f"Registro de Mercado Cripto - Activo: {fila['name']}"
            f" ({str(fila['symbol']).upper()}). ID del sistema: {fila['id']}."
            f" Precio actual: ${fila['current_price_usd']} USD. Capitalización"
            f" de mercado: ${fila['market_cap_usd']} USD. Volumen operado en"
            f" 24h: ${fila['total_volume_24h']} USD. Variación porcentual en"
            f" 24h: {fila['price_change_pct_24h']}%. Fecha de extracción:"
            f" {fila.get('extracted_at', 'N/A')}."
        )
        documentos.append(
            Document(
                page_content=texto_registro,
                metadata={"source": ruta_csv, "asset_id": str(fila["id"])},
            )
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " "],
    )
    chunks = splitter.split_documents(documentos)
    logger.info(
        f"Se generaron {len(chunks)} fragmentos (chunks) con"
        f" chunk_size={chunk_size}."
    )
    return chunks


@task(name="indexar_o_cargar_chromadb")
def obtener_vectorstore(chunks, persist_dir: str, embedding_model_name: str):
    logger = get_run_logger()
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model_name)

    # Persistencia local para evitar recomputar embeddings en cada ejecución
    if os.path.exists(persist_dir) and os.listdir(persist_dir):
        logger.info(f"Cargando Vector Store persistente desde '{persist_dir}'...")
        vectorstore = Chroma(
            persist_directory=persist_dir, embedding_function=embeddings
        )
    else:
        logger.info(
            f"Creando nuevo Vector Store en '{persist_dir}' e indexando"
            f" {len(chunks)} chunks..."
        )
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=persist_dir,
        )
    return vectorstore


@task(name="ejecutar_inferencia_rag", cache_policy=NO_CACHE)
def ejecutar_cadena_rag(
    vectorstore, pregunta: str, model_name: str, retrieval_k: int
):
    logger = get_run_logger()
    logger.info(
        f"Recuperando top-{retrieval_k} documentos relevantes para la consulta..."
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": retrieval_k})
    docs_recuperados = retriever.invoke(pregunta)
    contexto_texto = "\n\n".join([doc.page_content for doc in docs_recuperados])

    parser = PydanticOutputParser(pydantic_object=AnalisisCriptoResponse)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Eres un asistente analítico de Data Science. Responde"
            " ÚNICAMENTE con los datos del CONTEXTO.\nSi el dato no está en el"
            " CONTEXTO, NO inventes nada y usa 'No lo sé' con"
            " fuente_confirmada en false.\n\nDebes responder EXCLUSIVAMENTE"
            " con un objeto JSON válido con datos reales (no devuelvas el"
            " esquema). Usa exactamente esta estructura de ejemplo:\n{{\n "
            ' "activo_consultado": "Bitcoin",\n  "precio_usd": 47724.0,\n '
            ' "variacion_24h_pct": 1.96,\n  "respuesta_analitica": "El'
            ' precio actual de Bitcoin es $47724.0 USD y su variación en 24h'
            ' fue de 1.96%.",\n  "fuente_confirmada": true\n}}',
        ),
        ("human", "CONTEXTO:\n{contexto}\n\nPREGUNTA:\n{pregunta}"),
    ])

    llm_endpoint = HuggingFacePipeline.from_model_id(
        model_id=model_name,
        task="text-generation",
        pipeline_kwargs={
            "max_new_tokens": 200,
            "do_sample": False,
            "return_full_text": False, 
        },
    )
    chat_model = ChatHuggingFace(llm=llm_endpoint)

    chain = prompt | chat_model | parser

    logger.info(f"Ejecutando inferencia con el modelo: {model_name}")
    resultado_pydantic = chain.invoke({
        "contexto": contexto_texto,
        "pregunta": pregunta,
    })

    return resultado_pydantic.model_dump()



# =====================================================================
# 3. FLUJO PRINCIPAL DE PREFECT + TRAZABILIDAD MLFLOW
# =====================================================================
@flow(name="motor-inferencia-rag-preentrega5", log_prints=True)
def flow_motor_inferencia(
    pregunta_usuario: str = (
        "¿Cuál es el precio actual en USD y la variación en 24 horas de"
        " Solana?"
    ),
    ruta_csv: str = "data/crypto_market_20261212_161558.csv",
    chunk_size: int = 300,
    chunk_overlap: int = 30,
    retrieval_k: int = 3,
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    persist_dir: str = "./chroma_db",
):
    logger = get_run_logger()

    # Configurar MLflow
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("Preentrega_5_Motor_Inferencia_RAG")

    with mlflow.start_run(run_name="rag_langchain_inference") as run:
        # Vincular ID de Prefect si está disponible
        try:
            ctx = get_run_context()
            if ctx and ctx.flow_run:
                mlflow.set_tag("prefect_flow_run_id", str(ctx.flow_run.id))
        except Exception:
            pass

        # Registrar parámetros obligatorios solicitados en la consigna
        mlflow.log_param("chunk_size", chunk_size)
        mlflow.log_param("chunk_overlap", chunk_overlap)
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("embedding_model", embedding_model)
        mlflow.log_param("retrieval_k", retrieval_k)
        mlflow.log_param("persist_directory", persist_dir)
        mlflow.log_param("dataset_source", ruta_csv)

        # Ejecutar pipeline RAG
        chunks = cargar_y_fragmentar_datos(ruta_csv, chunk_size, chunk_overlap)
        vectorstore = obtener_vectorstore(chunks, persist_dir, embedding_model)
        resultado_json = ejecutar_cadena_rag(
            vectorstore, pregunta_usuario, model_name, retrieval_k
        )

        # Guardar salida JSON estructurada como artefacto en MLflow y localmente
        os.makedirs("outputs", exist_ok=True)
        ruta_salida_json = "outputs/resultado_inferencia.json"
        salida_completa = {
            "pregunta_ejemplo": pregunta_usuario,
            "JSON_resultado": resultado_json,
        }
        with open(ruta_salida_json, "w", encoding="utf-8") as f:
            json.dump(salida_completa, f, indent=4, ensure_ascii=False)

        mlflow.log_artifact(ruta_salida_json, artifact_path="inferencia_outputs")
        mlflow.log_metric(
            "fuente_confirmada", 1 if resultado_json["fuente_confirmada"] else 0
        )

        logger.info("=== RESULTADO JSON ESTRUCTURADO ===")
        logger.info(json.dumps(salida_completa, indent=4, ensure_ascii=False))
        logger.info(f"Run registrado en MLflow con ID: {run.info.run_id}")

        return salida_completa


if __name__ == "__main__":
    flow_motor_inferencia()
