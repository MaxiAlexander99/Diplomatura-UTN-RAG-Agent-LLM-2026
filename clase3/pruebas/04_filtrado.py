"""Post-filtrar se queda corto. Pre-filtrar devuelve K de la categoría.

La consulta habla de una caída de red, así que los vecinos globales son de
Infraestructura. Pedir 10 y después quedarse con Finanzas deja uno.
Filtrar la categoría antes de la búsqueda devuelve tres documentos de
Finanzas. Qdrant en memoria busca exacto; el filtro de payload igual aplica.
"""

import warnings

from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)
from sentence_transformers import SentenceTransformer

warnings.filterwarnings("ignore", message="Local mode performs exact")

K = 3
CORPUS = [
    {"id": "i1", "cat": "Infraestructura", "text": "El gateway cortó la conexión porque el backend no respondió a tiempo."},
    {"id": "i2", "cat": "Infraestructura", "text": "Caída de red: el balanceador dejó de enviar tráfico a las instancias."},
    {"id": "i3", "cat": "Infraestructura", "text": "Incidente de conexión. El enlace con el servidor volvió después de reiniciar el gateway."},
    {"id": "i4", "cat": "Infraestructura", "text": "Alerta de infraestructura: timeout de conexión en el gateway de producción."},
    {"id": "i5", "cat": "Infraestructura", "text": "Se perdió la conexión entre el proxy y el backend durante el pico de tráfico."},
    {"id": "i6", "cat": "Infraestructura", "text": "Runbook de redes: si el gateway corta la conexión, se revisa el health check."},
    {"id": "i7", "cat": "Infraestructura", "text": "Postmortem de la caída. La conexión al datacenter estuvo caída cuarenta minutos."},
    {"id": "i8", "cat": "Infraestructura", "text": "Monitoreo: la conexión del gateway superó el umbral de errores por minuto."},
    {"id": "f1", "cat": "Finanzas", "text": "Finanzas anota la caída de conexión del gateway como costo de indisponibilidad, sin asiento técnico."},
    {"id": "f2", "cat": "Finanzas", "text": "La amortización de pasivos financieros se registra en asientos contables mensuales."},
    {"id": "f3", "cat": "Finanzas", "text": "El cierre contable de Finanzas consolida ingresos, gastos y amortizaciones del trimestre."},
    {"id": "f4", "cat": "Finanzas", "text": "Presupuesto de Finanzas: la partida de servidores se devenga en doce cuotas."},
]
CONSULTA = "se cortó la conexión del gateway"

model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
vectores = model.encode([doc["text"] for doc in CORPUS], normalize_embeddings=True)
consulta = model.encode([CONSULTA], normalize_embeddings=True)[0]

client = QdrantClient(location=":memory:")
client.create_collection(
    collection_name="kb",
    vectors_config=VectorParams(size=vectores.shape[1], distance=Distance.COSINE),
)
client.upsert(
    collection_name="kb",
    points=[
        PointStruct(id=i, vector=vectores[i].tolist(), payload={"id": doc["id"], "categoria": doc["cat"], "text": doc["text"]})
        for i, doc in enumerate(CORPUS)
    ],
    wait=True,
)

solo_finanzas = Filter(
    must=[FieldCondition(key="categoria", match=MatchValue(value="Finanzas"))]
)
bruto = client.query_points(collection_name="kb", query=consulta.tolist(), limit=10)
post = [p for p in bruto.points if p.payload["categoria"] == "Finanzas"]
pre = client.query_points(
    collection_name="kb",
    query=consulta.tolist(),
    query_filter=solo_finanzas,
    limit=K,
)

print(f"Consulta: {CONSULTA}\n")
print("Top 10 global (antes de filtrar):")
for p in bruto.points:
    print(f"  {p.payload['categoria'][:5]:5}  {p.score:.3f}  {p.payload['id']}  {p.payload['text']}")

print(f"\nPost-filtro: de esos 10 quedan {len(post)} de Finanzas")
for p in post:
    print(f"  {p.score:.3f}  {p.payload['id']}  {p.payload['text']}")

print(f"\nPre-filtro: {len(pre.points)} documentos, todos de Finanzas")
for p in pre.points:
    print(f"  {p.payload['categoria']}  {p.score:.3f}  {p.payload['id']}  {p.payload['text']}")
