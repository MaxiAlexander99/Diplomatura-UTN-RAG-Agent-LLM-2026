"""Compara denso, BM25 e híbrido con MRR@10 y NDCG@10.

Cada consulta tiene un solo documento relevante. Tres consultas traen un
identificador técnico. MRR premia el puesto del primer acierto. NDCG@10,
con relevancia binaria y un solo relevante, vale 1 / log2(puesto + 1).
"""

import math
import re

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

CORPUS = [
    {"id": "conn", "text": "Error crítico ERR_CONN_504: el gateway agotó la espera y cortó la conexión con el backend."},
    {"id": "auth", "text": "Error crítico ERR_AUTH_401: el token venció y la API rechaza la credencial del usuario."},
    {"id": "para", "text": "Se cayó el enlace. Los usuarios no pueden entrar porque el servidor dejó de responder."},
    {"id": "codigo", "text": "Procedimiento de guardia: ante ERR_504 se reinicia el gateway y se avisa a redes."},
    {"id": "plazo", "text": "Los trabajos se aceptan hasta 3 días después de la fecha límite. Al cuarto día la entrega vale cero."},
    {"id": "contrato", "text": "El contrato marco de servicios vence a los 30 días de la firma y se renueva solo."},
    {"id": "biblio", "text": "La biblioteca abre de lunes a viernes de 8 a 21. El préstamo de libros dura siete días."},
    {"id": "amort", "text": "La amortización de pasivos financieros se registra en asientos contables mensuales."},
]
# relevante: el id que debería quedar primero. Las tres primeras llevan un código.
CONSULTAS = [
    ("ERR_CONN_504", "conn"),
    ("Resolver ERR_504", "codigo"),
    ("token vencido ERR_AUTH_401", "auth"),
    ("se cortó la conexión con el servidor", "para"),
    ("¿cuántos días de retraso se aceptan en una entrega?", "plazo"),
    ("¿dónde se registra la amortización de un pasivo?", "amort"),
]
K_RRF = 60
TOPE = 10


def tokens(texto):
    return re.findall(r"[a-z0-9_áéíóúñ]+", texto.lower())


def rrf(sparse_rank, dense_rank):
    puntajes = {}
    for lista in (sparse_rank, dense_rank):
        for puesto, idx in enumerate(lista, start=1):
            doc_id = CORPUS[int(idx)]["id"]
            puntajes[doc_id] = puntajes.get(doc_id, 0.0) + 1.0 / (K_RRF + puesto)
    return [doc_id for doc_id, _ in sorted(puntajes.items(), key=lambda par: par[1], reverse=True)]


def mrr(ranking, relevante):
    for puesto, doc_id in enumerate(ranking[:TOPE], start=1):
        if doc_id == relevante:
            return 1.0 / puesto
    return 0.0


def ndcg(ranking, relevante):
    for puesto, doc_id in enumerate(ranking[:TOPE], start=1):
        if doc_id == relevante:
            return 1.0 / math.log2(puesto + 1)
    return 0.0


bm25 = BM25Okapi([tokens(doc["text"]) for doc in CORPUS])
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
matriz = model.encode([doc["text"] for doc in CORPUS], normalize_embeddings=True)
ids = [doc["id"] for doc in CORPUS]

aciertos = {"Denso": [], "BM25": [], "Híbrido": []}
for consulta, relevante in CONSULTAS:
    q = model.encode([consulta], normalize_embeddings=True)[0]
    denso_idx = np.argsort(matriz @ q)[::-1]
    bm25_idx = np.argsort(bm25.get_scores(tokens(consulta)))[::-1]
    listas = {
        "Denso": [ids[int(i)] for i in denso_idx],
        "BM25": [ids[int(i)] for i in bm25_idx],
        "Híbrido": rrf(bm25_idx, denso_idx),
    }
    print(f"{consulta}  →  {relevante}")
    for nombre, ranking in listas.items():
        puesto = ranking.index(relevante) + 1 if relevante in ranking else None
        aciertos[nombre].append((mrr(ranking, relevante), ndcg(ranking, relevante)))
        donde = f"puesto {puesto}" if puesto else "fuera del ranking"
        print(f"  {nombre:8} {donde}")
    print()

filas = []
for nombre, pares in aciertos.items():
    filas.append({
        "escenario": nombre,
        "MRR@10": round(float(np.mean([m for m, _ in pares])), 3),
        "NDCG@10": round(float(np.mean([n for _, n in pares])), 3),
    })
print(pd.DataFrame(filas).to_string(index=False))
