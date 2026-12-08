"""Mide la latencia del cross-encoder al reordenar 10, 50 y 150 candidatos.

El bi-encoder arma el pool. El tiempo que se informa es solo el de
predict, después de calentar con la lista larga. El reloj espera al
dispositivo: si no, la GPU devuelve el control antes de terminar. El SLA
del asistente es 2,5 s. HyDE reservaría unos 800 ms de LLM, que acá no
se miden: con lo que queda se ve qué tamaños de lista entran.
"""

import time

import numpy as np
import pandas as pd
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

N = 200
KS = (10, 50, 150)
SLA_MS = 2500
HYDE_MS = 800
CONSULTA = "¿Cómo arreglo el timeout 504 en mi proxy?"
PLANTILLAS = [
    "Nginx espera la respuesta del backend {n} segundos antes de devolver timeout.",
    "El balanceador reparte el tráfico entre {n} instancias del servicio.",
    "Kubernetes programa el pod {n} en un nodo con memoria libre.",
    "La licencia del nodo {n} se renueva al cerrar el trimestre.",
    "El proxy reverso reintenta la petición {n} si el upstream no responde.",
    "El runbook de guardia pide revisar el health check del servicio {n}.",
    "La directiva de timeout del gateway {n} corta las lecturas largas.",
    "El clúster anota el incidente {n} y avisa al canal de redes.",
]

corpus = [PLANTILLAS[i % len(PLANTILLAS)].format(n=i) for i in range(N)]
bi = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
cross = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
matriz = bi.encode(corpus, normalize_embeddings=True)
q = bi.encode([CONSULTA], normalize_embeddings=True)[0]
orden = np.argsort(matriz @ q)[::-1]
candidatos = [corpus[int(i)] for i in orden[:max(KS)]]


def esperar_dispositivo():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elif torch.backends.mps.is_available():
        torch.mps.synchronize()


cross.predict([[CONSULTA, doc] for doc in candidatos], show_progress_bar=False)
esperar_dispositivo()

presupuesto = SLA_MS - HYDE_MS
filas = []
print(f"Candidatos del bi-encoder: {len(candidatos)}")
print(f"SLA {SLA_MS} ms. Reserva HyDE (no medida) {HYDE_MS} ms. Quedan {presupuesto} ms.\n")
for k in KS:
    pares = [[CONSULTA, doc] for doc in candidatos[:k]]
    esperar_dispositivo()
    inicio = time.perf_counter()
    cross.predict(pares, show_progress_bar=False)
    esperar_dispositivo()
    ms = (time.perf_counter() - inicio) * 1000
    entra = ms <= presupuesto
    filas.append({
        "K": k,
        "rerank_ms": round(ms, 1),
        "presupuesto_ms": presupuesto,
        "entra": "sí" if entra else "no",
    })

print(pd.DataFrame(filas).to_string(index=False))
print()
for fila in filas:
    verbo = "entra" if fila["entra"] == "sí" else "no entra"
    print(f"K={fila['K']:<3}  {fila['rerank_ms']:7.1f} ms  {verbo}")
