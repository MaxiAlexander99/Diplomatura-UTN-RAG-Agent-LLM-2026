"""Reescribe la pregunta antes de buscar, y busca varias a la vez.

"¿Y cuánto cuesta?" no dice de qué. El embedding la acerca a otro precio.
La reescritura nombra la licencia Enterprise y ese documento sube.
Después, tres formulaciones de la duda de Nginx: la unión de los top 3
trae pasajes que la consulta original no alcanza.
"""

import numpy as np
from sentence_transformers import SentenceTransformer

CORPUS = [
    {"id": "faq", "text": "¿Qué hago si el proxy devuelve un timeout 504?"},
    {"id": "fix", "text": "Para solucionar timeouts en Nginx, incremente proxy_read_timeout a 300 segundos en el bloque del proxy y reinicie el servicio."},
    {"id": "causa", "text": "El error 504 Gateway Timeout suele deberse a un Nginx mal configurado que no espera al backend."},
    {"id": "directiva", "text": "La directiva proxy_read_timeout de Nginx fija cuántos segundos el proxy espera la lectura del upstream."},
    {"id": "upstream", "text": "Cuando el backend tarda, el gateway corta la conexión. Conviene alargar la espera de lectura antes de reintentar."},
    {"id": "k8s", "text": "Para configurar el clúster de Kubernetes, utilice kubeadm init y una red de pods."},
    {"id": "enterprise", "text": "El costo de la licencia Enterprise de la base de datos es de 2400 dólares por nodo al año e incluye soporte 24/7."},
    {"id": "curso", "text": "¿Cuánto cuesta? El arancel del curso de administración sale 180 dólares e incluye el material."},
    {"id": "hora", "text": "El estacionamiento del campus cuesta 5 dólares la hora."},
    {"id": "cluster", "text": "La edición Enterprise incluye clúster activo-activo y soporte 24/7, además de la licencia base."},
]
HISTORIAL = [
    ("Usuario", "Quiero la licencia Enterprise de la base."),
    ("Asistente", "La Enterprise incluye soporte 24/7 y clúster."),
    ("Usuario", "¿Y cuánto cuesta?"),
]
CRUDA = "¿Y cuánto cuesta?"
REESCRITA = "¿Cuál es el costo de la licencia Enterprise de la base de datos?"
VARIANTES = [
    ("original", "¿Cómo arreglo el timeout 504 en mi proxy?"),
    ("directiva", "subir la directiva proxy_read_timeout en Nginx"),
    ("gateway", "el gateway corta cuando el backend tarda en responder"),
]
TOP = 3

model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
matriz = model.encode([doc["text"] for doc in CORPUS], normalize_embeddings=True)
ids = [doc["id"] for doc in CORPUS]


def ranking(consulta, k):
    q = model.encode([consulta], normalize_embeddings=True)[0]
    scores = matriz @ q
    orden = np.argsort(scores)[::-1][:k]
    return [(ids[int(i)], float(scores[int(i)])) for i in orden]


print("Historial")
for rol, texto in HISTORIAL:
    print(f"  {rol}: {texto}")
print()

for nombre, consulta in (("cruda", CRUDA), ("reescrita", REESCRITA)):
    print(f"Consulta {nombre}: {consulta}")
    for puesto, (doc_id, score) in enumerate(ranking(consulta, TOP), 1):
        print(f"  {puesto}. {score:.3f}  {doc_id}")
    print()

print("Multi-query: top 3 de cada formulación")
union = []
vistos = set()
for nombre, consulta in VARIANTES:
    top = ranking(consulta, TOP)
    print(f"  {nombre}: {', '.join(doc_id for doc_id, _ in top)}")
    for doc_id, score in top:
        if doc_id in vistos:
            continue
        vistos.add(doc_id)
        union.append((doc_id, nombre, score))

print()
print("Unión, en el orden en que aparecen:")
for doc_id, nombre, score in union:
    print(f"  {doc_id:10}  entra con {nombre}  ({score:.3f})")
