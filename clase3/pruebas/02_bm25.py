"""BM25 encuentra el código que el embedding confunde.

Okapi parte el texto en palabras y conserva el identificador entero
(ERR_CONN_504). k1 frena la repetición; b no premia al documento largo.
Los valores por defecto de la librería son k1 = 1,5 y b = 0,75.
"""

import re

from rank_bm25 import BM25Okapi

CORPUS = [
    {"id": "conn", "text": "Error crítico ERR_CONN_504: el gateway agotó la espera y cortó la conexión con el backend."},
    {"id": "auth", "text": "Error crítico ERR_AUTH_401: el token venció y la API rechaza la credencial del usuario."},
    {"id": "para", "text": "Se cayó el enlace. Los usuarios no pueden entrar porque el servidor dejó de responder."},
    {"id": "codigo", "text": "Procedimiento de guardia: ante ERR_504 se reinicia el gateway y se avisa a redes."},
    {"id": "plazo", "text": "Los trabajos se aceptan hasta 3 días después de la fecha límite. Al cuarto día la entrega vale cero."},
    {"id": "biblio", "text": "La biblioteca abre de lunes a viernes de 8 a 21. El préstamo de libros dura siete días."},
]
CONSULTAS = [
    "buscar ERR_CONN_504",
    "se cortó la conexión con el servidor",
]


def tokens(texto):
    return re.findall(r"[a-z0-9_áéíóúñ]+", texto.lower())


bm25 = BM25Okapi([tokens(doc["text"]) for doc in CORPUS])
print(f"k1 = {bm25.k1}   b = {bm25.b}\n")

for consulta in CONSULTAS:
    scores = bm25.get_scores(tokens(consulta))
    orden = scores.argsort()[::-1]
    print(f"Consulta: {consulta}")
    for puesto, i in enumerate(orden, 1):
        doc = CORPUS[int(i)]
        print(f"  {puesto}. {scores[i]:7.3f}  {doc['id']:6}  {doc['text']}")
    print()
