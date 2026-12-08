"""El embedding confunde dos códigos y acierta la paráfrasis.

ERR_CONN_504 y ERR_AUTH_401 quedan cerca: para el modelo los dos son un
fallo. La frase que cuenta la caída, sin el código, también queda cerca de
la consulta en lenguaje natural. Acá solo se mide la vía densa.
"""

import numpy as np
from sentence_transformers import SentenceTransformer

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

model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
textos = [doc["text"] for doc in CORPUS]
matriz = model.encode(textos, normalize_embeddings=True)

for consulta in CONSULTAS:
    q = model.encode([consulta], normalize_embeddings=True)[0]
    scores = matriz @ q
    orden = np.argsort(scores)[::-1]
    print(f"Consulta: {consulta}")
    for puesto, i in enumerate(orden, 1):
        doc = CORPUS[i]
        print(f"  {puesto}. {scores[i]:.3f}  {doc['id']:6}  {doc['text']}")
    print()
