# Calibrage du juge, version en ligne. Construit depuis la racine du dépôt (voir docker-compose.yml).
FROM python:3.12-slim
RUN pip install --no-cache-dir "fastapi>=0.115" "uvicorn>=0.30"
WORKDIR /app
COPY apps/calibrage/ calibrage/
# même utilisateur que « deploy » sur le serveur, pour écrire dans le dossier de données monté
USER 1001:1001
ENV CALIBRAGE_HOTE=0.0.0.0 CALIBRAGE_PORT=8100 CALIBRAGE_DATA=/donnees PYTHONUNBUFFERED=1
EXPOSE 8100
CMD ["python", "-m", "calibrage.server"]
