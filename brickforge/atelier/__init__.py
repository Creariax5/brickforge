"""L'Atelier Brick Forge : outils pour que Claude conçoive un modèle LEGO pièce par pièce (cahier des charges :
docs/cahier-des-charges-atelier.md).

Modules :
  geom     repères (grille tenons / plates, directions nommées), orientations, volume « corps » des pièces
  catalog  toutes les pièces LDraw, classées par usage réel dans les sets (Rebrickable), couleurs qui existent
  engine   points d'accroche nommés, contrôle (rien ne vole, aucune collision), accroche d'une pièce sur une autre
  model    modèle sur disque : versions, journal, synchronisation avec le bac à sable de Brick Forge Lab
  view     rendus rapides (règles graduées, numéros de pièces, surbrillance, coupe)
  tools    l'API de haut niveau (une fonction par outil), utilisée par le serveur MCP et par les scripts
  server   le serveur MCP

    .venv/bin/python -m brickforge.atelier.server      # serveur MCP (stdio), déclaré dans .mcp.json
"""
