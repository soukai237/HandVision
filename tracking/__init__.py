"""Suivi optionnel des expériences (Comet ML) et du traçage (Opik).

Le paquet est volontairement découplé du cœur de l'application : aucun SDK de
suivi n'est importé à l'import de ``tracking``. Les sous-modules sont chargés
à la demande et toutes les opérations de suivi sont conçues pour être
strictement optionnelles et non bloquantes.
"""

from __future__ import annotations

__all__: list[str] = []
