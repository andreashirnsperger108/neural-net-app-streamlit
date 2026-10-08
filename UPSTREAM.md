# Direkte Wiederverwendung der Python-App

Quelle: das benachbarte Projekt `neural net app python`, zuletzt synchronisiert am 8. Oktober 2026. Dieses Repository enthält alle erforderlichen Dateien und benötigt beim Deployment keinen Zugriff auf das Quellprojekt.

| Originaldatei | Datei in diesem Repository | Anpassung |
| --- | --- | --- |
| `app.py` | `backend.py` | Keine: vollständiger Originalcode. Der HTTP-Server wird nicht gestartet. |
| `web/style.css` | `frontend/style.css` | Keine: enthält jetzt auch die früheren Layout-Ergänzungen und alle Schriftgrößen. |
| `web/index.html` | `frontend/index.html` | Zusätzliche Transport-/Adapter-Skripte und Besucher-Reset im Footer. |
| `web/app.js` | `frontend/app.js` | Drei HTTP-Aufrufe durch Streamlit-Transport ersetzt. Die bestehende Testanimation wird bis zu ihrem Ende abgewartet. |
| `tests/test_network.py` | `tests/test_original_network.py` | Import von `backend` statt `app`. |

`session_backend.py` bindet die unveränderten Funktionen `train`, `predict` und `test_model` an eine Modellablage und Sperre der jeweiligen Sitzung. Ihr Python-Code wird dabei direkt wiederverwendet. Die Netzinitialisierung wird für gleichzeitige Besucher gegen Überschneidungen des Zufallszahlengenerators geschützt.

`bridge.js` ersetzt ausschließlich den Transport. Jede Modellanfrage erhält eine ID; Anfragen werden der Reihe nach verarbeitet und Antworten der richtigen Anfrage zugeordnet. Die eingebettete Seite bleibt bei Antworten bestehen. Lokales Zeichnen, Modellauswahl und Canvas-/SVG-Animationen schicken keine Streamlit-Anfragen.

`adapter.js` ergänzt den Besucher-Reset und verhindert Datenänderungen während Training, Vorhersage oder laufender Testanimation. Nach Änderungen an Daten werden alte Kennzahlen und Entscheidungsflächen verworfen. Rückgängig invalidiert das Modell; ein ausdrücklich neu gestartetes Training beginnt auch mit einer neuen Loss-Kurve.

Die vorherige Nachbildung mit nativen Streamlit-Widgets und Plotly wurde entfernt. Das Originalprojekt selbst wird nicht verändert.
