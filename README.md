# TRAIN ME · Streamlit Edition

Eine interaktive Lern-App für Studierende, Lehrende und alle, die neuronale Netze ausprobieren möchten. Setze rote und blaue Punkte, wähle ein Modell und beobachte, wie es eine Regel aus deinen Beispielen lernt. Vorkenntnisse in Programmierung sind für die Bedienung nicht erforderlich.

Die App eignet sich zum Selbstlernen, für Unterricht und Lehrveranstaltungen sowie für gemeinsame Experimente. Das Training läuft mit **PyTorch** auf der CPU. Die Oberfläche und Visualisierungen laufen im Browser; **Streamlit** verbindet sie mit dem Python-Modell.

## Schnell ausprobieren

1. Wähle eine Aufgabe, zum Beispiel **XOR**.
2. Wähle ein Modell und klicke auf **TRAIN AI**.
3. Beobachte die Entscheidungsfläche, den Loss und die Trainingsgenauigkeit.
4. Teste das Modell mit **20 neuen Punkten** und untersuche einzelne Vorhersagen.
5. Verändere Daten oder Architektur und vergleiche die Ergebnisse.

## Was du ausprobieren kannst

- Aufgaben **Gerade**, **XOR**, **Kreise** oder **Frei** mit eigenen Punkten.
- Punkte per Maus setzen: Linksklick blau, Rechtsklick rot; Touch setzt blaue Punkte wie in der Original-App.
- Lineares Modell, kleines Netz, tiefes Netz oder selbst gewählte Architektur.
- Lernrate, Aktivierung und Epochen ändern, Training fortsetzen oder neu beginnen.
- Entscheidungsfläche, Loss und Trainingsgenauigkeit beobachten.
- 20 ungesehene, anfangs graue Punkte testen und einzelne Vorhersagen untersuchen.
- Echte Gewichte und Neuronenaktivierungen im vergrößerten, an die vorhandene Fläche angepassten SVG-Netzwerkdiagramm anzeigen.
- Einen dynamischen PyTorch-Codeausschnitt passend zu Schichten, Neuronen, Aktivierung, Lernrate und Epochen ansehen.
- Gut lesbare Beschriftungen und eine Erklärung, die der tatsächlich ausgewählten Architektur folgt.
- **Break the AI**: Farben vertauschen, Punkte entfernen, Ungleichgewicht oder Ausreißer erzeugen.
- Das Experiment vollständig neu starten; der Reset-Knopf heißt in der Oberfläche **Nächster Besucher · Zurücksetzen**.

Bei vorbereiteten Aufgaben kennt die App die tatsächliche Regel und kann Testgenauigkeit anzeigen. Frei gezeichnete Daten besitzen keine externe Regel: Hier zeigt sie ausschließlich Vorhersagen. Die 20 Testpunkte werden nie zum Training verwendet. Änderungen der Trainingsdaten oder Architektur setzen das Modell zurück; Änderungen von Lernrate oder Epochen erlauben das Weitertrainieren.

## Lokal starten

Empfohlen: Python **3.13** und eine eigene virtuelle Umgebung. Öffne ein Terminal im heruntergeladenen oder geklonten Projektordner. Bei einer ZIP-Datei muss der Ordner zuvor entpackt sein.

Unter Windows (PowerShell oder PyCharm-Terminal):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Unter macOS oder Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Öffne anschließend <http://localhost:8501> oder die im Terminal angezeigte lokale Adresse. Beenden mit `Strg+C`.
Unter Windows führt alternativ `start.ps1` Installation und Start aus. Eine bereits vorhandene `.venv` wird verwendet.

In PyCharm startest du die App mit dem obigen Streamlit-Befehl im Terminal. Ein normales Ausführen von `app.py` startet die Weboberfläche nicht.

## GitHub und Streamlit Community Cloud

Die vollständige Schritt-für-Schritt-Anleitung steht in [DEPLOYMENT.md](DEPLOYMENT.md).
Lade den **Inhalt dieses Ordners** als eigenes Repository hoch. `app.py` muss im Repository-Hauptverzeichnis liegen.

| Einstellung | Wert |
| --- | --- |
| Empfohlener Repository-Name | `train-me-streamlit` |
| Branch | `main` |
| Main file path | `app.py` |
| Python in Advanced settings | `3.13` |
| Secrets | keine erforderlich |

Die Abhängigkeiten sind in `requirements.txt` deklariert. Der zusätzliche PyTorch-Index erlaubt CPU-Wheels, um große CUDA-Pakete auf Community Cloud zu vermeiden. Für reproduzierbare Installationen können die nach einem erfolgreichen Deployment verwendeten Versionen festgeschrieben werden.

## Projektstruktur

```text
app.py                     Schlanker Streamlit-Host für die gesamte Original-App
backend.py                 Unveränderte Kopie von neural net app python/app.py
session_backend.py         Originalfunktionen mit getrennter Modellablage je Sitzung
frontend/index.html        Übernommene Originaloberfläche
frontend/app.js            Originale Interaktion und Canvas-/SVG-Darstellung
frontend/style.css         Originales Design, unverändert
frontend/bridge.js         Streamlit-Transport für train/predict/test/reset
frontend/adapter.js        Kleine Anpassungen für das Hosting
frontend/streamlit.css     Frame-Einbettung und Reset-Fußzeile
requirements.txt           Python-Abhängigkeiten inklusive CPU-Wheel-Index
.streamlit/config.toml     Design und Server-Konfiguration
.github/workflows/checks.yml  Automatische Tests auf GitHub
tests/                     Modell- und Streamlit-Tests
start.ps1                  Windows-Startskript
DEPLOYMENT.md              GitHub- und Cloud-Anleitung
```

Die aktuelle Python-Oberfläche aus `index.html`, `app.js` und der zusammengeführten `style.css` ist übernommen. Der ursprüngliche Python-Code liegt unverändert in `backend.py`. Zeichnen, Auswählen und Animationen laufen lokal im Browser und erzeugen keine Streamlit-Neustarts. Nur Training, Vorhersagen, Tests und Reset kommunizieren mit Python. Details zu den Hosting-Anpassungen stehen in [UPSTREAM.md](UPSTREAM.md).

Die vollständige Komponente ist mitgeliefert und benötigt zur Ausführung weder Node.js noch einen Build-Schritt oder externe JavaScript-CDNs. Der HTTP-Server aus `backend.py` wird nicht gestartet. Modelle liegen im `st.session_state` der jeweiligen Sitzung. Die Originalfunktionen verwenden eine eigene Modellablage und Sperre pro Sitzung.

## Sitzungen und Daten

Jede Browsersitzung besitzt ein eigenes Modell. Punkte und Modelle werden von der App nicht auf Datenträger gespeichert. Beim Cloud-Betrieb werden Eingaben für Modellaktionen an den Streamlit-Server übertragen. Ein Neuladen oder Serverneustart kann die Sitzung verlieren. Der Reset-Knopf löscht das Modell der aktuellen Sitzung und startet die Oberfläche neu.

## Prüfen

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
node --test tests/test_bridge.cjs
```

Die 15 Python-Tests enthalten die Originaltests und prüfen zusätzlich Sitzungsisolation, die tatsächliche Wiederverwendung der Originalfunktionen und die Verarbeitung einer Anfrage genau einmal. Drei JavaScript-Tests prüfen Antwortzuordnung, Warteschlange, Sperren während laufender Operationen und stabile Frame-Höhe. Node.js wird nur für diese Entwicklertests benötigt. GitHub Actions führt beide Testgruppen aus.

## Ideen für Lernexperimente

1. **Linear oder nichtlinear?** Trainiere XOR mit einem linearen Modell und danach mit einem Netz mit versteckter Schicht. Vergleiche die Entscheidungsflächen.
2. **Trainingsdaten oder neue Daten?** Vergleiche Trainings- und Testgenauigkeit. Ein gutes Ergebnis auf bekannten Punkten garantiert nicht dieselbe Qualität auf neuen Punkten.
3. **Wie beeinflusst die Lernrate das Training?** Wiederhole dasselbe Experiment mit unterschiedlichen Lernraten und beobachte den Loss.
4. **Was bewirken schlechte Daten?** Erzeuge Ausreißer, vertausche Farben oder reduziere die Zahl der Punkte. Untersuche die Auswirkungen auf die gelernte Grenze.
5. **Was passiert im Netz?** Klicke nach dem Training Punkte im Feld an und beobachte Gewichte und Aktivierungen. Mit **Eigene Punkte ergänzen** wechselst du wieder zum Zeichnen.

Für einen lokalen Betrieb ohne Internet müssen die Python-Abhängigkeiten bereits installiert sein.

## Lizenz

Dieses Projekt steht unter der **MIT-Lizenz**, siehe [LICENSE](LICENSE). Du darfst den Code verwenden, verändern und weitergeben, auch kommerziell. Bei der Weitergabe müssen der Lizenztext und vorhandene Copyright-Hinweise erhalten bleiben. Die Software wird ohne Gewährleistung bereitgestellt. Abhängigkeiten wie PyTorch und Streamlit behalten ihre eigenen Lizenzen.

## Quellen

- [Community-Cloud-Deployment](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
- [Abhängigkeiten auf Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)
- [Streamlit Custom Components](https://docs.streamlit.io/develop/concepts/custom-components/components-v1/intro)

Diese Edition verwendet den Code der bestehenden `neural net app python` direkt und ersetzt dessen HTTP-Transport durch eine Streamlit-Komponente.
