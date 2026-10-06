# TRAIN ME · Streamlit Edition

Eine interaktive Neural-Net-App für das Open House: Besucher setzen rote und blaue Punkte, wählen ein neuronales Netz und bringen ihm eine Regel bei. Das Training läuft tatsächlich mit **PyTorch** auf der CPU. Streamlit hostet die **vorhandene HTML-/JavaScript-Oberfläche der Python-Edition** als vollständige Komponente.

Die Originaldateien `index.html`, `app.js`, `style.css` und `simple.css` sind übernommen. Der ursprüngliche Python-Code liegt unverändert in `backend.py`. Zeichnen, Auswählen und Animationen laufen lokal im Browser und erzeugen keine Streamlit-Neustarts. Nur Training, Vorhersagen, Tests und Besucher-Reset kommunizieren mit Python. Details zu den wenigen Hosting-Anpassungen stehen in [UPSTREAM.md](UPSTREAM.md).

## Was Besucher ausprobieren können

- Aufgaben **Gerade**, **XOR**, **Kreise** oder **Frei** mit eigenen Punkten.
- Punkte per Maus setzen: Linksklick blau, Rechtsklick rot; Touch setzt blaue Punkte wie in der Original-App.
- Lineares Modell, kleines Netz, tiefes Netz oder selbst gewählte Architektur.
- Lernrate, Aktivierung und Epochen ändern, Training fortsetzen oder neu beginnen.
- Entscheidungsfläche, Loss und Trainingsgenauigkeit beobachten.
- 20 ungesehene, anfangs graue Punkte testen und einzelne Vorhersagen untersuchen.
- Echte Gewichte und Neuronenaktivierungen im ursprünglichen SVG-Netzwerkdiagramm anzeigen.
- **Break the AI**: Farben vertauschen, Punkte entfernen, Ungleichgewicht oder Ausreißer erzeugen.
- Mit **Nächster Besucher · Zurücksetzen** das Experiment neu starten.

Bei vorbereiteten Aufgaben kennt die App die tatsächliche Regel und kann Testgenauigkeit anzeigen. Frei gezeichnete Daten besitzen keine externe Regel: Hier zeigt sie ausschließlich Vorhersagen. Die 20 Testpunkte werden nie zum Training verwendet. Änderungen der Trainingsdaten oder Architektur setzen das Modell zurück; Änderungen von Lernrate oder Epochen erlauben das Weitertrainieren.

## Lokal starten

Empfohlen: Python **3.13**, Git und eine eigene virtuelle Umgebung.

```powershell
cd "C:\Users\andreas.hirnsperger\OneDrive - FHWN\Desktop\Diverses\Open House\neural net app streamlit"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Öffne anschließend <http://localhost:8501>. Beenden mit `Strg+C`.
Alternativ führt `start.ps1` Installation und Start aus. Eine bereits vorhandene `.venv` wird verwendet.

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

Die Abhängigkeiten sind in `requirements.txt` deklariert. Der zusätzliche PyTorch-Index erlaubt CPU-Wheels, um große CUDA-Pakete auf Community Cloud zu vermeiden. Die Versionsbereiche erlauben passende Wheels für die gewählte Python-Version; nach einem erfolgreichen Cloud-Deployment können die dort aufgelösten Versionen für einen Event-Termin festgeschrieben werden.

## Projektstruktur

```text
app.py                     Schlanker Streamlit-Host für die gesamte Original-App
backend.py                 Unveränderte Kopie von neural net app python/app.py
session_backend.py         Originalfunktionen mit getrennter Modellablage je Sitzung
frontend/index.html        Übernommene Originaloberfläche
frontend/app.js            Originale Interaktion und Canvas-/SVG-Darstellung
frontend/style.css         Originales Design, unverändert
frontend/simple.css        Originale Layout-Ergänzungen, unverändert
frontend/bridge.js         Streamlit-Transport für train/predict/test/reset
frontend/adapter.js        Kleine Anpassungen für das Hosting
frontend/streamlit.css     Frame-Einbettung und Besucher-Reset
requirements.txt           Python-Abhängigkeiten inklusive CPU-Wheel-Index
.streamlit/config.toml     Design und Server-Konfiguration
.github/workflows/checks.yml  Automatische Tests auf GitHub
tests/                     Modell- und Streamlit-Tests
start.ps1                  Windows-Startskript
DEPLOYMENT.md              GitHub- und Cloud-Anleitung
```

Die vollständige Komponente ist mitgeliefert und benötigt zur Ausführung weder Node.js noch einen Build-Schritt oder externe JavaScript-CDNs. Der HTTP-Server aus `backend.py` wird nicht gestartet. Modelle liegen im `st.session_state` der jeweiligen Sitzung. Die Originalfunktionen verwenden eine eigene Modellablage und Sperre pro Sitzung. Punkte und Modelle werden nicht auf Datenträger gespeichert. Beim Cloud-Betrieb werden Eingaben für Modellaktionen an den Streamlit-Server übertragen. Ein Neuladen oder Serverneustart kann die Sitzung verlieren.

## Prüfen

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
node --test tests/test_bridge.cjs
```

Die 15 Python-Tests enthalten die Originaltests und prüfen zusätzlich Sitzungsisolation, die tatsächliche Wiederverwendung der Originalfunktionen und die Verarbeitung einer Anfrage genau einmal. Drei JavaScript-Tests prüfen Antwortzuordnung, Warteschlange, Sperren während laufender Operationen und stabile Frame-Höhe. Node.js wird nur für diese Entwicklertests benötigt. GitHub Actions führt beide Testgruppen aus.

## Open-House-Ablauf

1. XOR mit einem linearen Modell trainieren: Warum passt eine Gerade nicht?
2. Auf ein tiefes Netz wechseln, trainieren und die 20 neuen Punkte testen.
3. Mit Ausreißern oder vertauschten Farben die KI herausfordern.
4. Nach dem Testen Punkte im Feld anklicken und die Aktivierungen ansehen. Mit **Eigene Punkte ergänzen** wieder zum Zeichnen wechseln.
5. Für den nächsten Besucher zurücksetzen.

Starte und teste die Cloud-App vor dem Event auf den vorgesehenen Geräten. Für einen Internetausfall kann dieselbe App lokal betrieben werden; die Abhängigkeiten müssen dafür bereits installiert sein.

## Quellen

- [Community-Cloud-Deployment](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
- [Abhängigkeiten auf Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)
- [Streamlit Custom Components](https://docs.streamlit.io/develop/concepts/custom-components/components-v1/intro)

Diese Edition verwendet den Code der bestehenden `neural net app python` direkt und ersetzt dessen HTTP-Transport durch eine Streamlit-Komponente. Lizenz: MIT, siehe [LICENSE](LICENSE).
