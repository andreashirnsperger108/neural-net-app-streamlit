# TRAIN ME · Streamlit Edition

Eine interaktive Neural-Net-App für das Open House: Besucher setzen rote und blaue Punkte, wählen ein neuronales Netz und bringen ihm eine Regel bei. Das Training läuft tatsächlich mit **PyTorch** auf der CPU. Streamlit stellt die deutschsprachige Oberfläche bereit.

Die Oberfläche folgt der Python-Edition: drei Spalten für Trainingsdaten, Netzwerk und Training sowie Tests und Ergebnisse. Darunter liegt der durchgehende Bereich **Break the AI**. Auf schmalen Bildschirmen stehen die Bereiche untereinander.

## Was Besucher ausprobieren können

- Aufgaben **Gerade**, **XOR**, **Kreise** oder **Frei** mit eigenen Punkten.
- Punkte per Maus (Linksklick blau, Rechtsklick rot) oder Touch setzen; alternativ über Koordinaten eingeben.
- Lineares Modell, kleines Netz, tiefes Netz oder selbst gewählte Architektur.
- Lernrate, Aktivierung und Epochen ändern, Training fortsetzen oder neu beginnen.
- Entscheidungsfläche, Loss und Trainingsgenauigkeit beobachten.
- 20 ungesehene, anfangs graue Punkte testen und einzelne Vorhersagen untersuchen.
- Echte Gewichte, Bias-Werte und Neuronenaktivierungen anzeigen.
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
app.py                     Streamlit-Oberfläche und Session State
lab.py                     Aufgaben, Sitzungszustand, Training und Tests
network.py                 PyTorch-Netz aus der bestehenden Python-App
charts.py                  Netzwerkdiagramm mit Plotly
frontend/index.html        Lokale Canvas-Komponente für Maus/Touch
style.css                  Dreispalten-Layout und Gestaltung der Python-Edition
requirements.txt           Python-Abhängigkeiten inklusive CPU-Wheel-Index
.streamlit/config.toml     Design und Server-Konfiguration
.github/workflows/checks.yml  Automatische Tests auf GitHub
tests/                     Modell- und Streamlit-Tests
start.ps1                  Windows-Startskript
DEPLOYMENT.md              GitHub- und Cloud-Anleitung
```

Die Canvas-Komponente ist mitgeliefert und benötigt weder Node.js noch einen Build-Schritt oder externe JavaScript-CDNs. Modelle liegen ausschließlich im `st.session_state` der jeweiligen Sitzung, ohne globalen Modellcache. Punkte und Modelle werden nicht auf Datenträger gespeichert. Beim Cloud-Betrieb werden Eingaben über die Browserverbindung an den Streamlit-Server übertragen. Ein Neuladen oder Serverneustart kann die Sitzung verlieren.

## Prüfen

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Die Tests prüfen unter anderem XOR-Lernen, Session-Isolation, Wiederaufnahme und Neustart des Trainings, unveränderte Testdaten, freie Daten ohne erfundene Genauigkeit und die Streamlit-Abläufe. GitHub Actions führt dieselben Tests unter Linux mit Python 3.13 aus.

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

Diese Edition übernimmt die Modelllogik der bestehenden `neural net app python` und ersetzt deren separaten HTTP-Server durch Streamlit. Lizenz: MIT, siehe [LICENSE](LICENSE).
