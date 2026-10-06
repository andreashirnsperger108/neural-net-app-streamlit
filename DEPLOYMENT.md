# GitHub und Streamlit Community Cloud

## 1. Eigenes GitHub-Repository anlegen

Erstelle auf GitHub ein neues Repository, beispielsweise **train-me-streamlit**.
Für die folgenden Befehle lass das Repository leer: README, `.gitignore` und Lizenz sind bereits in diesem Projekt enthalten. Wähle die gewünschte Sichtbarkeit. Für Besucher muss die später bereitgestellte App öffentlich erreichbar sein.

Öffne PowerShell im Projektordner:

```powershell
cd "C:\Users\andreas.hirnsperger\OneDrive - FHWN\Desktop\Diverses\Open House\neural net app streamlit"
git init -b main
git add .
git status
git commit -m "Add TRAIN ME Streamlit Open House app"
git remote add origin https://github.com/DEIN-GITHUB-NAME/train-me-streamlit.git
git push -u origin main
```

Ersetze `DEIN-GITHUB-NAME` und gegebenenfalls den Repository-Namen. Falls das lokale Git-Repository schon initialisiert wurde, entfällt `git init`. Ist der erste Commit bereits vorhanden, reichen für die Erstveröffentlichung `git remote add origin ...` und `git push -u origin main`. Falls noch keine Git-Identität eingerichtet ist, fordert Git dich beim Commit dazu auf; verwende deinen eigenen Namen und deine eigene E-Mail-Adresse.

Prüfe vor dem Commit mit `git status`, dass `.venv`, `.idea` und Secrets ignoriert werden. Lade nur dieses Projekt hoch, nicht die benachbarten Python- oder Browser-Projekte. Die vorhandenen `.github`- und `.streamlit`-Ordner müssen enthalten sein.

Alternativ kannst du die Projektdateien über GitHubs Weboberfläche hochladen. Achte dabei auf die versteckten Konfigurationsordner und die korrekte Verzeichnisstruktur.

## 2. Automatische Checks abwarten

Im GitHub-Tab **Actions** läuft `Python and Streamlit checks`. Der Workflow installiert die Abhängigkeiten unter Linux mit Python 3.13 und prüft Modell und Streamlit-Oberfläche. Vor dem Deployment sollten die Checks grün sein. Diese Checks sind vorbereitet; ein echter GitHub-Lauf erfolgt erst nach dem Push.

## 3. Community Cloud verbinden

1. Öffne [Streamlit Community Cloud](https://share.streamlit.io/) und melde dich mit GitHub an.
2. Erlaube Streamlit Zugriff auf das gewünschte Repository.
3. Klicke **Create app**, dann **Yup, I have an app**.
4. Trage Repository, Branch **main** und Main file path **app.py** ein.
5. Wähle optional eine verfügbare App-Subdomain, zum Beispiel `train-me-open-house`.
6. Öffne **Advanced settings** und wähle Python **3.13**. Es sind keine Secrets notwendig.
7. Starte das Deployment und prüfe die Installations- und Startlogs.
8. Stelle sicher, dass die App für die Open-House-Besucher öffentlich zugänglich ist. Öffne den App-Link testweise in einem privaten Browserfenster ohne Anmeldung.

Die Plattform liest `requirements.txt` und startet `app.py`. Es braucht weder einen zweiten Server noch eine Datenbank oder einen API-Schlüssel. `runtime.txt` wird hier nicht verwendet: Die Python-Version wird in den Cloud-Einstellungen ausgewählt.

## 4. Abnahme vor dem Open House

- Gerade, XOR und Kreise laden, trainieren und neue Punkte testen.
- Frei wählen und mindestens einen blauen und einen roten Punkt setzen.
- Trainingsfeld auf den vorgesehenen Touch-Geräten prüfen.
- Zwei Browserfenster parallel öffnen: Änderungen dürfen das andere Experiment nicht beeinflussen.
- Nach dem Testen einzelne Punkte anklicken, Gewichte und Aktivierungen anschauen.
- **Break the AI**, Rückgängig und Besucher-Reset ausprobieren.
- Den fertigen App-Link für Stations-PCs und einen QR-Code verwenden.
- Die App rechtzeitig vor dem Event öffnen und einen Trainingslauf durchführen.

Community Cloud ist ein gehosteter Dienst mit begrenzten Ressourcen. Das Projekt begrenzt deshalb Trainingspunkte auf 500, versteckte Schichten auf 3, Neuronen je Schicht auf 32 und Epochen je Klick auf 1000; PyTorch nutzt einen CPU-Thread. Ein Linux-/Cloud-Deployment und die tatsächliche Besucherlast müssen auf der Plattform geprüft werden.

## 5. Änderungen veröffentlichen

```powershell
git add .
git commit -m "Update Open House app"
git push
```

Community Cloud übernimmt Änderungen aus dem verbundenen Branch. Abhängigkeiten werden bei Änderungen an `requirements.txt` neu installiert. Falls du die Python-Version ändern musst, beachte die aktuelle Cloud-Anleitung zum erneuten Bereitstellen.

## Häufige Probleme

| Problem | Lösung |
| --- | --- |
| `ModuleNotFoundError` | Prüfe, ob `requirements.txt` im Repository-Hauptverzeichnis liegt. |
| Oberfläche fehlt | Den vollständigen Ordner `frontend/` inklusive aller HTML-, CSS- und JavaScript-Dateien hochladen. |
| Alte oder ruckelige Oberfläche | App stoppen, mit `streamlit run app.py` neu starten und den Browser vollständig neu laden. |
| PyTorch-Installation zu groß | Prüfe, ob der CPU-Wheel-Index aus `requirements.txt` übernommen wurde. |
| Falsche Datei gestartet | Main file path muss `app.py` sein. |
| Nur eine Klasse vorhanden | Mindestens einen roten und einen blauen Trainingspunkt setzen. |
| Training beginnt neu | Daten-/Architekturänderungen oder die Neustart-Option setzen das Modell zurück. |
| Freie Aufgabe ohne Testgenauigkeit | Es gibt keine bekannte Zielregel; die App zeigt nur Vorhersagen. |
| Experiment nach Reload weg | Modelle liegen im Sitzungs-RAM; das ist für diese Demo vorgesehen. |

Offizielle Quellen: [Deployment](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy), [Abhängigkeiten](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies), [Python-Version ändern](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/upgrade-python).
