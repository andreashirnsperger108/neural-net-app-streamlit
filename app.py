"""TRAIN ME — run with: streamlit run app.py."""
from pathlib import Path
import math

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from charts import network_figure
from lab import Experiment, TASKS

st.set_page_config(page_title='TRAIN ME · Open House', page_icon='🧠', layout='wide')
canvas = components.declare_component('train_me_canvas', path=str(Path(__file__).parent / 'frontend'))

st.markdown('''<style>
.stApp{background:#f4f7fc;color:#17253c}h1{letter-spacing:-.06em}
.block-container{padding-top:2.5rem;padding-left:2rem;padding-right:2rem}
div[data-testid="stMetric"]{background:white;border-radius:14px;padding:12px}
div[data-testid="stMetricValue"]{font-size:1.5rem}
div[data-testid="stMetricLabel"] p{font-size:.75rem;white-space:normal}
div[data-testid="stButton"] button[kind="primary"]{background:#13a78f;border:0;font-weight:800}
</style>''', unsafe_allow_html=True)
st.caption('INTERACTIVE AI LAB · OPEN HOUSE · PYTORCH + STREAMLIT')
st.title('TRAIN ME')
st.write('Kannst du einem neuronalen Netz eine Regel beibringen?')

if 'experiment' not in st.session_state:
    st.session_state.experiment = Experiment()
    st.session_state.experiment.load('xor')
ex = st.session_state.experiment

with st.sidebar:
    st.header('Dein Experiment')
    task_name = st.selectbox('Aufgabe', list(TASKS), index=1)
    if TASKS[task_name] != ex.task:
        ex.load(TASKS[task_name])
    if st.button('Aufgabe neu laden', width='stretch'):
        ex.load(TASKS[task_name])
    architecture = st.radio('Architektur', ['Linear · 2 → 1', 'Kleines Netz · 2 → 4 → 1', 'Tiefes Netz · 2 → 8 → 8 → 1'], index=1)
    default_layers, default_units = [(0, 1), (1, 4), (2, 8)][['Linear · 2 → 1', 'Kleines Netz · 2 → 4 → 1', 'Tiefes Netz · 2 → 8 → 8 → 1'].index(architecture)]
    custom = st.checkbox('Architektur selbst einstellen')
    with st.expander('Für Neugierige: Einstellungen'):
        layers = st.slider('Versteckte Schichten', 0, 3, default_layers, disabled=not custom)
        units = st.slider('Neuronen pro Schicht', 1, 32, default_units, disabled=not custom)
        activation = st.selectbox('Aktivierung', ['tanh', 'relu'])
        learning_rate = st.select_slider('Lernrate', options=[0.0001, 0.001, 0.01, 0.03, 0.1, 0.3, 1.0], value=0.03)
        epochs = st.slider('Epochen pro Klick', 10, 1000, 300, step=10)
        restart = st.checkbox('Training immer neu beginnen')
    if not custom:
        layers, units = default_layers, default_units
    if ex.model is not None and ex.signature != (layers, units, activation):
        ex.reset_model()
    st.caption('Ohne versteckte Schicht kann das Modell nur eine gerade Grenze lernen.' if layers == 0 else
               'Versteckte Schichten ermöglichen gekrümmte Entscheidungsgrenzen.')
    if st.button('Nächster Besucher · Zurücksetzen', width='stretch'):
        st.session_state.clear()
        st.rerun()

left, right = st.columns([1.15, 1], gap='large')
with right:
    st.subheader('02 · Trainiere die KI')
    dims = [2] + [units] * layers + [1]
    count = sum((a + 1) * b for a, b in zip(dims, dims[1:]))
    st.write(' → '.join(map(str, dims)) + f' · {count} lernbare Parameter')
    if st.button('▶ TRAIN AI', type='primary', width='stretch'):
        try:
            bar = st.progress(0.0, text='Die KI lernt aus deinen Beispielen …')
            ex.train(layers, units, activation, learning_rate, epochs, restart, bar.progress)
            bar.empty()
        except ValueError as error:
            st.error(str(error))
    if ex.model is not None:
        loss, accuracy = ex.model.evaluate(ex.points)
        a, b, c = st.columns(3)
        a.metric('Epochen', ex.epochs)
        b.metric('Loss', f'{loss:.4f}')
        c.metric('Training', f'{accuracy:.0%}', help='Anteil der richtig klassifizierten Trainingspunkte.')
        st.line_chart(pd.DataFrame(ex.history).set_index('Epoche')[['Loss']], height=180)
    else:
        st.info('Wähle eine Architektur und trainiere mit roten und blauen Beispielen.')
    st.subheader('03 · Teste mit neuen Daten')
    show_tests = st.checkbox('20 ungesehene Punkte anzeigen', value=True)
    if st.button('20 FARBLOSE PUNKTE TESTEN', disabled=ex.model is None, width='stretch'):
        ex.test()
    if ex.results:
        if ex.test_accuracy is None:
            st.info('Freie Daten haben keine bekannte Regel. Die Farben sind Vorhersagen; eine Testgenauigkeit ist hier nicht bestimmbar.')
        else:
            st.metric('Neue Daten richtig', f'{ex.test_accuracy:.0%}', help='Die 20 Testpunkte werden nie zum Trainieren verwendet.')
        with st.expander('Alle Testvorhersagen'):
            st.dataframe(pd.DataFrame(ex.results).rename(columns={'actual': 'Soll', 'predicted': 'Vorhersage',
                'confidence': 'Modellsicherheit', 'correct': 'Richtig'}), hide_index=True, width='stretch')
    else:
        st.caption('Graue Punkte hat die KI beim Lernen nicht gesehen. Klicke auf Testen, um ihre Vorhersagen aufzudecken.')

with left:
    st.subheader('01 · Wähle eine Aufgabe')
    st.caption('Blau = Klasse 0 · Rot = Klasse 1 · Grau = noch ungetestet · Schwarzer Rand = falsche Testvorhersage')
    mode_label = st.radio('Aktion im Feld', ['Punkte setzen', 'KI befragen'], horizontal=True)
    label_name = st.radio('Farbe neuer Punkte', ['Blau', 'Rot'], horizontal=True, disabled=mode_label != 'Punkte setzen')
    grid = ex.model.decision_grid() if ex.model is not None else []
    event = canvas(points=ex.points, tests=ex.tests, results=ex.results, show_tests=show_tests,
        grid=grid, grid_size=45, revision=ex.revision, label=int(label_name == 'Rot'),
        mode='draw' if mode_label == 'Punkte setzen' else 'inspect', model_ready=ex.model is not None,
        selected=ex.selected, key='point_canvas', default=None)
    if isinstance(event, dict) and event.get('id') != ex.last_event:
        ex.last_event = event.get('id', '')
        if event.get('revision') == ex.revision:
            try:
                x, y = float(event['x']), float(event['y'])
                if not all(math.isfinite(v) and -1 <= v <= 1 for v in (x, y)):
                    raise ValueError('Ungültige Koordinaten.')
                if event.get('mode') == 'draw':
                    ex.add_point(x, y, int(event['label']))
                else:
                    ex.selected = (x, y)
                st.rerun()
            except (ValueError, KeyError, TypeError) as error:
                st.error(str(error))
    st.caption(f'{len(ex.points)} Trainingspunkte · Änderungen an den Daten starten das Modell neu.')
    a, b = st.columns(2)
    if a.button('↶ Rückgängig', disabled=not ex.undo_stack, width='stretch'):
        ex.undo()
        st.rerun()
    if b.button('Punkte löschen', width='stretch'):
        ex.change_points([])
        st.rerun()
    with st.expander('Punkt über Koordinaten hinzufügen'):
        with st.form('add_point'):
            x = st.number_input('x', -1.0, 1.0, 0.0, step=0.1)
            y = st.number_input('y', -1.0, 1.0, 0.0, step=0.1)
            if st.form_submit_button('Punkt hinzufügen'):
                try:
                    ex.add_point(x, y, int(label_name == 'Rot'))
                    st.rerun()
                except ValueError as error:
                    st.error(str(error))

st.subheader('BREAK THE AI · Was passiert mit schlechten Daten?')
for col, (title, kind) in zip(st.columns(4), [('Alle Farben vertauschen', 'flip'), ('50 % löschen', 'remove'),
                                              ('Ungleichgewicht', 'imbalance'), ('Ausreißer', 'outliers')]):
    if col.button(title, disabled=not ex.points, width='stretch'):
        ex.corrupt(kind)
        st.rerun()
st.caption('Die bekannte Regel der Beispielaufgabe bleibt beim Testen gleich. Beobachte, ob die KI mit veränderten Trainingsdaten noch richtig liegt.')

if ex.model is not None:
    st.subheader('Ein Blick ins Netz')
    inspection = ex.model.inspect_point(*ex.selected)
    probability = inspection['activations'][-1][0]
    st.write(f'Punkt ({ex.selected[0]:.2f}, {ex.selected[1]:.2f}) → **{"Rot" if probability >= .5 else "Blau"}** '
             f'· Modellsicherheit {max(probability, 1-probability):.1%}')
    st.caption('Die Modellsicherheit ist die geschätzte Wahrscheinlichkeit, keine Garantie. Linien zeigen Gewichte; Neuronen zeigen ihre Aktivierung. Mit der Maus erhältst du die Werte.')
    st.plotly_chart(network_figure(inspection), width='stretch', config={'displayModeBar': False})
    with st.expander('Aktivierungen, Gewichte und Bias-Werte als Zahlen'):
        st.json({**inspection, 'biases': [layer.bias.detach().tolist() for layer in ex.model.network if hasattr(layer, 'bias')]})
with st.expander('Python · Was beim Lernen passiert'):
    st.code('''logits = model(X)                  # Forward: Vorhersage
loss = criterion(logits, y)       # Fehler berechnen
optimizer.zero_grad()
loss.backward()                  # Backpropagation
optimizer.step()                 # Gewichte verändern''', language='python')
st.caption('Dein Modell bleibt in dieser Browsersitzung. Ein Neuladen oder Serverneustart kann das Experiment zurücksetzen.')
