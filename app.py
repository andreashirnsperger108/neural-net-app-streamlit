"""TRAIN ME — run with: streamlit run app.py."""
from pathlib import Path
import math
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from charts import network_figure
from lab import Experiment, TASKS

ROOT = Path(__file__).parent
st.set_page_config(page_title='TRAIN ME · Open House', page_icon='🧠', layout='wide')
canvas = components.declare_component('train_me_canvas', path=str(ROOT / 'frontend'))
st.markdown(f'<style>{(ROOT / "style.css").read_text(encoding="utf-8")}</style>', unsafe_allow_html=True)
st.markdown('''<header class="lab-header"><div><span class="eyebrow">INTERACTIVE AI LAB</span>
<h1>TRAIN <i>ME</i></h1></div><p>Kannst du einem neuronalen Netz eine Regel beibringen?</p></header>''', unsafe_allow_html=True)
if 'experiment' not in st.session_state:
    st.session_state.experiment = Experiment()
    st.session_state.experiment.load('xor')
    st.session_state.editing = True
ex = st.session_state.experiment
st.session_state.setdefault('editing', True)

def invalidate_view():
    st.session_state.inspected = False

def load_task():
    ex.load(TASKS[st.session_state.task])
    st.session_state.editing = True
    invalidate_view()

def clear_points():
    ex.load('free')
    st.session_state.task = 'Frei'
    st.session_state.editing = True
    invalidate_view()

def reset_visitor():
    st.session_state.clear()
    st.session_state.task = 'XOR'
    st.session_state.architecture = 'Kleines Netz\n2 → 4 → 1'

def step(number, title, description):
    st.markdown(f'<div class="step-title"><span>{number}</span><div><h2>{title}</h2><p>{description}</p></div></div>', unsafe_allow_html=True)

with st.container(key='lab_columns'):
    data_col, training_col, results_col = st.columns([1.05, 1, .9], gap='small')
    data_panel = data_col.container(key='data_panel')
    training_panel = training_col.container(key='training_panel')
    results_panel = results_col.container(key='results_panel')

# Reserve display positions; process controls before rendering their results.
with data_panel:
    step('01', 'Wähle eine Aufgabe', 'Linksklick = blau · Rechtsklick = rot')
    canvas_slot = st.empty()
    with st.container(key='data_toolbar'):
        edit_col, undo_col, clear_col = st.columns([1.8, 1, .65], gap='small')
        if edit_col.button('✓ Punkte werden bearbeitet' if st.session_state.editing else '✎ Eigene Punkte ergänzen', width='stretch'):
            st.session_state.editing = not st.session_state.editing
            st.rerun()
        if undo_col.button('↶ Rückgängig', disabled=not ex.undo_stack, width='stretch'):
            ex.undo()
            invalidate_view()
            st.rerun()
        clear_col.button('Leeren', on_click=clear_points, width='stretch')
    st.radio('Aufgabe', list(TASKS), index=1, horizontal=True, key='task', on_change=load_task)
    with st.expander('Touch-Eingabe und Koordinaten'):
        label_name = st.radio('Farbe für Touch-Eingabe', ['Blau', 'Rot'], horizontal=True)
        with st.form('add_point'):
            x = st.number_input('x', -1.0, 1.0, 0.0, step=0.1)
            y = st.number_input('y', -1.0, 1.0, 0.0, step=0.1)
            if st.form_submit_button('Punkt hinzufügen'):
                try:
                    ex.add_point(x, y, int(label_name == 'Rot'))
                    invalidate_view()
                    st.rerun()
                except ValueError as error:
                    st.error(str(error))

with training_panel:
    step('02', 'Trainiere die KI', 'Wähle ein Modell und drücke den großen Knopf.')
    options = ['Linear\n2 → 1', 'Kleines Netz\n2 → 4 → 1', 'Tiefes Netz\n2 → 8 → 8 → 1']
    with st.container(key='architecture_choice'):
        architecture = st.radio('Architektur', options, index=1, horizontal=True, key='architecture')
    default_layers, default_units = [(0, 1), (1, 4), (2, 8)][options.index(architecture)]
    network_slot = st.empty()
    hint_slot = st.empty()
    train_clicked = st.button('▶ TRAIN AI', type='primary', width='stretch', key='train')
    progress_slot = st.empty()
    with st.expander('Für Neugierige: Einstellungen verändern'):
        custom = st.checkbox('Architektur selbst einstellen')
        layers = st.slider('Versteckte Schichten', 0, 3, default_layers, disabled=not custom)
        units = st.slider('Neuronen pro Schicht', 1, 32, default_units, disabled=not custom)
        activation = st.selectbox('Aktivierung', ['tanh', 'relu'])
        learning_rate = st.select_slider('Lernrate', options=[.0001, .001, .01, .03, .1, .3, 1.0], value=.03)
        epochs = st.slider('Epochen pro Klick', 10, 1000, 300, step=10)
        restart = st.checkbox('Training immer neu beginnen')
    if not custom:
        layers, units = default_layers, default_units
    if ex.model is not None and ex.signature != (layers, units, activation):
        ex.reset_model()
        invalidate_view()
    if train_clicked:
        try:
            bar = progress_slot.progress(0.0, text='Die KI lernt …')
            ex.train(layers, units, activation, learning_rate, epochs, restart, bar.progress)
            progress_slot.empty()
        except ValueError as error:
            progress_slot.empty()
            st.error(str(error))

with results_panel:
    step('03', 'Teste mit neuen Daten', 'Diese Punkte hat die KI beim Lernen nicht gesehen.')
    with st.container(key='test_action'):
        if st.button('20 FARBLOSE PUNKTE TESTEN', disabled=ex.model is None, width='stretch'):
            ex.test()
            st.session_state.editing = False
            st.rerun()
    if ex.results:
        if ex.test_accuracy is None:
            test_title = '20 Vorhersagen für deine freien Daten.'
            test_text = 'Es gibt keine bekannte Zielregel; deshalb ist hier keine Testgenauigkeit bestimmbar.'
        else:
            test_title = f'{sum(p["correct"] for p in ex.results)} von 20 neuen Punkten richtig.'
            test_text = 'Diese Punkte wurden nie zum Trainieren verwendet. Schwarz umrandete Punkte wurden falsch vorhergesagt.'
    else:
        test_title = 'Erst trainieren, dann testen.'
        test_text = 'Die Punkte erscheinen grau. Danach entscheidet die KI über ihre Farbe.'
    st.markdown(f'<div class="test-card"><strong>{test_title}</strong><span>{test_text}</span></div>', unsafe_allow_html=True)
    prediction_slot = st.empty()
    loss, accuracy = ex.model.evaluate(ex.points) if ex.model is not None else (None, None)
    metrics = [('EPOCH', str(ex.epochs) if ex.model else '—'), ('LOSS', f'{loss:.4f}' if loss is not None else '—'),
               ('TRAINING RICHTIG', f'{accuracy:.0%}' if accuracy is not None else '—'),
               ('NEUE DATEN RICHTIG', f'{ex.test_accuracy:.0%}' if ex.test_accuracy is not None else '—')]
    st.markdown('<div class="metrics">' + ''.join(f'<article><small>{label}</small><strong>{value}</strong></article>'
        for label, value in metrics) + '</div>', unsafe_allow_html=True)
    if ex.history:
        st.line_chart(pd.DataFrame(ex.history).set_index('Epoche')[['Loss']], height=160)
    else:
        st.markdown('<div class="empty-loss"></div>', unsafe_allow_html=True)
    st.markdown('<div class="flow"><b>FORWARD</b><span>→</span><b>LOSS</b><span>→</span><b>BACKPROP</b><span>→</span><b>UPDATE</b></div>', unsafe_allow_html=True)
    with st.expander('PYTHON · WAS GERADE PASSIERT'):
        st.code('''logits = model(X)           # FORWARD
loss = criterion(logits, y) # LOSS
optimizer.zero_grad()
loss.backward()            # BACKPROP
optimizer.step()           # UPDATE''', language='python')
    dims = [2] + [units] * layers + [1]
    count = sum((a + 1) * b for a, b in zip(dims, dims[1:]))
    st.markdown(f'<p class="parameters">{count} lernbare Parameter</p>', unsafe_allow_html=True)
    with st.expander('Testpunkte und Vorhersagen'):
        show_tests = st.checkbox('20 ungesehene Punkte anzeigen', value=False)
        if ex.results:
            st.dataframe(pd.DataFrame(ex.results), hide_index=True, width='stretch')
    if ex.model is not None:
        with st.expander('Aktivierungen, Gewichte und Bias-Werte'):
            st.json({**ex.model.inspect_point(*ex.selected), 'biases': [layer.bias.detach().tolist()
                     for layer in ex.model.network if hasattr(layer, 'bias')]})

with canvas_slot.container():
    event = canvas(points=ex.points, tests=ex.tests, results=ex.results, show_tests=show_tests or bool(ex.results),
        grid=ex.model.decision_grid() if ex.model is not None else [], grid_size=45,
        revision=ex.revision, label=int(label_name == 'Rot'),
        mode='draw' if st.session_state.editing else 'inspect', model_ready=ex.model is not None,
        selected=ex.selected if st.session_state.get('inspected') else None, key='point_canvas', default=None)
    if isinstance(event, dict) and event.get('id') != ex.last_event:
        ex.last_event = event.get('id', '')
        if event.get('revision') == ex.revision:
            try:
                x, y = float(event['x']), float(event['y'])
                if not all(math.isfinite(v) and -1 <= v <= 1 for v in (x, y)):
                    raise ValueError('Ungültige Koordinaten.')
                if event.get('mode') == 'draw':
                    ex.add_point(x, y, int(event['label']))
                    invalidate_view()
                else:
                    ex.selected = (x, y)
                    st.session_state.inspected = True
                st.rerun()
            except (ValueError, KeyError, TypeError) as error:
                st.error(str(error))

inspection = ex.model.inspect_point(*ex.selected) if ex.model is not None else None
with network_slot.container():
    st.plotly_chart(network_figure(inspection, dims=dims), width='stretch', config={'displayModeBar': False})
hint_slot.markdown('<p class="architecture-hint">' + ('Ohne versteckte Schicht ist nur eine gerade Entscheidungsgrenze möglich.' if layers == 0
    else 'Eine versteckte Schicht kann nichtlineare Grenzen lernen.' if layers == 1
    else 'Mehrere Schichten verarbeiten die Eingabe in mehreren Schritten.') + '</p>', unsafe_allow_html=True)
if inspection is not None and st.session_state.get('inspected'):
    probability = inspection['activations'][-1][0]
    color = 'red' if probability >= .5 else 'blue'
    prediction_slot.markdown(f'<div class="prediction-card {color}"><small>VORHERSAGE</small><strong>{"Rot" if probability >= .5 else "Blau"}</strong>'
        f'<span>Punkt ({ex.selected[0]:.2f}, {ex.selected[1]:.2f}) · Modellsicherheit {max(probability, 1-probability):.1%}</span></div>', unsafe_allow_html=True)
else:
    prediction_slot.markdown('<div class="prediction-card empty"><small>VORHERSAGE</small><strong>Noch keinen Punkt ausgewählt</strong>'
        '<span>Die KI verrät Farbe und Sicherheit.</span></div>', unsafe_allow_html=True)

with st.container(key='break_panel'):
    title_col, buttons_col = st.columns([1.2, 1.5], gap='medium')
    title_col.markdown('<span class="eyebrow danger">BREAK THE AI</span><h2 class="break-title">Was passiert mit schlechten Daten?</h2>', unsafe_allow_html=True)
    for col, (title, kind) in zip(buttons_col.columns(4, gap='small'), [('Alle Farben vertauschen', 'flip'), ('50 % löschen', 'remove'),
            ('Ungleichgewicht', 'imbalance'), ('Ausreißer', 'outliers')]):
        if col.button(title, disabled=not ex.points, width='stretch'):
            ex.corrupt(kind)
            invalidate_view()
            st.rerun()
with st.container(key='footer'):
    note_col, reset_col = st.columns([3, 1])
    note_col.caption('TRAIN ME · PyTorch + Streamlit · Die Modellsicherheit ist keine Garantie. Dein Modell bleibt in dieser Browsersitzung.')
    reset_col.button('Nächster Besucher · Zurücksetzen', on_click=reset_visitor, width='stretch')
