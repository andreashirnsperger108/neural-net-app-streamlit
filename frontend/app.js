/**
 * Browser UI for the PyTorch edition of TRAIN ME.
 *
 * This file owns visitor interaction and all canvas/SVG rendering. Model
 * operations use the Streamlit bridge for /api/train, /api/predict, and
 * /api/test; the session backend runs the original PyTorch model.
 */

// DOM references and UI state shared by the interaction handlers.
const $ = (q) => document.querySelector(q);
const $$ = (q) => [...document.querySelectorAll(q)];
const plot = $('#plot'),
  ctx = plot.getContext('2d');
const chart = $('#lossChart'),
  chartCtx = chart.getContext('2d');
// Points are [x, y, label] tuples: coordinates in [-1, 1], blue = 0, red = 1.
// Unlabelled test points use null; test labels never become training samples.
let points = [],
  testPoints = [],
  actions = [],
  grid = null,
  gridSize = 45;
// Draw mode edits training data; inspect mode requests model predictions.
let interactionMode = 'draw',
  currentTask = 'xor',
  history = [],
  trained = false,
  prediction = null;
let testResults = [],
  revealedTests = 0;
// The server uses this tab-specific identifier to keep visitor models separate.
const clientId = crypto.randomUUID
  ? crypto.randomUUID()
  : String(Math.random());

function value(id) {
  return $(id).value;
}

/** Read the CSS font shorthand used for text drawn on a canvas. */
function canvasTextFont(canvas) {
  return getComputedStyle(canvas).getPropertyValue('--canvas-text-font').trim();
}

/** Read the current model and training controls in API-ready form. */
function config() {
  return {
    layers: +value('#layers'),
    units: +value('#units'),
    activation: value('#activation'),
    learning_rate: 10 ** +value('#lr'),
    epochs: +value('#epochs'),
  };
}

/** Build a runnable training example matching the current PyTorch settings. */
function updateCode() {
  const settings = config();
  const sizes = [2, ...Array(settings.layers).fill(settings.units), 1];
  const modules = [];
  for (let layer = 0; layer < sizes.length - 1; layer++) {
    modules.push(`    nn.Linear(${sizes[layer]}, ${sizes[layer + 1]})`);
    if (layer < sizes.length - 2) {
      modules.push(
        `    nn.${settings.activation === 'tanh' ? 'Tanh' : 'ReLU'}()`,
      );
    }
  }
  $('#codeContent').textContent = [
    'model = nn.Sequential(',
    modules.join(',\n'),
    ')',
    '',
    'criterion = nn.BCEWithLogitsLoss()',
    'optimizer = torch.optim.Adam(',
    `    model.parameters(), lr=${Number(settings.learning_rate.toPrecision(6))}`,
    ')',
    '',
    `for epoch in range(${settings.epochs}):`,
    '    optimizer.zero_grad()',
    '    logits = model(X)           # FORWARD',
    '    loss = criterion(logits, y) # LOSS',
    '    loss.backward()            # BACKPROP',
    '    optimizer.step()           # UPDATE',
  ].join('\n');
}

/** Refresh visible settings, example code, architecture text, and the diagram. */
function updateLabels() {
  $('#layersOut').value = value('#layers');
  $('#unitsOut').value = value('#units');
  $('#epochsOut').value = value('#epochs');
  $('#lrOut').value = (10 ** +value('#lr'))
    .toFixed(4)
    .replace(/0+$/, '')
    .replace(/\.$/, '');
  updateCode();
  updateArchitectureHint();
  drawNetwork();
}

/** Describe the actual configuration, including changes made with sliders. */
function updateArchitectureHint() {
  const { layers, units } = config();
  const hints = [
    'Ohne versteckte Schicht ist nur eine gerade Entscheidungsgrenze möglich.',
    `Eine versteckte Schicht mit ${units} ` +
      `${units === 1 ? 'Neuron kann' : 'Neuronen kann'} ` +
      'nichtlineare Grenzen lernen.',
    `Zwei versteckte Schichten mit je ${units} ` +
      `${units === 1 ? 'Neuron' : 'Neuronen'} ` +
      'verarbeiten die Eingabe in mehreren Stufen.',
    `Drei versteckte Schichten mit je ${units} ` +
      `${units === 1 ? 'Neuron' : 'Neuronen'} ` +
      'verarbeiten die Eingabe in mehreren Stufen.',
  ];
  $('#architectureHint').textContent = hints[layers];
  const presets = { linear: [0, 1], small: [1, 4], large: [2, 8] };
  $$('[data-model]').forEach((button) => {
    const [presetLayers, presetUnits] = presets[button.dataset.model];
    button.classList.toggle(
      'active',
      layers === presetLayers && (layers === 0 || units === presetUnits),
    );
  });
}

// Preserve the last forward-pass values when the network panel is resized.
let networkInspection = null;

/** Render the selected architecture and, when available, live model values. */
function drawNetwork(inspection = null) {
  networkInspection = inspection;
  const n = $('#network');
  const sizes = [2, ...Array(+value('#layers')).fill(+value('#units')), 1];
  // Use the existing panel's actual dimensions to avoid SVG letterboxing.
  const shown = sizes.map((size) => Math.min(size, 10));
  const width = Math.max(280, n.clientWidth),
    height = n.clientHeight || 390;
  const top = 35,
    bottom = height - 65;
  const positions = shown.map((count, layer) =>
    Array.from({ length: count }, (_, node) => ({
      x: 36 + (layer * (width - 72)) / Math.max(1, sizes.length - 1),
      y:
        count === 1
          ? (top + bottom) / 2
          : layer === 0
            ? top + ((node + 1) * (bottom - top)) / 3
            : top + (node * (bottom - top)) / (count - 1),
    })),
  );
  let edges = '',
    nodes = '';
  for (let layer = 0; layer < positions.length - 1; layer++)
    for (let i = 0; i < positions[layer].length; i++)
      for (let j = 0; j < positions[layer + 1].length; j++) {
        const weight = inspection?.weights?.[layer]?.[j]?.[i];
        const color =
          weight === undefined
            ? '#9aa5a2'
            : weight >= 0
              ? '#ef4550'
              : '#1276d2';
        const thick =
          weight === undefined ? 1.2 : Math.min(6, 1 + Math.abs(weight) * 2.3);
        edges +=
          `<line class="net-edge" x1="${positions[layer][i].x}" ` +
          `y1="${positions[layer][i].y}" ` +
          `x2="${positions[layer + 1][j].x}" ` +
          `y2="${positions[layer + 1][j].y}" ` +
          `stroke="${color}" stroke-width="${thick}"/>`;
      }
  positions.forEach((layerNodes, layer) => {
    layerNodes.forEach((p, index) => {
      const activation = inspection?.activations?.[layer]?.[index];
      let fill = '#bcebdd';
      if (activation !== undefined) {
        if (layer === positions.length - 1)
          fill = activation >= 0.5 ? '#ef4550' : '#1276d2';
        else {
          const intensity = Math.min(0.75, 0.18 + Math.abs(activation) * 0.35);
          fill =
            activation >= 0
              ? `rgba(255,216,73,${intensity})`
              : `rgba(18,118,210,${intensity})`;
        }
      }
      const radius =
        layer === positions.length - 1
          ? 25
          : Math.min(
              18,
              ((bottom - top) / Math.max(1, shown[layer] - 1)) * 0.42,
            );
      nodes +=
        `<circle class="net-node" data-layer="${layer}" ` +
        `cx="${p.x}" cy="${p.y}" r="${radius}" fill="${fill}"/>`;
      if (activation !== undefined)
        nodes +=
          `<text x="${p.x}" y="${p.y + 4}" text-anchor="middle" ` +
          `class="net-activation">${Number(activation).toFixed(1)}</text>`;
    });
    const x = layerNodes[0].x;
    const label =
      layer === 0
        ? 'EINGABE'
        : layer === positions.length - 1
          ? 'AUSGABE'
          : `HIDDEN ${layer}`;
    nodes += `<text class="net-label" x="${x}" y="${height - 30}">${label}</text>`;
    if (sizes[layer] > 10)
      nodes +=
        `<text class="net-label" x="${x}" y="${height - 12}">` +
        `${sizes[layer]} N</text>`;
  });
  n.innerHTML =
    `<svg viewBox="0 0 ${width} ${height}" role="img" ` +
    `aria-label="Neuronales Netz">${edges}${nodes}</svg>`;
  const parameters = sizes
    .slice(1)
    .reduce((sum, size, index) => sum + size * (sizes[index] + 1), 0);
  $('#parameterCount').textContent = parameters;
}

/** Draw training samples, the learned decision surface, and test predictions. */
function drawPlot() {
  const statusFont = canvasTextFont(plot);
  const w = plot.width,
    h = plot.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = '#eef1ed';
  ctx.fillRect(0, 0, w, h);
  if (grid) {
    const cell = w / gridSize;
    for (let r = 0; r < gridSize; r++)
      for (let c = 0; c < gridSize; c++) {
        const p = grid[r * gridSize + c];
        const a = 0.1 + Math.abs(p - 0.5) * 0.42;
        ctx.fillStyle =
          p > 0.5 ? `rgba(239,69,80,${a})` : `rgba(18,118,210,${a})`;
        ctx.fillRect(c * cell, r * cell, cell + 1, cell + 1);
      }
  }
  ctx.strokeStyle = 'rgba(23,33,38,.12)';
  ctx.lineWidth = 1;
  for (let i = 1; i < 10; i++) {
    ctx.beginPath();
    ctx.moveTo((i * w) / 10, 0);
    ctx.lineTo((i * w) / 10, h);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(0, (i * h) / 10);
    ctx.lineTo(w, (i * h) / 10);
    ctx.stroke();
  }
  ctx.strokeStyle = 'rgba(23,33,38,.5)';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(w / 2, 0);
  ctx.lineTo(w / 2, h);
  ctx.moveTo(0, h / 2);
  ctx.lineTo(w, h / 2);
  ctx.stroke();
  function dot(p) {
    const x = ((p[0] + 1) * w) / 2,
      y = ((1 - p[1]) * h) / 2;
    ctx.beginPath();
    ctx.arc(x, y, 9, 0, Math.PI * 2);
    ctx.fillStyle = p[2] ? '#ef4550' : '#1276d2';
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = '#172126';
    ctx.stroke();
  }
  points.forEach(dot);
  testResults.forEach((result, index) => {
    const x = ((result.x + 1) * w) / 2,
      y = ((1 - result.y) * h) / 2,
      revealed = index < revealedTests,
      known = result.correct !== null && result.correct !== undefined;
    ctx.beginPath();
    ctx.arc(x, y, 12, 0, Math.PI * 2);
    ctx.fillStyle = revealed
      ? result.predicted
        ? '#ef4550'
        : '#1276d2'
      : '#c6cbc9';
    ctx.fill();
    ctx.lineWidth = 5;
    ctx.strokeStyle =
      revealed && known ? (result.correct ? '#20a36b' : '#ffcf33') : '#fff';
    ctx.stroke();
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = '#172126';
    ctx.stroke();
    if (revealed && known) {
      ctx.fillStyle = '#172126';
      ctx.font = statusFont;
      ctx.fillText(result.correct ? '✓' : '×', x + 12, y - 11);
    }
  });
  if (prediction) {
    const x = ((prediction.x + 1) * w) / 2,
      y = ((1 - prediction.y) * h) / 2;
    ctx.beginPath();
    ctx.arc(x, y, 18, 0, Math.PI * 2);
    ctx.fillStyle =
      prediction.label === null
        ? '#c6cbc9'
        : prediction.label
          ? '#ef4550'
          : '#1276d2';
    ctx.fill();
    ctx.lineWidth = 7;
    ctx.strokeStyle = '#fff';
    ctx.stroke();
    ctx.lineWidth = 2;
    ctx.strokeStyle = '#172126';
    ctx.stroke();
  }
  $('#emptyHint').style.display = points.length ? 'none' : 'grid';
}

// Canvas clicks add labelled training samples or inspect a prediction.
// Suppress the browser menu because right-click is the red-class input.
plot.addEventListener('contextmenu', (e) => e.preventDefault());
plot.addEventListener('pointerdown', (e) => {
  e.preventDefault();
  const rect = plot.getBoundingClientRect();
  const x = (2 * (e.clientX - rect.left)) / rect.width - 1,
    y = 1 - (2 * (e.clientY - rect.top)) / rect.height;
  if (interactionMode === 'inspect') {
    const nearest = testResults
      .slice(0, revealedTests)
      .map((r) => ({ r, d: Math.hypot(r.x - x, r.y - y) }))
      .sort((a, b) => a.d - b.d)[0];
    if (nearest && nearest.d < 0.08) {
      inspectTest(nearest.r);
      return;
    }
    predictAt(x, y);
    return;
  }
  points.push([x, y, e.button === 2 ? 1 : 0]);
  actions.push('train');
  prediction = null;
  trained = false;
  testResults = [];
  revealedTests = 0;
  $('#testButton').disabled = true;
  drawPlot();
});

/** Switch between editing examples and inspecting the trained model. */
function setMode(mode) {
  interactionMode = mode;
  $('#canvasHelp').textContent =
    mode === 'draw'
      ? 'Linksklick = blau · Rechtsklick = rot'
      : 'Klicke auf einen Punkt oder frei in die Fläche und beobachte das Netz.';
  $('#editData').textContent =
    mode === 'draw' ? '✓ Punkte werden bearbeitet' : '✎ Eigene Punkte ergänzen';
}
$('#editData').onclick = () => setMode('draw');
// Undo removes the last manually added point; clear starts a free-form task.
$('#undo').onclick = () => {
  if (actions.pop() === 'train') points.pop();
  prediction = null;
  drawPlot();
};
$('#clear').onclick = () => {
  points = [];
  testPoints = [];
  actions = [];
  grid = null;
  history = [];
  trained = false;
  prediction = null;
  testResults = [];
  revealedTests = 0;
  currentTask = 'free';
  $('#testButton').disabled = true;
  resetPrediction();
  setMode('draw');
  drawPlot();
  drawChart();
};

// Presets are deterministic so visitors can compare architectures fairly.
function seeded(seed) {
  return () => {
    seed = (seed * 1664525 + 1013904223) % 4294967296;
    return seed / 4294967296;
  };
}

/** Generate 20 fresh locations for tasks without a known classification rule. */
function makeUnlabeledTestPoints() {
  const rnd = seeded(Date.now() >>> 0);
  return Array.from({ length: 20 }, () => [
    rnd() * 1.8 - 0.9,
    rnd() * 1.8 - 0.9,
    null,
  ]);
}

/** Load reproducible examples and a separate labelled test set for each rule. */
function setPreset(name) {
  const rnd = seeded(42);
  currentTask = name;
  points = [];
  testPoints = [];
  actions = [];
  testResults = [];
  revealedTests = 0;
  const add = (dest, x, y, l) =>
    dest.push([
      Math.max(-0.96, Math.min(0.96, x)),
      Math.max(-0.96, Math.min(0.96, y)),
      l,
    ]);
  if (name !== 'free')
    for (let i = 0; i < 36; i++) {
      let x = rnd() * 1.8 - 0.9,
        y = rnd() * 1.8 - 0.9,
        l;
      if (name === 'linear') l = x + y * 0.35 > 0 ? 1 : 0;
      else if (name === 'xor') l = x > 0 === y > 0 ? 1 : 0;
      else l = Math.hypot(x, y) > 0.52 ? 1 : 0;
      add(points, x + (rnd() - 0.5) * 0.08, y + (rnd() - 0.5) * 0.08, l);
    }
  if (name !== 'free')
    for (let i = 0; i < 20; i++) {
      let x = rnd() * 1.8 - 0.9,
        y = rnd() * 1.8 - 0.9,
        l =
          name === 'linear'
            ? x + y * 0.35 > 0
              ? 1
              : 0
            : name === 'xor'
              ? x > 0 === y > 0
                ? 1
                : 0
              : Math.hypot(x, y) > 0.52
                ? 1
                : 0;
      add(testPoints, x, y, l);
    }
  grid = null;
  history = [];
  trained = false;
  prediction = null;
  $('#testButton').disabled = true;
  resetPrediction();
  setMode('draw');
  $$('[data-preset]').forEach((b) =>
    b.classList.toggle('active', b.dataset.preset === name),
  );
  drawPlot();
  drawChart();
  toast(
    name === 'free'
      ? 'Setze jetzt eigene rote und blaue Punkte.'
      : 'Beispiele geladen – jetzt TRAIN AI drücken',
  );
}
$$('[data-preset]').forEach(
  (b) => (b.onclick = () => setPreset(b.dataset.preset)),
);

/** Draw sampled training loss; the text font is read from style.css. */
function drawChart() {
  const w = chart.width,
    h = chart.height;
  chartCtx.clearRect(0, 0, w, h);
  chartCtx.strokeStyle = '#ccd2ce';
  chartCtx.beginPath();
  chartCtx.moveTo(0, h - 15);
  chartCtx.lineTo(w, h - 15);
  chartCtx.stroke();
  if (history.length < 2) return;
  const max = Math.max(...history.map((x) => x.loss), 0.01);
  chartCtx.strokeStyle = '#ef4550';
  chartCtx.lineWidth = 4;
  chartCtx.beginPath();
  history.forEach((p, i) => {
    const x = (i * w) / (history.length - 1),
      y = 8 + (h - 28) * (1 - p.loss / max);
    i ? chartCtx.lineTo(x, y) : chartCtx.moveTo(x, y);
  });
  chartCtx.stroke();
  chartCtx.fillStyle = '#657076';
  chartCtx.font = canvasTextFont(chart);
  chartCtx.fillText('LOSS', 8, 26);
}

/** Send labelled samples and settings to the session's PyTorch backend. */
async function train() {
  const button = $('#train');
  button.classList.add('loading');
  button.innerHTML = '<span>↻</span> LERNT …';
  $('#network').classList.add('training');
  animateFlow();
  try {
    const response = await rpcFetch('/api/train', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        client_id: clientId,
        points,
        test_points: testPoints,
        config: config(),
        reset: $('#restart').checked || !trained,
      }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Training fehlgeschlagen');
    trained = true;
    prediction = null;
    testResults = [];
    revealedTests = 0;
    resetPrediction();
    grid = data.grid;
    gridSize = data.grid_size;
    history = history.concat(data.history).slice(-120);
    $('#epoch').textContent = data.epoch;
    $('#loss').textContent = data.loss.toFixed(3);
    $('#accuracy').textContent = Math.round(data.accuracy * 100) + ' %';
    $('#testAccuracy').textContent = '—';
    $('#parameterCount').textContent = data.parameters;
    drawNetwork(data.inspection);
    setMode('inspect');
    $('#testButton').disabled = false;
    $('#testCard').className = 'test-card';
    $('#testCard strong').textContent =
      currentTask === 'free'
        ? 'Bereit für 20 neue Vorhersagen.'
        : 'Bereit für den objektiven Test.';
    $('#testCard span').textContent =
      currentTask === 'free'
        ? 'Die KI färbt 20 unbekannte Punkte; ohne vorgegebene Regel gibt es keine Trefferquote.'
        : 'Die 20 Testpunkte wurden beim Training nicht verwendet.';
    drawPlot();
    drawChart();
    toast('Fertig! Teste jetzt 20 neue Punkte.');
  } catch (e) {
    toast(e.message);
  } finally {
    $('#network').classList.remove('training');
    button.classList.remove('loading');
    button.innerHTML = '<span>▶</span> TRAIN AI';
  }
}
$('#train').onclick = train;

/** Classify one point and visualize its activations throughout the network. */
async function predictAt(x, y, actual = null) {
  if (!trained) return toast('Trainiere zuerst die KI.');
  prediction = { x, y, label: null };
  const card = $('#predictionCard');
  card.className = 'prediction-card empty';
  card.querySelector('strong').textContent = 'Die KI überlegt …';
  card.querySelector('span').textContent = 'Der Punkt ist noch farblos.';
  drawPlot();
  try {
    const request = rpcFetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ client_id: clientId, x, y }),
    });
    const [response] = await Promise.all([
      request,
      new Promise((resolve) => setTimeout(resolve, 550)),
    ]);
    const data = await response.json();
    if (!response.ok)
      throw new Error(data.error || 'Vorhersage fehlgeschlagen');
    prediction = { x, y, label: data.label };
    card.className = 'prediction-card ' + (data.label ? 'red' : 'blue');
    card.querySelector('strong').textContent =
      `KI sagt: ${data.label ? 'ROT' : 'BLAU'}`;
    card.querySelector('span').textContent =
      actual === null
        ? `${Math.round(data.confidence * 100)} % sicher`
        : `Richtig wäre ${actual ? 'Rot' : 'Blau'} · ${Math.round(data.confidence * 100)} % sicher`;
    drawNetwork(data);
    animateNetwork(data.activations.length);
    drawPlot();
  } catch (e) {
    toast(e.message);
  }
}

/** Inspect a revealed test point, including its ground truth when available. */
function inspectTest(result) {
  predictAt(result.x, result.y, result.actual);
}

/** Highlight successive layers as a teaching aid, not a timing measurement. */
function animateNetwork(layerCount) {
  for (let layer = 0; layer < layerCount; layer++)
    setTimeout(() => {
      $$('.net-node').forEach((n) =>
        n.classList.toggle('signal', +n.dataset.layer === layer),
      );
    }, layer * 330);
  setTimeout(
    () => $$('.net-node').forEach((n) => n.classList.remove('signal')),
    layerCount * 330,
  );
}

/** Restore the empty prediction card before a new training or test run. */
function resetPrediction() {
  const card = $('#predictionCard');
  card.className = 'prediction-card empty';
  card.querySelector('strong').textContent = 'Noch keinen Punkt ausgewählt';
  card.querySelector('span').textContent =
    'Die KI verrät Farbe und Sicherheit.';
}

/**
 * Reveal 20 previously unseen predictions one by one. Presets provide labels
 * for an objective score; free-form data has no external ground-truth rule.
 */
async function runTest() {
  if (!trained) return;
  const unlabeled = currentTask === 'free',
    activePoints = unlabeled ? makeUnlabeledTestPoints() : testPoints;
  const button = $('#testButton');
  button.disabled = true;
  button.textContent = 'FARBLOSE PUNKTE WERDEN GESETZT …';
  try {
    const response = await rpcFetch('/api/test', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        client_id: clientId,
        points: activePoints,
        unlabeled,
      }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Test fehlgeschlagen');
    testResults = data.results;
    revealedTests = 0;
    prediction = null;
    resetPrediction();
    drawPlot();
    $('#testCard strong').textContent = '20 farblose Punkte';
    $('#testCard span').textContent =
      'Die KI entscheidet jetzt nacheinander über ihre Farbe.';
    await new Promise((resolve) => setTimeout(resolve, 700));
    // Keep the adapter's operation lock until every test result is revealed.
    await new Promise((resolve) => {
      const timer = setInterval(() => {
        revealedTests++;
        const current = testResults[revealedTests - 1];
        drawNetwork({
          activations: current.activations,
          weights: data.weights,
        });
        drawPlot();
        if (unlabeled) {
          $('#testCard strong').textContent =
            `${revealedTests} von 20 klassifiziert`;
          $('#testCard span').textContent =
            'Die Punktfarbe zeigt die Vorhersage der KI.';
        } else {
          const correct = testResults
            .slice(0, revealedTests)
            .filter((r) => r.correct).length;
          $('#testCard strong').textContent =
            `${correct} von ${revealedTests} richtig`;
          $('#testCard span').textContent =
            'Punktfarbe = Vorhersage · Grüner Rand = richtig · Gelber Rand = falsch';
        }
        if (revealedTests >= testResults.length) {
          clearInterval(timer);
          $('#testAccuracy').textContent = unlabeled
            ? '—'
            : Math.round(data.accuracy * 100) + ' %';
          $('#testCard').className =
            'test-card ' +
            (!unlabeled && data.accuracy < 0.8 ? 'mixed' : 'success');
          $('#testCard strong').textContent = unlabeled
            ? '20 Punkte klassifiziert'
            : `${data.correct} von ${data.total} richtig`;
          $('#testCard span').textContent =
            'Klicke einen Testpunkt an und verfolge seine Vorhersage im Netz.';
          button.disabled = false;
          button.textContent = '20 FARBLOSE PUNKTE NOCH EINMAL TESTEN';
          resolve();
        }
      }, 260);
    });
  } catch (e) {
    toast(e.message);
    button.disabled = false;
    button.textContent = '20 FARBLOSE PUNKTE TESTEN';
  }
}
$('#testButton').onclick = runTest;
// Animate the four training stages for explanation; computation runs in PyTorch.
let flowTimer;
function animateFlow() {
  clearInterval(flowTimer);
  const steps = ['#forward', '#lossStep', '#backward', '#update'];
  let i = 0;
  steps.forEach((s) => $(s).classList.remove('active'));
  flowTimer = setInterval(() => {
    steps.forEach((s) => $(s).classList.remove('active'));
    $(steps[i++ % 4]).classList.add('active');
  }, 180);
  setTimeout(() => {
    clearInterval(flowTimer);
    steps.forEach((s) => $(s).classList.remove('active'));
  }, 1800);
}

// Connect display controls and model settings to their UI refresh handlers.
$('#codeToggle').onclick = () => {
  const shown = $('#code').classList.toggle('show');
  $('#codeToggle').textContent = shown ? 'Code verbergen' : 'Code zeigen';
};
$$('#layers,#units,#lr,#epochs').forEach((e) => (e.oninput = updateLabels));
$$('#layers,#units,#activation').forEach(
  (e) =>
    (e.onchange = () => {
      trained = false;
      $('#testButton').disabled = true;
      updateLabels();
    }),
);
$$('[data-model]').forEach(
  (button) =>
    (button.onclick = () => {
      const models = {
        linear: { layers: 0, units: 1 },
        small: { layers: 1, units: 4 },
        large: { layers: 2, units: 8 },
      };
      const model = models[button.dataset.model];
      $('#layers').value = model.layers;
      $('#units').value = model.units;
      trained = false;
      $('#testButton').disabled = true;
      updateLabels();
    }),
);

// Apply controlled data problems so visitors can observe their model impact.
function breakIt(kind) {
  if (!points.length)
    return toast('Lade zuerst ein Beispiel oder zeichne Punkte.');
  // Flip every training label; preset test labels retain the original rule.
  if (kind === 'noise') {
    points.forEach((p) => (p[2] = 1 - p[2]));
  }
  if (kind === 'remove') points = points.filter(() => Math.random() > 0.5);
  if (kind === 'imbalance') {
    const one = points.filter((p) => p[2] === 1);
    const zero = points.filter((p) => p[2] === 0);
    points =
      one.length > zero.length
        ? [...one, ...zero.slice(0, Math.max(1, zero.length / 4))]
        : [...zero, ...one.slice(0, Math.max(1, one.length / 4))];
  }
  if (kind === 'outliers') {
    for (let i = 0; i < 8; i++) {
      const x = Math.random() * 1.8 - 0.9,
        y = Math.random() * 1.8 - 0.9;
      points.push([x, y, x + y > 0 ? 0 : 1]);
    }
  }
  actions = [];
  trained = false;
  testResults = [];
  revealedTests = 0;
  $('#testButton').disabled = true;
  drawPlot();
  toast('Daten verändert – trainiere erneut und teste dieselben neuen Fälle!');
}
$$('[data-break]').forEach((b) => (b.onclick = () => breakIt(b.dataset.break)));

/** Show short feedback without interrupting the visitor's interaction. */
function toast(message) {
  const t = $('#toast');
  t.textContent = message;
  t.classList.add('show');
  setTimeout(() => t.classList.remove('show'), 2600);
}

// Render initial settings and data, then keep SVG geometry fitted to its panel.
updateLabels();
drawPlot();
drawChart();
setPreset('xor');
new ResizeObserver(() => drawNetwork(networkInspection)).observe($('#network'));
