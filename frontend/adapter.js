/** Small hosting adaptations; the exhibit implementation remains in app.js. */
$('#train').onclick = () => withLabOperation(() => {
  if ($('#restart').checked || !trained) history = [];
  return train();
});
$('#testButton').onclick = () => withLabOperation(runTest);
const originalPredictAt = predictAt;
predictAt = (...args) => withLabOperation(() => originalPredictAt(...args));
// A removed point invalidates the model just like an added point does.
const originalUndo = $('#undo').onclick;
$('#undo').onclick = () => {
  if (actions.length) trained = false;
  originalUndo();
};
const originalDrawPlot = drawPlot;
drawPlot = (...args) => {
  if (!trained) {
    grid = null;
    history = [];
    testResults = [];
    revealedTests = 0;
    $('#testButton').disabled = true;
    for (const selector of ['#epoch', '#loss', '#accuracy', '#testAccuracy']) $(selector).textContent = '—';
    resetPrediction();
    drawNetwork();
    drawChart();
  }
  originalDrawPlot(...args);
  $('#pointCount').textContent = `${points.length} Trainingspunkte`;
};
$('#resetVisitor').onclick = () => withLabOperation(async () => {
  const response = await rpcFetch('/api/reset');
  const data = await response.json();
  if (!response.ok) return toast(data.error);
  window.location.reload();
});
drawPlot();
