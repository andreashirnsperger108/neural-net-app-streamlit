/**
 * Browser UI for the PyTorch edition of TRAIN ME.
 *
 * This file owns visitor interaction and all canvas/SVG rendering. Model
 * operations are delegated to the local Python server through /api/train,
 * /api/predict, and /api/test.
 */

// DOM references and UI state shared by the interaction handlers.
const $ = (q) => document.querySelector(q);
const $$ = (q) => [...document.querySelectorAll(q)];
const plot = $('#plot'), ctx = plot.getContext('2d');
const chart = $('#lossChart'), chartCtx = chart.getContext('2d');
let points = [], testPoints = [], actions = [], grid = null, gridSize = 45;
let interactionMode = 'draw', currentTask = 'xor', history = [], trained = false, prediction = null;
let testResults = [], revealedTests = 0;
const clientId = crypto.randomUUID ? crypto.randomUUID() : String(Math.random());

function value(id) { return $(id).value; }
/** Read the current model and training controls in API-ready form. */
function config() {
  return {layers:+value('#layers'), units:+value('#units'), activation:value('#activation'),
    learning_rate:10 ** +value('#lr'), epochs:+value('#epochs')};
}
function updateLabels() {
  $('#layersOut').value = value('#layers'); $('#unitsOut').value = value('#units');
  $('#epochsOut').value = value('#epochs'); $('#lrOut').value = (10 ** +value('#lr')).toFixed(4).replace(/0+$/, '').replace(/\.$/, '');
  drawNetwork();
}
/** Render the selected architecture and, when available, live model values. */
function drawNetwork(inspection=null) {
  const n = $('#network');
  const sizes = [2, ...Array(+value('#layers')).fill(+value('#units')), 1];
  const shown=sizes.map(size=>Math.min(size,10)), width=620, height=410;
  const positions=shown.map((count,layer)=>Array.from({length:count},(_,node)=>({x:62+layer*(width-124)/Math.max(1,sizes.length-1),y:42+(node+1)*(height-104)/(count+1)})));
  let edges='',nodes='';
  for(let layer=0;layer<positions.length-1;layer++)for(let i=0;i<positions[layer].length;i++)for(let j=0;j<positions[layer+1].length;j++){
    const weight=inspection?.weights?.[layer]?.[j]?.[i];const color=weight===undefined?'#9aa5a2':weight>=0?'#ef4550':'#1276d2';const thick=weight===undefined ? 1.2 : Math.min(6,1+Math.abs(weight)*2.3);
    edges+=`<line class="net-edge" x1="${positions[layer][i].x}" y1="${positions[layer][i].y}" x2="${positions[layer+1][j].x}" y2="${positions[layer+1][j].y}" stroke="${color}" stroke-width="${thick}"/>`;
  }
  positions.forEach((layerNodes,layer)=>{layerNodes.forEach((p,index)=>{const activation=inspection?.activations?.[layer]?.[index];let fill='#bcebdd';if(activation!==undefined){if(layer===positions.length-1)fill=activation>=.5?'#ef4550':'#1276d2';else{const intensity=Math.min(.75,.18+Math.abs(activation)*.35);fill=activation>=0?`rgba(255,216,73,${intensity})`:`rgba(18,118,210,${intensity})`}}nodes+=`<circle class="net-node" data-layer="${layer}" cx="${p.x}" cy="${p.y}" r="${layer===positions.length-1?22:15}" fill="${fill}"/>`;if(activation!==undefined)nodes+=`<text x="${p.x}" y="${p.y+4}" text-anchor="middle" font-size="10" font-weight="900">${Number(activation).toFixed(1)}</text>`});const label=layer===0?'EINGABE':layer===positions.length-1?'AUSGABE':`HIDDEN LAYER ${layer}${sizes[layer]>10?' · '+sizes[layer]+' N':''}`;nodes+=`<text class="net-label" x="${layerNodes[0].x}" y="393">${label}</text>`});
  n.innerHTML=`<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Neuronales Netz">${edges}${nodes}</svg>`;
  const parameters=sizes.slice(1).reduce((sum,size,index)=>sum+size*(sizes[index]+1),0);$('#parameterCount').textContent=parameters;
}
/** Draw training samples, the learned decision surface, and test predictions. */
function drawPlot() {
  const w=plot.width,h=plot.height; ctx.clearRect(0,0,w,h); ctx.fillStyle='#eef1ed';ctx.fillRect(0,0,w,h);
  if(grid){const cell=w/gridSize;for(let r=0;r<gridSize;r++)for(let c=0;c<gridSize;c++){const p=grid[r*gridSize+c];const a=.10+Math.abs(p-.5)*.42;ctx.fillStyle=p>.5?`rgba(239,69,80,${a})`:`rgba(18,118,210,${a})`;ctx.fillRect(c*cell,r*cell,cell+1,cell+1)}}
  ctx.strokeStyle='rgba(23,33,38,.12)';ctx.lineWidth=1;
  for(let i=1;i<10;i++){ctx.beginPath();ctx.moveTo(i*w/10,0);ctx.lineTo(i*w/10,h);ctx.stroke();ctx.beginPath();ctx.moveTo(0,i*h/10);ctx.lineTo(w,i*h/10);ctx.stroke()}
  ctx.strokeStyle='rgba(23,33,38,.5)';ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(w/2,0);ctx.lineTo(w/2,h);ctx.moveTo(0,h/2);ctx.lineTo(w,h/2);ctx.stroke();
  function dot(p){const x=(p[0]+1)*w/2,y=(1-p[1])*h/2;ctx.beginPath();ctx.arc(x,y,9,0,Math.PI*2);ctx.fillStyle=p[2]?'#ef4550':'#1276d2';ctx.fill();ctx.lineWidth=2;ctx.strokeStyle='#172126';ctx.stroke()}
  points.forEach(dot);
  testResults.forEach((result,index)=>{const x=(result.x+1)*w/2,y=(1-result.y)*h/2,revealed=index<revealedTests,known=result.correct!==null&&result.correct!==undefined;ctx.beginPath();ctx.arc(x,y,12,0,Math.PI*2);ctx.fillStyle=revealed?(result.predicted?'#ef4550':'#1276d2'):'#c6cbc9';ctx.fill();ctx.lineWidth=5;ctx.strokeStyle=revealed&&known?(result.correct?'#20a36b':'#ffcf33'):'#fff';ctx.stroke();ctx.lineWidth=1.5;ctx.strokeStyle='#172126';ctx.stroke();if(revealed&&known){ctx.fillStyle='#172126';ctx.font='bold 14px sans-serif';ctx.fillText(result.correct?'✓':'×',x+12,y-11)}});
  if(prediction){const x=(prediction.x+1)*w/2,y=(1-prediction.y)*h/2;ctx.beginPath();ctx.arc(x,y,18,0,Math.PI*2);ctx.fillStyle=prediction.label===null?'#c6cbc9':prediction.label?'#ef4550':'#1276d2';ctx.fill();ctx.lineWidth=7;ctx.strokeStyle='#fff';ctx.stroke();ctx.lineWidth=2;ctx.strokeStyle='#172126';ctx.stroke()}
  $('#emptyHint').style.display=points.length?'none':'grid';
}
plot.addEventListener('contextmenu',e=>e.preventDefault());
plot.addEventListener('pointerdown', e => {
  e.preventDefault(); const rect=plot.getBoundingClientRect(); const x=2*(e.clientX-rect.left)/rect.width-1,y=1-2*(e.clientY-rect.top)/rect.height;
  if(interactionMode==='inspect'){const nearest=testResults.slice(0,revealedTests).map(r=>({r,d:Math.hypot(r.x-x,r.y-y)})).sort((a,b)=>a.d-b.d)[0];if(nearest&&nearest.d<.08){inspectTest(nearest.r);return}predictAt(x,y);return}
  points.push([x,y,e.button===2?1:0]);actions.push('train');prediction=null;trained=false;testResults=[];revealedTests=0;$('#testButton').disabled=true;drawPlot();
});
function setMode(mode){interactionMode=mode;$('#canvasHelp').textContent=mode==='draw'?'Linksklick = blau · Rechtsklick = rot':'Klicke auf einen Punkt oder frei in die Fläche und beobachte das Netz.';$('#editData').textContent=mode==='draw'?'✓ Punkte werden bearbeitet':'✎ Eigene Punkte ergänzen';}
$('#editData').onclick=()=>setMode('draw');
$('#undo').onclick=()=>{if(actions.pop()==='train')points.pop();prediction=null;drawPlot()};
$('#clear').onclick=()=>{points=[];testPoints=[];actions=[];grid=null;history=[];trained=false;prediction=null;testResults=[];revealedTests=0;currentTask='free';$('#testButton').disabled=true;resetPrediction();setMode('draw');drawPlot();drawChart()};

// Presets are deterministic so visitors can compare architectures fairly.
function seeded(seed){return()=>{seed=(seed*1664525+1013904223)%4294967296;return seed/4294967296}}
function makeUnlabeledTestPoints(){const rnd=seeded(Date.now()>>>0);return Array.from({length:20},()=>[rnd()*1.8-.9,rnd()*1.8-.9,null])}
function setPreset(name){const rnd=seeded(42);currentTask=name;points=[];testPoints=[];actions=[];testResults=[];revealedTests=0;
  const add=(dest,x,y,l)=>dest.push([Math.max(-.96,Math.min(.96,x)),Math.max(-.96,Math.min(.96,y)),l]);
  if(name!=='free')for(let i=0;i<36;i++){let x=rnd()*1.8-.9,y=rnd()*1.8-.9,l;
    if(name==='linear')l=x+y*.35>0?1:0;else if(name==='xor')l=(x>0)===(y>0)?1:0;else l=Math.hypot(x,y)>.52?1:0;
    add(points,x+(rnd()-.5)*.08,y+(rnd()-.5)*.08,l);
  }
  if(name!=='free')for(let i=0;i<20;i++){let x=rnd()*1.8-.9,y=rnd()*1.8-.9,l=name==='linear'?(x+y*.35>0?1:0):name==='xor'?((x>0)===(y>0)?1:0):(Math.hypot(x,y)>.52?1:0);add(testPoints,x,y,l)}
  grid=null;history=[];trained=false;prediction=null;$('#testButton').disabled=true;resetPrediction();setMode('draw');$$('[data-preset]').forEach(b=>b.classList.toggle('active',b.dataset.preset===name));drawPlot();drawChart();toast(name==='free'?'Setze jetzt eigene rote und blaue Punkte.':'Beispiele geladen – jetzt TRAIN AI drücken');
}
$$('[data-preset]').forEach(b=>b.onclick=()=>setPreset(b.dataset.preset));

function drawChart(){const w=chart.width,h=chart.height;chartCtx.clearRect(0,0,w,h);chartCtx.strokeStyle='#ccd2ce';chartCtx.beginPath();chartCtx.moveTo(0,h-15);chartCtx.lineTo(w,h-15);chartCtx.stroke();if(history.length<2)return;const max=Math.max(...history.map(x=>x.loss),.01);chartCtx.strokeStyle='#ef4550';chartCtx.lineWidth=4;chartCtx.beginPath();history.forEach((p,i)=>{const x=i*w/(history.length-1),y=8+(h-28)*(1-p.loss/max);i?chartCtx.lineTo(x,y):chartCtx.moveTo(x,y)});chartCtx.stroke();chartCtx.fillStyle='#657076';chartCtx.font='18px monospace';chartCtx.fillText('LOSS',8,22)}
/** Send labelled samples and settings to the PyTorch training endpoint. */
async function train(){const button=$('#train');button.classList.add('loading');button.innerHTML='<span>↻</span> LERNT …';$('#network').classList.add('training');animateFlow();
  try{const response=await rpcFetch('/api/train',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({client_id:clientId,points,test_points:testPoints,config:config(),reset:$('#restart').checked||!trained})});const data=await response.json();if(!response.ok)throw new Error(data.error||'Training fehlgeschlagen');
    trained=true;prediction=null;testResults=[];revealedTests=0;resetPrediction();grid=data.grid;gridSize=data.grid_size;history=history.concat(data.history).slice(-120);$('#epoch').textContent=data.epoch;$('#loss').textContent=data.loss.toFixed(3);$('#accuracy').textContent=Math.round(data.accuracy*100)+' %';$('#testAccuracy').textContent='—';$('#parameterCount').textContent=data.parameters;drawNetwork(data.inspection);setMode('inspect');$('#testButton').disabled=false;$('#testCard').className='test-card';$('#testCard strong').textContent=currentTask==='free'?'Bereit für 20 neue Vorhersagen.':'Bereit für den objektiven Test.';$('#testCard span').textContent=currentTask==='free'?'Die KI färbt 20 unbekannte Punkte; ohne vorgegebene Regel gibt es keine Trefferquote.':'Die 20 Testpunkte wurden beim Training nicht verwendet.';drawPlot();drawChart();toast('Fertig! Teste jetzt 20 neue Punkte.');
  }catch(e){toast(e.message)}finally{$('#network').classList.remove('training');button.classList.remove('loading');button.innerHTML='<span>▶</span> TRAIN AI'}
}
$('#train').onclick=train;
/** Classify one point and visualize its activations throughout the network. */
async function predictAt(x,y,actual=null){if(!trained)return toast('Trainiere zuerst die KI.');prediction={x,y,label:null};const card=$('#predictionCard');card.className='prediction-card empty';card.querySelector('strong').textContent='Die KI überlegt …';card.querySelector('span').textContent='Der Punkt ist noch farblos.';drawPlot();
  try{const request=rpcFetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({client_id:clientId,x,y})});const [response]=await Promise.all([request,new Promise(resolve=>setTimeout(resolve,550))]);const data=await response.json();if(!response.ok)throw new Error(data.error||'Vorhersage fehlgeschlagen');prediction={x,y,label:data.label};card.className='prediction-card '+(data.label?'red':'blue');card.querySelector('strong').textContent=`KI sagt: ${data.label?'ROT':'BLAU'}`;card.querySelector('span').textContent=actual===null?`${Math.round(data.confidence*100)} % sicher`:`Richtig wäre ${actual?'Rot':'Blau'} · ${Math.round(data.confidence*100)} % sicher`;drawNetwork(data);animateNetwork(data.activations.length);drawPlot()}catch(e){toast(e.message)}}
function inspectTest(result){predictAt(result.x,result.y,result.actual)}
function animateNetwork(layerCount){for(let layer=0;layer<layerCount;layer++)setTimeout(()=>{$$('.net-node').forEach(n=>n.classList.toggle('signal',+n.dataset.layer===layer))},layer*330);setTimeout(()=>$$('.net-node').forEach(n=>n.classList.remove('signal')),layerCount*330)}
function resetPrediction(){const card=$('#predictionCard');card.className='prediction-card empty';card.querySelector('strong').textContent='Noch keinen Punkt ausgewählt';card.querySelector('span').textContent='Die KI verrät Farbe und Sicherheit.'}
/**
 * Reveal 20 previously unseen predictions one by one. Presets provide labels
 * for an objective score; free-form data has no external ground-truth rule.
 */
async function runTest(){
  if(!trained)return;
  const unlabeled=currentTask==='free',activePoints=unlabeled?makeUnlabeledTestPoints():testPoints;
  const button=$('#testButton');button.disabled=true;button.textContent='FARBLOSE PUNKTE WERDEN GESETZT …';
  try{
    const response=await rpcFetch('/api/test',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({client_id:clientId,points:activePoints,unlabeled})});
    const data=await response.json();if(!response.ok)throw new Error(data.error||'Test fehlgeschlagen');
    testResults=data.results;revealedTests=0;prediction=null;resetPrediction();drawPlot();$('#testCard strong').textContent='20 farblose Punkte';$('#testCard span').textContent='Die KI entscheidet jetzt nacheinander über ihre Farbe.';
    await new Promise(resolve=>setTimeout(resolve,700));
    await new Promise(resolve=>{const timer=setInterval(()=>{revealedTests++;const current=testResults[revealedTests-1];drawNetwork({activations:current.activations,weights:data.weights});drawPlot();
      if(unlabeled){$('#testCard strong').textContent=`${revealedTests} von 20 klassifiziert`;$('#testCard span').textContent='Die Punktfarbe zeigt die Vorhersage der KI.'}
      else{const correct=testResults.slice(0,revealedTests).filter(r=>r.correct).length;$('#testCard strong').textContent=`${correct} von ${revealedTests} richtig`;$('#testCard span').textContent='Punktfarbe = Vorhersage · Grüner Rand = richtig · Gelber Rand = falsch'}
      if(revealedTests>=testResults.length){clearInterval(timer);$('#testAccuracy').textContent=unlabeled?'—':Math.round(data.accuracy*100)+' %';$('#testCard').className='test-card '+(!unlabeled&&data.accuracy<.8?'mixed':'success');$('#testCard strong').textContent=unlabeled?'20 Punkte klassifiziert':`${data.correct} von ${data.total} richtig`;$('#testCard span').textContent='Klicke einen Testpunkt an und verfolge seine Vorhersage im Netz.';button.disabled=false;button.textContent='20 FARBLOSE PUNKTE NOCH EINMAL TESTEN';resolve()}
    },260);});
  }catch(e){toast(e.message);button.disabled=false;button.textContent='20 FARBLOSE PUNKTE TESTEN'}
}
$('#testButton').onclick=runTest;
let flowTimer;function animateFlow(){clearInterval(flowTimer);const steps=['#forward','#lossStep','#backward','#update'];let i=0;steps.forEach(s=>$(s).classList.remove('active'));flowTimer=setInterval(()=>{steps.forEach(s=>$(s).classList.remove('active'));$(steps[i++%4]).classList.add('active')},180);setTimeout(()=>{clearInterval(flowTimer);steps.forEach(s=>$(s).classList.remove('active'))},1800)}
$('#codeToggle').onclick=()=>{const shown=$('#code').classList.toggle('show');$('#codeToggle').textContent=shown?'Code verbergen':'Code zeigen'};
$$('#layers,#units,#lr,#epochs').forEach(e=>e.oninput=updateLabels);$$('#layers,#units,#activation').forEach(e=>e.onchange=()=>{trained=false;$('#testButton').disabled=true});
$$('[data-model]').forEach(button=>button.onclick=()=>{const models={linear:{layers:0,units:1,hint:'Ohne versteckte Schicht ist nur eine gerade Entscheidungsgrenze möglich.'},small:{layers:1,units:4,hint:'Vier versteckte Neuronen können einfache nichtlineare Grenzen kombinieren.'},large:{layers:2,units:8,hint:'Zwei Schichten verarbeiten die Eingabe in mehreren Abstraktionsstufen.'}};const model=models[button.dataset.model];$('#layers').value=model.layers;$('#units').value=model.units;$$('[data-model]').forEach(b=>b.classList.remove('active'));button.classList.add('active');$('#architectureHint').textContent=model.hint;trained=false;$('#testButton').disabled=true;updateLabels()});

// Apply controlled data problems so visitors can observe their model impact.
function breakIt(kind){if(!points.length)return toast('Lade zuerst ein Beispiel oder zeichne Punkte.');
  if(kind==='noise'){points.forEach(p=>p[2]=1-p[2])}
  if(kind==='remove')points=points.filter(()=>Math.random()>.5);
  if(kind==='imbalance'){const one=points.filter(p=>p[2]===1);const zero=points.filter(p=>p[2]===0);points=(one.length>zero.length?[...one,...zero.slice(0,Math.max(1,zero.length/4))]:[...zero,...one.slice(0,Math.max(1,one.length/4))])}
  if(kind==='outliers'){for(let i=0;i<8;i++){const x=Math.random()*1.8-.9,y=Math.random()*1.8-.9;points.push([x,y,(x+y>0)?0:1])}}
  actions=[];trained=false;testResults=[];revealedTests=0;$('#testButton').disabled=true;drawPlot();toast('Daten verändert – trainiere erneut und teste dieselben neuen Fälle!');
}
$$('[data-break]').forEach(b=>b.onclick=()=>breakIt(b.dataset.break));
function toast(message){const t=$('#toast');t.textContent=message;t.classList.add('show');setTimeout(()=>t.classList.remove('show'),2600)}
updateLabels();drawPlot();drawChart();setPreset('xor');
