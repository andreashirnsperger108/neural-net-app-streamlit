/** Transport only: keep the original exhibit's DOM, canvases and UI state alive. */
(() => {
  let ready = false, sequence = Promise.resolve(), lastHeight = 0;
  const pending = new Map();
  function send(type, data) {
    window.parent.postMessage({isStreamlitMessage: true, type, ...data}, '*');
  }
  function resize() {
    // Measure content, not the iframe's viewport (which would grow indefinitely).
    const height = Math.ceil(document.body.getBoundingClientRect().height);
    if (height !== lastHeight) {
      lastHeight = height;
      send('streamlit:setFrameHeight', {height});
    }
  }
  window.addEventListener('message', event => {
    if (event.source !== window.parent || event.data?.type !== 'streamlit:render') return;
    ready = true;
    const response = event.data.args?.response;
    const request = response && pending.get(response.id);
    if (request) {
      pending.delete(response.id);
      clearTimeout(request.timeout);
      request.resolve({ok: response.ok, json: async () => response.data});
    }
    resize();
  });
  window.rpcFetch = (url, options = {}) => {
    const operation = url.replace('/api/', '');
    const payload = JSON.parse(options.body || '{}');
    const perform = () => new Promise((resolve, reject) => {
      if (!ready) return reject(new Error('Streamlit verbindet sich noch. Bitte kurz warten.'));
      const id = crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random()}`;
      const timeout = setTimeout(() => {
        pending.delete(id);
        reject(new Error('Keine Antwort vom Server. Bitte lade die App neu.'));
      }, 120000);
      pending.set(id, {resolve, reject, timeout});
      send('streamlit:setComponentValue', {value: {id, operation, payload}, dataType: 'json'});
    });
    // A component has one return value; serialize requests so none are overwritten.
    const result = sequence.then(perform);
    sequence = result.catch(() => {});
    return result;
  };
  window.withLabOperation = async action => {
    if (document.body.dataset.busy === 'true') return;
    const main = document.querySelector('main');
    document.body.dataset.busy = 'true';
    main.inert = true;
    try { return await action(); }
    finally { main.inert = false; delete document.body.dataset.busy; }
  };
  window.addEventListener('load', () => {
    document.body.dataset.componentInstance = crypto.randomUUID ? crypto.randomUUID() : String(Math.random());
    new ResizeObserver(resize).observe(document.body);
    send('streamlit:componentReady', {apiVersion: 1});
    resize();
  });
})();
