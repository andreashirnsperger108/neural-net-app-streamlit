"""Network diagram with real weights and activations, rendered by Plotly."""
import plotly.graph_objects as go


def network_figure(inspection, dims=None):
    neutral = inspection is None
    if neutral:
        dims = dims or [2, 4, 1]
        inspection = {'activations': [[0.0] * size for size in dims],
                      'weights': [[[0.0] * source for _ in range(target)]
                                  for source, target in zip(dims, dims[1:])]}
    activations, weights = inspection['activations'], inspection['weights']
    positions = [[(layer, 0.5 if len(values) == 1 else .5 + (i - (len(values)-1)/2) * min(.12, .75/(len(values)-1))) for i in range(len(values))]
                 for layer, values in enumerate(activations)]
    fig = go.Figure()
    for layer, matrix in enumerate(weights):
        for target, row in enumerate(matrix):
            for source, weight in enumerate(row):
                x0, y0 = positions[layer][source]
                x1, y1 = positions[layer + 1][target]
                fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode='lines',
                    line={'color': '#ccd2ce' if neutral else 'rgba(230,75,85,.25)' if weight >= 0 else 'rgba(25,118,210,.25)',
                          'width': 1 if neutral else min(3, 0.4 + abs(weight))},
                    text=['Verbindung · noch nicht trainiert' if neutral else f'Gewicht: {weight:.3f}'] * 2, hoverinfo='text', showlegend=False))
    for layer, values in enumerate(activations):
        name = 'Eingabe' if layer == 0 else 'P(Rot)' if layer == len(activations) - 1 else f'Schicht {layer}'
        fig.add_trace(go.Scatter(x=[p[0] for p in positions[layer]], y=[p[1] for p in positions[layer]],
            mode='markers', marker={'size': 36 if layer == len(activations)-1 else max(8, min(25, 240 / len(values))), 'color': '#bcebdd' if neutral else values,
                                   'colorscale': 'RdBu_r', 'cmin': -1, 'cmax': 1,
                                   'line': {'width': 1, 'color': '#17253c'}},
            text=[f'{name}, Neuron {i + 1}' + ('' if neutral else f': {v:.3f}') for i, v in enumerate(values)],
            hoverinfo='text', showlegend=False))
    fig.update_layout(height=390, margin={'l': 28, 'r': 28, 't': 25, 'b': 40},
        xaxis={'tickvals': list(range(len(activations))), 'ticktext': ['Eingabe'] +
               [f'Schicht {i}' for i in range(1, len(activations)-1)] + ['Ausgabe'], 'fixedrange': True,
               'range': [-.18, len(activations)-.82], 'showgrid': False, 'zeroline': False,
               'tickfont': {'family': 'monospace', 'size': 10, 'color': '#657076'}},
        yaxis={'visible': False, 'fixedrange': True, 'range': [0, 1]}, paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)')
    return fig
