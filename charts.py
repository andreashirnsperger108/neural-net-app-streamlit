"""Network diagram with real weights and activations, rendered by Plotly."""
import plotly.graph_objects as go


def network_figure(inspection):
    activations, weights = inspection['activations'], inspection['weights']
    positions = [[(layer, (i + 1) / (len(values) + 1)) for i in range(len(values))]
                 for layer, values in enumerate(activations)]
    fig = go.Figure()
    for layer, matrix in enumerate(weights):
        for target, row in enumerate(matrix):
            for source, weight in enumerate(row):
                x0, y0 = positions[layer][source]
                x1, y1 = positions[layer + 1][target]
                fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode='lines',
                    line={'color': 'rgba(230,75,85,.25)' if weight >= 0 else 'rgba(25,118,210,.25)',
                          'width': min(3, 0.4 + abs(weight))},
                    text=[f'Gewicht: {weight:.3f}'] * 2, hoverinfo='text', showlegend=False))
    for layer, values in enumerate(activations):
        name = 'Eingabe' if layer == 0 else 'P(Rot)' if layer == len(activations) - 1 else f'Schicht {layer}'
        fig.add_trace(go.Scatter(x=[p[0] for p in positions[layer]], y=[p[1] for p in positions[layer]],
            mode='markers', marker={'size': max(8, min(30, 240 / len(values))), 'color': values,
                                   'colorscale': 'RdBu_r', 'cmin': -1, 'cmax': 1,
                                   'line': {'width': 1, 'color': '#17253c'}},
            text=[f'{name}, Neuron {i + 1}: {v:.3f}' for i, v in enumerate(values)],
            hoverinfo='text', showlegend=False))
    fig.update_layout(height=360, margin={'l': 10, 'r': 10, 't': 15, 'b': 30},
        xaxis={'tickvals': list(range(len(activations))), 'ticktext': ['Eingabe'] +
               [f'Schicht {i}' for i in range(1, len(activations)-1)] + ['P(Rot)'], 'fixedrange': True},
        yaxis={'visible': False, 'fixedrange': True}, paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)')
    return fig
