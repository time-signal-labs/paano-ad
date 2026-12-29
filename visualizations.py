"""Plot the sample outputs of the algorithm: the time series of each dataset and their
anomaly scores.

The script reads the CSV files in sample_output, which were returned by the algorithm, and
does not run the model. It saves one figure per dataset next to the CSV file.

Usage:
    python3 visualizations.py
"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Folder of the sample outputs, with one subfolder per dataset
output_dir = Path(__file__).resolve().parent / "sample_output"

# Datasets to plot
datasets = ["univariate", "multivariate"]


def plot(
        df: pd.DataFrame,
        plot_width: int = 800,
        subplot_height: int = 240,
) -> go.Figure:
    """
    Input:
        df : long-format data frame with time, id, value and score
    Output:
        plotly Figure, one subplot per time series, plus one for the anomaly score
    """
    # Define the color palette
    TEXT = "#24292f"  # text
    LINE = "#cecece"  # axis lines
    GRID = "#e8e8e8"  # grid lines
    OBSERVED = "#646464"  # observed values
    SCORE = "#DC3E42"  # anomaly score

    # Group the time series by id and sort them over time
    groups = df.sort_values("time").groupby("id")

    # Create the figure, with one subplot per time series and one for the anomaly score
    num_rows = groups.ngroups + 1
    fig = make_subplots(rows=num_rows, cols=1, shared_xaxes=True, vertical_spacing=0.04)

    # Plot the observed values
    for row, (id, g) in enumerate(groups, start=1):
        fig.add_scatter(
            x=g["time"],
            y=g["value"],
            mode="lines",
            name="Observed",
            legendgroup="Observed",
            showlegend=row == 1,
            line=dict(color=OBSERVED, width=1),
            row=row,
            col=1,
        )
        fig.update_yaxes(title=dict(text=id, font=dict(color=TEXT)), row=row, col=1)

    # Plot the anomaly score, which is the same for all the time series at a given time step
    score = df.groupby("time")["score"].first()
    fig.add_scatter(
        x=score.index,
        y=score.values,
        mode="lines",
        name="Anomaly score",
        line=dict(color=SCORE, width=1),
        row=num_rows,
        col=1,
    )
    fig.update_yaxes(tickformat=".3f", row=num_rows, col=1)

    # Update the figure layout
    axes = dict(mirror=True, linecolor=LINE, gridcolor=GRID, gridwidth=0.5, zeroline=False, tickfont=dict(color=TEXT))
    fig.update_xaxes(type="date", tickformat="%H:%M<br>%b %d", tickangle=0, **axes)
    fig.update_yaxes(**axes)

    fig.update_layout(
        width=plot_width,
        height=subplot_height * num_rows + 100,
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin=dict(t=50, b=50, l=50, r=50),
        legend=dict(
            x=0,
            y=1.0,
            yanchor="bottom",
            orientation="h",
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=TEXT, size=14),
        ),
    )
    return fig


for dataset in datasets:
    # Load the output of the algorithm
    df = pd.read_csv(output_dir / dataset / "test.csv.out", parse_dates=["time"])

    # The timestamps are in UTC: drop the time zone, which the image export cannot handle
    df["time"] = df["time"].dt.tz_localize(None)

    # Save the figure as a PNG image, rendered at twice its size to keep it sharp
    path = output_dir / dataset / "test.png"
    plot(df).write_image(path, scale=2)
    print(f"Figure saved to {path.relative_to(output_dir.parent)}")
