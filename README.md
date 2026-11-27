# Global Development Dashboard

An interactive Streamlit dashboard for exploring how income, health care, health outcomes and CO₂ emissions relate across 195 countries. Countries are grouped into *Developed* and *Developing* with K-means clustering, and the charts are linked: select a group of countries in one plot and the rest of the dashboard follows.

Built as part of the Visual Data Science course at TU Wien.

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.52-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Plotly](https://img.shields.io/badge/Plotly-5.18-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/python/)
[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/muhamad247/global-development-dashboard?quickstart=1)

![Selecting countries in a scatter plot filters the map, the KPIs and the other charts](docs/demo.gif)

<sub>Dragging a box over the bottom of the GDP vs. life expectancy chart selects 15 countries, all in Sub-Saharan Africa. The map, the KPI row and the other charts switch to that selection, and the reset button in the sidebar brings everything back.</sub>

## What's in the dashboard

| View | What it shows |
|---|---|
| KPI row | Number of countries, average life expectancy, infant mortality and physicians per 1,000 for the countries currently in view |
| World map | Life expectancy by country |
| Economic development vs. health outcomes | GDP (log scale) against life expectancy, bubble size = population |
| Healthcare system performance | Physicians per 1,000 people against infant mortality |
| Economic activity vs. environmental impact | GDP against CO₂ emissions on log–log axes, with the US, China, India, Germany and Japan labelled |
| Top 10 rankings | Highest life expectancy and highest infant mortality |
| Developed vs. developing | Cluster averages for GDP, life expectancy, physicians and infant mortality |
| Country table | Searchable table of the key indicators |

The sidebar filters by development status, GDP range and life expectancy range.

<p align="center">
  <img src="docs/charts.png" width="49%" alt="GDP vs. CO2 emissions and the top 10 rankings">
  <img src="docs/comparison-and-table.png" width="49%" alt="Developed vs. developing comparison and the country table">
</p>

## How the linking works

The three scatter plots are rendered with `st.plotly_chart(..., on_select="rerun")`. A box or lasso selection triggers a rerun, and the selected country names are stored in `st.session_state.selected_countries`.

Each run then works with two versions of the data:

- `df_filtered` has only the sidebar filters applied. The scatter plots use it, so every point stays visible and the selected countries are drawn on top in gold.
- `df_display` has the sidebar filters and the selection applied. The map, KPIs, rankings, cluster comparison and table use it.

## Data

| File | Content |
|---|---|
| `world_data_2023_cleaned.csv` | 195 countries × 35 indicators (demographics, economy, health, education, environment), based on the [Global Country Information Dataset 2023](https://www.kaggle.com/datasets/nelgiriyewithana/countries-of-the-world-2023) from Kaggle, with standardised column names |
| `cluster_assignments_comparison_named.csv` | K-means cluster labels for 185 countries, for k = 2 (*Developed* / *Developing*) and k = 4. The dashboard uses the k = 2 labels. |

The clustering itself was done in a separate analysis step that isn't part of this repository. The cluster file also holds the four indicators the dashboard focuses on (GDP, life expectancy, physicians per 1,000 and infant mortality). Ten countries, for example Monaco, Liechtenstein and South Sudan, have gaps in these indicators and no cluster label, so they don't appear in the charts that are coloured by cluster.

## Running it

**In the browser:** click *Open in GitHub Codespaces* above. The dev container installs the dependencies and starts the dashboard on port 8501.

**Locally** (Python 3.11 or newer):

```bash
git clone https://github.com/muhamad247/global-development-dashboard.git
cd global-development-dashboard
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run dashboard_app.py
```

The dashboard opens at http://localhost:8501.

## Project structure

```
├── dashboard_app.py                          # Streamlit app
├── world_data_2023_cleaned.csv               # country indicators
├── cluster_assignments_comparison_named.csv  # K-means cluster labels
├── requirements.txt
├── .devcontainer/devcontainer.json           # Codespaces / dev container setup
└── docs/                                     # screenshots and demo GIF for this README
```
