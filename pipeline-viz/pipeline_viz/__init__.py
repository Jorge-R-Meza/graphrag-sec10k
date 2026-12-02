"""Pipeline lineage visualizer core — pure pandas/numpy, no graphrag imports.

The Streamlit app (app.py + views/) reads only:
  * a GraphRAG index dir's parquet tables + lancedb embedding tables, and
  * the optional ``pipeline_trace/`` sidecar written by capture/run_capture.py.
"""
