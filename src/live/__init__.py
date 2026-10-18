"""
src.live
========
Live traffic demo layer, added for the in-person project demonstration
requested by the course instructor: *"show a live demo of a device sending
network requests, with the system identifying and classifying them as
Normal or malicious in real time."*

This package does NOT change the core ML pipeline (CICIDS-2017, preprocessing,
SMOTE, Random Forest + XGBoost Voting Ensemble, SHAP) in any way — it is a
thin real-time front-end that feeds genuinely-measured local network
activity through the *exact same* trained artifacts and `ThreatPredictor`
used by the batch-CSV dashboard tab.

Modules
-------
demo_server       A minimal local Flask "victim" server (loopback only).
traffic_generator Generates real local TCP/HTTP traffic: normal client
                  sessions plus labeled attack simulations (port scan,
                  flood, brute force, web attack) — all confined to
                  127.0.0.1 for safety.
flow_tracker      Converts measured socket/HTTP-level statistics (real
                  timings, byte counts, ports, request rates) for each
                  simulated session into a CICIDS-2017-schema feature
                  vector the trained model can classify.
live_engine       Orchestrates background capture/generation threads,
                  runs each flow through the trained Voting Ensemble via
                  ThreatPredictor, and exposes a thread-safe live feed for
                  the Streamlit dashboard to poll.
"""
