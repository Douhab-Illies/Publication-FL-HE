# WUSTL-EHMS-2020

`flhe download` puts `wustl-ehms-2020.csv` here (3,946,888 bytes, 16,318 flows, 2,046 attacks) and checks its SHA-256:

    8359da96154fa60247df9d75e52d232077acb9886c09c36de2a0aaaee6cf2c25

Source: <https://www.cse.wustl.edu/~jain/ehms/index.html>. When that server does not answer, the command falls back on
the Internet Archive's copy of the same file. The CSV is not versioned in this repository.

Reference: A. A. Hady, A. Ghubaish, T. Salman, D. Unal and R. Jain, "Intrusion Detection System for Healthcare Systems
Using Medical and Network Data: A Comparison Study," IEEE Access, vol. 8, pp. 106576-106584, 2020.

## Second-dataset controls (C3), optional, not versioned

Two real IoMT *network* datasets are used only as per-attack difficulty controls (no biometrics, so neither replicates
the stealthy MITM-spoofing case). Both are large and git-ignored; download them by hand and place as below, then run
`flhe contrib generalize --flows <path>` (auto-detected).

- **IoMT-TrafficData** — Zenodo DOI 10.5281/zenodo.8116338 (`ML-Based IDS IoMT.zip`). Inside it, the flow-level file is
  `Dataset & Captures/Datasets/IP-Based/Flows/IP-Based Flows Dataset.csv`; place it at
  `data/IoMT-TrafficData/extracted/flows.csv` (3.24M flows; `traffic` = attack family, `is_attack` = 0/1).
  Areia, Bispo, Santos, Costa, "IoMT-TrafficData" (2023).
- **CICIoMT2024** — <https://www.unb.ca/cic/datasets/iomt-dataset-2024.html>. Extract the per-capture feature CSVs to
  `data/ciciomt2024/extracted/WiFI_and_MQTT/attacks/csv/test/` (45 CICFlowMeter features; class = filename).
  Dadkhah et al., "CICIoMT2024," Internet of Things (2024).
