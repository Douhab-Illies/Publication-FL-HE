FROM python:3.12-slim
# scapy sniffs via AF_PACKET raw sockets (CAP_NET_RAW); we use a Python-side lfilter, so libpcap is not required.
RUN pip install --no-cache-dir scapy numpy
WORKDIR /app
COPY vitals.py orchestrator.py /app/
ENTRYPOINT ["python", "orchestrator.py"]
