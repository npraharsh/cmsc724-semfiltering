# PostgreSQL 17 + pgvector + PL/Python.
#
# The base image already has pgvector. We only add the PL/Python language
# package (it pulls in Python 3.11 from Debian bookworm). No pip packages
# are installed: the semfilter code uses only the Python standard library
# and is mounted into the container at /opt/semfilter by docker-compose.
FROM pgvector/pgvector:pg17

RUN apt-get update \
    && apt-get install -y --no-install-recommends postgresql-plpython3-17 \
    && rm -rf /var/lib/apt/lists/*

# Let the PostgreSQL server's Python find the mounted package.
ENV PYTHONPATH=/opt/semfilter
