# The simulator and the commands. The trace is fetched at run time and checked.
FROM python:3.15-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev make && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY Makefile pyproject.toml README.md LICENSE ./
COPY csrc ./csrc
COPY src ./src
RUN make && pip wheel --no-deps --wheel-dir /wheels .

FROM python:3.15-slim
RUN useradd --create-home --uid 10001 rass
COPY --from=build /src/rass-sim /usr/local/bin/rass-sim
COPY --from=build /wheels /wheels
RUN pip install --no-cache-dir /wheels/*.whl && rm -rf /wheels
USER rass
WORKDIR /home/rass
ENTRYPOINT ["rass"]
CMD ["--help"]
