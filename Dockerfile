# AttuneLLM with the pip package's engine:
#   docker build --build-arg WHEEL=dist/attunellm-0.1.0-py3-none-manylinux_2_28_x86_64.whl -t attunellm .
#   docker run --gpus all -p 8000:8000 attunellm serve Qwen/Qwen3-4B --host 0.0.0.0
FROM python:3.13-slim
ARG WHEEL
COPY ${WHEEL} /tmp/
RUN pip install --no-cache-dir /tmp/*.whl && rm /tmp/*.whl
EXPOSE 8000
ENTRYPOINT ["attunellm"]
CMD ["--help"]
